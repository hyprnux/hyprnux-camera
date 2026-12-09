//! Frame-start events: which sub-device of the path emits frame_sync (D7),
//! and what a run of events says: the frame period, the events the kernel
//! dropped (gaps in the event `sequence`), and whether the loop holds the
//! buffer of the frame before the latest start.
//!
//! Nothing here allocates.

use crate::graph::{Opened, Path};
use crate::kernel::{Errno, FrameSync, Kernel, KernelError, Op, Timestamp};
use crate::trace::Trace;

/// The sub-device whose frame_sync events mark the starts of frame (M4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SyncSource {
    Csi2,
    Bridge,
    Sensor,
}

impl SyncSource {
    /// The order the subscriptions are tried in (D7).
    pub const ORDER: [SyncSource; 3] = [SyncSource::Csi2, SyncSource::Bridge, SyncSource::Sensor];

    /// The open sub-device of this source (a path without a bridge is
    /// never given [`SyncSource::Bridge`]; the sensor stands in for it).
    pub fn subdev<K: Kernel>(self, opened: &Opened<K>) -> &K::Subdev {
        match self {
            SyncSource::Csi2 => &opened.csi2,
            SyncSource::Bridge => opened.bridge.as_ref().unwrap_or(&opened.sensor),
            SyncSource::Sensor => &opened.sensor,
        }
    }

    /// The media entity id of this source (for the trace).
    pub fn entity(self, path: &Path) -> u32 {
        match self {
            SyncSource::Csi2 => path.csi2.entity,
            SyncSource::Bridge => path
                .bridge
                .as_ref()
                .map_or(path.sensor.entity, |b| b.node.entity),
            SyncSource::Sensor => path.sensor.entity,
        }
    }
}

/// Subscribes to frame_sync on the path's sub-devices in the order CSI2,
/// bridge (when there is one), sensor; the first that accepts is the source
/// (each try is traced). `None`: none accepts. A device gone (ENODEV) ends
/// the search with its error; any other refusal tries the next.
pub fn find_sync_source<K: Kernel>(
    kernel: &mut K,
    opened: &Opened<K>,
    path: &Path,
    trace: &mut Trace,
) -> Result<Option<SyncSource>, KernelError> {
    for source in SyncSource::ORDER {
        if source == SyncSource::Bridge && opened.bridge.is_none() {
            continue;
        }
        let result = kernel.subscribe_frame_sync(source.subdev(opened));
        trace.record(Op::Subscribe, source.entity(path), 0, &result);
        match result {
            Ok(()) => return Ok(Some(source)),
            Err(e) if e.errno == Errno::NODEV => return Err(e),
            Err(_) => {}
        }
    }
    Ok(None)
}

/// The starts of frame seen since the stream started.
#[derive(Debug, Clone, Copy)]
pub struct FrameStarts {
    /// The latest start: its timestamp and frame sequence.
    latest: Option<(Timestamp, u32)>,
    seen: u64,
    period_ns: u64,
    last_event: Option<u32>,
    lost: u64,
}

impl FrameStarts {
    /// `period_ns`: the frame period at start (refined by every pair of
    /// events).
    pub const fn new(period_ns: u64) -> Self {
        Self {
            latest: None,
            seen: 0,
            period_ns,
            last_event: None,
            lost: 0,
        }
    }

    /// Replaces the period given at start by `period_ns`, as long as no
    /// pair of events has measured one; after that the events'
    /// own period stands.
    pub fn seed_period(&mut self, period_ns: u64) {
        if self.seen < 2 {
            self.period_ns = period_ns;
        }
    }

    /// Takes one event; returns its start-of-frame time.
    pub fn on_event(&mut self, event: &FrameSync) -> Timestamp {
        let ts = Timestamp::from_ns(event.timestamp_ns);
        if let Some(previous) = self.last_event {
            // The kernel numbers every event it queues, the dropped ones
            // included: a gap is events lost to the queue depth.
            let gap = event.sequence.wrapping_sub(previous).wrapping_sub(1);
            if gap < 1 << 31 {
                self.lost += u64::from(gap);
            }
        }
        self.last_event = Some(event.sequence);
        if let Some((before, frame)) = self.latest {
            let frames = event.frame_sequence.wrapping_sub(frame);
            if (1..=8).contains(&frames) && ts > before {
                self.period_ns = ts.ns_since(before) / u64::from(frames);
            }
        }
        self.latest = Some((ts, event.frame_sequence));
        self.seen += 1;
        ts
    }

    /// Whether the buffer dequeued last (its start-of-frame time, `None`
    /// before the first) is older than the frame before the latest start:
    /// then that frame's buffer is still to dequeue. Before the second start
    /// no frame has ended.
    pub fn behind(&self, last: Option<Timestamp>) -> bool {
        let Some((latest, _)) = self.latest else {
            return false;
        };
        if self.seen < 2 {
            return false;
        }
        // The frame before the latest start began one period earlier; a
        // buffer within half a period of that is it.
        last.is_none_or(|t| t.ns() + self.period_ns * 3 / 2 < latest.ns())
    }

    /// Events the kernel dropped (queue full while the loop was busy).
    pub const fn lost(&self) -> u64 {
        self.lost
    }

    pub const fn seen(&self) -> u64 {
        self.seen
    }

    pub const fn period_ns(&self) -> u64 {
        self.period_ns
    }

    pub const fn latest(&self) -> Option<Timestamp> {
        match self.latest {
            Some((t, _)) => Some(t),
            None => None,
        }
    }

    /// The start of frame `frame` (a buffer's sequence): the latest start
    /// back by whole periods, when `frame` is that start's or one of the
    /// eight before it; `None` otherwise.
    pub fn start_of(&self, frame: u32) -> Option<Timestamp> {
        let (latest, at) = self.latest?;
        let back = at.wrapping_sub(frame);
        (back <= 8).then(|| {
            Timestamp::from_ns(latest.ns().saturating_sub(u64::from(back) * self.period_ns))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn event(sequence: u32, frame: u32, ns: u64) -> FrameSync {
        FrameSync {
            frame_sequence: frame,
            sequence,
            pending: 0,
            timestamp_ns: ns,
            id: 0,
        }
    }

    /// A period seeded from a measured line time replaces the
    /// start's until two events have measured one; then the events' stands.
    #[test]
    fn a_seeded_period_stands_only_until_the_events_measure_one() {
        let mut s = FrameStarts::new(40_000_000);
        s.seed_period(38_000_000);
        assert_eq!(s.period_ns(), 38_000_000);
        s.on_event(&event(0, 0, 1_000_000_000));
        s.seed_period(37_000_000);
        assert_eq!(s.period_ns(), 37_000_000);
        s.on_event(&event(1, 1, 1_035_000_000));
        assert_eq!(s.period_ns(), 35_000_000);
        s.seed_period(33_000_000);
        assert_eq!(s.period_ns(), 35_000_000);
    }

    #[test]
    fn gaps_count_lost_events_and_pairs_refine_the_period() {
        let mut s = FrameStarts::new(40_000_000);
        s.on_event(&event(0, 0, 1_000_000_000));
        assert!(!s.behind(None));
        s.on_event(&event(1, 1, 1_035_000_000));
        assert_eq!(s.period_ns(), 35_000_000);
        assert!(s.behind(None));
        assert!(!s.behind(Some(Timestamp::from_ns(1_000_010_000))));
        s.on_event(&event(4, 4, 1_140_000_000));
        assert_eq!(s.lost(), 2);
        assert_eq!(s.period_ns(), 35_000_000);
        assert!(s.behind(Some(Timestamp::from_ns(1_035_000_000))));
        assert!(!s.behind(Some(Timestamp::from_ns(1_105_000_000))));
        assert_eq!(s.start_of(4), Some(Timestamp::from_ns(1_140_000_000)));
        assert_eq!(s.start_of(2), Some(Timestamp::from_ns(1_070_000_000)));
        assert_eq!(s.start_of(5), None);
        assert_eq!(s.start_of(0u32.wrapping_sub(6)), None);
    }
}
