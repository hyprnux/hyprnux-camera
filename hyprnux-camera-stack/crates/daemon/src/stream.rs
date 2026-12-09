//! One stream of the virtual pipeline: the relay's buffers (validated whole,
//! mapped once), the frame clock that runs only while the stream is started,
//! and the frame step that writes the pattern into a free slot.
//!
//! Output memory follows design section 2: the relay allocates, the daemon
//! checks the set whole and refuses it whole. With udmabufs, a slot is
//! written inside a DMA_BUF_IOCTL_SYNC write bracket and its written lines
//! are written back from the CPU caches (CLFLUSHOPT, then SFENCE), because a
//! device importing the udmabuf does not snoop them (the stage 2 coherency
//! measurement); a slot whose implicit fences are still pending (a device
//! still reading it) is not written. MemFd readers share the CPU caches and
//! need neither.

use std::collections::VecDeque;
use std::num::{NonZeroU32, NonZeroU64};
use std::sync::atomic::{AtomicUsize, Ordering};

use hyprnux_camera_stack_proto::{
    AddBuffers, FrameFlags, FrameRateRange, FrameReady, Layout, MemoryKind, OpenStream,
    RefuseReason, SlotId, SlotSet,
};
use hyprnux_camera_stack_uapi::{
    store_fence, CpuAccess, DmaBuf, FrameClock, MappedMemfd, SealedMemfd, UapiError,
};

use crate::pattern::{self, Pattern};

/// Output slots mapped in this process, all streams together: the idle
/// check (stage 2 pass item 8) reads it.
static MAPPED_SLOTS: AtomicUsize = AtomicUsize::new(0);

/// The output slots this process maps now.
pub fn mapped_slots() -> usize {
    MAPPED_SLOTS.load(Ordering::Relaxed)
}

/// A request refused, with what the log says about it.
#[derive(Debug)]
pub struct Refusal {
    pub reason: RefuseReason,
    pub why: String,
}

pub fn refuse(reason: RefuseReason, why: impl ToString) -> Refusal {
    Refusal {
        reason,
        why: why.to_string(),
    }
}

/// The counters of one stream (stage 2 pass items 7, 9 and 12).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Frames the clock produced (every one gets its statistics).
    pub frames: u64,
    /// Frames written into a slot and announced by FrameReady.
    pub published: u64,
    /// Frames with no free slot (every slot held by the relay).
    pub skipped_no_slot: u64,
    /// Frames written whose FrameReady found the relay's socket full.
    pub skipped_socket_full: u64,
    /// Frames whose free slots all had a device still reading them.
    pub skipped_fence_busy: u64,
    /// Clock reads that found more than one expiry: a gap above 1.5 periods.
    pub gaps: u64,
    /// The frames those gaps lost.
    pub missed: u64,
    /// Pattern passes (one per written frame, whatever the followers).
    pub passes: u64,
    /// Clock ticks met while the stream was not started (always 0: the
    /// clock exists only between Start and Stop).
    pub ticks_outside_streaming: u64,
    /// Starts and stops of the frame clock.
    pub starts: u64,
    pub stops: u64,
}

impl Stats {
    pub fn skipped(&self) -> u64 {
        self.skipped_no_slot + self.skipped_socket_full + self.skipped_fence_busy
    }

    /// Adds another stream's counters (the since-start totals).
    pub fn add(&mut self, other: &Self) {
        self.frames += other.frames;
        self.published += other.published;
        self.skipped_no_slot += other.skipped_no_slot;
        self.skipped_socket_full += other.skipped_socket_full;
        self.skipped_fence_busy += other.skipped_fence_busy;
        self.gaps += other.gaps;
        self.missed += other.missed;
        self.passes += other.passes;
        self.ticks_outside_streaming += other.ticks_outside_streaming;
        self.starts += other.starts;
        self.stops += other.stops;
    }
}

/// One output buffer: the relay's memfd mapped once, and its udmabuf.
struct Slot {
    id: SlotId,
    mapping: MappedMemfd,
    udmabuf: Option<DmaBuf>,
    /// The relay holds it (between FrameReady and ReleaseBuffer).
    held: bool,
}

impl Slot {
    fn new(id: SlotId, mapping: MappedMemfd, udmabuf: Option<DmaBuf>) -> Self {
        MAPPED_SLOTS.fetch_add(1, Ordering::Relaxed);
        Self {
            id,
            mapping,
            udmabuf,
            held: false,
        }
    }

    /// Runs `write` over the slot's bytes, then writes `written` back from
    /// the CPU caches, inside a write bracket, when a device may import it.
    fn write<I>(&mut self, write: impl FnOnce(&mut [u8]), written: I) -> Result<(), UapiError>
    where
        I: IntoIterator<Item = std::ops::Range<usize>>,
    {
        let Self {
            mapping, udmabuf, ..
        } = self;
        match udmabuf {
            None => {
                write(mapping.as_mut_slice());
                Ok(())
            }
            Some(udmabuf) => udmabuf.with_cpu_access(CpuAccess::Write, || {
                write(mapping.as_mut_slice());
                for range in written {
                    mapping.write_back(range);
                }
                store_fence();
            }),
        }
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        MAPPED_SLOTS.fetch_sub(1, Ordering::Relaxed);
    }
}

/// What the stream answered the relay's OpenStream with.
pub struct Opened {
    pub layout: Layout,
    pub slots: SlotSet,
}

/// A stream from OpenStream to Close.
pub struct Stream {
    layout: Layout,
    memory: MemoryKind,
    slots: SlotSet,
    period_ns: NonZeroU64,
    pattern: Pattern,
    ring: Vec<Slot>,
    /// Free slots (indices into `ring`), the longest free first.
    free: VecDeque<usize>,
    clock: Option<FrameClock>,
    /// Expiries of the current clock read so far.
    expiries: u64,
    /// The sequence number of the current clock's first frame.
    base_sequence: u64,
    /// The next frame starts a run (after Start): flagged discontinuous.
    restarted: bool,
    /// Outputs skipped since the last FrameReady.
    pending_skips: u32,
    pub stats: Stats,
}

impl Stream {
    /// Checks an OpenStream against the virtual camera and opens it, or
    /// says why not.
    pub fn open(
        open: &OpenStream,
        camera: &hyprnux_camera_stack_proto::CameraInfo,
    ) -> Result<(Self, Opened), Refusal> {
        if open.camera != camera.id {
            return Err(refuse(RefuseReason::UnknownCamera, open.camera.as_str()));
        }
        if !camera.formats.contains(open.format) || !camera.sizes.as_slice().contains(&open.size) {
            return Err(refuse(
                RefuseReason::Unsupported,
                format!(
                    "{:?} {}x{}",
                    open.format,
                    open.size.width(),
                    open.size.height()
                ),
            ));
        }
        let period_ns = frame_period(open.rates, camera.rates)
            .ok_or_else(|| refuse(RefuseReason::Unsupported, "no frame rate in both ranges"))?;
        // The user's settings keys: read with the same rules as the real
        // camera (a mistake is a journal note), with no effect on the pattern.
        crate::camera::files::from_relay(&open.options);
        let layout = Layout::of_kind(open.format, open.size, open.layout)
            .map_err(|error| refuse(RefuseReason::Unsupported, error.to_string()))?;
        let slots = SlotSet::first(open.buffers);
        let stream = Self {
            layout,
            memory: open.memory,
            slots,
            period_ns,
            pattern: Pattern::new(layout),
            ring: Vec::new(),
            free: VecDeque::new(),
            clock: None,
            expiries: 0,
            base_sequence: 0,
            restarted: false,
            pending_skips: 0,
            stats: Stats::default(),
        };
        Ok((stream, Opened { layout, slots }))
    }

    pub fn period_ns(&self) -> u64 {
        self.period_ns.get()
    }

    /// Validates the relay's buffers whole and maps them, or refuses them
    /// whole (every fd closed): the memory kind and slots of OpenStream; each
    /// memfd sealed against shrinking and growing and big enough; each
    /// udmabuf a udmabuf of exactly that memfd (a stamp written through the
    /// memfd reads back through the udmabuf). The pattern's background is
    /// painted into every slot once here.
    pub fn load(&mut self, add: AddBuffers) -> Result<(), Refusal> {
        let invalid = |why: String| refuse(RefuseReason::InvalidBuffers, why);
        if add.memory() != self.memory || add.slots() != self.slots {
            return Err(invalid(format!(
                "{:?} slots {:#04x}, opened {:?} slots {:#04x}",
                add.memory(),
                add.slots().bits(),
                self.memory,
                self.slots.bits()
            )));
        }
        let size = u64::from(self.layout.buffer_size());
        let largest = u64::from(Layout::MAX_SLOT_BYTES);
        let mut ring = Vec::with_capacity(self.slots.count());
        for buffer in add.into_buffers() {
            let number = buffer.slot.index();
            let memfd = SealedMemfd::adopt(buffer.memfd, size..=largest)
                .map_err(|error| invalid(format!("slot {number} memfd: {error}")))?;
            let udmabuf = buffer
                .udmabuf
                .map(DmaBuf::adopt_udmabuf)
                .transpose()
                .map_err(|error| invalid(format!("slot {number} udmabuf: {error}")))?;
            let mapping = memfd
                .into_mapped()
                .map_err(|error| invalid(format!("slot {number} map: {error}")))?;
            if let Some(udmabuf) = &udmabuf {
                same_pages(&mapping, udmabuf, number)
                    .map_err(|why| invalid(format!("slot {number} udmabuf: {why}")))?;
            }
            let mut slot = Slot::new(buffer.slot, mapping, udmabuf);
            let pattern = self.pattern;
            let whole = 0..slot.mapping.len();
            slot.write(|bytes| pattern.paint_background(bytes), [whole])
                .map_err(|error| invalid(format!("slot {number}: {error}")))?;
            ring.push(slot);
        }
        self.free = (0..ring.len()).collect();
        self.ring = ring;
        Ok(())
    }

    /// Starts the frame clock (Start).
    pub fn start(&mut self) -> Result<&FrameClock, UapiError> {
        self.base_sequence += self.expiries;
        self.expiries = 0;
        self.restarted = true;
        self.stats.starts += 1;
        Ok(self.clock.insert(FrameClock::start(self.period_ns.get())?))
    }

    /// Stops the frame clock (Stop, Close, the relay gone): the caller has
    /// taken it out of the event set first.
    pub fn stop(&mut self) -> Option<FrameClock> {
        let clock = self.clock.take();
        if clock.is_some() {
            self.stats.stops += 1;
        }
        clock
    }

    pub fn is_started(&self) -> bool {
        self.clock.is_some()
    }

    /// ReleaseBuffer: the slot is free again; a slot the relay does not
    /// hold is ignored (the notification crossed a reload).
    pub fn release(&mut self, id: SlotId) {
        if let Some(index) = self.ring.iter().position(|slot| slot.id == id && slot.held) {
            self.ring[index].held = false;
            self.free.push_back(index);
        }
    }

    /// The frame step, when the clock fd is readable: reads the expiries,
    /// writes the pattern for the newest frame into the longest-free slot
    /// whose fences allow it, and returns its FrameReady; `None` when the
    /// clock had not expired or no slot could take the frame (an output
    /// skipped, counted in the next FrameReady). The slot is the relay's
    /// until [`Self::unpublished`] says the FrameReady could not go.
    pub fn tick(&mut self) -> Result<Option<FrameReady>, UapiError> {
        let Some(clock) = &self.clock else {
            self.stats.ticks_outside_streaming += 1;
            return Ok(None);
        };
        let count = clock.take_expirations()?;
        if count == 0 {
            return Ok(None);
        }
        self.expiries += count;
        let index = self.expiries - 1;
        let timestamp_ns = clock.expiry_ns(index);
        let sequence = self.base_sequence + index;
        self.stats.frames += 1;
        if count > 1 {
            self.stats.gaps += 1;
            self.stats.missed += count - 1;
        }
        let flags = if std::mem::take(&mut self.restarted) || count > 1 {
            FrameFlags::DISCONTINUITY
        } else {
            FrameFlags::default()
        };
        let Some(index) = self.take_writable_slot()? else {
            self.skip();
            return Ok(None);
        };
        let pattern = self.pattern;
        let level = pattern::stamp_level(sequence);
        let slot = &mut self.ring[index];
        slot.held = true;
        slot.write(
            |bytes| pattern.paint_stamp(bytes, level),
            pattern.stamp_rows(),
        )?;
        self.stats.passes += 1;
        Ok(Some(FrameReady {
            slot: slot.id,
            sequence,
            timestamp_ns,
            duration_ns: self.period_ns,
            exposure_ns: self.period_ns.get(),
            gain_milli: UNITY_GAIN,
            outputs_skipped: self.pending_skips,
            flags,
        }))
    }

    /// The FrameReady went out: the slot is the relay's.
    pub fn published(&mut self) {
        self.pending_skips = 0;
        self.stats.published += 1;
    }

    /// The FrameReady found the relay's socket full: the slot returns to
    /// the free list (first, it is the least recently written), and the
    /// frame is an output skipped.
    pub fn unpublished(&mut self, id: SlotId) {
        if let Some(index) = self.ring.iter().position(|slot| slot.id == id) {
            self.ring[index].held = false;
            self.free.push_front(index);
        }
        self.stats.skipped_socket_full += 1;
        self.pending_skips = self.pending_skips.saturating_add(1);
    }

    fn skip(&mut self) {
        if self.free.is_empty() {
            self.stats.skipped_no_slot += 1;
        } else {
            self.stats.skipped_fence_busy += 1;
        }
        self.pending_skips = self.pending_skips.saturating_add(1);
    }

    /// Takes off the free list the longest-free slot no device is still
    /// using: one readiness probe per udmabuf candidate (a zero-timeout
    /// poll), never a wait.
    fn take_writable_slot(&mut self) -> Result<Option<usize>, UapiError> {
        for position in 0..self.free.len() {
            let index = self.free[position];
            let ready = match &self.ring[index].udmabuf {
                Some(udmabuf) => udmabuf.probe(CpuAccess::Write)?,
                None => true,
            };
            if ready {
                return Ok(self.free.remove(position));
            }
        }
        Ok(None)
    }
}

/// FrameReady's gain for a pattern: 1000 = 1.0x.
const UNITY_GAIN: NonZeroU32 = NonZeroU32::MIN.saturating_add(999);

/// The frame period for the fastest rate both ranges allow, in ns; `None`
/// when they do not meet.
pub(crate) fn frame_period(asked: FrameRateRange, offered: FrameRateRange) -> Option<NonZeroU64> {
    use std::cmp::Ordering::Less;
    let fastest = if asked.max().cmp_value(offered.max()) == Less {
        asked.max()
    } else {
        offered.max()
    };
    if fastest.cmp_value(asked.min()) == Less || fastest.cmp_value(offered.min()) == Less {
        return None;
    }
    // period = den / num seconds, rounded to the nearest ns.
    let num = u128::from(fastest.num());
    let period = (u128::from(fastest.den()) * 1_000_000_000 + num / 2) / num;
    u64::try_from(period).ok().and_then(NonZeroU64::new)
}

/// Whether `udmabuf` covers exactly the pages of `mapping`: same size, and
/// two different words written through the memfd read back through the
/// udmabuf (two, so that equal contents by chance cannot pass), at the
/// first word and at the last one (so that a udmabuf built from a list
/// whose first page alone is the memfd's does not pass either).
pub(crate) fn same_pages(mapping: &MappedMemfd, udmabuf: &DmaBuf, slot: u8) -> Result<(), String> {
    let size = udmabuf.size().map_err(|error| error.to_string())?;
    if size != mapping.len() as u64 {
        return Err(format!("{size} bytes over a {}-byte memfd", mapping.len()));
    }
    let last = mapping
        .len()
        .checked_sub(8)
        .ok_or_else(|| format!("{} bytes: not one word", mapping.len()))?;
    let probe = 0x4858_4353_5354_4d50 ^ u64::from(slot);
    for offset in [0, last] {
        for word in [probe, !probe] {
            if !mapping.store_u64(offset, word) {
                return Err(format!("no word at byte {offset} of the memfd"));
            }
            let read = udmabuf
                .read_u64(offset as u64)
                .map_err(|error| error.to_string())?;
            if read != word {
                return Err("its pages are not the memfd's".into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_proto::Fraction;

    fn range(min: (u32, u32), max: (u32, u32)) -> FrameRateRange {
        FrameRateRange::new(
            Fraction::new(min.0, min.1).unwrap(),
            Fraction::new(max.0, max.1).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn the_fastest_common_rate_is_chosen() {
        let camera = range((1, 1), (200, 7));
        let period = |asked| frame_period(asked, camera).map(NonZeroU64::get);
        assert_eq!(period(range((1, 1), (200, 7))), Some(35_000_000));
        assert_eq!(period(range((1, 1), (60, 1))), Some(35_000_000));
        assert_eq!(period(range((15, 1), (15, 1))), Some(66_666_667));
        assert_eq!(period(range((30, 1), (60, 1))), None);
        assert_eq!(period(range((1, 2), (1, 2))), None);
    }
}
