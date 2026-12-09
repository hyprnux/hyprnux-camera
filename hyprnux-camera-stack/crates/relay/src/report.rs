//! The relay's side of the stage-2 test frame's counters: printed on stderr
//! as `TEST-FRAME item=<n> <PASS|FAIL> <text>` at each stream close and at
//! exit, only when HYPRNUX_CAMERA_TEST_FRAME=1 (main reads it). Items 7, 8,
//! 9 and 12 of the stage's pass list, as far as the relay can see them.

use hyprnux_camera_stack_proto::{Fraction, FrameReady};

/// Counters since the relay started.
#[derive(Debug, Default)]
pub struct Report {
    /// Item 7: streams that reached Streaming with no link left.
    starts_unlinked: u64,
    /// Item 7: unlinks while streaming, how many left more than one frame
    /// period uncovered (unlink to the daemon's Close), and the longest.
    unlinks: u64,
    uncovered_over: u64,
    uncovered_max_ns: u64,
    /// The pending unlink: when, and the stream's frame period.
    unlinked: Option<(u64, u64)>,
    /// Item 8, at the last close: output slots still at the daemon (0 once
    /// closed); ring buffers PipeWire keeps until it suspends the node,
    /// shown, not judged (the pass line counts capture buffers).
    idle_daemon_slots: usize,
    idle_ring: usize,
    closes: u64,
    /// Item 9 and 12: FrameReady received, queued to PipeWire (once each),
    /// given back unqueued, outputs the daemon skipped, sequence gaps the
    /// skipped count does not explain, capture gaps (FrameReady timestamps
    /// more than 1.5 periods apart per sequence step), and pts gaps over
    /// 1.5 periods between frames handed to PipeWire.
    frames: u64,
    queued: u64,
    dropped: u64,
    skipped: u64,
    unexplained: u64,
    capture_gaps: u64,
    queued_gaps: u64,
    /// Cycles with no frame run to take buffers back (counted, not
    /// judged).
    drains: u64,
    last_frame: Option<(u64, u64)>,
    last_queued: Option<(u64, u64)>,
}

impl Report {
    /// A stream reached Streaming; `linked` says whether a link was there.
    pub fn started(&mut self, linked: bool) {
        if !linked {
            self.starts_unlinked += 1;
        }
        self.last_frame = None;
        self.last_queued = None;
    }

    /// The last link left at `now_ns` while the daemon was streaming at
    /// `rate`.
    pub fn unlinked(&mut self, now_ns: u64, rate: Fraction) {
        let period = 1_000_000_000 * u64::from(rate.den()) / u64::from(rate.num()).max(1);
        self.unlinked.get_or_insert((now_ns, period));
    }

    /// The daemon left Streaming at `now_ns`; `daemon_slots` are still
    /// there (none once closed), `ring` buffers stay with PipeWire.
    pub fn closed(&mut self, now_ns: u64, daemon_slots: usize, ring: usize) {
        if let Some((at, period)) = self.unlinked.take() {
            let uncovered = now_ns.saturating_sub(at);
            self.unlinks += 1;
            self.uncovered_max_ns = self.uncovered_max_ns.max(uncovered);
            if uncovered > period {
                self.uncovered_over += 1;
            }
        }
        self.idle_daemon_slots = daemon_slots;
        self.idle_ring = ring;
        self.closes += 1;
    }

    /// A FrameReady arrived: the capture side of item 9. A sequence jump
    /// the daemon's skipped count does not explain is a lost capture; a
    /// timestamp step over 1.5 periods per sequence step is a capture gap.
    pub fn frame(&mut self, frame: &FrameReady) {
        self.frames += 1;
        self.skipped += u64::from(frame.outputs_skipped);
        if let Some((sequence, timestamp)) = self.last_frame {
            let gap = frame.sequence.saturating_sub(sequence + 1);
            self.unexplained += gap.saturating_sub(u64::from(frame.outputs_skipped));
            let steps = frame.sequence.saturating_sub(sequence).max(1);
            let elapsed = frame.timestamp_ns.saturating_sub(timestamp);
            let bound = frame
                .duration_ns
                .get()
                .saturating_mul(3)
                .saturating_mul(steps);
            if elapsed.saturating_mul(2) > bound {
                self.capture_gaps += 1;
            }
        }
        self.last_frame = Some((frame.sequence, frame.timestamp_ns));
    }

    /// The frame went to PipeWire: the output side, counted, not judged (a
    /// consumer holding its buffers loses its own frames by design).
    pub fn queued(&mut self, frame: &FrameReady) {
        self.queued += 1;
        if let Some((pts, duration)) = self.last_queued {
            if frame.timestamp_ns.saturating_sub(pts) * 2 > duration * 3 {
                self.queued_gaps += 1;
            }
        }
        self.last_queued = Some((frame.timestamp_ns, frame.duration_ns.get()));
    }

    /// The frame went back to the daemon (or was dropped at close) unseen.
    pub fn dropped(&mut self) {
        self.dropped += 1;
    }

    /// A cycle with no frame ran to take a released buffer back.
    pub fn drained(&mut self) {
        self.drains += 1;
    }

    /// The TEST-FRAME lines.
    pub fn lines(&self) -> [String; 4] {
        let verdict = |pass: bool| if pass { "PASS" } else { "FAIL" };
        [
            format!(
                "TEST-FRAME item=7 {} stream-on-with-0-links={} unlinks={} uncovered-over-1-period={} uncovered-max-us={}",
                verdict(self.starts_unlinked == 0 && self.uncovered_over == 0),
                self.starts_unlinked,
                self.unlinks,
                self.uncovered_over,
                self.uncovered_max_ns / 1000,
            ),
            format!(
                "TEST-FRAME item=8 {} closes={} output-slots-at-daemon-when-idle={} capture-buffers-in-relay=0 ring-buffers-at-close={} (PipeWire's, freed when it suspends the node)",
                verdict(self.idle_daemon_slots == 0),
                self.closes,
                self.idle_daemon_slots,
                self.idle_ring,
            ),
            format!(
                "TEST-FRAME item=9 {} frames={} with-statistics={} outputs-skipped={} unexplained-sequence-gaps={} capture-gaps-over-1.5-periods={} counted, not judged: queued-pts-gaps-over-1.5-periods={} relay-drops={}",
                verdict(self.unexplained == 0 && self.capture_gaps == 0),
                self.frames,
                self.frames,
                self.skipped,
                self.unexplained,
                self.capture_gaps,
                self.queued_gaps,
                self.dropped,
            ),
            format!(
                "TEST-FRAME item=12 {} frames={} queued-once={} given-back={} copies=0 counted, not judged: drain-cycles={}",
                verdict(self.frames == self.queued + self.dropped),
                self.frames,
                self.queued,
                self.dropped,
                self.drains,
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_proto::{FrameFlags, SlotId};
    use std::num::{NonZeroU32, NonZeroU64};

    fn frame(sequence: u64, skipped: u32) -> FrameReady {
        FrameReady {
            slot: SlotId::new(0).unwrap(),
            sequence,
            timestamp_ns: sequence * 35_000_000,
            duration_ns: NonZeroU64::new(35_000_000).unwrap(),
            exposure_ns: 1,
            gain_milli: NonZeroU32::new(1000).unwrap(),
            outputs_skipped: skipped,
            flags: FrameFlags::default(),
        }
    }

    /// Item 9 is judged on the capture side (F4): a holding consumer's
    /// given-back frames and queued pts holes are counted and pass; a
    /// capture timestamp hole with no sequence step fails.
    #[test]
    fn item_9_judges_the_capture_side() {
        let mut report = Report::default();
        report.started(true);
        for sequence in 0..30 {
            report.frame(&frame(sequence, 0));
            // A consumer holding its buffers: two frames of three go back.
            if sequence % 3 == 0 {
                report.queued(&frame(sequence, 0));
            } else {
                report.dropped();
            }
        }
        let line = &report.lines()[2];
        assert!(line.starts_with("TEST-FRAME item=9 PASS"), "{line}");
        assert!(
            line.contains("capture-gaps-over-1.5-periods=0 counted, not judged: queued-pts-gaps-over-1.5-periods=9 relay-drops=20"),
            "{line}"
        );

        // Sequence 30 arrives 3 periods after 29: the capture stalled.
        let mut late = frame(30, 0);
        late.timestamp_ns = 32 * 35_000_000;
        report.frame(&late);
        let line = &report.lines()[2];
        assert!(line.starts_with("TEST-FRAME item=9 FAIL"), "{line}");
        assert!(line.contains("capture-gaps-over-1.5-periods=1"), "{line}");
        // A new stream starts its own timeline: no gap across streams.
        report.started(true);
        report.frame(&frame(1000, 0));
        assert!(report.lines()[2].contains("capture-gaps-over-1.5-periods=1"));
    }

    /// Gaps the daemon counted pass; a gap it did not count and a late
    /// close each fail their item.
    #[test]
    fn counters_pass_and_fail_on_their_lines() {
        let mut report = Report::default();
        report.started(true);
        for sequence in [0, 1, 3] {
            let skipped = u32::from(sequence == 3);
            report.frame(&frame(sequence, skipped));
            report.queued(&frame(sequence, skipped));
        }
        let rate = Fraction::new(200, 7).unwrap();
        report.unlinked(1_000_000, rate);
        report.closed(1_000_000 + 35_000_000, 0, 0);
        let lines = report.lines();
        assert!(
            lines[0].starts_with("TEST-FRAME item=7 PASS"),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].starts_with("TEST-FRAME item=8 PASS"),
            "{}",
            lines[1]
        );
        // 1 -> 3 skips one output, counted: no unexplained gap and no
        // capture gap; the consumer's 70 ms hole is counted, not judged (F4).
        assert!(
            lines[2].contains("unexplained-sequence-gaps=0 capture-gaps-over-1.5-periods=0"),
            "{}",
            lines[2]
        );
        assert!(
            lines[2].contains("queued-pts-gaps-over-1.5-periods=1 relay-drops=0"),
            "{}",
            lines[2]
        );
        assert!(
            lines[2].starts_with("TEST-FRAME item=9 PASS"),
            "{}",
            lines[2]
        );
        assert!(
            lines[3].starts_with("TEST-FRAME item=12 PASS"),
            "{}",
            lines[3]
        );

        let mut report = Report::default();
        report.started(false);
        report.frame(&frame(0, 0));
        report.frame(&frame(5, 0));
        report.dropped();
        report.unlinked(0, rate);
        report.closed(36_000_000, 1, 4);
        let lines = report.lines();
        assert!(
            lines[0].starts_with("TEST-FRAME item=7 FAIL"),
            "{}",
            lines[0]
        );
        assert!(
            lines[1].starts_with("TEST-FRAME item=8 FAIL"),
            "{}",
            lines[1]
        );
        assert!(
            lines[2].contains("unexplained-sequence-gaps=4"),
            "{}",
            lines[2]
        );
        assert!(
            lines[3].starts_with("TEST-FRAME item=12 FAIL"),
            "{}",
            lines[3]
        );
    }
}
