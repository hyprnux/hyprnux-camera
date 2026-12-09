//! The control scheduler (design §4, "One write per frame"): one control
//! call per frame, inside [SOF, SOF + D].
//!
//! - D is the sensor file's latch deadline fraction of the frame's period.
//!   A batch ready after D moves whole to the next SOF: nothing is written
//!   between D and the next SOF, and at the next SOF the batch is rebuilt
//!   from the same request, so its controls still go out in one call.
//! - A call that ends after D is uncertain: the ledger widens its landing.
//! - Each control aims at issue frame + its delay. A frame length is never
//!   below the largest exposure that may be in effect from its landing on
//!   plus the margin, and an exposure never above the smallest frame length
//!   that may be in effect from its landing on minus the margin (4 lines on
//!   the OV08X40), whatever the late calls did. When the frame lengthens,
//!   the frame length goes first in the call, so the driver's own exposure
//!   clamp, which follows the frame length it has, never fires; otherwise
//!   the exposure goes first.
//!
//! - A window waits for the frame before it: while that frame's statistics
//!   have not been landed, nothing is written in it, and the request they
//!   produce is written at once by [`SensorControl::on_request_ready`] if the
//!   window is still open. The same events give the same calls whether a
//!   frame's buffer comes before or after the next start of frame.
//! - A request ready after its window's deadline is written at the start of
//!   the next window, without waiting for the frame before that one: when a
//!   frame's processing ends after D (3852x2176 on the GPU), every request
//!   is late and would otherwise wait forever. Such streams get one more
//!   frame of latency; the call is still made inside its window, so the
//!   ledger's landing stays exact.
//! - Statistics that trail by more than one frame because frames were
//!   dropped before the GPU (a GPU slower than the sensor,
//!   [`SensorControl::on_dropped_frame`]) set how far back the frame a
//!   window waits for is: a request made from frame k in the window of
//!   frame k + n is written at once, or at the start of the next window when
//!   it is late. Otherwise the frame before the window would never land in
//!   time and nothing would be written. Without dropped frames (a pass that
//!   ran long once) the window still waits for the frame before it, whose
//!   statistics come.
//! - A call the driver refuses says what it wrote ([`Applied`]): nothing
//!   (the call leaves no trace), a known prefix (landed as a call that
//!   ended), or an unknown prefix. Every control it may not have written is
//!   written again at the next window; two refusals in a row stop the writes
//!   ([`SensorControl::controls_failed`]): the stream goes on with the
//!   controls it has.
//!
//! It also lands frames on the [`FrameClock`], with the ledger's frame
//! lengths, and narrows an uncertain frame-length write by the timestamps.
//! Fixed size; no allocation.

use crate::clock::{FrameClock, FrameLengths, Landing, MAX_HYPOTHESES};
use crate::description::{ExposureRange, FrameLengthRange, GainRange, Mode, SensorDescription};
use crate::io::Request;
use crate::ledger::{
    Applied, CallSpan, Control, ControlBatch, ControlLedger, ControlState, ControlWrite, ControlsAt,
};
use crate::units::{Fraction, FrameIndex, GainCode, LineTime, Lines, Timestamp};

/// `request` within a sensor file's limits: frame length rounded up,
/// exposure rounded down under it, gain to the nearest code; the digital
/// gain code `digital` as it is (a request does not carry one).
fn clamp(
    frame_length: FrameLengthRange,
    exposure: ExposureRange,
    gain: &GainRange,
    request: Request,
    digital: GainCode,
) -> ControlState {
    let fl = frame_length.round_up(request.frame_length);
    ControlState {
        frame_length: fl,
        exposure: exposure.round_down(request.exposure, fl),
        analogue_gain: gain.round(request.analogue_gain),
        digital_gain: digital,
    }
}

/// One landed frame as the 3A sees it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameView {
    pub landing: Landing,
    /// The controls in effect on the frame.
    pub controls: ControlsAt,
    /// What the sensor will have once every write issued so far lands
    /// ([`ControlLedger::latest_commanded`]): the AE's E_cmd, so frames in
    /// flight never cause a second reaction.
    pub commanded: ControlState,
    /// The statistics may feed the 3A: usable after the clock and the
    /// controls confident.
    pub usable: bool,
    /// The line time in use on this frame: the sensor file's until the
    /// clock has measured it, then the measured one ([`FrameClock`] holds
    /// it; the 3A reads it here).
    pub line_time: LineTime,
}

/// What the scheduler has done since the stream started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ControlCounters {
    /// Calls submitted.
    pub calls: u64,
    /// Windows whose batch was ready after D and moved to the next SOF.
    pub deferred: u64,
    /// Windows opened while the previous call still ran.
    pub busy: u64,
    /// Calls that ended after D.
    pub uncertain: u64,
    /// Calls the driver refused.
    pub failed: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Window {
    frame: FrameIndex,
    sof: Timestamp,
    deadline: Timestamp,
    period_ns: u64,
    issued: bool,
}

/// The ledger's frame lengths, with one hypothesis per frame the newest
/// open frame-length write may have landed on.
struct LedgerLengths<'a> {
    ledger: &'a ControlLedger,
    open: Option<(u64, FrameIndex, FrameIndex)>,
}

impl FrameLengths for LedgerLengths<'_> {
    fn hypotheses(&self) -> u8 {
        self.open.map_or(1, |(_, first, last)| {
            (last.get() - first.get() + 1).min(u64::from(MAX_HYPOTHESES)) as u8
        })
    }

    fn length(&self, frame: FrameIndex, hypothesis: u8) -> Lines {
        let at = self
            .open
            .map(|(id, first, _)| (id, first.plus(u64::from(hypothesis))));
        self.ledger.frame_length_under(frame, at)
    }
}

/// The sensor's controls over one stream: the frame clock, the ledger and
/// the write window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensorControl {
    frame_length: FrameLengthRange,
    exposure: ExposureRange,
    gain: GainRange,
    deadline: Fraction,
    clock: FrameClock,
    ledger: ControlLedger,
    wanted: ControlState,
    window: Option<Window>,
    /// The running call: record id, its window's deadline and period.
    running: Option<(u64, Timestamp, u64)>,
    /// The newest frame landed.
    landed: Option<FrameIndex>,
    /// The newest start of frame, kept until its window is located.
    last_sof: Option<Timestamp>,
    /// Refused calls since the last call that ended.
    refused_in_row: u8,
    controls_failed: bool,
    /// No frame_sync: windows open when a buffer is dequeued (F15).
    window_at_dequeue: bool,
    /// How many frames before a window the frame it waits for is: 1, or
    /// what the newest request said (the frames between its frame and its
    /// window after dropped frames, one more when it was ready after the
    /// window's deadline).
    behind: u64,
    /// Frames landed without statistics (dropped before the GPU) since the
    /// newest request.
    dropping: bool,
    counters: ControlCounters,
}

impl SensorControl {
    /// Controls for a stream of `mode`, which starts with `initial`
    /// (clamped to the file) written before STREAMON, the digital gain at
    /// the driver's default.
    pub fn new(sensor: &SensorDescription, mode: &Mode, initial: Request) -> SensorControl {
        let digital = sensor.digital_gain().driver_default();
        SensorControl::with_digital_gain(sensor, mode, initial, digital)
    }

    /// [`SensorControl::new`] with the digital gain at `digital` from the
    /// start (written before STREAMON with the others).
    pub fn with_digital_gain(
        sensor: &SensorDescription,
        mode: &Mode,
        initial: Request,
        digital: GainCode,
    ) -> SensorControl {
        let (frame_length, exposure, gain) = (
            mode.frame_length(),
            mode.exposure(),
            *sensor.analogue_gain(),
        );
        let wanted = clamp(frame_length, exposure, &gain, initial, digital);
        SensorControl {
            frame_length,
            exposure,
            gain,
            deadline: sensor.latch().deadline_fraction(),
            clock: FrameClock::new(mode.line_time()),
            ledger: ControlLedger::new(wanted, sensor.delays()),
            wanted,
            window: None,
            running: None,
            landed: None,
            last_sof: None,
            refused_in_row: 0,
            controls_failed: false,
            window_at_dequeue: false,
            behind: 1,
            dropping: false,
            counters: ControlCounters::default(),
        }
    }

    /// The stream has no frame_sync (F15): each start of frame is a
    /// dequeued buffer's, given when the buffer is dequeued, after its
    /// frame's deadline. Its window still writes, and every write is
    /// uncertain by one frame at least.
    pub fn set_window_at_dequeue(&mut self, on: bool) {
        self.window_at_dequeue = on;
    }

    /// `request` within the sensor file's limits, with the digital gain
    /// wanted now.
    pub fn clamp(&self, request: Request) -> ControlState {
        clamp(
            self.frame_length,
            self.exposure,
            &self.gain,
            request,
            self.wanted.digital_gain,
        )
    }

    /// The controls wanted from now on; written at the next window.
    pub fn request(&mut self, request: Request) {
        self.wanted = self.clamp(request);
    }

    /// The digital gain code wanted from now on; written at the next
    /// window with the other controls, when it is not what the sensor has.
    pub fn set_digital_gain(&mut self, code: GainCode) {
        self.wanted.digital_gain = code;
    }

    pub const fn wanted(&self) -> ControlState {
        self.wanted
    }

    pub const fn clock(&self) -> &FrameClock {
        &self.clock
    }

    pub const fn ledger(&self) -> &ControlLedger {
        &self.ledger
    }

    pub const fn counters(&self) -> ControlCounters {
        self.counters
    }

    /// Two calls in a row were refused: no call is written any more on this
    /// stream, and the 3A holds.
    pub const fn controls_failed(&self) -> bool {
        self.controls_failed
    }

    fn lengths<'a>(ledger: &'a ControlLedger, clock: &FrameClock) -> LedgerLengths<'a> {
        let after = clock.anchor().map_or(FrameIndex::ZERO, |(k, _)| k);
        LedgerLengths {
            ledger,
            open: ledger.unresolved_frame_length(after),
        }
    }

    /// Lands a frame's buffer timestamp; `None` when the clock refuses it.
    pub fn on_frame(&mut self, ts: Timestamp) -> Option<FrameView> {
        let lengths = Self::lengths(&self.ledger, &self.clock);
        let open = lengths.open;
        let landing = self.clock.land(ts, &lengths)?;
        if let (Some((id, first, _)), Some((lo, hi)), false) =
            (open, landing.fits, landing.reanchored)
        {
            self.ledger.resolve_frame_length(
                id,
                first.plus(u64::from(lo)),
                first.plus(u64::from(hi)),
            );
        }
        self.landed = self.landed.max(Some(landing.frame));
        let controls = self.ledger.state_at(landing.frame);
        Some(FrameView {
            landing,
            controls,
            commanded: self.ledger.latest_commanded(),
            usable: landing.stats_usable && controls.confident,
            line_time: self.clock.line_time(),
        })
    }

    /// Lands a frame the daemon dropped before the GPU (no statistics come
    /// for it); `None` when the clock refuses it. The next request may
    /// trail by several frames and is written as it is.
    pub fn on_dropped_frame(&mut self, ts: Timestamp) -> Option<FrameView> {
        let view = self.on_frame(ts)?;
        self.dropping = true;
        Some(view)
    }

    /// A frame started at `sof`; returns the call to submit now, if any.
    pub fn on_start_of_frame(&mut self, sof: Timestamp, now: Timestamp) -> Option<ControlBatch> {
        self.last_sof = Some(sof);
        self.window = self.open(sof);
        if self.running.is_some() && self.window.is_some() {
            self.counters.busy += 1;
        }
        self.issue(now)
    }

    /// The window of the frame that started at `sof`, if the clock places it.
    fn open(&self, sof: Timestamp) -> Option<Window> {
        let lengths = Self::lengths(&self.ledger, &self.clock);
        self.clock.locate(sof, &lengths).map(|frame| {
            let lines = self.ledger.state_at(frame).state.frame_length;
            let period_ns = self.clock.line_time().lines_ns(lines);
            Window {
                frame,
                sof,
                deadline: sof.plus_ns(self.deadline.of_ns(period_ns)),
                period_ns,
                issued: false,
            }
        })
    }

    /// A request was made after a frame landed; returns the call to submit
    /// now, if any: only in a window that opened after that frame (its
    /// statistics came after the next start of frame), with no call
    /// running. A batch ready after D moves whole to the next SOF, which
    /// writes it at once (it does not wait for the frame before it).
    pub fn on_request_ready(&mut self, now: Timestamp) -> Option<ControlBatch> {
        if self.window.is_none() {
            // The start of frame came before the clock had an anchor.
            self.window = self.last_sof.and_then(|sof| self.open(sof));
        }
        let w = self.window?;
        let landed = self.landed.filter(|&landed| w.frame > landed)?;
        // Without frame_sync every window is past its deadline: those
        // windows keep waiting for the frame before them.
        let late = now > w.deadline && !self.window_at_dequeue;
        // Frames dropped before this one: the statistics trail for good and
        // the window takes them as they are. Otherwise (a pass that ran long
        // once) it waits for the frame before it, whose statistics come.
        let trailing = std::mem::take(&mut self.dropping);
        let gap = if trailing {
            w.frame.get() - landed.get()
        } else {
            1
        };
        self.behind = gap + u64::from(late);
        self.issue(now)
    }

    /// The frames a call that ended at `end` may land late by.
    fn slip(&self, end: Timestamp, deadline: Timestamp, period_ns: u64) -> u8 {
        let slip = if end <= deadline {
            0
        } else {
            let late = end.ns_since(deadline);
            (1 + late / period_ns.max(1)).min(u64::from(u8::MAX)) as u8
        };
        // Without frame_sync every write is uncertain by one frame at
        // least: the window's start is a buffer's, not the latch's.
        if self.window_at_dequeue {
            slip.max(1)
        } else {
            slip
        }
    }

    /// The running call ended; returns the call to submit now, if any.
    pub fn on_call_done(&mut self, span: CallSpan, now: Timestamp) -> Option<ControlBatch> {
        self.refused_in_row = 0;
        if let Some((id, deadline, period_ns)) = self.running.take() {
            let slip = self.slip(span.end, deadline, period_ns);
            self.counters.uncertain += u64::from(slip > 0);
            self.ledger.settle(id, span, slip);
        }
        self.issue(now)
    }

    /// The running call was refused by the driver, which wrote `applied`
    /// (any errno). The controls it wrote land as in a call that ended; the
    /// others are written again at the next window (uncertain meanwhile
    /// when they may have been written); a second refusal in a row sets
    /// [`Self::controls_failed`].
    pub fn on_call_failed(&mut self, span: CallSpan, applied: Applied) {
        if let Some((id, deadline, period_ns)) = self.running.take() {
            let slip = self.slip(span.end, deadline, period_ns);
            self.ledger.fail(id, span, applied, slip);
            self.counters.failed += 1;
            self.refused_in_row = self.refused_in_row.saturating_add(1);
            self.controls_failed |= self.refused_in_row >= 2;
        }
    }

    fn issue(&mut self, now: Timestamp) -> Option<ControlBatch> {
        let w = self.window.filter(|w| !w.issued)?;
        if self.running.is_some() || self.controls_failed {
            return None;
        }
        // The frame the window waits for has not landed: its request may
        // still come (on_request_ready). After a late or trailing request it
        // would come after this window's deadline too: the window writes
        // what is wanted now.
        let previous_landed = w.frame == FrameIndex::ZERO
            || self
                .landed
                .is_some_and(|landed| landed.plus(self.behind) >= w.frame);
        if !previous_landed {
            return None;
        }
        let batch = self.plan(w.frame);
        if batch.is_empty() {
            return None;
        }
        // Without frame_sync every frame-length write is uncertain: a second
        // one waits until the clock has placed the first, or the clock
        // would guess the older one's landing frame.
        if self.window_at_dequeue
            && batch.get(Control::FrameLength).is_some()
            && Self::lengths(&self.ledger, &self.clock).open.is_some()
        {
            self.counters.deferred += 1;
            return None;
        }
        // A window opened at dequeue is past its deadline by construction:
        // its call goes out, uncertain (on_call_done).
        if now > w.deadline && !self.window_at_dequeue {
            self.counters.deferred += 1;
            self.window = None;
            return None;
        }
        let id = self.ledger.record(w.frame, w.sof, batch);
        self.running = Some((id, w.deadline, w.period_ns));
        self.window = Some(Window { issued: true, ..w });
        self.behind = 1;
        self.counters.calls += 1;
        Some(batch)
    }

    /// The call that moves the sensor toward the wanted controls from the
    /// window of frame `issue`, keeping exposure ≤ frame length − margin on
    /// every frame under every landing the ledger allows.
    fn plan(&self, issue: FrameIndex) -> ControlBatch {
        let commanded = self.ledger.latest_commanded();
        let wanted = self.wanted;
        let margin = self.exposure.margin().get();
        let fl_land = issue.plus(self.ledger.delay(Control::FrameLength));
        let e_land = issue.plus(self.ledger.delay(Control::Exposure));

        let most_exposure = self.ledger.most_from(Control::Exposure, fl_land, None);
        let legal = self.frame_length.round_up(most_exposure + margin);
        // A shortening the exposure in effect forbids waits whole: no
        // frame length in between, one change.
        let frame_length = if wanted.frame_length >= legal {
            wanted.frame_length
        } else {
            commanded.frame_length.max(legal)
        };
        let fl_write = ControlWrite::FrameLength(frame_length);
        // A refused write leaves its control unknown: written again.
        let doubtful = |c| self.ledger.doubtful(c);
        let extra = (frame_length != commanded.frame_length || doubtful(Control::FrameLength))
            .then_some((fl_write, fl_land));
        let least_fl = self.ledger.least_from(Control::FrameLength, e_land, extra);
        let exposure = self
            .exposure
            .round_down(wanted.exposure.get(), Lines::saturating(least_fl));

        let mut batch = ControlBatch::new();
        let fl = extra.map(|(w, _)| w);
        let e = (exposure != commanded.exposure || doubtful(Control::Exposure))
            .then_some(ControlWrite::Exposure(exposure));
        let g = (wanted.analogue_gain != commanded.analogue_gain
            || doubtful(Control::AnalogueGain))
        .then_some(ControlWrite::AnalogueGain(wanted.analogue_gain));
        // The digital gain goes with the analogue gain, after it: both
        // have the same delay, so the AE's compensation lands with it.
        let d = (wanted.digital_gain != commanded.digital_gain || doubtful(Control::DigitalGain))
            .then_some(ControlWrite::DigitalGain(wanted.digital_gain));
        let order = if frame_length > commanded.frame_length {
            [fl, e, g, d]
        } else {
            [e, g, d, fl]
        };
        for w in order.into_iter().flatten() {
            batch.push(w);
        }
        batch
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::CallSpan;

    const PERIOD: u64 = 35_000_000;

    fn control() -> SensorControl {
        let sensor = crate::shipped_ov08x40();
        let mode = sensor.modes()[0].clone();
        SensorControl::new(
            &sensor,
            &mode,
            Request {
                frame_length: 2500,
                exposure: 1000,
                analogue_gain: 128,
            },
        )
    }

    fn t(ns: u64) -> Timestamp {
        Timestamp::from_ns(ns)
    }

    /// Lands frames 0..=k at the nominal period.
    fn land_to(c: &mut SensorControl, k: u64) {
        for i in 0..=k {
            assert!(c.on_frame(t(1_000_000 + i * PERIOD)).is_some());
        }
    }

    #[test]
    fn one_call_per_window_and_none_after_the_deadline() {
        let mut c = control();
        land_to(&mut c, 3);
        c.request(Request {
            frame_length: 2500,
            exposure: 2000,
            analogue_gain: 256,
        });
        let sof = t(1_000_000 + 4 * PERIOD);
        // Ready after D = 17.5 ms: moves whole to the next SOF.
        assert_eq!(c.on_start_of_frame(sof, sof.plus_ns(17_600_000)), None);
        assert_eq!(c.counters().deferred, 1);
        assert!(c.on_frame(sof).is_some());
        let sof = sof.plus_ns(PERIOD);
        let b = c.on_start_of_frame(sof, sof.plus_ns(100_000));
        assert_eq!(b.map(|b| b.len()), Some(2));
        // Same window, call done: nothing more in this frame.
        let span = CallSpan {
            start: sof.plus_ns(100_000),
            end: sof.plus_ns(600_000),
        };
        assert_eq!(c.on_call_done(span, span.end), None);
        assert_eq!(c.counters().calls, 1);
        assert_eq!(c.counters().uncertain, 0);
        // The controls land on issue + 2.
        let r = c
            .ledger()
            .get(0)
            .copied()
            .unwrap_or_else(|| panic!("record"));
        assert!(r.certain());
        assert_eq!(r.issue, FrameIndex::new(5));
        assert_eq!(
            c.ledger().state_at(FrameIndex::new(7)).state.exposure.get(),
            2000
        );
        // Frame 5's view: the old exposure in effect, the new one commanded.
        let v = c.on_frame(sof).unwrap_or_else(|| panic!("frame 5"));
        assert_eq!(v.controls.state.exposure.get(), 1000);
        assert_eq!(v.commanded.exposure.get(), 2000);
    }

    /// `digital-gain` (lot L10): a new code is written in the call of the
    /// analogue gain, after it, and lands with it; the same code is not
    /// written again. A stream started at a code has it as written.
    #[test]
    fn the_digital_gain_goes_with_the_analogue_gain() {
        let mut c = control();
        assert_eq!(c.wanted().digital_gain.get(), 2560);
        land_to(&mut c, 3);
        c.request(Request {
            frame_length: 2500,
            exposure: 1000,
            analogue_gain: 320,
        });
        c.set_digital_gain(GainCode::new(1024).unwrap_or_else(|e| panic!("{e}")));
        let sof = t(1_000_000 + 4 * PERIOD);
        let b = c
            .on_start_of_frame(sof, sof.plus_ns(100_000))
            .unwrap_or_else(|| panic!("a call"));
        assert_eq!(b.len(), 2);
        assert_eq!(b.position(Control::AnalogueGain), Some(0));
        assert_eq!(b.position(Control::DigitalGain), Some(1));
        assert_eq!(b.get(Control::DigitalGain).map(|w| w.raw()), Some(1024));
        let span = CallSpan {
            start: sof.plus_ns(100_000),
            end: sof.plus_ns(600_000),
        };
        assert_eq!(c.on_call_done(span, span.end), None);
        // Both land on issue + the analogue gain's delay.
        let landed = c.ledger().state_at(FrameIndex::new(6)).state;
        assert_eq!(
            (landed.analogue_gain.get(), landed.digital_gain.get()),
            (320, 1024)
        );
        let before = c.ledger().state_at(FrameIndex::new(5)).state;
        assert_eq!(
            (before.analogue_gain.get(), before.digital_gain.get()),
            (128, 2560)
        );
        // Nothing new: no call.
        assert!(c.on_frame(sof).is_some());
        c.set_digital_gain(GainCode::new(1024).unwrap_or_else(|e| panic!("{e}")));
        let sof = sof.plus_ns(PERIOD);
        assert_eq!(c.on_start_of_frame(sof, sof.plus_ns(100_000)), None);

        let sensor = crate::shipped_ov08x40();
        let mode = sensor.modes()[0].clone();
        let unity = sensor.digital_gain().unity();
        let started = SensorControl::with_digital_gain(
            &sensor,
            &mode,
            Request {
                frame_length: 2500,
                exposure: 1000,
                analogue_gain: 128,
            },
            unity,
        );
        assert_eq!(started.wanted().digital_gain, unity);
        assert_eq!(started.ledger().latest_commanded().digital_gain, unity);
    }

    #[test]
    fn a_call_ending_after_the_deadline_is_uncertain() {
        let mut c = control();
        land_to(&mut c, 3);
        c.request(Request {
            frame_length: 2500,
            exposure: 2000,
            analogue_gain: 128,
        });
        let sof = t(1_000_000 + 4 * PERIOD);
        assert!(c.on_start_of_frame(sof, sof).is_some());
        let span = CallSpan {
            start: sof,
            end: sof.plus_ns(30_000_000),
        };
        let _ = c.on_call_done(span, span.end);
        assert_eq!(c.counters().uncertain, 1);
        assert!(!c.ledger().state_at(FrameIndex::new(6)).confident);
        // Lands on 6 or 7: frame 6 may have either value, 7 has the new.
        assert!(c.ledger().state_at(FrameIndex::new(7)).confident);
        assert_eq!(
            c.ledger().state_at(FrameIndex::new(7)).state.exposure.get(),
            2000
        );
    }

    #[test]
    fn lengthening_writes_frame_length_first_shortening_waits_for_exposure() {
        let mut c = control();
        land_to(&mut c, 3);
        // Frame 4 starts a period after frame 3; later frames follow the
        // frame lengths in effect.
        let mut k = (4, t(1_000_000 + 4 * PERIOD));
        let call = |c: &mut SensorControl, k: &mut (u64, Timestamp)| {
            let sof = k.1;
            let b = c.on_start_of_frame(sof, sof);
            if b.is_some() {
                let span = CallSpan {
                    start: sof,
                    end: sof.plus_ns(500_000),
                };
                let _ = c.on_call_done(span, span.end);
            }
            // The frame lands before the next one starts.
            assert!(c.on_frame(sof).is_some());
            let lines = c.ledger().state_at(FrameIndex::new(k.0)).state.frame_length;
            *k = (k.0 + 1, sof.plus_ns(14_000 * u64::from(lines.get())));
            b
        };
        c.request(Request {
            frame_length: 4760,
            exposure: 4756,
            analogue_gain: 128,
        });
        let b = call(&mut c, &mut k).unwrap_or_else(|| panic!("a call"));
        assert_eq!(b.position(Control::FrameLength), Some(0));
        assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(4756));
        // Back down: exposure first; the frame length waits until the
        // shorter exposure has landed.
        c.request(Request {
            frame_length: 2500,
            exposure: 1000,
            analogue_gain: 128,
        });
        let b = call(&mut c, &mut k).unwrap_or_else(|| panic!("a call"));
        assert_eq!(b.position(Control::Exposure), Some(0));
        assert_eq!(b.get(Control::FrameLength), None);
        let b = call(&mut c, &mut k).unwrap_or_else(|| panic!("a call"));
        assert_eq!(b.get(Control::FrameLength).map(|w| w.raw()), Some(2500));
        assert_eq!(call(&mut c, &mut k), None);

        // From a long frame whose exposure leaves room: the frame length
        // still waits whole (no 4292 in between), then changes once.
        c.request(Request {
            frame_length: 4760,
            exposure: 4286,
            analogue_gain: 128,
        });
        while call(&mut c, &mut k).is_some() {}
        c.request(Request {
            frame_length: 2500,
            exposure: 2143,
            analogue_gain: 128,
        });
        let b = call(&mut c, &mut k).unwrap_or_else(|| panic!("a call"));
        assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(2143));
        assert_eq!(b.get(Control::FrameLength), None);
        let b = call(&mut c, &mut k).unwrap_or_else(|| panic!("a call"));
        assert_eq!(b.get(Control::FrameLength).map(|w| w.raw()), Some(2500));
    }

    fn request(exposure: u32) -> Request {
        Request {
            frame_length: 2500,
            exposure,
            analogue_gain: 128,
        }
    }

    /// P31: `on_request_ready` writes inside an open window that opened
    /// after the frame landed, with no call running; nothing otherwise.
    #[test]
    fn a_request_ready_writes_at_once_inside_an_open_window_only() {
        let mut c = control();
        land_to(&mut c, 3);
        // Frame 4 starts before frame 3's statistics made a request: the
        // window waits for frame 3, which landed, so nothing to write yet.
        let sof = t(1_000_000 + 4 * PERIOD);
        assert_eq!(c.on_start_of_frame(sof, sof.plus_ns(100_000)), None);
        c.request(request(2000));
        let b = c.on_request_ready(sof.plus_ns(1_000_000));
        assert_eq!(b.map(|b| b.len()), Some(1));
        // A call runs: nothing more.
        c.request(request(2100));
        assert_eq!(c.on_request_ready(sof.plus_ns(2_000_000)), None);
        let span = CallSpan {
            start: sof.plus_ns(1_000_000),
            end: sof.plus_ns(1_500_000),
        };
        // The window is spent: one call per window.
        assert_eq!(c.on_call_done(span, span.end), None);
        assert_eq!(c.on_request_ready(sof.plus_ns(3_000_000)), None);
        // Frame 4 lands during its own window: its request waits for the
        // next start of frame.
        assert!(c.on_frame(sof).is_some());
        let sof5 = sof.plus_ns(PERIOD);
        c.request(request(2200));
        assert_eq!(c.on_request_ready(sof.plus_ns(5_000_000)), None);
        // Window 5 opens before frame 4's request; after D it defers.
        let b = c.on_start_of_frame(sof5, sof5.plus_ns(100_000));
        assert_eq!(b.map(|b| b.len()), Some(1));
        let span = CallSpan {
            start: sof5.plus_ns(100_000),
            end: sof5.plus_ns(500_000),
        };
        assert_eq!(c.on_call_done(span, span.end), None);
        let sof6 = sof5.plus_ns(PERIOD);
        // Frame 6 starts before frame 5 lands: held even with a request
        // pending; then frame 5 lands and the request is ready after D:
        // deferred whole.
        c.request(request(2300));
        assert_eq!(c.on_start_of_frame(sof6, sof6.plus_ns(100_000)), None);
        let v = c.on_frame(sof5).unwrap_or_else(|| panic!("frame 5"));
        assert_eq!(v.landing.frame, FrameIndex::new(5));
        let deferred = c.counters().deferred;
        assert_eq!(c.on_request_ready(sof6.plus_ns(17_600_000)), None);
        assert_eq!(c.counters().deferred, deferred + 1);
        assert_eq!(c.counters().calls, 2);
    }

    /// When every frame's statistics land after the next frame's
    /// deadline (the GPU work of 3852x2176 ends 25 ms after the start of
    /// frame), each late request is written at the start of the next window,
    /// one call a frame, and lands exactly where the ledger says.
    #[test]
    fn requests_late_every_frame_are_written_at_the_next_window() {
        let mut c = control();
        land_to(&mut c, 3);
        let sof = |k: u64| t(1_000_000 + k * PERIOD);
        // Window 4 opens with nothing wanted; frame 3 landed before it.
        assert_eq!(c.on_start_of_frame(sof(4), sof(4).plus_ns(200_000)), None);
        c.request(request(2000));
        // Frame 3's request is ready after D: deferred whole.
        assert_eq!(c.on_request_ready(sof(4).plus_ns(25_000_000)), None);
        assert_eq!(c.counters().deferred, 1);
        for k in 5..=14u64 {
            // Frame k - 1 has not landed: the late request goes out at once.
            let b = c
                .on_start_of_frame(sof(k), sof(k).plus_ns(200_000))
                .unwrap_or_else(|| panic!("a call at the start of frame {k}"));
            let exposure = 2000 + 50 * (k as u32 - 5);
            assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(exposure));
            let span = CallSpan {
                start: sof(k).plus_ns(200_000),
                end: sof(k).plus_ns(700_000),
            };
            assert_eq!(c.on_call_done(span, span.end), None);
            // Frame k - 1 lands 25 ms into frame k: its request waits for
            // the next window, written or not.
            let v = c
                .on_frame(sof(k - 1))
                .unwrap_or_else(|| panic!("frame {}", k - 1));
            assert_eq!(v.landing.frame, FrameIndex::new(k - 1));
            c.request(request(exposure + 50));
            assert_eq!(c.on_request_ready(sof(k).plus_ns(25_000_000)), None);
        }
        assert_eq!(c.counters().calls, 10);
        assert_eq!(c.counters().deferred, 1);
        assert_eq!(c.counters().uncertain, 0);
        // Each call is recorded on its window's frame and lands on issue + 2.
        for i in 0..10u64 {
            let r = c
                .ledger()
                .get(i)
                .copied()
                .unwrap_or_else(|| panic!("record {i}"));
            assert!(r.certain());
            assert_eq!(r.issue, FrameIndex::new(5 + i));
            let at = c.ledger().state_at(FrameIndex::new(7 + i));
            assert!(at.confident);
            assert_eq!(at.state.exposure.get(), 2000 + 50 * i as u32);
        }
    }

    /// Statistics that trail by several frames after dropped frames
    /// (a GPU slower than the sensor, the frames between landed without
    /// statistics) are written at the next window's start when the request
    /// is late, at once when it is not; the windows between wait for the
    /// next request. Without a dropped frame the window waits as before.
    #[test]
    fn requests_trailing_by_several_frames_are_written() {
        let mut c = control();
        land_to(&mut c, 3);
        let sof = |k: u64| t(1_000_000 + k * PERIOD);
        // Windows 4 to 8 open while frame 4 is on the GPU: nothing wanted.
        for k in 4..=8 {
            assert_eq!(c.on_start_of_frame(sof(k), sof(k).plus_ns(200_000)), None);
        }
        // Frame 4 lands 5 ms into window 8, no frame dropped before it: the
        // windows wait for the frame before them.
        assert!(c.on_frame(sof(4)).is_some());
        c.request(request(2000));
        assert_eq!(c.on_request_ready(sof(8).plus_ns(5_000_000)), None);
        for k in 9..=12 {
            assert_eq!(c.on_start_of_frame(sof(k), sof(k).plus_ns(200_000)), None);
        }
        assert_eq!(c.counters().calls, 0);
        // Frames 5 to 7 were dropped: they land with frame 8, 25 ms into
        // window 12, after its deadline. Deferred whole, then written at
        // the start of window 13.
        for k in 5..=7 {
            assert!(c.on_dropped_frame(sof(k)).is_some());
        }
        assert!(c.on_frame(sof(8)).is_some());
        c.request(request(2100));
        assert_eq!(c.on_request_ready(sof(12).plus_ns(25_000_000)), None);
        assert_eq!(c.counters().deferred, 1);
        let b = c
            .on_start_of_frame(sof(13), sof(13).plus_ns(200_000))
            .unwrap_or_else(|| panic!("a call at the start of window 13"));
        assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(2100));
        let span = CallSpan {
            start: sof(13).plus_ns(200_000),
            end: sof(13).plus_ns(700_000),
        };
        assert_eq!(c.on_call_done(span, span.end), None);
        for k in 14..=16 {
            assert_eq!(c.on_start_of_frame(sof(k), sof(k).plus_ns(200_000)), None);
        }
        // Frames 9 to 11 were dropped: they land with frame 12, 5 ms into
        // window 16, before its deadline: written at once.
        for k in 9..=11 {
            assert!(c.on_dropped_frame(sof(k)).is_some());
        }
        assert!(c.on_frame(sof(12)).is_some());
        c.request(request(2200));
        let b = c
            .on_request_ready(sof(16).plus_ns(5_000_000))
            .unwrap_or_else(|| panic!("a call in window 16"));
        assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(2200));
        let span = CallSpan {
            start: sof(16).plus_ns(5_000_000),
            end: sof(16).plus_ns(5_500_000),
        };
        assert_eq!(c.on_call_done(span, span.end), None);
        // Each call is recorded on its window's frame and lands on issue + 2.
        assert_eq!(c.counters().calls, 2);
        assert_eq!(c.counters().deferred, 1);
        assert_eq!(c.counters().uncertain, 0);
        let issue = |i: u64| c.ledger().get(i).map(|r| r.issue);
        assert_eq!(
            [issue(0), issue(1)],
            [Some(FrameIndex::new(13)), Some(FrameIndex::new(16))]
        );
        for (frame, exposure) in [(15, 2100), (18, 2200)] {
            let at = c.ledger().state_at(FrameIndex::new(frame));
            assert!(at.confident);
            assert_eq!(at.state.exposure.get(), exposure);
        }
    }

    /// A request that trails by two frames because one pass ran
    /// long (no frame dropped) is not written: the window waits for the
    /// frame before it, whose statistics come before the deadline and are
    /// written at once.
    #[test]
    fn a_fresher_request_in_the_window_is_written_instead_of_a_trailing_one() {
        let mut c = control();
        land_to(&mut c, 3);
        let sof = |k: u64| t(1_000_000 + k * PERIOD);
        assert_eq!(c.on_start_of_frame(sof(4), sof(4).plus_ns(200_000)), None);
        assert_eq!(c.on_start_of_frame(sof(5), sof(5).plus_ns(200_000)), None);
        // Frame 4 lands 2 ms into window 6, frame 5 lands 5 ms into it.
        assert_eq!(c.on_start_of_frame(sof(6), sof(6).plus_ns(200_000)), None);
        assert!(c.on_frame(sof(4)).is_some());
        c.request(request(2000));
        assert_eq!(c.on_request_ready(sof(6).plus_ns(2_000_000)), None);
        assert!(c.on_frame(sof(5)).is_some());
        c.request(request(2100));
        let b = c
            .on_request_ready(sof(6).plus_ns(5_000_000))
            .unwrap_or_else(|| panic!("a call in window 6"));
        assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(2100));
        assert_eq!(c.counters().calls, 1);
        assert_eq!(c.counters().deferred, 0);
    }

    /// P31: a refused call leaves `latest_commanded()` at the last certain
    /// state, clouds the frames it may have reached, is written again at the
    /// next window, and two refusals in a row stop the writes.
    #[test]
    fn a_refused_call_is_uncertain_and_written_again() {
        let mut c = control();
        land_to(&mut c, 3);
        let before = c.ledger().latest_commanded();
        c.request(request(2000));
        let sof = t(1_000_000 + 4 * PERIOD);
        assert!(c.on_start_of_frame(sof, sof).is_some());
        let span = CallSpan {
            start: sof,
            end: sof.plus_ns(400_000),
        };
        c.on_call_failed(span, Applied::Unknown);
        assert_eq!(c.ledger().latest_commanded(), before);
        assert_eq!(c.counters().failed, 1);
        assert!(!c.controls_failed());
        // Frames from issue + delay on may hold the refused value.
        assert!(!c.ledger().state_at(FrameIndex::new(6)).confident);
        assert!(!c.ledger().state_at(FrameIndex::new(9)).confident);
        assert!(c.ledger().state_at(FrameIndex::new(5)).confident);
        // Written again at the next window, whole.
        assert!(c.on_frame(sof).is_some());
        let sof5 = sof.plus_ns(PERIOD);
        let b = c
            .on_start_of_frame(sof5, sof5)
            .unwrap_or_else(|| panic!("re-issued"));
        assert_eq!(b.get(Control::Exposure).map(|w| w.raw()), Some(2000));
        let span = CallSpan {
            start: sof5,
            end: sof5.plus_ns(400_000),
        };
        assert_eq!(c.on_call_done(span, span.end), None);
        assert_eq!(c.ledger().latest_commanded().exposure.get(), 2000);
        // Certain again from the new write's landing on.
        assert!(!c.ledger().state_at(FrameIndex::new(6)).confident);
        assert!(c.ledger().state_at(FrameIndex::new(7)).confident);
        assert_eq!(
            c.ledger().state_at(FrameIndex::new(7)).state.exposure.get(),
            2000
        );

        // Two refusals in a row: no more calls.
        assert!(c.on_frame(sof5).is_some());
        c.request(request(3000));
        let mut sof = sof5;
        for k in 6..=7 {
            sof = sof.plus_ns(PERIOD);
            assert!(c.on_start_of_frame(sof, sof).is_some(), "frame {k}");
            c.on_call_failed(
                CallSpan {
                    start: sof,
                    end: sof.plus_ns(400_000),
                },
                Applied::Unknown,
            );
            assert!(c.on_frame(sof).is_some());
        }
        assert!(c.controls_failed());
        assert_eq!(c.ledger().latest_commanded().exposure.get(), 2000);
        sof = sof.plus_ns(PERIOD);
        assert_eq!(c.on_start_of_frame(sof, sof), None);
        assert_eq!(c.counters().failed, 3);
    }

    /// M9: a call refused at validation (V4L2 error_idx = count) wrote
    /// nothing: it leaves no trace, every frame stays confident on the
    /// older values, and it is written again whole. A call refused after a
    /// prefix lands the prefix and doubts only the rest.
    #[test]
    fn a_refused_call_lands_what_it_wrote() {
        assert_eq!(Applied::from_error_idx(2, 2), Applied::Nothing);
        assert_eq!(Applied::from_error_idx(1, 2), Applied::Prefix(1));
        let wanted = Request {
            frame_length: 2500,
            exposure: 2000,
            analogue_gain: 256,
        };
        let sof = t(1_000_000 + 4 * PERIOD);
        let span = CallSpan {
            start: sof,
            end: sof.plus_ns(400_000),
        };

        // Nothing written.
        let mut c = control();
        land_to(&mut c, 3);
        let before = c.ledger().latest_commanded();
        c.request(wanted);
        let b = c
            .on_start_of_frame(sof, sof)
            .unwrap_or_else(|| panic!("call"));
        assert_eq!(b.len(), 2);
        c.on_call_failed(span, Applied::Nothing);
        assert_eq!(c.counters().failed, 1);
        assert_eq!(c.ledger().latest_commanded(), before);
        for control in [Control::Exposure, Control::AnalogueGain] {
            assert!(!c.ledger().doubtful(control));
        }
        for k in 5..=9 {
            let at = c.ledger().state_at(FrameIndex::new(k));
            assert!(at.confident, "frame {k}");
            assert_eq!(at.state, before);
        }
        assert!(c.on_frame(sof).is_some());
        let sof5 = sof.plus_ns(PERIOD);
        let again = c
            .on_start_of_frame(sof5, sof5)
            .unwrap_or_else(|| panic!("re-issued"));
        assert_eq!(again, b);

        // The first control written (exposure, as the call orders it when
        // the frame does not lengthen), the gain unknown.
        let mut c = control();
        land_to(&mut c, 3);
        c.request(wanted);
        let b = c
            .on_start_of_frame(sof, sof)
            .unwrap_or_else(|| panic!("call"));
        assert_eq!(b.position(Control::Exposure), Some(0));
        c.on_call_failed(span, Applied::Prefix(1));
        assert!(!c.ledger().doubtful(Control::Exposure));
        assert!(c.ledger().doubtful(Control::AnalogueGain));
        assert_eq!(c.ledger().latest_commanded().exposure.get(), 2000);
        assert_eq!(c.ledger().latest_commanded().analogue_gain.get(), 128);
        // Exposure lands on issue + 2 for sure; the gain clouds the frames.
        let at = c.ledger().state_at(FrameIndex::new(6));
        assert_eq!(at.state.exposure.get(), 2000);
        assert!(!at.confident);
        assert!(c.ledger().state_at(FrameIndex::new(5)).confident);
        // Only the gain goes again.
        assert!(c.on_frame(sof).is_some());
        let again = c
            .on_start_of_frame(sof5, sof5)
            .unwrap_or_else(|| panic!("re-issued"));
        assert_eq!(again.len(), 1);
        assert_eq!(again.get(Control::AnalogueGain).map(|w| w.raw()), Some(256));
    }
}
