//! The control ledger (design §4, O3): a ring of the last
//! [`LEDGER_SLOTS`] control writes, from which the controls in effect on
//! any frame follow.
//!
//! A write issued in frame i lands control c on frame i + delay(c). A call
//! is recorded when it is submitted, uncertain by [`PENDING_SLIP`] frame,
//! and settled when it ends: certain if it ended inside its window, else
//! uncertain by the frames whose deadline it passed. An uncertain write
//! lands somewhere in [i + delay, i + delay + slip]; on a frame inside that
//! window the value is the write's or an older one, and the frame is not
//! confident. Calls run one after another, so a newer write never lands
//! before an older one.
//!
//! A call the driver refused ([`ControlLedger::fail`]) says what it wrote
//! ([`Applied`], from V4L2's `error_idx`): nothing (refused at validation,
//! the call leaves no trace), a known prefix (those controls land as in a
//! call that ended), or an unknown prefix. Each control it may or may not
//! have written ("refused") may be in effect from its first landing frame
//! on, until a newer write of that control lands, so those frames are not
//! confident. A refused control does not count as commanded
//! ([`ControlLedger::latest_commanded`]) and stays doubtful
//! ([`ControlLedger::doubtful`]) until written again. Fixed size; no
//! allocation.

use crate::description::Delays;
use crate::units::{FrameIndex, GainCode, Lines, Timestamp};

/// Write records the ledger keeps; an older record folds into the base.
pub const LEDGER_SLOTS: usize = 32;
/// The slip of a call that is still running.
pub const PENDING_SLIP: u8 = 1;
/// The last landing frame of a refused call's controls: open-ended.
const NEVER_SETTLED: FrameIndex = FrameIndex::new(u64::MAX);

/// The controls the scheduler writes, in the order a lengthening call
/// writes them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Control {
    /// V4L2 VBLANK, held as the frame length in lines (height + VBLANK).
    FrameLength,
    /// V4L2 EXPOSURE, in lines.
    Exposure,
    /// V4L2 ANALOGUE_GAIN, a register code.
    AnalogueGain,
    /// V4L2 DIGITAL_GAIN, a register code: written only when the settings
    /// move it off the driver's default (`digital-gain = "unity"`, or back).
    DigitalGain,
}

/// Controls the ledger keeps.
pub const CONTROLS: usize = 4;

impl Control {
    pub const ALL: [Control; CONTROLS] = [
        Control::FrameLength,
        Control::Exposure,
        Control::AnalogueGain,
        Control::DigitalGain,
    ];

    pub const fn index(self) -> usize {
        match self {
            Control::FrameLength => 0,
            Control::Exposure => 1,
            Control::AnalogueGain => 2,
            Control::DigitalGain => 3,
        }
    }

    /// The control's delay from the sensor file. The digital gain takes
    /// the analogue gain's: the file has no delay of its own for it, and
    /// both are gain registers latched the same way.
    pub const fn delay(self, delays: &Delays) -> u64 {
        match self {
            Control::FrameLength => delays.vertical_blanking().get(),
            Control::Exposure => delays.exposure().get(),
            Control::AnalogueGain | Control::DigitalGain => delays.analogue_gain().get(),
        }
    }
}

/// The four controls' values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlState {
    pub frame_length: Lines,
    pub exposure: Lines,
    pub analogue_gain: GainCode,
    /// The sensor's digital gain code (the driver's default unless the
    /// settings move it).
    pub digital_gain: GainCode,
}

impl ControlState {
    /// One control's value as a number (lines or code).
    pub const fn raw(&self, control: Control) -> u32 {
        match control {
            Control::FrameLength => self.frame_length.get(),
            Control::Exposure => self.exposure.get(),
            Control::AnalogueGain => self.analogue_gain.get(),
            Control::DigitalGain => self.digital_gain.get(),
        }
    }

    /// One control's value as a write.
    pub const fn write(&self, control: Control) -> ControlWrite {
        match control {
            Control::FrameLength => ControlWrite::FrameLength(self.frame_length),
            Control::Exposure => ControlWrite::Exposure(self.exposure),
            Control::AnalogueGain => ControlWrite::AnalogueGain(self.analogue_gain),
            Control::DigitalGain => ControlWrite::DigitalGain(self.digital_gain),
        }
    }

    /// This state with `write` applied.
    pub const fn with(mut self, write: ControlWrite) -> ControlState {
        match write {
            ControlWrite::FrameLength(v) => self.frame_length = v,
            ControlWrite::Exposure(v) => self.exposure = v,
            ControlWrite::AnalogueGain(v) => self.analogue_gain = v,
            ControlWrite::DigitalGain(v) => self.digital_gain = v,
        }
        self
    }

    /// This state with `control` set to `value` (saturated to its type).
    pub(crate) fn with_raw(self, control: Control, value: u32) -> ControlState {
        self.with(self.write(control).with_raw(value))
    }
}

/// One control's new value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlWrite {
    FrameLength(Lines),
    Exposure(Lines),
    AnalogueGain(GainCode),
    DigitalGain(GainCode),
}

impl ControlWrite {
    pub const fn control(self) -> Control {
        match self {
            ControlWrite::FrameLength(_) => Control::FrameLength,
            ControlWrite::Exposure(_) => Control::Exposure,
            ControlWrite::AnalogueGain(_) => Control::AnalogueGain,
            ControlWrite::DigitalGain(_) => Control::DigitalGain,
        }
    }

    /// The value as a number (lines or code).
    pub const fn raw(self) -> u32 {
        match self {
            ControlWrite::FrameLength(v) | ControlWrite::Exposure(v) => v.get(),
            ControlWrite::AnalogueGain(v) | ControlWrite::DigitalGain(v) => v.get(),
        }
    }

    /// The same control with another value (saturated to its type).
    fn with_raw(self, value: u32) -> ControlWrite {
        match self {
            ControlWrite::FrameLength(_) => ControlWrite::FrameLength(Lines::saturating(value)),
            ControlWrite::Exposure(_) => ControlWrite::Exposure(Lines::saturating(value)),
            ControlWrite::AnalogueGain(g) => {
                ControlWrite::AnalogueGain(GainCode::new(value).unwrap_or(g))
            }
            ControlWrite::DigitalGain(g) => {
                ControlWrite::DigitalGain(GainCode::new(value).unwrap_or(g))
            }
        }
    }
}

/// The controls of one VIDIOC_S_EXT_CTRLS call, in call order; each control
/// at most once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct ControlBatch {
    writes: [Option<ControlWrite>; CONTROLS],
}

impl ControlBatch {
    pub const fn new() -> ControlBatch {
        ControlBatch {
            writes: [None; CONTROLS],
        }
    }

    /// Appends `write`; false (unchanged) when its control is already in.
    pub fn push(&mut self, write: ControlWrite) -> bool {
        if self.get(write.control()).is_some() {
            return false;
        }
        match self.writes.iter_mut().find(|w| w.is_none()) {
            Some(slot) => {
                *slot = Some(write);
                true
            }
            None => false,
        }
    }

    /// The writes in call order.
    pub fn iter(&self) -> impl Iterator<Item = ControlWrite> + '_ {
        self.writes.iter().flatten().copied()
    }

    pub fn len(&self) -> usize {
        self.iter().count()
    }

    pub fn is_empty(&self) -> bool {
        self.writes[0].is_none()
    }

    /// The write of `control`, if the batch has one.
    pub fn get(&self, control: Control) -> Option<ControlWrite> {
        self.iter().find(|w| w.control() == control)
    }

    /// Where `control` is in the call (0 = first).
    pub fn position(&self, control: Control) -> Option<usize> {
        self.iter().position(|w| w.control() == control)
    }
}

/// What a refused control call wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Applied {
    /// Nothing: the driver refused the call before writing any control.
    Nothing,
    /// The first `n` controls of the call for sure; the others may or may
    /// not have been written.
    Prefix(usize),
    /// Unknown: any prefix of the call, or none.
    Unknown,
}

impl Applied {
    /// From a refused VIDIOC_S_EXT_CTRLS: V4L2 sets `error_idx` to `count`
    /// when the call failed its validation, before any control was written
    /// (M9, real ov08x40 2026-11-19: [analogue_gain, read-only
    /// horizontal_blanking] answered EACCES with error_idx 2 of 2 and the
    /// gain was not written); below `count`, the controls before
    /// `error_idx` were written and the others are unknown.
    pub const fn from_error_idx(error_idx: u32, count: u32) -> Applied {
        if error_idx >= count {
            Applied::Nothing
        } else {
            Applied::Prefix(error_idx as usize)
        }
    }
}

/// When a control call ran, on CLOCK_MONOTONIC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CallSpan {
    pub start: Timestamp,
    pub end: Timestamp,
}

/// One control call as the ledger keeps it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WriteRecord {
    /// Records the ledger took before this one.
    pub id: u64,
    /// The frame whose window the call was issued in.
    pub issue: FrameIndex,
    /// That frame's start-of-frame timestamp.
    pub sof: Timestamp,
    /// When the call ran; `None` while it runs.
    pub span: Option<CallSpan>,
    pub batch: ControlBatch,
    /// Frames the write may land late (0: certain).
    pub slip: u8,
    /// The driver refused the call ([`Applied`] says what it wrote).
    pub failed: bool,
    landing: [Option<(FrameIndex, FrameIndex)>; CONTROLS],
}

impl WriteRecord {
    /// The call ended inside its window: every control landed on time.
    pub const fn certain(&self) -> bool {
        self.span.is_some() && self.slip == 0 && !self.failed
    }

    /// The first and last frames `control` may land on, if written.
    pub fn landing(&self, control: Control) -> Option<(FrameIndex, FrameIndex)> {
        self.landing[control.index()]
    }

    /// The call was refused and may or may not have written `control`.
    pub fn refused(&self, control: Control) -> bool {
        self.failed
            && self
                .landing(control)
                .is_some_and(|(_, last)| last == NEVER_SETTLED)
    }

    fn value(&self, control: Control) -> Option<(u32, FrameIndex, FrameIndex)> {
        let (first, last) = self.landing(control)?;
        Some((self.batch.get(control)?.raw(), first, last))
    }
}

/// The controls in effect on a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ControlsAt {
    pub state: ControlState,
    /// Every value is certain on this frame.
    pub confident: bool,
}

/// The ledger.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlLedger {
    delays: [u64; CONTROLS],
    slots: [Option<WriteRecord>; LEDGER_SLOTS],
    count: u64,
    /// The values before the oldest record kept, and the frame from which
    /// each is certain.
    base: ControlState,
    base_from: [FrameIndex; CONTROLS],
}

impl ControlLedger {
    /// A ledger whose controls are `initial` from frame 0 (set before
    /// streaming).
    pub fn new(initial: ControlState, delays: &Delays) -> ControlLedger {
        ControlLedger {
            delays: Control::ALL.map(|c| c.delay(delays)),
            slots: [None; LEDGER_SLOTS],
            count: 0,
            base: initial,
            base_from: [FrameIndex::ZERO; CONTROLS],
        }
    }

    pub const fn delay(&self, control: Control) -> u64 {
        self.delays[control.index()]
    }

    /// Calls recorded since the start.
    pub const fn count(&self) -> u64 {
        self.count
    }

    /// Records a call as it is submitted in the window of frame `issue`;
    /// returns its id.
    pub fn record(&mut self, issue: FrameIndex, sof: Timestamp, batch: ControlBatch) -> u64 {
        let landing = Control::ALL.map(|c| {
            batch.get(c).map(|_| {
                let first = issue.plus(self.delay(c));
                (first, first.plus(u64::from(PENDING_SLIP)))
            })
        });
        let record = WriteRecord {
            id: self.count,
            issue,
            sof,
            span: None,
            batch,
            slip: PENDING_SLIP,
            failed: false,
            landing,
        };
        let slot = (self.count % LEDGER_SLOTS as u64) as usize;
        // A refused control is not folded: the base keeps the value written
        // before it. It is LEDGER_SLOTS calls old by then, and the control
        // was written again by the next call (doubtful until then).
        if let Some(old) = self.slots[slot].take() {
            for c in Control::ALL {
                if old.refused(c) {
                    continue;
                }
                if let Some((value, _, last)) = old.value(c) {
                    self.base = self.base.with_raw(c, value);
                    self.base_from[c.index()] = last;
                }
            }
        }
        self.slots[slot] = Some(record);
        self.count += 1;
        record.id
    }

    /// Settles call `id` once it ended: `slip` 0 when it ended inside its
    /// window, else the frames whose deadline it passed.
    pub fn settle(&mut self, id: u64, span: CallSpan, slip: u8) {
        let delays = self.delays;
        let Some(r) = self.record_mut(id) else {
            return;
        };
        r.span = Some(span);
        r.slip = slip;
        for c in Control::ALL {
            if let Some((first, _)) = r.landing[c.index()] {
                let last = r.issue.plus(delays[c.index()] + u64::from(slip));
                r.landing[c.index()] = Some((first.min(last), last));
            }
        }
    }

    /// Settles call `id` as refused by the driver, which wrote `applied`:
    /// a control it did not write leaves no trace; one it wrote lands as in
    /// [`Self::settle`] with `slip`; any other control it carries may be in
    /// effect from its first landing frame on, or never.
    pub fn fail(&mut self, id: u64, span: CallSpan, applied: Applied, slip: u8) {
        let delays = self.delays;
        let Some(r) = self.record_mut(id) else {
            return;
        };
        r.span = Some(span);
        r.failed = true;
        r.slip = slip;
        let batch = r.batch;
        for (position, write) in batch.iter().enumerate() {
            let i = write.control().index();
            let Some((first, _)) = r.landing[i] else {
                continue;
            };
            r.landing[i] = match applied {
                Applied::Nothing => None,
                Applied::Prefix(n) if position < n => {
                    let last = r.issue.plus(delays[i] + u64::from(slip));
                    Some((first.min(last), last))
                }
                _ => Some((first, NEVER_SETTLED)),
            };
        }
    }

    /// Whether the newest write of `control` was refused: its value on the
    /// sensor is unknown until it is written again.
    pub fn doubtful(&self, control: Control) -> bool {
        self.records()
            .find(|r| r.landing(control).is_some())
            .is_some_and(|r| r.refused(control))
    }

    /// The record of call `id`, while the ring keeps it.
    pub fn get(&self, id: u64) -> Option<&WriteRecord> {
        let slot = (id % LEDGER_SLOTS as u64) as usize;
        self.slots[slot].as_ref().filter(|r| r.id == id)
    }

    fn record_mut(&mut self, id: u64) -> Option<&mut WriteRecord> {
        let slot = (id % LEDGER_SLOTS as u64) as usize;
        self.slots[slot].as_mut().filter(|r| r.id == id)
    }

    /// The records kept, newest first.
    pub fn records(&self) -> impl Iterator<Item = &WriteRecord> + '_ {
        let kept = self.count.min(LEDGER_SLOTS as u64);
        (0..kept).filter_map(move |i| self.get(self.count - 1 - i))
    }

    /// The controls in effect on frame `k`.
    pub fn state_at(&self, k: FrameIndex) -> ControlsAt {
        let mut state = self.base;
        let mut confident = true;
        for c in Control::ALL {
            let found = self
                .records()
                .filter_map(|r| r.value(c))
                .find(|&(_, first, _)| first <= k);
            match found {
                Some((value, _, last)) => {
                    state = state.with_raw(c, value);
                    confident &= last <= k;
                }
                None => confident &= k >= self.base_from[c.index()],
            }
        }
        ControlsAt { state, confident }
    }

    /// What the sensor will have once every recorded write lands; refused
    /// controls do not count.
    pub fn latest_commanded(&self) -> ControlState {
        let mut state = self.base;
        for c in Control::ALL {
            let newest = self
                .records()
                .filter(|r| !r.refused(c))
                .find_map(|r| r.value(c));
            if let Some((value, _, _)) = newest {
                state = state.with_raw(c, value);
            }
        }
        state
    }

    /// Every value `control` may have on some frame at or after `from`,
    /// with `extra` (a write about to be made, landing on its frame for
    /// sure) counted as the newest.
    fn visit_from(
        &self,
        control: Control,
        from: FrameIndex,
        extra: Option<(ControlWrite, FrameIndex)>,
        mut visit: impl FnMut(u32),
    ) {
        let extra = extra
            .filter(|(w, _)| w.control() == control)
            .map(|(w, at)| (w.raw(), at, at));
        let mut newer_last: Option<FrameIndex> = None;
        let recorded = self.records().filter_map(|r| r.value(control));
        for (value, first, last) in extra.into_iter().chain(recorded) {
            if newer_last.is_none_or(|n| n > from.max(first)) {
                visit(value);
            }
            if last <= from {
                return;
            }
            newer_last = Some(newer_last.map_or(last, |n| n.min(last)));
        }
        if newer_last.is_none_or(|n| n > from) {
            visit(self.base.raw(control));
        }
    }

    /// The largest value `control` may have on any frame from `from` on.
    pub fn most_from(
        &self,
        control: Control,
        from: FrameIndex,
        extra: Option<(ControlWrite, FrameIndex)>,
    ) -> u32 {
        let mut most = 0;
        self.visit_from(control, from, extra, |v| most = most.max(v));
        most
    }

    /// The smallest value `control` may have on any frame from `from` on.
    pub fn least_from(
        &self,
        control: Control,
        from: FrameIndex,
        extra: Option<(ControlWrite, FrameIndex)>,
    ) -> u32 {
        let mut least = u32::MAX;
        self.visit_from(control, from, extra, |v| least = least.min(v));
        least
    }

    /// The newest frame-length write, when its landing is still open on a
    /// frame after `after`: (record id, first, last frame).
    pub fn unresolved_frame_length(
        &self,
        after: FrameIndex,
    ) -> Option<(u64, FrameIndex, FrameIndex)> {
        // A refused write has no landing frame to find: the clock re-anchors
        // if it did land.
        let r = self.records().find(|r| {
            r.landing(Control::FrameLength).is_some() && !r.refused(Control::FrameLength)
        })?;
        let (first, last) = r.landing(Control::FrameLength)?;
        (first < last && last > after).then_some((r.id, first, last))
    }

    /// Narrows where record `id`'s frame length landed to [`first`, `last`]
    /// (the clock's evidence). Controls written after it in the same call
    /// cannot have landed earlier than it slipped.
    pub fn resolve_frame_length(&mut self, id: u64, first: FrameIndex, last: FrameIndex) {
        let Some(r) = self.record_mut(id) else {
            return;
        };
        let Some((old_first, old_last)) = r.landing(Control::FrameLength) else {
            return;
        };
        let first = first.clamp(old_first, old_last);
        let last = last.clamp(first, old_last);
        r.landing[Control::FrameLength.index()] = Some((first, last));
        let shift = first.get() - old_first.get();
        let after = r.batch.position(Control::FrameLength).unwrap_or(usize::MAX);
        for c in [
            Control::Exposure,
            Control::AnalogueGain,
            Control::DigitalGain,
        ] {
            if r.batch.position(c).is_some_and(|p| p > after) {
                if let Some((f, l)) = r.landing[c.index()] {
                    r.landing[c.index()] = Some((f.plus(shift).min(l), l));
                }
            }
        }
    }

    /// The frame length of frame `k` if the write `hypothesis.0` landed on
    /// frame `hypothesis.1`; every other write as recorded, refused ones
    /// taken as not written.
    pub fn frame_length_under(
        &self,
        k: FrameIndex,
        hypothesis: Option<(u64, FrameIndex)>,
    ) -> Lines {
        for r in self.records().filter(|r| !r.refused(Control::FrameLength)) {
            let Some((value, first, _)) = r.value(Control::FrameLength) else {
                continue;
            };
            let first = match hypothesis {
                Some((id, at)) if id == r.id => at,
                _ => first,
            };
            if first <= k {
                return Lines::saturating(value);
            }
        }
        self.base.frame_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn delays() -> Delays {
        *crate::shipped_ov08x40().delays()
    }

    fn state(fl: u32, e: u32, g: u32) -> ControlState {
        ControlState {
            frame_length: Lines::saturating(fl),
            exposure: Lines::saturating(e),
            analogue_gain: GainCode::new(g).unwrap_or_else(|e| panic!("{e}")),
            digital_gain: GainCode::new(2560).unwrap_or_else(|e| panic!("{e}")),
        }
    }

    fn batch(writes: &[ControlWrite]) -> ControlBatch {
        let mut b = ControlBatch::new();
        for w in writes {
            assert!(b.push(*w));
        }
        b
    }

    fn span(start: u64, end: u64) -> CallSpan {
        CallSpan {
            start: Timestamp::from_ns(start),
            end: Timestamp::from_ns(end),
        }
    }

    const F: fn(u64) -> FrameIndex = FrameIndex::new;

    #[test]
    fn a_certain_write_lands_after_its_delay_and_stays_confident() {
        let mut l = ControlLedger::new(state(2500, 1000, 128), &delays());
        let id = l.record(
            F(10),
            Timestamp::from_ns(0),
            batch(&[ControlWrite::Exposure(Lines::saturating(2000))]),
        );
        // Running: frames 12 and 13 may have either value.
        assert!(!l.state_at(F(12)).confident);
        assert_eq!(l.latest_commanded().exposure.get(), 2000);
        l.settle(id, span(0, 500), 0);
        assert!(l.get(id).is_some_and(WriteRecord::certain));
        assert_eq!(l.state_at(F(11)).state.exposure.get(), 1000);
        assert!(l.state_at(F(11)).confident);
        assert_eq!(l.state_at(F(12)).state.exposure.get(), 2000);
        assert!(l.state_at(F(12)).confident);
    }

    #[test]
    fn an_uncertain_write_clouds_its_landing_window_only() {
        let mut l = ControlLedger::new(state(2500, 1000, 128), &delays());
        let id = l.record(
            F(10),
            Timestamp::from_ns(0),
            batch(&[ControlWrite::AnalogueGain(
                GainCode::new(256).unwrap_or_else(|e| panic!("{e}")),
            )]),
        );
        l.settle(id, span(0, 30_000_000), 1);
        assert!(l.state_at(F(11)).confident);
        assert!(!l.state_at(F(12)).confident);
        assert!(l.state_at(F(13)).confident);
        assert_eq!(l.state_at(F(13)).state.analogue_gain.get(), 256);
    }

    #[test]
    fn the_ring_folds_old_records_into_the_base() {
        let mut l = ControlLedger::new(state(2500, 1000, 128), &delays());
        for i in 0..(LEDGER_SLOTS as u64 + 5) {
            let id = l.record(
                F(i),
                Timestamp::from_ns(i),
                batch(&[ControlWrite::Exposure(Lines::saturating(100 + i as u32))]),
            );
            l.settle(id, span(i, i + 1), 0);
        }
        assert_eq!(l.records().count(), LEDGER_SLOTS);
        let last = LEDGER_SLOTS as u64 + 4;
        assert_eq!(l.latest_commanded().exposure.get(), 100 + last as u32);
        assert_eq!(
            l.state_at(F(last + 2)).state.exposure.get(),
            100 + last as u32
        );
        assert!(l.state_at(F(last + 2)).confident);
    }

    #[test]
    fn most_and_least_cover_every_possible_landing() {
        let mut l = ControlLedger::new(state(5000, 4000, 128), &delays());
        let id = l.record(
            F(10),
            Timestamp::from_ns(0),
            batch(&[ControlWrite::Exposure(Lines::saturating(2000))]),
        );
        l.settle(id, span(0, 30_000_000), 1);
        // Exposure 4000 may still be in effect on frame 12, not from 13 on.
        assert_eq!(l.most_from(Control::Exposure, F(12), None), 4000);
        assert_eq!(l.most_from(Control::Exposure, F(13), None), 2000);
        // A frame-length write about to land on 13 counts as the newest.
        let fl = ControlWrite::FrameLength(Lines::saturating(2500));
        assert_eq!(
            l.least_from(Control::FrameLength, F(12), Some((fl, F(13)))),
            2500
        );
        assert_eq!(l.least_from(Control::FrameLength, F(12), None), 5000);
    }

    #[test]
    fn resolving_a_frame_length_moves_the_controls_written_after_it() {
        let mut l = ControlLedger::new(state(2500, 1000, 128), &delays());
        let b = batch(&[
            ControlWrite::FrameLength(Lines::saturating(4000)),
            ControlWrite::Exposure(Lines::saturating(3000)),
        ]);
        let id = l.record(F(10), Timestamp::from_ns(0), b);
        l.settle(id, span(0, 30_000_000), 1);
        assert_eq!(l.unresolved_frame_length(F(10)), Some((id, F(11), F(12))));
        l.resolve_frame_length(id, F(12), F(12));
        let r = l.get(id).copied().unwrap_or_else(|| panic!("record"));
        assert_eq!(r.landing(Control::FrameLength), Some((F(12), F(12))));
        assert_eq!(r.landing(Control::Exposure), Some((F(13), F(13))));
        assert_eq!(l.frame_length_under(F(11), Some((id, F(11)))).get(), 4000);
        assert_eq!(l.frame_length_under(F(11), None).get(), 2500);
    }
}
