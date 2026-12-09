//! The frame clock (design §4, O3): which sensor frame a timestamp belongs
//! to. The predicted start of frame k is the anchor's timestamp plus the
//! landed frame lengths times the line time. A timestamp lands on the
//! nearest k when its residual is under a quarter of the period; the frames
//! it skips are silent drops; a larger residual re-anchors. A gap or a
//! re-anchor makes this frame's and the next frame's statistics unusable.
//! In the first [`CALIBRATION_FRAMES`] landed frames, a measured line time
//! off by more than 0.2 % replaces the model's. Timing never comes from
//! PIXEL_RATE.
//!
//! The anchor moves to every landed frame, so a small line-time error never
//! accumulates. Fixed size; no allocation.

use crate::units::{FrameIndex, LineTime, Lines, Timestamp};

/// How many frames past its anchor the clock looks for a timestamp's frame.
pub const MAX_WALK: u64 = 1024;
/// Landed frames (the first included) whose span may correct the line time.
pub const CALIBRATION_FRAMES: u32 = 8;
/// Frames whose statistics a gap or a re-anchor makes unusable, the frame
/// that shows it included.
pub const SKIP_FRAMES: u8 = 2;
/// Hypotheses a [`FrameLengths`] may offer.
pub const MAX_HYPOTHESES: u8 = 8;

/// The length of each frame from the anchor on, under each hypothesis of
/// where a frame-length write of uncertain landing took effect.
pub trait FrameLengths {
    /// How many hypotheses to try: 1..=[`MAX_HYPOTHESES`].
    fn hypotheses(&self) -> u8;
    /// The length of `frame` under hypothesis `hypothesis`.
    fn length(&self, frame: FrameIndex, hypothesis: u8) -> Lines;
}

/// Every frame the same length: one hypothesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Constant(pub Lines);

impl FrameLengths for Constant {
    fn hypotheses(&self) -> u8 {
        1
    }

    fn length(&self, _: FrameIndex, _: u8) -> Lines {
        self.0
    }
}

/// Where a timestamp landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Landing {
    pub frame: FrameIndex,
    /// Timestamp minus the predicted start, in ns.
    pub residual_ns: i64,
    /// Frames between the previous landed frame and this one: silent drops.
    pub lost: u64,
    /// No hypothesis put the timestamp within a quarter period of a single
    /// frame: the clock re-anchored on its best guess.
    pub reanchored: bool,
    /// The frame's statistics may feed the 3A (no gap or re-anchor in this
    /// frame or the one before).
    pub stats_usable: bool,
    /// The first and last hypotheses that fit (`None`: none did).
    pub fits: Option<(u8, u8)>,
}

/// What the clock has done since it started.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ClockCounters {
    pub landed: u64,
    pub lost: u64,
    pub reanchored: u64,
    /// Landings where hypotheses that fit disagreed on the frame.
    pub ambiguous: u64,
    /// Landed frames whose statistics were unusable.
    pub skipped: u64,
    /// Timestamps not after the anchor's, refused.
    pub refused: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Calibration {
    first: Timestamp,
    lines: u64,
    landed: u32,
}

#[derive(Debug, Clone, Copy)]
struct Fit {
    frame: FrameIndex,
    residual_ps: i128,
    lands: bool,
}

/// The frame clock.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameClock {
    line_time: LineTime,
    anchor: Option<(FrameIndex, Timestamp)>,
    skip: u8,
    calibration: Option<Calibration>,
    recalibrated: bool,
    counters: ClockCounters,
}

impl FrameClock {
    /// A clock with no anchor yet; `line_time` from the sensor file.
    pub fn new(line_time: LineTime) -> FrameClock {
        FrameClock {
            line_time,
            anchor: None,
            skip: 0,
            calibration: None,
            recalibrated: false,
            counters: ClockCounters::default(),
        }
    }

    /// The line time predictions use (the measured one once calibrated).
    pub const fn line_time(&self) -> LineTime {
        self.line_time
    }

    /// Whether calibration replaced the sensor file's line time.
    pub const fn recalibrated(&self) -> bool {
        self.recalibrated
    }

    /// The last landed frame and its timestamp.
    pub const fn anchor(&self) -> Option<(FrameIndex, Timestamp)> {
        self.anchor
    }

    pub const fn counters(&self) -> ClockCounters {
        self.counters
    }

    /// The nearest predicted frame start after the anchor under one
    /// hypothesis.
    fn fit(&self, ts: Timestamp, lengths: &impl FrameLengths, hypothesis: u8) -> Option<Fit> {
        let (anchor, anchor_ts) = self.anchor?;
        let line_ps = i128::from(self.line_time.ps());
        let target = i128::from(ts.ns()) * 1000;
        let mut start = i128::from(anchor_ts.ns()) * 1000;
        // (frame, predicted start, period of the frame before)
        let mut previous: Option<(FrameIndex, i128, i128)> = None;
        for n in 1..=MAX_WALK {
            let period = i128::from(lengths.length(anchor.plus(n - 1), hypothesis).get()) * line_ps;
            start += period;
            let here = (anchor.plus(n), start, period);
            if start >= target {
                let best = match previous {
                    Some(p) if target - p.1 < start - target => p,
                    _ => here,
                };
                let residual_ps = target - best.1;
                return Some(Fit {
                    frame: best.0,
                    residual_ps,
                    lands: residual_ps.abs() * 4 < best.2,
                });
            }
            previous = Some(here);
        }
        let last = previous?;
        Some(Fit {
            frame: last.0,
            residual_ps: target - last.1,
            lands: false,
        })
    }

    /// The frame a start-of-frame timestamp belongs to, without moving the
    /// anchor: `None` before the first landing, when no hypothesis lands it,
    /// or when the ones that do disagree.
    pub fn locate(&self, ts: Timestamp, lengths: &impl FrameLengths) -> Option<FrameIndex> {
        let mut frame = None;
        for h in 0..lengths.hypotheses().clamp(1, MAX_HYPOTHESES) {
            let fit = self.fit(ts, lengths, h)?;
            if !fit.lands {
                continue;
            }
            match frame {
                None => frame = Some(fit.frame),
                Some(f) if f != fit.frame => return None,
                Some(_) => {}
            }
        }
        frame
    }

    /// Lands a buffer timestamp: `None` (refused, clock unchanged) when it
    /// is not after the anchor's. The first timestamp is frame 0.
    pub fn land(&mut self, ts: Timestamp, lengths: &impl FrameLengths) -> Option<Landing> {
        let Some((anchor, anchor_ts)) = self.anchor else {
            self.anchor = Some((FrameIndex::ZERO, ts));
            self.calibration = Some(Calibration {
                first: ts,
                lines: 0,
                landed: 1,
            });
            self.counters.landed += 1;
            return Some(Landing {
                frame: FrameIndex::ZERO,
                residual_ns: 0,
                lost: 0,
                reanchored: false,
                stats_usable: true,
                fits: None,
            });
        };
        if ts <= anchor_ts {
            self.counters.refused += 1;
            return None;
        }

        // The landing fits, the best one (fewest lost frames, then the
        // smallest residual) and whether they agree on the frame.
        let mut best_landing: Option<(u8, Fit)> = None;
        let mut best_any: Option<(u8, Fit)> = None;
        let mut fits: Option<(u8, u8)> = None;
        let mut agree = true;
        for h in 0..lengths.hypotheses().clamp(1, MAX_HYPOTHESES) {
            let Some(fit) = self.fit(ts, lengths, h) else {
                continue;
            };
            let better = |current: &Option<(u8, Fit)>| {
                current.is_none_or(|(_, c)| {
                    (fit.frame, fit.residual_ps.abs()) < (c.frame, c.residual_ps.abs())
                })
            };
            if better(&best_any) {
                best_any = Some((h, fit));
            }
            if fit.lands {
                if let Some((_, c)) = best_landing {
                    agree &= c.frame == fit.frame;
                }
                if better(&best_landing) {
                    best_landing = Some((h, fit));
                }
                fits = Some(fits.map_or((h, h), |(lo, _)| (lo, h)));
            }
        }
        let (h, fit, reanchored, fits) = match best_landing {
            Some((h, fit)) if agree => (h, fit, false, fits),
            Some((h, fit)) => {
                self.counters.ambiguous += 1;
                (h, fit, true, Some((h, h)))
            }
            None => {
                let (h, fit) = best_any?;
                (h, fit, true, None)
            }
        };

        let lost = fit.frame.get() - anchor.get() - 1;
        if lost > 0 || reanchored {
            self.skip = SKIP_FRAMES;
        }
        let stats_usable = self.skip == 0;
        self.skip = self.skip.saturating_sub(1);
        self.calibrate(ts, anchor, fit.frame, lengths, h, reanchored);

        self.anchor = Some((fit.frame, ts));
        self.counters.landed += 1;
        self.counters.lost += lost;
        self.counters.reanchored += u64::from(reanchored);
        self.counters.skipped += u64::from(!stats_usable);
        Some(Landing {
            frame: fit.frame,
            residual_ns: (fit.residual_ps / 1000) as i64,
            lost,
            reanchored,
            stats_usable,
            fits,
        })
    }

    fn calibrate(
        &mut self,
        ts: Timestamp,
        from: FrameIndex,
        to: FrameIndex,
        lengths: &impl FrameLengths,
        hypothesis: u8,
        reanchored: bool,
    ) {
        let Some(mut cal) = self.calibration else {
            return;
        };
        if reanchored {
            self.calibration = Some(Calibration {
                first: ts,
                lines: 0,
                landed: 1,
            });
            return;
        }
        for k in from.get()..to.get() {
            cal.lines += u64::from(lengths.length(FrameIndex::new(k), hypothesis).get());
        }
        cal.landed += 1;
        if cal.landed < CALIBRATION_FRAMES {
            self.calibration = Some(cal);
            return;
        }
        self.calibration = None;
        if cal.lines == 0 {
            return;
        }
        let measured = ts.ns_since(cal.first).saturating_mul(1000) / cal.lines;
        let model = self.line_time.ps();
        if measured.abs_diff(model).saturating_mul(500) > model {
            if let Ok(line_time) = LineTime::from_ps(measured) {
                self.line_time = line_time;
                self.recalibrated = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE_PS: u64 = 14_000_000;

    fn clock() -> FrameClock {
        FrameClock::new(LineTime::from_ps(LINE_PS).unwrap())
    }

    fn lines(n: u32) -> Constant {
        Constant(Lines::new(n).unwrap())
    }

    /// Start of frame k for a true line time, plus a jitter in ns.
    fn sof(k: u64, line_ps: u64, jitter: i64) -> Timestamp {
        let ns = 1_000_000 + k * 2500 * line_ps / 1000;
        Timestamp::from_ns((ns as i64 + jitter) as u64)
    }

    #[test]
    fn frames_land_in_order_with_jitter() {
        let mut c = clock();
        for k in 0..20u64 {
            let jitter = if k % 2 == 0 { 20_000 } else { -20_000 };
            let l = c.land(sof(k, LINE_PS, jitter), &lines(2500)).unwrap();
            assert_eq!(l.frame, FrameIndex::new(k));
            assert_eq!(l.lost, 0);
            assert!(l.stats_usable && !l.reanchored);
            assert!(l.residual_ns.abs() <= 40_000);
        }
        assert!(!c.recalibrated());
    }

    #[test]
    fn a_silent_drop_is_counted_and_skips_two_statistics_frames() {
        let mut c = clock();
        for k in [0, 1, 2, 4, 5, 6] {
            let l = c.land(sof(k, LINE_PS, 0), &lines(2500)).unwrap();
            assert_eq!(l.frame, FrameIndex::new(k));
            assert_eq!(l.lost, u64::from(k == 4));
            assert_eq!(l.stats_usable, !(k == 4 || k == 5));
        }
        assert_eq!(c.counters().lost, 1);
        assert_eq!(c.counters().skipped, 2);
    }

    #[test]
    fn a_residual_over_a_quarter_period_reanchors() {
        let mut c = clock();
        let _ = c.land(sof(0, LINE_PS, 0), &lines(2500));
        let _ = c.land(sof(1, LINE_PS, 0), &lines(2500));
        // 0.4 period late: no frame within a quarter period.
        let l = c.land(sof(2, LINE_PS, 14_000_000), &lines(2500)).unwrap();
        assert!(l.reanchored && !l.stats_usable);
        let l = c.land(sof(3, LINE_PS, 14_000_000), &lines(2500)).unwrap();
        assert!(!l.reanchored && !l.stats_usable);
        let l = c.land(sof(4, LINE_PS, 14_000_000), &lines(2500)).unwrap();
        assert!(l.stats_usable);
        assert_eq!(l.frame, FrameIndex::new(4));
    }

    #[test]
    fn a_timestamp_not_after_the_anchor_is_refused() {
        let mut c = clock();
        let _ = c.land(sof(3, LINE_PS, 0), &lines(2500));
        assert_eq!(c.land(sof(3, LINE_PS, 0), &lines(2500)), None);
        assert_eq!(c.counters().refused, 1);
    }

    #[test]
    fn the_first_eight_frames_replace_a_line_time_off_by_more_than_0_2_percent() {
        // 14.05 us is 0.36 % off: replaced.
        let mut c = clock();
        for k in 0..8 {
            let _ = c.land(sof(k, 14_050_000, 0), &lines(2500));
        }
        assert!(c.recalibrated());
        assert!(c.line_time().ps().abs_diff(14_050_000) < 1_000);
        // 14.02 us is 0.14 % off: kept.
        let mut c = clock();
        for k in 0..8 {
            let _ = c.land(sof(k, 14_020_000, 0), &lines(2500));
        }
        assert!(!c.recalibrated());
        assert_eq!(c.line_time().ps(), LINE_PS);
    }

    /// Frame length 2500, then 5000 from frame 5 (hypothesis 0) or 6 (1).
    struct Late;

    impl FrameLengths for Late {
        fn hypotheses(&self) -> u8 {
            2
        }

        fn length(&self, frame: FrameIndex, hypothesis: u8) -> Lines {
            let from = 5 + u64::from(hypothesis);
            Lines::new(if frame.get() >= from { 5000 } else { 2500 }).unwrap()
        }
    }

    #[test]
    fn timestamps_tell_which_frame_an_uncertain_frame_length_landed_on() {
        let mut c = clock();
        let period = 2500 * LINE_PS / 1000;
        for k in 0..=5 {
            let _ = c.land(Timestamp::from_ns(k * period), &Late);
        }
        // Truth: the write landed on frame 6, so frame 6 is still short.
        let l = c.land(Timestamp::from_ns(6 * period), &Late).unwrap();
        assert_eq!(l.frame, FrameIndex::new(6));
        assert_eq!(l.fits, Some((1, 1)));
        assert!(!l.reanchored);
    }
}
