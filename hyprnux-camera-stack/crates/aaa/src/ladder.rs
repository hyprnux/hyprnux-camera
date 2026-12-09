//! The split ladder (design §4, "Split ladder" and "Flicker-locked
//! steps"): an exposure E as the controls that give it.
//!
//! E is in lines at unity gain, digital gain included: exposure lines ×
//! analogue gain × GPU digital gain. Raising E:
//! 1. exposure up to the largest flicker step that fits the frame;
//! 2. analogue gain up to the knee, 4×;
//! 3. the frame length up to L_max, the frame-rate floor, with exposure up
//!    to the long frame's largest step (the AE enters and leaves it with
//!    8-frame hysteresis);
//! 4. analogue gain up to its maximum (15.5× on the OV08X40);
//! 5. GPU digital gain up to ×2, flagged ([`Plan::boosted`]).
//!
//! Lowering walks it back. Exposure moves on flicker steps, whole periods
//! of the light (100 Hz: 714, 1429, 2143 lines at 14 µs a line; 120 Hz:
//! 595, 1190, 1786, 2381), and gain fills between them; below the first
//! step only when the AE frees it ([`crate::ae`]). The gain code is
//! rounded and the residual goes to the digital gain, so the output
//! follows E exactly.

use hyprnux_camera_stack_sensor::description::{
    ExposureRange, FrameLengthRange, GainRange, Mode, SensorDescription,
};
use hyprnux_camera_stack_sensor::settings::{slow_frame_length_at, ExposureUs, GainX};
use hyprnux_camera_stack_sensor::units::{LineTime, Lines};
use hyprnux_camera_stack_sensor::Request;

use crate::flicker::LightHz;

/// The analogue gain, × unity, beyond which the frame lengthens.
pub const KNEE: f64 = 4.0;
/// The most GPU digital gain (ladder step 5).
pub const MAX_DIGITAL: f64 = 2.0;
/// The least: room for the gain code's rounding residual only.
pub const MIN_DIGITAL: f64 = 0.99;
/// Digital gain beyond the rounding residual: ladder step 5.
const BOOSTED: f64 = 1.0 + 1.0 / 128.0;

/// The controls for one E.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plan {
    pub request: Request,
    /// The GPU digital gain of the frames these controls land on.
    pub digital: f64,
}

impl Plan {
    /// Ladder step 5: the digital gain lifts the noise, flagged.
    pub fn boosted(&self) -> bool {
        self.digital > BOOSTED
    }
}

/// Controls the driver lacks, held at the value they have: the
/// ladder moves the others and the residual goes to the digital gain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Pinned {
    /// No VBLANK (or no EXPOSURE): the frame length, lines.
    pub frame_length: Option<u32>,
    /// No EXPOSURE: the exposure, lines.
    pub exposure: Option<u32>,
    /// No ANALOGUE_GAIN: the gain code.
    pub analogue_gain: Option<u32>,
}

/// The ladder of one sensor mode.
#[derive(Debug, Clone, PartialEq)]
pub struct Ladder {
    /// The line time in use: the file's, then the one the frame clock
    /// measured ([`Ladder::set_line_time`]).
    line: LineTime,
    frames: FrameLengthRange,
    short: Lines,
    long: Lines,
    /// The long frame is the 15 fps floor at the line time in use, so it
    /// follows the line time ([`Ladder::set_line_time`]); else it stays.
    floor_long: bool,
    exposure: ExposureRange,
    gain: GainRange,
    unity: f64,
    pinned: Pinned,
}

impl Ladder {
    /// The ladder of `mode`, whose long frame (step 3) is `long` lines,
    /// on the file's frame-length steps.
    pub fn new(sensor: &SensorDescription, mode: &Mode, long: Lines) -> Ladder {
        let range = mode.frame_length();
        let short = range.min();
        let long = range.round_up(long.get()).max(short);
        let floor = range
            .round_up(slow_frame_length_at(range, mode.line_time()).get())
            .max(short);
        Ladder {
            line: mode.line_time(),
            frames: range,
            short,
            long,
            floor_long: long == floor,
            exposure: mode.exposure(),
            gain: *sensor.analogue_gain(),
            unity: f64::from(sensor.analogue_gain().unity().get()),
            pinned: Pinned::default(),
        }
    }

    /// Holds the controls `pinned` names: a pinned frame length is both
    /// the short and the long frame (no step 3).
    pub fn pin(&mut self, pinned: Pinned) {
        if let Some(fl) = pinned.frame_length.and_then(|l| Lines::new(l).ok()) {
            self.short = fl;
            self.long = fl;
        }
        self.pinned = pinned;
    }

    /// The controls held ([`Ladder::pin`]).
    pub const fn pinned(&self) -> Pinned {
        self.pinned
    }

    /// The line time that turns microseconds and periods into lines.
    pub const fn line_time(&self) -> LineTime {
        self.line
    }

    /// Takes `line` as the line time in use (the one the frame clock
    /// measured): the flicker periods, a manual exposure and the
    /// long frame, the 15 fps floor, are all counted with it from now on.
    /// A pinned frame length stays the one frame length, and so does a
    /// long frame that [`Ladder::new`] was given and is not the floor.
    pub fn set_line_time(&mut self, line: LineTime) {
        self.line = line;
        if self.pinned.frame_length.is_none() && self.floor_long {
            self.long = self
                .frames
                .round_up(slow_frame_length_at(self.frames, line).get())
                .max(self.short);
        }
    }

    /// One period of `light`, in lines.
    pub fn period(&self, light: LightHz) -> f64 {
        1e12 / (light.hz() * self.line.ps() as f64)
    }

    /// The short (fastest) or long (frame-rate floor) frame length.
    pub fn frame_length(&self, long: bool) -> Lines {
        if long {
            self.long
        } else {
            self.short
        }
    }

    /// E of an exposure and an analogue gain code, before digital gain.
    pub fn exposure(&self, lines: u32, code: u32) -> f64 {
        f64::from(lines) * f64::from(code) / self.unity
    }

    /// The longest flicker-step exposure on a frame: the largest whole
    /// period under the frame's cap, the cap when no period fits.
    pub fn top(&self, long: bool, period: f64) -> u32 {
        if let Some(lines) = self.pinned.exposure {
            return lines;
        }
        let cap = self.exposure.max_for(self.frame_length(long)).get();
        step_at_or_below(f64::from(cap), period).unwrap_or(cap)
    }

    /// The E beyond which the short frame runs out of exposure and gain to
    /// the knee: ladder step 3. Infinite when the floor is the short frame.
    pub fn long_threshold(&self, period: f64) -> f64 {
        if self.long <= self.short {
            return f64::INFINITY;
        }
        f64::from(self.top(false, period)) * KNEE
    }

    /// The controls for `e` on the short or long frame, exposure on steps
    /// of `period` lines, below the first step only when `free_below`.
    pub fn plan(&self, e: f64, long: bool, period: f64, free_below: bool) -> Plan {
        let fl = self.frame_length(long);
        let top = self.top(long, period);
        let lines = match self.pinned.exposure {
            Some(lines) => lines,
            None => {
                let lines = if e >= f64::from(top) {
                    top
                } else {
                    match step_at_or_below(e, period) {
                        Some(step) => step,
                        // Saturating: a NaN or negative E gives the shortest.
                        None if free_below => e as u32,
                        None => (period.round() as u32).min(top),
                    }
                };
                self.exposure.round_down(lines, fl).get()
            }
        };
        let code = match self.pinned.analogue_gain {
            Some(code) => code,
            None => self
                .gain
                .round((e * self.unity / f64::from(lines)).round() as u32)
                .get(),
        };
        let digital = (e / self.exposure(lines, code)).clamp(MIN_DIGITAL, MAX_DIGITAL);
        Plan {
            request: Request {
                frame_length: fl.get(),
                exposure: lines,
                analogue_gain: code,
            },
            digital,
        }
    }
}

impl Ladder {
    /// The controls of a manual exposure and gain: the short frame when
    /// the exposure fits it, else the long one; no digital gain.
    pub fn manual(&self, exposure: ExposureUs, gain: GainX) -> Plan {
        let lines = exposure.lines(self.line);
        let short_cap = self.exposure.max_for(self.short).get();
        let fl = self.frame_length(lines > short_cap);
        Plan {
            request: Request {
                frame_length: fl.get(),
                exposure: self
                    .pinned
                    .exposure
                    .unwrap_or_else(|| self.exposure.round_down(lines, fl).get()),
                analogue_gain: self
                    .pinned
                    .analogue_gain
                    .unwrap_or_else(|| self.gain.round(gain.code(&self.gain)).get()),
            },
            digital: 1.0,
        }
    }
}

/// `round(n·period)` for the largest `n ≥ 1` with `round(n·period) ≤ x`.
fn step_at_or_below(x: f64, period: f64) -> Option<u32> {
    let mut n = (x / period).floor();
    if (n * period).round() > x {
        n -= 1.0;
    }
    (n >= 1.0).then(|| (n * period).round() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The OV08X40 ladder with the 15 fps floor, and the 100 Hz period.
    fn ladder() -> (Ladder, f64) {
        let sensor = crate::shipped_ov08x40();
        let mode = sensor.modes()[0].clone();
        let l = Ladder::new(&sensor, &mode, Lines::saturating(4760));
        let p = l.period(LightHz::Hz100);
        (l, p)
    }

    fn controls(p: Plan) -> (u32, u32, u32) {
        let r = p.request;
        (r.frame_length, r.exposure, r.analogue_gain)
    }

    #[test]
    fn steps_are_whole_light_periods() {
        let (l, p100) = ladder();
        let p120 = l.period(LightHz::Hz120);
        assert!((p100 - 714.2857).abs() < 1e-3 && (p120 - 595.2381).abs() < 1e-3);
        let steps = |p: f64, n: u32| -> Vec<u32> {
            (1..=n)
                .filter_map(|k| step_at_or_below(f64::from(k) * p + 0.5, p))
                .collect()
        };
        assert_eq!(steps(p100, 6), [714, 1429, 2143, 2857, 3571, 4286]);
        assert_eq!(steps(p120, 4), [595, 1190, 1786, 2381]);
        // Just under a step that rounds up: the step below.
        assert_eq!(step_at_or_below(1428.8, p100), Some(714));
        assert_eq!(step_at_or_below(700.0, p100), None);
        assert_eq!((l.top(false, p100), l.top(true, p100)), (2143, 4286));
        assert_eq!((l.top(false, p120), l.top(true, p120)), (2381, 4167));
    }

    #[test]
    fn the_ladder_climbs_in_its_order() {
        let (l, p) = ladder();
        // (1) Between steps gain fills; below the first step only when free.
        assert_eq!(controls(l.plan(1000.0, false, p, false)), (2500, 714, 179));
        assert_eq!(controls(l.plan(300.0, false, p, true)), (2500, 300, 128));
        assert_eq!(controls(l.plan(300.0, false, p, false)), (2500, 714, 128));
        // (2) Gain to the knee on the top step.
        assert_eq!(controls(l.plan(8000.0, false, p, false)), (2500, 2143, 478));
        // (3) The long frame, exposure to its top step.
        assert_eq!(l.long_threshold(p), 2143.0 * KNEE);
        assert_eq!(controls(l.plan(9000.0, true, p, false)), (4760, 4286, 269));
        // (4) Gain to its maximum, (5) digital gain to ×2, flagged.
        let deep = l.plan(4286.0 * 15.5 * 1.5, true, p, false);
        assert_eq!(controls(deep), (4760, 4286, 1984));
        assert!((deep.digital - 1.5).abs() < 1e-9 && deep.boosted());
        assert!(!l.plan(9000.0, true, p, false).boosted());
        assert_eq!(l.plan(1e9, true, p, false).digital, MAX_DIGITAL);
    }

    #[test]
    fn the_output_follows_e_exactly() {
        let (l, p) = ladder();
        for long in [false, true] {
            let reach = f64::from(l.top(long, p)) * 1984.0 / 128.0 * MAX_DIGITAL;
            for i in 0..2000 {
                let e = 5.0 * 1.005f64.powi(i);
                let plan = l.plan(e, long, p, true);
                let r = plan.request;
                assert!(r.exposure + 4 <= r.frame_length);
                if e < reach {
                    let out = l.exposure(r.exposure, r.analogue_gain) * plan.digital;
                    assert!((out / e - 1.0).abs() < 1e-12, "E {e}: {r:?}");
                    // Only the rounding residual, below the gain's maximum.
                    let residual = (plan.digital - 1.0).abs() <= 0.5 / 128.0;
                    assert!(residual || r.analogue_gain == 1984, "E {e}: {r:?}");
                }
            }
        }
    }

    /// The line time in use turns the periods, a manual exposure and the
    /// long frame into lines: at 13.3 µs the 100 Hz step is 752
    /// lines, 10 000 µs is 752 lines, the 15 fps frame 5012; the file's own
    /// line time changes nothing; a pinned frame length stays.
    #[test]
    fn the_line_time_in_use_counts_the_lines() {
        let (mut l, _) = ladder();
        let file = l.line_time();
        l.set_line_time(file);
        assert_eq!(l, ladder().0);
        let measured = LineTime::from_ps(13_300_000).unwrap();
        l.set_line_time(measured);
        assert_eq!(l.line_time(), measured);
        let p = l.period(LightHz::Hz100);
        assert!((p - 751.8797).abs() < 1e-3, "{p}");
        assert_eq!(l.frame_length(true).get(), 5012);
        let ten_ms = ExposureUs::new(10_000).unwrap();
        let unity = GainX::new(1.0).unwrap();
        assert_eq!(controls(l.manual(ten_ms, unity)), (2500, 752, 128));
        assert_eq!(l.top(false, p), 2256);
        let (mut pinned, _) = ladder();
        pinned.pin(Pinned {
            frame_length: Some(2500),
            exposure: None,
            analogue_gain: None,
        });
        pinned.set_line_time(measured);
        assert_eq!(pinned.frame_length(true).get(), 2500);
    }

    /// A long frame given to `new` that is not the 15 fps floor (the
    /// infrared loop gives the shortest frame) stays when the line time
    /// changes; a long frame that is the floor follows the line time.
    #[test]
    fn a_long_frame_that_is_not_the_floor_stays_when_the_line_time_changes() {
        let sensor = crate::shipped_ov08x40();
        let mode = sensor.modes()[0].clone();
        let min = mode.frame_length().min();
        let measured = LineTime::from_ps(13_300_000).unwrap();
        let mut short = Ladder::new(&sensor, &mode, min);
        assert_eq!(short.frame_length(true), min);
        short.set_line_time(measured);
        assert_eq!(short.frame_length(true), min);
        assert_eq!(short.line_time(), measured);
        let (mut floor, _) = ladder();
        assert_eq!(floor.frame_length(true).get(), 4760);
        floor.set_line_time(measured);
        assert_eq!(floor.frame_length(true).get(), 5012);
    }

    /// A control the driver lacks never moves; with none left, the digital
    /// gain alone follows E inside its range.
    #[test]
    fn pinned_controls_never_move() {
        let (mut l, p) = ladder();
        l.pin(Pinned {
            frame_length: Some(2500),
            exposure: Some(1000),
            analogue_gain: None,
        });
        assert_eq!(l.long_threshold(p), f64::INFINITY);
        for e in [300.0, 1000.0, 8000.0] {
            let plan = l.plan(e, true, p, false);
            let (fl, lines, _) = controls(plan);
            assert_eq!((fl, lines), (2500, 1000), "E {e}");
        }
        l.pin(Pinned {
            frame_length: Some(2500),
            exposure: Some(1000),
            analogue_gain: Some(128),
        });
        let plan = l.plan(1500.0, false, p, false);
        assert_eq!(controls(plan), (2500, 1000, 128));
        assert!((plan.digital - 1.5).abs() < 1e-12);
        assert_eq!(l.plan(1e6, false, p, false).digital, MAX_DIGITAL);
        assert_eq!(
            controls(l.manual(ExposureUs::new(5000).unwrap(), GainX::new(4.0).unwrap())),
            (2500, 1000, 128)
        );
    }
}
