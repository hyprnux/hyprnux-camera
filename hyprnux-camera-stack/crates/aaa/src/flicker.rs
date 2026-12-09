//! The flicker detector (design §4, "Flicker-locked steps", detection):
//! which mains frequency lights the scene.
//!
//! A lamp on 50 Hz mains flickers at 100 Hz, on 60 Hz at 120 Hz. The
//! rolling shutter turns it into bands: row r of frame k integrates the
//! light over its exposure T, so its level carries
//! m·sinc(ωT/2)·cos(ω(t_k + τ_r − T/2) + ψ), with t_k the frame's start,
//! τ_r the row's readout time and ψ the lamp's phase.
//!
//! Per frequency and frame:
//! 1. X_k, the single-bin DFT of the row profile normalized by its mean
//!    (Goertzel's recurrence over a whole number of light periods): the
//!    normalization cancels the scene's level, so an AE step too;
//! 2. differenced frame to frame: the scene's own rows cancel, while the
//!    flicker term turns by ω × the frame period and scales by the
//!    exposure's sinc, both known, so
//!    Y_k = (X_k − X_{k−1}) / (h_k·u_k − h_{k−1}·u_{k−1}),
//!    h = sinc(ωT/2)·e^{−iωT/2}, u = e^{iωt}, estimates m·e^{iψ}/2: the
//!    same on every frame under that flicker, anything else under motion
//!    or noise;
//! 3. a sequential two-hypothesis test (Wald's SPRT): two consecutive Y in
//!    phase within 60° and both at least 0.5 % (a 1 % modulation) are
//!    evidence for "flicker at f" (expected in 80 % of pairs), anything
//!    else for "none" (expected in 80 %). The log-likelihood ratio is
//!    clamped between its two bounds, so each decision holds until the
//!    evidence reaches the other bound.
//!
//! A blind case gives no evidence: the denominator under 0.3 means the
//! frame period is a whole number of light periods (the bands stand still,
//! like the scene) or the exposure is (they integrate away). A frequency
//! never decided is unknown; a blind one keeps its last decision, so the
//! lock that hides a flicker does not lift itself.

use std::f64::consts::{LN_2, TAU};
use std::ops::{Div, Mul, Sub};

use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::stats::FrameStats;
use hyprnux_camera_stack_sensor::units::{FrameIndex, LineTime};

/// The smallest flicker term the test counts: |Y| = m/2 for a modulation
/// depth m of 1 %.
pub const MIN_AMPLITUDE: f64 = 0.005;
/// Two estimates agree within 60°.
const MIN_COSINE: f64 = 0.5;
/// The denominator under which a frequency is blind for this frame pair.
pub const MIN_OBSERVABLE: f64 = 0.3;
/// One piece of evidence: ln(0.8 / 0.2), either way.
const EVIDENCE: f64 = 2.0 * LN_2;
/// "Flicker": 4 agreeing pairs from undecided, 6 more than disagreeing
/// from "none".
const PRESENT: f64 = 5.5;
/// "None": 2 disagreeing pairs from undecided.
const ABSENT: f64 = -2.7;

/// The frequency a flickering light pulses at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LightHz {
    /// 50 Hz mains.
    Hz100,
    /// 60 Hz mains.
    Hz120,
}

impl LightHz {
    pub const fn hz(self) -> f64 {
        match self {
            LightHz::Hz100 => 100.0,
            LightHz::Hz120 => 120.0,
        }
    }
}

/// What the detector reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Flicker {
    /// No flicker at either frequency.
    Absent,
    Present(LightHz),
    /// Not enough evidence, or a blind case.
    Unknown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Decision {
    Undecided,
    Absent,
    Present,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Complex {
    re: f64,
    im: f64,
}

impl Complex {
    fn polar(r: f64, theta: f64) -> Complex {
        Complex {
            re: r * theta.cos(),
            im: r * theta.sin(),
        }
    }

    fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Re(self · conj(other)): |self|·|other|·cos of the angle between.
    fn dot(self, other: Complex) -> f64 {
        self.re * other.re + self.im * other.im
    }

    fn scale(self, k: f64) -> Complex {
        Complex {
            re: self.re * k,
            im: self.im * k,
        }
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, o: Complex) -> Complex {
        Complex {
            re: self.re - o.re,
            im: self.im - o.im,
        }
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, o: Complex) -> Complex {
        Complex {
            re: self.re * o.re - self.im * o.im,
            im: self.re * o.im + self.im * o.re,
        }
    }
}

impl Div for Complex {
    type Output = Complex;
    fn div(self, o: Complex) -> Complex {
        let d = o.re * o.re + o.im * o.im;
        Complex {
            re: (self.re * o.re + self.im * o.im) / d,
            im: (self.im * o.re - self.re * o.im) / d,
        }
    }
}

/// sin(x)/x.
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        x.sin() / x
    }
}

/// The test at one frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Bin {
    light: LightHz,
    /// ω·t of the frame, from the last reset, mod 2π.
    phase: f64,
    /// The last frame's X and h·u.
    last: Option<(Complex, Complex)>,
    /// The last frame pair's Y.
    estimate: Option<Complex>,
    llr: f64,
    decision: Decision,
    /// |Y| of the last agreeing pair.
    amplitude: f64,
}

impl Bin {
    const fn new(light: LightHz) -> Bin {
        Bin {
            light,
            phase: 0.0,
            last: None,
            estimate: None,
            llr: 0.0,
            decision: Decision::Undecided,
            amplitude: 0.0,
        }
    }

    fn reset(&mut self) {
        self.phase = 0.0;
        self.last = None;
        self.estimate = None;
    }

    /// One frame: its row profile, the time since the last frame's start
    /// (`None` after a reset), its exposure and the line time, in seconds.
    fn update(&mut self, rows: &[i32], since: Option<f64>, exposure: f64, line: f64) {
        let omega = TAU * self.light.hz();
        match since {
            Some(dt) => self.phase = (self.phase + omega * dt) % TAU,
            None => self.reset(),
        }
        let Some(x) = dft(rows, omega * 2.0 * line) else {
            self.reset();
            return;
        };
        let half = omega * exposure / 2.0;
        let hu = Complex::polar(sinc(half), -half) * Complex::polar(1.0, self.phase);
        if let Some((x0, hu0)) = self.last {
            let w = hu - hu0;
            if w.norm() >= MIN_OBSERVABLE {
                let y = (x - x0) / w;
                if let Some(y0) = self.estimate {
                    self.weigh(y, y0);
                }
                self.estimate = Some(y);
            } else {
                self.estimate = None;
            }
        }
        self.last = Some((x, hu));
    }

    fn weigh(&mut self, y: Complex, y0: Complex) {
        let (a, b) = (y.norm(), y0.norm());
        let agree = a >= MIN_AMPLITUDE && b >= MIN_AMPLITUDE && y.dot(y0) >= MIN_COSINE * a * b;
        let step = if agree { EVIDENCE } else { -EVIDENCE };
        self.llr = (self.llr + step).clamp(ABSENT, PRESENT);
        if agree {
            self.amplitude = a;
        }
        if self.llr >= PRESENT {
            self.decision = Decision::Present;
        } else if self.llr <= ABSENT {
            self.decision = Decision::Absent;
        }
    }
}

/// X: the DFT bin of `rows` normalized by their mean at `step` radians per
/// row, over the most whole periods that fit (`None`: not one fits, or no
/// light).
fn dft(rows: &[i32], step: f64) -> Option<Complex> {
    let per_period = TAU / step;
    let n = ((rows.len() as f64 / per_period).floor() * per_period).round() as usize;
    if n == 0 || n > rows.len() {
        return None;
    }
    let rows = &rows[..n];
    let mean = rows.iter().map(|&r| f64::from(r)).sum::<f64>() / n as f64;
    if mean <= 0.0 {
        return None;
    }
    // Goertzel: s_j = x_j + 2cos(ω)·s_{j−1} − s_{j−2}; then
    // Σ x_j e^{−iωj} = e^{−iω(n−1)}·(s_{n−1} − e^{−iω}·s_{n−2}).
    let coeff = 2.0 * step.cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for &r in rows {
        let s = f64::from(r) + coeff * s1 - s2;
        s2 = s1;
        s1 = s;
    }
    let y = Complex { re: s1, im: 0.0 } - Complex::polar(s2, -step);
    let x = y * Complex::polar(1.0, -step * (n as f64 - 1.0));
    Some(x.scale(1.0 / (mean * n as f64)))
}

/// The flicker detector of one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct FlickerDetector {
    line_s: f64,
    bins: [Bin; 2],
    /// The last frame fed and its frame length, lines.
    last: Option<(FrameIndex, u32)>,
}

impl FlickerDetector {
    pub fn new(line_time: LineTime) -> FlickerDetector {
        FlickerDetector {
            line_s: line_time.ps() as f64 * 1e-12,
            bins: [Bin::new(LightHz::Hz100), Bin::new(LightHz::Hz120)],
            last: None,
        }
    }

    /// Takes `line_time` as the one the rows and exposures are counted with
    /// (the frame clock measured it): what was gathered with the
    /// other one starts over, decisions stay.
    pub fn set_line_time(&mut self, line_time: LineTime) {
        self.line_s = line_time.ps() as f64 * 1e-12;
        self.reset();
    }

    /// A frame that cannot feed the test (unusable, or lost): the next
    /// differences start over. Decisions stay.
    pub fn reset(&mut self) {
        self.last = None;
        for bin in &mut self.bins {
            bin.reset();
        }
    }

    /// One usable frame: its index, the controls it had, its statistics.
    pub fn update(&mut self, frame: FrameIndex, controls: ControlState, stats: &FrameStats) {
        let since = self
            .last
            .filter(|&(k, _)| k.plus(1) == frame)
            .map(|(_, lines)| f64::from(lines) * self.line_s);
        self.last = Some((frame, controls.frame_length.get()));
        let exposure = f64::from(controls.exposure.get()) * self.line_s;
        for bin in &mut self.bins {
            bin.update(stats.rows(), since, exposure, self.line_s);
        }
    }

    pub fn verdict(&self) -> Flicker {
        let [b100, b120] = &self.bins;
        match (b100.decision, b120.decision) {
            (Decision::Present, Decision::Present) if b120.amplitude > b100.amplitude => {
                Flicker::Present(LightHz::Hz120)
            }
            (Decision::Present, _) => Flicker::Present(LightHz::Hz100),
            (_, Decision::Present) => Flicker::Present(LightHz::Hz120),
            (Decision::Absent, Decision::Absent) => Flicker::Absent,
            _ => Flicker::Unknown,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINE: f64 = 14e-6;

    /// A row profile of 1088 quad rows: a fixed texture times a flicker of
    /// depth `m` at `hz`, frame starting at `t0`, exposure `exp` seconds.
    fn rows(texture: &[f64], m: f64, hz: f64, t0: f64, exp: f64) -> Vec<i32> {
        let w = TAU * hz;
        (0..1088)
            .map(|r| {
                let end = t0 + 2.0 * r as f64 * LINE;
                let mean = if m == 0.0 {
                    1.0
                } else {
                    1.0 + m * ((w * end).sin() - (w * (end - exp)).sin()) / (w * exp)
                };
                (1e6 * texture[r] * mean) as i32
            })
            .collect()
    }

    fn texture() -> Vec<f64> {
        (0..1088)
            .map(|r| 1.0 + 0.3 * ((r as f64) * 0.013).sin() + 0.1 * ((r % 7) as f64))
            .collect()
    }

    /// Feeds `frames` frames at `fl` lines and `exp_lines`, returns the
    /// verdict after each.
    fn run(m: f64, hz: f64, fl: u32, exp_lines: u32, frames: u64) -> Vec<Flicker> {
        let line = LineTime::from_ns(14_000).unwrap_or_else(|e| panic!("{e}"));
        let mut d = FlickerDetector::new(line);
        let tex = texture();
        let mut stats = hyprnux_camera_stack_sensor::stats::FrameStats::new(
            hyprnux_camera_stack_sensor::units::Rect::new(2, 0, 3852, 2176)
                .unwrap_or_else(|e| panic!("{e}")),
            16,
            12,
        )
        .unwrap_or_else(|e| panic!("{e}"));
        let controls = ControlState {
            frame_length: hyprnux_camera_stack_sensor::units::Lines::saturating(fl),
            exposure: hyprnux_camera_stack_sensor::units::Lines::saturating(exp_lines),
            analogue_gain: hyprnux_camera_stack_sensor::units::GainCode::new(128)
                .unwrap_or_else(|e| panic!("{e}")),
            digital_gain: hyprnux_camera_stack_sensor::units::GainCode::new(2560)
                .unwrap_or_else(|e| panic!("{e}")),
        };
        let exp = f64::from(exp_lines) * LINE;
        (0..frames)
            .map(|k| {
                let t0 = 0.0123 + k as f64 * f64::from(fl) * LINE;
                stats.rows[..1088].copy_from_slice(&rows(&tex, m, hz, t0, exp));
                d.update(FrameIndex::new(k), controls, &stats);
                d.verdict()
            })
            .collect()
    }

    #[test]
    fn a_flicker_is_named_within_a_few_frames() {
        for (hz, light) in [(100.0, LightHz::Hz100), (120.0, LightHz::Hz120)] {
            let v = run(0.05, hz, 2500, 214, 40);
            let first = v.iter().position(|&f| f == Flicker::Present(light));
            assert!(first.is_some_and(|k| k < 12), "{hz} Hz: {v:?}");
            assert!(v[first.unwrap_or(0)..]
                .iter()
                .all(|&f| f == Flicker::Present(light)));
        }
    }

    #[test]
    fn a_steady_light_is_absent() {
        let v = run(0.0, 100.0, 2500, 214, 20);
        assert_eq!(v[19], Flicker::Absent, "{v:?}");
    }

    #[test]
    fn blind_cases_are_unknown() {
        // 120 Hz at a 66.64 ms frame: 7.997 periods, the bands stand still.
        let v = run(0.05, 120.0, 4760, 214, 40);
        assert!(v.iter().all(|&f| f == Flicker::Unknown), "{v:?}");
        // 100 Hz with a 10 ms exposure: the bands integrate away.
        let v = run(0.05, 100.0, 2500, 714, 40);
        assert!(v.iter().all(|&f| f == Flicker::Unknown), "{v:?}");
    }
}
