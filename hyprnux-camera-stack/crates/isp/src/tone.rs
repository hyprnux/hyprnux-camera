//! The tone curve, built in one place for both ISP paths.
//!
//! [`ToneCurve::new`] composes the 3A tone curve (`StreamConfig::tone`,
//! 1024 points of linear 0..=1, `None` the identity) with the stream's
//! transfer function into [`LUT_ENTRIES`] f32 values over linear 0..=1.
//! [`lookup`] reads it by linear interpolation, as S8 does on the CPU
//! (`cpu::colour`) and in its kernel (`kernels/output/s8.wgsl`).
//!
//! The full pipeline uploads [`ToneCurve::lut`] as is
//! (`StreamTables::lut`). The light path (`hyprnux-camera-stack-floor`)
//! samples the same curve with [`ToneCurve::codes`] into its integer table,
//! so both paths tone a linear value the same way.
//!
//! Every tone change belongs here: the 3A mid-tone lift and the look keys
//! (contrast, gamma) fold into the curve before the transfer, and both
//! paths follow. [`ToneCurve::of_look`] is that one builder, in this order on linear 0..=1:
//!
//! 1. **lift** ([`Lift`]): the exposure loop darkened the frame to keep
//!    the highlights; the curve gives it back. It is the gain `lift` up to
//!    the shoulder's knee, then a shoulder to white with the same slope at
//!    the knee. Black and white stay; the highlights are compressed into
//!    the room the loop kept. The knee counts from mid-grey
//!    ([`MID_GREY`] · 2^knee, whatever the brightness): a tone up to it
//!    gets back exactly what it lost, a brighter one lands a little lower,
//!    in the shoulder. The [`Shoulder`] is one constant of the look, not a
//!    user key: [`Shoulder::DEFAULT`], the knee on mid-grey and the gentle
//!    bend (the owner's "lift075-knee0-gentle"). `isp-render
//!    --shoulder` tries others.
//! 2. **gamma** `g` (0.1..=10, neutral 2.2): `x^(2.2 / g)`. Higher: lighter
//!    shadows and mid-tones. Black and white stay.
//! 3. **contrast** `c` (0..=2, neutral 1): an S-curve in sRGB-encoded
//!    values, pivoting on mid-grey ([`MID_GREY`]). Between 1 EV under and
//!    1 EV over grey it is the line of slope `c` through grey, so the
//!    encoded gap of two such patches is multiplied by `c` exactly. Beyond,
//!    it bends smoothly (same slope at the joint) to black and to white,
//!    which stay.
//!
//! Then the stream's transfer. A neutral step is skipped, so the neutral
//! look with no lift gives exactly the curve of [`ToneCurve::new`] with no
//! tone. Brightness is not in the curve: it is a gain before all of it
//! (the exposure target, or the digital gain under a locked or manual
//! exposure). Saturation is not either: [`Look::saturate`] folds it into
//! the colour matrix.
//!
//! **Headroom** (`even-light = "strong"`, [`Look::with_headroom`]): the
//! table covers linear 0..=[`HEADROOM`] instead of 0..=1, so whites the
//! colour matrix took above 1 keep a gradient instead of clipping. Before
//! the lift, a roll-off keeps every value up to [`HEADROOM_KNEE`] and bends
//! the rest to 1 at [`HEADROOM`] (the gentle bend, slope 1 at the knee):
//! linear 1 lands at 0.889, and the top code is reached only at
//! [`HEADROOM`]. Its lookup reads `min(c·(1 − q), 1)` with the squeeze
//! `q = 1 − 1/HEADROOM` ([`ToneCurve::squeeze`], the parameter block's
//! `TONE_SQUEEZE` word); every other curve has `q = 0`, the lookup of
//! linear 0..=1 bit for bit.

use crate::stream::{StreamError, Transfer, LUT_ENTRIES};

/// Mid-grey, linear: the exposure loop's target share of white at 0 EV
/// (`hyprnux-camera-stack-aaa`'s `ae::MID_GREY`), the contrast pivot and
/// where the lift's shoulder counts from.
pub const MID_GREY: f64 = 0.18;
/// The largest mid-tone lift, 3 EV: the exposure loop holds the exposure
/// at most 1 EV under the plain metered one for the highlights (`aaa`'s
/// `ae::PROTECT_EV`), and a brightness of up to 2 EV (the settings'
/// `EvComp::MAX`) raises its target over that exposure.
pub const MAX_LIFT: f64 = 8.0;
/// Lift steps per EV: the lift is kept on this grid, so the table is
/// rewritten only when the lift moves by a step (1/64 EV moves a grey by
/// about 0.2 of an 8-bit code).
pub const LIFT_STEPS_PER_EV: f64 = 64.0;
/// The top of a headroom table, linear: one EV over white.
pub const HEADROOM: f64 = 2.0;
/// Where the headroom's roll-off starts, linear.
pub const HEADROOM_KNEE: f64 = 0.75;

/// A look value or lift outside its range.
#[derive(Debug, Clone, Copy, PartialEq, thiserror::Error)]
pub enum LookError {
    #[error("{what} = {value} is not a finite number in {min}..={max}")]
    Range {
        what: &'static str,
        value: f64,
        min: f64,
        max: f64,
    },
    #[error(
        "a shoulder is a knee in EV over mid-grey, optionally followed by \",firm\" or \",gentle\""
    )]
    Shoulder,
}

fn in_range(what: &'static str, value: f64, min: f64, max: f64) -> Result<f64, LookError> {
    if value.is_finite() && (min..=max).contains(&value) {
        Ok(value)
    } else {
        Err(LookError::Range {
            what,
            value,
            min,
            max,
        })
    }
}

/// The 3A's mid-tone lift: a gain on the tones up to the shoulder's knee,
/// so the exposure loop's darkened mid-grey `MID_GREY / gain` lands back
/// on [`MID_GREY`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lift {
    gain: f64,
}

impl Lift {
    /// No lift: the identity.
    pub const NONE: Lift = Lift { gain: 1.0 };

    /// A lift of `gain` (1..=[`MAX_LIFT`], put on the grid of
    /// [`LIFT_STEPS_PER_EV`]).
    pub fn new(gain: f64) -> Result<Lift, LookError> {
        // The loop's `mid / wanted` may land a rounding above the bound.
        let gain = if gain > MAX_LIFT && gain <= MAX_LIFT * (1.0 + 1e-9) {
            MAX_LIFT
        } else {
            gain
        };
        let gain = in_range("the mid-tone lift", gain, 1.0, MAX_LIFT)?;
        let steps = (gain.log2() * LIFT_STEPS_PER_EV).round();
        Ok(Lift {
            gain: (steps / LIFT_STEPS_PER_EV).exp2().min(MAX_LIFT),
        })
    }

    /// The lift on its grid (exactly 1 for none).
    pub const fn gain(self) -> f64 {
        self.gain
    }

    /// The lift in EV.
    pub fn ev(self) -> f64 {
        self.gain.log2()
    }

    /// The lifted value of linear `x` in 0..=1: the gain up to the
    /// shoulder's knee, then a shoulder to white with the same slope at the
    /// knee.
    fn apply(self, x: f64, shoulder: Shoulder) -> f64 {
        let (g, knee) = (self.gain, shoulder.knee());
        let x_knee = knee / g;
        if x <= x_knee {
            g * x
        } else {
            // The slope at the knee, in the shoulder's unit square.
            let slope = (g - knee) / (1.0 - knee);
            let u = (x - x_knee) / (1.0 - x_knee);
            let rise = match shoulder.bend {
                ShoulderBend::Firm => bend(slope, u),
                ShoulderBend::Gentle => gentle_bend(slope, u),
            };
            knee + (1.0 - knee) * rise
        }
    }
}

/// How the lift's shoulder bends to white (see [`Shoulder`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ShoulderBend {
    /// [`bend`]: the slope falls to `2 − k` at white, or to 0 for a
    /// steep knee (k > 2).
    Firm,
    /// [`gentle_bend`]: the slope falls to `1 / k` at white, so the
    /// brightest tones keep some contrast, and the tones under them sit
    /// lower. The look's.
    Gentle,
}

/// The shoulder of the 3A's lift: where the gain ends, in EV over
/// mid-grey (0..=[`Shoulder::MAX_KNEE_EV`]; 0 is [`MID_GREY`] itself), and
/// how it bends to white. Whatever the shoulder, mid-grey gets the full
/// gain, the curve keeps its slope at the knee, rises to white, and leaves
/// black.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Shoulder {
    knee_ev: f64,
    bend: ShoulderBend,
}

impl Default for Shoulder {
    fn default() -> Shoulder {
        Shoulder::DEFAULT
    }
}

impl Shoulder {
    /// The highest knee, EV over mid-grey.
    pub const MAX_KNEE_EV: f64 = 1.0;

    /// The look's shoulder, the same for the daemon and `isp-render`: the
    /// knee on mid-grey, the gentle bend.
    pub const DEFAULT: Shoulder = Shoulder {
        knee_ev: 0.0,
        bend: ShoulderBend::Gentle,
    };

    /// A knee `knee_ev` EV over mid-grey (0..=[`Shoulder::MAX_KNEE_EV`])
    /// and `bend`.
    pub fn new(knee_ev: f64, bend: ShoulderBend) -> Result<Shoulder, LookError> {
        Ok(Shoulder {
            knee_ev: in_range(
                "the shoulder's knee (EV over mid-grey)",
                knee_ev,
                0.0,
                Self::MAX_KNEE_EV,
            )?,
            bend,
        })
    }

    /// From text: `KNEE_EV` (the firm bend) or `KNEE_EV,gentle|firm`.
    pub fn parse(text: &str) -> Result<Shoulder, LookError> {
        let (knee, bend) = text.split_once(',').unwrap_or((text, "firm"));
        let bend = match bend {
            "firm" => ShoulderBend::Firm,
            "gentle" => ShoulderBend::Gentle,
            _ => return Err(LookError::Shoulder),
        };
        let knee_ev = knee.trim().parse().map_err(|_| LookError::Shoulder)?;
        Shoulder::new(knee_ev, bend)
    }

    pub const fn knee_ev(self) -> f64 {
        self.knee_ev
    }

    pub const fn bend(self) -> ShoulderBend {
        self.bend
    }

    /// Where the lift's gain ends, as a linear output value:
    /// `MID_GREY · 2^knee_ev` (0.18 to 0.36), the same for every lift and
    /// every brightness.
    fn knee(self) -> f64 {
        MID_GREY * self.knee_ev.exp2()
    }
}

/// The look keys that live in the tone curve and the colour matrix
/// (design 1.6). Brightness is the exposure target (or a gain), not here.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Look {
    contrast: f64,
    gamma: f64,
    saturation: f64,
    shoulder: Shoulder,
    /// The table covers linear 0..=[`HEADROOM`] (the strong even light).
    headroom: bool,
}

impl Default for Look {
    /// The neutral look: contrast 1, gamma 2.2, saturation 1.
    fn default() -> Look {
        Look::NEUTRAL
    }
}

impl Look {
    pub const NEUTRAL: Look = Look {
        contrast: 1.0,
        gamma: 2.2,
        saturation: 1.0,
        shoulder: Shoulder::DEFAULT,
        headroom: false,
    };

    /// Contrast 0..=2, gamma 0.1..=10, saturation 0..=4; the default
    /// shoulder, no headroom.
    pub fn new(contrast: f64, gamma: f64, saturation: f64) -> Result<Look, LookError> {
        Ok(Look {
            contrast: in_range("contrast", contrast, 0.0, 2.0)?,
            gamma: in_range("gamma", gamma, 0.1, 10.0)?,
            saturation: in_range("saturation", saturation, 0.0, 4.0)?,
            shoulder: Shoulder::DEFAULT,
            headroom: false,
        })
    }

    /// This look with the lift's `shoulder`.
    pub const fn with_shoulder(self, shoulder: Shoulder) -> Look {
        Look { shoulder, ..self }
    }

    /// This look with (`true`) or without the headroom of the strong even
    /// light (see the module documentation).
    pub const fn with_headroom(self, headroom: bool) -> Look {
        Look { headroom, ..self }
    }

    pub const fn headroom(&self) -> bool {
        self.headroom
    }

    pub const fn contrast(&self) -> f64 {
        self.contrast
    }

    pub const fn gamma(&self) -> f64 {
        self.gamma
    }

    pub const fn saturation(&self) -> f64 {
        self.saturation
    }

    pub const fn shoulder(&self) -> Shoulder {
        self.shoulder
    }

    /// `ccm` (camera RGB to linear output RGB, rows of 3 coefficients and
    /// an offset) followed by the saturation matrix `L + s·(I − L)`, each
    /// row of `L` the BT.709 luma weights: greys stay grey, luminance
    /// stays. Saturation 1 returns `ccm` unchanged.
    pub fn saturate(&self, ccm: [[f32; 4]; 3]) -> [[f32; 4]; 3] {
        let s = self.saturation;
        if s == 1.0 {
            return ccm;
        }
        const LUMA: [f64; 3] = [0.2126, 0.7152, 0.0722];
        let m = |i: usize, k: usize| LUMA[k] * (1.0 - s) + if i == k { s } else { 0.0 };
        let mut out = [[0.0f32; 4]; 3];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let sum: f64 = (0..3).map(|k| m(i, k) * f64::from(ccm[k][j])).sum();
                *v = sum as f32;
            }
        }
        out
    }

    /// The gamma step on linear `x` in 0..=1.
    fn gamma_of(&self, x: f64) -> f64 {
        x.powf(2.2 / self.gamma)
    }

    /// The contrast step on linear `x` in 0..=1 (see the module
    /// documentation).
    fn contrast_of(&self, x: f64) -> f64 {
        let c = self.contrast;
        let encode = |v: f64| Transfer::Srgb.encode(v);
        let (p, lo, hi) = (
            encode(MID_GREY),
            encode(MID_GREY / 2.0),
            encode(MID_GREY * 2.0),
        );
        let e = encode(x);
        let s = if e > hi {
            let top = p + c * (hi - p);
            let k = c * (1.0 - hi) / (1.0 - top);
            top + (1.0 - top) * bend(k, (e - hi) / (1.0 - hi))
        } else if e < lo {
            let bottom = p + c * (lo - p);
            let k = c * lo / bottom;
            bottom - bottom * bend(k, (lo - e) / lo)
        } else {
            p + c * (e - p)
        };
        srgb_decode(s.clamp(0.0, 1.0))
    }
}

/// A rise from 0 to 1 over `u` in 0..=1 with slope `k` (≥ 0) at 0,
/// non-decreasing: `k·u + (1 − k)·u²` up to k = 2, then `1 − (1 − u)^k`
/// (the two agree at k = 2).
fn bend(k: f64, u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    if k <= 2.0 {
        k * u + (1.0 - k) * u * u
    } else {
        1.0 - (1.0 - u).powf(k)
    }
}

/// A rise from 0 to 1 over `u` in 0..=1 with slope `k` (> 0) at 0 and
/// `1 / k` at 1, increasing and smooth: `k·u / (1 + (k − 1)·u)`. For k > 1
/// it lies under [`bend`] in the middle and keeps more slope near 1.
fn gentle_bend(k: f64, u: f64) -> f64 {
    let u = u.clamp(0.0, 1.0);
    k * u / (1.0 + (k - 1.0) * u)
}

/// The linear value of sRGB-encoded `e` in 0..=1 ([`Transfer::Srgb`]'s
/// inverse).
fn srgb_decode(e: f64) -> f64 {
    if e <= 0.040_45 {
        e / 12.92
    } else {
        ((e + 0.055) / 1.055).powf(2.4)
    }
}

/// The tone + transfer curve: [`LUT_ENTRIES`] non-decreasing values over
/// linear 0..=1, or 0..=[`HEADROOM`] for a look with headroom (its
/// [`ToneCurve::squeeze`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ToneCurve {
    lut: Vec<f32>,
    squeeze: f32,
}

/// The headroom's roll-off of linear `x` in 0..=[`HEADROOM`]: `x` up to
/// [`HEADROOM_KNEE`], then the gentle bend to 1 at [`HEADROOM`] with slope
/// 1 at the knee.
fn roll_off(x: f64) -> f64 {
    let (k, h) = (HEADROOM_KNEE, HEADROOM);
    if x <= k {
        x
    } else {
        k + (1.0 - k) * gentle_bend((h - k) / (1.0 - k), (x - k) / (h - k))
    }
}

impl ToneCurve {
    /// `tone` (the 3A curve: [`LUT_ENTRIES`] non-decreasing values in
    /// 0..=1; `None` is the identity), then `transfer`, each entry
    /// `transfer(tone[i])` in f64 stored as f32.
    pub fn new(tone: Option<&[f32]>, transfer: Transfer) -> Result<ToneCurve, StreamError> {
        match tone {
            Some(t) => {
                let ok = t.len() == LUT_ENTRIES
                    && t.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v))
                    && t.windows(2).all(|p| p[0] <= p[1]);
                if !ok {
                    return Err(StreamError::Tone(t.len()));
                }
                Ok(ToneCurve::compose(t, transfer))
            }
            None => Ok(ToneCurve::compose(&identity(), transfer)),
        }
    }

    /// The stream default's curve: no 3A tone, the sRGB transfer.
    pub fn srgb() -> ToneCurve {
        ToneCurve::compose(&identity(), Transfer::Srgb)
    }

    /// The one tone builder (see the module documentation): `lift` with
    /// the look's shoulder, then the look's gamma, then its contrast, then
    /// `transfer`; with the look's headroom, over linear 0..=[`HEADROOM`]
    /// after the roll-off, with its squeeze. The neutral look with
    /// [`Lift::NONE`] equals `ToneCurve::new(None, transfer)`.
    pub fn of_look(lift: Lift, look: &Look, transfer: Transfer) -> ToneCurve {
        if look.headroom {
            let mut curve = ToneCurve::compose(&ToneCurve::tone_over(lift, look, true), transfer);
            curve.squeeze = (1.0 - 1.0 / HEADROOM) as f32;
            return curve;
        }
        match ToneCurve::tone_of_look(lift, look) {
            Some(tone) => ToneCurve::compose(&tone, transfer),
            None => ToneCurve::compose(&identity(), transfer),
        }
    }

    /// The 3A tone of [`ToneCurve::of_look`] before the transfer, as a
    /// stream configuration's `tone` takes it ([`LUT_ENTRIES`]
    /// non-decreasing values in 0..=1); `None` for the identity (no lift,
    /// a neutral gamma and contrast). A configuration's tone covers linear
    /// 0..=1: the look's headroom is left out (only
    /// [`ToneCurve::of_look`] carries it, with its squeeze).
    pub fn tone_of_look(lift: Lift, look: &Look) -> Option<Vec<f32>> {
        let (lifted, gamma, contrast) = (lift.gain != 1.0, look.gamma != 2.2, look.contrast != 1.0);
        if !(lifted || gamma || contrast) {
            return None;
        }
        Some(ToneCurve::tone_over(lift, look, false))
    }

    /// The tone of `lift` and `look` over linear 0..=1, or with
    /// `headroom` over 0..=[`HEADROOM`] after the roll-off; each neutral
    /// step skipped.
    fn tone_over(lift: Lift, look: &Look, headroom: bool) -> Vec<f32> {
        let (lifted, gamma, contrast) = (lift.gain != 1.0, look.gamma != 2.2, look.contrast != 1.0);
        let last = (LUT_ENTRIES - 1) as f64;
        let mut previous = 0.0f32;
        (0..LUT_ENTRIES)
            .map(|i| {
                let mut x = i as f64 / last;
                if headroom {
                    x = roll_off(x * HEADROOM);
                }
                if lifted {
                    x = lift.apply(x, look.shoulder);
                }
                if gamma {
                    x = look.gamma_of(x);
                }
                if contrast {
                    x = look.contrast_of(x);
                }
                // Each step is non-decreasing; the f32 store keeps it so.
                let v = (x.clamp(0.0, 1.0) as f32).max(previous);
                previous = v;
                v
            })
            .collect()
    }

    fn compose(tone: &[f32], transfer: Transfer) -> ToneCurve {
        let lut = tone
            .iter()
            .map(|&t| transfer.encode(f64::from(t)) as f32)
            .collect();
        ToneCurve { lut, squeeze: 0.0 }
    }

    /// The table the full pipeline reads.
    pub fn lut(&self) -> &[f32] {
        &self.lut
    }

    /// The squeeze `q` of the table's lookup ([`lookup_squeezed`]): 0, or
    /// `1 − 1/HEADROOM` for a look with headroom.
    pub fn squeeze(&self) -> f32 {
        self.squeeze
    }

    pub fn into_lut(self) -> Vec<f32> {
        self.lut
    }

    /// The toned value of linear `c` (already clamped at 0).
    pub fn at(&self, c: f32) -> f32 {
        lookup_squeezed(&self.lut, self.squeeze, c)
    }

    /// The curve sampled at `points` evenly spaced linear values over
    /// 0..=1 (`points` at least 2), each as an integer code of 0..=`top`:
    /// `⌊at(i / (points − 1))·top + ½⌋` (the light path's table).
    pub fn codes(&self, points: usize, top: u32) -> Vec<u32> {
        let last = points.max(2) - 1;
        let top = f64::from(top);
        (0..=last)
            .map(|i| {
                let c = (i as f64 / last as f64) as f32;
                let v = f64::from(self.at(c)) * top;
                (v + 0.5).floor().clamp(0.0, top) as u32
            })
            .collect()
    }
}

/// The identity tone: entry i is `i / 1023`.
fn identity() -> Vec<f32> {
    (0..LUT_ENTRIES)
        .map(|i| (i as f64 / (LUT_ENTRIES - 1) as f64) as f32)
        .collect()
}

/// S8's lookup of linear `c` (already clamped at 0) in a curve of
/// [`LUT_ENTRIES`] values: `u = min(c, 1)·1023`, `i = min(⌊u⌋, 1022)`,
/// `lut[i] + (lut[i+1] − lut[i])·(u − i)`, in f32.
#[inline]
pub fn lookup(lut: &[f32], c: f32) -> f32 {
    let u = c.min(1.0) * (LUT_ENTRIES - 1) as f32;
    let i = (u.floor() as usize).min(LUT_ENTRIES - 2);
    let f = u - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * f
}

/// [`lookup`] of `c·(1 − squeeze)`, as S8 reads a table with its squeeze
/// (word `TONE_SQUEEZE`): a squeeze of 0 is [`lookup`] bit for bit.
#[inline]
pub fn lookup_squeezed(lut: &[f32], squeeze: f32, c: f32) -> f32 {
    lookup(lut, c * (1.0 - squeeze))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headroom_keeps_a_gradient_above_white() {
        for t in [Transfer::Srgb, Transfer::Bt709] {
            for lift in [Lift::NONE, Lift::new(0.75f64.exp2()).unwrap()] {
                let mild = ToneCurve::of_look(lift, &Look::NEUTRAL, t);
                let strong = ToneCurve::of_look(lift, &Look::NEUTRAL.with_headroom(true), t);
                assert_eq!((mild.squeeze(), strong.squeeze()), (0.0, 0.5));
                assert!(strong.lut().windows(2).all(|w| w[0] <= w[1]));
                // Black stays; the top is reached at HEADROOM only.
                assert_eq!(strong.at(0.0), 0.0);
                assert_eq!(strong.at(HEADROOM as f32), 1.0);
                // The mild table clips from 1 on; the strong one keeps every
                // 8-bit code under 255 up to 1.5 and rises all the way.
                assert_eq!(mild.at(1.0), mild.at(1.5));
                let code = |v: f32| (v * 255.0 + 0.5).floor();
                assert!(code(strong.at(1.5)) < 255.0, "{t:?} {lift:?}");
                let mut last = strong.at(0.9);
                for i in 1..=20 {
                    let v = strong.at(0.9 + 0.05 * i as f32);
                    assert!(v > last, "{t:?} {lift:?} at {}", 0.9 + 0.05 * i as f32);
                    last = v;
                }
                // Up to the knee, the strong table is the mild one, within
                // the coarser grid's interpolation.
                for c in [0.01f32, 0.05, 0.18, 0.4, 0.7] {
                    assert!((strong.at(c) - mild.at(c)).abs() < 2e-3, "{t:?} {c}");
                }
            }
        }
        // The roll-off: slope 1 at the knee, 1 at HEADROOM, linear 1 at
        // 0.889.
        assert_eq!(roll_off(HEADROOM_KNEE), HEADROOM_KNEE);
        assert_eq!(roll_off(HEADROOM), 1.0);
        assert!((roll_off(1.0) - 0.8889).abs() < 1e-4);
        let d = 1e-6;
        assert!(((roll_off(HEADROOM_KNEE + d) - HEADROOM_KNEE) / d - 1.0).abs() < 1e-4);
    }

    #[test]
    fn a_squeeze_of_zero_is_the_plain_lookup() {
        let lut = ToneCurve::srgb().into_lut();
        for i in 0..=4000 {
            let c = i as f32 / 3000.0;
            assert_eq!(
                lookup_squeezed(&lut, 0.0, c).to_bits(),
                lookup(&lut, c).to_bits()
            );
        }
    }

    #[test]
    fn srgb_is_the_identity_tone_through_srgb() {
        let a = ToneCurve::srgb();
        let b = ToneCurve::new(None, Transfer::Srgb).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.lut().len(), LUT_ENTRIES);
        assert_eq!((a.at(0.0), a.at(1.0), a.at(3.0)), (0.0, 1.0, 1.0));
    }

    #[test]
    fn a_bad_tone_is_refused() {
        assert_eq!(
            ToneCurve::new(Some(&[0.5; 10]), Transfer::Srgb),
            Err(StreamError::Tone(10))
        );
        let mut down: Vec<f32> = (0..LUT_ENTRIES).map(|i| i as f32 / 1023.0).collect();
        down[5] = 0.9;
        assert!(ToneCurve::new(Some(&down), Transfer::Linear).is_err());
    }

    #[test]
    fn codes_sample_the_curve() {
        let linear = ToneCurve::new(None, Transfer::Linear).unwrap();
        let codes = linear.codes(4096, 1023);
        assert_eq!(codes.len(), 4096);
        assert_eq!((codes[0], codes[4095]), (0, 1023));
        // 2048/4095 · 1023 = 511.6.
        assert_eq!(codes[2048], 512);
        let srgb = ToneCurve::srgb().codes(4096, 1023);
        assert!(srgb.windows(2).all(|w| w[0] <= w[1]));
        // 18 % grey: sRGB 0.4614 · 1023 = 472.
        assert!((471..=473).contains(&srgb[737]), "{}", srgb[737]);
    }

    const TRANSFERS: [Transfer; 4] = [
        Transfer::Linear,
        Transfer::Srgb,
        Transfer::Bt709,
        Transfer::Gamma22,
    ];

    fn look(contrast: f64, gamma: f64, saturation: f64) -> Look {
        Look::new(contrast, gamma, saturation).unwrap()
    }

    #[test]
    fn the_neutral_look_without_lift_is_the_plain_curve() {
        for t in TRANSFERS {
            let neutral = ToneCurve::of_look(Lift::NONE, &Look::NEUTRAL, t);
            assert_eq!(neutral, ToneCurve::new(None, t).unwrap(), "{t:?}");
            // A lift of 1 changes nothing, whatever the shoulder.
            let lift_one = Lift::new(1.0).unwrap();
            assert_eq!(lift_one, Lift::NONE);
            for shoulder in shoulders() {
                let look = Look::NEUTRAL.with_shoulder(shoulder);
                assert_eq!(ToneCurve::of_look(lift_one, &look, t), neutral);
                assert_eq!(ToneCurve::tone_of_look(lift_one, &look), None);
            }
        }
    }

    #[test]
    fn the_lift_maps_the_darkened_mid_grey_back() {
        for gain in [2.0, 1.681793, 1.5, 1.25] {
            let lift = Lift::new(gain).unwrap();
            let curve = ToneCurve::of_look(lift, &Look::NEUTRAL, Transfer::Linear);
            let got = f64::from(curve.at((MID_GREY / lift.gain()) as f32));
            assert!((got - MID_GREY).abs() < 2e-4, "{gain}: {got}");
            assert_eq!((curve.at(0.0), curve.at(1.0)), (0.0, 1.0));
            assert!(curve.lut().windows(2).all(|w| w[0] <= w[1]));
        }
    }

    /// Every knee the tests try, with both bends.
    fn shoulders() -> Vec<Shoulder> {
        let mut all = Vec::new();
        for knee_ev in [0.0, 0.25, 0.5, 0.75, 1.0] {
            for bend in [ShoulderBend::Firm, ShoulderBend::Gentle] {
                all.push(Shoulder::new(knee_ev, bend).unwrap());
            }
        }
        all
    }

    /// Lifts on their grid, from a step to the most.
    const LIFTS: [f64; 6] = [MAX_LIFT, 2.0, 1.681793, 1.5, 1.25, 1.0109];

    #[test]
    fn the_lift_is_a_gain_up_to_its_knee_then_a_shoulder() {
        for shoulder in shoulders() {
            for gain in LIFTS {
                let lift = Lift::new(gain).unwrap();
                let g = lift.gain();
                let knee = shoulder.knee();
                assert!((MID_GREY..=2.0 * MID_GREY).contains(&knee));
                // The tones up to the knee: the gain, exactly.
                for share in [0.25, 0.5, 1.0, 1.5, 2.0] {
                    let x = (MID_GREY * share / g).min(knee / g);
                    assert!(
                        (lift.apply(x, shoulder) - g * x).abs() < 1e-12,
                        "{shoulder:?} {gain} {share}"
                    );
                }
                // The shoulder: the same slope at the knee, monotone, to white.
                let (x0, h) = (knee / g, 1e-7);
                let slope = (lift.apply(x0 + h, shoulder) - lift.apply(x0, shoulder)) / h;
                assert!((slope - g).abs() < 1e-4, "{shoulder:?} {gain}: {slope}");
                let ys: Vec<f64> = (0..=1000)
                    .map(|i| lift.apply(f64::from(i) / 1000.0, shoulder))
                    .collect();
                assert!(ys.windows(2).all(|w| w[0] <= w[1]));
                assert!((ys[1000] - 1.0).abs() < 1e-12);
            }
        }
    }

    /// The curve of the owner's pick, "lift075-knee0-gentle" (look2),
    /// as `isp-render --lift 1.681793 --shoulder 0,gentle` drew it before
    /// the knee counted from mid-grey: its knee was `1 · mid` with `mid`
    /// the 0 EV target, 0.18, under the cap `(1 + mid) / 2`.
    fn owners_pick(gain: f64, x: f64) -> f64 {
        let mid = MID_GREY;
        let knee = (1.0 * mid).min((1.0 + mid) / 2.0);
        let x_knee = knee / gain;
        if x <= x_knee {
            gain * x
        } else {
            let slope = (gain - knee) / (1.0 - knee);
            knee + (1.0 - knee) * gentle_bend(slope, (x - x_knee) / (1.0 - x_knee))
        }
    }

    #[test]
    fn the_default_shoulder_is_the_owners_pick() {
        let gentle = Shoulder::new(0.0, ShoulderBend::Gentle).unwrap();
        assert_eq!(Shoulder::DEFAULT, gentle);
        assert_eq!(Shoulder::default(), Shoulder::DEFAULT);
        assert_eq!(Look::NEUTRAL.shoulder(), Shoulder::DEFAULT);
        assert_eq!(look(1.2, 2.6, 0.5).shoulder(), Shoulder::DEFAULT);
        assert_eq!(Shoulder::DEFAULT.knee(), MID_GREY);
        // Bit for bit, at +0.75 EV and at every lift.
        for gain in LIFTS {
            let lift = Lift::new(gain).unwrap();
            for i in 0..=4096 {
                let x = f64::from(i) / 4096.0;
                let (now, pick) = (
                    lift.apply(x, Shoulder::DEFAULT),
                    owners_pick(lift.gain(), x),
                );
                assert_eq!(now.to_bits(), pick.to_bits(), "{gain} {x}");
            }
        }
        assert_eq!(Lift::new(1.681793).unwrap().gain(), 0.75f64.exp2());
    }

    /// The local slope of the lift at `x`, centred (one-sided at the ends).
    fn slope_at(lift: Lift, shoulder: Shoulder, x: f64, h: f64) -> f64 {
        let (a, b) = ((x - h).max(0.0), (x + h).min(1.0));
        (lift.apply(b, shoulder) - lift.apply(a, shoulder)) / (b - a)
    }

    #[test]
    fn every_shoulder_is_smooth_monotone_and_gives_mid_grey_its_gain() {
        for shoulder in shoulders() {
            for gain in LIFTS {
                let lift = Lift::new(gain).unwrap();
                let g = lift.gain();
                let what = format!("{shoulder:?} {gain}");
                // Black and white stay.
                assert_eq!(lift.apply(0.0, shoulder), 0.0, "{what}");
                assert!((lift.apply(1.0, shoulder) - 1.0).abs() < 1e-12, "{what}");
                // Mid-grey gets the gain (within 0.5 %), on the curve and
                // through the table.
                let x_mid = MID_GREY / g;
                assert!(
                    (lift.apply(x_mid, shoulder) / MID_GREY - 1.0).abs() < 0.005,
                    "{what}"
                );
                let look = Look::NEUTRAL.with_shoulder(shoulder);
                let curve = ToneCurve::of_look(lift, &look, Transfer::Linear);
                let at_mid = f64::from(curve.at(x_mid as f32));
                assert!((at_mid / MID_GREY - 1.0).abs() < 0.005, "{what}: {at_mid}");
                assert_eq!((curve.at(0.0), curve.at(1.0)), (0.0, 1.0), "{what}");
                assert!(curve.lut().windows(2).all(|w| w[0] <= w[1]), "{what}");
                // Monotone and continuous: on a fine grid each step rises
                // by at most the gain times the step, the steepest slope.
                let n = 100_000;
                let dx = 1.0 / f64::from(n);
                let ys: Vec<f64> = (0..=n)
                    .map(|i| lift.apply(f64::from(i) * dx, shoulder))
                    .collect();
                for w in ys.windows(2) {
                    let rise = w[1] - w[0];
                    assert!(rise >= 0.0 && rise <= g * dx * (1.0 + 1e-9), "{what}");
                }
                // A continuous slope: no jump between neighbouring points,
                // the knee included. The bend's curvature, so the step from
                // one slope to the next, grows as the gain squared.
                let slopes: Vec<f64> = ys.windows(2).map(|w| (w[1] - w[0]) / dx).collect();
                let jump = slopes
                    .windows(2)
                    .map(|w| (w[1] - w[0]).abs())
                    .fold(0.0, f64::max);
                let curvature = (g * g / 4.0).max(1.0);
                assert!(jump < 1e-3 * curvature, "{what}: slope jump {jump}");
                // Read 1e-6 on each side of the knee: the bend's own
                // curvature moves the right-hand slope by up to that much.
                let knee = shoulder.knee() / g;
                let (left, right) = (
                    slope_at(lift, shoulder, knee - 1e-6, 1e-7),
                    slope_at(lift, shoulder, knee + 1e-6, 1e-7),
                );
                assert!(
                    (left - right).abs() < 1e-4 * curvature,
                    "{what}: {left} {right}"
                );
            }
        }
    }

    #[test]
    fn the_gentle_bend_holds_the_middle_and_keeps_slope_at_white() {
        for k in [1.0, 1.2, 1.8315, 2.0, 2.0653, 3.0, 5.0] {
            for i in 0..=100 {
                let u = f64::from(i) / 100.0;
                assert!(gentle_bend(k, u) <= bend(k, u) + 1e-12, "{k} {u}");
            }
            let h = 1e-7;
            let start = gentle_bend(k, h) / h;
            let end = (1.0 - gentle_bend(k, 1.0 - h)) / h;
            assert!((start - k).abs() < 1e-4 * k, "{k}: {start}");
            assert!((end - 1.0 / k).abs() < 1e-4, "{k}: {end}");
        }
        // At +0.75 EV with the knee on mid-grey, linear 0.77 (the wall of
        // the real scene) comes out lower and with more slope.
        let lift = Lift::new(1.681793).unwrap();
        let firm = Shoulder::new(0.0, ShoulderBend::Firm).unwrap();
        let gentle = Shoulder::new(0.0, ShoulderBend::Gentle).unwrap();
        assert!(lift.apply(0.77, gentle) < lift.apply(0.77, firm));
        // The values of the study table (look2/scripts/curve-study.py):
        // the shoulder before the owner's pick, the firm knee, the pick.
        let before = Shoulder::new(1.0, ShoulderBend::Firm).unwrap();
        assert!((lift.apply(0.77, before) - 0.9494).abs() < 1e-4);
        assert!((lift.apply(0.77, firm) - 0.9192).abs() < 1e-4);
        assert!((lift.apply(0.77, gentle) - 0.8694).abs() < 1e-4);
        assert_eq!(
            lift.apply(0.77, Shoulder::DEFAULT),
            lift.apply(0.77, gentle)
        );
        assert!(slope_at(lift, gentle, 0.77, 1e-6) > slope_at(lift, firm, 0.77, 1e-6));
    }

    #[test]
    fn a_shoulder_parses_and_is_in_its_range() {
        let firm = |e| Shoulder::new(e, ShoulderBend::Firm).unwrap();
        assert_eq!(Shoulder::parse("1"), Ok(firm(1.0)));
        assert_eq!(Shoulder::parse("1,firm"), Ok(firm(1.0)));
        assert_eq!(Shoulder::parse("0.5"), Ok(firm(0.5)));
        assert_eq!(Shoulder::parse("0,gentle"), Ok(Shoulder::DEFAULT));
        for bad in [
            "", "x", "-0.1", "1.5", "nan", "inf", "0.5,soft", "0.5,", ",gentle",
        ] {
            assert!(Shoulder::parse(bad).is_err(), "{bad}");
        }
        assert!(Shoulder::new(1.01, ShoulderBend::Gentle).is_err());
        assert_eq!(firm(0.25).knee_ev(), 0.25);
        assert_eq!(firm(0.25).bend(), ShoulderBend::Firm);
    }

    #[test]
    fn a_lift_is_on_its_grid_and_in_its_range() {
        let l = Lift::new(1.3).unwrap();
        let steps = l.ev() * LIFT_STEPS_PER_EV;
        assert!((steps - steps.round()).abs() < 1e-9, "{steps}");
        assert!((l.gain() - 1.3).abs() < 1.3 * (0.5f64 / 64.0).exp2() - 1.3 + 1e-12);
        assert_eq!(
            Lift::new(MAX_LIFT * (1.0 + 1e-12)).unwrap().gain(),
            MAX_LIFT
        );
        assert!(Lift::new(0.9).is_err());
        assert!(Lift::new(MAX_LIFT * 1.25).is_err());
        assert!(Lift::new(f64::NAN).is_err());
        assert!(Look::new(2.5, 2.2, 1.0).is_err());
        assert!(Look::new(1.0, 0.05, 1.0).is_err());
        assert!(Look::new(1.0, 2.2, 4.5).is_err());
    }

    #[test]
    fn contrast_multiplies_the_encoded_gap_around_grey() {
        let srgb = |x: f64| Transfer::Srgb.encode(x);
        for c in [0.0, 0.5, 1.5, 2.0] {
            let curve = ToneCurve::of_look(Lift::NONE, &look(c, 2.2, 1.0), Transfer::Srgb);
            let at = |x: f64| f64::from(curve.at(x as f32));
            let gap = at(2.0 * MID_GREY) - at(MID_GREY / 2.0);
            let want = c * (srgb(2.0 * MID_GREY) - srgb(MID_GREY / 2.0));
            assert!((gap - want).abs() < 2e-3, "c {c}: gap {gap} want {want}");
            assert!((at(MID_GREY) - srgb(MID_GREY)).abs() < 1e-3, "c {c}");
            assert_eq!((curve.at(0.0), curve.at(1.0)), (0.0, 1.0), "c {c}");
            assert!(curve.lut().windows(2).all(|w| w[0] <= w[1]), "c {c}");
        }
    }

    #[test]
    fn gamma_is_a_power_before_the_transfer() {
        for g in [1.0, 4.4] {
            let curve = ToneCurve::of_look(Lift::NONE, &look(1.0, g, 1.0), Transfer::Srgb);
            let want = Transfer::Srgb.encode(MID_GREY.powf(2.2 / g));
            assert!((f64::from(curve.at(MID_GREY as f32)) - want).abs() < 1e-3);
            assert_eq!((curve.at(0.0), curve.at(1.0)), (0.0, 1.0));
        }
    }

    #[test]
    fn saturation_keeps_greys_and_luminance() {
        let ccm = [
            [1.5, -0.3, -0.2, 0.0],
            [-0.2, 1.4, -0.2, 0.01],
            [-0.1, -0.4, 1.5, 0.0],
        ];
        assert_eq!(Look::NEUTRAL.saturate(ccm), ccm);
        let apply = |m: [[f32; 4]; 3], rgb: [f64; 3]| -> [f64; 3] {
            [0, 1, 2].map(|i| {
                (0..3).map(|k| f64::from(m[i][k]) * rgb[k]).sum::<f64>() + f64::from(m[i][3])
            })
        };
        let luma = |v: [f64; 3]| 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2];
        for s in [0.0, 0.5, 2.0] {
            let m = look(1.0, 2.2, s).saturate(ccm);
            let before = apply(ccm, [0.3, 0.5, 0.2]);
            let after = apply(m, [0.3, 0.5, 0.2]);
            assert!((luma(after) - luma(before)).abs() < 1e-6, "s {s}");
            for i in 0..3 {
                let want = luma(before) + s * (before[i] - luma(before));
                assert!((after[i] - want).abs() < 1e-6, "s {s} channel {i}");
            }
        }
        let grey = look(1.0, 2.2, 3.0).saturate([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ]);
        let g = apply(grey, [0.4, 0.4, 0.4]);
        assert!(g.iter().all(|v| (v - 0.4).abs() < 1e-6), "{g:?}");
    }
}
