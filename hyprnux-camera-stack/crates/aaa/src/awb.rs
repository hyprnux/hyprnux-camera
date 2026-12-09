//! The white-balance loop (design §4, "AWB: A2, locus-constrained Bayesian
//! zones"): the gains that make the light's white grey, one decision per
//! frame.
//!
//! - Zones: means in linear camera RGB (sensor-referred, before any gain);
//!   a zone counts when at most 2 % of its quads clip, its green is at
//!   least 2 % of white and it has 16 quads or more. Its chroma is
//!   (ln R/G, ln B/G).
//! - Calibrated: candidates on the camera's white locus from 125 to 500
//!   mired in 5-mired steps × 5 tints in [−0.04, 0.04] (log-chroma units
//!   across the locus). Each zone within 0.08 of the locus votes for its
//!   nearest candidates (triangles of ±3 steps in mired around its
//!   projection on the locus, ±0.02 in tint);
//!   the gray-edge estimate (adjacent zones' differences) votes with a
//!   quarter of the zones' weight; the best-scored candidate, refined by
//!   a parabola in mired, is the estimate. The prior over mired is flat
//!   until the calibration session gives one (with the lux proxy's
//!   scale): coloured zones scatter, grey ones agree.
//! - Uncalibrated: shades of gray, p = 6, over the same zones; the gains
//!   are flagged `uncalibrated`.
//! - Smoothing: the white point moves by α = 0.15 of the gap per frame,
//!   starting when the gap passes 4 mired (or 0.01 in tint) and stopping
//!   under 1 mired (0.0025); uncalibrated, on (ln R/G, ln B/G), from 0.012
//!   and to 0.003 (about the same at the locus's slope). The first
//!   estimate of a stream is taken whole. The loop holds while the AE's
//!   error is above 1 EV, on unusable frames and when no zone counts.
//! - Settings: lock holds the white point; a manual temperature sets it
//!   on the measured locus (calibrated, which always wins) or, without
//!   one, on an approximate locus ([`ApproxLocus`], the gains flagged
//!   `approximate`). `awb-clip = false` keeps the zones that clip.
//!
//! Fixed size: a frame allocates nothing.

use hyprnux_camera_stack_sensor::calib::Locus;
use hyprnux_camera_stack_sensor::settings::WhiteBalance;
use hyprnux_camera_stack_sensor::stats::{FrameStats, Zone, B, GB, GR, R};
use hyprnux_camera_stack_sensor::tuning::ColourData;

use crate::colour::{bracket, invert3};

/// A zone with more clipped quads than this share is left out.
pub const CLIPPED_SHARE: f64 = 0.02;
/// The slope of log2 R/B per mired of the approximate locus without
/// matrices: the Planckian white's in linear BT.709 between 2800 and
/// 6500 K (Kim et al.'s cubic), split evenly between R/G and B/G.
pub const GENERIC_SLOPE: f64 = 0.0152;

/// XYZ to linear BT.709 (sRGB primaries, D65 white).
const XYZ_TO_709: [[f64; 3]; 3] = [
    [3.240_454_2, -1.537_138_5, -0.498_531_4],
    [-0.969_266_0, 1.876_010_8, 0.041_556_0],
    [0.055_643_4, -0.204_025_9, 1.057_225_2],
];

/// The Planckian white of `kelvin` in CIE xy: the cubic of Kim et al.
/// (2002), 1667..=25000 K.
fn planck_xy(kelvin: f64) -> [f64; 2] {
    let t = kelvin.clamp(1667.0, 25000.0);
    let (t1, t2, t3) = (1e3 / t, 1e6 / (t * t), 1e9 / (t * t * t));
    let x = if t <= 4000.0 {
        -0.266_123_9 * t3 - 0.234_358_9 * t2 + 0.877_695_6 * t1 + 0.179_910
    } else {
        -3.025_846_9 * t3 + 2.107_037_9 * t2 + 0.222_634_7 * t1 + 0.240_390
    };
    let (x2, x3) = (x * x, x * x * x);
    let y = if t <= 2222.0 {
        -1.106_381_4 * x3 - 1.348_110_20 * x2 + 2.185_558_32 * x - 0.202_196_83
    } else if t <= 4000.0 {
        -0.954_947_6 * x3 - 1.374_185_93 * x2 + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x3 - 5.873_386_70 * x2 + 3.751_129_97 * x - 0.370_014_83
    };
    [x, y]
}

/// The Planckian white at `mired` in linear BT.709 (Y = 1).
fn planck_709(mired: f64) -> [f64; 3] {
    let [x, y] = planck_xy(1e6 / mired);
    let xyz = [x / y, 1.0, (1.0 - x - y) / y];
    XYZ_TO_709.map(|row| row[0] * xyz[0] + row[1] * xyz[1] + row[2] * xyz[2])
}

/// A white locus for a manual temperature when the sensor has no measured
/// one (`locus-*`): how the white's chroma (ln R/G, ln B/G) moves with
/// the temperature, from the Planckian locus taken to camera RGB through
/// the inverse of the sensor's colour matrix at that temperature (the
/// `ccm-*` interpolated in mired). Without matrices, [`GENERIC_SLOPE`].
///
/// It gives how the white moves, not where it sits: the camera's own
/// white is the loop's estimate when manual starts, taken to be at the
/// data's fallback temperature (`ccm-fallback-kelvin`), and the manual
/// temperature moves it from there. Taking the matrices' inverse as the
/// camera's absolute response would put every white near gains of 1, far
/// green on a raw sensor.
#[derive(Debug, Clone, PartialEq)]
pub struct ApproxLocus {
    /// Per mired step, the white's chroma relative to the others.
    chroma: [[f64; 2]; MIREDS],
    fallback: f64,
    from_matrices: bool,
}

impl ApproxLocus {
    pub fn new(data: &ColourData) -> ApproxLocus {
        let mut chroma = [[0.0; 2]; MIREDS];
        let mut from_matrices = !data.ccm().is_empty();
        for (i, c) in chroma.iter_mut().enumerate() {
            let m = mired_of(i as f64);
            let camera = if data.ccm().is_empty() {
                None
            } else {
                let (a, b, t) = bracket(data.ccm(), m);
                let (ma, mb) = (a.m.rows(), b.m.rows());
                let at: [[f64; 3]; 3] = std::array::from_fn(|r| {
                    std::array::from_fn(|k| ma[r][k] + t * (mb[r][k] - ma[r][k]))
                });
                let w = planck_709(m);
                invert3(&at).map(|inv| inv.map(|row| row[0] * w[0] + row[1] * w[1] + row[2] * w[2]))
            };
            *c = match camera {
                Some([r, g, b]) if r > 0.0 && g > 0.0 && b > 0.0 => [(r / g).ln(), (b / g).ln()],
                _ => {
                    from_matrices = false;
                    let half = 0.5 * GENERIC_SLOPE * std::f64::consts::LN_2 * m;
                    [half, -half]
                }
            };
        }
        if !from_matrices {
            for (i, c) in chroma.iter_mut().enumerate() {
                let half = 0.5 * GENERIC_SLOPE * std::f64::consts::LN_2 * mired_of(i as f64);
                *c = [half, -half];
            }
        }
        ApproxLocus {
            chroma,
            fallback: data.fallback_mired(),
            from_matrices,
        }
    }

    /// From the sensor's matrices (else the generic slope).
    pub const fn from_matrices(&self) -> bool {
        self.from_matrices
    }

    /// The white's chroma at `mired`, relative (linear between the steps,
    /// the end steps beyond them).
    pub fn at(&self, mired: f64) -> [f64; 2] {
        let x = ((mired - MIRED_FIRST) / MIRED_STEP).clamp(0.0, (MIREDS - 1) as f64);
        let i = (x as usize).min(MIREDS - 2);
        let t = x - i as f64;
        let (a, b) = (self.chroma[i], self.chroma[i + 1]);
        [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
    }

    /// The white at `mired` of a camera whose white at the fallback
    /// temperature is `base`.
    fn white(&self, base: [f64; 2], mired: f64) -> [f64; 2] {
        let (to, from) = (self.at(mired), self.at(self.fallback));
        [base[0] + to[0] - from[0], base[1] + to[1] - from[1]]
    }

    /// The white at the fallback temperature of a camera whose white at
    /// `mired` is `white`.
    fn base(&self, white: [f64; 2], mired: f64) -> [f64; 2] {
        let (to, from) = (self.at(mired), self.at(self.fallback));
        [white[0] - to[0] + from[0], white[1] - to[1] + from[1]]
    }
}
/// A zone whose green is below this share of white is left out.
pub const DARK_SHARE: f64 = 0.02;
/// A zone with fewer quads is left out.
pub const MIN_QUADS: u32 = 16;
/// The candidates' mired range and step.
pub const MIRED_FIRST: f64 = 125.0;
pub const MIRED_STEP: f64 = 5.0;
const MIREDS: usize = 76;
/// The candidates' tints, log-chroma units across the locus.
pub const TINTS: [f64; 5] = [-0.04, -0.02, 0.0, 0.02, 0.04];
/// A zone farther from the locus does not vote.
pub const VOTE_REACH: f64 = 0.08;
/// The gray-edge estimate's weight, a share of the zones'.
const GRAY_EDGE_SHARE: f64 = 0.25;
/// The smoothing's step, a share of the gap.
pub const ALPHA: f64 = 0.15;
/// Calibrated: start beyond (mired, tint), stop under.
pub const START: [f64; 2] = [4.0, 0.01];
pub const STOP: [f64; 2] = [1.0, 0.0025];
/// Uncalibrated: start beyond, stop under, on (ln R/G, ln B/G).
pub const START_LOG: [f64; 2] = [0.012, 0.012];
pub const STOP_LOG: [f64; 2] = [0.003, 0.003];
/// The AE error above which the loop holds, EV.
pub const HOLD_AE_EV: f64 = 1.0;
const SHADES_P: f64 = 6.0;

/// The candidates of one locus: each mired step's white (tint 0) and the
/// unit vector across the locus there.
#[derive(Debug, Clone, PartialEq)]
pub struct LocusTable {
    white: [[f64; 2]; MIREDS],
    across: [[f64; 2]; MIREDS],
}

impl LocusTable {
    pub fn new(locus: &Locus) -> LocusTable {
        let mut t = LocusTable {
            white: [[0.0; 2]; MIREDS],
            across: [[0.0; 2]; MIREDS],
        };
        for i in 0..MIREDS {
            let m = mired_of(i as f64);
            let w = locus.log_white(m, 0.0);
            let a = locus.log_white(m, 1.0);
            t.white[i] = w;
            t.across[i] = [a[0] - w[0], a[1] - w[1]];
        }
        t
    }
}

fn mired_of(index: f64) -> f64 {
    MIRED_FIRST + MIRED_STEP * index
}

/// The white point the gains come from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Point {
    /// (mired, tint) on the calibrated locus.
    Locus([f64; 2]),
    /// (ln R/G, ln B/G), uncalibrated.
    Chroma([f64; 2]),
    /// (ln R/G, ln B/G) of a manual temperature (mired) on the approximate
    /// locus, uncalibrated.
    Approx([f64; 2], f64),
}

/// What the loop gives the image processing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WhiteGains {
    /// R, G, B gains (G = 1).
    pub gains: [f64; 3],
    /// The white point's temperature, when calibrated or set by hand.
    pub mired: Option<f64>,
    pub uncalibrated: bool,
    /// A manual temperature placed on the approximate locus
    /// ([`ApproxLocus`]): the page labels it approximate.
    pub approximate: bool,
}

/// The white-balance loop of one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Awb {
    /// White, green DN above black.
    white_dn: f64,
    point: Option<Point>,
    moving: bool,
    scores: [[f64; TINTS.len()]; MIREDS],
    /// A zone with more clipped quads than this share is left out
    /// ([`CLIPPED_SHARE`]; 1 with `awb-clip = false`).
    clipped_share: f64,
}

impl Awb {
    /// The loop for a sensor whose green clips at `white_dn` DN above
    /// black.
    pub fn new(white_dn: f64) -> Awb {
        Awb {
            white_dn,
            point: None,
            moving: false,
            scores: [[0.0; TINTS.len()]; MIREDS],
            clipped_share: CLIPPED_SHARE,
        }
    }

    /// `awb-clip`: true leaves out the zones over [`CLIPPED_SHARE`]
    /// clipped (the default), false keeps every zone however much clips.
    pub fn set_clip(&mut self, awb_clip: bool) {
        self.clipped_share = if awb_clip { CLIPPED_SHARE } else { 1.0 };
    }

    /// Starts over on a new calibration (or none): the next estimate is
    /// taken whole.
    pub fn restart(&mut self) {
        self.point = None;
        self.moving = false;
    }

    /// The gains of the white point (neutral before the first estimate).
    pub fn gains(&self, locus: Option<&Locus>) -> WhiteGains {
        let (log, mired, approximate) = match (self.point, locus) {
            (Some(Point::Locus([m, t])), Some(l)) => (l.log_white(m, t), Some(m), false),
            (Some(Point::Chroma(c)), _) => (c, None, false),
            (Some(Point::Approx(c, m)), _) => (c, Some(m), true),
            _ => ([0.0; 2], None, false),
        };
        WhiteGains {
            gains: [(-log[0]).exp(), 1.0, (-log[1]).exp()],
            mired,
            uncalibrated: locus.is_none(),
            approximate,
        }
    }

    /// One frame: `stats` taken with the controls the AE judged with
    /// error `ae_error_ev`, under the white-balance setting `mode`; a
    /// manual temperature without a locus holds.
    pub fn update(
        &mut self,
        stats: &FrameStats,
        calibrated: Option<(&Locus, &LocusTable)>,
        mode: WhiteBalance,
        ae_error_ev: f64,
    ) {
        self.update_with(stats, calibrated, None, mode, ae_error_ev);
    }

    /// [`Awb::update`], a manual temperature without a locus placed on
    /// `approx`: from the white in force (on the approximate locus, or the
    /// loop's estimate taken at the fallback temperature), or this frame's
    /// estimate when there is none yet (under the AE's hold rule).
    pub fn update_with(
        &mut self,
        stats: &FrameStats,
        calibrated: Option<(&Locus, &LocusTable)>,
        approx: Option<&ApproxLocus>,
        mode: WhiteBalance,
        ae_error_ev: f64,
    ) {
        match (mode, calibrated, approx) {
            (WhiteBalance::Lock, _, _) | (WhiteBalance::Manual { .. }, None, None) => return,
            (WhiteBalance::Manual { kelvin }, Some(_), _) => {
                self.point = Some(Point::Locus([kelvin.mired(), 0.0]));
                self.moving = false;
                return;
            }
            (WhiteBalance::Manual { kelvin }, None, Some(approx)) => {
                let m = kelvin.mired();
                let base = match self.point {
                    Some(Point::Approx(_, at)) if at == m => return,
                    Some(Point::Approx(c, at)) => approx.base(c, at),
                    Some(Point::Chroma(c)) => c,
                    // The calibration went (restart): a new estimate.
                    Some(Point::Locus(_)) | None => {
                        if ae_error_ev > HOLD_AE_EV {
                            return;
                        }
                        let Some(c) = self.shades_of_gray(stats) else {
                            return;
                        };
                        c
                    }
                };
                self.point = Some(Point::Approx(approx.white(base, m), m));
                self.moving = false;
                return;
            }
            (WhiteBalance::Auto, _, _) => {}
        }
        if ae_error_ev > HOLD_AE_EV {
            return;
        }
        let estimate = match calibrated {
            Some((_, table)) => self.vote(stats, table).map(Point::Locus),
            None => self.shades_of_gray(stats).map(Point::Chroma),
        };
        let Some(estimate) = estimate else { return };
        self.point = Some(match (self.point, estimate) {
            (Some(Point::Locus(now)), Point::Locus(new)) => {
                Point::Locus(self.smooth(now, new, START, STOP))
            }
            // Back from a manual temperature: the loop walks there.
            (Some(Point::Chroma(now) | Point::Approx(now, _)), Point::Chroma(new)) => {
                Point::Chroma(self.smooth(now, new, START_LOG, STOP_LOG))
            }
            _ => estimate,
        });
    }

    fn smooth(
        &mut self,
        now: [f64; 2],
        new: [f64; 2],
        start: [f64; 2],
        stop: [f64; 2],
    ) -> [f64; 2] {
        let gap = [new[0] - now[0], new[1] - now[1]];
        let beyond = |limit: [f64; 2]| gap[0].abs() > limit[0] || gap[1].abs() > limit[1];
        self.moving = if self.moving {
            beyond(stop)
        } else {
            beyond(start)
        };
        if self.moving {
            [now[0] + ALPHA * gap[0], now[1] + ALPHA * gap[1]]
        } else {
            now
        }
    }

    /// A zone's chroma (ln R/G, ln B/G), when it counts.
    fn chroma(&self, z: &Zone) -> Option<[f64; 2]> {
        let g = 0.5 * (z.mean_dn(GR) + z.mean_dn(GB));
        let (r, b) = (z.mean_dn(R), z.mean_dn(B));
        let counts = z.valid >= MIN_QUADS
            && f64::from(z.clipped) <= self.clipped_share * f64::from(z.valid)
            && g >= DARK_SHARE * self.white_dn
            && r > 0.0
            && b > 0.0;
        counts.then(|| [(r / g).ln(), (b / g).ln()])
    }

    /// The best-voted (mired, tint).
    fn vote(&mut self, stats: &FrameStats, table: &LocusTable) -> Option<[f64; 2]> {
        self.scores = [[0.0; TINTS.len()]; MIREDS];
        let zones = stats.zones();
        let mut voters = 0.0;
        let mut edges = [0.0f64; 3];
        let zx = stats.zones_x() as usize;
        for (i, z) in zones.iter().enumerate() {
            let Some(c) = self.chroma(z) else { continue };
            voters += 1.0;
            self.cast(table, c, 1.0);
            // Gray edge: differences with the right and lower neighbours.
            for j in [i + 1, i + zx] {
                let Some(n) = zones.get(j) else { continue };
                if (j == i + 1 && j % zx == 0) || self.chroma(n).is_none() {
                    continue;
                }
                let g = |z: &Zone| 0.5 * (z.mean_dn(GR) + z.mean_dn(GB));
                edges[0] += (z.mean_dn(R) - n.mean_dn(R)).abs();
                edges[1] += (g(z) - g(n)).abs();
                edges[2] += (z.mean_dn(B) - n.mean_dn(B)).abs();
            }
        }
        if edges.iter().all(|&e| e > 0.0) {
            let c = [(edges[0] / edges[1]).ln(), (edges[2] / edges[1]).ln()];
            self.cast(table, c, GRAY_EDGE_SHARE * voters);
        }
        let mut best = (0, 0, 0.0);
        for (i, row) in self.scores.iter().enumerate() {
            for (j, &s) in row.iter().enumerate() {
                if s > best.2 {
                    best = (i, j, s);
                }
            }
        }
        let (i, j, top) = best;
        if top <= 0.0 {
            return None;
        }
        // A parabola through the winner and its mired neighbours.
        let mut at = i as f64;
        if i > 0 && i + 1 < MIREDS {
            let (a, c) = (self.scores[i - 1][j], self.scores[i + 1][j]);
            let curve = a - 2.0 * top + c;
            if curve < 0.0 {
                at += (0.5 * (a - c) / curve).clamp(-0.5, 0.5);
            }
        }
        Some([mired_of(at), TINTS[j]])
    }

    /// One vote of `weight` for the candidates near chroma `c`.
    fn cast(&mut self, table: &LocusTable, c: [f64; 2], weight: f64) {
        let mut nearest = (0, f64::INFINITY);
        for (i, w) in table.white.iter().enumerate() {
            let d = (c[0] - w[0]).powi(2) + (c[1] - w[1]).powi(2);
            if d < nearest.1 {
                nearest = (i, d);
            }
        }
        let (i, d2) = nearest;
        if d2 > VOTE_REACH * VOTE_REACH {
            return;
        }
        let w = table.white[i];
        let a = table.across[i];
        let tint = (c[0] - w[0]) * a[0] + (c[1] - w[1]) * a[1];
        // Where between the steps: the projection on the step's segment.
        let (p, q) = if i + 1 < MIREDS {
            (i, i + 1)
        } else {
            (i - 1, i)
        };
        let d = [
            table.white[q][0] - table.white[p][0],
            table.white[q][1] - table.white[p][1],
        ];
        let len2 = (d[0] * d[0] + d[1] * d[1]).max(f64::MIN_POSITIVE);
        let s = ((c[0] - w[0]) * d[0] + (c[1] - w[1]) * d[1]) / len2;
        let at = i as f64 + s.clamp(-1.0, 1.0);
        for di in -3i32..=3 {
            let Some(k) = i.checked_add_signed(di as isize) else {
                continue;
            };
            let Some(row) = self.scores.get_mut(k) else {
                continue;
            };
            let along = (1.0 - (k as f64 - at).abs() / 3.0).max(0.0);
            for (s, t) in row.iter_mut().zip(TINTS) {
                let across = (1.0 - (tint - t).abs() / 0.02).max(0.0);
                *s += weight * along * across;
            }
        }
    }

    /// Shades of gray, p = 6: (ln R/G, ln B/G) of the illuminant.
    fn shades_of_gray(&self, stats: &FrameStats) -> Option<[f64; 2]> {
        let mut sum = [0.0f64; 3];
        let mut n = 0u32;
        for z in stats.zones() {
            if self.chroma(z).is_none() {
                continue;
            }
            // Relative to white, so the 6th powers stay in range.
            let g = 0.5 * (z.mean_dn(GR) + z.mean_dn(GB));
            for (s, v) in sum.iter_mut().zip([z.mean_dn(R), g, z.mean_dn(B)]) {
                *s += (v / self.white_dn).powf(SHADES_P);
            }
            n += 1;
        }
        (n > 0).then(|| {
            let l = sum.map(|s| s.ln() / SHADES_P);
            [l[0] - l[1], l[2] - l[1]]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::calib::{ChromaRatio, LocusPoint, Mired};
    use hyprnux_camera_stack_sensor::units::Rect;

    fn locus() -> Locus {
        let p = |m: f64, r: f64, b: f64| LocusPoint {
            mired: Mired::new(m).unwrap_or_else(|e| panic!("{e}")),
            r: ChromaRatio::new(r).unwrap_or_else(|e| panic!("{e}")),
            b: ChromaRatio::new(b).unwrap_or_else(|e| panic!("{e}")),
        };
        Locus::try_from(vec![
            p(154.0, 0.48, 0.72),
            p(222.0, 0.58, 0.57),
            p(351.0, 0.78, 0.38),
        ])
        .unwrap_or_else(|e| panic!("{e}"))
    }

    /// 16 × 12 zones of a grey at 200 DN green under `white` (R/G, B/G),
    /// the first `coloured` of them with R and B ×2 and ×0.5.
    fn stats(white: [f64; 2], coloured: usize) -> FrameStats {
        let window = Rect::new(2, 0, 3852, 2176).unwrap_or_else(|e| panic!("{e}"));
        let mut s = FrameStats::new(window, 16, 12).unwrap_or_else(|e| panic!("{e}"));
        let n = 1000u32;
        for (i, z) in s.zones.iter_mut().take(192).enumerate() {
            let (fr, fb) = if i < coloured { (2.0, 0.5) } else { (1.0, 1.0) };
            let g = 200.0 * (0.5 + (i % 7) as f64 / 7.0);
            let sum = |v: f64| (v * f64::from(n) * 16.0) as i32;
            z.sums = [
                sum(g * white[0] * fr),
                sum(g),
                sum(g),
                sum(g * white[1] * fb),
            ];
            z.valid = n;
        }
        s.valid_quads = 192 * n;
        s.quads = s.valid_quads;
        s
    }

    #[test]
    fn the_vote_finds_the_light_on_the_locus_despite_coloured_zones() {
        let l = locus();
        let table = LocusTable::new(&l);
        for m in [154.0, 200.0, 285.7, 351.0] {
            let w = l.log_white(m, 0.0).map(f64::exp);
            let mut awb = Awb::new(959.0);
            awb.update(&stats(w, 60), Some((&l, &table)), WhiteBalance::Auto, 0.0);
            let got = awb.gains(Some(&l));
            let mired = got.mired.unwrap_or(0.0);
            assert!((mired - m).abs() < 2.5, "{m}: {mired}");
            assert!((got.gains[0] * w[0] - 1.0).abs() < 0.01, "{m}: {got:?}");
            assert!((got.gains[2] * w[1] - 1.0).abs() < 0.01, "{m}: {got:?}");
        }
    }

    #[test]
    fn uncalibrated_shades_of_gray_and_the_hold_rules() {
        let mut awb = Awb::new(959.0);
        let w = [1.0 / 1.6738, 1.0 / 1.7645];
        awb.update(&stats(w, 0), None, WhiteBalance::Auto, 0.0);
        let g = awb.gains(None);
        assert!(g.uncalibrated && g.mired.is_none());
        assert!(
            (g.gains[0] / 1.6738 - 1.0).abs() < 1e-6 && (g.gains[2] / 1.7645 - 1.0).abs() < 1e-6
        );
        // Held: AE far off, a lock, a manual temperature without a locus.
        let other = stats([0.8, 0.4], 0);
        awb.update(&other, None, WhiteBalance::Auto, 1.5);
        awb.update(&other, None, WhiteBalance::Lock, 0.0);
        assert_eq!(awb.gains(None), g);
        // A small gap moves nothing; a large one moves by α.
        let near = stats([w[0] * 1.01, w[1]], 0);
        awb.update(&near, None, WhiteBalance::Auto, 0.0);
        assert_eq!(awb.gains(None), g);
        awb.update(&other, None, WhiteBalance::Auto, 0.0);
        let moved = awb.gains(None).gains[0];
        let expect = (-(w[0].ln() + ALPHA * (0.8f64.ln() - w[0].ln()))).exp();
        assert!((moved / expect - 1.0).abs() < 1e-6, "{moved} {expect}");
    }

    /// `awb-clip`: a third of the zones clip half their quads under a red
    /// cast. True (the default) leaves them out: the white is the grey
    /// zones'. False keeps them: the white moves to the red.
    #[test]
    fn awb_clip_false_keeps_the_zones_that_clip() {
        let w = [1.0 / 1.6738, 1.0 / 1.7645];
        let mut s = stats(w, 0);
        for z in s.zones.iter_mut().take(64) {
            z.sums[0] *= 2;
            z.clipped = z.valid / 2;
        }
        let mut left_out = Awb::new(959.0);
        left_out.update(&s, None, WhiteBalance::Auto, 0.0);
        let g = left_out.gains(None).gains;
        assert!((g[0] * w[0] - 1.0).abs() < 1e-6 && (g[2] * w[1] - 1.0).abs() < 1e-6);
        let mut kept = Awb::new(959.0);
        kept.set_clip(false);
        kept.update(&s, None, WhiteBalance::Auto, 0.0);
        let k = kept.gains(None).gains;
        assert!(k[0] * w[0] < 0.9, "{k:?}");
        // Back to true: left out again.
        kept.set_clip(true);
        assert_eq!(kept.clipped_share, CLIPPED_SHARE);
    }

    /// Without matrices the approximate locus is the generic slope: log2
    /// R/B of the white moves by [`GENERIC_SLOPE`] per mired, half on R/G,
    /// half on B/G.
    #[test]
    fn the_generic_slope_without_matrices() {
        let approx = ApproxLocus::new(&ColourData::none());
        assert!(!approx.from_matrices());
        for (a, b) in [(154.0, 357.0), (200.0, 250.0)] {
            let (ca, cb) = (approx.at(a), approx.at(b));
            let log2_rb = |c: [f64; 2]| (c[0] - c[1]) / std::f64::consts::LN_2;
            let slope = (log2_rb(cb) - log2_rb(ca)) / (b - a);
            assert!((slope - GENERIC_SLOPE).abs() < 1e-12, "{slope}");
            assert!(((cb[0] - ca[0]) + (cb[1] - ca[1])).abs() < 1e-12);
        }
        // A manual temperature on it: from the loop's white, flagged
        // approximate, and the same temperature again changes nothing.
        let mut awb = Awb::new(959.0);
        let s = stats(w_of(&approx, 200.0), 0);
        awb.update(&s, None, WhiteBalance::Auto, 0.0);
        let auto = awb.gains(None);
        let manual = |k: u32| WhiteBalance::Manual {
            kelvin: hyprnux_camera_stack_sensor::settings::Kelvin::new(k)
                .unwrap_or_else(|e| panic!("{e}")),
        };
        awb.update_with(&s, None, Some(&approx), manual(5000), 0.0);
        let at_fallback = awb.gains(None);
        assert!(at_fallback.approximate && at_fallback.uncalibrated);
        assert_eq!(at_fallback.mired, Some(200.0));
        // The data's fallback is 5000 K: the loop's white stays.
        assert!((at_fallback.gains[0] / auto.gains[0] - 1.0).abs() < 1e-12);
        awb.update_with(&s, None, Some(&approx), manual(2800), 0.0);
        let warm = awb.gains(None);
        let ratio = |g: [f64; 3]| (g[0] / g[2]).log2();
        let moved = ratio(warm.gains) - ratio(at_fallback.gains);
        let want = -GENERIC_SLOPE * (1e6 / 2800.0 - 200.0);
        assert!((moved - want).abs() < 1e-9, "{moved} {want}");
        awb.update_with(
            &stats([2.0, 0.1], 0),
            None,
            Some(&approx),
            manual(2800),
            0.0,
        );
        assert_eq!(awb.gains(None), warm);
        // Back to 5000 K: the white the loop had.
        awb.update_with(&s, None, Some(&approx), manual(5000), 0.0);
        let back = awb.gains(None);
        assert!((back.gains[0] / auto.gains[0] - 1.0).abs() < 1e-9);
        assert!((back.gains[2] / auto.gains[2] - 1.0).abs() < 1e-9);
    }

    /// The (R/G, B/G) of a white at `mired` on `approx`, up to a factor.
    fn w_of(approx: &ApproxLocus, mired: f64) -> [f64; 2] {
        approx.at(mired).map(f64::exp)
    }
}
