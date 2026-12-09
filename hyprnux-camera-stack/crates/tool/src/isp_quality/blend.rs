//! P2's prediction through S5's quad blend, for the configurations that
//! demosaic the full sensor (`isp_full` on a 4-cell sensor: 3840x2160,
//! 3852x2176).
//!
//! **The blend.** At every sensor pixel S5 outputs `α·D + (1 − α)·Q`: `D`
//! the full-size demosaic, `Q` the quad-level reconstruction (each 2x2
//! quad's R, ½(Gr + Gb), B, upsampled with ¾ and ¼ per axis) and
//! `α = clamp((L − lo)/(hi − lo), 0, 1)`, `L = (Q_R + 2Q_G + Q_B)/4` the
//! quad level and `(lo, hi)` the stream's ramp, 55 to 120 signal DN (the
//! ISP's demosaic module writes `β = 1 − α`). The resampling and the
//! opponent transform are linear, so each output quantity (Y, C1, C2) is
//! the same blend of its `D` and `Q` versions.
//!
//! **Variance.** For a fixed α, `Var = α²·V_D + (1 − α)²·V_Q +
//! 2α(1 − α)·C`, `C = Cov(D, Q) = ρ·√(V_D·V_Q)`. On a flat field `D` and
//! `Q` have the same mean, so α's own spread adds no term of its own; α
//! follows `L`, a smooth part of `Q`, and is taken independent of the
//! noise of `D` and `Q`: the term this drops is of order
//! `(σ_L/(hi − lo))²·Var(D − Q)` (its first-order part is a third moment
//! of Gaussian noise, 0), about 1 % of the variance at 120 DN and less
//! below. Averaging over α:
//!
//! `Var = E[α²]·V_D + (1 − 2E[α] + E[α²])·V_Q + 2(E[α] − E[α²])·ρ·√(V_D·V_Q)`
//!
//! the last term the covariance, weighted by `E[α(1 − α)]`. All three are
//! ratios to one raw sample's variance:
//!
//! - `V_D` is the square of the stream tables' fitted prediction (fitted at
//!   200 DN, where α = 1);
//! - `V_Q` is the square of the quad path's σ_out/σ_in, measured by the same
//!   fit with the ramp moved above every signal (α = 0);
//! - ρ comes from linear proxies and the block factors (below).
//!
//! At 300 DN (α = 1) the prediction is the fitted one; at 55 DN it is
//! nearly the quad's; at 120 DN it keeps the share of `L` under 120.
//!
//! **α's moments.** `L ~ N(g·level, σ_L²)`, `g` the gain grid's mean,
//! `σ_L = g·σ_in·√v_L`, `σ_in` the raw σ measured at the level and `v_L`
//! the block-factor variance (below) of `L`'s weights at one pixel, the mean
//! over the four CFA positions. `E[α]` and `E[α²]` are integrated over
//! `g·level ± 8σ_L` (composite Simpson, 1600 intervals, divided by the
//! integrated density so the truncation cancels).
//!
//! **ρ, from linear proxies.** On a flat field the demosaic is close to
//! linear: the Gr/Gb balance at full correction, `G′ = G − ½(m₉ − m₄)`
//! (`m₉` the mean of the 9 same-type greens at `{−2, 0, 2}²`, `m₄` of the 4
//! others at `(±1, ±1)`; the correction is full below `k_b·σ_Δ`, `k_b` = 3);
//! green at a red or blue site with equal direction weights,
//! `½c + ¼ΣG′ − ⅛Σc₂` over E, W, N, S (`c₂` the same colour 2 px away); red
//! and blue bilinear (the guided regression's slope is about 0 on noise).
//! `Q` is linear as it is. Composing these with the stream's resampling
//! taps and the opponent row (the chroma averaging its 2x2 outputs) gives
//! each output's weights over the raw samples, `W_D` and `W_Q`. The
//! variance of a weight map `W` is `Σ_c Σ_{s∈c} W(s)²·F_c(k_c)` over red,
//! blue (the R/B block factors) and green (Gr and Gb together, the green
//! factors), `F` the noise model's 4-cell block factor at
//! `k_c = √((Σ_{s∈c} W(s))² / Σ_{s∈c} W(s)²)`, the same-colour samples per
//! axis the map averages (a zero-sum map gets `F = 1`). Then
//! `Cov(D, Q) = ½(Var(W_D + W_Q) − Var(W_D) − Var(W_Q))` and ρ is the
//! covariance summed over a 31x31 grid of outputs spread over the frame,
//! over the root of the summed variances. The term ρ scales weighs
//! `2E[α(1 − α)]`, under a tenth at every test level, so the proxies'
//! approximations move the prediction little (an error of 0.3 in ρ moves
//! σ by about 1.5 %).

use std::collections::BTreeMap;
use std::ops::Range;

use anyhow::{bail, Context, Result};
use hyprnux_camera_stack_isp::tables::BlockFactors;
use hyprnux_camera_stack_isp::{block_factor, AxisWeights, Cfa, Channel};
use serde::Serialize;

/// Simpson intervals for α's moments (even).
const SIMPSON_INTERVALS: usize = 1600;
/// The integration's half-width, in σ_L.
const SIMPSON_SIGMAS: f64 = 8.0;
/// Outputs per axis of the grid ρ is summed over.
const RHO_GRID: u32 = 31;
/// E, W, N, S.
const AXES: [(i64, i64); 4] = [(1, 0), (-1, 0), (0, -1), (0, 1)];
const DIAGONALS: [(i64, i64); 4] = [(-1, -1), (1, -1), (-1, 1), (1, 1)];
/// The opponent rows over (R, G, B): Y, C1, C2.
const ROWS: [[f64; 3]; 3] = [[0.25, 0.5, 0.25], [0.5, 0.0, -0.5], [-0.25, 0.5, -0.25]];

/// What the blend's prediction needs beyond the stream tables' own, per
/// plan (see the module doc).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BlendFit {
    /// `(lo, hi)`, signal DN.
    pub ramp: (f64, f64),
    /// σ_out/σ_in of Y, C1 and C2 through the quad path alone, measured at
    /// the fit level.
    pub quad: [f64; 3],
    /// ρ(D, Q) of Y, C1 and C2, from the linear proxies.
    pub rho: [f64; 3],
    /// `v_L`: the quad level's variance over one sample's.
    pub level_variance: f64,
}

impl BlendFit {
    /// `E[α]` and `E[α²]` at `level` DN above black, `sigma_in` the raw σ
    /// there and `gain` the gain grid's mean.
    pub fn moments(&self, level: f64, sigma_in: f64, gain: f64) -> Result<(f64, f64)> {
        let sigma = gain * sigma_in * self.level_variance.sqrt();
        ramp_moments(gain * level, sigma, self.ramp)
    }

    /// The predicted σ_out/σ_in of quantity `q` (0 Y, 1 C1, 2 C2) from the
    /// demosaic's prediction and α's moments.
    pub fn ratio(&self, q: usize, demosaic: f64, moments: (f64, f64)) -> f64 {
        let quad = self.quad[q];
        blend_variance(moments, demosaic * demosaic, quad * quad, self.rho[q]).sqrt()
    }
}

/// `E[α]` and `E[α²]` for `α = clamp((L − lo)/(hi − lo), 0, 1)` and
/// `L ~ N(mean, sigma²)`.
pub fn ramp_moments(mean: f64, sigma: f64, (lo, hi): (f64, f64)) -> Result<(f64, f64)> {
    if !(mean.is_finite() && sigma.is_finite() && sigma > 0.0 && lo.is_finite() && lo < hi) {
        bail!(
            "α's moments need a finite mean, σ > 0 and lo < hi, not {mean}, {sigma}, ({lo}, {hi})"
        );
    }
    let n = SIMPSON_INTERVALS;
    let start = mean - SIMPSON_SIGMAS * sigma;
    let step = 2.0 * SIMPSON_SIGMAS * sigma / n as f64;
    let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
    for i in 0..=n {
        let l = start + step * i as f64;
        let z = (l - mean) / sigma;
        let simpson = if i == 0 || i == n {
            1.0
        } else if i.is_multiple_of(2) {
            2.0
        } else {
            4.0
        };
        let density = simpson * (-0.5 * z * z).exp();
        let alpha = ((l - lo) / (hi - lo)).clamp(0.0, 1.0);
        mass += density;
        first += density * alpha;
        second += density * alpha * alpha;
    }
    Ok((first / mass, second / mass))
}

/// The blend's variance from α's moments `(E[α], E[α²])`, the two paths'
/// variances and their correlation.
pub fn blend_variance((mean, square): (f64, f64), demosaic: f64, quad: f64, rho: f64) -> f64 {
    square * demosaic
        + (1.0 - 2.0 * mean + square) * quad
        + 2.0 * (mean - square) * rho * (demosaic * quad).sqrt()
}

/// A weight map over raw samples, by absolute sensor position.
type Weights = BTreeMap<(i64, i64), f64>;

fn put(w: &mut Weights, at: (i64, i64), v: f64) {
    *w.entry(at).or_insert(0.0) += v;
}

/// The balanced green `G − ½(m₉ − m₄)` at green site `(x, y)`, scaled by
/// `s`, into `w`.
fn balanced((x, y): (i64, i64), s: f64, w: &mut Weights) {
    put(w, (x, y), s);
    for dy in [-2, 0, 2] {
        for dx in [-2, 0, 2] {
            put(w, (x + dx, y + dy), -s / 18.0);
        }
    }
    for (dx, dy) in DIAGONALS {
        put(w, (x + dx, y + dy), s / 8.0);
    }
}

/// The linear proxies of S5's two paths on one Bayer CFA.
struct Proxies {
    cfa: Cfa,
    /// The `(x, y)` parities of the red and of the blue samples.
    sites: [(i64, i64); 2],
}

impl Proxies {
    fn new(cfa: Cfa) -> Result<Proxies> {
        let site = |want: Channel| {
            (0..4usize)
                .find(|&p| cfa.channel(p) == Some(want))
                .map(|p| ((p & 1) as i64, (p >> 1) as i64))
        };
        match (site(Channel::R), site(Channel::B)) {
            (Some(r), Some(b)) => Ok(Proxies { cfa, sites: [r, b] }),
            _ => bail!("the blend's proxies need a Bayer CFA, not {cfa:?}"),
        }
    }

    /// The colour of the sample at `(x, y)`: 0 red, 1 green, 2 blue.
    fn colour(&self, x: i64, y: i64) -> usize {
        let position = ((x & 1) + 2 * (y & 1)) as usize;
        match self.cfa.channel(position) {
            Some(Channel::R) => 0,
            Some(Channel::B) => 2,
            _ => 1,
        }
    }

    /// `D`'s weights for colour `c` at pixel `(x, y)`, scaled by `s`, into
    /// `w`.
    fn demosaic(&self, c: usize, (x, y): (i64, i64), s: f64, w: &mut Weights) {
        if c == 1 {
            if self.colour(x, y) == 1 {
                balanced((x, y), s, w);
            } else {
                put(w, (x, y), 0.5 * s);
                for (dx, dy) in AXES {
                    balanced((x + dx, y + dy), 0.25 * s, w);
                    put(w, (x + 2 * dx, y + 2 * dy), -0.125 * s);
                }
            }
            return;
        }
        let (sx, sy) = self.sites[c / 2];
        match ((x ^ sx) & 1, (y ^ sy) & 1) {
            (0, 0) => put(w, (x, y), s),
            (1, 0) => {
                put(w, (x - 1, y), 0.5 * s);
                put(w, (x + 1, y), 0.5 * s);
            }
            (0, 1) => {
                put(w, (x, y - 1), 0.5 * s);
                put(w, (x, y + 1), 0.5 * s);
            }
            _ => {
                for (dx, dy) in DIAGONALS {
                    put(w, (x + dx, y + dy), 0.25 * s);
                }
            }
        }
    }

    /// `Q`'s weights for colour `c` at pixel `(x, y)`, scaled by `s`, into
    /// `w`: the pixel's quad at ¾ and the neighbour quad on its side at ¼,
    /// per axis.
    fn quad(&self, c: usize, (x, y): (i64, i64), s: f64, w: &mut Weights) {
        let (tx, ty) = (x & !1, y & !1);
        let nx = if (x & 1) == 0 { tx - 2 } else { tx + 2 };
        let ny = if (y & 1) == 0 { ty - 2 } else { ty + 2 };
        let share = if c == 1 { 0.5 } else { 1.0 };
        for (qy, wy) in [(ty, 0.75), (ny, 0.25)] {
            for (qx, wx) in [(tx, 0.75), (nx, 0.25)] {
                for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    if self.colour(qx + dx, qy + dy) == c {
                        put(w, (qx + dx, qy + dy), ((s * wx) * wy) * share);
                    }
                }
            }
        }
    }

    /// The weights of `D` and `Q` behind the mean of outputs `xs` × `ys`
    /// of the opponent row `row` (its R, G, B coefficients).
    fn maps(
        &self,
        (ax, ay): (&AxisWeights, &AxisWeights),
        xs: Range<u32>,
        ys: Range<u32>,
        row: [f64; 3],
    ) -> Result<(Weights, Weights)> {
        let n = (xs.len() * ys.len()) as f64;
        let (mut d, mut q) = (Weights::new(), Weights::new());
        for oy in ys {
            let ty = ay
                .taps(oy, 0)
                .with_context(|| format!("no taps for output row {oy}"))?;
            for ox in xs.clone() {
                let tx = ax
                    .taps(ox, 0)
                    .with_context(|| format!("no taps for output column {ox}"))?;
                for (j, &wy) in ty.weights.iter().enumerate() {
                    let py = i64::from(ty.first) + j as i64 * i64::from(ty.spacing);
                    for (i, &wx) in tx.weights.iter().enumerate() {
                        let px = i64::from(tx.first) + i as i64 * i64::from(tx.spacing);
                        let s = f64::from(wx) * f64::from(wy) / n;
                        for (c, &k) in row.iter().enumerate() {
                            self.demosaic(c, (px, py), s * k, &mut d);
                            self.quad(c, (px, py), s * k, &mut q);
                        }
                    }
                }
            }
        }
        Ok((d, q))
    }

    /// The block-factor variance of `w` over one sample's (module doc).
    fn variance(&self, w: &Weights, f: &BlockFactors) -> f64 {
        let (mut sum, mut square) = ([0.0f64; 3], [0.0f64; 3]);
        for (&(x, y), &v) in w {
            let c = self.colour(x, y);
            sum[c] += v;
            square[c] += v * v;
        }
        let mut total = 0.0;
        for (c, (&s, &q)) in sum.iter().zip(&square).enumerate() {
            if q > 0.0 {
                let k = ((s * s) / q).sqrt();
                let ends = if c == 1 {
                    (f.green_k2, f.green_k16)
                } else {
                    (f.rb_k2, f.rb_k16)
                };
                total += q * f64::from(block_factor(k as f32, ends));
            }
        }
        total
    }
}

/// ρ(D, Q) of Y, C1 and C2 for a stream whose resampling is `axes`
/// (`isp_full`: one phase, taps 1 apart), on `cfa`, with the noise model's
/// block factors `f` (module doc).
pub fn correlations(
    cfa: Cfa,
    axes: (&AxisWeights, &AxisWeights),
    f: &BlockFactors,
) -> Result<[f64; 3]> {
    let p = Proxies::new(cfa)?;
    let (w, h) = (axes.0.outputs(), axes.1.outputs());
    if w < 2 * (RHO_GRID + 1) || h < 2 * (RHO_GRID + 1) {
        bail!(
            "ρ's grid needs at least {} outputs per axis, not {w}x{h}",
            2 * (RHO_GRID + 1)
        );
    }
    // Per quantity: Var(D), Var(Q), Cov(D, Q), summed over the grid.
    let mut sums = [[0.0f64; 3]; 3];
    for gy in 1..=RHO_GRID {
        // Even outputs, so each chroma cell is (o, o + 1).
        let oy = (gy * h / (RHO_GRID + 1)) & !1;
        for gx in 1..=RHO_GRID {
            let ox = (gx * w / (RHO_GRID + 1)) & !1;
            for (qi, (row, acc)) in ROWS.iter().zip(sums.iter_mut()).enumerate() {
                let span = if qi == 0 { 1 } else { 2 };
                let (d, q) = p.maps(axes, ox..ox + span, oy..oy + span, *row)?;
                let mut both = d.clone();
                for (&at, &v) in &q {
                    put(&mut both, at, v);
                }
                let (vd, vq) = (p.variance(&d, f), p.variance(&q, f));
                acc[0] += vd;
                acc[1] += vq;
                acc[2] += 0.5 * (p.variance(&both, f) - vd - vq);
            }
        }
    }
    Ok(sums.map(|[vd, vq, cov]| cov / (vd * vq).sqrt()))
}

/// `v_L`: the block-factor variance of the quad level
/// `L = (Q_R + 2Q_G + Q_B)/4` at one pixel over one sample's, the mean over
/// the four CFA positions.
pub fn level_variance(cfa: Cfa, f: &BlockFactors) -> Result<f64> {
    let p = Proxies::new(cfa)?;
    let mut total = 0.0;
    for at in [(8, 8), (9, 8), (8, 9), (9, 9)] {
        let mut w = Weights::new();
        for (c, &k) in ROWS[0].iter().enumerate() {
            p.quad(c, at, k, &mut w);
        }
        total += p.variance(&w, f);
    }
    Ok(total / 4.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    const WHITE: BlockFactors = BlockFactors {
        green_k2: 1.0,
        rb_k2: 1.0,
        green_k16: 1.0,
        rb_k16: 1.0,
    };

    /// The OV08X40 model's factors at its largest gain.
    const MEASURED: BlockFactors = BlockFactors {
        green_k2: 1.38,
        rb_k2: 1.865,
        green_k16: 2.43,
        rb_k16: 4.13,
    };

    fn total(w: &Weights) -> f64 {
        w.values().sum()
    }

    #[test]
    fn the_ramp_moments_follow_the_clamp() {
        let ramp = (55.0, 120.0);
        let (m, s) = ramp_moments(300.0, 5.0, ramp).unwrap();
        assert!((m - 1.0).abs() < 1e-12 && (s - 1.0).abs() < 1e-12);
        let (m, s) = ramp_moments(0.0, 5.0, ramp).unwrap();
        assert!(m.abs() < 1e-12 && s.abs() < 1e-12);
        // At L = lo: E[α] = σ·φ(0)/(hi − lo), E[α²] = σ²/(2(hi − lo)²).
        let (m, s) = ramp_moments(55.0, 5.0, ramp).unwrap();
        let r = 65.0;
        let want = 5.0 / (r * (2.0 * std::f64::consts::PI).sqrt());
        assert!((m - want).abs() < 1e-6, "{m} {want}");
        assert!((s - 25.0 / (2.0 * r * r)).abs() < 1e-6, "{s}");
        // Mid-ramp with a narrow L: α ≈ ½.
        let (m, s) = ramp_moments(87.5, 0.5, ramp).unwrap();
        assert!((m - 0.5).abs() < 1e-9 && (s - 0.25).abs() < 1e-3);
        assert!(ramp_moments(55.0, 0.0, ramp).is_err());
        assert!(ramp_moments(55.0, 5.0, (120.0, 55.0)).is_err());
    }

    #[test]
    fn the_blend_variance_has_its_end_points() {
        assert_eq!(blend_variance((1.0, 1.0), 2.0, 0.5, 0.3), 2.0);
        assert_eq!(blend_variance((0.0, 0.0), 2.0, 0.5, 0.3), 0.5);
        // Two identical paths blend to themselves.
        assert!((blend_variance((0.5, 0.25), 1.5, 1.5, 1.0) - 1.5).abs() < 1e-12);
        // Two independent paths of equal variance at α = ½: half of it.
        assert!((blend_variance((0.5, 0.25), 1.0, 1.0, 0.0) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn the_proxies_keep_a_flat_field() {
        let p = Proxies::new(Cfa::Grbg).unwrap();
        for at in [(10, 10), (11, 10), (10, 11), (11, 11)] {
            for c in 0..3 {
                let (mut d, mut q) = (Weights::new(), Weights::new());
                p.demosaic(c, at, 1.0, &mut d);
                p.quad(c, at, 1.0, &mut q);
                assert!((total(&d) - 1.0).abs() < 1e-12, "D {c} at {at:?}");
                assert!((total(&q) - 1.0).abs() < 1e-12, "Q {c} at {at:?}");
                // Every quad weight sits on a sample of its colour.
                assert!(q.keys().all(|&(x, y)| p.colour(x, y) == c));
            }
        }
        assert!(Proxies::new(Cfa::Mono).is_err());
    }

    #[test]
    fn the_block_factor_variance_reads_the_noise_model() {
        let p = Proxies::new(Cfa::Grbg).unwrap();
        let f = MEASURED;
        // GRBG: red at (1, 0). One sample, then a 2x2 block of reds.
        let mut one = Weights::new();
        put(&mut one, (1, 0), 1.0);
        assert!((p.variance(&one, &f) - 1.0).abs() < 1e-12);
        let mut block = Weights::new();
        for at in [(1, 0), (3, 0), (1, 2), (3, 2)] {
            put(&mut block, at, 0.25);
        }
        assert!((p.variance(&block, &f) - 1.865 / 4.0).abs() < 1e-6);
    }

    #[test]
    fn the_quad_level_variance_is_the_upsamplings_under_white_noise() {
        // Σu² = (9² + 3² + 3² + 1²)/16² per colour; L = ¼R + ½G + ¼B with
        // G the mean of two samples: (1/16 + ¼·½ + 1/16)·0.390625.
        let v = level_variance(Cfa::Grbg, &WHITE).unwrap();
        assert!((v - 0.390625 * 0.25).abs() < 1e-12, "{v}");
    }

    #[test]
    fn the_paths_correlate_partly() {
        let axes = (AxisWeights::identity(96, 16), AxisWeights::identity(80, 16));
        for f in [WHITE, MEASURED] {
            let rho = correlations(Cfa::Grbg, (&axes.0, &axes.1), &f).unwrap();
            for r in rho {
                assert!(r > 0.0 && r < 1.0, "{rho:?}");
            }
        }
        let small = AxisWeights::identity(32, 0);
        assert!(correlations(Cfa::Grbg, (&small, &small), &WHITE).is_err());
    }
}
