//! The 4-cell correlated noise: a short linear filter over white residuals,
//! fitted so its block-variance factors equal the measured ones.
//!
//! The OV08X40 remosaics a 4-cell sensor into Bayer, which mixes each output
//! sample with its neighbours. The result was measured as block-variance
//! factors F(k) = Var(sum of a k×k block of same-colour samples) / (k²σ²):
//! at k = 2, 1.38 for G and 1.79-1.94 for R/B; at k = 16, 2.36-2.50 for G and
//! 4.03-4.23 for R/B; and as correlations: Gr→Gb at (1,1) +0.31..+0.52,
//! Gr→R +0.27..+0.29 when bright, same colour +0.05..+0.42 at (2,0),
//! +0.03..+0.11 at (4,0), ≤ 0.04 at (6,0) and about 0 at (8,0).
//!
//! The model: the noise of a sample of colour class c (green, or red/blue)
//! is n = Σ_d h_c(d)·r(x + d) / √(Σ h_c²), where r is the white Poisson-Gauss
//! residual of each sample and h_c, on a 9x9 support, is
//! (1 − τ_c)·[d = 0] + τ_c·exp(−|d|² / 2w_c²) plus, for green centres only,
//! a coupling δ = 0.12 to the four diagonal neighbours (the other green). The
//! normalisation keeps each sample's variance at its Poisson-Gauss value on
//! flat fields. Then the per-phase variance table of [`crate::noise`]
//! multiplies the noise by √v(phase), which makes the field cyclo-stationary
//! on the 4x4 cell.
//!
//! τ_c and w_c are fitted per class (nested bisection: τ for F(2), w for
//! F(16)) on the exact F(k) of that cyclo-stationary field, against the middle
//! of each measured range: 1.38 and 2.43 for G, 1.865 and 4.13 for R/B. The
//! emergent correlations are then compared with their measured ranges; δ was
//! chosen (0.12) to bring Gr→Gb into its range, which the plain Gaussian
//! leaves at about 0.17. The Gaussian is separable, so the generator runs it
//! as two 9-tap passes per class.

use std::sync::OnceLock;

use serde::Serialize;

use crate::error::SynthError;
use crate::noise::PhaseTable;
use crate::sensor::ColorClass;

/// The filter's radius: a 9x9 support.
pub const SUPPORT_RADIUS: usize = 4;
const SUPPORT: usize = 2 * SUPPORT_RADIUS + 1;
/// The green centres' coupling to their diagonal neighbours.
pub const DIAGONAL_COUPLING: f64 = 0.12;
/// The measured F(2) and F(16) targets (middle of each range): green.
pub const GREEN_TARGETS: (f64, f64) = (1.38, 2.43);
/// The measured F(2) and F(16) targets (middle of each range): red and blue.
pub const RED_BLUE_TARGETS: (f64, f64) = (1.865, 4.13);
/// The largest error a fit may leave on F(2) or F(16).
const FIT_TOLERANCE: f64 = 1e-3;

/// One class's fitted filter.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ClassFilter {
    pub tau: f64,
    pub width: f64,
    pub delta: f64,
    /// exp(−d² / 2w²) for d = −4..=4: the separable Gaussian's taps.
    pub taps: [f64; SUPPORT],
    /// 1 / √(Σ h²): the normalisation that keeps the variance.
    pub norm: f64,
}

impl ClassFilter {
    fn new(tau: f64, width: f64, delta: f64) -> Self {
        let mut taps = [0.0; SUPPORT];
        for (i, tap) in taps.iter_mut().enumerate() {
            let d = i as f64 - SUPPORT_RADIUS as f64;
            *tap = (-d * d / (2.0 * width * width)).exp();
        }
        let mut filter = Self {
            tau,
            width,
            delta,
            taps,
            norm: 1.0,
        };
        let energy: f64 = filter.kernel().iter().flatten().map(|h| h * h).sum();
        filter.norm = 1.0 / energy.sqrt();
        filter
    }

    /// The full kernel h(dx, dy), indexed [dy + 4][dx + 4], unnormalised.
    pub fn kernel(&self) -> [[f64; SUPPORT]; SUPPORT] {
        let mut h = [[0.0; SUPPORT]; SUPPORT];
        for (dy, row) in h.iter_mut().enumerate() {
            for (dx, value) in row.iter_mut().enumerate() {
                *value = self.tau * self.taps[dx] * self.taps[dy];
            }
        }
        let c = SUPPORT_RADIUS;
        h[c][c] += 1.0 - self.tau;
        for (dy, dx) in [
            (c - 1, c - 1),
            (c - 1, c + 1),
            (c + 1, c - 1),
            (c + 1, c + 1),
        ] {
            h[dy][dx] += self.delta;
        }
        h
    }
}

/// The correlation of the noise of a class-`a` sample at x with that of a
/// class-`b` sample at x + `lag`, for white unit residuals.
pub fn filter_correlation(a: &ClassFilter, b: &ClassFilter, lag: (i32, i32)) -> f64 {
    let ha = a.kernel();
    let hb = b.kernel();
    let r = SUPPORT_RADIUS as i32;
    let mut sum = 0.0;
    for dy in -r..=r {
        for dx in -r..=r {
            let (ex, ey) = (dx - lag.0, dy - lag.1);
            if ex.abs() <= r && ey.abs() <= r {
                sum += ha[(dy + r) as usize][(dx + r) as usize]
                    * hb[(ey + r) as usize][(ex + r) as usize];
            }
        }
    }
    sum * a.norm * b.norm
}

/// The weights W_k(l) of the exact block-variance factor of a cyclo-stationary
/// field: F(k) = Σ_l ρ(2l)·W_k(l), with W_k(l) = Σ g_a·g_(a+l) / Σ g_a² over
/// the sample pairs of a k×k same-colour block, g = √v(phase). `variance`
/// gives v at the channel's four sites by sample parity (i mod 2, j mod 2).
fn block_weights(k: usize, variance: [[f64; 2]; 2]) -> Vec<((i32, i32), f64)> {
    let g = |i: usize, j: usize| variance[j % 2][i % 2].sqrt();
    let total: f64 = (0..k)
        .flat_map(|j| (0..k).map(move |i| (i, j)))
        .map(|(i, j)| g(i, j).powi(2))
        .sum();
    let reach = SUPPORT_RADIUS as i32;
    let mut weights = Vec::new();
    for ly in -reach..=reach {
        for lx in -reach..=reach {
            let mut sum = 0.0;
            for j in 0..k as i32 {
                for i in 0..k as i32 {
                    let (i2, j2) = (i + lx, j + ly);
                    if (0..k as i32).contains(&i2) && (0..k as i32).contains(&j2) {
                        sum += g(i as usize, j as usize) * g(i2 as usize, j2 as usize);
                    }
                }
            }
            if sum != 0.0 {
                weights.push(((lx, ly), sum / total));
            }
        }
    }
    weights
}

/// F(k) of `filter` under the block weights.
fn block_factor_with(filter: &ClassFilter, weights: &[((i32, i32), f64)]) -> f64 {
    weights
        .iter()
        .map(|&((lx, ly), w)| w * filter_correlation(filter, filter, (2 * lx, 2 * ly)))
        .sum()
}

/// The fitted model and how it compares with the measurements.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CorrelationModel {
    pub green: ClassFilter,
    pub red_blue: ClassFilter,
    /// The per-phase variance the fit assumed, by sample parity.
    pub phase_variance: [[f64; 2]; 2],
    pub fit: Vec<FactorCheck>,
    pub emergent: Vec<CorrelationCheck>,
}

/// One fitted block factor.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FactorCheck {
    pub class: ColorClass,
    pub k: usize,
    pub target: f64,
    pub measured_range: (f64, f64),
    pub model: f64,
}

/// One emergent correlation against its measured range.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CorrelationCheck {
    pub name: &'static str,
    pub lag: (i32, i32),
    pub model: f64,
    pub measured_range: (f64, f64),
    pub inside: bool,
}

impl CorrelationModel {
    /// The model fitted once per process (the fit is deterministic).
    pub fn fitted() -> Result<&'static CorrelationModel, SynthError> {
        static MODEL: OnceLock<Result<CorrelationModel, String>> = OnceLock::new();
        MODEL
            .get_or_init(|| Self::fit(&PhaseTable::phase_variance()).map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|why| SynthError::Fit(why.clone()))
    }

    /// Fits both classes for a per-phase variance table (read at the sites
    /// of a channel whose first site is phase 0 of the cell).
    pub fn fit(phase_variance: &PhaseTable) -> Result<Self, SynthError> {
        let v = [
            [phase_variance.get(0), phase_variance.get(2)],
            [phase_variance.get(8), phase_variance.get(10)],
        ];
        let w2 = block_weights(2, v);
        let w16 = block_weights(16, v);
        let green = fit_class(GREEN_TARGETS, DIAGONAL_COUPLING, &w2, &w16)?;
        let red_blue = fit_class(RED_BLUE_TARGETS, 0.0, &w2, &w16)?;
        let fit = vec![
            FactorCheck {
                class: ColorClass::Green,
                k: 2,
                target: GREEN_TARGETS.0,
                measured_range: (1.38, 1.38),
                model: block_factor_with(&green, &w2),
            },
            FactorCheck {
                class: ColorClass::Green,
                k: 16,
                target: GREEN_TARGETS.1,
                measured_range: (2.36, 2.50),
                model: block_factor_with(&green, &w16),
            },
            FactorCheck {
                class: ColorClass::RedBlue,
                k: 2,
                target: RED_BLUE_TARGETS.0,
                measured_range: (1.79, 1.94),
                model: block_factor_with(&red_blue, &w2),
            },
            FactorCheck {
                class: ColorClass::RedBlue,
                k: 16,
                target: RED_BLUE_TARGETS.1,
                measured_range: (4.03, 4.23),
                model: block_factor_with(&red_blue, &w16),
            },
        ];
        let check = |name, a: &ClassFilter, b: &ClassFilter, lag, range: (f64, f64)| {
            let model = filter_correlation(a, b, lag);
            CorrelationCheck {
                name,
                lag,
                model,
                measured_range: range,
                inside: model >= range.0 && model <= range.1,
            }
        };
        let emergent = vec![
            check("Gr→Gb", &green, &green, (1, 1), (0.31, 0.52)),
            check("Gr→R (bright)", &green, &red_blue, (1, 0), (0.27, 0.29)),
            check("G same colour", &green, &green, (2, 0), (0.05, 0.42)),
            check(
                "R/B same colour",
                &red_blue,
                &red_blue,
                (2, 0),
                (0.05, 0.42),
            ),
            check("G same colour", &green, &green, (4, 0), (0.03, 0.11)),
            check(
                "R/B same colour",
                &red_blue,
                &red_blue,
                (4, 0),
                (0.03, 0.11),
            ),
            check("G same colour", &green, &green, (6, 0), (-0.04, 0.04)),
            check(
                "R/B same colour",
                &red_blue,
                &red_blue,
                (6, 0),
                (-0.04, 0.04),
            ),
            check("G same colour", &green, &green, (8, 0), (-0.02, 0.02)),
            check(
                "R/B same colour",
                &red_blue,
                &red_blue,
                (8, 0),
                (-0.02, 0.02),
            ),
        ];
        Ok(Self {
            green,
            red_blue,
            phase_variance: v,
            fit,
            emergent,
        })
    }

    pub fn filter(&self, class: ColorClass) -> &ClassFilter {
        match class {
            ColorClass::RedBlue => &self.red_blue,
            ColorClass::Green | ColorClass::Mono => &self.green,
        }
    }

    /// The exact F(k) of a class in the generated field (cyclo-stationary).
    pub fn block_factor(&self, class: ColorClass, k: usize) -> f64 {
        block_factor_with(self.filter(class), &block_weights(k, self.phase_variance))
    }
}

/// Nested bisection: for a width, τ such that F(2) hits its target; then the
/// width such that F(16) does. Both factors grow with their parameter over
/// the bracket; a bracket that does not hold the target is refused.
fn fit_class(
    targets: (f64, f64),
    delta: f64,
    w2: &[((i32, i32), f64)],
    w16: &[((i32, i32), f64)],
) -> Result<ClassFilter, SynthError> {
    let (t2, t16) = targets;
    let tau_for = |width: f64| -> Result<f64, SynthError> {
        let (mut lo, mut hi) = (0.0, 5.0);
        let f = |tau| block_factor_with(&ClassFilter::new(tau, width, delta), w2);
        if f(lo) > t2 || f(hi) < t2 {
            return Err(SynthError::Fit(format!(
                "F(2) = {t2} is outside [{}, {}] at width {width}",
                f(lo),
                f(hi)
            )));
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if f(mid) < t2 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(0.5 * (lo + hi))
    };
    let f16 = |width: f64| -> Result<f64, SynthError> {
        let tau = tau_for(width)?;
        Ok(block_factor_with(&ClassFilter::new(tau, width, delta), w16))
    };
    let (mut lo, mut hi) = (1.0, 3.5);
    if f16(lo)? > t16 || f16(hi)? < t16 {
        return Err(SynthError::Fit(format!(
            "F(16) = {t16} is outside the reach of widths 1.0..3.5"
        )));
    }
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if f16(mid)? < t16 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let width = 0.5 * (lo + hi);
    let filter = ClassFilter::new(tau_for(width)?, width, delta);
    let (got2, got16) = (
        block_factor_with(&filter, w2),
        block_factor_with(&filter, w16),
    );
    if (got2 - t2).abs() > FIT_TOLERANCE || (got16 - t16).abs() > FIT_TOLERANCE {
        return Err(SynthError::Fit(format!(
            "reached F(2) {got2:.4} and F(16) {got16:.4} for targets {t2} and {t16}"
        )));
    }
    Ok(filter)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_fit_reaches_the_measured_factors() {
        let model = CorrelationModel::fitted().unwrap();
        for check in &model.fit {
            assert!(
                (check.model - check.target).abs() <= FIT_TOLERANCE,
                "{check:?}"
            );
        }
        assert!((model.block_factor(ColorClass::Green, 2) - 1.38).abs() < 1e-3);
        assert!((model.block_factor(ColorClass::RedBlue, 16) - 4.13).abs() < 1e-3);
        // The normalisation keeps the variance: ρ(0) = 1.
        let g = &model.green;
        assert!((filter_correlation(g, g, (0, 0)) - 1.0).abs() < 1e-12);
        // The key correlations land in their measured ranges.
        let gr_gb = &model.emergent[0];
        assert!(gr_gb.inside, "{gr_gb:?}");
        for check in &model.emergent {
            assert!(check.model.abs() < 0.6, "{check:?}");
        }
    }

    #[test]
    fn white_fields_have_unit_factors() {
        let white = ClassFilter::new(0.0, 1.0, 0.0);
        let flat = [[1.0; 2]; 2];
        for k in [2, 4, 16] {
            let f = block_factor_with(&white, &block_weights(k, flat));
            assert!((f - 1.0).abs() < 1e-12, "k {k}: {f}");
        }
        // A stationary field's weights are the triangle (1 − |l|/k)².
        let weights = block_weights(4, flat);
        let w = weights.iter().find(|(l, _)| *l == (1, 2)).unwrap().1;
        assert!((w - 0.75 * 0.5).abs() < 1e-12);
    }
}
