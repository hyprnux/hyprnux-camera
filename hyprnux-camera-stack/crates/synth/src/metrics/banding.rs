//! Banding: flat runs on a ramp, distinct output levels, and row banding
//! from mains flicker.
//!
//! Flat runs (contouring): on each row of an 8-bit ramp the longest run of
//! equal codes, in pixels, is divided by the pixels one code step spans on
//! that row (the inverse of the least-squares slope in codes per pixel), so a
//! clean ramp scores 1 step and a ramp that skips or holds codes scores more.
//!
//! Distinct levels: the number of different codes inside a region (for a
//! P010 ramp, the 10-bit codes of Y).
//!
//! Row banding: the relative row means (row mean over the mean, minus 1) are
//! detrended by a least-squares line, Hann windowed, and their amplitude at
//! the flicker frequency read by the Goertzel recurrence (G. Goertzel, "An
//! algorithm for the evaluation of finite trigonometric series", 1958), which
//! gives |X(ω)| for any ω, not only a bin. Amplitude = 2|X| / Σw, so a
//! sinusoid of relative amplitude A reads A. The noise of that amplitude is
//! 2σ√(Σw²)/Σw, with σ the row-mean noise estimated from first differences
//! (their sd over √2, robust to the slow flicker itself). A frame is flagged
//! when its amplitude reaches both [`MIN_BANDING_AMPLITUDE`] and
//! [`BANDING_SNR`] times its noise. The frequency is given in cycles per
//! output row: f × line time × sensor rows per output row.

use std::collections::BTreeSet;

use serde::Serialize;

use super::noise::linear_fit;
use super::plane::{mean_sd, Plane};
use crate::error::{metric_error, SynthError};
use crate::sensor::Rect;

/// Below this relative amplitude no banding is reported.
pub const MIN_BANDING_AMPLITUDE: f64 = 0.01;

/// The amplitude must reach this many noise RMS.
pub const BANDING_SNR: f64 = 5.0;

/// The worst row of a ramp.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FlatRun {
    pub row: usize,
    /// The longest run of equal codes, pixels.
    pub run_px: usize,
    /// Pixels per code step on that row.
    pub px_per_code: f64,
    /// run_px / px_per_code.
    pub steps: f64,
}

/// The worst flat run over the rows of `region` of a ramp of codes (values
/// are rounded to codes). Refused when a row is flat (no ramp to score).
pub fn ramp_flat_run(plane: &Plane, region: Rect) -> Result<FlatRun, SynthError> {
    plane.check_region(region)?;
    let (x0, x1) = (region.x as usize, (region.x + region.w) as usize);
    let xs: Vec<f64> = (x0..x1).map(|x| x as f64).collect();
    let mut worst: Option<FlatRun> = None;
    for y in region.y as usize..(region.y + region.h) as usize {
        let codes: Vec<f64> = plane.row(y)[x0..x1].iter().map(|v| v.round()).collect();
        let slope = linear_fit(&xs, &codes)?.slope.abs();
        if slope * (codes.len() as f64) < 1.0 {
            return Err(metric_error(
                "flat run",
                format!("row {y} is not a ramp (slope {slope})"),
            ));
        }
        let (mut longest, mut run) = (1, 1);
        for pair in codes.windows(2) {
            run = if pair[0] == pair[1] { run + 1 } else { 1 };
            longest = longest.max(run);
        }
        let px_per_code = 1.0 / slope;
        let row = FlatRun {
            row: y,
            run_px: longest,
            px_per_code,
            steps: longest as f64 / px_per_code,
        };
        if worst.is_none_or(|w| row.steps > w.steps) {
            worst = Some(row);
        }
    }
    worst.ok_or_else(|| metric_error("flat run", "no row"))
}

/// The number of distinct codes in `region` (values rounded to codes).
pub fn distinct_levels(plane: &Plane, region: Rect) -> Result<usize, SynthError> {
    let set: BTreeSet<i64> = plane
        .values(region)?
        .iter()
        .map(|v| v.round() as i64)
        .collect();
    Ok(set.len())
}

/// One frame's row-banding verdict.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct BandingDetection {
    pub cycles_per_row: f64,
    /// Relative amplitude at the flicker frequency.
    pub amplitude: f64,
    /// Its noise RMS.
    pub noise_rms: f64,
    pub threshold: f64,
    pub detected: bool,
}

/// The relative amplitude at `cycles_per_row` of a column of row means.
/// Refused below 16 rows, on a non-positive mean, or at a frequency outside
/// (0, 0.5).
pub fn row_banding(row_means: &[f64], cycles_per_row: f64) -> Result<BandingDetection, SynthError> {
    let n = row_means.len();
    if n < 16 || !(cycles_per_row > 0.0 && cycles_per_row < 0.5) {
        return Err(metric_error(
            "row banding",
            format!("{n} rows at {cycles_per_row} cycles per row"),
        ));
    }
    let mean = row_means.iter().sum::<f64>() / n as f64;
    if mean <= 0.0 || !mean.is_finite() {
        return Err(metric_error("row banding", format!("mean {mean}")));
    }
    let rows: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let relative: Vec<f64> = row_means.iter().map(|m| m / mean - 1.0).collect();
    let line = linear_fit(&rows, &relative)?;
    let residual: Vec<f64> = relative
        .iter()
        .enumerate()
        .map(|(i, v)| v - line.intercept - line.slope * i as f64)
        .collect();
    let diffs: Vec<f64> = residual.windows(2).map(|p| p[1] - p[0]).collect();
    let sigma = mean_sd(&diffs)?.1 / std::f64::consts::SQRT_2;

    let last = (n - 1) as f64;
    let window: Vec<f64> = (0..n)
        .map(|i| 0.5 * (1.0 - (std::f64::consts::TAU * i as f64 / last).cos()))
        .collect();
    let sum_w: f64 = window.iter().sum();
    let sum_w2: f64 = window.iter().map(|w| w * w).sum();
    let omega = std::f64::consts::TAU * cycles_per_row;
    let coeff = 2.0 * omega.cos();
    let (mut s1, mut s2) = (0.0, 0.0);
    for (v, w) in residual.iter().zip(&window) {
        let s0 = v * w + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    let magnitude = (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt();
    let amplitude = 2.0 * magnitude / sum_w;
    let noise_rms = 2.0 * sigma * sum_w2.sqrt() / sum_w;
    let threshold = MIN_BANDING_AMPLITUDE.max(BANDING_SNR * noise_rms);
    Ok(BandingDetection {
        cycles_per_row,
        amplitude,
        noise_rms,
        threshold,
        detected: amplitude >= threshold,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::decode::{
        decode, encode, Colorimetry, Decoded, ImageLayout, Matrix, PixelFormat, Range, Transfer,
    };
    use crate::rng::{Purpose, Rng, StreamKey};

    #[test]
    fn a_clean_ramp_scores_one_step_and_a_held_code_more() {
        // 0..=255 over 1024 px: 4 px per code.
        let ramp = Plane::from_fn(1024, 2, |x, _| (x as f64 * 255.0 / 1023.0).round()).unwrap();
        let run = ramp_flat_run(&ramp, ramp.bounds()).unwrap();
        assert!(run.steps <= 1.3, "{run:?}");
        // Hold codes 100..=104 at 100: 5 codes flat, about 5 steps.
        let held = Plane::from_fn(1024, 2, |x, _| {
            let c = (x as f64 * 255.0 / 1023.0).round();
            if (100.0..=104.0).contains(&c) {
                100.0
            } else {
                c
            }
        })
        .unwrap();
        let run = ramp_flat_run(&held, held.bounds()).unwrap();
        assert!(run.steps > 4.5 && run.steps < 5.5, "{run:?}");
        let flat = Plane::from_fn(64, 1, |_, _| 7.0).unwrap();
        assert!(ramp_flat_run(&flat, flat.bounds()).is_err());
    }

    #[test]
    fn a_p010_ramp_keeps_every_level() {
        let grey = |w: usize| Plane::from_fn(w, 2, |x, _| x as f64 / (w - 1) as f64).unwrap();
        let w = 4096;
        let layout = ImageLayout::aligned(PixelFormat::P010, w, 2, 64, 4096).unwrap();
        for (range, want) in [(Range::Full, 1024), (Range::Limited, 877)] {
            let col = Colorimetry {
                matrix: Matrix::Bt709,
                range,
                transfer: Transfer::Bt709,
            };
            let bytes = encode(&[grey(w), grey(w), grey(w)], &layout, col).unwrap();
            let Decoded::Yuv { y, .. } = decode(&bytes, &layout).unwrap() else {
                panic!("P010 decodes to Y′CbCr");
            };
            assert_eq!(distinct_levels(&y, y.bounds()).unwrap(), want);
        }
    }

    #[test]
    fn five_percent_banding_is_found_and_noise_is_not() {
        let cycles = 100.0 * 14.0e-6;
        let rows = 2176;
        let mut rng = Rng::stream(StreamKey::fixed(7, Purpose::Noise, 0));
        let noise: Vec<f64> = (0..rows).map(|_| 0.002 * rng.normal()).collect();
        let banded: Vec<f64> = (0..rows)
            .map(|i| {
                let phase = std::f64::consts::TAU * cycles * i as f64 + 0.7;
                120.0 * (1.0 + 0.05 * phase.sin() + noise[i])
            })
            .collect();
        let found = row_banding(&banded, cycles).unwrap();
        assert!(found.detected, "{found:?}");
        assert!((found.amplitude - 0.05).abs() < 0.0025, "{found:?}");
        let clean: Vec<f64> = noise.iter().map(|n| 120.0 * (1.0 + n)).collect();
        let none = row_banding(&clean, cycles).unwrap();
        assert!(!none.detected, "{none:?}");
        // A slow brightness slope is not banding.
        let sloped: Vec<f64> = (0..rows)
            .map(|i| 120.0 * (1.0 + 0.2 * i as f64 / rows as f64 + noise[i]))
            .collect();
        assert!(!row_banding(&sloped, cycles).unwrap().detected);
        assert!(row_banding(&banded[..8], cycles).is_err());
        assert!(row_banding(&banded, 0.6).is_err());
    }
}
