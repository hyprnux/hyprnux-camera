//! Temporal indicators: static noise, ghosts behind a moving edge, and noise
//! right after an exposure step.
//!
//! - Static σ: over a run of frames of a static scene, the square root of
//!   the mean over pixels of each pixel's sample variance in time. The ratio
//!   of two such σ (with and without temporal denoise) is the P12 static
//!   ratio.
//! - Ghost energy: the mean square of (output − truth) in a band behind a
//!   moving edge, over the same mean square in a static region of the same
//!   frame (the floor). Without a ghost both are noise and the ratio is
//!   about 1; the band is "under the floor" when the ratio is at most
//!   [`ghost_limit`], 1 plus three standard errors of the ratio of two mean
//!   squares of independent Gaussian noise (relative SE √(2/n) each).
//! - Step σ: the spatial sd of a flat region in each frame after an
//!   exposure step, over the mean spatial sd of the frames the caller calls
//!   steady.

use serde::Serialize;

use super::plane::{mean_sd, Plane};
use crate::error::{metric_error, SynthError};
use crate::sensor::Rect;

/// The temporal σ of `region` over `frames`; refused below two frames or
/// with frames of different sizes.
pub fn temporal_sigma(frames: &[Plane], region: Rect) -> Result<f64, SynthError> {
    if frames.len() < 2 {
        return Err(metric_error(
            "temporal σ",
            format!("{} frames", frames.len()),
        ));
    }
    let values: Vec<Vec<f64>> = frames
        .iter()
        .map(|f| f.values(region))
        .collect::<Result<_, _>>()?;
    let n = frames.len() as f64;
    let pixels = values[0].len();
    let mut total = 0.0;
    for i in 0..pixels {
        let mean = values.iter().map(|v| v[i]).sum::<f64>() / n;
        total += values.iter().map(|v| (v[i] - mean).powi(2)).sum::<f64>() / (n - 1.0);
    }
    Ok((total / pixels as f64).sqrt())
}

/// The mean square of (output − truth) over `region`.
pub fn mean_square_error(output: &Plane, truth: &Plane, region: Rect) -> Result<f64, SynthError> {
    let (o, t) = (output.values(region)?, truth.values(region)?);
    Ok(o.iter().zip(&t).map(|(a, b)| (a - b).powi(2)).sum::<f64>() / o.len() as f64)
}

/// One frame's ghost energy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct GhostEnergy {
    pub band: f64,
    pub floor: f64,
    pub ratio: f64,
    pub limit: f64,
    pub under_floor: bool,
}

/// 1 + 3·√(2/n_band + 2/n_floor).
pub fn ghost_limit(band_samples: usize, floor_samples: usize) -> f64 {
    1.0 + 3.0 * (2.0 / band_samples as f64 + 2.0 / floor_samples as f64).sqrt()
}

/// The ghost energy of one frame; refused when the floor is 0 (a noiseless
/// output has no floor to compare with).
pub fn ghost_energy(
    output: &Plane,
    truth: &Plane,
    band: Rect,
    floor_region: Rect,
) -> Result<GhostEnergy, SynthError> {
    let band_mse = mean_square_error(output, truth, band)?;
    let floor = mean_square_error(output, truth, floor_region)?;
    if floor <= 0.0 {
        return Err(metric_error(
            "ghost energy",
            "the floor region has no noise",
        ));
    }
    let limit = ghost_limit(
        band.w as usize * band.h as usize,
        floor_region.w as usize * floor_region.h as usize,
    );
    let ratio = band_mse / floor;
    Ok(GhostEnergy {
        band: band_mse,
        floor,
        ratio,
        limit,
        under_floor: ratio <= limit,
    })
}

/// The first frame from which every later frame is under the floor, or
/// `None` if the last one is not; refused on an empty series.
pub fn settle_frame(series: &[GhostEnergy]) -> Result<Option<usize>, SynthError> {
    if series.is_empty() {
        return Err(metric_error("ghost settle", "no frame"));
    }
    Ok(series
        .iter()
        .rposition(|g| !g.under_floor)
        .map_or(Some(0), |last_bad| {
            (last_bad + 1 < series.len()).then_some(last_bad + 1)
        }))
}

/// Noise right after an exposure step.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StepSigma {
    pub steady: f64,
    /// The spatial σ of each frame after the step.
    pub after: Vec<f64>,
    /// The largest of after / steady.
    pub max_ratio: f64,
}

/// `after` and `steady` are frame lists of the same flat `region`; refused
/// when either is empty.
pub fn step_sigma(
    after: &[Plane],
    steady: &[Plane],
    region: Rect,
) -> Result<StepSigma, SynthError> {
    if after.is_empty() || steady.is_empty() {
        return Err(metric_error(
            "step σ",
            format!("{} frames after, {} steady", after.len(), steady.len()),
        ));
    }
    let sd = |p: &Plane| -> Result<f64, SynthError> { Ok(mean_sd(&p.values(region)?)?.1) };
    let steady_sd = steady.iter().map(sd).collect::<Result<Vec<_>, _>>()?;
    let steady = steady_sd.iter().sum::<f64>() / steady_sd.len() as f64;
    if steady <= 0.0 {
        return Err(metric_error("step σ", "the steady frames have no noise"));
    }
    let after = after.iter().map(sd).collect::<Result<Vec<_>, _>>()?;
    let max_ratio = after.iter().map(|s| s / steady).fold(0.0, f64::max);
    Ok(StepSigma {
        steady,
        after,
        max_ratio,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::{Purpose, Rng, StreamKey};

    fn noisy(seed: u64, sigma: f64, base: impl Fn(usize, usize) -> f64) -> Plane {
        let mut rng = Rng::stream(StreamKey::fixed(seed, Purpose::Noise, 0));
        let noise: Vec<f64> = (0..64 * 64).map(|_| sigma * rng.normal()).collect();
        Plane::from_fn(64, 64, |x, y| base(x, y) + noise[y * 64 + x]).unwrap()
    }

    #[test]
    fn temporal_sigma_and_its_ratio() {
        let frames: Vec<Plane> = (0..8).map(|i| noisy(i, 2.0, |_, _| 100.0)).collect();
        let s = temporal_sigma(&frames, Rect::new(0, 0, 64, 64)).unwrap();
        assert!((s - 2.0).abs() < 0.05, "{s}");
        // A recursive average with weight 1/4 (steady state σ·√(1/7)).
        let mut acc = frames[0].clone();
        let mut filtered = Vec::new();
        for f in &frames[1..] {
            let data = acc
                .data()
                .iter()
                .zip(f.data())
                .map(|(a, b)| 0.75 * a + 0.25 * b)
                .collect();
            acc = Plane::new(64, 64, data).unwrap();
            filtered.push(acc.clone());
        }
        let t = temporal_sigma(&filtered[3..], Rect::new(0, 0, 64, 64)).unwrap();
        assert!(t / s < 0.6, "{}", t / s);
        assert!(temporal_sigma(&frames[..1], Rect::new(0, 0, 4, 4)).is_err());
    }

    #[test]
    fn a_decaying_ghost_settles_where_it_falls_under_the_floor() {
        let truth = Plane::from_fn(64, 64, |_, _| 100.0).unwrap();
        let band = Rect::new(0, 0, 16, 64);
        let floor = Rect::new(32, 0, 32, 64);
        let series: Vec<GhostEnergy> = (0..10u64)
            .map(|k| {
                let ghost = 40.0 * 0.5f64.powi(k as i32);
                let out = noisy(k, 2.0, |x, _| 100.0 + if x < 16 { ghost } else { 0.0 });
                ghost_energy(&out, &truth, band, floor).unwrap()
            })
            .collect();
        // Ghost² over σ² = 4 adds 400 to 0.39 floors in frames 0..=5; the
        // limit is 1.16, so the ghost settles at frame 6 or 7.
        let settled = settle_frame(&series).unwrap();
        assert!(settled.is_some_and(|s| (5..=7).contains(&s)), "{settled:?}");
        assert!(series[0].ratio > 100.0);
        assert!(settle_frame(&[]).is_err());
        assert!(ghost_energy(&truth, &truth, band, floor).is_err());
    }

    #[test]
    fn step_sigma_compares_with_the_steady_state() {
        let region = Rect::new(0, 0, 64, 64);
        let steady: Vec<Plane> = (0..4).map(|i| noisy(i, 2.0, |_, _| 200.0)).collect();
        let after: Vec<Plane> = (10..15)
            .map(|i| noisy(i, if i == 10 { 3.0 } else { 2.0 }, |_, _| 200.0))
            .collect();
        let step = step_sigma(&after, &steady, region).unwrap();
        assert!((step.max_ratio - 1.5).abs() < 0.08, "{step:?}");
        assert_eq!(step.after.len(), 5);
        assert!(step_sigma(&[], &steady, region).is_err());
    }
}
