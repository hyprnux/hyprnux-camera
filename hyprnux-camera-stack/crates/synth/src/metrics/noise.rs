//! Noise from frame pairs, and the checks of the noise model.
//!
//! Two frames of the same static scene differ only by noise, so the standard
//! deviation of their difference divided by √2 is the per-frame σ, free of
//! the scene's own structure (per channel on raw frames, on Y for outputs).
//! The same difference image gives the block-variance factors F(k) (the
//! variance of k×k same-colour block sums over k² times the sample variance,
//! blocks on the 4-cell grid) and the correlation between channels at a lag.
//! Variance against level is fitted by ordinary least squares, with the
//! textbook standard errors of slope and intercept.

use serde::Serialize;

use super::plane::Plane;
use crate::error::{invalid, metric_error, SynthError};
use crate::sensor::{Channel, Rect, SensorDesc};

/// σ of one frame from two: sd(a − b) / √2.
pub fn pair_sigma(a: &[f64], b: &[f64]) -> Result<f64, SynthError> {
    if a.len() != b.len() || a.len() < 2 {
        return Err(metric_error(
            "pair σ",
            format!("{} and {} values", a.len(), b.len()),
        ));
    }
    let diff: Vec<f64> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let (_, sd) = super::plane::mean_sd(&diff)?;
    Ok(sd / std::f64::consts::SQRT_2)
}

/// σ of a plane region from a pair of planes.
pub fn plane_pair_sigma(a: &Plane, b: &Plane, region: Rect) -> Result<f64, SynthError> {
    pair_sigma(&a.values(region)?, &b.values(region)?)
}

/// σ per channel of a raw region from a pair of raw frames.
pub fn raw_pair_sigma(
    sensor: &SensorDesc,
    a: &[u16],
    b: &[u16],
    region: Rect,
) -> Result<Vec<(Channel, f64)>, SynthError> {
    sensor
        .cfa()
        .channels()
        .iter()
        .map(|&channel| {
            let pa = super::plane::raw_channel(sensor, a, channel, region)?;
            let pb = super::plane::raw_channel(sensor, b, channel, region)?;
            Ok((channel, pair_sigma(pa.data(), pb.data())?))
        })
        .collect()
}

/// A least-squares line with its standard errors.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LineFit {
    pub slope: f64,
    pub intercept: f64,
    pub slope_se: f64,
    pub intercept_se: f64,
    pub points: usize,
}

/// Fits y = slope·x + intercept; refused below three points or with x
/// constant.
pub fn linear_fit(x: &[f64], y: &[f64]) -> Result<LineFit, SynthError> {
    let n = x.len();
    if n != y.len() || n < 3 {
        return Err(metric_error("line fit", format!("{n} points")));
    }
    let nf = n as f64;
    let mx = x.iter().sum::<f64>() / nf;
    let my = y.iter().sum::<f64>() / nf;
    let sxx: f64 = x.iter().map(|v| (v - mx).powi(2)).sum();
    if sxx <= 0.0 {
        return Err(metric_error("line fit", "x is constant"));
    }
    let sxy: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let rss: f64 = x
        .iter()
        .zip(y)
        .map(|(a, b)| (b - intercept - slope * a).powi(2))
        .sum();
    let s2 = rss / (nf - 2.0);
    Ok(LineFit {
        slope,
        intercept,
        slope_se: (s2 / sxx).sqrt(),
        intercept_se: (s2 * (1.0 / nf + mx * mx / sxx)).sqrt(),
        points: n,
    })
}

/// The value of `diff` (one value per sample of the frame) at (x, y).
fn at(sensor: &SensorDesc, diff: &[f64], x: u32, y: u32) -> f64 {
    diff[y as usize * sensor.width() as usize + x as usize]
}

/// F(k) of `channel` in a difference frame: blocks of k×k same-colour
/// samples whose first sample is at the start of a 4x4 cell, inside
/// `region`. Refused with no whole block.
pub fn block_factor(
    sensor: &SensorDesc,
    diff: &[f64],
    channel: Channel,
    k: u32,
    region: Rect,
) -> Result<f64, SynthError> {
    let (px, py) = sensor
        .cfa()
        .position(channel)
        .ok_or_else(|| invalid("block factor", format!("{channel:?} is not in the CFA")))?;
    let [cx, cy] = sensor.cell_phase().unwrap_or([0, 0]);
    let span = 2 * k;
    // The first cell origin at or after the region's start.
    let first = |start: u32, phase: u32| start + (phase + 4 - start % 4) % 4;
    let (x0, y0) = (first(region.x, cx), first(region.y, cy));
    let (mut block_sq, mut blocks) = (0.0, 0u64);
    let (mut sample_sq, mut samples) = (0.0, 0u64);
    let mut by = y0;
    while by + span <= region.y + region.h {
        let mut bx = x0;
        while bx + span <= region.x + region.w {
            let mut sum = 0.0;
            for j in 0..k {
                for i in 0..k {
                    let v = at(sensor, diff, bx + px + 2 * i, by + py + 2 * j);
                    sum += v;
                    sample_sq += v * v;
                    samples += 1;
                }
            }
            block_sq += sum * sum;
            blocks += 1;
            bx += span;
        }
        by += span;
    }
    if blocks == 0 || sample_sq <= 0.0 {
        return Err(metric_error(
            "block factor",
            format!("no {k}x{k} block in {region:?}"),
        ));
    }
    let block_var = block_sq / blocks as f64;
    let sample_var = sample_sq / samples as f64;
    Ok(block_var / (f64::from(k * k) * sample_var))
}

/// The correlation of `diff` between samples of `channel` and the samples
/// `lag` away, inside `region`.
pub fn lag_correlation(
    sensor: &SensorDesc,
    diff: &[f64],
    channel: Channel,
    lag: (i32, i32),
    region: Rect,
) -> Result<f64, SynthError> {
    let (px, py) = sensor
        .cfa()
        .position(channel)
        .ok_or_else(|| invalid("correlation", format!("{channel:?} is not in the CFA")))?;
    let period = sensor.cfa().period();
    let (mut sab, mut saa, mut sbb) = (0.0, 0.0, 0.0);
    let reach = lag.0.unsigned_abs().max(lag.1.unsigned_abs());
    let mut y = region.y + py + period * reach.div_ceil(period);
    while y + reach < region.y + region.h {
        let mut x = region.x + px + period * reach.div_ceil(period);
        while x + reach < region.x + region.w {
            let a = at(sensor, diff, x, y);
            let b = at(
                sensor,
                diff,
                x.wrapping_add_signed(lag.0),
                y.wrapping_add_signed(lag.1),
            );
            sab += a * b;
            saa += a * a;
            sbb += b * b;
            x += period;
        }
        y += period;
    }
    if saa <= 0.0 || sbb <= 0.0 {
        return Err(metric_error(
            "correlation",
            format!("no pair in {region:?}"),
        ));
    }
    Ok(sab / (saa * sbb).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn pair_sigma_recovers_white_noise() {
        let mut rng = Rng::from_seed(1);
        let a: Vec<f64> = (0..100_000)
            .map(|i| (i % 7) as f64 + 3.0 * rng.normal())
            .collect();
        let b: Vec<f64> = (0..100_000)
            .map(|i| (i % 7) as f64 + 3.0 * rng.normal())
            .collect();
        let sigma = pair_sigma(&a, &b).unwrap();
        assert!((sigma - 3.0).abs() < 0.03, "{sigma}");
        assert!(pair_sigma(&a[..1], &b[..1]).is_err());
    }

    #[test]
    fn line_fits_recover_slope_and_intercept() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let y = [5.0, 7.0, 9.0, 11.0];
        let fit = linear_fit(&x, &y).unwrap();
        assert!((fit.slope - 2.0).abs() < 1e-12 && (fit.intercept - 3.0).abs() < 1e-12);
        assert!(fit.slope_se < 1e-9);
        assert!(linear_fit(&[1.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_err());
    }

    #[test]
    fn white_differences_have_unit_factors_and_no_correlation() {
        let sensor = SensorDesc::new(
            "t",
            256,
            256,
            crate::sensor::Cfa::Grbg,
            10,
            64,
            1023,
            Rect::new(0, 0, 256, 256),
            Some([0, 0]),
        )
        .unwrap();
        let mut rng = Rng::from_seed(2);
        let diff: Vec<f64> = (0..256 * 256).map(|_| rng.normal()).collect();
        let all = Rect::new(0, 0, 256, 256);
        let f2 = block_factor(&sensor, &diff, Channel::Gr, 2, all).unwrap();
        assert!((f2 - 1.0).abs() < 0.05, "{f2}");
        let rho = lag_correlation(&sensor, &diff, Channel::Gr, (1, 1), all).unwrap();
        assert!(rho.abs() < 0.03, "{rho}");
        assert!(block_factor(&sensor, &diff, Channel::Gr, 200, all).is_err());
    }
}
