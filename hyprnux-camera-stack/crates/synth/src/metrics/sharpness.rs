//! Sharpness: gradient energy at several offsets, and MTF50 from a slanted
//! edge.
//!
//! Gradient energy at offset k is the mean of ((p(x+k, y) − p(x, y))² +
//! (p(x, y+k) − p(x, y))²) / 2 over a region: offset 1 weighs the finest
//! detail, 8 the coarse structure.
//!
//! MTF50 follows the slanted-edge method of ISO 12233 (e-SFR), rebuilt from
//! its description:
//! 1. each row's edge position is the centroid of its central-difference
//!    derivative;
//! 2. a least-squares line through those positions gives the edge angle;
//!    then, twice, each row's centroid is taken again with the derivative
//!    weighted by a Hamming window of half-width max(8, w/4) pixels centred
//!    on the line, and the line refitted, so noise far from the edge does
//!    not drag the centroids (and tilt the line);
//! 3. every pixel's signed distance to the line, measured along the edge
//!    normal, places it in 4× oversampled bins (a quarter pixel wide): the
//!    edge-spread function (ESF);
//! 4. the line-spread function (LSF) is the ESF's central difference;
//! 5. a Hamming window centred on the LSF's centroid, then a DFT on a fine
//!    frequency grid, normalised at 0;
//! 6. the response is divided by the transfer of the central difference,
//!    sinc(2fΔ), and of the bin width, sinc(fΔ), with Δ = 1/4;
//! 7. MTF50 is the first frequency where it falls to 0.5 (linear
//!    interpolation), in cycles per pixel along the edge normal.

use std::f64::consts::PI;

use serde::Serialize;

use super::plane::Plane;
use crate::error::{metric_error, SynthError};
use crate::sensor::Rect;

/// Gradient energy at each offset over `region` (which must leave room for
/// the largest offset).
pub fn gradient_energy(
    plane: &Plane,
    region: Rect,
    offsets: &[usize],
) -> Result<Vec<(usize, f64)>, SynthError> {
    plane.check_region(region)?;
    offsets
        .iter()
        .map(|&k| {
            let (x0, y0) = (region.x as usize, region.y as usize);
            let (x1, y1) = (x0 + region.w as usize, y0 + region.h as usize);
            if k == 0 || x0 + k >= x1 || y0 + k >= y1 {
                return Err(metric_error(
                    "gradient energy",
                    format!("offset {k} in {region:?}"),
                ));
            }
            let (mut sum, mut n) = (0.0, 0u64);
            for y in y0..y1 - k {
                for x in x0..x1 - k {
                    let p = plane.get(x, y);
                    let dx = plane.get(x + k, y) - p;
                    let dy = plane.get(x, y + k) - p;
                    sum += 0.5 * (dx * dx + dy * dy);
                    n += 1;
                }
            }
            Ok((k, sum / n as f64))
        })
        .collect()
}

/// The oversampling of the ESF.
const OVERSAMPLING: f64 = 4.0;
/// The frequency step of the MTF, cycles per pixel.
const FREQUENCY_STEP: f64 = 0.001;

/// What the slanted-edge method measured.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct EdgeMtf {
    /// The edge's angle from vertical, degrees.
    pub angle_deg: f64,
    pub mtf50: f64,
    /// MTF at 0.125, 0.25 and 0.5 cycles per pixel.
    pub mtf_at: [(f64, f64); 3],
    pub rows: usize,
    pub bins: usize,
}

/// sin(πx)/(πx).
fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
    }
}

/// The centroid of a row's central-difference derivative (pixel centres at
/// i + 0.5), weighted by a Hamming window of `half_width` about `centre` when
/// one is given; `None` when the derivative sums to 0.
fn row_centroid(row: &[f64], centre: Option<f64>, half_width: f64) -> Option<f64> {
    let (mut sum, mut moment) = (0.0, 0.0);
    for i in 1..row.len() - 1 {
        let position = i as f64 + 0.5;
        let weight = centre.map_or(1.0, |c| {
            let t = (position - c) / half_width;
            if t.abs() >= 1.0 {
                0.0
            } else {
                0.54 + 0.46 * (PI * t).cos()
            }
        });
        let d = weight * (row[i + 1] - row[i - 1]) / 2.0;
        sum += d;
        moment += d * position;
    }
    (sum.abs() > f64::EPSILON).then(|| moment / sum)
}

/// MTF of a near-vertical edge (within ±45° of vertical) inside `region`.
pub fn slanted_edge_mtf(plane: &Plane, region: Rect) -> Result<EdgeMtf, SynthError> {
    plane.check_region(region)?;
    let (x0, y0) = (region.x as usize, region.y as usize);
    let (w, h) = (region.w as usize, region.h as usize);
    if w < 16 || h < 16 {
        return Err(metric_error(
            "slanted edge",
            format!("{region:?} is too small"),
        ));
    }
    // 1-2. Per-row centroids and a line through them, then twice more with
    //      the derivative windowed about the line.
    let half_width = (w as f64 / 4.0).max(8.0);
    let mut line = None;
    let mut rows = 0;
    for _ in 0..3 {
        let (mut ys, mut xs) = (Vec::with_capacity(h), Vec::with_capacity(h));
        for y in y0..y0 + h {
            let yc = y as f64 + 0.5;
            let centre = line.map(|(a, b): (f64, f64)| a + b * yc - x0 as f64);
            let row = &plane.row(y)[x0..x0 + w];
            if let Some(x) = row_centroid(row, centre, half_width) {
                ys.push(yc);
                xs.push(x0 as f64 + x);
            }
        }
        if ys.len() < h / 2 {
            return Err(metric_error("slanted edge", "no edge in most rows"));
        }
        let fit = super::noise::linear_fit(&ys, &xs)?;
        line = Some((fit.intercept, fit.slope));
        rows = ys.len();
    }
    let (a, b) = line.ok_or_else(|| metric_error("slanted edge", "no line"))?;
    let cos = 1.0 / (1.0 + b * b).sqrt();
    // 3. Bins of width Δ along the normal; keep the distances every row
    //    reaches.
    let delta = 1.0 / OVERSAMPLING;
    let mut reach = f64::MAX;
    for y in y0..y0 + h {
        let xc = a + b * (y as f64 + 0.5);
        let left = (xc - x0 as f64) * cos;
        let right = ((x0 + w) as f64 - xc) * cos;
        reach = reach.min(left.min(right));
    }
    let reach = reach - 1.0;
    if reach < 4.0 {
        return Err(metric_error(
            "slanted edge",
            "the edge is too close to the region's side",
        ));
    }
    let bins = (2.0 * reach / delta).floor() as usize;
    let mut sums = vec![0.0; bins];
    let mut counts = vec![0u32; bins];
    for y in y0..y0 + h {
        let xc = a + b * (y as f64 + 0.5);
        for x in x0..x0 + w {
            let d = (x as f64 + 0.5 - xc) * cos + reach;
            if d >= 0.0 {
                let bin = (d / delta) as usize;
                if bin < bins {
                    sums[bin] += plane.get(x, y);
                    counts[bin] += 1;
                }
            }
        }
    }
    let empty = counts.iter().filter(|&&c| c == 0).count();
    if empty > bins / 20 || counts[0] == 0 || counts[bins - 1] == 0 {
        return Err(metric_error(
            "slanted edge",
            format!("{empty} of {bins} bins are empty: the angle is too small to oversample"),
        ));
    }
    let mut esf: Vec<f64> = sums
        .iter()
        .zip(&counts)
        .map(|(s, &c)| if c > 0 { s / f64::from(c) } else { f64::NAN })
        .collect();
    for i in 0..bins {
        if esf[i].is_nan() {
            let prev = (0..i).rev().find(|&j| !esf[j].is_nan());
            let next = (i + 1..bins).find(|&j| !esf[j].is_nan());
            if let (Some(p), Some(n)) = (prev, next) {
                let t = (i - p) as f64 / (n - p) as f64;
                esf[i] = esf[p] + (esf[n] - esf[p]) * t;
            }
        }
    }
    // 4. LSF.
    let lsf: Vec<f64> = (0..bins)
        .map(|i| {
            if i == 0 || i + 1 == bins {
                0.0
            } else {
                (esf[i + 1] - esf[i - 1]) / 2.0
            }
        })
        .collect();
    // 5. Hamming window about the centroid.
    let total: f64 = lsf.iter().sum();
    if total.abs() <= f64::EPSILON {
        return Err(metric_error("slanted edge", "the edge has no contrast"));
    }
    let centre = lsf
        .iter()
        .enumerate()
        .map(|(i, v)| i as f64 * v)
        .sum::<f64>()
        / total;
    let half = bins as f64 / 2.0;
    let windowed: Vec<f64> = lsf
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let t = (i as f64 - centre) / half;
            if t.abs() >= 1.0 {
                0.0
            } else {
                v * (0.54 + 0.46 * (PI * t).cos())
            }
        })
        .collect();
    let dc: f64 = windowed.iter().sum();
    let mtf = |f: f64| {
        let (mut re, mut im) = (0.0, 0.0);
        for (i, v) in windowed.iter().enumerate() {
            let phase = -2.0 * PI * f * (i as f64 - centre) * delta;
            re += v * phase.cos();
            im += v * phase.sin();
        }
        // 6. Undo the derivative's and the bins' own transfers.
        (re * re + im * im).sqrt() / dc.abs() / (sinc(2.0 * f * delta) * sinc(f * delta)).abs()
    };
    // 7. The first crossing of 0.5.
    let mut previous = (0.0, 1.0);
    let mut mtf50 = None;
    let mut f = FREQUENCY_STEP;
    while f <= 1.0 {
        let value = mtf(f);
        if value < 0.5 {
            let (f0, v0) = previous;
            mtf50 = Some(f0 + (0.5 - v0) / (value - v0) * (f - f0));
            break;
        }
        previous = (f, value);
        f += FREQUENCY_STEP;
    }
    let mtf50 =
        mtf50.ok_or_else(|| metric_error("slanted edge", "MTF stays above 0.5 to 1 c/px"))?;
    Ok(EdgeMtf {
        angle_deg: b.atan().to_degrees(),
        mtf50,
        mtf_at: [0.125, 0.25, 0.5].map(|f| (f, mtf(f))),
        rows,
        bins,
    })
}

/// The MTF50 of an ideal area-sampled edge at `angle_deg` from vertical,
/// averaged over `box_width` pixels horizontally: the first root of
/// |sinc(f·w·cos θ)·sinc(f·sin θ)| = 0.5, by bisection.
pub fn box_edge_mtf50(angle_deg: f64, box_width: f64) -> f64 {
    let (s, c) = angle_deg.to_radians().sin_cos();
    let response = |f: f64| (sinc(f * box_width * c) * sinc(f * s)).abs();
    let (mut lo, mut hi) = (0.0, 1.0 / (box_width * c));
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if response(mid) > 0.5 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::Content;

    /// A slanted edge, area-sampled, then box-averaged over `width` pixels.
    fn edge_plane(width: usize, angle: f64) -> Plane {
        let active = Rect::new(0, 0, 160, 160);
        let content = Content::SlantedEdge {
            angle_deg: angle,
            dark: 100.0,
            bright: 400.0,
        };
        let sharp = Plane::from_fn(160, 160, |x, y| {
            content.rgb(active, 0, x as u32, y as u32, 0)[0]
        })
        .unwrap();
        Plane::from_fn(160, 160, |x, y| {
            let half = (width as i64 - 1) / 2;
            let mut sum = 0.0;
            for j in 0..width as i64 {
                let xx = (x as i64 + j - half).clamp(0, 159) as usize;
                sum += sharp.get(xx, y);
            }
            sum / width as f64
        })
        .unwrap()
    }

    #[test]
    fn box_blurred_edges_give_their_known_mtf50() {
        for width in [1usize, 3] {
            let plane = edge_plane(width, 5.0);
            let got = slanted_edge_mtf(&plane, Rect::new(40, 8, 80, 144)).unwrap();
            let want = box_edge_mtf50(5.0, width as f64);
            assert!((got.angle_deg - 5.0).abs() < 0.05, "{got:?}");
            assert!(
                (got.mtf50 - want).abs() / want < 0.02,
                "w {width}: {} vs {want}",
                got.mtf50
            );
        }
        // The known answers for an unblurred 5° edge: about 0.604 c/px.
        assert!((box_edge_mtf50(5.0, 1.0) - 0.604).abs() < 0.001);
    }

    #[test]
    fn a_noisy_edge_keeps_its_angle_and_mtf50() {
        // σ 10 on a 300 DN step, as a denoised output may carry. The noise
        // makes MTF50 scatter (about ±4 % over 144 rows, ±1.5 % over 1264),
        // without a bias: over four seeds the mean stays within 2 %.
        let content = Content::SlantedEdge {
            angle_deg: 5.0,
            dark: 100.0,
            bright: 400.0,
        };
        let active = Rect::new(0, 0, 160, 1280);
        let want = box_edge_mtf50(5.0, 1.0);
        let mut sum = 0.0;
        for seed in 0..4u64 {
            let key = crate::rng::StreamKey::fixed(seed, crate::rng::Purpose::Noise, 1);
            let mut rng = crate::rng::Rng::stream(key);
            let noise: Vec<f64> = (0..160 * 1280).map(|_| 10.0 * rng.normal()).collect();
            let plane = Plane::from_fn(160, 1280, |x, y| {
                content.rgb(active, 0, x as u32, y as u32, 0)[0] + noise[y * 160 + x]
            })
            .unwrap();
            let got = slanted_edge_mtf(&plane, Rect::new(16, 8, 128, 1264)).unwrap();
            assert!((got.angle_deg - 5.0).abs() < 0.01, "{got:?}");
            assert!(
                (got.mtf50 - want).abs() / want < 0.04,
                "{} vs {want}",
                got.mtf50
            );
            sum += got.mtf50;
        }
        assert!(
            (sum / 4.0 - want).abs() / want < 0.02,
            "{} vs {want}",
            sum / 4.0
        );
    }

    #[test]
    fn flat_regions_have_no_edge() {
        let flat = Plane::from_fn(64, 64, |_, _| 7.0).unwrap();
        assert!(slanted_edge_mtf(&flat, Rect::new(0, 0, 64, 64)).is_err());
        let vertical = edge_plane(1, 0.0);
        assert!(slanted_edge_mtf(&vertical, Rect::new(40, 8, 80, 144)).is_err());
    }

    #[test]
    fn gradient_energy_of_a_ramp() {
        let ramp = Plane::from_fn(32, 32, |x, _| 2.0 * x as f64).unwrap();
        let e = gradient_energy(&ramp, Rect::new(0, 0, 32, 32), &[1, 2, 4, 8]).unwrap();
        // dx = 2k, dy = 0: energy 2k².
        for (k, v) in e {
            assert!((v - 2.0 * (k * k) as f64).abs() < 1e-9);
        }
        assert!(gradient_energy(&ramp, Rect::new(0, 0, 8, 8), &[8]).is_err());
    }
}
