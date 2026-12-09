//! Period-2 and period-4 alternation: the residue of the CFA and of the
//! 4-cell motif in an output, per flat 64×64 tile.
//!
//! For each tile, the column means c_j and the row means (N = 64 each) are
//! read as two profiles. Their second differences remove any linear trend:
//! - period 2: d_j = c_(j−1) − 2c_j + c_(j+1); a pure alternation
//!   m + A(−1)^j gives d_j = −4A(−1)^j, so A2 = |mean_j (−1)^j d_j| / 4;
//! - period 4: e_j = c_(j−2) − 2c_j + c_(j+2) is blind to period 2 and gives
//!   −4·c_j for a period-4 cosine, so A4 = (2/M)·|Σ_j (e_j / −4)·e^(−iπj/2)|
//!   over the M = N − 4 values (a multiple of 4, so a quadratic trend
//!   cancels too).
//!
//! A tile's value is the larger of its column and row amplitudes, as a % of
//! the tile mean. A set of tiles gives the median and p95 (the indicator),
//! and the mean with its standard error over tiles (the floor and its SE,
//! when the image is noise only). "≤ floor + 3 SE" compares a median with a
//! floor's mean plus three of its standard errors.

use serde::Serialize;

use super::plane::{mean_sd, quantile, Plane};
use crate::error::{metric_error, SynthError};

/// The tile size.
pub const TILE: usize = 64;

/// One tile's amplitudes, % of its mean.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TileAlternation {
    pub x: usize,
    pub y: usize,
    pub mean: f64,
    pub p2_columns: f64,
    pub p2_rows: f64,
    pub p4_columns: f64,
    pub p4_rows: f64,
}

impl TileAlternation {
    pub fn p2(&self) -> f64 {
        self.p2_columns.max(self.p2_rows)
    }

    pub fn p4(&self) -> f64 {
        self.p4_columns.max(self.p4_rows)
    }
}

/// The period-2 amplitude of a profile.
pub fn period2_amplitude(c: &[f64]) -> f64 {
    let n = c.len();
    if n < 3 {
        return 0.0;
    }
    let sum: f64 = (1..n - 1)
        .map(|j| {
            let d = c[j - 1] - 2.0 * c[j] + c[j + 1];
            if j % 2 == 0 {
                d
            } else {
                -d
            }
        })
        .sum();
    (sum / (n - 2) as f64).abs() / 4.0
}

/// The period-4 amplitude of a profile.
pub fn period4_amplitude(c: &[f64]) -> f64 {
    let n = c.len();
    if n < 5 {
        return 0.0;
    }
    let (mut re, mut im) = (0.0, 0.0);
    for j in 2..n - 2 {
        let v = (c[j - 2] - 2.0 * c[j] + c[j + 2]) / -4.0;
        // e^(−iπj/2) cycles through 1, −i, −1, i.
        match j % 4 {
            0 => re += v,
            1 => im -= v,
            2 => re -= v,
            _ => im += v,
        }
    }
    2.0 / (n - 4) as f64 * (re * re + im * im).sqrt()
}

/// The amplitudes of the tile at (x, y).
pub fn tile_alternation(plane: &Plane, x: usize, y: usize) -> Result<TileAlternation, SynthError> {
    if x + TILE > plane.width() || y + TILE > plane.height() {
        return Err(metric_error(
            "alternation",
            format!("tile ({x}, {y}) is outside"),
        ));
    }
    let mut columns = [0.0; TILE];
    let mut rows = [0.0; TILE];
    for (j, row_mean) in rows.iter_mut().enumerate() {
        let row = &plane.row(y + j)[x..x + TILE];
        for (i, &v) in row.iter().enumerate() {
            columns[i] += v;
            *row_mean += v;
        }
    }
    let n = TILE as f64;
    columns.iter_mut().for_each(|c| *c /= n);
    rows.iter_mut().for_each(|r| *r /= n);
    let mean = columns.iter().sum::<f64>() / n;
    if mean.abs() <= f64::EPSILON {
        return Err(metric_error(
            "alternation",
            format!("tile ({x}, {y}) has a zero mean"),
        ));
    }
    let pct = |a: f64| 100.0 * a / mean.abs();
    Ok(TileAlternation {
        x,
        y,
        mean,
        p2_columns: pct(period2_amplitude(&columns)),
        p2_rows: pct(period2_amplitude(&rows)),
        p4_columns: pct(period4_amplitude(&columns)),
        p4_rows: pct(period4_amplitude(&rows)),
    })
}

/// Every whole tile of a plane, by its top-left corner.
pub fn grid_tiles(plane: &Plane) -> Vec<(usize, usize)> {
    (0..plane.height() / TILE)
        .flat_map(|j| (0..plane.width() / TILE).map(move |i| (i * TILE, j * TILE)))
        .collect()
}

/// The tiles whose truth varies by at most `tolerance` × its mean (flat).
pub fn flat_tiles(truth: &Plane, tolerance: f64) -> Vec<(usize, usize)> {
    grid_tiles(truth)
        .into_iter()
        .filter(|&(x, y)| {
            let (mut lo, mut hi, mut sum) = (f64::MAX, f64::MIN, 0.0);
            for j in y..y + TILE {
                for &v in &truth.row(j)[x..x + TILE] {
                    lo = lo.min(v);
                    hi = hi.max(v);
                    sum += v;
                }
            }
            let mean = sum / (TILE * TILE) as f64;
            mean > 0.0 && hi - lo <= tolerance * mean
        })
        .collect()
}

/// The indicator over a set of tiles.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AlternationSummary {
    pub tiles: usize,
    pub p2_median: f64,
    pub p2_p95: f64,
    pub p2_mean: f64,
    pub p2_se: f64,
    pub p4_median: f64,
    pub p4_p95: f64,
    pub p4_mean: f64,
    pub p4_se: f64,
}

/// Summarises `tiles` of `plane`; refused on fewer than two tiles.
pub fn alternation(
    plane: &Plane,
    tiles: &[(usize, usize)],
) -> Result<AlternationSummary, SynthError> {
    if tiles.len() < 2 {
        return Err(metric_error(
            "alternation",
            format!("{} flat tiles", tiles.len()),
        ));
    }
    let measured = tiles
        .iter()
        .map(|&(x, y)| tile_alternation(plane, x, y))
        .collect::<Result<Vec<_>, _>>()?;
    let p2: Vec<f64> = measured.iter().map(TileAlternation::p2).collect();
    let p4: Vec<f64> = measured.iter().map(TileAlternation::p4).collect();
    let (p2_mean, p2_sd) = mean_sd(&p2)?;
    let (p4_mean, p4_sd) = mean_sd(&p4)?;
    let root_n = (tiles.len() as f64).sqrt();
    Ok(AlternationSummary {
        tiles: tiles.len(),
        p2_median: quantile(&p2, 0.5)?,
        p2_p95: quantile(&p2, 0.95)?,
        p2_mean,
        p2_se: p2_sd / root_n,
        p4_median: quantile(&p4, 0.5)?,
        p4_p95: quantile(&p4, 0.95)?,
        p4_mean,
        p4_se: p4_sd / root_n,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn injected_alternations_are_recovered() {
        // 0.8 % at period 2 on columns, 1.5 % at period 4 on rows, on a
        // linear and quadratic background.
        let plane = Plane::from_fn(128, 128, |x, y| {
            let base = 200.0 + 0.3 * x as f64 + 0.002 * (y as f64).powi(2);
            let p2 = if x % 2 == 0 { 1.0 } else { -1.0 };
            let p4 = (std::f64::consts::FRAC_PI_2 * y as f64 + 0.4).cos();
            base + 200.0 * (0.008 * p2 + 0.015 * p4)
        })
        .unwrap();
        let tile = tile_alternation(&plane, 64, 0).unwrap();
        let rel = |v: f64| v * tile.mean / 200.0;
        assert!((rel(tile.p2_columns) - 0.8).abs() < 0.01, "{tile:?}");
        assert!((rel(tile.p4_rows) - 1.5).abs() < 0.03, "{tile:?}");
        assert!(tile.p2_rows < 0.02 && tile.p4_columns < 0.02, "{tile:?}");
    }

    #[test]
    fn the_floor_of_white_noise_matches_its_expectation() {
        // Column means of 64 samples of σ = 1: σ_c = 1/8; A2 is then
        // |N(0, σ_c² / 62)| on average σ_c·√(2/π)/√62 (and the max of two).
        let mut rng = Rng::from_seed(5);
        let data: Vec<f64> = (0..640 * 640).map(|_| 100.0 + rng.normal()).collect();
        let plane = Plane::new(640, 640, data).unwrap();
        let summary = alternation(&plane, &grid_tiles(&plane)).unwrap();
        let one = 100.0 * (1.0 / 8.0) * (2.0 / std::f64::consts::PI).sqrt() / 62f64.sqrt() / 100.0;
        assert!(
            summary.p2_mean > one && summary.p2_mean < 2.0 * one,
            "{summary:?} {one}"
        );
        assert!(alternation(&plane, &[(0, 0)]).is_err());
        assert!(tile_alternation(&plane, 600, 0).is_err());
    }

    #[test]
    fn flat_tiles_skip_structure() {
        let truth = Plane::from_fn(128, 64, |x, _| if x < 64 { 100.0 } else { x as f64 }).unwrap();
        assert_eq!(flat_tiles(&truth, 0.01), vec![(0, 0)]);
    }
}
