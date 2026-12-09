//! Centring: where each mark of the marks scene lands in an output, against
//! where the read area says it must land.
//!
//! A mark's position is the background-subtracted centroid of a square
//! window around its expected output position: the background is the median
//! of the window's border, weights are the values above it, and the window is
//! re-centred once on the first centroid so a large offset does not truncate
//! the mark. The offset is centroid − expected, in output pixels (pixel i
//! spans [i, i + 1)). A mark fails when its window leaves the plane or holds
//! no signal above the background.

use serde::Serialize;

use super::plane::{quantile, Plane};
use super::window::ReadArea;
use crate::error::{metric_error, SynthError};

/// One mark's result.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct MarkResult {
    pub expected: (f64, f64),
    pub found: Option<(f64, f64)>,
}

impl MarkResult {
    pub fn offset(&self) -> Option<(f64, f64)> {
        self.found
            .map(|(x, y)| (x - self.expected.0, y - self.expected.1))
    }
}

/// All marks of an output.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CentringReport {
    pub marks: Vec<MarkResult>,
    pub failed: usize,
    /// The largest |dx| or |dy| over found marks, output pixels.
    pub max_offset: f64,
    pub mean_offset: (f64, f64),
}

/// The background-subtracted centroid in the window of half-size `radius`
/// around `centre`.
pub fn mark_centroid(
    plane: &Plane,
    centre: (f64, f64),
    radius: f64,
) -> Result<(f64, f64), SynthError> {
    let lo_x = (centre.0 - radius).floor();
    let lo_y = (centre.1 - radius).floor();
    let hi_x = (centre.0 + radius).ceil();
    let hi_y = (centre.1 + radius).ceil();
    if lo_x < 0.0 || lo_y < 0.0 || hi_x > plane.width() as f64 || hi_y > plane.height() as f64 {
        return Err(metric_error(
            "centring",
            format!("window at {centre:?} leaves the plane"),
        ));
    }
    let (x0, y0, x1, y1) = (lo_x as usize, lo_y as usize, hi_x as usize, hi_y as usize);
    let mut border = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            if x == x0 || y == y0 || x + 1 == x1 || y + 1 == y1 {
                border.push(plane.get(x, y));
            }
        }
    }
    let background = quantile(&border, 0.5)?;
    let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
    for y in y0..y1 {
        for x in x0..x1 {
            let w = (plane.get(x, y) - background).max(0.0);
            sw += w;
            sx += w * (x as f64 + 0.5);
            sy += w * (y as f64 + 0.5);
        }
    }
    if sw <= 0.0 {
        return Err(metric_error("centring", format!("no mark at {centre:?}")));
    }
    Ok((sx / sw, sy / sw))
}

/// Finds every mark (`sensor_centres` in continuous sensor coordinates)
/// in an output read through `area`; `radius` is in output pixels. Refused
/// when no mark is given.
pub fn centring(
    plane: &Plane,
    area: &ReadArea,
    sensor_centres: &[(f64, f64)],
    radius: f64,
) -> Result<CentringReport, SynthError> {
    if sensor_centres.is_empty() {
        return Err(metric_error("centring", "no mark"));
    }
    let marks: Vec<MarkResult> = sensor_centres
        .iter()
        .map(|&c| {
            let expected = area.to_output(c);
            let found = mark_centroid(plane, expected, radius)
                .and_then(|first| mark_centroid(plane, first, radius))
                .ok();
            MarkResult { expected, found }
        })
        .collect();
    let offsets: Vec<(f64, f64)> = marks.iter().filter_map(MarkResult::offset).collect();
    let n = offsets.len().max(1) as f64;
    Ok(CentringReport {
        failed: marks.len() - offsets.len(),
        max_offset: offsets
            .iter()
            .map(|(dx, dy)| dx.abs().max(dy.abs()))
            .fold(0.0, f64::max),
        mean_offset: (
            offsets.iter().map(|o| o.0).sum::<f64>() / n,
            offsets.iter().map(|o| o.1).sum::<f64>() / n,
        ),
        marks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::window::Rational;
    use crate::scene::erf;

    /// A Gaussian of σ at `centre`, pixel-area integrated, on a background.
    fn gaussian(width: usize, height: usize, centre: (f64, f64), sigma: f64) -> Plane {
        let s = sigma * std::f64::consts::SQRT_2;
        let axis = |p: f64, c: f64| 0.5 * (erf((p + 1.0 - c) / s) - erf((p - c) / s));
        Plane::from_fn(width, height, |x, y| {
            20.0 + 1000.0 * axis(x as f64, centre.0) * axis(y as f64, centre.1)
        })
        .unwrap()
    }

    #[test]
    fn a_known_shift_is_recovered() {
        let plane = gaussian(64, 64, (31.37, 30.81), 2.2);
        let (x, y) = mark_centroid(&plane, (32.0, 32.0), 10.0).unwrap();
        assert!(
            (x - 31.37).abs() < 0.01 && (y - 30.81).abs() < 0.01,
            "{x} {y}"
        );
        // Through a read area: sensor (100.5, 80.25) at origin (8, 8) and
        // step 2 lands on (46.25, 36.125).
        let area = ReadArea::new((96, 80), (8, 8), Rational::int(2)).unwrap();
        let plane = gaussian(96, 80, (46.25, 36.125), 5.0);
        let report = centring(&plane, &area, &[(100.5, 80.25)], 16.0).unwrap();
        assert_eq!(report.failed, 0);
        assert!(report.max_offset < 0.01, "{report:?}");
    }

    #[test]
    fn marks_off_the_plane_fail() {
        let plane = gaussian(32, 32, (16.0, 16.0), 2.0);
        assert!(mark_centroid(&plane, (2.0, 16.0), 6.0).is_err());
        let flat = Plane::from_fn(32, 32, |_, _| 5.0).unwrap();
        assert!(mark_centroid(&flat, (16.0, 16.0), 6.0).is_err());
        let area = ReadArea::new((32, 32), (0, 0), Rational::int(1)).unwrap();
        assert!(centring(&plane, &area, &[], 4.0).is_err());
    }
}
