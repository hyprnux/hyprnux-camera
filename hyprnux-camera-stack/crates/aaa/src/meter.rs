//! Metering (design §4, "Metering" and "Highlights"): what a frame's
//! statistics say about its exposure.
//!
//! - Mid-tones: the log-average of the zones' green mean, each zone
//!   weighted by its share inside the area shown times a Gaussian of
//!   σ = 0.35 of that area's diagonal around its centre. Green, because
//!   white balance scales red and blue to it: a grey's green is its level.
//! - Highlights: the 99th percentile of the max-channel histogram, and the
//!   share of quads with a clipped sample in the worst channel.
//!
//! The weights are computed when the statistics' shape first shows up, in
//! a fixed array; a frame allocates nothing.

use hyprnux_camera_stack_sensor::stats::{FrameStats, GB, GR, MAX_ZONES};
use hyprnux_camera_stack_sensor::units::Rect;

/// The centre weighting's σ, a share of the shown area's diagonal.
pub const SIGMA: f64 = 0.35;
/// The percentile the highlights are read at.
pub const PERCENTILE: f64 = 0.99;
/// A zone darker than this (DN above black) counts as this, so the log
/// stays finite.
const FLOOR_DN: f64 = 0.5;
/// Histogram bin width, DN.
const BIN_DN: f64 = 4.0;

/// One frame's reading, in 10-bit DN above black, sensor-referred.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reading {
    /// The mid-tones: the weighted log-average of the zones' green.
    pub mean: f64,
    /// The 99th percentile of the brightest channel.
    pub p99: f64,
    /// The share of quads with a clipped sample, worst channel.
    pub clipped: f64,
}

/// The metering of one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Metering {
    shown: Option<Rect>,
    /// The statistics shape the weights were computed for.
    shape: Option<(Rect, u32, u32)>,
    weights: [f64; MAX_ZONES],
}

impl Metering {
    /// Metering weighted on `shown` (absolute mode pixels); `None`: the
    /// statistics window, which is the read area.
    pub fn new(shown: Option<Rect>) -> Metering {
        Metering {
            shown,
            shape: None,
            weights: [0.0; MAX_ZONES],
        }
    }

    /// The reading of `stats`; `None` for an empty slot (no valid quad, or
    /// no weighted zone with one): the AE holds.
    pub fn read(&mut self, stats: &FrameStats) -> Option<Reading> {
        if stats.valid_quads == 0 {
            return None;
        }
        let shape = (stats.window(), stats.zones_x(), stats.zones_y());
        if self.shape != Some(shape) {
            self.weigh(stats);
            self.shape = Some(shape);
        }
        let (mut sum, mut total) = (0.0, 0.0);
        for (zone, &w) in stats.zones().iter().zip(&self.weights) {
            if zone.valid > 0 && w > 0.0 {
                let green = 0.5 * (zone.mean_dn(GR) + zone.mean_dn(GB));
                sum += w * green.max(FLOOR_DN).log2();
                total += w;
            }
        }
        if total <= 0.0 {
            return None;
        }
        let clipped = stats.clipped.iter().copied().max().unwrap_or(0);
        Some(Reading {
            mean: (sum / total).exp2(),
            p99: percentile(&stats.histogram, PERCENTILE),
            clipped: f64::from(clipped) / f64::from(stats.quads.max(1)),
        })
    }

    fn weigh(&mut self, stats: &FrameStats) {
        let shown = self.shown.unwrap_or(stats.window());
        let (sx, sy) = (f64::from(shown.x()), f64::from(shown.y()));
        let (sw, sh) = (f64::from(shown.w()), f64::from(shown.h()));
        let (cx, cy) = (sx + sw / 2.0, sy + sh / 2.0);
        let sigma = SIGMA * sw.hypot(sh);
        self.weights = [0.0; MAX_ZONES];
        for (i, w) in self
            .weights
            .iter_mut()
            .take(stats.zones().len())
            .enumerate()
        {
            let r = stats.zone_rect(i);
            let (x0, y0) = (f64::from(r.x()), f64::from(r.y()));
            let (x1, y1) = (x0 + f64::from(r.w()), y0 + f64::from(r.h()));
            let inside_w = (x1.min(sx + sw) - x0.max(sx)).max(0.0);
            let inside_h = (y1.min(sy + sh) - y0.max(sy)).max(0.0);
            let share = inside_w * inside_h / ((x1 - x0) * (y1 - y0));
            let (dx, dy) = ((x0 + x1) / 2.0 - cx, (y0 + y1) / 2.0 - cy);
            *w = share * (-(dx * dx + dy * dy) / (2.0 * sigma * sigma)).exp();
        }
    }
}

/// The value under which `share` of the histogram's counts lie, in DN,
/// linear inside its bin.
fn percentile(histogram: &[u32], share: f64) -> f64 {
    let count: u64 = histogram.iter().map(|&n| u64::from(n)).sum();
    let want = share * count as f64;
    let mut below = 0.0;
    for (bin, &n) in histogram.iter().enumerate() {
        let n = f64::from(n);
        if n > 0.0 && below + n >= want {
            return BIN_DN * (bin as f64 + (want - below) / n);
        }
        below += n;
    }
    0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::stats::Zone;
    use hyprnux_camera_stack_sensor::units::Rect;

    fn rect(x: u32, y: u32, w: u32, h: u32) -> Rect {
        Rect::new(x, y, w, h).unwrap_or_else(|e| panic!("{e}"))
    }

    /// 16 × 12 zones over the OV08X40 area, every zone at `green` DN but
    /// zone `bright` at `bright_dn`.
    fn stats(green: f64, bright: usize, bright_dn: f64) -> FrameStats {
        let mut s =
            FrameStats::new(rect(2, 0, 3852, 2176), 16, 12).unwrap_or_else(|e| panic!("{e}"));
        let n = 1000;
        for (i, z) in s.zones.iter_mut().take(192).enumerate() {
            let g = if i == bright { bright_dn } else { green };
            let units = (g * 16.0 * f64::from(n)) as i32;
            *z = Zone {
                sums: [units / 2, units, units, units / 2],
                valid: n,
                clipped: 0,
                max: 0,
            };
        }
        s.histogram[40] = 990;
        s.histogram[200] = 10;
        s.quads = 192 * n;
        s.valid_quads = s.quads;
        s.clipped = [0, 96 * n / 100, 0, 0];
        s
    }

    #[test]
    fn the_mean_is_a_weighted_log_average_of_green() {
        let mut m = Metering::new(None);
        let r = m
            .read(&stats(100.0, 0, 100.0))
            .unwrap_or_else(|| panic!("reading"));
        assert!((r.mean - 100.0).abs() < 1e-9);
        // A log-average: one zone at 4x moves it by its weight's share of 2 EV.
        let centre = 6 * 16 + 8;
        let corner = 0;
        let c = m
            .read(&stats(100.0, centre, 400.0))
            .unwrap_or_else(|| panic!("reading"));
        let k = m
            .read(&stats(100.0, corner, 400.0))
            .unwrap_or_else(|| panic!("reading"));
        assert!(c.mean > k.mean && k.mean > 100.0, "{} {}", c.mean, k.mean);
        let share = (c.mean / 100.0).log2() / 2.0;
        // About 1/136: the Gaussian over the area sums to about 136 zones.
        assert!(share > 0.006 && share < 0.009, "centre zone weight {share}");
        // p99 inside bin 40 ([160, 164) DN); clipped share of the worst channel.
        assert!((r.p99 - 164.0).abs() < 1e-9, "{}", r.p99);
        assert!((r.clipped - 0.005).abs() < 1e-12, "{}", r.clipped);
    }

    #[test]
    fn zones_outside_the_shown_area_weigh_nothing() {
        // Shown: the left half.
        let mut m = Metering::new(Some(rect(2, 0, 1926, 2176)));
        let right = 6 * 16 + 12;
        let r = m
            .read(&stats(100.0, right, 1000.0))
            .unwrap_or_else(|| panic!("reading"));
        assert!((r.mean - 100.0).abs() < 1e-9);
        let left = 6 * 16 + 3;
        let l = m
            .read(&stats(100.0, left, 1000.0))
            .unwrap_or_else(|| panic!("reading"));
        assert!(l.mean > 102.0, "{}", l.mean);
    }

    #[test]
    fn an_empty_slot_reads_nothing() {
        let mut m = Metering::new(None);
        let mut s = stats(100.0, 0, 100.0);
        s.valid_quads = 0;
        assert_eq!(m.read(&s), None);
    }
}
