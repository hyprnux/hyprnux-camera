//! The statistics of one frame, as the 3A reads them: the contract with the
//! image processing. It is the S4 slot of the ISP (design §3, Statistics)
//! in plain fields, so the daemon fills it by copying the slot's words:
//!
//! - every value is sensor-referred, before the gain grid, in 1/16 of a
//!   10-bit DN above black (the slot's `p`);
//! - `window` is the read area in absolute mode pixels, centred on the
//!   sensor: what is shown, so metering weights zones by where they sit in
//!   it;
//! - zones split the window's quads `zones_x` × `zones_y` ways, quad `q` of
//!   `Q` in zone `⌊q·Z/Q⌋` on each axis; zones and the histogram take the
//!   quads of every second pair of quad rows, the row profile and the
//!   counters take every quad;
//! - the histogram counts `max(R, (Gr + Gb) / 2, B)` in 10-bit DN, 4 DN per
//!   bin;
//! - a row-profile entry is ΣGr + ΣGb over one quad row (two sensor lines).
//!
//! Fixed size, so a buffer made at stream start is refilled each frame.

use thiserror::Error;

use crate::units::Rect;

/// The most zones on each axis (the ISP planner's bound).
pub const MAX_ZONES_X: u32 = 32;
pub const MAX_ZONES_Y: u32 = 24;
pub const MAX_ZONES: usize = (MAX_ZONES_X * MAX_ZONES_Y) as usize;
/// Histogram bins, 4 DN each over the 10-bit range.
pub const HISTOGRAM_BINS: usize = 256;
/// The most quad rows of a window (the ISP planner's bound: 2176 lines).
pub const MAX_ROW_PAIRS: u32 = 1088;
/// Statistic units per 10-bit DN.
pub const UNITS_PER_DN: i64 = 16;

/// The statistics channels, in slot order.
pub const R: usize = 0;
pub const GR: usize = 1;
pub const GB: usize = 2;
pub const B: usize = 3;

/// One zone.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Zone {
    /// ΣR, ΣGr, ΣGb, ΣB over the zone's valid quads (exact; two's
    /// complement, as the slot stores them).
    pub sums: [i32; 4],
    /// Quads summed.
    pub valid: u32,
    /// Quads with a clipped sample.
    pub clipped: u32,
    /// The largest sample.
    pub max: u32,
}

impl Zone {
    /// The mean of one channel, in 10-bit DN above black.
    pub fn mean_dn(&self, channel: usize) -> f64 {
        if self.valid == 0 {
            return 0.0;
        }
        f64::from(self.sums[channel & 3]) / (self.valid as f64 * UNITS_PER_DN as f64)
    }
}

/// A window and zone grid the statistics cannot have.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ShapeError {
    #[error("{x}x{y} zones: 1..={MAX_ZONES_X} by 1..={MAX_ZONES_Y}, at most one per quad")]
    Zones { x: u32, y: u32 },
    #[error("{0} quad rows: at most {MAX_ROW_PAIRS}")]
    Rows(u32),
}

/// The statistics of one frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrameStats {
    window: Rect,
    zones_x: u32,
    zones_y: u32,
    /// Row-major, the first `zones_x · zones_y` in use.
    pub zones: [Zone; MAX_ZONES],
    pub histogram: [u32; HISTOGRAM_BINS],
    /// The first `window.h / 2` in use.
    pub rows: [i32; MAX_ROW_PAIRS as usize],
    /// Quads in the window.
    pub quads: u32,
    /// Quads with no corrupt sample.
    pub valid_quads: u32,
    /// Clipped samples per channel ([`R`], [`GR`], [`GB`], [`B`]).
    pub clipped: [u32; 4],
}

impl FrameStats {
    /// Empty statistics over `window` cut in `zones_x` × `zones_y` zones.
    pub fn new(window: Rect, zones_x: u32, zones_y: u32) -> Result<FrameStats, ShapeError> {
        // A Rect has an even origin and an even, nonzero size: whole quads.
        let (qx, qy) = (window.w() / 2, window.h() / 2);
        if !(1..=MAX_ZONES_X.min(qx)).contains(&zones_x)
            || !(1..=MAX_ZONES_Y.min(qy)).contains(&zones_y)
        {
            return Err(ShapeError::Zones {
                x: zones_x,
                y: zones_y,
            });
        }
        if qy > MAX_ROW_PAIRS {
            return Err(ShapeError::Rows(qy));
        }
        Ok(FrameStats {
            window,
            zones_x,
            zones_y,
            zones: [Zone::default(); MAX_ZONES],
            histogram: [0; HISTOGRAM_BINS],
            rows: [0; MAX_ROW_PAIRS as usize],
            quads: 0,
            valid_quads: 0,
            clipped: [0; 4],
        })
    }

    pub const fn window(&self) -> Rect {
        self.window
    }

    pub const fn zones_x(&self) -> u32 {
        self.zones_x
    }

    pub const fn zones_y(&self) -> u32 {
        self.zones_y
    }

    /// The zones in use, row-major.
    pub fn zones(&self) -> &[Zone] {
        &self.zones[..(self.zones_x * self.zones_y) as usize]
    }

    /// The row profile in use, top to bottom.
    pub fn rows(&self) -> &[i32] {
        &self.rows[..(self.window.h() / 2) as usize]
    }

    /// The quads of zone column `zx` (or row, with the other axis's
    /// numbers): [first, end).
    pub const fn zone_span(quads: u32, zones: u32, z: u32) -> (u32, u32) {
        (
            (z * quads).div_ceil(zones),
            ((z + 1) * quads).div_ceil(zones),
        )
    }

    /// Zone `i`'s area in absolute mode pixels, for weighting by position.
    pub fn zone_rect(&self, i: usize) -> Rect {
        let (zx, zy) = (i as u32 % self.zones_x, i as u32 / self.zones_x);
        let (x0, x1) = Self::zone_span(self.window.w() / 2, self.zones_x, zx);
        let (y0, y1) = Self::zone_span(self.window.h() / 2, self.zones_y, zy);
        Rect::new(
            self.window.x() + 2 * x0,
            self.window.y() + 2 * y0,
            2 * (x1 - x0),
            2 * (y1 - y0),
        )
        .unwrap_or(self.window)
    }

    /// Clears every count, keeping the shape.
    pub fn clear(&mut self) {
        self.zones = [Zone::default(); MAX_ZONES];
        self.histogram = [0; HISTOGRAM_BINS];
        self.rows = [0; MAX_ROW_PAIRS as usize];
        self.quads = 0;
        self.valid_quads = 0;
        self.clipped = [0; 4];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(x: u32, y: u32, w: u32, h: u32) -> Rect {
        Rect::new(x, y, w, h).unwrap_or_else(|e| panic!("{e}"))
    }

    #[test]
    fn zones_tile_the_window_as_the_isp_assigns_quads() {
        let s = FrameStats::new(rect(2, 0, 3852, 2176), 16, 12).unwrap_or_else(|e| panic!("{e}"));
        // Quad q is in zone floor(q·Z/Q): zone z starts at ceil(z·Q/Z).
        for z in 0..16 {
            let (a, b) = FrameStats::zone_span(1926, 16, z);
            for q in a..b {
                assert_eq!(q * 16 / 1926, z);
            }
        }
        let area: u64 = (0..s.zones().len())
            .map(|i| {
                let r = s.zone_rect(i);
                u64::from(r.w()) * u64::from(r.h())
            })
            .sum();
        assert_eq!(area, 3852 * 2176);
        assert_eq!(s.rows().len(), 1088);
    }

    #[test]
    fn impossible_shapes_are_refused() {
        assert!(FrameStats::new(rect(0, 0, 3852, 2176), 33, 12).is_err());
        assert!(FrameStats::new(rect(0, 0, 3852, 2176), 16, 0).is_err());
        assert!(FrameStats::new(rect(0, 0, 3852, 2180), 16, 12).is_err());
    }
}
