//! The output domain between S5 and S8: linear camera RGB in opponent form,
//! f32, in signal DN at the 10-bit scale (black at 0, values kept signed,
//! the pedestal gone), at the output size.
//!
//! - Luma `Y = (R + 2G + B)/4` at full output resolution.
//! - Chroma `C1 = (R − B)/2` and `C2 = (2G − R − B)/4` at half resolution
//!   in both axes: cell `(i, j)` holds the mean of its 2x2 pixels' values,
//!   `((c(2i,2j) + c(2i+1,2j)) + (c(2i,2j+1) + c(2i+1,2j+1)))·¼`.
//! - Back to RGB: `G = Y + C2`, `R = (Y − C2) + C1`, `B = (Y − C2) − C1`.
//!
//! S6 and S7 work on these planes because luma carries the detail and the
//! noise test, chroma the colour at a quarter of the cost; S8 turns them back
//! into RGB. Every expression is evaluated in the order written, left to
//! right, so the WGSL port writes the same formula.

/// Opponent planes of one frame.
#[derive(Debug, Clone, PartialEq)]
pub struct OpponentPlanes {
    width: u32,
    height: u32,
    pub(crate) y: Vec<f32>,
    pub(crate) c1: Vec<f32>,
    pub(crate) c2: Vec<f32>,
}

impl OpponentPlanes {
    /// Zeroed planes for an even `width` × `height`.
    pub fn new(width: u32, height: u32) -> OpponentPlanes {
        let n = width as usize * height as usize;
        OpponentPlanes {
            width,
            height,
            y: vec![0.0; n],
            c1: vec![0.0; n / 4],
            c2: vec![0.0; n / 4],
        }
    }

    /// The planes S5's records hold ([`crate::abi::s5`]), decoded: a bench
    /// reads the GPU's S5 output back into the CPU's form.
    pub fn from_s5_records(width: u32, height: u32, records: &[u32]) -> OpponentPlanes {
        use crate::abi::s5::{c_value, y_value, CELL_WORDS};
        let mut p = OpponentPlanes::new(width, height);
        let (w, cw) = (width as usize, width as usize / 2);
        let (cells, _) = records.as_chunks::<{ CELL_WORDS as usize }>();
        for (cell, r) in cells.iter().take(p.c1.len()).enumerate() {
            let (cx, cy) = (cell % cw, cell / cw);
            for (row, &word) in r[..2].iter().enumerate() {
                let o = (2 * cy + row) * w + 2 * cx;
                p.y[o] = y_value(word & 0xffff);
                p.y[o + 1] = y_value(word >> 16);
            }
            p.c1[cell] = c_value(r[2] & 0xffff);
            p.c2[cell] = c_value(r[2] >> 16);
        }
        p
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Luma, row-major, `width` per row.
    pub fn y(&self) -> &[f32] {
        &self.y
    }

    /// `C1`, row-major, `width / 2` per row.
    pub fn c1(&self) -> &[f32] {
        &self.c1
    }

    /// `C2`, row-major, `width / 2` per row.
    pub fn c2(&self) -> &[f32] {
        &self.c2
    }

    /// The three planes, writable.
    pub fn parts_mut(&mut self) -> (&mut [f32], &mut [f32], &mut [f32]) {
        (&mut self.y, &mut self.c1, &mut self.c2)
    }

    /// Splits the planes into row bands (even row ranges, in order).
    pub(crate) fn bands_mut(&mut self, rows: &[std::ops::Range<u32>]) -> Vec<BandPlanes<'_>> {
        let w = self.width as usize;
        let (mut y, mut c1, mut c2) = (&mut self.y[..], &mut self.c1[..], &mut self.c2[..]);
        let mut out = Vec::with_capacity(rows.len());
        for r in rows {
            let n = r.len() * w;
            let (a, rest) = std::mem::take(&mut y).split_at_mut(n);
            y = rest;
            let (b, rest) = std::mem::take(&mut c1).split_at_mut(n / 4);
            c1 = rest;
            let (c, rest) = std::mem::take(&mut c2).split_at_mut(n / 4);
            c2 = rest;
            out.push(BandPlanes {
                rows: r.clone(),
                y: a,
                c1: b,
                c2: c,
            });
        }
        out
    }
}

/// One row band of the planes: rows `rows` of luma, `rows / 2` of chroma.
#[derive(Debug)]
pub(crate) struct BandPlanes<'a> {
    pub rows: std::ops::Range<u32>,
    pub y: &'a mut [f32],
    pub c1: &'a mut [f32],
    pub c2: &'a mut [f32],
}

/// `(Y, C1, C2)` of one pixel.
#[inline]
pub fn to_opponent(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    (
        (r + 2.0 * g + b) * 0.25,
        (r - b) * 0.5,
        (2.0 * g - r - b) * 0.25,
    )
}

/// `(R, G, B)` of one pixel.
#[inline]
pub fn to_rgb(y: f32, c1: f32, c2: f32) -> (f32, f32, f32) {
    let rb = y - c2;
    (rb + c1, y + c2, rb - c1)
}

/// The mean of a 2x2 cell: `((a + b) + (c + d))·¼`, top row first.
#[inline]
pub fn cell_mean(a: f32, b: f32, c: f32, d: f32) -> f32 {
    ((a + b) + (c + d)) * 0.25
}

/// The smallest noise variance any stage divides by, DN² (a sixteenth of a
/// DN of σ): a model with no read noise at black stays finite.
pub const VARIANCE_FLOOR: f32 = 1.0 / 256.0;

/// `σ² = a·max(level, 0) + b`, floored.
#[inline]
pub fn noise_variance((a, b): (f32, f32), level: f32) -> f32 {
    (a * level.max(0.0) + b).max(VARIANCE_FLOOR)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opponent_round_trips() {
        for (r, g, b) in [(1.0, 2.0, 3.0), (-4.0, 0.5, 100.0), (959.0, 959.0, 959.0)] {
            let (y, c1, c2) = to_opponent(r, g, b);
            let (r2, g2, b2) = to_rgb(y, c1, c2);
            assert!((r - r2).abs() < 1e-4 && (g - g2).abs() < 1e-4 && (b - b2).abs() < 1e-4);
        }
        assert_eq!(to_opponent(7.0, 7.0, 7.0), (7.0, 0.0, 0.0));
    }

    #[test]
    fn bands_split_luma_and_chroma_together() {
        let mut p = OpponentPlanes::new(8, 6);
        let bands = p.bands_mut(&[0..4, 4..6]);
        assert_eq!(bands[0].y.len(), 32);
        assert_eq!(bands[0].c1.len(), 8);
        assert_eq!(bands[1].y.len(), 16);
        assert_eq!(bands[1].c2.len(), 4);
    }
}
