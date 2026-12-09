//! The sensor-domain plane: what S1-S3 hand to S5, and what the GPU's
//! sensor domain is compared against bit for bit.
//!
//! One u16 per sample in 12.4 fixed point (1/16 of a 10-bit DN) carrying the
//! +64 DN pedestal (1024), so values below black are kept, and one u8 of
//! flags. The plane covers the plan's sensor rectangle, row-major, in
//! absolute mode coordinates.

use serde::Serialize;

use crate::layout::Rect;

/// The per-sample flags (defined in [`crate::abi`], with the WGSL's).
pub use crate::abi::plane_flag as flag;

/// The sensor-domain output over a rectangle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SensorPlane {
    rect: Rect,
    values: Vec<u16>,
    flags: Vec<u8>,
}

/// One differing sample: where, and the (value, flags) on each side.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SampleMismatch {
    pub at: (u32, u32),
    pub left: (u16, u8),
    pub right: (u16, u8),
}

/// The verdict of comparing two planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PlaneComparison {
    pub samples: u64,
    pub value_mismatches: u64,
    pub flag_mismatches: u64,
    /// The first mismatching sample.
    pub first: Option<SampleMismatch>,
    pub same_rect: bool,
}

impl PlaneComparison {
    /// Bit-exact over a non-empty plane.
    pub fn passes(&self) -> bool {
        self.same_rect
            && self.samples > 0
            && self.value_mismatches == 0
            && self.flag_mismatches == 0
    }
}

impl SensorPlane {
    /// A zeroed plane over `rect`.
    pub fn new(rect: Rect) -> SensorPlane {
        let n = rect.area() as usize;
        SensorPlane {
            rect,
            values: vec![0; n],
            flags: vec![0; n],
        }
    }

    pub fn rect(&self) -> Rect {
        self.rect
    }

    pub fn values(&self) -> &[u16] {
        &self.values
    }

    pub fn flags(&self) -> &[u8] {
        &self.flags
    }

    /// The plane as S5 stores and reads it: one half per sample
    /// (crate::abi::plane_half), in plane order.
    pub fn s5_halves(&self) -> Vec<u16> {
        self.values
            .iter()
            .zip(&self.flags)
            .map(|(&v, &f)| crate::abi::plane_half::of(v, f))
            .collect()
    }

    /// Both buffers, mutably, for the band workers.
    pub fn parts_mut(&mut self) -> (&mut [u16], &mut [u8]) {
        (&mut self.values, &mut self.flags)
    }

    fn index(&self, x: u32, y: u32) -> Option<usize> {
        let r = self.rect;
        if x < r.x || y < r.y || x >= r.right() || y >= r.bottom() {
            return None;
        }
        Some(((y - r.y) * r.width + (x - r.x)) as usize)
    }

    /// The value and flags at absolute `(x, y)`.
    pub fn at(&self, x: u32, y: u32) -> Option<(u16, u8)> {
        let i = self.index(x, y)?;
        Some((*self.values.get(i)?, *self.flags.get(i)?))
    }

    /// Compares every sample and flag.
    pub fn compare(&self, other: &SensorPlane) -> PlaneComparison {
        let mut c = PlaneComparison {
            samples: 0,
            value_mismatches: 0,
            flag_mismatches: 0,
            first: None,
            same_rect: self.rect == other.rect,
        };
        if !c.same_rect {
            return c;
        }
        let w = self.rect.width.max(1) as usize;
        let pairs = self
            .values
            .iter()
            .zip(&self.flags)
            .zip(other.values.iter().zip(&other.flags));
        for (i, ((&va, &fa), (&vb, &fb))) in pairs.enumerate() {
            c.samples += 1;
            let value_differs = va != vb;
            let flags_differ = fa != fb;
            c.value_mismatches += u64::from(value_differs);
            c.flag_mismatches += u64::from(flags_differ);
            if (value_differs || flags_differ) && c.first.is_none() {
                let at = (self.rect.x + (i % w) as u32, self.rect.y + (i / w) as u32);
                c.first = Some(SampleMismatch {
                    at,
                    left: (va, fa),
                    right: (vb, fb),
                });
            }
        }
        c
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn comparison_finds_the_first_mismatch_and_refuses_empty() {
        let rect = Rect {
            x: 10,
            y: 20,
            width: 4,
            height: 3,
        };
        let a = SensorPlane::new(rect);
        let mut b = a.clone();
        assert!(a.compare(&b).passes());
        b.parts_mut().0[6] = 5;
        b.parts_mut().1[11] = flag::HOT;
        let c = a.compare(&b);
        assert!(!c.passes());
        assert_eq!((c.value_mismatches, c.flag_mismatches), (1, 1));
        let first = SampleMismatch {
            at: (12, 21),
            left: (0, 0),
            right: (5, 0),
        };
        assert_eq!(c.first, Some(first));
        assert_eq!(b.at(12, 21), Some((5, 0)));
        assert_eq!(b.at(14, 21), None);
        let empty = SensorPlane::new(Rect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        });
        assert!(!empty.compare(&empty.clone()).passes());
    }
}
