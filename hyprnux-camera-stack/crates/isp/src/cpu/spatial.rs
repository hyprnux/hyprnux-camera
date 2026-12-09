//! S7: the spatial filter, after S6, scaled to the noise S6 left.
//!
//! - **Luma**: a 5x5 bilateral. Tap `(dx, dy)` weighs
//!   `w_s(dx, dy)·w_r(u)`, `w_s = exp(−(dx² + dy²)/(2σ_s²))` (the stream's
//!   table), `u = (Y_q − Y_p)²/(2σ_r²)` and the range kernel
//!   `w_r(u) = max(0, 1 − u/8)⁸`, a polynomial of the shape of `exp(−u)`
//!   (within 0.04 of it, exactly 0 from `u = 8`) that runs the same on
//!   every device. The range σ is
//!   `σ_r = k·σ_Y(level)/√(age + 1)`: the output-domain luma model at the
//!   level of the 5x5 box mean (not the pixel itself, whose own noise would
//!   then bias the mean), divided by what S6's average already removed.
//!   Where `σ_r` falls below `off_sigma` (a quarter of an output code) the
//!   pixel is left as it is.
//! - **Chroma**: a 5x5 joint bilateral at half resolution, the same weights
//!   for `C1` and `C2`, guided by the luma's 2x2 cell means (whose noise is
//!   `σ_Y/2`), with the chroma spatial table.
//!
//! - **Sharpness**: after the luma bilateral, an unsharp step on S7's luma
//!   against the 3x3 binomial of S6's, cored by the noise S6 left
//!   ([`SpatialInput::sharpen_rows`]); the frame's `sharpness` word, 0
//!   skipping it.
//!
//! Taps are taken row by row from `(−2, −2)`, the sums in that order; edges
//! are clamped. The work loops run tap-outer, pixel-inner, so they
//! vectorise.

use std::num::NonZeroUsize;
use std::ops::Range;

use super::jobs::{bands, run_jobs, StageError};
use super::opponent::{cell_mean, noise_variance, OpponentPlanes};
use super::temporal::age_weight;
use crate::params::StageParams;
use crate::stream::SPATIAL_TAPS;

/// Output rows per S7 job.
const BAND_ROWS: u32 = 16;

/// `max(0, 1 − u/8)⁸`.
#[inline]
fn range_weight(u: f32) -> f32 {
    let t = (1.0 - u * 0.125).max(0.0);
    let t2 = t * t;
    let t4 = t2 * t2;
    t4 * t4
}

/// What S7 reads.
#[derive(Debug, Clone, Copy)]
pub struct SpatialInput<'a> {
    /// S6's output.
    pub planes: &'a OpponentPlanes,
    /// S6's ages, one per 2x2 cell.
    pub ages: &'a [u8],
    pub stage: &'a StageParams,
    pub luma_weights: &'a [f32; SPATIAL_TAPS],
    pub chroma_weights: &'a [f32; SPATIAL_TAPS],
}

/// Row `y` (clamped) of a `w`-wide plane, padded by 2 columns of its edge
/// values on each side.
fn padded_row(plane: &[f32], w: usize, y: i64, rows: usize, out: &mut Vec<f32>) {
    let at = y.clamp(0, rows as i64 - 1) as usize * w;
    let row = &plane[at..at + w];
    out.clear();
    out.extend_from_slice(&[row[0], row[0]]);
    out.extend_from_slice(row);
    out.extend_from_slice(&[row[w - 1], row[w - 1]]);
}

impl SpatialInput<'_> {
    /// Luma rows `rows` into `out` (`rows.len()` × width).
    pub(crate) fn luma_rows(&self, rows: Range<usize>, out: &mut [f32]) {
        let p = self.planes;
        let (w, h) = (p.width() as usize, p.height() as usize);
        let cw = w / 2;
        let s = self.stage;
        let k2 = s.spatial.range_k * s.spatial.range_k;
        let off2 = s.off_sigma * s.off_sigma;
        let mut padded: [Vec<f32>; 5] = std::array::from_fn(|_| Vec::with_capacity(w + 4));
        let mut level = vec![0.0f32; w];
        let mut inv2s = vec![0.0f32; w];
        let mut active = vec![false; w];
        let mut num = vec![0.0f32; w];
        let mut den = vec![0.0f32; w];
        for (j, y) in rows.enumerate() {
            let centre = &p.y[y * w..(y + 1) * w];
            let dst = &mut out[j * w..(j + 1) * w];
            if !s.spatial.luma {
                dst.copy_from_slice(centre);
                continue;
            }
            for (dy, row) in padded.iter_mut().enumerate() {
                padded_row(&p.y, w, y as i64 + dy as i64 - 2, h, row);
            }
            level.fill(0.0);
            for row in &padded {
                for dx in 0..5 {
                    for (l, &v) in level.iter_mut().zip(&row[dx..dx + w]) {
                        *l += v;
                    }
                }
            }
            let mut any = false;
            for (i, ((l, inv), on)) in level
                .iter()
                .zip(inv2s.iter_mut())
                .zip(active.iter_mut())
                .enumerate()
            {
                let var = noise_variance(s.noise.luma, l * (1.0 / 25.0));
                let s2 = k2 * var * age_weight(self.ages[(y / 2) * cw + i / 2]);
                *on = s2 >= off2;
                *inv = 0.5 / s2;
                any |= *on;
            }
            if !any {
                dst.copy_from_slice(centre);
                continue;
            }
            num.fill(0.0);
            den.fill(0.0);
            for (t, &ws) in self.luma_weights.iter().enumerate() {
                let (dy, dx) = (t / 5, t % 5);
                let src = &padded[dy][dx..dx + w];
                for ((((n, d), &v), &c), &inv) in num
                    .iter_mut()
                    .zip(den.iter_mut())
                    .zip(src)
                    .zip(centre)
                    .zip(&inv2s)
                {
                    let diff = v - c;
                    let wv = ws * range_weight(diff * diff * inv);
                    *n += wv * v;
                    *d += wv;
                }
            }
            for i in 0..w {
                dst[i] = if active[i] {
                    num[i] / den[i]
                } else {
                    centre[i]
                };
            }
        }
    }

    /// The unsharp step on luma rows `rows` of S7's result (`out`,
    /// `rows.len()` × width), at the frame's sharpness `a` (the caller skips
    /// it at 0): per pixel `b`, the 3x3 binomial `(1 2 1; 2 4 2; 1 2 1)/16`
    /// of S6's luma around it (edges clamped), each row
    /// `(l + 2·c) + r` then `((top + 2·mid) + bottom)/16`; `d = L − b`,
    /// `t² = σ_Y²(b)·w(age)` (the noise S6 left) and
    /// `L + a·(d·d²/(d² + t²))`: a detail well above the noise gets `a·d`,
    /// one under it next to nothing.
    pub(crate) fn sharpen_rows(&self, rows: Range<usize>, out: &mut [f32]) {
        let p = self.planes;
        let (w, h) = (p.width() as usize, p.height() as usize);
        let cw = w / 2;
        let s = self.stage;
        let a = s.sharpness;
        let at = |x: i64, y: i64| {
            p.y[y.clamp(0, h as i64 - 1) as usize * w + x.clamp(0, w as i64 - 1) as usize]
        };
        for (j, y) in rows.enumerate() {
            let yi = y as i64;
            for (x, l) in out[j * w..(j + 1) * w].iter_mut().enumerate() {
                let xi = x as i64;
                let row = |yy: i64| (at(xi - 1, yy) + 2.0 * at(xi, yy)) + at(xi + 1, yy);
                let b = ((row(yi - 1) + 2.0 * row(yi)) + row(yi + 1)) * 0.0625;
                let d = *l - b;
                let d2 = d * d;
                let t2 =
                    noise_variance(s.noise.luma, b) * age_weight(self.ages[(y / 2) * cw + x / 2]);
                *l += a * (d * d2 / (d2 + t2));
            }
        }
    }

    /// Chroma rows `rows` (half resolution) into `c1`, `c2`.
    pub(crate) fn chroma_rows(&self, rows: Range<usize>, c1: &mut [f32], c2: &mut [f32]) {
        let p = self.planes;
        let (w, h) = (p.width() as usize, p.height() as usize);
        let (cw, ch) = (w / 2, h / 2);
        let s = self.stage;
        let k2 = s.spatial.range_k * s.spatial.range_k;
        let off2 = s.off_sigma * s.off_sigma;
        let guide_row = |cy: i64, out: &mut Vec<f32>| {
            let cy = cy.clamp(0, ch as i64 - 1) as usize;
            let (a, b) = (&p.y[2 * cy * w..][..w], &p.y[(2 * cy + 1) * w..][..w]);
            let g: Vec<f32> = (0..cw)
                .map(|i| cell_mean(a[2 * i], a[2 * i + 1], b[2 * i], b[2 * i + 1]))
                .collect();
            padded_row(&g, cw, 0, 1, out);
        };
        let mut guide: [Vec<f32>; 5] = std::array::from_fn(|_| Vec::with_capacity(cw + 4));
        let mut pc1: [Vec<f32>; 5] = std::array::from_fn(|_| Vec::with_capacity(cw + 4));
        let mut pc2: [Vec<f32>; 5] = std::array::from_fn(|_| Vec::with_capacity(cw + 4));
        let mut level = vec![0.0f32; cw];
        let mut inv2s = vec![0.0f32; cw];
        let mut active = vec![false; cw];
        let (mut n1, mut n2, mut den) = (vec![0.0f32; cw], vec![0.0f32; cw], vec![0.0f32; cw]);
        for (j, cy) in rows.enumerate() {
            let (o1, o2) = (&mut c1[j * cw..(j + 1) * cw], &mut c2[j * cw..(j + 1) * cw]);
            let (src1, src2) = (&p.c1[cy * cw..][..cw], &p.c2[cy * cw..][..cw]);
            if !s.spatial.chroma {
                o1.copy_from_slice(src1);
                o2.copy_from_slice(src2);
                continue;
            }
            for dy in 0..5 {
                let yy = cy as i64 + dy as i64 - 2;
                guide_row(yy, &mut guide[dy]);
                padded_row(&p.c1, cw, yy, ch, &mut pc1[dy]);
                padded_row(&p.c2, cw, yy, ch, &mut pc2[dy]);
            }
            level.fill(0.0);
            for row in &guide {
                for dx in 0..5 {
                    for (l, &v) in level.iter_mut().zip(&row[dx..dx + cw]) {
                        *l += v;
                    }
                }
            }
            let mut any = false;
            for (i, ((l, inv), on)) in level
                .iter()
                .zip(inv2s.iter_mut())
                .zip(active.iter_mut())
                .enumerate()
            {
                let var = noise_variance(s.noise.luma, l * (1.0 / 25.0)) * 0.25;
                let s2 = k2 * var * age_weight(self.ages[cy * cw + i]);
                *on = s2 >= off2;
                *inv = 0.5 / s2;
                any |= *on;
            }
            if !any {
                o1.copy_from_slice(src1);
                o2.copy_from_slice(src2);
                continue;
            }
            let gc = &guide[2][2..2 + cw];
            n1.fill(0.0);
            n2.fill(0.0);
            den.fill(0.0);
            for (t, &ws) in self.chroma_weights.iter().enumerate() {
                let (dy, dx) = (t / 5, t % 5);
                let g = &guide[dy][dx..dx + cw];
                let (a, b) = (&pc1[dy][dx..dx + cw], &pc2[dy][dx..dx + cw]);
                for (i, ((&gq, &gp), &inv)) in g.iter().zip(gc).zip(&inv2s).enumerate() {
                    let diff = gq - gp;
                    let wv = ws * range_weight(diff * diff * inv);
                    n1[i] += wv * a[i];
                    n2[i] += wv * b[i];
                    den[i] += wv;
                }
            }
            for i in 0..cw {
                if active[i] {
                    o1[i] = n1[i] / den[i];
                    o2[i] = n2[i] / den[i];
                } else {
                    o1[i] = src1[i];
                    o2[i] = src2[i];
                }
            }
        }
    }
}

/// Runs S7 alone over whole planes into `out`.
pub fn run_s7(
    input: &SpatialInput<'_>,
    threads: NonZeroUsize,
    out: &mut OpponentPlanes,
) -> Result<(), StageError> {
    let p = input.planes;
    let want = (p.width(), p.height());
    if (out.width(), out.height()) != want {
        return Err(StageError::Shape {
            what: "S7 output",
            got: (out.width(), out.height()),
            want,
        });
    }
    if input.ages.len() != p.c1().len() {
        return Err(StageError::Shape {
            what: "age plane",
            got: (input.ages.len() as u32, 1),
            want: (p.c1().len() as u32, 1),
        });
    }
    let rows = bands(p.height(), BAND_ROWS);
    run_jobs(threads, out.bands_mut(&rows), |b| {
        let r = b.rows.start as usize..b.rows.end as usize;
        input.luma_rows(r.clone(), b.y);
        input.chroma_rows(r.start / 2..r.end / 2, b.c1, b.c2);
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_range_kernel_follows_exp() {
        assert_eq!(range_weight(0.0), 1.0);
        let mut last = 1.0;
        for u in [0.25f32, 0.5, 1.0, 2.0, 4.0] {
            let w = range_weight(u);
            assert!((w - (-u).exp()).abs() < 0.04, "{u}");
            assert!(w < last);
            last = w;
        }
        assert_eq!(range_weight(9.0), 0.0);
    }
}
