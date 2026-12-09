//! S8: from the filtered opponent planes to output codes, packed straight
//! into the output buffer; run per row band right after that band's S7, so
//! S7's result never leaves the cache.
//!
//! Per pixel, each step in this order (expressions left to right):
//!
//! 1. Chroma back to full resolution, bilinear: pixel `x` of cell `i` takes
//!    `¾·C(i) + ¼·C(i ∓ 1)` (the neighbour on its side, clamped), along x
//!    then y: `¾·(¾·C₀₀ + ¼·C₁₀) + ¼·(¾·C₀₁ + ¼·C₁₁)`.
//! 2. Opponent to RGB (see [`super::opponent`]).
//! 3. White balance, digital and residual gain, and the white point in one
//!    multiplier per channel: `R·g_R` (G's white balance is the mean of Gr's
//!    and Gb's), so 1.0 is white.
//! 4. Clip-aware highlights, before the CCM: with `f` the clipped fraction
//!    from S5, `t = min(1, k_h·f)`, `L = (R + 2G + B)/4` and each channel
//!    `c + t·(L − c)`, so a partly clipped colour fades to its luminance
//!    instead of turning the hue of the unclipped channels.
//! 5. CCM: `((m₀·R + m₁·G) + m₂·B) + m₃` per row; a pixel with a result
//!    above 1 counts in `ClippedOutputs`.
//! 6. Negatives clamped to 0 (only here, after every linear step).
//! 7. Vibrance, skipped at 0 (the frame's `vibrance` word, `v`): with
//!    `ℓ = (0.2126·R + 0.7152·G) + 0.0722·B` and `w = min/max` of the three
//!    (0 when all are 0), each channel `max(c + (c − ℓ)·(v·w), 0)`: a grey
//!    (`w` = 1, `c = ℓ`) stays, a dull colour moves most, a primary
//!    (`w` = 0) not at all.
//! 8. Tone + OETF: `u = min(c·(1 − q), 1)·1023`, `i = min(⌊u⌋, 1022)`,
//!    `lut[i] + (lut[i+1] − lut[i])·(u − i)`, `q` the curve's squeeze (0
//!    but under the strong shoulder's headroom, [`crate::tone`]).
//! 9. Codes: `((k₀·R′ + k₁·G′) + k₂·B′) + k₃` per row of the stream's code
//!    matrix (Y′CbCr with the declared matrix and range, or R, G, B for
//!    BGRA), in f32.
//! 10. Chroma subsampling of the Cb and Cr codes: left siting `(c(2i−1) +
//!     2·c(2i) + c(2i+1))·¼` across (left edge clamped) then `(h₀ + h₁)·½`
//!     down the row pair; centre siting the 2x2 box `((a + b) + (c + d))·¼`;
//!     YUY2 across only.
//! 11. Each code `⌊v + ½⌋` clamped to `0..=code_max`, then packed: NV12 (Y,
//!     then Cb Cr pairs), I420 (Y, Cb, Cr planes), BGRA (B, G, R, 255), YUY2
//!     (Y0 Cb Y1 Cr), P010 (`code << 6` in little-endian u16, Y then Cb Cr
//!     pairs). Row padding is not written.
//!
//! The luma S8 takes is S7's after its unsharp step (skipped at sharpness
//! 0, [`super::spatial`]).
//!
//! P010 stays in f32 throughout; nothing on its path is f16.

use std::num::NonZeroUsize;
use std::ops::Range;

use super::jobs::{bands, run_jobs, StageError};
use super::opponent::{to_rgb, OpponentPlanes};
use super::spatial::SpatialInput;
use crate::output::{OutputFormat, OutputLayout};
use crate::params::StageParams;
use crate::stream::{ChromaSiting, StreamTables};

/// Output rows per S7 + S8 job.
const BAND_ROWS: u32 = 16;

/// What S7 and S8 read.
#[derive(Debug, Clone, Copy)]
pub struct OutputInput<'a> {
    /// S6's output.
    pub planes: &'a OpponentPlanes,
    /// S6's ages, one per 2x2 cell.
    pub ages: &'a [u8],
    /// S5's clipped fraction per output pixel.
    pub clip: &'a [f32],
    pub tables: &'a StreamTables,
    pub stage: &'a StageParams,
}

/// The tone + OETF lookup of a linear value already clamped at 0.
#[cfg(test)]
#[inline]
fn tone(lut: &[f32], c: f32) -> f32 {
    crate::tone::lookup(lut, c)
}

/// The vibrance step of a clamped linear RGB, `v` the frame's amount (not
/// 0): each channel `c + (c − ℓ)·v·w`, ℓ the Rec. 709 luminance and
/// `w = min/max` (1 on a grey, 0 on a primary), clamped at 0 again.
#[inline]
fn vibrance(rgb: &mut [f32; 3], v: f32) {
    let l = (0.2126 * rgb[0] + 0.7152 * rgb[1]) + 0.0722 * rgb[2];
    let hi = rgb[0].max(rgb[1]).max(rgb[2]);
    let lo = rgb[0].min(rgb[1]).min(rgb[2]);
    let w = if hi > 0.0 { lo / hi } else { 0.0 };
    let k = v * w;
    for c in rgb.iter_mut() {
        *c = (*c + (*c - l) * k).max(0.0);
    }
}

/// `⌊v + ½⌋` clamped to `0..=max`.
#[inline]
fn round_code(v: f32, max: f32) -> f32 {
    (v + 0.5).floor().clamp(0.0, max)
}

/// The rows of each output plane a band of output rows covers.
fn plane_rows(layout: &OutputLayout, plane: usize, rows: &Range<u32>) -> Range<u32> {
    let full = layout.planes()[plane].rows == layout.height();
    if full {
        rows.clone()
    } else {
        rows.start / 2..rows.end / 2
    }
}

/// Cuts the buffer into per-band, per-plane row slices.
fn split_output<'a>(
    buf: &'a mut [u8],
    layout: &OutputLayout,
    rows: &[Range<u32>],
) -> Result<Vec<Vec<&'a mut [u8]>>, StageError> {
    if (buf.len() as u64) < layout.size() {
        return Err(StageError::OutputBuffer {
            got: buf.len(),
            want: layout.size(),
        });
    }
    let mut bands: Vec<Vec<&mut [u8]>> = rows.iter().map(|_| Vec::new()).collect();
    let mut rest = buf;
    let mut consumed = 0usize;
    for (pi, p) in layout.planes().iter().enumerate() {
        let (_, tail) = std::mem::take(&mut rest).split_at_mut(p.offset as usize - consumed);
        let (mut plane, tail) = tail.split_at_mut(p.size() as usize);
        rest = tail;
        consumed = p.end() as usize;
        for (band, r) in bands.iter_mut().zip(rows) {
            let pr = plane_rows(layout, pi, r);
            let (head, t) = plane.split_at_mut(pr.len() * p.stride as usize);
            plane = t;
            band.push(head);
        }
    }
    Ok(bands)
}

/// One band's S8 state.
struct Band<'a> {
    input: &'a OutputInput<'a>,
    spatial: SpatialInput<'a>,
    w: usize,
    cw: usize,
    ch: usize,
}

impl Band<'_> {
    /// The CCM'd, clamped, toned RGB of a pixel, and whether the CCM went
    /// above 1.
    #[inline]
    fn pixel(&self, y: f32, c1: f32, c2: f32, clip: f32) -> ([f32; 3], bool) {
        let s = self.input.stage;
        let (r, g, b) = to_rgb(y, c1, c2);
        let mut rgb = [
            r * s.channel_gain[0],
            g * s.channel_gain[1],
            b * s.channel_gain[2],
        ];
        let t = (s.highlight_k * clip).min(1.0);
        if t > 0.0 {
            let l = (rgb[0] + 2.0 * rgb[1] + rgb[2]) * 0.25;
            for c in &mut rgb {
                *c += t * (l - *c);
            }
        }
        let m = &s.ccm;
        let mut lin = [0.0f32; 3];
        let mut clipped = false;
        for (o, row) in lin.iter_mut().zip(m) {
            let v = row[0] * rgb[0] + row[1] * rgb[1] + row[2] * rgb[2] + row[3];
            clipped |= v > 1.0;
            *o = v.max(0.0);
        }
        if s.vibrance != 0.0 {
            vibrance(&mut lin, s.vibrance);
        }
        let lut = &self.input.tables.lut;
        let out = lin.map(|c| crate::tone::lookup_squeezed(lut, s.tone_squeeze, c));
        (out, clipped)
    }

    /// S7 then S8 over output rows `rows`, packed into `planes`; returns
    /// the pixels the CCM clipped.
    fn run(&self, rows: Range<u32>, planes: &mut [&mut [u8]]) -> u32 {
        let (w, cw, ch) = (self.w, self.cw, self.ch);
        let (y0, y1) = (rows.start as usize, rows.end as usize);
        let mut luma = vec![0.0f32; (y1 - y0) * w];
        self.spatial.luma_rows(y0..y1, &mut luma);
        if self.input.stage.sharpness > 0.0 {
            self.spatial.sharpen_rows(y0..y1, &mut luma);
        }
        // Chroma rows with the one-row halo the upsampling reads.
        let cr = (y0 / 2).saturating_sub(1)..(y1 / 2 + 1).min(ch);
        let mut c1 = vec![0.0f32; cr.len() * cw];
        let mut c2 = vec![0.0f32; cr.len() * cw];
        self.spatial.chroma_rows(cr.clone(), &mut c1, &mut c2);
        let s = self.input.stage;
        let codes = &s.codes;
        let max = s.code_max;
        let clip = self.input.clip;
        let up = |plane: &[f32], x: usize, y: usize| {
            let (cx, cy) = (x / 2, y / 2);
            let nx = if x.is_multiple_of(2) {
                cx.saturating_sub(1)
            } else {
                (cx + 1).min(cw - 1)
            };
            let ny = if y.is_multiple_of(2) {
                cy.saturating_sub(1)
            } else {
                (cy + 1).min(ch - 1)
            };
            let at = |i: usize, j: usize| plane[(j - cr.start) * cw + i];
            0.75 * (0.75 * at(cx, cy) + 0.25 * at(nx, cy))
                + 0.25 * (0.75 * at(cx, ny) + 0.25 * at(nx, ny))
        };
        let mut clipped = 0u32;
        // Per row of the pair: the three code rows of every pixel.
        let mut code_rows = [vec![[0.0f32; 3]; w], vec![[0.0f32; 3]; w]];
        let mut y = y0;
        while y < y1 {
            for (k, row) in code_rows.iter_mut().enumerate() {
                let yy = y + k;
                for (x, slot) in row.iter_mut().enumerate() {
                    let l = luma[(yy - y0) * w + x];
                    let (rgb, c) = self.pixel(l, up(&c1, x, yy), up(&c2, x, yy), clip[yy * w + x]);
                    clipped += u32::from(c);
                    for (o, k) in slot.iter_mut().zip(codes) {
                        *o = k[0] * rgb[0] + k[1] * rgb[1] + k[2] * rgb[2] + k[3];
                    }
                }
            }
            self.pack(planes, y - y0, &code_rows, max);
            y += 2;
        }
        clipped
    }

    /// Writes rows `j`, `j + 1` of the band (one pair) into the planes.
    fn pack(&self, planes: &mut [&mut [u8]], j: usize, rows: &[Vec<[f32; 3]>; 2], max: f32) {
        let s = self.input.stage;
        let layout = &self.input.tables.output;
        let lp = layout.planes();
        let w = self.w;
        let left = s.colorimetry.siting == ChromaSiting::Left;
        // Horizontal chroma at cell i of a row, component k (1 Cb, 2 Cr).
        let across = |row: &[[f32; 3]], i: usize, k: usize| {
            if left {
                let l = row[(2 * i).saturating_sub(1)][k];
                (l + 2.0 * row[2 * i][k] + row[2 * i + 1][k]) * 0.25
            } else {
                (row[2 * i][k] + row[2 * i + 1][k]) * 0.5
            }
        };
        let cell = |i: usize, k: usize| {
            if left {
                (across(&rows[0], i, k) + across(&rows[1], i, k)) * 0.5
            } else {
                let (a, b) = (&rows[0], &rows[1]);
                ((a[2 * i][k] + a[2 * i + 1][k]) + (b[2 * i][k] + b[2 * i + 1][k])) * 0.25
            }
        };
        let u8code = |v: f32| round_code(v, max) as u8;
        let u16le = |v: f32| ((round_code(v, max) as u16) << 6).to_le_bytes();
        match s.format {
            OutputFormat::Nv12 | OutputFormat::I420 => {
                for (k, row) in rows.iter().enumerate() {
                    let at = (j + k) * lp[0].stride as usize;
                    for (b, px) in planes[0][at..at + w].iter_mut().zip(row) {
                        *b = u8code(px[0]);
                    }
                }
                let cj = j / 2;
                if s.format == OutputFormat::Nv12 {
                    let at = cj * lp[1].stride as usize;
                    for (i, pair) in planes[1][at..at + w]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        pair[0] = u8code(cell(i, 1));
                        pair[1] = u8code(cell(i, 2));
                    }
                } else {
                    for k in 1..3 {
                        let at = cj * lp[k].stride as usize;
                        for (i, b) in planes[k][at..at + w / 2].iter_mut().enumerate() {
                            *b = u8code(cell(i, k));
                        }
                    }
                }
            }
            OutputFormat::P010 => {
                for (k, row) in rows.iter().enumerate() {
                    let at = (j + k) * lp[0].stride as usize;
                    for (b, px) in planes[0][at..at + 2 * w]
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(row)
                    {
                        b.copy_from_slice(&u16le(px[0]));
                    }
                }
                let at = (j / 2) * lp[1].stride as usize;
                for (i, quad) in planes[1][at..at + 2 * w]
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .enumerate()
                {
                    quad[..2].copy_from_slice(&u16le(cell(i, 1)));
                    quad[2..].copy_from_slice(&u16le(cell(i, 2)));
                }
            }
            OutputFormat::Bgra => {
                for (k, row) in rows.iter().enumerate() {
                    let at = (j + k) * lp[0].stride as usize;
                    for (b, px) in planes[0][at..at + 4 * w]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(row)
                    {
                        b[0] = u8code(px[2]);
                        b[1] = u8code(px[1]);
                        b[2] = u8code(px[0]);
                        b[3] = 255;
                    }
                }
            }
            OutputFormat::Yuy2 => {
                for (k, row) in rows.iter().enumerate() {
                    let at = (j + k) * lp[0].stride as usize;
                    for (i, b) in planes[0][at..at + 2 * w]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .enumerate()
                    {
                        b[0] = u8code(row[2 * i][0]);
                        b[1] = u8code(across(row, i, 1));
                        b[2] = u8code(row[2 * i + 1][0]);
                        b[3] = u8code(across(row, i, 2));
                    }
                }
            }
        }
    }
}

/// Runs S7 and S8 over the whole frame into `out` (at least the layout's
/// size); returns the pixels the CCM clipped (`ClippedOutputs`).
pub fn run_s7_s8(
    input: &OutputInput<'_>,
    threads: NonZeroUsize,
    out: &mut [u8],
) -> Result<u32, StageError> {
    let p = input.planes;
    let layout = &input.tables.output;
    let want = (layout.width(), layout.height());
    if (p.width(), p.height()) != want {
        return Err(StageError::Shape {
            what: "S7 input",
            got: (p.width(), p.height()),
            want,
        });
    }
    let n = want.0 as usize * want.1 as usize;
    if input.clip.len() != n || input.ages.len() != n / 4 {
        return Err(StageError::Shape {
            what: "clip and age planes",
            got: (input.clip.len() as u32, input.ages.len() as u32),
            want: (n as u32, n as u32 / 4),
        });
    }
    let rows = bands(want.1, BAND_ROWS);
    let split = split_output(out, layout, &rows)?;
    let band = Band {
        input,
        spatial: SpatialInput {
            planes: p,
            ages: input.ages,
            stage: input.stage,
            luma_weights: &input.tables.luma_weights,
            chroma_weights: &input.tables.chroma_weights,
        },
        w: want.0 as usize,
        cw: want.0 as usize / 2,
        ch: want.1 as usize / 2,
    };
    let total = std::sync::atomic::AtomicU32::new(0);
    let jobs: Vec<_> = rows.into_iter().zip(split).collect();
    run_jobs(threads, jobs, |(r, mut planes)| {
        let c = band.run(r, &mut planes);
        total.fetch_add(c, std::sync::atomic::Ordering::Relaxed);
    })?;
    Ok(total.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stream::LUT_ENTRIES;

    #[test]
    fn the_lut_interpolates_and_saturates() {
        let lut: Vec<f32> = (0..LUT_ENTRIES).map(|i| i as f32 / 1023.0).collect();
        assert_eq!(tone(&lut, 0.0), 0.0);
        assert!((tone(&lut, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(tone(&lut, 1.0), 1.0);
        assert_eq!(tone(&lut, 7.0), 1.0);
    }

    #[test]
    fn vibrance_keeps_greys_and_primaries_and_moves_dull_colours() {
        for v in [-1.0f32, 0.5, 2.0] {
            let mut grey = [0.4f32; 3];
            vibrance(&mut grey, v);
            for c in grey {
                assert!((c - 0.4).abs() < 1e-6, "{v}: {grey:?}");
            }
            let mut primary = [0.8f32, 0.0, 0.0];
            vibrance(&mut primary, v);
            assert_eq!(primary, [0.8, 0.0, 0.0]);
        }
        let spread = |c: [f32; 3]| c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2]);
        let (dull, vivid) = ([0.5f32, 0.45, 0.4], [0.8f32, 0.2, 0.1]);
        let (mut d, mut v) = (dull, vivid);
        vibrance(&mut d, 0.5);
        vibrance(&mut v, 0.5);
        let gain = |a: [f32; 3], b: [f32; 3]| spread(b) / spread(a);
        assert!(gain(dull, d) > gain(vivid, v), "{d:?} {v:?}");
        assert!(gain(vivid, v) >= 1.0);
        let mut off = dull;
        vibrance(&mut off, -1.0);
        assert!(spread(off) < spread(dull));
    }

    #[test]
    fn codes_round_half_up_and_clamp() {
        assert_eq!(round_code(127.5, 255.0), 128.0);
        assert_eq!(round_code(-3.0, 255.0), 0.0);
        assert_eq!(round_code(1100.0, 1023.0), 1023.0);
    }
}
