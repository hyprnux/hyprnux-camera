//! The floor's CPU reference: the same integer path as the kernels, written
//! from the definitions (one sample at a time from the packed bytes, each
//! reduction by its CFA sites), not from the kernels' register layout. The
//! kernels must match it bit for bit.

use crate::abi::{self, Reduce, BLOCK_H, BLOCK_W, C_OFFSET, C_SHIFT, Y_OFFSET, Y_SHIFT};
use crate::ladder::DefectMap;
use crate::quad_gain::{apply, tile_of_block, QuadTable};
use crate::setup::{ColourWords, Geometry, RAW_HEIGHT, RAW_STRIDE, RAW_WIDTH};

/// A packed RAW10 frame (CSI-2: four high bytes, then their low bits),
/// its lines `stride` bytes apart, with the static defect map its reads
/// correct, if any, and the quad gain table [`sums`] applies, if any.
pub struct Raw<'a> {
    bytes: &'a [u8],
    stride: usize,
    defects: Option<&'a DefectMap>,
    quad: Option<&'a QuadTable>,
}

impl<'a> Raw<'a> {
    /// A frame of packed lines of [`RAW_STRIDE`] bytes, no padding.
    pub fn new(bytes: &'a [u8]) -> Option<Raw<'a>> {
        Raw::with_stride(bytes, RAW_STRIDE)
    }

    /// A frame of lines `stride` bytes apart: each line's [`RAW_STRIDE`]
    /// packed bytes, then padding, never read. `None` for a pitch under the
    /// packed line or bytes short of `stride` × [`RAW_HEIGHT`].
    pub fn with_stride(bytes: &'a [u8], stride: u32) -> Option<Raw<'a>> {
        let stride = stride as usize;
        (stride >= RAW_STRIDE as usize && bytes.len() >= stride * RAW_HEIGHT as usize).then_some(
            Raw {
                bytes,
                stride,
                defects: None,
                quad: None,
            },
        )
    }

    /// The same frame, [`sums`] taking each sample through the quad gain
    /// stage of its block's tile ([`crate::quad_gain`]); [`Raw::at`] stays
    /// the corrected sample before the gain.
    pub fn with_quad_gain(self, table: &'a QuadTable) -> Raw<'a> {
        Raw {
            quad: Some(table),
            ..self
        }
    }

    /// The same frame, each sample the map marks read as the mean of its
    /// four same-colour neighbours at distance 2 (`(l + r + u + d + 2) >>
    /// 2`, uncorrected; a neighbour outside the frame replaced by the
    /// opposite one).
    pub fn with_defects(self, defects: &'a DefectMap) -> Raw<'a> {
        Raw {
            defects: Some(defects),
            ..self
        }
    }

    fn raw_at(&self, x: u32, y: u32) -> i32 {
        let row = y as usize * self.stride;
        let group = row + 5 * (x as usize / 4);
        let i = x % 4;
        let hi = i32::from(self.bytes[group + i as usize]);
        let lo = i32::from(self.bytes[group + 4]);
        (hi << 2) | ((lo >> (2 * i)) & 3)
    }

    /// Sample (x, y), row reflected into the frame (y in -1..=RAW_HEIGHT).
    pub fn at(&self, x: u32, y: i64) -> i32 {
        debug_assert!(x < RAW_WIDTH);
        let y = reflect(y);
        match self.defects {
            Some(map) if map.is_defect(x, y) => {
                let xl = if x >= 2 { x - 2 } else { x + 2 };
                let xr = if x + 2 < RAW_WIDTH { x + 2 } else { x - 2 };
                let yu = if y >= 2 { y - 2 } else { y + 2 };
                let yd = if y + 2 < RAW_HEIGHT { y + 2 } else { y - 2 };
                let s = self.raw_at(xl, y)
                    + self.raw_at(xr, y)
                    + self.raw_at(x, yu)
                    + self.raw_at(x, yd);
                (s + 2) >> 2
            }
            _ => self.raw_at(x, y),
        }
    }
}

/// Row y reflected into the frame (y in -1..=RAW_HEIGHT).
fn reflect(y: i64) -> u32 {
    let h = i64::from(RAW_HEIGHT);
    let y = if y < 0 {
        -y
    } else if y >= h {
        2 * (h - 1) - y
    } else {
        y
    };
    y as u32
}

/// The samples one output block reads: [`Raw::at`], then the quad gain of
/// the block's tile, by the sample's absolute phase on its reflected row.
struct Gained<'r, 'a> {
    raw: &'r Raw<'a>,
    gains: Option<[i32; 16]>,
}

impl Gained<'_, '_> {
    fn at(&self, x: u32, y: i64) -> i32 {
        let v = self.raw.at(x, y);
        match &self.gains {
            Some(g) => apply(v, g, (x & 3) as usize + 4 * (reflect(y) & 3) as usize),
            None => v,
        }
    }
}

/// The colour of CFA site (x, y): GRBG, 0 R, 1 G, 2 B.
fn colour(x: u32, y: i64) -> usize {
    match (x & 1, y & 1) {
        (1, 0) => 0,
        (0, 1) => 2,
        _ => 1,
    }
}

/// The per-channel sums (R, G, B) of output pixel (ox, oy), each
/// `reduce.sum_scale()` times the channel's mean sample.
pub fn sums(raw: &Raw, geometry: &Geometry, ox: u32, oy: u32) -> [i32; 3] {
    let raw = &Gained {
        raw,
        gains: raw
            .quad
            .map(|t| t.gains(tile_of_block(geometry, ox / BLOCK_W, oy / BLOCK_H))),
    };
    let (x0, y0) = geometry.origin;
    let reduce = geometry.reduce;
    match reduce {
        Reduce::Bilinear => {
            let (x, y) = (x0 + ox, i64::from(y0 + oy));
            let at = |dx: i32, dy: i64| raw.at(x.wrapping_add_signed(dx), y + dy);
            let own = colour(x, y);
            let mut out = [0i32; 3];
            for (c, o) in out.iter_mut().enumerate() {
                *o = if c == own {
                    4 * at(0, 0)
                } else if c == 1 {
                    at(-1, 0) + at(1, 0) + at(0, -1) + at(0, 1)
                } else if own == 1 {
                    // R or B at a green: the pair on the row holding them.
                    if colour(x + 1, y) == c {
                        2 * (at(-1, 0) + at(1, 0))
                    } else {
                        2 * (at(0, -1) + at(0, 1))
                    }
                } else {
                    at(-1, -1) + at(1, -1) + at(-1, 1) + at(1, 1)
                };
            }
            out
        }
        Reduce::Bin2 | Reduce::Cell3 => {
            let (x, y) = if reduce == Reduce::Bin2 {
                (x0 + 2 * ox, y0 + 2 * oy)
            } else {
                (x0 + 3 * ox + (ox & 1), y0 + 3 * oy + (oy & 1))
            };
            let y = i64::from(y);
            [
                4 * raw.at(x + 1, y),
                2 * (raw.at(x, y) + raw.at(x + 1, y + 1)),
                4 * raw.at(x, y + 1),
            ]
        }
        Reduce::Bin2Centred => {
            let (x, y) = (x0 + 2 * ox, i64::from(y0 + 2 * oy));
            let w = |near: bool| if near { 3 } else { 1 };
            let mut r = 0;
            let mut b = 0;
            for (dx, nx) in [(1i32, true), (-1, false)] {
                for (dy, ny) in [(0i64, true), (2, false)] {
                    r += w(nx) * w(ny) * raw.at(x.wrapping_add_signed(dx), y + dy);
                }
            }
            for (dx, nx) in [(0u32, true), (2, false)] {
                for (dy, ny) in [(1i64, true), (-1, false)] {
                    b += w(nx) * w(ny) * raw.at(x + dx, y + dy);
                }
            }
            [r, 8 * (raw.at(x, y) + raw.at(x + 1, y + 1)), b]
        }
        Reduce::Block4 => {
            // The 4x4 block from one sample up and left of the cell: each
            // colour's sites at equal weight (4 R, 8 G, 4 B).
            let (x, y) = (x0 + 2 * ox, i64::from(y0 + 2 * oy));
            let mut sum = [0i32; 3];
            for dy in -1i64..3 {
                for dx in -1i32..3 {
                    let sx = x.wrapping_add_signed(dx);
                    sum[colour(sx, y + dy)] += raw.at(sx, y + dy);
                }
            }
            [2 * sum[0], sum[1], 2 * sum[2]]
        }
        Reduce::Mean3 => {
            let (x, y) = (x0 + 3 * ox, i64::from(y0 + 3 * oy));
            let mut sum = [0i32; 3];
            let mut n = [0i32; 3];
            for dy in 0..3 {
                for dx in 0..3 {
                    let c = colour(x + dx, y + dy);
                    sum[c] += raw.at(x + dx, y + dy);
                    n[c] += 1;
                }
            }
            let s = reduce.sum_scale();
            [0, 1, 2].map(|c| s / n[c] * sum[c])
        }
    }
}

/// Y′ of tone codes `t`.
pub fn luma(rows: &[[i32; 3]; 3], t: [u32; 3]) -> u8 {
    let k = rows[0];
    let v = k[0] * t[0] as i32 + k[1] * t[1] as i32 + k[2] * t[2] as i32 + Y_OFFSET;
    (v >> Y_SHIFT).clamp(0, 255) as u8
}

/// Cb, Cr of a 2x2 cell from the sum of its four tone codes.
pub fn chroma(rows: &[[i32; 3]; 3], s: [u32; 3]) -> (u8, u8) {
    let s = s.map(|v| v as i32);
    let f = |k: [i32; 3]| {
        ((k[0] * s[0] + k[1] * s[1] + k[2] * s[2] + C_OFFSET) >> C_SHIFT).clamp(0, 255) as u8
    };
    (f(rows[1]), f(rows[2]))
}

/// The NV12 output of `raw`, written into `out` (the layout's size; bytes
/// between rows and planes are left as they were).
pub fn reference(
    raw: &Raw,
    geometry: &Geometry,
    colour: &ColourWords,
    lut: &[u32],
    out: &mut [u8],
) {
    encode(geometry, colour, lut, out, |ox, oy| {
        sums(raw, geometry, ox, oy)
    });
}

/// [`reference`] from any per-pixel sums `x_of(ox, oy)`: colour, tone and
/// the NV12 codes.
pub fn encode(
    geometry: &Geometry,
    colour: &ColourWords,
    lut: &[u32],
    out: &mut [u8],
    x_of: impl Fn(u32, u32) -> [i32; 3],
) {
    let (w, h) = geometry.size();
    let planes = geometry.output.planes();
    let (yp, uvp) = (planes[0], planes[1]);
    let tone = |x: [i32; 3]| colour.apply(x).map(|i| lut[i]);
    let rows = abi::ycbcr_rows();
    let mut top = vec![[0u32; 3]; w as usize];
    for cy in 0..h / 2 {
        for half in 0..2 {
            let oy = 2 * cy + half;
            let row = yp.offset as usize + oy as usize * yp.stride as usize;
            for ox in 0..w {
                let t = tone(x_of(ox, oy));
                out[row + ox as usize] = luma(&rows, t);
                if half == 0 {
                    top[ox as usize] = t;
                } else {
                    let a = &mut top[ox as usize];
                    for c in 0..3 {
                        a[c] += t[c];
                    }
                }
            }
        }
        let row = uvp.offset as usize + cy as usize * uvp.stride as usize;
        for cx in 0..w / 2 {
            let (a, b) = (top[2 * cx as usize], top[2 * cx as usize + 1]);
            let (cb, cr) = chroma(&rows, [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
            out[row + 2 * cx as usize] = cb;
            out[row + 2 * cx as usize + 1] = cr;
        }
    }
}

/// Where two NV12 buffers differ, over the planes' written bytes only.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Mismatch {
    pub compared: u64,
    pub differ: u64,
    pub max_diff: u8,
    /// The first differing byte: plane, column (bytes), row.
    pub first: Option<(usize, u32, u32)>,
}

pub fn compare(geometry: &Geometry, left: &[u8], right: &[u8]) -> Mismatch {
    compare_rows(geometry, left, right, 0, geometry.size().1)
}

/// [`compare`] over output rows `first..end` (and their chroma rows).
pub fn compare_rows(
    geometry: &Geometry,
    left: &[u8],
    right: &[u8],
    first: u32,
    end: u32,
) -> Mismatch {
    let mut m = Mismatch::default();
    for (p, plane) in geometry.output.planes().iter().enumerate() {
        let (a, b) = if p == 0 {
            (first, end)
        } else {
            (first / 2, end.div_ceil(2))
        };
        for y in a..b.min(plane.rows) {
            let start = plane.offset as usize + y as usize * plane.stride as usize;
            let range = start..start + plane.row_bytes as usize;
            for (x, (l, r)) in left[range.clone()].iter().zip(&right[range]).enumerate() {
                m.compared += 1;
                if l != r {
                    m.differ += 1;
                    m.max_diff = m.max_diff.max(l.abs_diff(*r));
                    m.first.get_or_insert((p, x as u32, y));
                }
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::setup::tone_lut;

    /// A frame of one value per CFA colour, packed.
    fn flat(r: u16, g: u16, b: u16) -> Vec<u8> {
        let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
        for y in 0..RAW_HEIGHT {
            for gx in 0..RAW_WIDTH / 4 {
                let at = (y * RAW_STRIDE + 5 * gx) as usize;
                let mut lo = 0u8;
                for i in 0..4 {
                    let x = 4 * gx + i;
                    let v = match colour(x, i64::from(y)) {
                        0 => r,
                        1 => g,
                        _ => b,
                    };
                    bytes[at + i as usize] = (v >> 2) as u8;
                    lo |= ((v & 3) as u8) << (2 * i);
                }
                bytes[at + 4] = lo;
            }
        }
        bytes
    }

    #[test]
    fn unpacking_reads_the_ten_bits() {
        let bytes = flat(513, 300, 1023);
        let raw = Raw::new(&bytes).unwrap();
        assert_eq!(raw.at(1, 0), 513);
        assert_eq!(raw.at(0, 0), 300);
        assert_eq!(raw.at(0, 1), 1023);
        assert_eq!(raw.at(3855, 2175), 300);
        assert_eq!(raw.at(1, -1), raw.at(1, 1));
        assert_eq!(raw.at(1, 2176), raw.at(1, 2174));
    }

    #[test]
    fn a_flat_field_gives_each_colour_its_mean_everywhere() {
        let bytes = flat(500, 300, 200);
        let raw = Raw::new(&bytes).unwrap();
        for reduce in Reduce::ALL {
            let g = Geometry::new(reduce).unwrap();
            let s = reduce.sum_scale();
            let (w, h) = g.size();
            for (ox, oy) in [(0, 0), (1, 0), (0, 1), (1, 1), (w - 1, h - 1), (5, 7)] {
                assert_eq!(
                    sums(&raw, &g, ox, oy),
                    [500 * s, 300 * s, 200 * s],
                    "{reduce:?} {ox},{oy}"
                );
            }
        }
    }

    /// A packed frame of `value(x, y)` (10-bit samples).
    fn packed(value: impl Fn(u32, u32) -> u16) -> Vec<u8> {
        let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
        for y in 0..RAW_HEIGHT {
            for gx in 0..RAW_WIDTH / 4 {
                let at = (y * RAW_STRIDE + 5 * gx) as usize;
                let mut lo = 0u8;
                for i in 0..4 {
                    let v = value(4 * gx + i, y);
                    bytes[at + i as usize] = (v >> 2) as u8;
                    lo |= ((v & 3) as u8) << (2 * i);
                }
                bytes[at + 4] = lo;
            }
        }
        bytes
    }

    /// Sample (x, y) of a packed frame set to `v`.
    fn set_sample(bytes: &mut [u8], x: u32, y: u32, v: u16) {
        let at = (y * RAW_STRIDE + 5 * (x / 4)) as usize;
        let shift = 2 * (x % 4);
        bytes[at + (x % 4) as usize] = (v >> 2) as u8;
        bytes[at + 4] = (bytes[at + 4] & !(3u8 << shift)) | (((v & 3) as u8) << shift);
    }

    /// The period-2 amplitude of `v` (an even count): `2·|Σ v_i·(−1)^i| / n`,
    /// the full amplitude of an alternation ±a is 2a.
    fn period2(v: &[f64]) -> f64 {
        let alternating: f64 = v
            .iter()
            .enumerate()
            .map(|(i, x)| if i % 2 == 0 { *x } else { -*x })
            .sum();
        2.0 * alternating.abs() / v.len() as f64
    }

    /// Block4 weighs each colour's sites in its 4x4 block equally and reads
    /// nothing outside the block: one sample raised by 16 moves the sum of
    /// its colour by 16 times the colour's weight (2 for R and B, 1 for G)
    /// when it is in the block (columns and rows -1..=2 from the cell's
    /// first sample), and no sum when it is not.
    #[test]
    fn block4_weighs_its_sites_equally_and_reads_only_its_block() {
        let g = Geometry::new(Reduce::Block4).unwrap();
        let (x0, y0) = g.origin;
        let (ox, oy) = (100u32, 50u32);
        let (cx, cy) = (x0 + 2 * ox, y0 + 2 * oy);
        let mut bytes = flat(500, 300, 200);
        let want = sums(&Raw::new(&bytes).unwrap(), &g, ox, oy);
        assert_eq!(want, [500 * 8, 300 * 8, 200 * 8]);
        for dy in -3i64..5 {
            for dx in -3i32..5 {
                let (sx, sy) = (cx.wrapping_add_signed(dx), i64::from(cy) + dy);
                let old = Raw::new(&bytes).unwrap().at(sx, sy);
                set_sample(&mut bytes, sx, sy as u32, (old + 16) as u16);
                let got = sums(&Raw::new(&bytes).unwrap(), &g, ox, oy);
                set_sample(&mut bytes, sx, sy as u32, old as u16);
                let mut expect = want;
                if (-1..3).contains(&dx) && (-1..3).contains(&dy) {
                    let c = colour(sx, sy);
                    expect[c] += if c == 1 { 16 } else { 32 };
                }
                assert_eq!(got, expect, "sample ({dx}, {dy}) from the cell");
            }
        }
    }

    /// A frame of each colour's level over black (R 250, G 200, B 150), each
    /// site scaled by a gain of period 4 in both axes, `1 + 0.08·(s[x mod
    /// 4] + s[y mod 4])` with `s = [0, 1, 0, -1]`: the shape of the OV08X40's
    /// site pattern, much stronger.
    fn patterned() -> Vec<u8> {
        const S: [i32; 4] = [0, 1, 0, -1];
        packed(|x, y| {
            let level = match colour(x, i64::from(y)) {
                0 => 250,
                1 => 200,
                _ => 150,
            };
            let s = S[(x & 3) as usize] + S[(y & 3) as usize];
            (64 + level + level * 8 * s / 100) as u16
        })
    }

    /// On a flat scene under a per-site gain of period 4, the output of
    /// `Bin2Centred` (weights 9, 3, 3, 1) alternates from one pixel to the
    /// next along both axes, and the output of `Block4` (equal weights, so
    /// every pixel takes the four phases the same) is exactly flat: its
    /// sums, and so its luma codes, are equal everywhere.
    #[test]
    fn block4_cancels_a_pattern_of_period_four_that_bin2_centred_shows() {
        let bytes = patterned();
        let raw = Raw::new(&bytes).unwrap();
        let lut = tone_lut();
        let rows = abi::ycbcr_rows();
        let amplitudes = |reduce: Reduce| {
            let g = Geometry::new(reduce).unwrap();
            let words = ColourWords::bench(reduce).unwrap();
            let y_code = |ox: u32, oy: u32| {
                let t = words.apply(sums(&raw, &g, ox, oy)).map(|i| lut[i]);
                f64::from(luma(&rows, t))
            };
            let along_columns: Vec<f64> = (0..64).map(|i| y_code(100 + i, 60)).collect();
            let along_rows: Vec<f64> = (0..64).map(|i| y_code(100, 60 + i)).collect();
            (period2(&along_columns), period2(&along_rows))
        };
        let (cols, lines) = amplitudes(Reduce::Bin2Centred);
        assert!(
            cols > 0.5 && lines > 0.5,
            "bin2c shows the pattern: {cols} {lines}"
        );
        assert_eq!(amplitudes(Reduce::Block4), (0.0, 0.0));
    }

    /// `bytes` (packed lines of [`RAW_STRIDE`]) on lines `stride` bytes
    /// apart, the padding `fill`.
    fn padded(bytes: &[u8], stride: u32, fill: u8) -> Vec<u8> {
        let (stride, line) = (stride as usize, RAW_STRIDE as usize);
        let mut out = vec![fill; stride * RAW_HEIGHT as usize];
        for (to, from) in out.chunks_exact_mut(stride).zip(bytes.chunks_exact(line)) {
            to[..line].copy_from_slice(from);
        }
        out
    }

    /// The same frame on padded lines gives the same output, byte for
    /// byte, whatever the padding holds; a pitch under the line or bytes
    /// short of the padded frame are refused.
    #[test]
    fn padded_lines_give_the_same_output() {
        // A ramp with every 10-bit value, so each byte position matters.
        let mut bytes = flat(500, 300, 200);
        for (i, b) in bytes.iter_mut().enumerate() {
            *b = b.wrapping_add((i % 251) as u8);
        }
        let lut = tone_lut();
        let packed = Raw::new(&bytes).unwrap();
        // The light path's reductions.
        for reduce in [Reduce::Mean3, Reduce::Bin2Centred, Reduce::Block4] {
            let g = Geometry::new(reduce).unwrap();
            let colour = ColourWords::bench(reduce).unwrap();
            let mut want = vec![0u8; g.output_bytes()];
            reference(&packed, &g, &colour, &lut, &mut want);
            for (stride, fill) in [(4864, 0xff), (4832, 0x5a), (RAW_STRIDE, 0)] {
                let frame = padded(&bytes, stride, fill);
                let raw = Raw::with_stride(&frame, stride).unwrap();
                let mut got = vec![0u8; g.output_bytes()];
                reference(&raw, &g, &colour, &lut, &mut got);
                assert_eq!(compare(&g, &got, &want).differ, 0, "{reduce:?} {stride}");
            }
        }
        let frame = padded(&bytes, 4864, 0);
        assert!(Raw::with_stride(&frame, 4816).is_none());
        assert!(Raw::with_stride(&frame[..frame.len() - 1], 4864).is_none());
    }

    #[test]
    fn grey_gives_neutral_chroma() {
        // Equal raw channels with no gains and an identity matrix: R′ = G′ = B′.
        let bytes = flat(400, 400, 400);
        let raw = Raw::new(&bytes).unwrap();
        let g = Geometry::new(Reduce::Mean3).unwrap();
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let colour = ColourWords::new(Reduce::Mean3, [1.0; 4], id).unwrap();
        let mut out = vec![0u8; g.output_bytes()];
        reference(&raw, &g, &colour, &tone_lut(), &mut out);
        let uv = g.output.planes()[1];
        let at = uv.offset as usize + 10 * uv.stride as usize + 20;
        assert_eq!((out[at], out[at + 1]), (128, 128));
        assert_eq!(compare(&g, &out, &out).differ, 0);
    }
}
