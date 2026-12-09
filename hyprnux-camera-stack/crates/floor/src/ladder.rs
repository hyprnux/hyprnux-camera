//! The ladder's stages on the CPU and their host-side tables: the static
//! defect map and the kernels' block flags, the temporal blend, the
//! sharpening and the S7 spatial denoise, each the same arithmetic as its
//! kernel (`kernels/core/floor_core.wgsl`, `kernels/sharpen.wgsl`,
//! `kernels/denoise.wgsl`). The integer stages match bit for bit; the
//! denoise is floating point, the same sums in the same order, so its
//! output matches within a bound (the GPU may round a division or an fma
//! differently). The 3A statistics are the full pipeline's
//! ([`crate::stats`]).

use crate::abi::{
    self, DEFECT_ROW_WORDS, RANGE_K2_F32, SHARP_Q, TEMPORAL_K_CHROMA, TEMPORAL_K_LUMA,
};
use crate::cpu::{encode, sums, Raw};
use crate::setup::{ColourWords, Geometry, SetupError, RAW_HEIGHT, RAW_WIDTH};
use crate::Reduce;

/// The static defect map: one bit per raw pixel, rows of
/// [`DEFECT_ROW_WORDS`] words (the kernels' layout).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DefectMap {
    words: Vec<u32>,
    positions: Vec<(u32, u32)>,
}

impl DefectMap {
    /// The map of `positions` (raw coordinates); those outside the frame
    /// are dropped.
    pub fn new(positions: &[(u32, u32)]) -> DefectMap {
        let mut words = vec![0u32; (RAW_HEIGHT * DEFECT_ROW_WORDS) as usize];
        let mut kept = Vec::new();
        for &(x, y) in positions {
            if x < RAW_WIDTH && y < RAW_HEIGHT {
                words[(y * DEFECT_ROW_WORDS + x / 32) as usize] |= 1 << (x % 32);
                kept.push((x, y));
            }
        }
        kept.sort_unstable();
        kept.dedup();
        DefectMap {
            words,
            positions: kept,
        }
    }

    /// The full pipeline's static map (the daemon's, one bit per raw
    /// pixel), so both paths correct the same pixels; refuses a map of
    /// another frame size.
    pub fn from_isp(map: &hyprnux_camera_stack_isp::DefectMap) -> Result<DefectMap, SetupError> {
        if (map.width(), map.height()) != (RAW_WIDTH, RAW_HEIGHT) {
            return Err(SetupError::Value(format!(
                "a {}x{} defect map on a {RAW_WIDTH}x{RAW_HEIGHT} frame",
                map.width(),
                map.height()
            )));
        }
        let per_row = map.words_per_row();
        let mut positions = Vec::with_capacity(map.count() as usize);
        for (at, &word) in (0u32..).zip(map.words()) {
            let mut bits = word;
            while bits != 0 {
                let x = (at % per_row) * 32 + bits.trailing_zeros();
                positions.push((x, at / per_row));
                bits &= bits - 1;
            }
        }
        Ok(DefectMap::new(&positions))
    }

    pub fn is_defect(&self, x: u32, y: u32) -> bool {
        (self.words[(y * DEFECT_ROW_WORDS + x / 32) as usize] >> (x % 32)) & 1 != 0
    }

    pub fn positions(&self) -> &[(u32, u32)] {
        &self.positions
    }

    /// The raw pixels block (bx, by) of `geometry` reads (inclusive ranges,
    /// before the rows' reflection, which only ever lands inside them).
    pub fn footprint(geometry: &Geometry, bx: u32, by: u32) -> ((i64, i64), (i64, i64)) {
        let (x0, y0) = (i64::from(geometry.origin.0), i64::from(geometry.origin.1));
        let (bx, by) = (i64::from(bx), i64::from(by));
        match geometry.reduce {
            Reduce::Bilinear => (
                (x0 + 4 * bx - 1, x0 + 4 * bx + 4),
                (y0 + 2 * by - 1, y0 + 2 * by + 2),
            ),
            Reduce::Bin2 => (
                (x0 + 8 * bx, x0 + 8 * bx + 7),
                (y0 + 4 * by, y0 + 4 * by + 3),
            ),
            Reduce::Bin2Centred | Reduce::Block4 => (
                (x0 + 8 * bx - 1, x0 + 8 * bx + 8),
                (y0 + 4 * by - 1, y0 + 4 * by + 4),
            ),
            Reduce::Mean3 | Reduce::Cell3 => (
                (x0 + 12 * bx, x0 + 12 * bx + 11),
                (y0 + 6 * by, y0 + 6 * by + 5),
            ),
        }
    }

    /// The kernels' defect buffer for `geometry`: one bit per block whose
    /// footprint holds a defect (rows of ceil(blocks_x / 32) words), then
    /// the pixel bits; and where the pixel bits start, in words.
    pub fn buffer(&self, geometry: &Geometry) -> (Vec<u32>, u32) {
        let (bw, bh) = geometry.blocks();
        let row_words = bw.div_ceil(32);
        let mut out = vec![0u32; (row_words * bh) as usize];
        let step = (4 * geometry.reduce.factor(), 2 * geometry.reduce.factor());
        let (x0, y0) = geometry.origin;
        for &(x, y) in &self.positions {
            let ex = i64::from(x) - i64::from(x0);
            let ey = i64::from(y) - i64::from(y0);
            let (cx, cy) = (
                ex.div_euclid(i64::from(step.0)),
                ey.div_euclid(i64::from(step.1)),
            );
            for by in (cy - 1).max(0)..=(cy + 1).min(i64::from(bh) - 1) {
                for bx in (cx - 1).max(0)..=(cx + 1).min(i64::from(bw) - 1) {
                    let ((xa, xb), (ya, yb)) = DefectMap::footprint(geometry, bx as u32, by as u32);
                    let (x, y) = (i64::from(x), i64::from(y));
                    if (xa..=xb).contains(&x) && (ya..=yb).contains(&y) {
                        out[(by as u32 * row_words + bx as u32 / 32) as usize] |= 1 << (bx % 32);
                    }
                }
            }
        }
        let offset = out.len() as u32;
        out.extend_from_slice(&self.words);
        (out, offset)
    }
}

/// The temporal blend of `cur` (this frame's output) with `prev` (the
/// previous output) in place: each byte weighs the current value by
/// `min(256, 64 + k·|cur − prev|)/256`, k [`TEMPORAL_K_LUMA`] on the luma
/// plane and [`TEMPORAL_K_CHROMA`] on the chroma's.
pub fn temporal_reference(geometry: &Geometry, prev: &[u8], cur: &mut [u8]) {
    for (p, plane) in geometry.output.planes().iter().enumerate() {
        let k = if p == 0 {
            TEMPORAL_K_LUMA
        } else {
            TEMPORAL_K_CHROMA
        };
        for y in 0..plane.rows {
            let start = plane.offset as usize + y as usize * plane.stride as usize;
            for i in start..start + plane.row_bytes as usize {
                let (c, q) = (u32::from(cur[i]), u32::from(prev[i]));
                let w = (64 + k * c.abs_diff(q)).min(256);
                cur[i] = ((q * (256 - w) + c * w + 128) >> 8) as u8;
            }
        }
    }
}

/// The sharpening of `out`'s luma plane in place: a 3x3 unsharp mask,
/// `d = 12c − 2·edges − corners`, `Y′ = clamp(c + ((SHARP_Q·d + 2048) >>
/// 12), 0, 255)`, neighbours clamped to the frame.
pub fn sharpen_reference(geometry: &Geometry, out: &mut [u8]) {
    let (w, h) = geometry.size();
    let plane = geometry.output.planes()[0];
    let at = |x: i64, y: i64| {
        let x = x.clamp(0, i64::from(w) - 1) as usize;
        let y = y.clamp(0, i64::from(h) - 1) as usize;
        plane.offset as usize + y * plane.stride as usize + x
    };
    let src = out.to_vec();
    let l = |x: i64, y: i64| i32::from(src[at(x, y)]);
    for y in 0..i64::from(h) {
        for x in 0..i64::from(w) {
            let c = l(x, y);
            let edges = l(x - 1, y) + l(x + 1, y) + l(x, y - 1) + l(x, y + 1);
            let corners = l(x - 1, y - 1) + l(x + 1, y - 1) + l(x - 1, y + 1) + l(x + 1, y + 1);
            let d = 12 * c - 2 * edges - corners;
            out[at(x, y)] = (c + ((SHARP_Q * d + 2048) >> 12)).clamp(0, 255) as u8;
        }
    }
}

/// The bench's luma noise model for `reduce` from the sensor's per-sample
/// model `(a, b)` (σ² = a·level + b, DN): the variance of `(R + 2G + B)/4`
/// when each channel is the reduction's mean of independent samples,
/// averaged over the CFA phases (a model, not a calibration: the cost of
/// the stage does not depend on it).
pub fn luma_noise(reduce: Reduce, (a, b): (f32, f32)) -> (f32, f32) {
    let f = match reduce {
        // R site: R 1, G 4, B 4 samples; G site: G 1, R 2, B 2.
        Reduce::Bilinear => 0.5 * ((1.0 + 1.0 + 0.25) + (0.5 + 4.0 + 0.5)) / 16.0,
        // R 1, G 2, B 1.
        Reduce::Bin2 | Reduce::Cell3 => (1.0 + 4.0 / 2.0 + 1.0) / 16.0,
        // R and B at weights 9, 3, 3, 1 (Σw²/(Σw)² = 100/256), G 2.
        Reduce::Bin2Centred => (100.0 / 256.0 + 4.0 / 2.0 + 100.0 / 256.0) / 16.0,
        // R 4, G 8, B 4 samples at equal weights.
        Reduce::Block4 => (1.0 / 4.0 + 4.0 / 8.0 + 1.0 / 4.0) / 16.0,
        // About 2.25 samples of R and B and 4.5 of G a block.
        Reduce::Mean3 => (1.0 / 2.25 + 4.0 / 4.5 + 1.0 / 2.25) / 16.0,
    };
    (a * f, b * f)
}

/// `max(0, 1 − u/8)⁸`.
fn range_weight(u: f32) -> f32 {
    let t = (1.0 - u * 0.125).max(0.0);
    let t2 = t * t;
    let t4 = t2 * t2;
    t4 * t4
}

fn cell_mean(a: f32, b: f32, c: f32, d: f32) -> f32 {
    ((a + b) + (c + d)) * 0.25
}

/// The S7 denoise path's output: the floor's sums, the opponent values,
/// S7's luma and chroma filters, the sums again, then the floor's colour,
/// tone and codes (see `kernels/denoise.wgsl`).
pub fn denoise_reference(
    raw: &Raw,
    geometry: &Geometry,
    colour: &ColourWords,
    lut: &[u32],
    noise: (f32, f32),
    out: &mut [u8],
) {
    let (w, h) = geometry.size();
    let (wu, hu) = (w as usize, h as usize);
    let (cw, ch) = (wu / 2, hu / 2);
    let inv_s = 1.0 / geometry.reduce.sum_scale() as f32;
    let black = abi::BLACK as f32;
    let mut luma = vec![0.0f32; wu * hu];
    let mut c1 = vec![0.0f32; wu * hu];
    let mut c2 = vec![0.0f32; wu * hu];
    for oy in 0..h {
        for ox in 0..w {
            let x = sums(raw, geometry, ox, oy);
            let v = x.map(|v| v as f32 * inv_s - black);
            let i = oy as usize * wu + ox as usize;
            luma[i] = (v[0] + 2.0 * v[1] + v[2]) * 0.25;
            c1[i] = (v[0] - v[2]) * 0.5;
            c2[i] = (2.0 * v[1] - v[0] - v[2]) * 0.25;
        }
    }
    let cell = |p: &[f32], cx: usize, cy: usize| {
        let (x, y) = (2 * cx, 2 * cy);
        cell_mean(
            p[y * wu + x],
            p[y * wu + x + 1],
            p[(y + 1) * wu + x],
            p[(y + 1) * wu + x + 1],
        )
    };
    let mut cells = vec![[0.0f32; 3]; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            cells[cy * cw + cx] = [cell(&c1, cx, cy), cell(&c2, cx, cy), cell(&luma, cx, cy)];
        }
    }
    let variance = |level: f32| (noise.0 * level.max(0.0) + noise.1).max(abi::VARIANCE_FLOOR);
    let wl = abi::spatial_weights(abi::DENOISE_LUMA_SIGMA);
    let wc = abi::spatial_weights(abi::DENOISE_CHROMA_SIGMA);
    let clamp = |v: i64, n: usize| v.clamp(0, n as i64 - 1) as usize;
    let mut yf = vec![0.0f32; wu * hu];
    for py in 0..hu {
        for px in 0..wu {
            let tap =
                |dx: i64, dy: i64| luma[clamp(py as i64 + dy, hu) * wu + clamp(px as i64 + dx, wu)];
            let mut level = 0.0f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    level += tap(dx, dy);
                }
            }
            let s2 = RANGE_K2_F32 * variance(level * (1.0 / 25.0));
            let inv = 0.5 / s2;
            let centre = tap(0, 0);
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for dy in -2..=2i64 {
                for dx in -2..=2i64 {
                    let v = tap(dx, dy);
                    let diff = v - centre;
                    let wv = wl[((dy + 2) * 5 + dx + 2) as usize] * range_weight(diff * diff * inv);
                    num = wv.mul_add(v, num);
                    den += wv;
                }
            }
            yf[py * wu + px] = num / den;
        }
    }
    let mut cf = vec![[0.0f32; 2]; cw * ch];
    for cy in 0..ch {
        for cx in 0..cw {
            let tap = |dx: i64, dy: i64| {
                cells[clamp(cy as i64 + dy, ch) * cw + clamp(cx as i64 + dx, cw)]
            };
            let mut level = 0.0f32;
            for dy in -2..=2 {
                for dx in -2..=2 {
                    level += tap(dx, dy)[2];
                }
            }
            let s2 = RANGE_K2_F32 * (variance(level * (1.0 / 25.0)) * 0.25);
            let inv = 0.5 / s2;
            let centre = tap(0, 0)[2];
            let (mut n1, mut n2, mut den) = (0.0f32, 0.0f32, 0.0f32);
            for dy in -2..=2i64 {
                for dx in -2..=2i64 {
                    let c = tap(dx, dy);
                    let diff = c[2] - centre;
                    let wv = wc[((dy + 2) * 5 + dx + 2) as usize] * range_weight(diff * diff * inv);
                    n1 = wv.mul_add(c[0], n1);
                    n2 = wv.mul_add(c[1], n2);
                    den += wv;
                }
            }
            cf[cy * cw + cx] = [n1 / den, n2 / den];
        }
    }
    let scale = geometry.reduce.sum_scale() as f32;
    encode(geometry, colour, lut, out, |ox, oy| {
        let y = yf[oy as usize * wu + ox as usize];
        let c = cf[(oy as usize / 2) * cw + ox as usize / 2];
        let rb = y - c[1];
        [rb + c[0], y + c[1], rb - c[0]].map(|v| ((v + black) * scale + 0.5).floor() as i32)
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_full_pipelines_map_reads_the_same_pixels() {
        let points = [(0, 0), (31, 0), (32, 0), (3855, 2175), (1000, 517), (2, 9)];
        let isp = hyprnux_camera_stack_isp::DefectMap::from_points(RAW_WIDTH, RAW_HEIGHT, &points)
            .unwrap();
        assert_eq!(DefectMap::from_isp(&isp).unwrap(), DefectMap::new(&points));
        let small = hyprnux_camera_stack_isp::DefectMap::new(64, 64);
        assert!(DefectMap::from_isp(&small).is_err());
    }

    #[test]
    fn the_map_flags_every_block_reading_a_defect() {
        let positions = [(10, 10), (3855, 2175), (0, 0), (1000, 517)];
        let map = DefectMap::new(&positions);
        for reduce in Reduce::ALL {
            let g = Geometry::new(reduce).unwrap();
            let (words, offset) = map.buffer(&g);
            let (bw, bh) = g.blocks();
            let row_words = bw.div_ceil(32);
            assert_eq!(offset, row_words * bh);
            for by in 0..bh {
                for bx in 0..bw {
                    let ((xa, xb), (ya, yb)) = DefectMap::footprint(&g, bx, by);
                    let reads = positions.iter().any(|&(x, y)| {
                        (xa..=xb).contains(&i64::from(x)) && (ya..=yb).contains(&i64::from(y))
                    });
                    let flagged =
                        (words[(by * row_words + bx / 32) as usize] >> (bx % 32)) & 1 != 0;
                    assert_eq!(flagged, reads, "{reduce:?} block ({bx}, {by})");
                }
            }
            assert!(map.is_defect(1000, 517) && !map.is_defect(1001, 517));
        }
    }

    #[test]
    fn a_still_frame_keeps_its_value_and_a_jump_passes() {
        let g = Geometry::new(Reduce::Mean3).unwrap();
        let prev = vec![100u8; g.output_bytes()];
        let mut cur = vec![100u8; g.output_bytes()];
        temporal_reference(&g, &prev, &mut cur);
        assert!(cur.iter().all(|&v| v == 100));
        let mut cur = vec![200u8; g.output_bytes()];
        temporal_reference(&g, &prev, &mut cur);
        assert_eq!(cur[0], 200);
        let mut cur = vec![104u8; g.output_bytes()];
        temporal_reference(&g, &prev, &mut cur);
        // w = 64 + 12·4 = 112: (100·144 + 104·112 + 128) >> 8 = 102.
        assert_eq!(cur[0], 102);
    }

    #[test]
    fn a_flat_luma_is_not_sharpened() {
        let g = Geometry::new(Reduce::Cell3).unwrap();
        let mut out = vec![77u8; g.output_bytes()];
        sharpen_reference(&g, &mut out);
        assert!(out.iter().all(|&v| v == 77));
    }

    #[test]
    fn the_range_weight_is_s7s() {
        assert_eq!(range_weight(0.0), 1.0);
        assert_eq!(range_weight(8.0), 0.0);
        assert!((range_weight(1.0) - (-1.0f32).exp()).abs() < 0.04);
    }
}
