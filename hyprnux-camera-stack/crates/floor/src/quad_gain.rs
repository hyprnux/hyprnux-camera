//! The quad gain stage: the OV08X40's 16 positions of the 4x4
//! cell differ in gain, slowly over the frame, which shows as a line
//! pattern of period 4 (full size, 720p) or 2 (1080p). The full pipeline
//! measures the field live and applies it through its S2 gain grid
//! (`hyprnux_camera_stack_isp::quad_field`); the floor applies the same
//! field per 32x32 raw tile, after the static defect correction and after
//! the statistics' quads are taken (the statistics stay pre-gain, as S4's):
//!
//! `v' = (((v − BLACK)·g + 2048) >> 12) + BLACK`, `g` the tile's Q4.12 gain
//! of the sample's absolute phase `(x & 3) + 4·(y & 3)`; a clipped sample
//! (`v ≥ CLIP_LEVEL`) is kept as it is.
//!
//! The table sits after the tone entries in the `lut` buffer (no new
//! binding); push word [`PUSH_WORD`] holds its word offset, 0 for off. Each
//! tile has 8 words: the 16 gains, two per word, the low half first, row
//! `y & 3` in words `2·(y & 3)` and `2·(y & 3) + 1`. An invocation loads its
//! block's tile once (the tile of the block's centre). With every gain
//! 4096 the stage is exact: the output equals the stage off.
//!
//! The field comes from per-phase zone sums of the raw frame, taken like
//! S4's ([`phase_sums`]): rows 0-3 of each 8, quads without a clipped
//! sample, after the static defect correction.

use hyprnux_camera_stack_isp::quad_field::{sampled_row, QuadField, ZoneGrid};
use hyprnux_camera_stack_isp::stats::PhaseZone;

use crate::abi::{push, stats::CLIP_LEVEL, BLACK, BLOCK_H, BLOCK_W};
use crate::cpu::Raw;
use crate::setup::{Geometry, RAW_HEIGHT, RAW_WIDTH};

/// Raw pixels per tile side.
pub const TILE: u32 = 32;
/// Tiles across and down the frame (`kernels/core/quad_gain.wgsl`).
pub const TILES_X: u32 = RAW_WIDTH.div_ceil(TILE);
pub const TILES_Y: u32 = RAW_HEIGHT.div_ceil(TILE);
pub const TILE_WORDS: usize = 8;
/// The table's words.
pub const WORDS: usize = (TILES_X * TILES_Y) as usize * TILE_WORDS;
/// The push word with the table's offset in `lut` (`pc.pad0`).
pub const PUSH_WORD: usize = push::NOISE_B + 1;
const _: () = assert!(PUSH_WORD + 2 == push::WORDS as usize);

/// The statistics window the floor measures the field over: the active
/// area, 2x2 quads from (2, 0), 32x24 zones (the full pipeline's at full
/// size).
pub const ZONE_ORIGIN: (u32, u32) = (2, 0);
pub const ZONE_QUADS: (u32, u32) = (1926, 1088);
pub const ZONES: (u32, u32) = (32, 24);
/// The phase sums' units per DN (S4's `<< sample_shift` at 10 bits).
pub const UNITS_PER_DN: i32 = 16;

/// A tile table: [`TILES_X`] x [`TILES_Y`] tiles of 16 Q4.12 gains.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuadTable {
    words: Vec<u32>,
}

impl QuadTable {
    /// Every gain 4096: the stage runs and changes nothing.
    pub fn neutral() -> QuadTable {
        let one = 4096u32 | (4096 << 16);
        QuadTable {
            words: vec![one; WORDS],
        }
    }

    /// The field's gains at each tile's centre (of its part inside the
    /// frame).
    pub fn of_field(field: &QuadField) -> QuadTable {
        let mut words = Vec::with_capacity(WORDS);
        let centre = |t: u32, size: u32| {
            let a = t * TILE;
            (a + (a + TILE).min(size)) as f32 * 0.5
        };
        for ty in 0..TILES_Y {
            let y = centre(ty, RAW_HEIGHT);
            for tx in 0..TILES_X {
                let g = field.gains_at(centre(tx, RAW_WIDTH), y);
                words.extend(
                    g.chunks(2)
                        .map(|p| u32::from(p[0]) | (u32::from(p[1]) << 16)),
                );
            }
        }
        QuadTable { words }
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    /// The 16 gains of tile `tile`, by absolute phase.
    pub fn gains(&self, tile: usize) -> [i32; 16] {
        let w = &self.words[tile * TILE_WORDS..(tile + 1) * TILE_WORDS];
        std::array::from_fn(|a| ((w[a / 2] >> (16 * (a as u32 & 1))) & 0xffff) as i32)
    }
}

/// The tile of output block `(bx, by)` of `geometry`: the tile holding the
/// block's raw centre, clamped to the table.
pub fn tile_of_block(geometry: &Geometry, bx: u32, by: u32) -> usize {
    let f = geometry.reduce.factor();
    let (x0, y0) = geometry.origin;
    let cx = x0 + BLOCK_W * f * bx + 2 * f;
    let cy = y0 + BLOCK_H * f * by + f;
    let tx = (cx / TILE).min(TILES_X - 1);
    let ty = (cy / TILE).min(TILES_Y - 1);
    (ty * TILES_X + tx) as usize
}

/// The stage on one sample of absolute phase `phase`.
pub fn apply(v: i32, gains: &[i32; 16], phase: usize) -> i32 {
    let black = BLACK as i32;
    if v >= CLIP_LEVEL {
        v
    } else {
        (((v - black) * gains[phase] + 2048) >> 12) + black
    }
}

/// The per-phase zone sums of a packed frame, as S4 takes them, into `out`
/// (one entry per zone of the floor's window, in reading order): quads of
/// rows 0-3 of each 8 (the cell phase is (0, 0)), each quad without a
/// sample at or above [`CLIP_LEVEL`], `(v − BLACK)·16` per relative phase,
/// samples read through `raw` (its static defect correction, no gain).
pub fn phase_sums(raw: &Raw, out: &mut Vec<PhaseZone>) {
    let (zx, zy) = ZONES;
    out.clear();
    out.resize(
        (zx * zy) as usize,
        PhaseZone {
            sums: [0; 16],
            quad_counts: [0; 4],
        },
    );
    let (ox, oy) = ZONE_ORIGIN;
    let (qx_n, qy_n) = ZONE_QUADS;
    let black = BLACK as i32;
    for qy in 0..qy_n {
        let y = oy + 2 * qy;
        if !sampled_row(y, 0) {
            continue;
        }
        let zrow = (qy * zy / qy_n) * zx;
        for qx in 0..qx_n {
            let x = ox + 2 * qx;
            let v = [
                raw.at(x, i64::from(y)),
                raw.at(x + 1, i64::from(y)),
                raw.at(x, i64::from(y + 1)),
                raw.at(x + 1, i64::from(y + 1)),
            ];
            if v.iter().any(|&s| s >= CLIP_LEVEL) {
                continue;
            }
            let zone = &mut out[(zrow + qx * zx / qx_n) as usize];
            let (px, py) = ((x & 3) as usize, (y & 3) as usize);
            zone.sums[px + 4 * py] += (v[0] - black) * UNITS_PER_DN;
            zone.sums[px + 1 + 4 * py] += (v[1] - black) * UNITS_PER_DN;
            zone.sums[px + 4 * (py + 1)] += (v[2] - black) * UNITS_PER_DN;
            zone.sums[px + 1 + 4 * (py + 1)] += (v[3] - black) * UNITS_PER_DN;
            zone.quad_counts[(px >> 1) + 2 * (py >> 1)] += 1;
        }
    }
}

/// The floor's zone grid ([`ZONE_ORIGIN`], [`ZONE_QUADS`], [`ZONES`]).
pub fn zone_grid() -> ZoneGrid {
    // Constant and valid: the only failure is a wrong constant, caught by
    // the tests.
    ZoneGrid::new(ZONE_ORIGIN, ZONE_QUADS, ZONES).unwrap_or_else(|e| panic!("{e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::Reduce;
    use crate::setup::RAW_STRIDE;
    use hyprnux_camera_stack_isp::{ov08x40, Packing, QuadTuning};

    const SOURCE: &str = include_str!("../kernels/core/quad_gain.wgsl");

    #[test]
    fn the_kernel_has_the_tables_shape() {
        assert!(SOURCE.contains(&format!("const QG_TILES_X: u32 = {TILES_X}u;")));
        assert!(SOURCE.contains(&format!("const QG_TILES_Y: u32 = {TILES_Y}u;")));
        assert!(SOURCE.contains(&format!("const QG_TILE: u32 = {TILE}u;")));
        assert_eq!((TILES_X, TILES_Y), (121, 68));
        let _ = zone_grid();
    }

    #[test]
    fn a_neutral_table_changes_no_sample() {
        let t = QuadTable::neutral();
        let g = t.gains(7);
        for v in [0, 1, 63, 64, 65, 500, 1018, 1019, 1023] {
            for p in 0..16 {
                assert_eq!(apply(v, &g, p), v);
            }
        }
    }

    #[test]
    fn a_gain_scales_above_black_and_keeps_clipped_samples() {
        let mut g = [4096; 16];
        g[5] = 4506; // 1.1
        assert_eq!(apply(564, &g, 5), 614);
        assert_eq!(apply(1019, &g, 5), 1019);
        assert_eq!(apply(54, &g, 5), 53);
    }

    #[test]
    fn blocks_take_their_centres_tile() {
        let full = Geometry::new(Reduce::Bilinear).unwrap();
        // Block (0, 0): raw (2..6, 0..2), centre (4, 1).
        assert_eq!(tile_of_block(&full, 0, 0), 0);
        // Block 6: centre x 30; block 7: centre x 32.
        assert_eq!(tile_of_block(&full, 6, 0), 0);
        assert_eq!(tile_of_block(&full, 7, 0), 1);
        let (bx, by) = full.blocks();
        assert_eq!(
            tile_of_block(&full, bx - 1, by - 1),
            (TILES_X * TILES_Y - 1) as usize
        );
        let m3 = Geometry::new(Reduce::Mean3).unwrap();
        // Block (0, 0): raw (8..20, 8..14), centre (14, 11).
        assert_eq!(tile_of_block(&m3, 0, 0), 0);
        assert_eq!(tile_of_block(&m3, 2, 0), 1);
    }

    /// A packed frame of a flat grey whose 16 phases carry `pattern`.
    fn frame(level: f32, pattern: impl Fn(u32, u32) -> f32) -> Vec<u8> {
        let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
        for y in 0..RAW_HEIGHT {
            for gx in 0..RAW_WIDTH / 4 {
                let at = (y * RAW_STRIDE + 5 * gx) as usize;
                let mut lo = 0u8;
                for i in 0..4 {
                    let x = 4 * gx + i;
                    let v = (64.0 + level * pattern(x, y)).round().clamp(0.0, 1023.0) as u16;
                    bytes[at + i as usize] = (v >> 2) as u8;
                    lo |= ((v & 3) as u8) << (2 * i);
                }
                bytes[at + 4] = lo;
            }
        }
        bytes
    }

    /// The field measured from a frame with a fixed 16-phase pattern
    /// gives tiles whose gains undo it within 0.2 %.
    #[test]
    fn the_sums_find_a_frames_pattern() {
        let k: [f64; 16] = [
            0.94, 1.02, 1.06, 0.98, 1.03, 0.95, 0.97, 1.05, 1.04, 0.99, 0.96, 1.01, 0.99, 1.04,
            1.01, 0.96,
        ];
        let bytes = frame(300.0, |x, y| k[((x & 3) + 4 * (y & 3)) as usize] as f32);
        let raw = Raw::new(&bytes).unwrap();
        let mut sums = Vec::new();
        phase_sums(&raw, &mut sums);
        let layout = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        let tuning = QuadTuning::new(8.0, 4, 0.25, 0.01, 0.75).unwrap();
        let mut field = QuadField::new(&layout, zone_grid(), tuning, UNITS_PER_DN as f32).unwrap();
        field.update_from_zones(&sums).unwrap();
        let table = QuadTable::of_field(&field);
        let g = table.gains(30 * TILES_X as usize + 60);
        // Each colour's 4 positions keep their mean; greens share one.
        let colour_mean = |c: usize| {
            let (x, y) = (c & 1, c >> 1);
            [
                x + 4 * y,
                x + 2 + 4 * y,
                x + 4 * (y + 2),
                x + 2 + 4 * (y + 2),
            ]
            .iter()
            .map(|&p| k[p])
            .sum::<f64>()
                / 4.0
        };
        let green = (colour_mean(0) + colour_mean(3)) / 2.0;
        for p in 0..16 {
            let c = (p & 1) + 2 * ((p >> 2) & 1);
            let mean = if c == 0 || c == 3 {
                green
            } else {
                colour_mean(c)
            };
            let corrected = k[p] / mean * f64::from(g[p]) / 4096.0;
            assert!((corrected - 1.0).abs() < 0.002, "phase {p}: {corrected}");
        }
    }
}
