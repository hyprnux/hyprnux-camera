//! The light path's 3A statistics: the full pipeline's statistics slot
//! (`HISP` version 2, [`hyprnux_camera_stack_isp::stats`]) over the
//! stream's window, so one exposure loop and one white-balance loop read
//! both paths. The kernels write the sums (`kernels/core/stats.wgsl`); this
//! module writes what the kernels do not: the header, the counters that are
//! the same for every frame of a stream, the static count of the map and
//! each zone's quad count. It also holds the CPU reference: the full
//! pipeline's own sensor domain (S1-S4) on the same frame, its gain one, its
//! static correction from the floor's map, no dynamic test.
//!
//! Why the host can write those words: a packed RAW10 sample has no bit a
//! sensor could set wrongly, so no quad is corrupt (every quad is valid and
//! each zone counts all its sampled quads); with the gain one a level is
//! never below the pedestal (no underflow), and with no dynamic test
//! nothing is hot, cold or listed.

use std::num::NonZeroUsize;

use hyprnux_camera_stack_isp::abi::{counter, slot, slot_word};
use hyprnux_camera_stack_isp::cpu::sensor::sampled_row;
use hyprnux_camera_stack_isp::cpu::{run_sensor_domain, SensorError, SensorInput};
use hyprnux_camera_stack_isp::params::{HISTOGRAM_SHIFT, PEDESTAL};
use hyprnux_camera_stack_isp::plan::DEFAULT_ZONES;
use hyprnux_camera_stack_isp::{
    ov08x40, plan, DefectThresholds, FrameParams, GainGrid, HistogramBins, LayoutError, NoiseModel,
    Packing, PlanError, Rect, SensorConfig, SlotComparison, SlotError, SlotHeader, SlotShape,
    StatsSlot, TableError,
};

use crate::abi::{stats, BLACK, DEFECT_ROW_WORDS, WHITE};
use crate::ladder::DefectMap;
use crate::setup::{Geometry, RAW_HEIGHT, RAW_WIDTH};

// The kernels' offsets are the slot's.
const _: () = {
    assert!(stats::HEADER as usize == slot::HEADER_WORDS);
    assert!(stats::CLIPPED as usize == slot_word::COUNTERS + counter::CLIPPED_R);
    assert!(counter::CLIPPED_B == counter::CLIPPED_R + 3);
    assert!(stats::ZONES as usize == slot_word::ZONES);
    assert!(stats::ZONE_WORDS as usize == slot::ZONE_WORDS);
    assert!(stats::BINS as usize == slot::HISTOGRAM_WORDS);
    assert!(stats::ZONES_X == DEFAULT_ZONES.0 && stats::ZONES_Y == DEFAULT_ZONES.1);
    assert!(stats::PEDESTAL as u32 == PEDESTAL);
    assert!(stats::HIST_SHIFT == HISTOGRAM_SHIFT);
    assert!(stats::CLIP_LEVEL == WHITE as i32 - 4);
    assert!(stats::PEDESTAL == (BLACK as i32) << stats::PRE_SHIFT);
};

/// The gain grid the slot names: none (the light path applies no lens
/// shading; the reference's grid is one everywhere).
pub const GAIN_GRID_ID: u32 = 0;

/// A frame's index and timestamp, as the slot's header gives them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stamp {
    pub frame_index: u32,
    pub timestamp_ns: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum StatsError {
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Table(#[from] TableError),
    #[error(transparent)]
    Sensor(#[from] SensorError),
    #[error(transparent)]
    Slot(#[from] SlotError),
    #[error("the full pipeline's statistics window {plan:?} is not the stream's {stream:?}")]
    Window { plan: Rect, stream: Rect },
    #[error("the reference gathered no statistics")]
    Missing,
}

/// What every frame's slot of one stream holds the same.
#[derive(Debug, Clone)]
pub struct SlotTemplate {
    /// A slot with the header of frame 0 and the constant words.
    slot: StatsSlot,
}

impl SlotTemplate {
    /// The template of `geometry`'s stream.
    pub fn new(geometry: &Geometry) -> SlotTemplate {
        let window = geometry.window();
        let (quads_x, quads_y) = (window.width / 2, window.height / 2);
        let shape = SlotShape {
            zones_x: stats::ZONES_X,
            zones_y: stats::ZONES_Y,
            row_pairs: quads_y,
            phase_sums: false,
        };
        let mut slot = StatsSlot::new(
            shape,
            &SlotHeader {
                frame_index: 0,
                timestamp_ns: 0,
                window,
                gain_grid_id: GAIN_GRID_ID,
            },
        );
        let quads = quads_x * quads_y;
        let counters = slot.counters_mut();
        counters[counter::QUADS] = quads;
        counters[counter::VALID_QUADS] = quads;
        // Each zone's sampled quads: its quad columns by its sampled quad
        // rows (the full pipeline's zone of quad q is q·zones / quads).
        let mut columns = [0u32; stats::ZONES_X as usize];
        for q in 0..quads_x {
            columns[(q * stats::ZONES_X / quads_x) as usize] += 1;
        }
        let mut rows = [0u32; stats::ZONES_Y as usize];
        for q in 0..quads_y {
            if sampled_row(window.y + 2 * q, 0) {
                rows[(q * stats::ZONES_Y / quads_y) as usize] += 1;
            }
        }
        for (zy, &r) in rows.iter().enumerate() {
            for (zx, &c) in columns.iter().enumerate() {
                slot.zone_mut(zy * stats::ZONES_X as usize + zx)[4] = c * r;
            }
        }
        SlotTemplate { slot }
    }

    pub fn shape(&self) -> SlotShape {
        self.slot.shape()
    }

    pub fn window(&self) -> Rect {
        let w = &self.slot.words()[slot_word::WINDOW..slot_word::WINDOW + 4];
        Rect {
            x: w[0],
            y: w[1],
            width: w[2],
            height: w[3],
        }
    }

    /// The slot's length in words.
    pub fn words(&self) -> usize {
        self.slot.words().len()
    }

    /// A slot of the stream's shape, to read frames into.
    pub fn slot(&self) -> StatsSlot {
        self.slot.clone()
    }

    /// Writes the host's words of one frame over `words` (a slot the
    /// kernels filled): the header, the constant counters, `static_samples`
    /// and each zone's quad count. The flags are left 0, for
    /// [`finish`] once the slot is checked.
    pub fn complete(&self, words: &mut [u32], stamp: Stamp, static_samples: u32) {
        let template = self.slot.words();
        let n = words.len().min(template.len());
        let header = slot::HEADER_WORDS.min(n);
        words[..header].copy_from_slice(&template[..header]);
        let mut set = |at: usize, value: u32| {
            if let Some(w) = words.get_mut(at) {
                *w = value;
            }
        };
        set(slot_word::FRAME_INDEX, stamp.frame_index);
        set(slot_word::TIMESTAMP_LO, stamp.timestamp_ns as u32);
        set(slot_word::TIMESTAMP_HI, (stamp.timestamp_ns >> 32) as u32);
        set(slot_word::FLAGS, 0);
        for c in [counter::QUADS, counter::VALID_QUADS] {
            set(slot_word::COUNTERS + c, template[slot_word::COUNTERS + c]);
        }
        set(slot_word::COUNTERS + counter::STATIC, static_samples);
        let zones = self.shape().zones();
        for z in 0..zones {
            let at = slot_word::ZONES + slot::ZONE_WORDS * z + 4;
            if at < n {
                words[at] = template[at];
            }
        }
    }

    /// The samples a defect map's pixel bits (rows of
    /// [`DEFECT_ROW_WORDS`] words) mark inside the window: the static
    /// counter of a frame with the correction.
    pub fn static_in_window(&self, pixel_bits: &[u32]) -> u32 {
        let w = self.window();
        let per_row = DEFECT_ROW_WORDS as usize;
        let mut n = 0;
        for y in w.y..w.bottom() {
            let start = y as usize * per_row;
            let Some(row) = pixel_bits.get(start..start + per_row) else {
                break;
            };
            for (i, &word) in (0u32..).zip(row) {
                let x0 = 32 * i;
                let lo = w.x.saturating_sub(x0).min(32);
                let hi = w.right().saturating_sub(x0).min(32);
                if lo < hi {
                    let mask = (u32::MAX >> (32 - (hi - lo))) << lo;
                    n += (word & mask).count_ones();
                }
            }
        }
        n
    }
}

/// Sets a completed slot's flags as the full pipeline does: no corrupt
/// sample, one band, no temporal reset, not skipped.
pub fn finish(slot: &mut StatsSlot) {
    slot.finalize(SensorConfig::default().corrupt_ppm, 1, false, false);
}

/// The full pipeline's statistics of `frame` (packed RAW10, the OV08X40's
/// full mode, lines `geometry.raw_stride` bytes apart) over `geometry`'s
/// window, as the light path gathers them: the sensor domain with its gain
/// one, the static correction from `defects` when the frame's kernel
/// corrects them, no dynamic test.
pub fn stats_reference(
    frame: &[u8],
    geometry: &Geometry,
    defects: Option<&DefectMap>,
    stamp: Stamp,
) -> Result<StatsSlot, StatsError> {
    let layout = ov08x40(Packing::Csi2Raw10, geometry.raw_stride)?;
    let plan = plan(&layout, &geometry.full_request())?;
    let stream = geometry.window();
    let w = plan.window;
    if w.rect != stream
        || w.phase_sums
        || (w.zones_x, w.zones_y) != (stats::ZONES_X, stats::ZONES_Y)
    {
        return Err(StatsError::Window {
            plan: w.rect,
            stream,
        });
    }
    let grid = GainGrid::identity(GAIN_GRID_ID, RAW_WIDTH, RAW_HEIGHT)?;
    // Unused (no dynamic test), but the input carries one.
    let thresholds = DefectThresholds::new(
        &NoiseModel::ov08x40().for_gain(1.0),
        DefectThresholds::DEFAULT_K,
        DefectThresholds::DEFAULT_T0_DN,
    )?;
    let map = defects
        .map(|m| {
            hyprnux_camera_stack_isp::DefectMap::from_points(RAW_WIDTH, RAW_HEIGHT, m.positions())
        })
        .transpose()?;
    let config = SensorConfig {
        dpc_dynamic: false,
        ..SensorConfig::default()
    };
    let frame_params = FrameParams {
        frame_index: stamp.frame_index,
        timestamp_ns: stamp.timestamp_ns,
        ..FrameParams::default()
    };
    let threads = std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN);
    let out = run_sensor_domain(
        &SensorInput {
            layout: &layout,
            frame,
            plan: &plan,
            grid: &grid,
            thresholds: &thresholds,
            bins: &HistogramBins::default(),
            static_map: map.as_ref(),
            config: &config,
            frame_params: &frame_params,
            slot_bands: 1,
        },
        threads,
    )?;
    out.stats.ok_or(StatsError::Missing)
}

/// `slot` with another frame's index and timestamp.
pub fn restamp(slot: &StatsSlot, stamp: Stamp) -> Result<StatsSlot, SlotError> {
    let mut words = slot.words().to_vec();
    if let Some(w) = words.get_mut(slot_word::FRAME_INDEX) {
        *w = stamp.frame_index;
    }
    if let Some(w) = words.get_mut(slot_word::TIMESTAMP_LO) {
        *w = stamp.timestamp_ns as u32;
    }
    if let Some(w) = words.get_mut(slot_word::TIMESTAMP_HI) {
        *w = (stamp.timestamp_ns >> 32) as u32;
    }
    StatsSlot::from_words(words)
}

/// Word-for-word equality of `got` with `want` restamped as `got`.
pub fn compare(got: &StatsSlot, want: &StatsSlot) -> Result<SlotComparison, SlotError> {
    let words = got.words();
    let at = |i: usize| words.get(i).copied().unwrap_or(0);
    let stamp = Stamp {
        frame_index: at(slot_word::FRAME_INDEX),
        timestamp_ns: u64::from(at(slot_word::TIMESTAMP_LO))
            | u64::from(at(slot_word::TIMESTAMP_HI)) << 32,
    };
    Ok(got.compare(&restamp(want, stamp)?))
}

/// Whether two slots are equal but for their frame's index and timestamp,
/// with no allocation (a bench's per-frame check).
pub fn equal_but_stamp(a: &StatsSlot, b: &StatsSlot) -> bool {
    let stamp = slot_word::FRAME_INDEX..=slot_word::TIMESTAMP_HI;
    a.shape() == b.shape()
        && a.words()
            .iter()
            .zip(b.words())
            .enumerate()
            .all(|(i, (x, y))| x == y || stamp.contains(&i))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::{stage, variants, Reduce};
    use crate::setup::RAW_STRIDE;
    use hyprnux_camera_stack_isp::Counter;

    /// A frame of 10-bit noise (an LCG), packed, with clipped and black
    /// rows.
    fn frame(seed: u32) -> Vec<u8> {
        let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
        let mut s = seed;
        for (i, b) in bytes.iter_mut().enumerate() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *b = match (i / RAW_STRIDE as usize) % 97 {
                0 => 0xff,
                1 => 0x00,
                _ => (40 + ((s >> 24) & 63)) as u8,
            };
        }
        bytes
    }

    #[test]
    fn each_stream_reads_the_full_pipelines_window() {
        for reduce in Reduce::ALL {
            let g = Geometry::new(reduce).unwrap();
            let layout = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
            let plan = plan(&layout, &g.full_request()).unwrap();
            let t = SlotTemplate::new(&g);
            assert_eq!(plan.window.rect, g.window(), "{reduce:?}");
            assert_eq!(t.window(), g.window());
            assert_eq!(t.shape(), SlotShape::from_window(&plan.window));
            assert_eq!(
                t.words(),
                stats::words(g.window().height / 2) as usize,
                "{reduce:?}"
            );
            // The kernels' quads: 2·factor across and factor down a block.
            let f = reduce.factor();
            let (bx, by) = g.blocks();
            assert_eq!(
                (2 * f * bx, f * by),
                (plan.window.quads_x, plan.window.quads_y)
            );
            assert_eq!(g.window().x, g.origin.0);
            assert_eq!(g.window().y % 8, 0, "sampled rows start a group of 8");
        }
    }

    /// A workgroup's zones fit its local sums: the zone of its last
    /// written block's last quad minus the zone of its first block's first
    /// quad, plus one, is at most LZX by LZY.
    #[test]
    fn a_workgroups_zones_fit_its_local_sums() {
        for v in variants().into_iter().filter(|v| v.has(stage::STATS)) {
            let g = Geometry::new(v.reduce).unwrap();
            let (bw, bh) = g.blocks();
            let f = v.reduce.factor();
            let (qx, qy) = (2 * f * bw, f * bh);
            let (ix, iy) = v.interior();
            let c = v.constants();
            let get = |n: &str| c.iter().find(|(k, _)| *k == n).unwrap().1 as u32;
            let (lzx, lzy) = (get("LZX"), get("LZY"));
            for wx in 0..bw.div_ceil(ix) {
                let first = (2 * f * wx * ix) * stats::ZONES_X / qx;
                let last_block = ((wx + 1) * ix).min(bw) - 1;
                let last = (2 * f * (last_block + 1) - 1) * stats::ZONES_X / qx;
                assert!(last - first < lzx, "{} across", v.name());
            }
            for wy in 0..bh.div_ceil(iy) {
                let first = (f * wy * iy) * stats::ZONES_Y / qy;
                let last_block = ((wy + 1) * iy).min(bh) - 1;
                let last = (f * (last_block + 1) - 1) * stats::ZONES_Y / qy;
                assert!(last - first < lzy, "{} down", v.name());
            }
        }
    }

    #[test]
    fn the_template_completes_the_references_constant_words() {
        let map = DefectMap::new(&[(1, 1), (9, 9), (500, 600), (3853, 2000), (3854, 5)]);
        let bytes = frame(7);
        for reduce in [Reduce::Bilinear, Reduce::Mean3] {
            let g = Geometry::new(reduce).unwrap();
            let t = SlotTemplate::new(&g);
            let stamp = Stamp {
                frame_index: 9,
                timestamp_ns: 0x1_2345_6789,
            };
            for defects in [None, Some(&map)] {
                let want = stats_reference(&bytes, &g, defects, stamp).unwrap();
                let (pixels, offset) = map.buffer(&g);
                let static_samples = if defects.is_some() {
                    t.static_in_window(&pixels[offset as usize..])
                } else {
                    0
                };
                assert_eq!(static_samples, want.counter(Counter::Static));
                // The reference's sums with the host's words written over.
                let mut words = want.words().to_vec();
                words[..slot::HEADER_WORDS].fill(0);
                let mut got = t.slot();
                got.refill(|w: &mut [u32]| -> Result<(), SlotError> {
                    w.copy_from_slice(&words);
                    t.complete(w, stamp, static_samples);
                    Ok(())
                })
                .unwrap();
                finish(&mut got);
                assert!(
                    got.compare(&want).passes(),
                    "{reduce:?}: {:?}",
                    got.compare(&want)
                );
                for c in [
                    Counter::Corrupt,
                    Counter::Hot,
                    Counter::Cold,
                    Counter::Underflows,
                    Counter::Listed,
                    Counter::ListDropped,
                    Counter::Overflows,
                ] {
                    assert_eq!(want.counter(c), 0, "{c:?}");
                }
                assert!(compare(&restamp(&got, Stamp::default()).unwrap(), &want)
                    .unwrap()
                    .passes());
                assert!(equal_but_stamp(
                    &got,
                    &restamp(&want, Stamp::default()).unwrap()
                ));
            }
        }
    }

    /// The statistics of a frame on padded lines are the packed frame's.
    #[test]
    fn padded_lines_give_the_same_statistics() {
        let bytes = frame(11);
        let line = RAW_STRIDE as usize;
        let stride = 4864u32;
        let mut padded = vec![0xa5u8; stride as usize * RAW_HEIGHT as usize];
        for (to, from) in padded
            .chunks_exact_mut(stride as usize)
            .zip(bytes.chunks_exact(line))
        {
            to[..line].copy_from_slice(from);
        }
        let g = Geometry::new(Reduce::Mean3).unwrap();
        let wide = g.clone().with_raw_stride(stride).unwrap();
        let want = stats_reference(&bytes, &g, None, Stamp::default()).unwrap();
        let got = stats_reference(&padded, &wide, None, Stamp::default()).unwrap();
        assert!(got.compare(&want).passes(), "{:?}", got.compare(&want));
        assert_eq!(got.words(), want.words());
    }
}
