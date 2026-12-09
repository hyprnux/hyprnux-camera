//! The whole ISP on the GPU (S1-S8) in one submission per frame: the host
//! side of the ISP pass's kernels (`kernels/isp_plane.wgsl`,
//! `isp_stats.wgsl`, `isp_s5_reduce.wgsl` or `isp_s5_full.wgsl`,
//! `isp_s6.wgsl`, `isp_tail.wgsl`), each the specialization of the stream's layout, plan
//! and configuration ([`crate::kernels`]: a pipeline for those only), run
//! in order with a barrier and a stage stamp between them
//! ([`IspPass::stamped_passes`]):
//!
//! 1. the plane pass: the sensor rectangle cut into small sensor tiles (no
//!    halo but the defect distance), S1-S4 once per sample, the sensor
//!    plane (a 16-bit half per sample, crate::abi::plane_half) into a device buffer; the
//!    histogram and counters go to band copies (one per few sensor tile
//!    rows) instead of the slot;
//! 2. the statistics pass: the band copies into the slot;
//! 3. S5 once per output, one workgroup per chunk, into the S5 planes in
//!    global memory (one 16-byte record per 2x2 cell, [`crate::abi::s5`]);
//! 4. S6 once per 2x2 cell, per square tile of [`S6_TILE`] pixels, from
//!    the S5 planes and the front state copy into the back copy;
//! 5. the tail: S7-S8 per square output tile of [`TAIL_TILE`] pixels, one
//!    2x2 cell block per invocation, from S6's result in the back copy.
//!
//! **Chunks.** Per axis, each output tile's outputs are cut into ranges of
//! the same even number of outputs; the chunk lists hold every range with
//! the sensor span its outputs read. The chunk sizes are the cheapest pair
//! that fits every limit the build wrote ([`E_MAX`], [`CHUNK_OUTPUTS`],
//! [`REDUCE_CELLS`]); everything the kernels index is checked here before
//! the pipeline exists.
//!
//! **Temporal state.** Two device-local copies (luma at full resolution,
//! chroma and ages per 2x2 cell, 16-bit codes and 8-bit ages): S6 reads the
//! front copy and always writes its result to the back one, which the tail
//! reads; the host flips them after a frame that updated the state (on any
//! other frame the back copy is scratch) ([`TemporalClock`] keeps what the next
//! frame's decision needs). The corrupt flag of a frame is known only after
//! its statistics, so a primary stream runs each frame as good; when the
//! statistics then say corrupt and the state is valid, [`IspPass::finish`]
//! asks for a rerun of the slot that repeats the state (S6's corrupt rule),
//! which rewrites one word of the parameter block. A secondary stream gets
//! the primary's flag before it runs.
//!
//! **Plane home.** The sensor plane is dead once S5 is done, and the back
//! state copy until S6 writes it, with a barrier between the passes:
//! when the plane's words fit in a state copy (full size), it lives in the
//! back copy (binding 6 is the state buffer, the plane's first word the
//! back copy's), else in a buffer of its own ([`PlaneHome`]). Every
//! dispatch pushes that first word ([`crate::abi::push`]).
//!
//! A frame: [`IspPass::write_tables`] when the sensor tables change,
//! [`IspPass::prepare`], [`IspPass::submit`] (a barrier ordering the
//! previous frame's state writes, the clears, the passes' dispatches),
//! [`IspPass::complete`], the slot's results ([`IspPass::read_stats`],
//! [`IspPass::read_defects`], [`IspPass::read_output`]), then
//! [`IspPass::finish`] before the next frame is prepared.
//!
//! **Front.** What runs before S6 is chosen once, when the stream is
//! admitted ([`front_of`]), never per frame. [`Front::Sense`] takes every
//! stream it admits and replaces the plane and S5 passes by two kernels
//! (`kernels/isp_sense.wgsl`): the sense pass folds a CSI-2 RAW10 frame
//! straight into the S5 planes (reduce at load at Block4), then its fix-up
//! folds again, with S3's static and dynamic defect correction, the cells
//! S3 can change: the cells on the frame's dynamic band and those whose
//! window holds a sample of the defect map (a list the host builds with
//! the map, after it in the map's buffer, then a bit per listed cell). A
//! frame with statistics has each cell count the quads it owns (from its
//! window's first sample to the next cell's): the sense pass every cell
//! but the fix-up's, the fix-up its cells from the corrected samples, into
//! the slot and the band copies the statistics pass then adds up. S6 and
//! the tail are unchanged, and no sensor plane exists. The fix-up sums a
//! cell's four lanes with subgroup shuffles, so the pass asks the device
//! for them and checks once, at creation, that a workgroup's lanes 4k to
//! 4k+3 share a subgroup quad; a device that fails refuses the stream.
//! Every other stream runs [`Front::Passes`]: the plane, statistics and S5
//! passes.

use std::ops::Range;

use hyprnux_camera_stack_gpu::{
    Binding, BufferId, BufferMemory, BufferSpec, ComputeDevice, GpuError, ImportedBuffer, InFlight,
    Kernel, KernelCompletion, KernelPass, OwnedBytes, PassLayout, PipelineCode, Step,
};
use serde::Serialize;

use crate::cpu::temporal::StateCopy;
use crate::cpu::{OpponentPlanes, TemporalClock, TemporalOutcome, TemporalState};
use crate::kernels::{
    pass_kernels, pass_specs, plane_spec, s5_spec, s6_spec, tail_spec, NotBuilt, CHUNK_OUTPUTS,
    COPY_WORDS, E_MAX, MAX_TAPS, REDUCE_CELLS,
};
use crate::layout::{LayoutError, Packing, RawLayout, Rect};
use crate::output::{OutputFormat, OutputLayout};
use crate::params::{
    dpc_rows, word, BandParams, FrameParams, ParamBlock, ParamError, ParamInputs, SensorConfig,
    StageParams, TemporalFrame, DPC_BANDS, PARAM_WORDS,
};
use crate::plan::{EntryPoint, Plan, DEMOSAIC_HALO, WORKGROUP_INVOCATIONS};
use crate::sensor_pass::{
    band_ranges, read_defects, read_defects_into, read_stats, read_stats_into, stats_header,
    GpuDefects, SensorCut, SensorOffsets, SensorPassError, SensorTables, Unit, RING_SLOTS,
};
use crate::spec;
use crate::stats::{SlotError, SlotHeader, SlotShape, StatsSlot, HEADER_WORDS};
use crate::stream::{
    spatial_weights, AxisWeights, OutputNoise, StreamConfig, StreamTables, Transfer, LUT_ENTRIES,
    SPATIAL_TAPS,
};
use crate::tables::{DefectMap, FoldTables, GainGrid, NoiseAtGain, DEFAULT_GRID_NODES};
use crate::tone::ToneCurve;

/// Output pixels an S5 tile owns, per axis: its chunks are cut inside it
/// ([`crate::abi::fmem`]).
pub use crate::abi::fmem::{OWN_H as OWN_HEIGHT, OWN_W as OWN_WIDTH};
use crate::abi::fmem::{S6_TILE, TAIL_TILE};

/// The output tables' header past the sensor tables' (each a table's first
/// word, or a value where noted), and the chunk entries' shape (defined in
/// [`crate::abi`], with the WGSL's).
pub use crate::abi::output_table as table;

/// Workgroup-equivalents one chunk costs beyond its span (its barriers and
/// its copy-out), for the choice of the chunk sizes.
const CHUNK_OVERHEAD: u64 = 1024;

/// The pass's bindings: the sensor domain's (0-5), the sensor plane, the
/// band copies, the temporal state, the output and the S5 planes.
const BINDINGS: u32 = 11;
/// Push constant words of every kernel (`kernels/isp_*.wgsl`,
/// [`crate::abi::push`]).
const PUSH_WORDS: u32 = crate::abi::push::WORDS;

/// Where the sensor plane lives (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PlaneHome {
    /// A buffer of its own, from word 0.
    Own(BufferId),
    /// The back copy of the temporal state.
    State,
    /// None: the sense front has no plane (binding 6 names the state
    /// buffer, which its kernels do not declare).
    None,
}

/// Words of one temporal-state copy for an output of `w`x`h`: luma two a
/// word, chroma one cell a word, ages four a word in rows of ⌈(w/2)/4⌉.
/// (`IspPass::new` lays the copy out in that order.)
fn state_copy_words(w: u32, h: u32) -> usize {
    let state_luma = w as usize * h as usize / 2;
    let state_chroma = (w as usize / 2) * (h as usize / 2);
    let age_rows = (w as usize / 2).div_ceil(4) * (h as usize / 2);
    state_luma + state_chroma + age_rows
}

/// Words of the sensor plane over `rect` (two halves a word).
fn plane_words_of(rect: Rect) -> u64 {
    u64::from(rect.width) * u64::from(rect.height)
        / u64::from(crate::abi::plane_half::SAMPLES_PER_WORD)
}

/// Whether a plane of `plane_words` lives in the back state copy of
/// `copy_words`.
fn plane_in_state(plane_words: u64, copy_words: usize) -> bool {
    plane_words <= copy_words as u64
}
/// The layout the ISP pass's kernels are built against, for a ring of
/// `slots` and a stream's `front`: its bindings and push constants, the
/// driver's subgroup size, subgroup arithmetic, subgroup shuffles on the
/// sense front, one stage stamp per pass.
pub fn pass_layout(slots: usize, front: Front) -> PassLayout {
    PassLayout {
        bindings: BINDINGS,
        push_constant_words: PUSH_WORDS,
        slots,
        subgroup_size: None,
        subgroup_arithmetic: true,
        subgroup_shuffle: front == Front::Sense,
        stage_stamps: PASSES.len() as u32,
    }
}

/// One pass's memory traffic per frame, from the buffers it touches [a
/// count, not a hardware counter]: each buffer once per direction at its
/// size, the raw input as the sensor tiles load it (their halos included),
/// the intermediates (sensor plane, band copies, S5 planes, temporal state)
/// included; the parameter block, the tables and the defect list (a few
/// KB) left out.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PassBytes {
    pub pass: &'static str,
    pub read: u64,
    pub written: u64,
}

/// The passes of a frame, in order: one kernel each ([`pass_specs`]),
/// one stage stamp after each.
pub const PASSES: [&str; 5] = ["plane", "stats", "s5", "s6", "s7-s8"];
/// The sense front's passes ([`Front::Sense`]): in place of the plane pass
/// and S5.
pub const SENSE_PASS: &str = "sense";
pub const SENSE_FIX_PASS: &str = "sense-fix";
/// Samples per axis of a sense cell's window.
const SENSE_WINDOW: u32 = 6;

/// What runs before S6 (see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Front {
    /// The plane pass, the statistics pass and S5.
    Passes,
    /// The sense pass and its fix-up, then the statistics pass.
    Sense,
}

/// The front of a stream ([`IspStream`]'s layout, plan, sensor
/// configuration, and whether it has a static defect map): the sense
/// front when it admits the stream, else the passes and why the sense
/// front refuses it.
pub fn front_of(
    layout: &RawLayout,
    plan: &Plan,
    sensor: &SensorConfig,
    has_map: bool,
) -> (Front, Option<String>) {
    match sense_admission(layout, plan, sensor, has_map) {
        Ok(_) => (Front::Sense, None),
        Err(e) => (Front::Passes, Some(e.to_string())),
    }
}

/// The standard sizes the daemon offers inside a sensor's active area,
/// largest first (decision e: 1280x720 the default). Each is reached by
/// the rule for its step, a resampling of the whole picture, never a crop
/// (3840x2160 at s = 321/320 on the OV08X40).
pub const STANDARD_SIZES: [(u32, u32); 11] = [
    (3840, 2160),
    (1920, 1080),
    (1440, 1080),
    (1280, 960),
    (1280, 720),
    (1024, 768),
    (960, 540),
    (854, 480),
    (640, 480),
    (640, 360),
    (320, 240),
];

/// The OV08X40's full image: its active area.
pub const OV08X40_FULL_IMAGE: (u32, u32) = (3852, 2176);

/// The sizes the daemon offers on the OV08X40: its full image first, then
/// the standard sizes ([`STANDARD_SIZES`]), largest first.
pub const OFFERED_SIZES: [(u32, u32); 12] = {
    let mut sizes = [OV08X40_FULL_IMAGE; 12];
    let mut i = 0;
    while i < STANDARD_SIZES.len() {
        sizes[i + 1] = STANDARD_SIZES[i];
        i += 1;
    }
    sizes
};

/// The formats the daemon offers for every size.
pub const OFFERED_FORMATS: [OutputFormat; 5] = [
    OutputFormat::Nv12,
    OutputFormat::I420,
    OutputFormat::Yuy2,
    OutputFormat::Bgra,
    OutputFormat::P010,
];

/// One row of [`admission_table`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Admission {
    pub size: (u32, u32),
    pub format: OutputFormat,
    /// The front the stream runs, or `None` when it is refused.
    pub front: Option<Front>,
    /// On the passes front, why the sense front refuses the stream; on a
    /// refused stream, why it is refused; `None` on the sense front.
    pub reason: Option<String>,
}

/// Every offered size and format on `layout` ([`OFFERED_SIZES`],
/// [`OFFERED_FORMATS`]): the front `front_of` gives it with the daemon's
/// sensor configuration and a defect map, or why the stream is refused (no
/// plan, no tables, a host-side limit of [`IspPass::new`], a kernel not
/// built). No device is used: a device can still refuse an admitted
/// stream (its limits, the sense front's lane order).
pub fn admission_table(layout: &RawLayout) -> Vec<Admission> {
    let sensor = SensorConfig::default();
    let mut rows = Vec::with_capacity(OFFERED_SIZES.len() * OFFERED_FORMATS.len());
    for &(w, h) in &OFFERED_SIZES {
        let request = crate::plan::PlanRequest::new(w, h);
        let plan = crate::quad_field::stream_plan(layout, &request, &sensor, true);
        for format in OFFERED_FORMATS {
            let row = |front, reason| Admission {
                size: (w, h),
                format,
                front,
                reason,
            };
            let plan = match &plan {
                Ok(plan) => plan,
                Err(e) => {
                    rows.push(row(None, Some(format!("no plan: {e}"))));
                    continue;
                }
            };
            let (front, why) = front_of(layout, plan, &sensor, true);
            let config = StreamConfig {
                format,
                ..StreamConfig::default()
            };
            let admitted = StreamTables::new(layout, plan, config)
                .map_err(|e| format!("no tables: {e}"))
                .and_then(|tables| {
                    host_cut(layout, plan, &tables).map_err(|e| e.to_string())?;
                    pass_kernels(&pass_specs(
                        front,
                        plane_spec(layout, plan, &sensor, true),
                        s5_spec(layout, plan.entry, &tables.config),
                        s6_spec(&tables.config),
                        tail_spec(&tables.config),
                    ))
                    .map_err(|e| e.to_string())
                });
            rows.push(match admitted {
                Ok(_) => row(Some(front), why),
                Err(e) => row(None, Some(e)),
            });
        }
    }
    rows
}

/// What the sense front needs of an admitted stream: its fold tables, the
/// raw rows its windows span, and its cells' windows' first samples per
/// axis.
struct SenseAdmission {
    fold: FoldTables,
    rows: u32,
    starts: (Vec<u32>, Vec<u32>),
}

/// Admits a stream to the sense front, or says why not: a colour reduce
/// plan at Block4 from CSI-2 RAW10 whose defect ring stays inside the
/// active area ([`sense_tables`]), static (with a map) and dynamic defect
/// correction, and statistics it counts exactly ([`sense_stats_admits`]).
fn sense_admission(
    layout: &RawLayout,
    plan: &Plan,
    sensor: &SensorConfig,
    has_map: bool,
) -> Result<SenseAdmission, IspPassError> {
    let (fold, rows) = sense_tables(layout, plan)?;
    if !(sensor.dpc_static && sensor.dpc_dynamic && has_map) {
        return Err(IspPassError::Limit(
            "the sense front needs static (with a map) and dynamic defect correction".into(),
        ));
    }
    let starts = |axis: &crate::tables::FoldAxis| {
        (0..axis.outputs() / 2)
            .map(|c| axis.entry(2 * c, 0).map_or(0, |e| e.first))
            .collect()
    };
    let starts = (starts(&fold.x), starts(&fold.y));
    if sensor.stats {
        sense_stats_admits(&starts, &plan.window)?;
    }
    Ok(SenseAdmission { fold, rows, starts })
}

/// The sense front's kernels and cut.
#[derive(Debug, Clone)]
struct SenseFront {
    kernel: usize,
    fix_kernel: usize,
    /// The shading planes' first word in the tables (the motif after them).
    shading: usize,
    /// Workgroup columns and rows (crate::abi::size::SENSE_COLUMNS cells by
    /// SENSE_ROWS).
    groups: (u32, u32),
    /// The raw bytes it reads: the rows its windows span, whole.
    raw_bytes: u64,
    /// The cells' windows' first samples per axis.
    starts: (Vec<u32>, Vec<u32>),
    /// The fix-up's list's first word in the map's buffer, and its cells.
    list_at: usize,
    listed: u32,
    /// The sense pass's workgroup rows per band copy of the statistics.
    rows_per_copy: u32,
}

impl SenseFront {
    /// The cells whose window holds a sample of `map`, as cy·cells_x + cx,
    /// ascending and each once, then the bitmap of those cells (bit
    /// `cell & 31` of word `cell / 32`). Built from the map's own list of
    /// pixels ([`DefectMap::points`]), so the cost follows the pixels, not
    /// the map's words.
    fn mapped_list(&self, map: &DefectMap) -> (Vec<u32>, Vec<u32>) {
        let (xs, ys) = &self.starts;
        let windows = |starts: &[u32], v: u32| {
            starts.partition_point(|&s| s + SENSE_WINDOW <= v)..starts.partition_point(|&s| s <= v)
        };
        let mut bits = vec![0u32; self.cells().div_ceil(32)];
        for &(x, y) in map.points() {
            for cy in windows(ys, y) {
                for cx in windows(xs, x) {
                    let cell = cy * xs.len() + cx;
                    bits[cell / 32] |= 1 << (cell % 32);
                }
            }
        }
        let mut cells = Vec::new();
        for (k, &word) in (0u32..).zip(&bits) {
            let mut rest = word;
            while rest != 0 {
                cells.push(32 * k + rest.trailing_zeros());
                rest &= rest - 1;
            }
        }
        (cells, bits)
    }

    /// The cell rows whose window meets the dynamic test's `rows`
    /// ([`crate::params::dpc_rows`]): the first, and how many.
    fn band_rows(&self, rows: Range<u32>) -> (u32, u32) {
        let ys = &self.starts.1;
        let first = ys.partition_point(|&s| s + SENSE_WINDOW <= rows.start);
        let end = ys.partition_point(|&s| s < rows.end);
        (first as u32, end.saturating_sub(first) as u32)
    }

    /// The cells.
    fn cells(&self) -> usize {
        self.starts.0.len() * self.starts.1.len()
    }

    /// Writes `map`'s cell list into the map's buffer (`pass`'s `buffer`),
    /// then its bitmap (bit `cell & 31` of word `cell / 32` after the
    /// list's room: the cells the sense pass leaves to the fix-up).
    fn write_list(
        &mut self,
        pass: &KernelPass<'_, '_>,
        buffer: BufferId,
        map: &DefectMap,
    ) -> Result<(), IspPassError> {
        let (cells, bits) = self.mapped_list(map);
        self.listed = cells.len() as u32;
        pass.write(buffer, self.list_at, &[self.listed])?;
        pass.write(buffer, self.list_at + 1, &cells)?;
        pass.write(buffer, self.list_at + 1 + self.cells(), &bits)?;
        Ok(())
    }
}

/// Checks once that the device keeps the sense fix-up's lane order (see
/// `kernels/isp_sense.wgsl`, `lane_check`): one workgroup of the fix-up
/// `kernel` on `bindings` (the pass's own buffers in slot 0, which a frame
/// binds again with its input), where each lane counts itself in word 0 of
/// `defects` when its subgroup shuffles reach lanes lid^1 and lid^2. Every
/// lane must count; else the stream is refused.
fn check_lane_order<'p, 'd>(
    pass: &mut KernelPass<'p, 'd>,
    bindings: &[Binding<'p, 'd>],
    defects: BufferId,
    kernel: usize,
) -> Result<(), IspPassError> {
    pass.bind(0, bindings)?;
    let program = [
        Step::Barrier,
        Step::Clear {
            buffer: defects,
            first: 0,
            words: 1,
            value: 0,
        },
        Step::Kernel(kernel),
        Step::Dispatch {
            push: vec![0, crate::abi::push::SENSE_LANE_CHECK, 0],
            groups: [1, 1, 1],
        },
        Step::Stamp,
    ];
    let in_flight = pass.submit(0, &program)?;
    pass.complete(in_flight)?;
    let mut lanes = [0u32];
    pass.read(defects, 0, &mut lanes)?;
    if lanes[0] != WORKGROUP_INVOCATIONS {
        return Err(IspPassError::LaneOrder {
            lanes: lanes[0],
            want: WORKGROUP_INVOCATIONS,
        });
    }
    Ok(())
}

/// Whether the sense front can count `window`'s statistics exactly with
/// cells at `starts` (see `kernels/isp_sense.wgsl`): per axis a cell owns
/// samples of its window only, the cells' owned samples cover the window,
/// a cell's quads lie in at most two zones, and a workgroup's zones take
/// distinct slots (eight zone columns, two zone rows).
fn sense_stats_admits(
    starts: &(Vec<u32>, Vec<u32>),
    window: &crate::plan::StatsWindow,
) -> Result<(), IspPassError> {
    use crate::abi::size::{SENSE_COLUMNS, SENSE_ROWS};
    let limit = |what: String| IspPassError::Limit(format!("the sense front's statistics: {what}"));
    if window.phase_sums {
        return Err(limit("no per-phase sums".into()));
    }
    let r = window.rect;
    for (name, starts, (w0, w1), (zones, quads), (group, slots)) in [
        (
            "x",
            &starts.0,
            (r.x, r.right()),
            (window.zones_x, window.quads_x),
            (SENSE_COLUMNS, 8),
        ),
        (
            "y",
            &starts.1,
            (r.y, r.bottom()),
            (window.zones_y, window.quads_y),
            (SENSE_ROWS, 2),
        ),
    ] {
        let (Some(&s0), Some(&last)) = (starts.first(), starts.last()) else {
            return Err(limit(format!("{name}: no cells")));
        };
        if s0 > w0 || last + SENSE_WINDOW < w1 {
            return Err(limit(format!("{name}: the cells miss part of the window")));
        }
        let zone = |s: u32| (s - w0) / 2 * zones / quads;
        let mut zones_of = Vec::with_capacity(starts.len());
        for (i, &s) in starts.iter().enumerate() {
            let next = starts.get(i + 1).copied().unwrap_or(s + SENSE_WINDOW);
            let first = s.max(w0);
            let end = next.min(w1).max(first);
            if end > s + SENSE_WINDOW {
                return Err(limit(format!(
                    "{name}: cell {i} owns samples past its window"
                )));
            }
            let zones = (end > first).then(|| (zone(first), zone(end - 2)));
            if zones.is_some_and(|(lo, hi)| hi > lo + 1) {
                return Err(limit(format!("{name}: cell {i} spans more than two zones")));
            }
            zones_of.push(zones);
        }
        for (g, chunk) in zones_of.chunks(group as usize).enumerate() {
            let owned = chunk.iter().flatten();
            let lo = owned.clone().map(|z| z.0).min();
            if let (Some(lo), Some(hi)) = (lo, owned.map(|z| z.1).max()) {
                if hi - lo >= slots {
                    return Err(limit(format!(
                        "{name}: workgroup {g} spans {} zones",
                        hi - lo + 1
                    )));
                }
            }
        }
    }
    Ok(())
}

/// The sense front's fold tables (Block4 only, see
/// `kernels/isp_sense.wgsl`) on the default grid shape, and the raw rows
/// its windows span. The kernel takes every weight and share as one half
/// (Block4's two equal taps per parity, two equal parities per output), so
/// the tables are checked for it; its defect correction reads two samples
/// around each window with no reflection and spans at most two grid cells
/// per axis, so those are checked too.
fn sense_tables(layout: &RawLayout, plan: &Plan) -> Result<(FoldTables, u32), IspPassError> {
    let limit = |what: String| IspPassError::Limit(format!("the sense front: {what}"));
    let axes = plan
        .tables
        .as_ref()
        .filter(|_| plan.entry == EntryPoint::IspReduce)
        .ok_or_else(|| limit("needs a reduce plan".into()))?;
    if layout.packing() != Packing::Csi2Raw10 || layout.cfa().is_mono() {
        return Err(limit("needs a Bayer CSI-2 RAW10 layout".into()));
    }
    let grid =
        GainGrid::identity(0, layout.width(), layout.height()).map_err(|e| limit(e.to_string()))?;
    let fold = FoldTables::new(axes, &grid).map_err(|e| limit(e.to_string()))?;
    let (nx, ny) = DEFAULT_GRID_NODES;
    let active = layout.active();
    let mut rows = 0;
    for (name, axis, size, nodes, active) in [
        ("x", &fold.x, layout.width(), nx, active.x..active.right()),
        ("y", &fold.y, layout.height(), ny, active.y..active.bottom()),
    ] {
        if size / (nodes - 1) < 10 {
            return Err(limit(format!("{name}: grid cells under 10 samples")));
        }
        for o in 0..axis.outputs() {
            let half = crate::tables::Q12_ONE / 2;
            let first = |o: u32, q: u32| {
                axis.entry(o, q)
                    .filter(|e| e.count == 2 && e.share == half && e.weights == [half, half])
                    .map(|e| e.first)
            };
            let block4 = match (first(o & !1, 0), first(o, 0), first(o, 1)) {
                (Some(cell), Some(f0), Some(f1)) => {
                    cell % 2 == 0
                        && f0 == cell + 2 * (o & 1)
                        && f1 == f0 + 1
                        && cell + SENSE_WINDOW <= size
                }
                _ => false,
            };
            if !block4 {
                return Err(limit(format!("{name} output {o} is not Block4")));
            }
        }
        let span = |o: u32| axis.entry(o, 0).map_or(0, |e| e.first);
        let (first, end) = (span(0), span(axis.outputs() - 2) + SENSE_WINDOW);
        if first < active.start + 2 || end + 2 > active.end {
            return Err(limit(format!(
                "{name}: the defect ring leaves the active area"
            )));
        }
        rows = end - first;
    }
    Ok((fold, rows))
}
/// The pass's cut of the frame, for reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct IspCut {
    /// Taps per sensor tile and axis (the raw region adds the defect
    /// distance each side).
    pub sensor_tile: (u32, u32),
    /// Sensor tiles per axis: the plane kernel's workgroups.
    pub sensor_tiles: (u32, u32),
    /// The widest and tallest raw region a sensor tile loads.
    pub sensor_raw: (u32, u32),
    /// Raw samples the plane pass loads per frame, all tiles.
    pub raw_samples: u64,
    /// Sensor tile rows per band copy of the statistics, and the copies.
    pub rows_per_copy: u32,
    pub copies: u32,
    /// Outputs per S5 chunk and axis.
    pub chunk: (u32, u32),
    /// S5 chunk columns and rows: the S5 kernel's workgroups.
    pub chunks: (u32, u32),
    /// S6's tiles per axis: its workgroups.
    pub s6_tiles: (u32, u32),
    /// Output tiles per axis: the tail's workgroups.
    pub tiles: (u32, u32),
    /// Words of the sensor plane (0 on the sense front) and of the S5
    /// planes.
    pub plane_words: u64,
    pub s5_words: u64,
}

/// What a pass refuses.
#[derive(Debug, thiserror::Error)]
pub enum IspPassError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Param(#[from] ParamError),
    #[error(transparent)]
    Slot(#[from] SlotError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    Sensor(#[from] SensorPassError),
    #[error(transparent)]
    NotBuilt(#[from] NotBuilt),
    #[error("the plan exceeds the ISP kernels' limits: {0}")]
    Limit(String),
    #[error("the {0} is not the stream's")]
    Size(&'static str),
    #[error("{bands} bands for {rows} tile rows")]
    Bands { bands: u32, rows: u32 },
    #[error("slot {slot} of {RING_SLOTS} does not exist")]
    NoSuchSlot { slot: usize },
    #[error("slot {slot} is not ready: {missing}")]
    NotReady { slot: usize, missing: &'static str },
    #[error("slot {pending}'s frame is not finished")]
    Unfinished { pending: usize },
    #[error("an output of {got} bytes for a {want}-byte frame")]
    OutputSize { got: usize, want: u64 },
    #[error("slot {slot}'s output is a bound buffer: its consumer reads it")]
    OutputBound { slot: usize },
    #[error("a read-only import cannot be an output")]
    OutputReadOnly,
    #[error("the stream was built without a defect map")]
    NoDefectMap,
    #[error(
        "the device's subgroups break the sense front's lane order: {lanes} of {want} \
         lanes found lanes lid^1 and lid^2 in their subgroup quad"
    )]
    LaneOrder { lanes: u32, want: u32 },
}

/// What a finished frame did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finish {
    Done(TemporalOutcome),
    /// Corrupt with a valid state: submit the slot again (it now repeats
    /// the state), complete it, and finish it again.
    Rerun,
}

/// One stream's configuration.
#[derive(Debug, Clone, Copy)]
pub struct IspStream<'a> {
    pub layout: &'a RawLayout,
    pub plan: &'a Plan,
    /// The stream's tables (`StreamTables::new` of the same layout and
    /// plan).
    pub tables: &'a StreamTables,
    pub sensor: SensorConfig,
    pub static_map: Option<&'a DefectMap>,
    /// Row bands per frame: dispatches of each pass.
    pub bands: u32,
    /// The temporal state and S5's planes host-visible, for a bench that
    /// seeds the state from the CPU's ([`IspPass::seed_state`]) or reads
    /// them back ([`IspPass::read_ages`], [`IspPass::read_state`],
    /// [`IspPass::read_s5`], [`IspPass::read_s5_records`]); device-local
    /// otherwise.
    pub host_state: bool,
}

/// One axis of the output tiles, as the chunk cut needs it.
struct ChunkAxis<'a> {
    name: &'static str,
    outputs: u32,
    own: u32,
    weights: &'a AxisWeights,
}

/// One axis cut at one chunk size: the chunk list's words and its sizes.
struct AxisCut {
    size: u32,
    words: Vec<u32>,
    chunks: u32,
    max_span: u32,
    max_outputs: u32,
    span_sum: u64,
}

impl ChunkAxis<'_> {
    fn cut(&self, size: u32) -> Result<AxisCut, String> {
        let name = self.name;
        let mut cut = AxisCut {
            size,
            words: Vec::new(),
            chunks: 0,
            max_span: 0,
            max_outputs: 0,
            span_sum: 0,
        };
        for x0 in (0..self.outputs).step_by(self.own as usize) {
            let x1 = (x0 + self.own).min(self.outputs);
            for a in (x0..x1).step_by(size as usize) {
                let b = (a + size).min(x1);
                let (lo, hi) = self
                    .weights
                    .span(a..b)
                    .ok_or_else(|| format!("{name} axis: outputs {a}..{b} have no taps"))?;
                cut.words.extend_from_slice(&[a, b, lo, hi]);
                cut.chunks += 1;
                cut.max_span = cut.max_span.max(hi - lo);
                cut.max_outputs = cut.max_outputs.max(b - a);
                cut.span_sum += u64::from(hi - lo + 2 * DEMOSAIC_HALO);
            }
        }
        Ok(cut)
    }

    /// Every even chunk size up to the tile, cut; the sizes that fail are
    /// dropped, the first failure kept for the error.
    fn cuts(&self) -> (Vec<AxisCut>, Option<String>) {
        let mut cuts = Vec::new();
        let mut first_error = None;
        for size in (2..=self.own).step_by(2) {
            match self.cut(size) {
                Ok(cut) => cuts.push(cut),
                Err(e) => {
                    first_error.get_or_insert(e);
                }
            }
        }
        (cuts, first_error)
    }
}

/// The cheapest pair of axis cuts within every limit of the build.
fn choose_chunks(
    x: &ChunkAxis<'_>,
    y: &ChunkAxis<'_>,
    full: bool,
) -> Result<(AxisCut, AxisCut), IspPassError> {
    let (xs, x_error) = x.cuts();
    let (ys, y_error) = y.cuts();
    let mut best: Option<(u64, usize, usize)> = None;
    for (i, cx) in xs.iter().enumerate() {
        for (j, cy) in ys.iter().enumerate() {
            let fits = if full {
                let ext = u64::from(cx.max_span + 2 * DEMOSAIC_HALO)
                    * u64::from(cy.max_span + 2 * DEMOSAIC_HALO);
                ext <= u64::from(E_MAX)
                    && u64::from(cx.max_span) * u64::from(cy.max_span) <= u64::from(E_MAX / 2)
                    && cx.max_outputs * cy.max_outputs <= CHUNK_OUTPUTS
            } else {
                (cx.max_outputs / 2) * (cy.max_outputs / 2) <= REDUCE_CELLS
            };
            if !fits {
                continue;
            }
            let runs = u64::from(cx.chunks) * u64::from(cy.chunks);
            let mut cost = runs * CHUNK_OVERHEAD;
            if full {
                cost += cx.span_sum * cy.span_sum;
            }
            if best.is_none_or(|(c, _, _)| cost < c) {
                best = Some((cost, i, j));
            }
        }
    }
    let Some((_, i, j)) = best else {
        let why = [x_error, y_error]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>()
            .join("; ");
        return Err(IspPassError::Limit(format!(
            "no chunk sizes fit ({} x sizes, {} y sizes{}{})",
            xs.len(),
            ys.len(),
            if why.is_empty() { "" } else { "; " },
            why
        )));
    };
    let mut xs = xs;
    let mut ys = ys;
    Ok((xs.swap_remove(i), ys.swap_remove(j)))
}

/// What [`IspPass::new`] cuts on the host before any device call: the
/// chunks per axis, the tail's and S6's tiles, the sensor tiles.
struct HostCut {
    cut_x: AxisCut,
    cut_y: AxisCut,
    tiles: (u32, u32),
    s6_tiles: (u32, u32),
    sensor: SensorCut,
}

/// The host-side checks and cuts of a stream (everything [`IspPass::new`]
/// refuses before it touches the device, the row bands aside).
fn host_cut(
    layout: &RawLayout,
    plan: &Plan,
    tables: &StreamTables,
) -> Result<HostCut, IspPassError> {
    let (w, h) = plan.output;
    if !w.is_multiple_of(2) || !h.is_multiple_of(2) || w == 0 || h == 0 {
        return Err(IspPassError::Limit(format!(
            "an output of {w}x{h} is not even"
        )));
    }
    if (tables.output.width(), tables.output.height()) != (w, h)
        || (tables.x.outputs(), tables.y.outputs()) != (w, h)
    {
        return Err(IspPassError::Size("stream tables' output"));
    }
    let full = plan.entry == EntryPoint::IspFull;
    let phases = if full { 1 } else { 2 };
    if tables.x.phases() != phases || tables.y.phases() != phases {
        return Err(IspPassError::Limit(
            "the weights' phases are not the entry point's".into(),
        ));
    }
    if tables.x.max_taps() > MAX_TAPS || tables.y.max_taps() > MAX_TAPS {
        return Err(IspPassError::Limit(format!(
            "{} x {} taps exceed {MAX_TAPS}",
            tables.x.max_taps(),
            tables.y.max_taps()
        )));
    }
    if tables.lut.len() != LUT_ENTRIES {
        return Err(IspPassError::Size("tone table"));
    }
    let axis_x = ChunkAxis {
        name: "x",
        outputs: w,
        own: OWN_WIDTH,
        weights: &tables.x,
    };
    let axis_y = ChunkAxis {
        name: "y",
        outputs: h,
        own: OWN_HEIGHT,
        weights: &tables.y,
    };
    let (cut_x, cut_y) = choose_chunks(&axis_x, &axis_y, full)?;
    let tiles = (w.div_ceil(TAIL_TILE), h.div_ceil(TAIL_TILE));
    let s6_tiles = (w.div_ceil(S6_TILE), h.div_ceil(S6_TILE));
    let sensor = SensorCut::new(layout, plan)?;
    let too_many = [sensor.tiles, (cut_x.chunks, cut_y.chunks), s6_tiles, tiles]
        .iter()
        .any(|&(x, y)| x > 65_535 || y > 65_535);
    if too_many {
        return Err(IspPassError::Limit(
            "too many workgroups for one dispatch".into(),
        ));
    }
    Ok(HostCut {
        cut_x,
        cut_y,
        tiles,
        s6_tiles,
        sensor,
    })
}

/// One slot's buffers and what it holds.
#[derive(Debug, Clone, Copy)]
struct IspSlot {
    params: BufferId,
    tables: BufferId,
    stats: BufferId,
    defects: BufferId,
    /// The pass's own output buffer; `None` on a pass made for bound
    /// outputs ([`IspPass::with_bound_outputs`]).
    output: Option<BufferId>,
    tables_grid: Option<(u32, u32, u32)>,
    frame: Option<FrameParams>,
    /// S6's decision as the parameter block holds it.
    temporal: Option<TemporalFrame>,
    /// Submitted and not yet finished.
    submitted: bool,
    /// Prepared or submitted, and not finished.
    pending: bool,
    /// The slot's descriptors name its input and an output.
    bound: bool,
    /// The slot's tone table is older than the pass's
    /// ([`IspPass::set_tone`]): [`IspPass::prepare`] writes it.
    tone_stale: bool,
    /// The slot's spatial weights are older than the pass's
    /// ([`IspPass::set_spatial`]): [`IspPass::prepare`] writes them.
    spatial_stale: bool,
}

/// The CFA positions word: where R, Gr, Gb and B sit (the CPU
/// reference's order), mono, and whether the sensor has a 4-cell grid.
fn positions_word(layout: &RawLayout) -> u32 {
    let cfa = layout.cfa();
    let mut pos = [0u32, 1, 2, 3];
    if !cfa.is_mono() {
        for p in 0..4 {
            if let Some(c) = cfa.channel(p) {
                pos[c.index()] = p as u32;
            }
        }
    }
    let mut word = pos[0] | (pos[1] << 2) | (pos[2] << 4) | (pos[3] << 6);
    if cfa.is_mono() {
        word |= table::POS_MONO;
    }
    if layout.quad().is_some() {
        word |= table::POS_QUAD;
    }
    word
}

fn f32_words(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The ISP of one stream on the GPU (see the module documentation).
pub struct IspPass<'p, 'd> {
    pass: KernelPass<'p, 'd>,
    layout: RawLayout,
    plan: Plan,
    tables: StreamTables,
    tables_words: Vec<u32>,
    /// Where the tone table sits in `tables_words`.
    lut_at: usize,
    sensor: SensorConfig,
    shape: SlotShape,
    bands: Vec<Range<u32>>,
    offsets: SensorOffsets,
    sensor_cut: SensorCut,
    cut: IspCut,
    map: BufferId,
    state: BufferId,
    plane: PlaneHome,
    copies: BufferId,
    s5: BufferId,
    slots: Vec<IspSlot>,
    /// Each slot's input ([`IspPass::bind_input`]) and bound output
    /// ([`IspPass::bind_output`]).
    inputs: Vec<Option<&'p ImportedBuffer<'d>>>,
    outputs: Vec<Option<&'p ImportedBuffer<'d>>>,
    clock: TemporalClock,
    /// The state copy S6 reads: 0 or 1.
    front: u32,
    /// Words of one state copy.
    state_copy: usize,
    /// The passes the last submitted program stamped, in stamp order.
    stamped: Vec<&'static str>,
    /// The plane kernel's specialization.
    plane_kernel: spec::Plane,
    /// The sense front, when it runs.
    sense: Option<SenseFront>,
    /// S5's, S6's and the tail's kernels.
    s5_kernel: usize,
    s6_kernel: usize,
    tail_kernel: usize,
}

/// The kernels of `stream`'s passes, in order, and what they come from:
/// the front it runs (the sense front when its sensor pass admits it, with
/// that admission) and the plane kernel's spec.
struct FrontKernels {
    admission: Option<SenseAdmission>,
    front: Front,
    plane: spec::Plane,
    kernels: Vec<Kernel>,
}

fn front_kernels(stream: &IspStream<'_>) -> Result<FrontKernels, IspPassError> {
    let (layout, plan, config) = (stream.layout, stream.plan, &stream.tables.config);
    let has_map = stream.static_map.is_some();
    let admission = sense_admission(layout, plan, &stream.sensor, has_map).ok();
    let front = if admission.is_some() {
        Front::Sense
    } else {
        Front::Passes
    };
    let plane = plane_spec(layout, plan, &stream.sensor, has_map);
    let kernels = pass_kernels(&pass_specs(
        front,
        plane,
        s5_spec(layout, plan.entry, config),
        s6_spec(config),
        tail_spec(config),
    ))?;
    Ok(FrontKernels {
        admission,
        front,
        plane,
        kernels,
    })
}

impl<'p, 'd> IspPass<'p, 'd> {
    /// The kernels and the layout [`Self::new`] creates its pipelines from
    /// for `stream`, with no GPU work: what [`KernelPass::prepare`] compiles
    /// into the device's pipeline cache ahead of the pass (a live rebuild
    /// compiles off the thread that builds it).
    pub fn pipelines(stream: &IspStream<'_>) -> Result<(Vec<Kernel>, PassLayout), IspPassError> {
        let FrontKernels { front, kernels, .. } = front_kernels(stream)?;
        Ok((kernels, pass_layout(RING_SLOTS, front)))
    }

    /// Checks `stream` against the kernels' limits, cuts the sensor tiles
    /// and the chunks, then creates the pipeline, the ring's buffers, the
    /// static map, the temporal state and the planes.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        stream: &IspStream<'_>,
    ) -> Result<Self, IspPassError> {
        Self::build(device, stream, true)
    }

    /// [`Self::new`] without the ring's own output buffers: each slot's
    /// last pass writes the buffer [`Self::bind_output`] names (a
    /// consumer's dma-buf or memfd, imported), so no output frame is copied
    /// and none is allocated twice. [`Self::read_output`] is refused.
    pub fn with_bound_outputs(
        device: &'d ComputeDevice<'d>,
        stream: &IspStream<'_>,
    ) -> Result<Self, IspPassError> {
        Self::build(device, stream, false)
    }

    fn build(
        device: &'d ComputeDevice<'d>,
        stream: &IspStream<'_>,
        own_outputs: bool,
    ) -> Result<Self, IspPassError> {
        let layout = *stream.layout;
        let plan = stream.plan;
        let tables = stream.tables;
        let rect = plan.sensor_rect;
        let (w, h) = plan.output;
        let HostCut {
            cut_x,
            cut_y,
            tiles,
            s6_tiles,
            sensor,
        } = host_cut(&layout, plan, tables)?;
        if stream.bands == 0 || stream.bands > tiles.1 {
            return Err(IspPassError::Bands {
                bands: stream.bands,
                rows: tiles.1,
            });
        }
        let FrontKernels {
            admission,
            front,
            plane: plane_kernel,
            kernels,
        } = front_kernels(stream)?;
        // Passes: plane, statistics, S5; sense: sense, fix-up, statistics;
        // then S6 and the tail.
        let (s6_kernel, tail_kernel) = (kernels.len() - 2, kernels.len() - 1);
        let s5_kernel = kernels.len() - 3;
        if kernels
            .iter()
            .any(|kernel| kernel.workgroup_size != [WORKGROUP_INVOCATIONS, 1, 1])
        {
            return Err(IspPassError::Limit(
                "the kernel's workgroup is not the planner's".into(),
            ));
        }
        if let Some(map) = stream.static_map {
            if (map.width(), map.height()) != (layout.width(), layout.height()) {
                return Err(IspPassError::Size("static map"));
            }
        }
        let bands = band_ranges(stream.bands, tiles.1);

        // The tables: the header, the sensor tables, then the stream's
        // constant tables, the gain grid last.
        let mut offsets = SensorOffsets::new(table::HEADER_WORDS, &layout, &sensor);
        let chunks_x = offsets.end;
        let chunks_y = chunks_x + cut_x.words.len();
        let weights_x = tables.x.to_words();
        let weights_y = tables.y.to_words();
        let weights_x_at = chunks_y + cut_y.words.len();
        let weights_y_at = weights_x_at + weights_x.len();
        let lut_at = weights_y_at + weights_y.len();
        let luma_at = lut_at + LUT_ENTRIES;
        let chroma_at = luma_at + SPATIAL_TAPS;
        // The sense front's fold entries, then room for each frame's
        // shading planes and motif (a node a word).
        let (nx, ny) = DEFAULT_GRID_NODES;
        let fold_x_at = chroma_at + SPATIAL_TAPS;
        let (fold_x, fold_y) = admission
            .as_ref()
            .map_or((&[][..], &[][..]), |a| (a.fold.x.words(), a.fold.y.words()));
        let fold_y_at = fold_x_at + fold_x.len();
        let shading_at = fold_y_at + fold_y.len();
        let shading_words = if admission.is_some() {
            4 * (nx * ny) as usize + 16
        } else {
            0
        };
        offsets.grid = shading_at + shading_words;
        let state_luma = w as usize * h as usize / 2;
        let state_chroma = (w as usize / 2) * (h as usize / 2);
        let state_copy = state_copy_words(w, h);
        let mut words = vec![0u32; offsets.words()];
        offsets.put_constant(&mut words, &layout, &sensor, stream.static_map.is_some())?;
        let header = [
            (table::CHUNKS_X, chunks_x),
            (table::CHUNKS_Y, chunks_y),
            (table::WEIGHTS_X, weights_x_at),
            (table::WEIGHTS_Y, weights_y_at),
            (table::TAPS_X, tables.x.max_taps() as usize),
            (table::TAPS_Y, tables.y.max_taps() as usize),
            (table::LUT, lut_at),
            (table::LUMA_WEIGHTS, luma_at),
            (table::CHROMA_WEIGHTS, chroma_at),
            (table::STATE_CHROMA, state_luma),
            (table::STATE_AGES, state_luma + state_chroma),
            (table::STATE_COPY, state_copy),
        ];
        // The map's words, then (sense) the fix-up's list: its count and
        // room for every cell.
        let map_words = stream.static_map.map_or(&[0u32][..], |map| map.words());
        let sense_header = admission.as_ref().map(|a| {
            [
                (table::FOLD_X, fold_x_at),
                (table::FOLD_Y, fold_y_at),
                (table::FOLD_STRIDE_X, a.fold.x.entry_words()),
                (table::FOLD_STRIDE_Y, a.fold.y.entry_words()),
                (table::SHADING, shading_at),
                (table::MOTIF, shading_at + 4 * (nx * ny) as usize),
                (table::FIX_CELLS, map_words.len()),
            ]
        });
        for (at, value) in header.into_iter().chain(sense_header.into_iter().flatten()) {
            words[at] = u32::try_from(value)
                .map_err(|_| IspPassError::Limit("a table offset exceeds u32".into()))?;
        }
        words[table::POSITIONS] = positions_word(&layout);
        let put = |words: &mut [u32], at: usize, values: &[u32]| {
            words[at..at + values.len()].copy_from_slice(values);
        };
        put(&mut words, chunks_x, &cut_x.words);
        put(&mut words, chunks_y, &cut_y.words);
        put(&mut words, fold_x_at, fold_x);
        put(&mut words, fold_y_at, fold_y);
        put(&mut words, weights_x_at, &weights_x);
        put(&mut words, weights_y_at, &weights_y);
        put(&mut words, lut_at, &f32_words(&tables.lut));
        put(&mut words, luma_at, &f32_words(&tables.luma_weights));
        put(&mut words, chroma_at, &f32_words(&tables.chroma_weights));

        let mut pass = KernelPass::with_kernels(device, &kernels, pass_layout(RING_SLOTS, front))?;
        let shape = SlotShape::from_window(&plan.window);
        let words_of = |n: u64| {
            usize::try_from(n)
                .map_err(|_| IspPassError::Limit("a buffer does not fit memory".into()))
        };
        let output_words = words_of(tables.output.size().div_ceil(4))?;
        let mut slots = Vec::with_capacity(RING_SLOTS);
        for _ in 0..RING_SLOTS {
            let params = pass.add_buffer(BufferSpec {
                words: PARAM_WORDS,
                memory: BufferMemory::HostWrite,
                clearable: false,
            })?;
            let tables = pass.add_buffer(BufferSpec {
                words: offsets.words(),
                memory: BufferMemory::HostWrite,
                clearable: false,
            })?;
            let stats = pass.add_buffer(BufferSpec {
                words: shape.words(),
                memory: BufferMemory::HostRead,
                clearable: true,
            })?;
            let defects = pass.add_buffer(BufferSpec {
                words: 1 + stream.sensor.list_capacity as usize,
                memory: BufferMemory::HostRead,
                clearable: true,
            })?;
            let output = if own_outputs {
                Some(pass.add_buffer(BufferSpec {
                    words: output_words,
                    memory: BufferMemory::HostRead,
                    clearable: false,
                })?)
            } else {
                None
            };
            slots.push(IspSlot {
                params,
                tables,
                stats,
                defects,
                output,
                tables_grid: None,
                frame: None,
                temporal: None,
                submitted: false,
                pending: false,
                bound: false,
                tone_stale: false,
                spatial_stale: false,
            });
        }
        let cells = (w / 2, h / 2);
        let list_words = if admission.is_some() {
            let cells = cells.0 as usize * cells.1 as usize;
            1 + cells + cells.div_ceil(32)
        } else {
            0
        };
        let map = pass.add_buffer(BufferSpec {
            words: map_words.len().max(1) + list_words,
            memory: BufferMemory::HostWrite,
            clearable: false,
        })?;
        pass.write(map, 0, map_words)?;
        let state = pass.add_buffer(BufferSpec {
            words: 2 * state_copy,
            memory: if stream.host_state {
                BufferMemory::HostRead
            } else {
                BufferMemory::Device
            },
            clearable: false,
        })?;
        let plane_words = match front {
            Front::Passes => plane_words_of(rect),
            Front::Sense => 0,
        };
        let s5_words = u64::from(crate::abi::s5::CELL_WORDS) * u64::from(w / 2) * u64::from(h / 2);
        let plane = if front == Front::Sense {
            PlaneHome::None
        } else if plane_in_state(plane_words, state_copy) {
            PlaneHome::State
        } else {
            PlaneHome::Own(pass.add_buffer(BufferSpec {
                words: words_of(plane_words)?,
                memory: BufferMemory::Device,
                clearable: false,
            })?)
        };
        let copies_buffer = pass.add_buffer(BufferSpec {
            words: (sensor.copies * COPY_WORDS) as usize,
            memory: BufferMemory::Device,
            clearable: true,
        })?;
        let s5 = pass.add_buffer(BufferSpec {
            words: words_of(s5_words)?,
            memory: if stream.host_state {
                BufferMemory::HostRead
            } else {
                BufferMemory::Device
            },
            clearable: false,
        })?;
        let mut sense = admission.map(|admission| {
            let groups = (
                cells.0.div_ceil(crate::abi::size::SENSE_COLUMNS),
                cells.1.div_ceil(crate::abi::size::SENSE_ROWS),
            );
            SenseFront {
                kernel: 0,
                fix_kernel: 1,
                shading: shading_at,
                groups,
                raw_bytes: u64::from(admission.rows) * u64::from(layout.stride()),
                starts: admission.starts,
                list_at: map_words.len(),
                listed: 0,
                rows_per_copy: groups.1.div_ceil(sensor.copies.max(1)),
            }
        });
        if let (Some(sense), Some(static_map)) = (sense.as_mut(), stream.static_map) {
            sense.write_list(&pass, map, static_map)?;
            check_lane_order(
                &mut pass,
                &[
                    Binding::Owned(slots[0].params),
                    Binding::Owned(slots[0].tables),
                    Binding::Owned(s5),
                    Binding::Owned(map),
                    Binding::Owned(slots[0].stats),
                    Binding::Owned(slots[0].defects),
                    Binding::Owned(state),
                    Binding::Owned(copies_buffer),
                    Binding::Owned(state),
                    // The lane check writes no output: with bound outputs,
                    // any buffer of the pass fills the binding.
                    Binding::Owned(slots[0].output.unwrap_or(state)),
                    Binding::Owned(s5),
                ],
                slots[0].defects,
                sense.fix_kernel,
            )?;
        }
        let cut = IspCut {
            sensor_tile: sensor.size,
            sensor_tiles: sensor.tiles,
            sensor_raw: sensor.raw,
            raw_samples: sensor.raw_samples,
            rows_per_copy: sensor.rows_per_copy,
            copies: sensor.copies,
            chunk: (cut_x.size, cut_y.size),
            chunks: (cut_x.chunks, cut_y.chunks),
            s6_tiles,
            tiles,
            plane_words,
            s5_words,
        };
        Ok(Self {
            pass,
            layout,
            plan: plan.clone(),
            tables: tables.clone(),
            tables_words: words,
            lut_at,
            sensor: stream.sensor,
            shape,
            bands,
            offsets,
            sensor_cut: sensor,
            cut,
            map,
            state,
            plane,
            copies: copies_buffer,
            s5,
            slots,
            inputs: vec![None; RING_SLOTS],
            outputs: vec![None; RING_SLOTS],
            clock: TemporalClock::default(),
            front: 0,
            state_copy,
            stamped: Vec::new(),
            plane_kernel,
            sense,
            s5_kernel,
            s6_kernel,
            tail_kernel,
        })
    }

    /// The front the stream runs (see the module documentation).
    pub fn front(&self) -> Front {
        if self.sense.is_some() {
            Front::Sense
        } else {
            Front::Passes
        }
    }

    fn slot(&self, slot: usize) -> Result<IspSlot, IspPassError> {
        self.slots
            .get(slot)
            .copied()
            .ok_or(IspPassError::NoSuchSlot { slot })
    }

    fn slot_mut(&mut self, slot: usize) -> Result<&mut IspSlot, IspPassError> {
        self.slots
            .get_mut(slot)
            .ok_or(IspPassError::NoSuchSlot { slot })
    }

    /// The row bands, as output tile rows (the other passes cut their rows
    /// into as many bands).
    pub fn bands(&self) -> &[Range<u32>] {
        &self.bands
    }

    /// Splits each pass into `bands` dispatches from the next prepared
    /// frame on (1 to the output tile rows; no frame may be pending): more
    /// bands keep each dispatch short.
    pub fn set_bands(&mut self, bands: u32) -> Result<(), IspPassError> {
        let rows = self.cut.tiles.1;
        if bands == 0 || bands > rows {
            return Err(IspPassError::Bands { bands, rows });
        }
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        self.bands = band_ranges(bands, rows);
        Ok(())
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn output_layout(&self) -> &OutputLayout {
        &self.tables.output
    }

    /// The pass's cut of the frame, for reports.
    pub fn cut(&self) -> IspCut {
        self.cut
    }

    /// Output tiles per axis: the tail's workgroups per band row.
    pub fn tiles(&self) -> (u32, u32) {
        self.cut.tiles
    }

    /// Words of the temporal state, both copies.
    pub fn state_words(&self) -> Result<usize, IspPassError> {
        Ok(self.pass.buffer_words(self.state)?)
    }

    /// Writes `cpu`'s state into the copy S6 reads next, and takes its
    /// clock: the frame that follows starts from the CPU's state, so a
    /// bench comparing it with the CPU judges that frame's arithmetic and
    /// not the stream's history. Needs [`IspStream::host_state`] and no
    /// pending frame.
    pub fn seed_state(&mut self, cpu: &TemporalState) -> Result<(), IspPassError> {
        let (w, h) = self.plan.output;
        if cpu.size() != (w, h) {
            return Err(IspPassError::Size("temporal state"));
        }
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        let (w, h) = (w as usize, h as usize);
        let cw = w / 2;
        let mut words = vec![0u32; self.state_copy];
        // Luma two to a word, the even pixel low; chroma C1 | C2 << 16 per
        // cell; ages four to a word on rows of ⌈CW/4⌉ words.
        for (word, pair) in words.iter_mut().zip(cpu.luma().chunks(2)) {
            *word = u32::from(pair[0]) | pair.get(1).map_or(0, |&v| u32::from(v) << 16);
        }
        let chroma_at = w * h / 2;
        let (c1, c2) = cpu.chroma();
        for (i, (&a, &b)) in c1.iter().zip(c2).enumerate() {
            words[chroma_at + i] = u32::from(a) | (u32::from(b) << 16);
        }
        let (ages_at, row_words) = self.age_words();
        for (cy, row) in cpu.ages().chunks(cw).enumerate() {
            for (cx, &age) in row.iter().enumerate() {
                words[ages_at + cy * row_words + cx / 4] |= u32::from(age) << (8 * (cx % 4));
            }
        }
        self.pass
            .write(self.state, self.front as usize * self.state_copy, &words)?;
        self.clock = cpu.clock();
        Ok(())
    }

    /// The S5 planes of the last frame, a record of
    /// [`crate::abi::s5::CELL_WORDS`] words per 2x2 cell in rows of cells:
    /// a bench compares them with the CPU's. Needs
    /// [`IspStream::host_state`] and no pending frame.
    pub fn read_s5_records(&self) -> Result<Vec<u32>, IspPassError> {
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        let mut words = vec![0u32; self.pass.buffer_words(self.s5)?];
        self.pass.read(self.s5, 0, &mut words)?;
        Ok(words)
    }

    /// The ages of the copy S6 reads next (the last update's), one per 2x2
    /// cell in 1/32 frame as [`TemporalState::ages`] holds them: a bench
    /// compares them with the CPU's. Needs [`IspStream::host_state`] and
    /// no pending frame.
    pub fn read_ages(&self) -> Result<Vec<u8>, IspPassError> {
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        let cw = self.plan.output.0 as usize / 2;
        let (ages_at, row_words) = self.age_words();
        let mut words = vec![0u32; row_words * (self.plan.output.1 as usize / 2)];
        self.pass.read(
            self.state,
            self.front as usize * self.state_copy + ages_at,
            &mut words,
        )?;
        Ok(words
            .chunks(row_words)
            .flat_map(|row| (0..cw).map(move |cx| (row[cx / 4] >> (8 * (cx % 4))) as u8))
            .collect())
    }

    /// The copy S6 reads next (the last update's) as
    /// [`TemporalState::front_copy`] holds it. Needs
    /// [`IspStream::host_state`] and no pending frame.
    pub fn read_state(&self) -> Result<StateCopy, IspPassError> {
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        let (w, h) = (self.plan.output.0 as usize, self.plan.output.1 as usize);
        let mut words = vec![0u32; self.age_words().0];
        self.pass.read(
            self.state,
            self.front as usize * self.state_copy,
            &mut words,
        )?;
        let half = |word: u32, i: usize| (word >> (16 * (i % 2))) as u16;
        let chroma = &words[w * h / 2..];
        Ok(StateCopy {
            luma: (0..w * h).map(|i| half(words[i / 2], i)).collect(),
            c1: chroma.iter().map(|&c| half(c, 0)).collect(),
            c2: chroma.iter().map(|&c| half(c, 1)).collect(),
            age: self.read_ages()?,
        })
    }

    /// The last frame's S5 planes, decoded from S5's records as S6 reads
    /// them. Needs [`IspStream::host_state`] and no pending frame.
    pub fn read_s5(&self) -> Result<OpponentPlanes, IspPassError> {
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        let (w, h) = self.plan.output;
        let mut records = vec![0u32; self.pass.buffer_words(self.s5)?];
        self.pass.read(self.s5, 0, &mut records)?;
        Ok(OpponentPlanes::from_s5_records(w, h, &records))
    }

    /// Where a state copy's ages start, and the words of an age row: the
    /// ages follow the luma (two to a word) and the chroma (a word per
    /// cell), four to a word on rows of ⌈CW/4⌉ words.
    fn age_words(&self) -> (usize, usize) {
        let (w, h) = (self.plan.output.0 as usize, self.plan.output.1 as usize);
        (w * h / 2 + (w / 2) * (h / 2), (w / 2).div_ceil(4))
    }

    /// Writes `map` (the static defects and the learned ones,
    /// [`DefectMap::promote`]) over the pass's defect map: S3 replaces its
    /// pixels from the next prepared frame on. Needs a stream built with a
    /// static map and no pending frame. The sense front's fix-up list
    /// follows the map.
    pub fn write_defect_map(&mut self, map: &DefectMap) -> Result<(), IspPassError> {
        if !self.plane_kernel.dpc_static {
            return Err(IspPassError::NoDefectMap);
        }
        if (map.width(), map.height()) != (self.layout.width(), self.layout.height()) {
            return Err(IspPassError::Size("defect map"));
        }
        if let Some(pending) = self.slots.iter().position(|s| s.pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        self.pass.write(self.map, 0, map.words())?;
        if let Some(sense) = self.sense.as_mut() {
            sense.write_list(&self.pass, self.map, map)?;
        }
        Ok(())
    }

    /// The subgroup size the driver compiled the plane kernel with, when
    /// known.
    pub fn compiled_subgroup_size(&self) -> Option<u32> {
        self.pass.compiled_subgroup_size()
    }

    /// The subgroup size of every kernel, in pass order.
    pub fn compiled_subgroup_sizes(&self) -> Vec<Option<u32>> {
        self.pass.compiled_subgroup_sizes()
    }

    /// The bytes of every buffer the pass created (its ring's parameters,
    /// tables, statistics, defect lists and outputs, the static map, the
    /// temporal state, the planes and the band copies), by memory, for
    /// reports. Bound inputs are not the pass's.
    pub fn owned_bytes(&self) -> OwnedBytes {
        self.pass.owned_bytes()
    }

    /// The memory traffic of each pass a frame with statistics runs (the
    /// statistics pass only on a stream that has them), in pass order.
    pub fn pass_bytes(&self) -> Result<Vec<PassBytes>, IspPassError> {
        let bytes = |id: BufferId| -> Result<u64, IspPassError> {
            Ok(4 * self.pass.buffer_words(id)? as u64)
        };
        let raw =
            self.cut.raw_samples * u64::from(self.layout.stride()) / u64::from(self.layout.width());
        let map = if self.plane_kernel.dpc_static {
            bytes(self.map)?
        } else {
            0
        };
        let plane = 4 * self.cut.plane_words;
        let s5 = 4 * self.cut.s5_words;
        let state = 4 * self.state_copy as u64;
        let stats = self.plane_kernel.stats.is_some();
        let copies = if stats { bytes(self.copies)? } else { 0 };
        let mut passes = Vec::new();
        if let Some(sense) = &self.sense {
            passes.push(PassBytes {
                pass: SENSE_PASS,
                read: sense.raw_bytes,
                written: s5 + copies,
            });
            // The fix-up's cells (the band's share of the rows, the list):
            // per cell four parities of five grid rows of two vec4 loads,
            // and its record.
            let cells = s5 / 16 / u64::from(DPC_BANDS) + u64::from(sense.listed);
            passes.push(PassBytes {
                pass: SENSE_FIX_PASS,
                read: cells * 4 * 5 * 32 + map,
                written: cells * 16,
            });
        } else {
            passes.push(PassBytes {
                pass: PASSES[0],
                read: raw + map,
                written: plane + copies,
            });
        }
        if stats {
            passes.push(PassBytes {
                pass: PASSES[1],
                read: copies,
                written: 4 * self.shape.words() as u64,
            });
        }
        if self.sense.is_none() {
            passes.push(PassBytes {
                pass: PASSES[2],
                read: plane,
                written: s5,
            });
        }
        passes.push(PassBytes {
            pass: PASSES[3],
            read: s5 + state,
            written: state,
        });
        // The tail reads the back copy and each S5 record's clipped word.
        passes.push(PassBytes {
            pass: PASSES[4],
            read: state + s5 / u64::from(crate::abi::s5::CELL_WORDS),
            written: self.tables.output.size(),
        });
        Ok(passes)
    }

    /// What the compiler made of each kernel's pipeline, in pass order.
    pub fn pipeline_code(&self) -> Vec<Option<PipelineCode>> {
        self.pass.pipeline_code()
    }

    /// The passes whose end the last submitted program stamped, in the
    /// order of its completion's `stage_ticks`.
    pub fn stamped_passes(&self) -> &[&'static str] {
        &self.stamped
    }

    pub fn has_timestamps(&self) -> bool {
        self.pass.has_timestamps()
    }

    /// Names `slot`'s input: a dma-buf or host-pointer import of at least
    /// one frame.
    pub fn bind_input(
        &mut self,
        slot: usize,
        input: &'p ImportedBuffer<'d>,
    ) -> Result<(), IspPassError> {
        self.layout.check_buffer(input.size())?;
        self.slot(slot)?;
        if let Some(entry) = self.inputs.get_mut(slot) {
            *entry = Some(input);
        }
        self.bind_slot(slot)
    }

    /// The bytes the last pass writes in an output: whole words.
    fn output_bytes(&self) -> u64 {
        self.tables.output.size().div_ceil(4) * 4
    }

    /// Names the buffer `slot`'s last pass writes its frame into, in place
    /// of the pass's own: an import (dma-buf or host mapping, never a
    /// read-only one) of at least the output layout's size, owned by the
    /// consumer, so the GPU writes the consumer's pages directly. Only
    /// the output's bytes are written; the import's tail is left alone. The
    /// slot's frames go there from the next submission on; no frame of the
    /// slot may be pending.
    pub fn bind_output(
        &mut self,
        slot: usize,
        output: &'p ImportedBuffer<'d>,
    ) -> Result<(), IspPassError> {
        let s = self.slot(slot)?;
        if s.pending {
            return Err(IspPassError::Unfinished { pending: slot });
        }
        if output.read_only() {
            return Err(IspPassError::OutputReadOnly);
        }
        let want = self.output_bytes();
        if output.size() < want {
            return Err(IspPassError::OutputSize {
                got: usize::try_from(output.size()).unwrap_or(usize::MAX),
                want,
            });
        }
        if let Some(entry) = self.outputs.get_mut(slot) {
            *entry = Some(output);
        }
        self.bind_slot(slot)
    }

    /// Writes `slot`'s descriptors once it has an input and an output (its
    /// own or a bound one).
    fn bind_slot(&mut self, slot: usize) -> Result<(), IspPassError> {
        let s = self.slot(slot)?;
        let input = self.inputs.get(slot).copied().flatten();
        let output = match (self.outputs.get(slot).copied().flatten(), s.output) {
            (Some(bound), _) => Some(Binding::Imported(bound)),
            (None, Some(owned)) => Some(Binding::Owned(owned)),
            (None, None) => None,
        };
        let (Some(input), Some(output)) = (input, output) else {
            return Ok(());
        };
        self.pass.bind(
            slot,
            &[
                Binding::Owned(s.params),
                Binding::Owned(s.tables),
                Binding::Imported(input),
                Binding::Owned(self.map),
                Binding::Owned(s.stats),
                Binding::Owned(s.defects),
                Binding::Owned(match self.plane {
                    PlaneHome::Own(buffer) => buffer,
                    PlaneHome::State | PlaneHome::None => self.state,
                }),
                Binding::Owned(self.copies),
                Binding::Owned(self.state),
                output,
                Binding::Owned(self.s5),
            ],
        )?;
        self.slot_mut(slot)?.bound = true;
        Ok(())
    }

    /// Writes `slot`'s tables: the stream's constant ones with the sensor
    /// tables (thresholds, bins, the gain grid and its positions).
    pub fn write_tables(
        &mut self,
        slot: usize,
        tables: &SensorTables<'_>,
    ) -> Result<(), IspPassError> {
        let mut words = self.tables_words.clone();
        self.offsets.put_tables(&mut words, &self.layout, tables)?;
        let grid = tables.grid;
        if let Some(sense) = &self.sense {
            if grid.has_field() {
                return Err(IspPassError::Size(
                    "quad field on the sense front: gain grid",
                ));
            }
            let shape = (grid.nodes_x(), grid.nodes_y(), grid.width(), grid.height());
            let (nx, ny) = DEFAULT_GRID_NODES;
            if shape != (nx, ny, self.layout.width(), self.layout.height()) {
                return Err(IspPassError::Size("gain grid's shape"));
            }
            let nodes = (0..4)
                .flat_map(|c| grid.shading(c).iter())
                .chain(grid.motif_abs());
            for (word, &node) in words[sense.shading..].iter_mut().zip(nodes) {
                *word = u32::from(node);
            }
        }
        let s = self.slot(slot)?;
        self.pass.write(s.tables, 0, &words)?;
        let state = self.slot_mut(slot)?;
        state.tables_grid = Some((grid.id(), grid.nodes_x(), grid.nodes_y()));
        state.tone_stale = false;
        state.spatial_stale = false;
        Ok(())
    }

    /// Writes a new gain grid into `slot`'s tables, between its frames: the
    /// grid's nodes only, so the grid must have the shape of the slot's
    /// tables ([`IspPass::write_tables`]) and the passes front (the sense
    /// front folds the motif and shading, not a quad field). A slot already
    /// holding grid `grid.id()` is not written again: give each new field a
    /// new id.
    pub fn write_grid(&mut self, slot: usize, grid: &GainGrid) -> Result<(), IspPassError> {
        let s = self.slot(slot)?;
        let Some((id, nx, ny)) = s.tables_grid else {
            return Err(IspPassError::NotReady {
                slot,
                missing: "tables",
            });
        };
        if (nx, ny, grid.width(), grid.height())
            != (
                grid.nodes_x(),
                grid.nodes_y(),
                self.layout.width(),
                self.layout.height(),
            )
        {
            return Err(IspPassError::Size("gain grid's shape"));
        }
        if self.sense.is_some() && grid.has_field() {
            return Err(IspPassError::Size(
                "quad field on the sense front: gain grid",
            ));
        }
        if id == grid.id() {
            return Ok(());
        }
        // At most 64x64 nodes (GainGrid's rule): within the tables' room.
        let words = grid.to_words();
        if let Some(sense) = &self.sense {
            let nodes: Vec<u32> = (0..4)
                .flat_map(|c| grid.shading(c).iter())
                .chain(grid.motif_abs())
                .map(|&n| u32::from(n))
                .collect();
            self.pass.write(s.tables, sense.shading, &nodes)?;
        }
        self.pass.write(s.tables, self.offsets.grid, &words)?;
        self.slot_mut(slot)?.tables_grid = Some((grid.id(), nx, ny));
        Ok(())
    }

    /// The tone + transfer table the frames read.
    pub fn tone(&self) -> &[f32] {
        &self.tables.lut
    }

    /// The stream's transfer, the last step of its tone table.
    pub fn transfer(&self) -> Transfer {
        self.tables.config.colorimetry.transfer
    }

    /// Takes `curve` as the tone table of the frames prepared from now on
    /// (between frames: a slot's table is written by its next
    /// [`IspPass::prepare`], 4 KiB, and only when the curve changed).
    /// `Ok(false)` when it is the table in force. The curve's lookup
    /// squeeze goes to the parameter block of every frame prepared from
    /// now on.
    pub fn set_tone(&mut self, curve: &ToneCurve) -> Result<bool, IspPassError> {
        let lut = curve.lut();
        if lut.len() != LUT_ENTRIES {
            return Err(IspPassError::Size("tone table"));
        }
        if lut == self.tables.lut.as_slice() && curve.squeeze() == self.tables.tone_squeeze {
            return Ok(false);
        }
        self.tables.tone_squeeze = curve.squeeze();
        self.tables.lut.copy_from_slice(lut);
        let at = self.lut_at;
        for (word, v) in self.tables_words[at..at + LUT_ENTRIES].iter_mut().zip(lut) {
            *word = v.to_bits();
        }
        for slot in &mut self.slots {
            slot.tone_stale = true;
        }
        Ok(true)
    }

    /// Takes `luma_sigma` and `chroma_sigma` (the spatial σ of S7's two
    /// filters, in pixels) as the spatial weights of the frames prepared
    /// from now on, like [`IspPass::set_tone`]: between frames, a slot's two
    /// 25-word tables are written by its next [`IspPass::prepare`], and only
    /// when a σ changed. `Ok(false)` when both are the ones in force. The
    /// caller rounds the values (to a tenth of a pixel), so a gain that
    /// drifts does not rewrite the tables at every frame.
    pub fn set_spatial(
        &mut self,
        luma_sigma: f32,
        chroma_sigma: f32,
    ) -> Result<bool, IspPassError> {
        for sigma in [luma_sigma, chroma_sigma] {
            if !(sigma.is_finite() && sigma > 0.0) {
                return Err(IspPassError::Limit(format!(
                    "a spatial sigma of {sigma} (finite and above 0 wanted)"
                )));
            }
        }
        let held = &mut self.tables.config.spatial;
        if held.luma_sigma == luma_sigma && held.chroma_sigma == chroma_sigma {
            return Ok(false);
        }
        held.luma_sigma = luma_sigma;
        held.chroma_sigma = chroma_sigma;
        self.tables.luma_weights = spatial_weights(luma_sigma);
        self.tables.chroma_weights = spatial_weights(chroma_sigma);
        // The two tables sit side by side (`luma_at`, then 25 words).
        let at = self.lut_at + LUT_ENTRIES;
        let words = f32_words(&self.tables.luma_weights)
            .into_iter()
            .chain(f32_words(&self.tables.chroma_weights));
        for (word, v) in self.tables_words[at..at + 2 * SPATIAL_TAPS]
            .iter_mut()
            .zip(words)
        {
            *word = v;
        }
        for slot in &mut self.slots {
            slot.spatial_stale = true;
        }
        Ok(true)
    }

    /// The spatial σ of S7's luma and chroma filters in force
    /// ([`IspPass::set_spatial`]).
    pub fn spatial_sigmas(&self) -> (f32, f32) {
        let held = &self.tables.config.spatial;
        (held.luma_sigma, held.chroma_sigma)
    }

    /// The spatial weight tables in force: the luma filter's, then the
    /// chroma filter's.
    pub fn spatial_tables(&self) -> (&[f32; SPATIAL_TAPS], &[f32; SPATIAL_TAPS]) {
        (&self.tables.luma_weights, &self.tables.chroma_weights)
    }

    /// Writes `slot`'s parameter block and statistics header for `frame`
    /// and returns S6's decision. `corrupt` is the frame's flag when known
    /// before the pass (a secondary stream, from the primary's statistics);
    /// `None` runs the frame as good and lets [`IspPass::finish`] decide.
    /// The previous frame must be finished.
    pub fn prepare(
        &mut self,
        slot: usize,
        grid: &GainGrid,
        noise: &NoiseAtGain,
        frame: &FrameParams,
        corrupt: Option<bool>,
    ) -> Result<TemporalFrame, IspPassError> {
        let s = self.slot(slot)?;
        if let Some(pending) = (0..self.slots.len()).find(|&k| k != slot && self.slots[k].pending) {
            return Err(IspPassError::Unfinished { pending });
        }
        if s.tables_grid != Some((grid.id(), grid.nodes_x(), grid.nodes_y())) {
            return Err(IspPassError::NotReady {
                slot,
                missing: "tables for this gain grid",
            });
        }
        if s.tone_stale {
            let at = self.lut_at;
            self.pass
                .write(s.tables, at, &self.tables_words[at..at + LUT_ENTRIES])?;
            self.slot_mut(slot)?.tone_stale = false;
        }
        let s = self.slot(slot)?;
        if s.spatial_stale {
            let at = self.lut_at + LUT_ENTRIES;
            self.pass
                .write(s.tables, at, &self.tables_words[at..at + 2 * SPATIAL_TAPS])?;
            self.slot_mut(slot)?.spatial_stale = false;
        }
        let s = self.slot(slot)?;
        let config = &self.tables.config;
        let tf = self.clock.plan_frame(
            frame,
            config.temporal,
            config.temporal_variant,
            corrupt.unwrap_or(false),
            config.period_ns,
        );
        let noise_out = OutputNoise::new(noise, grid.mean_gain(), &self.tables.factors);
        let stages = StageParams::new(&self.tables, frame, noise_out, tf)?;
        let block = ParamBlock::new(&ParamInputs {
            layout: &self.layout,
            plan: &self.plan,
            grid,
            noise,
            config: &self.sensor,
            frame,
            band: BandParams {
                index: 0,
                count: self.bands.len() as u32,
                first_row: 0,
                end_row: self.plan.tiles.tiles_y,
            },
            stages: Some(&stages),
        })?;
        self.pass.write(s.params, 0, &block.to_words())?;
        if self.stats_on(frame) {
            let header = stats_header(self.shape, &self.plan, grid, frame);
            self.pass.write(s.stats, 0, &header)?;
        }
        let state = self.slot_mut(slot)?;
        state.frame = Some(*frame);
        state.temporal = Some(tf);
        state.submitted = false;
        state.pending = true;
        Ok(tf)
    }

    fn stats_on(&self, frame: &FrameParams) -> bool {
        self.sensor.stats && !frame.stats_skipped
    }

    /// Submits `slot`'s whole frame (see [`IspPass::submit_part`]).
    pub fn submit(&mut self, slot: usize) -> Result<InFlight, IspPassError> {
        self.submit_part(slot, 0..self.bands.len())
    }

    /// Submits bands `part` of `slot`, so that a long frame goes to the
    /// queue in several submissions, each completed before the next: the
    /// frame's dispatches in pass order, cut in proportion to the part (so
    /// the parts of a frame run every dispatch once, in order), a barrier
    /// and the kernel's selection where the pass changes, a stamp at each
    /// pass's end. The first part (from band 0) also clears the statistics,
    /// their band copies and the list's count; every part starts with a
    /// barrier that orders the previous frame's state writes before this
    /// frame's reads. Every part has a dispatch: the tail has one per band.
    pub fn submit_part(
        &mut self,
        slot: usize,
        part: Range<usize>,
    ) -> Result<InFlight, IspPassError> {
        if part.is_empty() || part.end > self.bands.len() {
            return Err(IspPassError::Bands {
                bands: part.end as u32,
                rows: self.bands.len() as u32,
            });
        }
        let s = self.slot(slot)?;
        if !s.bound {
            let has_input = self.inputs.get(slot).copied().flatten().is_some();
            return Err(IspPassError::NotReady {
                slot,
                missing: if has_input { "an output" } else { "an input" },
            });
        }
        let Some(frame) = s.frame.filter(|_| s.pending) else {
            return Err(IspPassError::NotReady {
                slot,
                missing: "a prepared frame",
            });
        };
        let stats = self.stats_on(&frame);
        let units = self.units(stats, &frame);
        let n = self.bands.len();
        let total = units.len();
        let from = part.start * total / n;
        let to = part.end * total / n;
        let mut program = Vec::with_capacity(8 + 3 * (to - from));
        program.push(Step::Barrier);
        if part.start == 0 {
            if stats {
                program.push(Step::Clear {
                    buffer: s.stats,
                    first: HEADER_WORDS as u64,
                    words: (self.shape.words() - HEADER_WORDS) as u64,
                    value: 0,
                });
                program.push(Step::Clear {
                    buffer: self.copies,
                    first: 0,
                    words: u64::from(self.sensor_cut.copies * COPY_WORDS),
                    value: 0,
                });
            }
            program.push(Step::Clear {
                buffer: s.defects,
                first: 0,
                words: 1,
                value: 0,
            });
        }
        let mut stamped = Vec::new();
        let mut current: Option<(usize, &'static str)> = None;
        for unit in units.into_iter().skip(from).take(to - from) {
            if current.map(|(kernel, _)| kernel) != Some(unit.kernel) {
                if let Some((_, pass)) = current {
                    program.push(Step::Stamp);
                    stamped.push(pass);
                    program.push(Step::Barrier);
                }
                program.push(Step::Kernel(unit.kernel));
                current = Some((unit.kernel, unit.pass));
            }
            program.push(Step::Dispatch {
                push: unit.push,
                groups: unit.groups,
            });
        }
        let Some((_, pass)) = current else {
            return Err(IspPassError::Bands {
                bands: part.end as u32,
                rows: self.bands.len() as u32,
            });
        };
        program.push(Step::Stamp);
        stamped.push(pass);
        let in_flight = self.pass.submit(slot, &program)?;
        self.stamped = stamped;
        self.slot_mut(slot)?.submitted = true;
        Ok(in_flight)
    }

    /// A frame's dispatches, in pass order (see the module documentation):
    /// the plane kernel per band of sensor tile rows, the statistics kernel
    /// when the frame has statistics, S5 per band of chunk rows, S6 per
    /// band of its tile rows, the tail per band. The sense front runs the
    /// sense pass per band of its workgroup rows, then its fix-up in one
    /// dispatch (the frame's dynamic band's cell rows, then the list, four
    /// invocations a cell), then the statistics kernel when the frame has
    /// statistics, in place of the first three.
    fn units(&self, stats: bool, frame: &FrameParams) -> Vec<Unit> {
        let cut = &self.cut;
        let n = self.bands.len() as u32;
        let base = self.plane_base();
        let (mut units, first, word) = match &self.sense {
            None => (
                self.sensor_cut.units(n, stats, base),
                (self.s5_kernel, PASSES[2], cut.chunks),
                0,
            ),
            Some(sense) => (
                Vec::new(),
                (sense.kernel, SENSE_PASS, sense.groups),
                sense.rows_per_copy,
            ),
        };
        let banded = |units: &mut Vec<Unit>,
                      (kernel, pass, (columns, rows)): (usize, &'static str, (u32, u32)),
                      front: u32| {
            for rows in band_ranges(n, rows) {
                if !rows.is_empty() {
                    units.push(Unit {
                        kernel,
                        pass,
                        push: vec![rows.start, front, base],
                        groups: [columns, rows.end - rows.start, 1],
                    });
                }
            }
        };
        banded(&mut units, first, word);
        if let Some(sense) = &self.sense {
            let (row, rows) = sense.band_rows(dpc_rows(self.plan.sensor_rect, frame.frame_index));
            let cells = rows * sense.starts.0.len() as u32 + sense.listed;
            if cells > 0 {
                units.push(Unit {
                    kernel: sense.fix_kernel,
                    pass: SENSE_FIX_PASS,
                    push: vec![row, rows, base],
                    groups: [(4 * cells).div_ceil(WORKGROUP_INVOCATIONS), 1, 1],
                });
            }
            if stats {
                units.push(Unit {
                    kernel: 2,
                    pass: PASSES[1],
                    push: vec![self.sensor_cut.copies, 0, base],
                    groups: [COPY_WORDS.div_ceil(WORKGROUP_INVOCATIONS), 1, 1],
                });
            }
        }
        banded(
            &mut units,
            (self.s6_kernel, PASSES[3], cut.s6_tiles),
            self.front,
        );
        for band in &self.bands {
            units.push(Unit {
                kernel: self.tail_kernel,
                pass: PASSES[4],
                push: vec![band.start, self.front, base],
                groups: [cut.tiles.0, band.end - band.start, 1],
            });
        }
        units
    }

    /// The sensor plane's first word in binding 6: 0 in its own buffer,
    /// the back state copy's first word in the state (this frame's S6
    /// writes that copy after S5 has read the plane).
    fn plane_base(&self) -> u32 {
        match self.plane {
            PlaneHome::Own(_) | PlaneHome::None => 0,
            PlaneHome::State => (1 - self.front) * self.state_copy as u32,
        }
    }

    /// Waits for `in_flight` on its sync_file.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<KernelCompletion, IspPassError> {
        Ok(self.pass.complete(in_flight)?)
    }

    /// `slot`'s defect list.
    pub fn read_defects(&self, slot: usize) -> Result<GpuDefects, IspPassError> {
        let s = self.slot(slot)?;
        Ok(read_defects(
            &self.pass,
            s.defects,
            self.sensor.list_capacity,
        )?)
    }

    /// `slot`'s statistics, finalised as the CPU reference finalises its
    /// slot (S8's ClippedOutputs counter included); `None` for a frame
    /// without them.
    pub fn read_stats(&self, slot: usize) -> Result<Option<StatsSlot>, IspPassError> {
        let s = self.slot(slot)?;
        let Some(frame) = s.frame else {
            return Err(IspPassError::NotReady {
                slot,
                missing: "a prepared frame",
            });
        };
        if !self.stats_on(&frame) {
            return Ok(None);
        }
        let defects = self.read_defects(slot)?;
        let stats = read_stats(
            &self.pass,
            s.stats,
            self.shape,
            &defects,
            &self.sensor,
            self.bands.len() as u32,
            &frame,
        )?;
        Ok(Some(stats))
    }

    /// A statistics slot of this stream's shape and a defect list with room
    /// for the stream's whole list, made once (they allocate), for
    /// [`Self::read_stats_into`].
    pub fn stats_buffers(&self) -> (StatsSlot, GpuDefects) {
        let header = SlotHeader {
            frame_index: 0,
            timestamp_ns: 0,
            window: self.plan.window.rect,
            gain_grid_id: 0,
        };
        let defects = GpuDefects {
            detections: 0,
            entries: Vec::with_capacity(self.sensor.list_capacity as usize),
        };
        (StatsSlot::new(self.shape, &header), defects)
    }

    /// [`Self::read_stats`] and [`Self::read_defects`] into buffers made
    /// once by [`Self::stats_buffers`], with no allocation: the frame path's
    /// read. `Ok(false)` for a frame without statistics, whose defect list
    /// is still read and whose slot is left as it was.
    pub fn read_stats_into(
        &self,
        slot: usize,
        stats: &mut StatsSlot,
        defects: &mut GpuDefects,
    ) -> Result<bool, IspPassError> {
        let s = self.slot(slot)?;
        let Some(frame) = s.frame else {
            return Err(IspPassError::NotReady {
                slot,
                missing: "a prepared frame",
            });
        };
        read_defects_into(&self.pass, s.defects, self.sensor.list_capacity, defects)?;
        if !self.stats_on(&frame) {
            return Ok(false);
        }
        read_stats_into(
            &self.pass,
            s.stats,
            defects,
            &self.sensor,
            self.bands.len() as u32,
            &frame,
            stats,
        )?;
        Ok(true)
    }

    /// Copies `slot`'s output frame (the last S8 of the slot) into `out`,
    /// which holds at least the output layout's size.
    pub fn read_output(&self, slot: usize, out: &mut [u8]) -> Result<(), IspPassError> {
        let s = self.slot(slot)?;
        let bound = self.outputs.get(slot).copied().flatten().is_some();
        let (Some(output), false) = (s.output, bound) else {
            return Err(IspPassError::OutputBound { slot });
        };
        let size = self.tables.output.size();
        let bytes = usize::try_from(size).map_err(|_| IspPassError::OutputSize {
            got: out.len(),
            want: size,
        })?;
        if out.len() < bytes {
            return Err(IspPassError::OutputSize {
                got: out.len(),
                want: size,
            });
        }
        let mut words = vec![0u32; bytes.div_ceil(4)];
        self.pass.read(output, 0, &mut words)?;
        for (chunk, word) in out[..bytes].chunks_mut(4).zip(&words) {
            chunk.copy_from_slice(&word.to_le_bytes()[..chunk.len()]);
        }
        Ok(())
    }

    /// Ends `slot`'s completed frame with its corrupt flag (the primary's
    /// statistics, or the flag `prepare` was given): flips the state after
    /// an update and records the frame, or asks for a rerun that repeats
    /// the state (see the module documentation).
    pub fn finish(&mut self, slot: usize, corrupt: bool) -> Result<Finish, IspPassError> {
        let s = self.slot(slot)?;
        let (true, Some(tf), Some(frame)) = (s.submitted, s.temporal, s.frame) else {
            return Err(IspPassError::NotReady {
                slot,
                missing: "a submitted frame",
            });
        };
        let outcome = match (tf.update, corrupt, tf.state_valid) {
            (true, true, true) => {
                let repeat = TemporalFrame {
                    update: false,
                    ..tf
                };
                self.pass
                    .write(s.params, word::TEMPORAL, &[repeat.flags()])?;
                let state = self.slot_mut(slot)?;
                state.temporal = Some(repeat);
                state.submitted = false;
                return Ok(Finish::Rerun);
            }
            (true, true, false) => TemporalOutcome::PassedCorrupt,
            (true, false, _) => {
                self.front = 1 - self.front;
                self.clock.record(&frame);
                TemporalOutcome::Updated
            }
            (false, _, true) => TemporalOutcome::Repeated,
            (false, _, false) => TemporalOutcome::PassedCorrupt,
        };
        let state = self.slot_mut(slot)?;
        state.submitted = false;
        state.pending = false;
        Ok(Finish::Done(outcome))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing};
    use crate::plan::{plan, PlanRequest, Variant};
    use crate::stream::StreamConfig;

    /// The plane lives in its own buffer at 720p and 1080p and in the back
    /// state copy at full size, with the state copy and plane words of the
    /// gpu-memory spec (§4.1, §5.3).
    #[test]
    fn plane_home_by_size() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        for ((w, h), copy, plane_words, home) in [
            ((1280, 720), 748_800, 4_147_200, false),
            ((1920, 1080), 1_684_800, 4_153_202, false),
            ((3852, 2176), 6_810_880, 4_190_976, true),
        ] {
            let p = plan(&layout, &PlanRequest::new(w, h)).unwrap();
            assert_eq!(state_copy_words(w, h), copy, "{w}x{h}");
            assert_eq!(plane_words_of(p.sensor_rect), plane_words, "{w}x{h}");
            assert_eq!(plane_in_state(plane_words, copy), home, "{w}x{h}");
        }
    }

    /// Every bench size cuts into sensor tiles and chunks within the
    /// kernels' limits; each chunk lies in one output tile, and the chunks
    /// of an axis cover its outputs once, in order.
    #[test]
    fn the_bench_sizes_cut_into_chunks() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        for (w, h, v) in [
            (640, 480, None),
            (854, 480, None),
            (1280, 720, None),
            (1920, 1080, Some(Variant::V1)),
            (3840, 2160, None),
            (3852, 2176, None),
        ] {
            let mut request = PlanRequest::new(w, h);
            request.variant = v;
            let p = plan(&layout, &request).unwrap();
            let tables = StreamTables::new(&layout, &p, StreamConfig::default()).unwrap();
            let x = ChunkAxis {
                name: "x",
                outputs: w,
                own: OWN_WIDTH,
                weights: &tables.x,
            };
            let y = ChunkAxis {
                name: "y",
                outputs: h,
                own: OWN_HEIGHT,
                weights: &tables.y,
            };
            let (cx, cy) = choose_chunks(&x, &y, p.entry == EntryPoint::IspFull).unwrap();
            for (cut, outputs, own) in [(&cx, w, OWN_WIDTH), (&cy, h, OWN_HEIGHT)] {
                let mut cursor = 0;
                for e in cut.words.chunks(table::CHUNK_WORDS) {
                    assert_eq!(e[0], cursor, "{w}x{h}");
                    assert!(e[0] < e[1] && e[2] < e[3], "{w}x{h}");
                    assert_eq!(e[0] / own, (e[1] - 1) / own, "{w}x{h}");
                    cursor = e[1];
                }
                assert_eq!(cursor, outputs, "{w}x{h}");
            }
            SensorCut::new(&layout, &p).unwrap();
        }
    }

    #[test]
    fn the_positions_word_places_the_channels() {
        // SGRBG: Gr R / B Gb, so R at 1, Gr at 0, Gb at 3, B at 2 (two
        // bits each, from R up); a 4-cell sensor.
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let (r, gr, gb, b) = (1u32, 0u32, 3u32, 2u32);
        assert_eq!(
            positions_word(&layout),
            r | (gr << 2) | (gb << 4) | (b << 6) | table::POS_QUAD
        );
    }

    /// The sense fronts the list is checked on: the cells' window starts of
    /// the daemon's default and the 1080p plans on the OV08X40, made as the
    /// build makes them (the fields the list never reads are zero).
    fn sense_fronts() -> Vec<(u32, u32, SenseFront)> {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        [(1280, 720), (1920, 1080)]
            .into_iter()
            .map(|(w, h)| {
                let p = plan(&layout, &PlanRequest::new(w, h)).unwrap();
                let admission =
                    sense_admission(&layout, &p, &SensorConfig::default(), true).unwrap();
                let front = SenseFront {
                    kernel: 0,
                    fix_kernel: 1,
                    shading: 0,
                    groups: (0, 0),
                    raw_bytes: 0,
                    starts: admission.starts,
                    list_at: 0,
                    listed: 0,
                    rows_per_copy: 0,
                };
                (w, h, front)
            })
            .collect()
    }

    /// The reference: the list as it was built before the pixel list, by a walk of
    /// every word of the map (2176 rows x 121 words at full size), then the
    /// bitmap `write_list` made from the cells. The new list must equal it
    /// in content, order and count.
    fn walked_list(front: &SenseFront, map: &DefectMap) -> (Vec<u32>, Vec<u32>) {
        let (xs, ys) = &front.starts;
        let windows = |starts: &[u32], v: u32| {
            starts.partition_point(|&s| s + SENSE_WINDOW <= v)..starts.partition_point(|&s| s <= v)
        };
        let mut cells = Vec::new();
        let per_row = map.words_per_row() as usize;
        for (y, words) in (0u32..).zip(map.words().chunks(per_row)) {
            let rows = windows(ys, y);
            if rows.is_empty() {
                continue;
            }
            for (k, &word) in (0u32..).zip(words) {
                let mut bits = word;
                while bits != 0 {
                    let x = 32 * k + bits.trailing_zeros();
                    bits &= bits - 1;
                    for cy in rows.clone() {
                        for cx in windows(xs, x) {
                            cells.push(cy as u32 * xs.len() as u32 + cx as u32);
                        }
                    }
                }
            }
        }
        cells.sort_unstable();
        cells.dedup();
        let mut bits = vec![0u32; front.cells().div_ceil(32)];
        for &cell in &cells {
            bits[cell as usize / 32] |= 1 << (cell % 32);
        }
        (cells, bits)
    }

    /// The new list equals the walk on `map`, on every front: the cells,
    /// their order and count, and the bitmap word for word. Returns the
    /// 720p list for the caller's own checks.
    fn same_as_the_walk(map: &DefectMap, what: &str) -> Vec<u32> {
        let mut first = None;
        for (w, h, front) in sense_fronts() {
            let (cells, bits) = front.mapped_list(map);
            let (walked_cells, walked_bits) = walked_list(&front, map);
            assert_eq!(cells.len(), walked_cells.len(), "{what} {w}x{h}: count");
            assert_eq!(cells, walked_cells, "{what} {w}x{h}: cells");
            assert_eq!(bits, walked_bits, "{what} {w}x{h}: bitmap");
            first.get_or_insert(cells);
        }
        first.unwrap()
    }

    /// A fixed sequence of pixels over the 3856x2176 frame (a linear
    /// congruential generator, so every run has the same ones).
    fn scatter(seed: u64, n: usize) -> Vec<(u32, u32)> {
        let mut state = seed;
        let mut next = |bound: u32| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 33) % u64::from(bound)) as u32
        };
        (0..n).map(|_| (next(3856), next(2176))).collect()
    }

    /// The static map alone (what the build writes) and the empty map.
    #[test]
    fn the_list_of_the_static_map_alone_equals_the_walk() {
        let empty = DefectMap::new(3856, 2176);
        assert!(same_as_the_walk(&empty, "empty").is_empty());
        let one = DefectMap::from_points(3856, 2176, &[(1500, 900)]).unwrap();
        assert!(!same_as_the_walk(&one, "one pixel").is_empty());
        let fixed = DefectMap::from_points(3856, 2176, &scatter(7, 200)).unwrap();
        assert!(same_as_the_walk(&fixed, "200 static pixels").len() >= 150);
    }

    /// Static pixels, then the daemon's promotions on top of them.
    #[test]
    fn the_list_of_static_and_learnt_pixels_equals_the_walk() {
        let fixed = scatter(11, 200);
        let mut map = DefectMap::from_points(3856, 2176, &fixed).unwrap();
        let static_only = same_as_the_walk(&map, "static");
        for &(x, y) in &scatter(12, 50) {
            map.set(x, y).unwrap();
        }
        let both = same_as_the_walk(&map, "static and 50 learnt");
        assert!(both.len() > static_only.len());
        // The learnt pixels alone are a different list: a list built
        // without the static pixels fails this test.
        let learnt = DefectMap::from_points(3856, 2176, &scatter(12, 50)).unwrap();
        assert_ne!(same_as_the_walk(&learnt, "learnt only"), both);
    }

    /// Pixels at the frame's corners, at word and row edges, and at the
    /// edges of the cells' windows (first, last and one past each window of
    /// a sample of cells, on both axes).
    #[test]
    fn the_list_at_the_edges_equals_the_walk() {
        let mut points = vec![
            (0, 0),
            (1, 0),
            (2, 0),
            (3855, 0),
            (0, 2175),
            (3854, 2175),
            (3855, 2175),
            (31, 1),
            (32, 1),
            (63, 2),
            (64, 2),
            (3840, 5),
            (3855, 5),
        ];
        let (_, _, front) = sense_fronts().remove(0);
        let (xs, ys) = &front.starts;
        for (i, (&x, &y)) in xs.iter().zip(ys.iter()).enumerate().step_by(37) {
            for dx in [
                x.saturating_sub(1),
                x,
                x + SENSE_WINDOW - 1,
                x + SENSE_WINDOW,
            ] {
                for dy in [
                    y.saturating_sub(1),
                    y,
                    y + SENSE_WINDOW - 1,
                    y + SENSE_WINDOW,
                ] {
                    points.push((dx.min(3855), dy.min(2175)));
                }
            }
            points.push((xs[xs.len() - 1 - i % xs.len()].min(3855), ys[i].min(2175)));
        }
        let map = DefectMap::from_points(3856, 2176, &points).unwrap();
        same_as_the_walk(&map, "edges");
    }

    /// Every cell listed: the list is as long as the cells are many, the
    /// most the map's buffer holds (1 + cells + cells / 32 words).
    #[test]
    fn the_list_at_its_full_length_equals_the_walk() {
        let (_, _, front) = sense_fronts().remove(0);
        let (xs, ys) = &front.starts;
        let points: Vec<(u32, u32)> = ys
            .iter()
            .flat_map(|&y| xs.iter().map(move |&x| (x, y)))
            .collect();
        let map = DefectMap::from_points(3856, 2176, &points).unwrap();
        let cells = same_as_the_walk(&map, "every cell");
        assert_eq!(cells.len(), front.cells());
        assert!(cells.iter().copied().eq(0..front.cells() as u32));
    }

    /// A non-empty static map, then promotions that land on static pixels,
    /// on each other, and beside them in the same cells, interleaved in
    /// position with promotions that overlap nothing and in an order that
    /// is not the cells' order: a list that kept a cell twice, or in the
    /// order its pixels came, would differ from the walk.
    #[test]
    fn promotions_over_static_pixels_give_the_walks_list() {
        let fixed = [(100, 100), (101, 101), (2000, 50), (3000, 2000), (640, 300)];
        let mut map = DefectMap::from_points(3856, 2176, &fixed).unwrap();
        let promotions = [
            (3000, 2000), // on a static pixel
            (3500, 1900), // over nothing
            (102, 100),   // beside static pixels, same cells
            (100, 100),   // on a static pixel again
            (2000, 52),   // beside a static pixel
            (1200, 1100), // over nothing
            (3500, 1900), // a promotion repeated
            (640, 300),   // on a static pixel
            (20, 2170),   // over nothing, near a corner
            (101, 101),   // on a static pixel
            (1800, 700),  // over nothing
            (2000, 50),   // on a static pixel
            (3501, 1901), // beside an earlier promotion
        ];
        for &(x, y) in &promotions {
            map.set(x, y).unwrap();
        }
        // The pixels came in an order that is not the cells' order, with
        // repeats: the premise of the test.
        let (_, _, front) = sense_fronts().remove(0);
        let windows = |starts: &[u32], v: u32| {
            starts.partition_point(|&s| s + SENSE_WINDOW <= v)..starts.partition_point(|&s| s <= v)
        };
        let (xs, ys) = &front.starts;
        let in_order: Vec<usize> = fixed
            .iter()
            .chain(&promotions)
            .flat_map(|&(x, y)| {
                windows(ys, y)
                    .flat_map(move |cy| windows(xs, x).map(move |cx| cy * xs.len() + cx))
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut sorted = in_order.clone();
        sorted.sort_unstable();
        let mut once = sorted.clone();
        once.dedup();
        assert_ne!(in_order, sorted, "the cells come out of order");
        assert_ne!(sorted, once, "a cell is reached more than once");
        assert!(map.points().len() < fixed.len() + promotions.len());
        let cells = same_as_the_walk(&map, "static, promotions over it");
        assert_eq!(cells.len(), once.len());
    }

    /// The measure: the old walk against the new list on a full-size
    /// 3856x2176 map (2176 rows x 121 words, 1,053,184 bytes), 200 static
    /// pixels and 50 learnt, 200 rounds, in microseconds. Run alone, pinned
    /// to an E core: `taskset -c 11 cargo test -p hyprnux-camera-stack-isp
    /// --lib measure_the_cell_list -- --ignored --nocapture`.
    #[test]
    #[ignore = "a measure, run alone"]
    fn measure_the_cell_list_walk_against_the_list() {
        use std::hint::black_box;
        use std::time::Instant;
        let (_, _, front) = sense_fronts().remove(0);
        // 200 static and 50 learnt pixels, then a map crowded with pixels
        // (4046 static and 50 learnt) to show where the walk's fixed cost
        // is overtaken.
        for (name, fixed) in [
            ("200 static + 50 learnt", 200),
            ("4046 static + 50 learnt", 4046),
        ] {
            let mut map = DefectMap::from_points(3856, 2176, &scatter(21, fixed)).unwrap();
            for &(x, y) in &scatter(22, 50) {
                map.set(x, y).unwrap();
            }
            assert_eq!(front.mapped_list(&map), walked_list(&front, &map));
            let (mut walk, mut list) = (Vec::new(), Vec::new());
            for _ in 0..200 {
                let t = Instant::now();
                black_box(walked_list(black_box(&front), black_box(&map)));
                walk.push(t.elapsed().as_nanos());
                let t = Instant::now();
                black_box(front.mapped_list(black_box(&map)));
                list.push(t.elapsed().as_nanos());
            }
            for (label, mut times) in [("old walk", walk), ("new list", list)] {
                times.sort_unstable();
                let us = |ns: u128| ns as f64 / 1000.0;
                println!(
                    "measure {name} {label}: median {:.1} us, p95 {:.1} us ({} rounds)",
                    us(times[times.len() / 2]),
                    us(times[times.len() * 95 / 100]),
                    times.len()
                );
            }
        }
    }
}
