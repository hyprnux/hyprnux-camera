//! The sensor domain on the GPU (S1-S4): the ISP pass's first two kernels
//! ([`crate::isp_pass`]: the plane kernel, `kernels/isp_plane.wgsl`, and
//! the statistics sum, `kernels/isp_stats.wgsl`) run alone, and the host
//! side both passes share: the sensor tile cut ([`SensorCut`]), the sensor
//! tables, the statistics slot's header and read-back, the defect list.
//!
//! A [`SensorPass`] is one stream's sensor domain (the plane kernel of its
//! packing, defect correction and statistics, at the driver's subgroup
//! size; [`crate::kernels::plane_spec`]) over a ring of [`RING_SLOTS`]
//! slots. Each slot owns its parameter block, its sensor tables, its
//! statistics slot and its defect list, and binds one imported input: a udmabuf or a host-pointer import of the producer's memfd, read
//! in place, never copied. The statistics and the list are read back from
//! HOST_COHERENT memory where the device has it, invalidated before each
//! read otherwise (the gpu crate's `BufferMemory::HostRead`). The static
//! defect bitmap, the band copies and the sensor plane are shared by the
//! slots; the plane is host-readable here, so the sensor bench compares it
//! with the CPU reference between frames ([`SensorPass::read_plane_halves`]).
//! The plane holds a 16-bit half per sample, two a word
//! ([`crate::abi::plane_half`]), so the sensor rectangle's x and width are
//! even.
//!
//! Everything the kernels index is checked before the pipeline exists: the
//! window, the sensor rectangle and the active area nest, every tile's raw
//! region fits the kernels' workgroup tile ([`TILE_SAMPLES`]), its part of
//! the statistics window spans at most two zones per axis and [`ROWS_CAP`]
//! quad rows, the tiles' parts of the window and of the sensor plane
//! partition them, and the gain grid, the map and the input are the
//! frame's size.
//!
//! A frame: [`SensorPass::write_tables`] when the tables change (gain grid,
//! defect thresholds, histogram bins), [`SensorPass::prepare`] (parameter
//! block and slot header), [`SensorPass::submit`] (the slot's clears, the
//! plane kernel per band of sensor tile rows, then the statistics sum, in
//! one submission), [`SensorPass::complete`], then the slot's results:
//! [`SensorPass::read_stats`], finalised as the CPU reference finalises its
//! slot, [`SensorPass::read_defects`] and [`SensorPass::read_plane_halves`].

use std::ops::Range;

use hyprnux_camera_stack_gpu::{
    Binding, BufferId, BufferMemory, BufferSpec, ComputeDevice, GpuError, ImportedBuffer, InFlight,
    KernelCompletion, KernelPass, PassLayout, Step,
};

use crate::isp_pass::PASSES;
use crate::kernels::{
    plane_spec, sensor_kernels, NotBuilt, COPY_CAP, COPY_WORDS, ROWS_CAP, TILE_SAMPLES,
};
use crate::layout::{Channel, LayoutError, RawLayout};
use crate::params::{
    BandParams, FrameParams, ParamBlock, ParamError, ParamInputs, SensorConfig, PARAM_WORDS,
};
use crate::plan::{Plan, WORKGROUP_INVOCATIONS};
use crate::stats::{
    slot_flag, word as slot_word, Counter, SlotError, SlotHeader, SlotShape, StatsSlot,
    HEADER_WORDS,
};
use crate::tables::{
    DefectMap, DefectThresholds, GainGrid, HistogramBins, NoiseAtGain, BIN_TABLE_ENTRIES,
    THRESHOLD_ENTRIES,
};

/// Slots in a pass's ring: parameter blocks, tables, statistics slots and
/// defect lists, each with its bound input. Three hold the capture
/// driver's two queued buffers while one frame is out for at most a
/// period (dequeue to requeue); a slot out longer drops the next frame
/// but one, and the frame after the hole halves its ages (the test
/// `a_late_slot_drops_one_frame_and_halves_the_ages`).
pub const RING_SLOTS: usize = 3;

/// The sensor tables' layout: header words holding each table's first word,
/// and the tile entries' shape (defined in [`crate::abi`], with the WGSL's).
pub use crate::abi::sensor_table as table;

/// The largest gain grid: 16 phases of 64 x 64 nodes, two per word.
const MAX_GRID_WORDS: usize = 16 * 64 * 64 / 2;

/// The pass's bindings: parameters, tables, input, static map, statistics,
/// defect list, sensor plane, band copies (the ISP pass's first eight).
const BINDINGS: u32 = 8;
/// Push constant words of the plane and statistics kernels
/// ([`crate::abi::push`]).
const PUSH_WORDS: u32 = crate::abi::push::WORDS;

/// The sensor tile sizes (taps per axis), largest first: the first whose
/// tiles fit every limit is used.
const TILE_LADDER: [(u32, u32); 8] = [
    (64, 32),
    (32, 32),
    (32, 16),
    (16, 16),
    (16, 8),
    (8, 8),
    (4, 4),
    (2, 2),
];

/// What a pass refuses.
#[derive(Debug, thiserror::Error)]
pub enum SensorPassError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Param(#[from] ParamError),
    #[error(transparent)]
    Slot(#[from] SlotError),
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    NotBuilt(#[from] NotBuilt),
    #[error("the plan exceeds the sensor kernels' limits: {0}")]
    Limit(String),
    #[error("the {0} is not the frame's size")]
    Size(&'static str),
    #[error("{bands} bands for {rows} tile rows")]
    Bands { bands: u32, rows: u32 },
    #[error("slot {slot} of {RING_SLOTS} does not exist")]
    NoSuchSlot { slot: usize },
    #[error("slot {slot} is not ready: {missing}")]
    NotReady { slot: usize, missing: &'static str },
}

/// One stream's sensor-domain configuration.
#[derive(Debug, Clone, Copy)]
pub struct SensorStream<'a> {
    pub layout: &'a RawLayout,
    pub plan: &'a Plan,
    pub config: SensorConfig,
    pub static_map: Option<&'a DefectMap>,
    /// Row bands per frame: dispatches of the plane kernel.
    pub bands: u32,
}

/// The tables a slot's kernels read.
#[derive(Debug, Clone, Copy)]
pub struct SensorTables<'a> {
    pub grid: &'a GainGrid,
    pub thresholds: &'a DefectThresholds,
    pub bins: &'a HistogramBins,
}

/// One frame's defect list as the GPU wrote it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDefects {
    /// Every detection in the window, listed or not.
    pub detections: u32,
    /// The listed entries (`DefectList::encode`), in the GPU's order.
    pub entries: Vec<u32>,
}

/// One axis of the tile entries, checked.
struct AxisEntries {
    words: Vec<u32>,
    /// The widest raw region.
    max_raw: u32,
    /// The most window quad rows (or columns) a tile owns.
    max_owned_quads: u32,
}

/// One axis of a plan, as the tile entries need it.
struct Axis<'a> {
    name: &'static str,
    taps: &'a [Range<u32>],
    owned: &'a [Range<u32>],
    active: Range<u32>,
    rect: Range<u32>,
    window: Range<u32>,
    quads: u32,
    zones: u32,
    d: u32,
}

impl Axis<'_> {
    fn limit(&self, what: &str) -> SensorPassError {
        SensorPassError::Limit(format!("{} axis: {what}", self.name))
    }

    fn zone_of(&self, c: u32) -> u32 {
        // q < quads ≤ 16 384 and zones ≤ 32: the product fits u32.
        (c - self.window.start) / 2 * self.zones / self.quads
    }

    /// The zone of an owned range's first quad, and where the next zone
    /// starts (the range's end when it holds one zone).
    fn zones_of(&self, owned: &Range<u32>) -> Result<(u32, u32), SensorPassError> {
        if owned.is_empty() {
            return Ok((0, owned.start));
        }
        let first = self.zone_of(owned.start);
        let last = self.zone_of(owned.end - 2);
        if last == first {
            return Ok((first, owned.end));
        }
        if last != first + 1 {
            return Err(self.limit("a tile spans more than two zones"));
        }
        let q = ((first + 1) * self.quads).div_ceil(self.zones);
        let split = self.window.start + 2 * q;
        let exact = split > owned.start
            && split < owned.end
            && self.zone_of(split) == first + 1
            && self.zone_of(split - 2) == first;
        if !exact {
            return Err(self.limit("a zone boundary does not fall on a quad"));
        }
        Ok((first, split))
    }

    fn entries(&self) -> Result<AxisEntries, SensorPassError> {
        if self.taps.len() != self.owned.len() || self.taps.is_empty() {
            return Err(self.limit("taps and owned ranges differ in count"));
        }
        let mut words = Vec::with_capacity(self.taps.len() * table::TILE_WORDS);
        let mut plane_cursor = self.rect.start;
        let mut window_cursor = self.window.start;
        let (mut max_raw, mut max_owned_quads) = (0, 0);
        for (taps, owned) in self.taps.iter().zip(self.owned) {
            let inside_active = taps.start >= self.active.start
                && taps.end <= self.active.end
                && taps.start < taps.end;
            if !inside_active {
                return Err(self.limit("a tile's taps leave the active area"));
            }
            let raw_lo = taps.start.saturating_sub(self.d).max(self.active.start);
            let raw_hi = (taps.end + self.d).min(self.active.end);
            max_raw = max_raw.max(raw_hi - raw_lo);
            if !owned.is_empty() {
                let fits = owned.start >= taps.start
                    && owned.end <= taps.end
                    && owned.start == window_cursor
                    && owned.start % 2 == 0
                    && owned.end % 2 == 0;
                if !fits {
                    return Err(self.limit("the owned ranges do not partition the window"));
                }
                window_cursor = owned.end;
                max_owned_quads = max_owned_quads.max(owned.len() as u32 / 2);
            }
            if taps.start > plane_cursor {
                return Err(self.limit("the tiles' taps leave a gap in the sensor rectangle"));
            }
            let plane_end = taps.end.min(self.rect.end).max(plane_cursor);
            let (zone, split) = self.zones_of(owned)?;
            words.extend_from_slice(&[
                raw_lo,
                raw_hi,
                taps.start,
                taps.end,
                owned.start,
                owned.end,
                plane_cursor,
                plane_end,
                zone,
                split,
            ]);
            plane_cursor = plane_end;
        }
        if plane_cursor != self.rect.end {
            return Err(self.limit("the tiles' taps do not reach the sensor rectangle's end"));
        }
        if window_cursor != self.window.end {
            return Err(self.limit("the owned ranges do not reach the window's end"));
        }
        Ok(AxisEntries {
            words,
            max_raw,
            max_owned_quads,
        })
    }

    /// The raw samples this axis's tiles load (each entry starts with its
    /// raw range).
    fn raw_sum(entries: &AxisEntries) -> u64 {
        entries
            .words
            .chunks(table::TILE_WORDS)
            .map(|e| u64::from(e[1] - e[0]))
            .sum()
    }
}

fn span(start: u32, length: u32) -> Range<u32> {
    start..start + length
}

/// One axis of the sensor tiles: the sensor rectangle cut on the absolute
/// grid of `size` (even), each tile's taps its own samples, its owned part
/// the window inside it (whole quads: the window and the grid are even).
fn tile_ranges(
    rect: &Range<u32>,
    window: &Range<u32>,
    size: u32,
) -> (Vec<Range<u32>>, Vec<Range<u32>>) {
    let mut taps = Vec::new();
    let mut owned = Vec::new();
    let mut start = rect.start;
    while start < rect.end {
        let end = ((start / size + 1) * size).min(rect.end);
        let (o0, o1) = (start.max(window.start), end.min(window.end));
        owned.push(if o0 < o1 { o0..o1 } else { start..start });
        taps.push(start..end);
        start = end;
    }
    (taps, owned)
}

/// The channels word: each position's statistics channel, mono, and where
/// the greens are.
fn channels_word(layout: &RawLayout) -> u32 {
    let cfa = layout.cfa();
    let mut word = 0;
    for position in 0..4 {
        word |= (cfa.stats_index(position) as u32) << (2 * position);
    }
    if cfa.is_mono() {
        word |= table::CH_MONO;
    }
    if matches!(cfa.channel(0), Some(Channel::Gr | Channel::Gb)) {
        word |= table::CH_GREEN_DIAGONAL;
    }
    word
}

/// `n` bands of `rows` tile rows, as even as the division allows.
pub(crate) fn band_ranges(n: u32, rows: u32) -> Vec<Range<u32>> {
    (0..n).map(|b| b * rows / n..(b + 1) * rows / n).collect()
}

/// One dispatch of a frame: its kernel, its pass's name, its push
/// constants and workgroups.
pub(crate) struct Unit {
    pub(crate) kernel: usize,
    pub(crate) pass: &'static str,
    pub(crate) push: Vec<u32>,
    pub(crate) groups: [u32; 3],
}

/// The plane kernel's cut of the sensor rectangle: the sensor tiles (the
/// largest ladder size whose raw region fits the kernel's tile, whose owned
/// rows fit its row accumulator, and whose tiles each span at most two
/// zones per axis) and the band copies of the statistics.
pub(crate) struct SensorCut {
    /// The tile entries, x then y.
    entries: Vec<u32>,
    entries_x: usize,
    /// Taps per tile and axis.
    pub(crate) size: (u32, u32),
    /// Tiles per axis: the plane kernel's workgroups.
    pub(crate) tiles: (u32, u32),
    /// The widest and tallest raw region a tile loads.
    pub(crate) raw: (u32, u32),
    /// Raw samples the plane kernel loads per frame, all tiles.
    pub(crate) raw_samples: u64,
    /// Tile rows per band copy, and the copies.
    pub(crate) rows_per_copy: u32,
    pub(crate) copies: u32,
}

impl SensorCut {
    pub(crate) fn new(layout: &RawLayout, plan: &Plan) -> Result<Self, SensorPassError> {
        let active = layout.active();
        let rect = plan.sensor_rect;
        let window = &plan.window;
        if !active.contains_rect(&rect) || !rect.contains_rect(&window.rect) {
            return Err(SensorPassError::Limit(
                "the window, the sensor rectangle and the active area do not nest".into(),
            ));
        }
        if !rect.x.is_multiple_of(2) || !rect.width.is_multiple_of(2) {
            return Err(SensorPassError::Limit(
                "the sensor rectangle's x or width is odd: the plane packs two samples a word"
                    .into(),
            ));
        }
        let d = plan.tiles.dpc_halo;
        let rect_x = span(rect.x, rect.width);
        let rect_y = span(rect.y, rect.height);
        let window_x = span(window.rect.x, window.rect.width);
        let window_y = span(window.rect.y, window.rect.height);
        let mut first_error = None;
        for (w, h) in TILE_LADDER {
            let (taps_x, owned_x) = tile_ranges(&rect_x, &window_x, w);
            let (taps_y, owned_y) = tile_ranges(&rect_y, &window_y, h);
            let x = Axis {
                name: "x",
                taps: &taps_x,
                owned: &owned_x,
                active: span(active.x, active.width),
                rect: rect_x.clone(),
                window: window_x.clone(),
                quads: window.quads_x,
                zones: window.zones_x,
                d,
            }
            .entries();
            let y = Axis {
                name: "y",
                taps: &taps_y,
                owned: &owned_y,
                active: span(active.y, active.height),
                rect: rect_y.clone(),
                window: window_y.clone(),
                quads: window.quads_y,
                zones: window.zones_y,
                d,
            }
            .entries();
            match (x, y) {
                (Ok(x), Ok(y)) => {
                    let samples = u64::from(x.max_raw) * u64::from(y.max_raw);
                    if samples <= u64::from(TILE_SAMPLES) && y.max_owned_quads <= ROWS_CAP {
                        let tiles = (taps_x.len() as u32, taps_y.len() as u32);
                        let rows_per_copy = tiles.1.div_ceil(COPY_CAP);
                        let mut entries = x.words.clone();
                        entries.extend_from_slice(&y.words);
                        return Ok(SensorCut {
                            entries,
                            entries_x: x.words.len(),
                            size: (w, h),
                            tiles,
                            raw: (x.max_raw, y.max_raw),
                            raw_samples: Axis::raw_sum(&x) * Axis::raw_sum(&y),
                            rows_per_copy,
                            copies: tiles.1.div_ceil(rows_per_copy),
                        });
                    }
                    first_error.get_or_insert_with(|| {
                        format!(
                            "{w}x{h} tiles load {samples} samples, own {} quad rows",
                            y.max_owned_quads
                        )
                    });
                }
                (Err(e), _) | (_, Err(e)) => {
                    first_error.get_or_insert_with(|| e.to_string());
                }
            }
        }
        Err(SensorPassError::Limit(format!(
            "no sensor tile fits: {}",
            first_error.unwrap_or_default()
        )))
    }

    /// The x and y tile entries.
    fn axes(&self) -> (&[u32], &[u32]) {
        self.entries.split_at(self.entries_x)
    }

    /// The sensor domain's dispatches over `bands` bands: the plane kernel
    /// per band of tile rows (none for an empty band), then the statistics
    /// sum when the frame has statistics; each pushes `plane_base`, the
    /// plane's first word in binding 6, third ([`crate::abi::push`]).
    pub(crate) fn units(&self, bands: u32, stats: bool, plane_base: u32) -> Vec<Unit> {
        let mut units: Vec<Unit> = band_ranges(bands, self.tiles.1)
            .into_iter()
            .filter(|rows| !rows.is_empty())
            .map(|rows| Unit {
                kernel: 0,
                pass: PASSES[0],
                push: vec![rows.start, self.rows_per_copy, plane_base],
                groups: [self.tiles.0, rows.end - rows.start, 1],
            })
            .collect();
        if stats {
            units.push(Unit {
                kernel: 1,
                pass: PASSES[1],
                push: vec![self.copies, 0, plane_base],
                groups: [COPY_WORDS.div_ceil(WORKGROUP_INVOCATIONS), 1, 1],
            });
        }
        units
    }
}

/// The sensor tables' places in a tables buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SensorOffsets {
    thresholds: usize,
    bins: usize,
    columns: usize,
    rows: usize,
    tiles_x: usize,
    tiles_y: usize,
    /// The first word past the tile entries.
    pub(crate) end: usize,
    /// The gain grid's nodes: [`SensorOffsets::end`] unless the caller
    /// places more tables before them.
    pub(crate) grid: usize,
}

impl SensorOffsets {
    /// The sensor tables from word `first` on: the thresholds, the bins,
    /// the gain grid's column and row positions, the tile entries.
    pub(crate) fn new(first: usize, layout: &RawLayout, cut: &SensorCut) -> Self {
        let thresholds = first;
        let bins = thresholds + THRESHOLD_ENTRIES;
        let columns = bins + BIN_TABLE_ENTRIES;
        let rows = columns + layout.width() as usize;
        let tiles_x = rows + layout.height() as usize;
        let tiles_y = tiles_x + cut.entries_x;
        let end = tiles_x + cut.entries.len();
        SensorOffsets {
            thresholds,
            bins,
            columns,
            rows,
            tiles_x,
            tiles_y,
            end,
            grid: end,
        }
    }

    /// Words of the tables up to the largest gain grid.
    pub(crate) fn words(&self) -> usize {
        self.grid + MAX_GRID_WORDS
    }

    /// The stream's constant sensor words: the header's places, the static
    /// map's presence, the channels word and the tile entries.
    pub(crate) fn put_constant(
        &self,
        words: &mut [u32],
        layout: &RawLayout,
        cut: &SensorCut,
        has_map: bool,
    ) -> Result<(), SensorPassError> {
        let header = [
            (table::THRESHOLDS, self.thresholds),
            (table::BINS, self.bins),
            (table::GRID, self.grid),
            (table::COLUMNS, self.columns),
            (table::ROWS, self.rows),
            (table::TILES_X, self.tiles_x),
            (table::TILES_Y, self.tiles_y),
        ];
        for (at, offset) in header {
            words[at] = u32::try_from(offset)
                .map_err(|_| SensorPassError::Limit("a table offset exceeds u32".into()))?;
        }
        words[table::STATIC_MAP] = u32::from(has_map);
        words[table::CHANNELS] = channels_word(layout);
        let (x, y) = cut.axes();
        words[self.tiles_x..self.tiles_x + x.len()].copy_from_slice(x);
        words[self.tiles_y..self.tiles_y + y.len()].copy_from_slice(y);
        Ok(())
    }

    /// The frame's sensor tables: thresholds, bins, the gain grid with its
    /// column and row positions.
    pub(crate) fn put_tables(
        &self,
        words: &mut [u32],
        layout: &RawLayout,
        tables: &SensorTables<'_>,
    ) -> Result<(), SensorPassError> {
        let grid = tables.grid;
        if (grid.width(), grid.height()) != (layout.width(), layout.height()) {
            return Err(SensorPassError::Size("gain grid"));
        }
        let put = |words: &mut [u32], at: usize, values: &[u32]| {
            words[at..at + values.len()].copy_from_slice(values);
        };
        put(words, self.thresholds, tables.thresholds.words());
        put(words, self.bins, tables.bins.words());
        let columns: Vec<u32> = grid
            .columns()
            .into_iter()
            .map(|(cell, weight)| cell | (weight << 16))
            .collect();
        put(words, self.columns, &columns);
        let rows: Vec<u32> = (0..grid.height())
            .map(|y| {
                let (cell, weight) = grid.row(y);
                cell | (weight << 16)
            })
            .collect();
        put(words, self.rows, &rows);
        let grid_words = grid.to_words();
        if grid_words.len() > MAX_GRID_WORDS {
            return Err(SensorPassError::Limit(
                "the gain grid has more nodes than the tables hold".into(),
            ));
        }
        put(words, self.grid, &grid_words);
        Ok(())
    }
}

/// The statistics slot's header for `frame`, written before the frame.
pub(crate) fn stats_header(
    shape: SlotShape,
    plan: &Plan,
    grid: &GainGrid,
    frame: &FrameParams,
) -> [u32; HEADER_WORDS] {
    let slot = StatsSlot::new(
        shape,
        &SlotHeader {
            frame_index: frame.frame_index,
            timestamp_ns: frame.timestamp_ns,
            window: plan.window.rect,
            gain_grid_id: grid.id(),
        },
    );
    let mut header = [0u32; HEADER_WORDS];
    header.copy_from_slice(&slot.words()[..HEADER_WORDS]);
    if shape.phase_sums {
        // The slot decodes its own shape from this bit; finalize sets the
        // rest of the word after the frame.
        header[slot_word::FLAGS] = slot_flag::PHASE_SUMS;
    }
    header
}

/// A slot's defect list.
pub(crate) fn read_defects(
    pass: &KernelPass<'_, '_>,
    buffer: BufferId,
    capacity: u32,
) -> Result<GpuDefects, GpuError> {
    let mut count = [0u32];
    pass.read(buffer, 0, &mut count)?;
    let mut entries = vec![0u32; count[0].min(capacity) as usize];
    pass.read(buffer, 1, &mut entries)?;
    Ok(GpuDefects {
        detections: count[0],
        entries,
    })
}

/// [`read_defects`] into `out`, with no allocation once `out.entries` has
/// room for `capacity` entries.
pub(crate) fn read_defects_into(
    pass: &KernelPass<'_, '_>,
    buffer: BufferId,
    capacity: u32,
    out: &mut GpuDefects,
) -> Result<(), GpuError> {
    let mut count = [0u32];
    pass.read(buffer, 0, &mut count)?;
    out.detections = count[0];
    out.entries.clear();
    out.entries.resize(count[0].min(capacity) as usize, 0);
    pass.read(buffer, 1, &mut out.entries)
}

/// [`read_stats`] into `out`, a slot of the stream's shape, with no
/// allocation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn read_stats_into(
    pass: &KernelPass<'_, '_>,
    buffer: BufferId,
    defects: &GpuDefects,
    config: &SensorConfig,
    bands: u32,
    frame: &FrameParams,
    out: &mut StatsSlot,
) -> Result<(), SensorPassError> {
    out.refill(|words| pass.read(buffer, 0, words).map_err(SensorPassError::from))?;
    let listed = defects.entries.len() as u32;
    let counters = out.counters_mut();
    counters[Counter::Listed.index()] = listed;
    counters[Counter::ListDropped.index()] = defects.detections - listed;
    out.finalize(config.corrupt_ppm, bands, frame.temporal_reset, false);
    Ok(())
}

/// A slot's statistics read back and finalised (list counters, flags) as
/// the CPU reference finalises its slot.
pub(crate) fn read_stats(
    pass: &KernelPass<'_, '_>,
    buffer: BufferId,
    shape: SlotShape,
    defects: &GpuDefects,
    config: &SensorConfig,
    bands: u32,
    frame: &FrameParams,
) -> Result<StatsSlot, SensorPassError> {
    let mut words = vec![0u32; shape.words()];
    pass.read(buffer, 0, &mut words)?;
    let mut stats = StatsSlot::from_words(words)?;
    let listed = defects.entries.len() as u32;
    let counters = stats.counters_mut();
    counters[Counter::Listed.index()] = listed;
    counters[Counter::ListDropped.index()] = defects.detections - listed;
    stats.finalize(config.corrupt_ppm, bands, frame.temporal_reset, false);
    Ok(stats)
}

#[derive(Debug, Clone, Copy)]
struct SlotState {
    params: BufferId,
    tables: BufferId,
    stats: BufferId,
    defects: BufferId,
    /// The id and node counts of the grid the tables hold.
    tables_grid: Option<(u32, u32, u32)>,
    /// The frame `prepare` wrote.
    frame: Option<FrameParams>,
    bound: bool,
}

/// The sensor domain of one stream on the GPU (see the module
/// documentation).
pub struct SensorPass<'p, 'd> {
    pass: KernelPass<'p, 'd>,
    layout: RawLayout,
    plan: Plan,
    config: SensorConfig,
    shape: SlotShape,
    cut: SensorCut,
    bands: u32,
    offsets: SensorOffsets,
    /// The stream's constant tables (header and tile entries).
    constant: Vec<u32>,
    map: BufferId,
    plane: BufferId,
    copies: BufferId,
    slots: Vec<SlotState>,
}

impl<'p, 'd> SensorPass<'p, 'd> {
    /// Checks `stream` against the kernels' limits, cuts the sensor tiles,
    /// then creates the pipelines, the ring's buffers, the static map, the
    /// band copies and the plane.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        stream: &SensorStream<'_>,
    ) -> Result<Self, SensorPassError> {
        let layout = *stream.layout;
        let plan = stream.plan;
        let cut = SensorCut::new(&layout, plan)?;
        if stream.bands == 0 || stream.bands > cut.tiles.1 {
            return Err(SensorPassError::Bands {
                bands: stream.bands,
                rows: cut.tiles.1,
            });
        }
        if cut.tiles.0 > 65_535 || cut.tiles.1 > 65_535 {
            return Err(SensorPassError::Limit(
                "too many workgroups for one dispatch".into(),
            ));
        }
        let kernels = sensor_kernels(plane_spec(
            &layout,
            plan,
            &stream.config,
            stream.static_map.is_some(),
        ))?;
        if kernels
            .iter()
            .any(|kernel| kernel.workgroup_size != [WORKGROUP_INVOCATIONS, 1, 1])
        {
            return Err(SensorPassError::Limit(
                "the kernel's workgroup is not the planner's".into(),
            ));
        }
        if let Some(map) = stream.static_map {
            if (map.width(), map.height()) != (layout.width(), layout.height()) {
                return Err(SensorPassError::Size("static map"));
            }
        }
        let offsets = SensorOffsets::new(table::HEADER_WORDS, &layout, &cut);
        let mut constant = vec![0u32; offsets.words()];
        offsets.put_constant(&mut constant, &layout, &cut, stream.static_map.is_some())?;
        let mut pass = KernelPass::with_kernels(
            device,
            &kernels,
            PassLayout {
                bindings: BINDINGS,
                push_constant_words: PUSH_WORDS,
                slots: RING_SLOTS,
                subgroup_size: None,
                subgroup_arithmetic: true,
                subgroup_shuffle: false,
                stage_stamps: 0,
            },
        )?;
        let shape = SlotShape::from_window(&plan.window);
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
                words: 1 + stream.config.list_capacity as usize,
                memory: BufferMemory::HostRead,
                clearable: true,
            })?;
            slots.push(SlotState {
                params,
                tables,
                stats,
                defects,
                tables_grid: None,
                frame: None,
                bound: false,
            });
        }
        let map_words = stream.static_map.map_or(&[0u32][..], |map| map.words());
        let map = pass.add_buffer(BufferSpec {
            words: map_words.len().max(1),
            memory: BufferMemory::HostWrite,
            clearable: false,
        })?;
        pass.write(map, 0, map_words)?;
        let plane = pass.add_buffer(BufferSpec {
            words: (plan.sensor_rect.area() / u64::from(crate::abi::plane_half::SAMPLES_PER_WORD))
                as usize,
            memory: BufferMemory::HostRead,
            clearable: false,
        })?;
        let copies = pass.add_buffer(BufferSpec {
            words: (cut.copies * COPY_WORDS) as usize,
            memory: BufferMemory::Device,
            clearable: true,
        })?;
        Ok(Self {
            pass,
            layout,
            plan: plan.clone(),
            config: stream.config,
            shape,
            cut,
            bands: stream.bands,
            offsets,
            constant,
            map,
            plane,
            copies,
            slots,
        })
    }

    fn slot(&self, slot: usize) -> Result<SlotState, SensorPassError> {
        self.slots
            .get(slot)
            .copied()
            .ok_or(SensorPassError::NoSuchSlot { slot })
    }

    fn slot_mut(&mut self, slot: usize) -> Result<&mut SlotState, SensorPassError> {
        self.slots
            .get_mut(slot)
            .ok_or(SensorPassError::NoSuchSlot { slot })
    }

    /// Row bands per frame.
    pub fn bands(&self) -> u32 {
        self.bands
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Taps per sensor tile and axis, and the tiles per axis.
    pub fn tiles(&self) -> ((u32, u32), (u32, u32)) {
        (self.cut.size, self.cut.tiles)
    }

    /// The subgroup size the driver compiled the plane kernel with, when
    /// known.
    pub fn compiled_subgroup_size(&self) -> Option<u32> {
        self.pass.compiled_subgroup_size()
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
    ) -> Result<(), SensorPassError> {
        self.layout.check_buffer(input.size())?;
        let s = self.slot(slot)?;
        self.pass.bind(
            slot,
            &[
                Binding::Owned(s.params),
                Binding::Owned(s.tables),
                Binding::Imported(input),
                Binding::Owned(self.map),
                Binding::Owned(s.stats),
                Binding::Owned(s.defects),
                Binding::Owned(self.plane),
                Binding::Owned(self.copies),
            ],
        )?;
        self.slot_mut(slot)?.bound = true;
        Ok(())
    }

    /// Writes `slot`'s tables: the constant ones with the frame's
    /// thresholds, bins and gain grid.
    pub fn write_tables(
        &mut self,
        slot: usize,
        tables: &SensorTables<'_>,
    ) -> Result<(), SensorPassError> {
        let mut words = self.constant.clone();
        self.offsets.put_tables(&mut words, &self.layout, tables)?;
        let s = self.slot(slot)?;
        self.pass.write(s.tables, 0, &words)?;
        let grid = tables.grid;
        self.slot_mut(slot)?.tables_grid = Some((grid.id(), grid.nodes_x(), grid.nodes_y()));
        Ok(())
    }

    fn stats_on(&self, frame: &FrameParams) -> bool {
        self.config.stats && !frame.stats_skipped
    }

    /// Writes `slot`'s parameter block and statistics header for `frame`,
    /// with `grid` (which the slot's tables must hold) and `noise`.
    pub fn prepare(
        &mut self,
        slot: usize,
        grid: &GainGrid,
        noise: &NoiseAtGain,
        frame: &FrameParams,
    ) -> Result<(), SensorPassError> {
        let s = self.slot(slot)?;
        if s.tables_grid != Some((grid.id(), grid.nodes_x(), grid.nodes_y())) {
            return Err(SensorPassError::NotReady {
                slot,
                missing: "tables for this gain grid",
            });
        }
        let block = ParamBlock::new(&ParamInputs {
            layout: &self.layout,
            plan: &self.plan,
            grid,
            noise,
            config: &self.config,
            frame,
            band: BandParams {
                index: 0,
                count: self.bands,
                first_row: 0,
                end_row: self.plan.tiles.tiles_y,
            },
            stages: None,
        })?;
        self.pass.write(s.params, 0, &block.to_words())?;
        if self.stats_on(frame) {
            let header = stats_header(self.shape, &self.plan, grid, frame);
            self.pass.write(s.stats, 0, &header)?;
        }
        self.slot_mut(slot)?.frame = Some(*frame);
        Ok(())
    }

    /// Submits `slot`: the statistics' and band copies' clears (when the
    /// frame has statistics), the list's count clear, the plane kernel per
    /// band, then the statistics sum.
    pub fn submit(&mut self, slot: usize) -> Result<InFlight, SensorPassError> {
        let s = self.slot(slot)?;
        if !s.bound {
            return Err(SensorPassError::NotReady {
                slot,
                missing: "an input",
            });
        }
        let Some(frame) = s.frame else {
            return Err(SensorPassError::NotReady {
                slot,
                missing: "a prepared frame",
            });
        };
        let stats = self.stats_on(&frame);
        let mut program = Vec::new();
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
                words: u64::from(self.cut.copies * COPY_WORDS),
                value: 0,
            });
        }
        program.push(Step::Clear {
            buffer: s.defects,
            first: 0,
            words: 1,
            value: 0,
        });
        let mut kernel = 0;
        for unit in self.cut.units(self.bands, stats, 0) {
            if unit.kernel != kernel {
                program.push(Step::Barrier);
                program.push(Step::Kernel(unit.kernel));
                kernel = unit.kernel;
            }
            program.push(Step::Dispatch {
                push: unit.push,
                groups: unit.groups,
            });
        }
        Ok(self.pass.submit(slot, &program)?)
    }

    /// Waits for `in_flight` on its sync_file.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<KernelCompletion, SensorPassError> {
        Ok(self.pass.complete(in_flight)?)
    }

    /// `slot`'s defect list.
    pub fn read_defects(&self, slot: usize) -> Result<GpuDefects, SensorPassError> {
        let s = self.slot(slot)?;
        Ok(read_defects(
            &self.pass,
            s.defects,
            self.config.list_capacity,
        )?)
    }

    /// `slot`'s statistics, finalised as the CPU reference finalises its
    /// slot; `None` for a frame without them.
    pub fn read_stats(&self, slot: usize) -> Result<Option<StatsSlot>, SensorPassError> {
        let s = self.slot(slot)?;
        let Some(frame) = s.frame else {
            return Err(SensorPassError::NotReady {
                slot,
                missing: "a prepared frame",
            });
        };
        if !self.stats_on(&frame) {
            return Ok(None);
        }
        let defects = self.read_defects(slot)?;
        read_stats(
            &self.pass,
            s.stats,
            self.shape,
            &defects,
            &self.config,
            self.bands,
            &frame,
        )
        .map(Some)
    }

    /// The sensor plane, the last completed frame's: one half per sample
    /// of the sensor rectangle, in plane order ([`crate::abi::plane_half`],
    /// what [`crate::cpu::SensorPlane::s5_halves`] gives on the CPU).
    pub fn read_plane_halves(&self) -> Result<Vec<u16>, SensorPassError> {
        let area = self.plan.sensor_rect.area() as usize;
        let mut words = vec![0u32; area / crate::abi::plane_half::SAMPLES_PER_WORD as usize];
        self.pass.read(self.plane, 0, &mut words)?;
        Ok(words
            .iter()
            .flat_map(|&w| [w as u16, (w >> 16) as u16])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing, Rect};
    use crate::plan::{plan, PlanRequest};

    /// Every bench size's plan cuts into sensor tiles within the kernels'
    /// limits, and the tile entries partition the sensor rectangle and the
    /// window.
    #[test]
    fn the_bench_plans_fit_the_kernels() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        for (w, h) in [
            (640, 480),
            (854, 480),
            (1280, 720),
            (1920, 1080),
            (3840, 2160),
            (3852, 2176),
        ] {
            let p = plan(&layout, &PlanRequest::new(w, h)).unwrap();
            assert!(p.sensor_rect.x.is_multiple_of(2) && p.sensor_rect.width.is_multiple_of(2));
            let cut = SensorCut::new(&layout, &p).unwrap();
            assert!(u64::from(cut.raw.0) * u64::from(cut.raw.1) <= u64::from(TILE_SAMPLES));
            assert!(cut.copies <= COPY_CAP, "{w}x{h}");
            let (x, y) = cut.axes();
            for (axis, rect) in [
                (x, span(p.sensor_rect.x, p.sensor_rect.width)),
                (y, span(p.sensor_rect.y, p.sensor_rect.height)),
            ] {
                let planes: Vec<(u32, u32)> = axis
                    .chunks(table::TILE_WORDS)
                    .map(|e| (e[6], e[7]))
                    .collect();
                assert_eq!(planes.first().unwrap().0, rect.start);
                assert_eq!(planes.last().unwrap().1, rect.end);
                assert!(planes.windows(2).all(|p| p[0].1 == p[1].0));
                for e in axis.chunks(table::TILE_WORDS) {
                    // raw ⊇ taps ⊇ plane, and the split inside the owned range.
                    assert!(e[0] <= e[2] && e[3] <= e[1]);
                    assert!(e[2] <= e[6] && e[7] <= e[3]);
                    assert!(e[9] >= e[4] && e[9] <= e[5]);
                }
            }
        }
    }

    /// The plane packs two samples a word, so a sensor rectangle with an
    /// odd x or width is refused.
    #[test]
    fn rect_parity_limit() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let even = plan(&layout, &PlanRequest::new(1280, 720)).unwrap();
        for (dx, dw) in [(1, 0), (0, 1)] {
            let mut p = even.clone();
            p.sensor_rect.x += dx;
            p.sensor_rect.width -= 2 * dx + dw;
            p.window.rect = Rect {
                x: p.sensor_rect.x + 3,
                y: p.sensor_rect.y + 2,
                width: 64,
                height: 64,
            };
            match SensorCut::new(&layout, &p) {
                Err(SensorPassError::Limit(m)) => assert!(m.contains("odd"), "{m}"),
                other => panic!("{dx} {dw}: {:?}", other.err()),
            }
        }
    }

    /// The capture side of a ring of `slots` (the capture driver fills a
    /// frame only while two buffers are queued): frame i fills during
    /// [i·P, (i+1)·P), is dequeued at (i+1)·P and requeued `latency[i]`
    /// later. The captured frames' indices.
    fn captured(slots: usize, period: u64, latency: &[u64]) -> Vec<usize> {
        let mut out: Vec<usize> = Vec::new();
        for j in 0..latency.len() {
            let start = j as u64 * period;
            let held = out
                .iter()
                .filter(|&&i| (i as u64 + 1) * period + latency[i] > start)
                .count();
            if slots.saturating_sub(held) >= 2 {
                out.push(j);
            }
        }
        out
    }

    /// What a late slot costs with [`RING_SLOTS`]: requeued within a
    /// period, every frame is captured; one slot out for 1.5 periods drops
    /// one frame (four slots would not), and the frame after the hole sees
    /// a 2-period gap, so its temporal plan halves the ages.
    #[test]
    fn a_late_slot_drops_one_frame_and_halves_the_ages() {
        use crate::cpu::TemporalClock;
        use crate::params::FrameParams;
        use crate::stream::TemporalVariant;
        assert_eq!(RING_SLOTS, 3);
        let period = 33_333_333u64;
        let on_time = vec![period; 30];
        assert_eq!(
            captured(RING_SLOTS, period, &on_time),
            (0..30).collect::<Vec<_>>()
        );
        let mut late = on_time.clone();
        late[10] = period * 3 / 2;
        let got = captured(RING_SLOTS, period, &late);
        let dropped: Vec<usize> = (0..30).filter(|j| !got.contains(j)).collect();
        assert_eq!(dropped, vec![12]);
        assert_eq!(captured(RING_SLOTS + 1, period, &late).len(), 30);
        let mut clock = TemporalClock::default();
        let mut halved = Vec::new();
        for &j in &got {
            let frame = FrameParams {
                timestamp_ns: j as u64 * period,
                ..FrameParams::default()
            };
            if clock
                .plan_frame(&frame, true, TemporalVariant::Doc, false, period)
                .halve_age
            {
                halved.push(j);
            }
            clock.record(&frame);
        }
        assert_eq!(halved, vec![13]);
    }

    #[test]
    fn the_channels_word_names_the_greens() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        // GRBG: Gr R B Gb at positions 0..3 (slot channels 1 0 3 2).
        assert_eq!(
            channels_word(&layout),
            [1u32, 0, 3, 2]
                .iter()
                .enumerate()
                .fold(0, |word, (position, &channel)| word
                    | (channel << (2 * position)))
                | table::CH_GREEN_DIAGONAL
        );
    }
}
