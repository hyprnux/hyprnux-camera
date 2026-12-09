//! The geometry planner: which sensor pixels an output stream reads, how it
//! reduces them, where its statistics window lies and how the work splits
//! into workgroup tiles and row bands (design §3, Geometry, Reduction rule,
//! Precision and tiles).
//!
//! Everything is exact. The step `s = min(aw/W, ah/H)` and every centre are
//! [`Ratio`]s, so the CPU reference and the kernels can never disagree on a
//! corner, and a tie (an origin exactly between two grid points) always
//! falls the same way: down.
//!
//! The read area is the largest centred rectangle at the output aspect
//! inside the area (the active area, or a crop of it). Its origin is the
//! value on the alignment grid nearest the exact centre, ties down, clamped
//! inside the area. The grid is 4 for `isp_reduce` on a 4-cell sensor, so the
//! Bayer and 4-cell phases hold, and 2 otherwise. When no aligned origin
//! fits, or the aligned origin misses P9's 0.5 output px, the area narrows by
//! a rule, not a table of sizes:
//!
//! 1. the natural step `s0`;
//! 2. the limiting axis shrunk to the widest extent exactly centred on an
//!    aligned origin, the other axis placed as in 1;
//! 3. steps on the half-integer ladder, from `floor(2·s0)/2` down; the first
//!    that places within P9 wins.
//!
//! Each try is kept in [`Plan::ladder`] for the bench report. The demosaic
//! modes that resample (area and cubic) sample at the exact centre, at
//! rational positions, so their centre error is 0 whatever the aligned
//! origin; the aligned origin then only anchors the tile grid.

use std::ops::Range;

use serde::Serialize;

use crate::layout::{RawLayout, Rect, MIN_ACTIVE};
use crate::ratio::Ratio;
use crate::tables::{AxisTable, TableError};

/// P9: the read area's centre error, in output pixels.
pub const P9_LIMIT: Ratio = Ratio::HALF;
/// The default statistics zones.
pub const DEFAULT_ZONES: (u32, u32) = (16, 12);
/// The most statistics zones per axis.
pub const MAX_ZONES: (u32, u32) = (32, 24);
/// The most row pairs of the row profile (the full mode height, 2176 rows).
pub const MAX_ROW_PAIRS: u32 = 1088;
/// Invocations per workgroup (the kernels', [`crate::abi::size`]).
pub use crate::abi::size::WORKGROUP as WORKGROUP_INVOCATIONS;
/// The raw tile with every halo stays within this many bytes.
pub const RAW_TILE_LIMIT: u64 = 24 * 1024;
/// The workgroup memory budget, under the device's 49 152 B limit.
pub const WORKGROUP_LIMIT: u64 = 32 * 1024;
/// Output pixels each side of a tile that S7's 5x5 filters read.
pub const OUTPUT_HALO: u32 = 2;
/// Sensor pixels each side the full-size demosaic reads around its taps
/// (the kernels', [`crate::abi::size`]).
pub use crate::abi::size::DEMOSAIC_HALO;
/// Workgroup bytes per raw sample: the u16 12.4 value and its u8 flags.
pub const RAW_SAMPLE_BYTES: u64 = 3;
/// Workgroup bytes per output pixel of the tile: f32 RGB.
pub const OUTPUT_PIXEL_BYTES: u64 = 12;
/// Output tile sizes, tried in order: 32x16 first, halved until it fits.
pub const TILE_LADDER: [(u32, u32); 6] = [(32, 16), (16, 16), (16, 8), (8, 8), (8, 4), (4, 4)];
/// The longest a row band may take on the shared queue.
pub const BAND_TARGET_NS: u64 = 2_000_000;
/// The largest signal a 12.4 plane sample can carry above its pedestal
/// (65535 − 1024): the bound every statistics overflow check uses.
pub const SIGNAL_CEILING: u64 = 65_535 - 1024;
/// Every statistics word is summed in 32-bit signed integers.
pub const STATS_WORD_LIMIT: u64 = 1 << 31;

/// The ISP pass's two S5 kernels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum EntryPoint {
    /// Block or footprint reduction straight from the sensor domain.
    IspReduce,
    /// Demosaic at sensor resolution, then resampling when `s ≠ 1`.
    IspFull,
}

impl EntryPoint {
    pub fn code(self) -> u32 {
        match self {
            Self::IspReduce => 0,
            Self::IspFull => 1,
        }
    }
}

/// How S5 turns sensor samples into output pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ReductionMode {
    /// An even 4x4 block per output, corner on the even grid.
    Block4,
    /// The coverage footprint of each output, averaged per colour.
    Footprint,
    /// Demosaic, then RGB area resampling.
    DemosaicArea,
    /// Demosaic, then a separable cubic with B = C = 1/3.
    DemosaicCubic,
    /// Demosaic only (s = 1).
    Demosaic,
}

impl ReductionMode {
    pub fn entry(self) -> EntryPoint {
        match self {
            Self::Block4 | Self::Footprint => EntryPoint::IspReduce,
            Self::DemosaicArea | Self::DemosaicCubic | Self::Demosaic => EntryPoint::IspFull,
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::Block4 => 0,
            Self::Footprint => 1,
            Self::DemosaicArea => 2,
            Self::DemosaicCubic => 3,
            Self::Demosaic => 4,
        }
    }

    /// Whether S5 samples the demosaiced RGB at rational positions from the
    /// exact centre (the resampling demosaic modes), rather than on the
    /// sensor grid from the aligned origin.
    pub fn samples_at_exact_centre(self) -> bool {
        matches!(self, Self::DemosaicArea | Self::DemosaicCubic)
    }

    /// Sensor pixels each side of a sampling position the resampling filter
    /// reads (`isp_full` only): the cubic's 2 output px, the area's half
    /// step plus one.
    fn filter_support(self, step: Ratio) -> i128 {
        match self {
            Self::DemosaicCubic => (step * Ratio::int(2)).ceil(),
            Self::DemosaicArea => (step * Ratio::HALF).ceil() + 1,
            Self::Block4 | Self::Footprint | Self::Demosaic => 0,
        }
    }
}

/// The 1080p variant of the bench: its mode fixed where the rule gives
/// the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum Variant {
    /// The 4x4 block (the default where the rule gives it).
    V1,
}

impl Variant {
    pub fn number(self) -> u32 {
        match self {
            Self::V1 => 1,
        }
    }

    fn mode(self) -> ReductionMode {
        match self {
            Self::V1 => ReductionMode::Block4,
        }
    }
}

/// The reduction rule's step bounds (per sensor, overridable from its
/// YAML): `1 < area_min ≤ reduce_min ≤ block_min ≤ block_max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ReductionRule {
    area_min: Ratio,
    reduce_min: Ratio,
    block_min: Ratio,
    block_max: Ratio,
}

impl Default for ReductionRule {
    /// The design's rule: cubic below 1.25, area below 1.5, footprint below
    /// 2, block from 2 to 4, footprint above 4.
    fn default() -> ReductionRule {
        ReductionRule {
            area_min: Ratio::new(5, 4).unwrap_or(Ratio::ONE),
            reduce_min: Ratio::new(3, 2).unwrap_or(Ratio::ONE),
            block_min: Ratio::int(2),
            block_max: Ratio::int(4),
        }
    }
}

impl ReductionRule {
    /// Refuses bounds out of order or not above 1.
    pub fn new(
        area_min: Ratio,
        reduce_min: Ratio,
        block_min: Ratio,
        block_max: Ratio,
    ) -> Result<ReductionRule, PlanError> {
        if !(Ratio::ONE < area_min
            && area_min <= reduce_min
            && reduce_min <= block_min
            && block_min <= block_max)
        {
            return Err(PlanError::Rule);
        }
        Ok(ReductionRule {
            area_min,
            reduce_min,
            block_min,
            block_max,
        })
    }

    /// The mode the rule gives at step `s ≥ 1`.
    pub fn mode(&self, s: Ratio) -> ReductionMode {
        if s <= Ratio::ONE {
            ReductionMode::Demosaic
        } else if s < self.area_min {
            ReductionMode::DemosaicCubic
        } else if s < self.reduce_min {
            ReductionMode::DemosaicArea
        } else if s >= self.block_min && s <= self.block_max {
            ReductionMode::Block4
        } else {
            ReductionMode::Footprint
        }
    }

    /// Whether `mode`, given as an override or a variant, may run at `s`:
    /// the block between its bounds, the footprint from `reduce_min`, plain
    /// demosaic at 1 only, the resampling demosaics above 1.
    pub fn allows(&self, mode: ReductionMode, s: Ratio) -> bool {
        match mode {
            ReductionMode::Block4 => s >= self.block_min && s <= self.block_max,
            ReductionMode::Footprint => s >= self.reduce_min,
            ReductionMode::Demosaic => s == Ratio::ONE,
            ReductionMode::DemosaicArea | ReductionMode::DemosaicCubic => s > Ratio::ONE,
        }
    }
}

/// What one output stream asks of the planner.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PlanRequest {
    pub output_width: u32,
    pub output_height: u32,
    /// A digital crop inside the active area; `None` reads the active area.
    pub crop: Option<Rect>,
    /// A mode forced in place of the rule's (validated against the step).
    pub mode_override: Option<ReductionMode>,
    /// A bench variant, only where the rule gives the block.
    pub variant: Option<Variant>,
    pub rule: ReductionRule,
    pub zones: (u32, u32),
    /// Per-zone, per-phase sums for online motif estimation.
    pub phase_sums: bool,
}

impl PlanRequest {
    /// A request for `width` × `height` with every default.
    pub fn new(width: u32, height: u32) -> PlanRequest {
        PlanRequest {
            output_width: width,
            output_height: height,
            crop: None,
            mode_override: None,
            variant: None,
            rule: ReductionRule::default(),
            zones: DEFAULT_ZONES,
            phase_sums: false,
        }
    }
}

/// The three stages of the narrowing ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LadderStage {
    Natural,
    LimitingAxis,
    HalfStep,
}

/// How one ladder try ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LadderOutcome {
    Accepted,
    /// The forced mode may not run at this step.
    ModeOutOfRange,
    /// The rule gives a mode of the other kernel at this step.
    EntryChanged,
    /// No origin on the alignment grid keeps the area inside.
    NoAlignedOrigin,
    /// The aligned origin misses P9.
    CentreError,
}

/// One try of the narrowing ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LadderTry {
    pub stage: LadderStage,
    pub step: Ratio,
    pub mode: Option<ReductionMode>,
    pub origin: Option<(u32, u32)>,
    /// The centre error per axis in output px, when an origin was placed.
    pub error: Option<(Ratio, Ratio)>,
    pub outcome: LadderOutcome,
}

/// The statistics window: the read area rounded inward to whole 2x2 quads on
/// the absolute even grid, and its zones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct StatsWindow {
    /// Absolute mode pixels; even origin, even size.
    pub rect: Rect,
    pub quads_x: u32,
    pub quads_y: u32,
    pub zones_x: u32,
    pub zones_y: u32,
    /// The most quads any zone holds.
    pub max_zone_quads: u32,
    pub phase_sums: bool,
}

impl StatsWindow {
    /// One row-profile entry per quad row.
    pub fn row_pairs(&self) -> u32 {
        self.quads_y
    }

    pub fn zones(&self) -> u32 {
        self.zones_x * self.zones_y
    }

    pub fn quads(&self) -> u64 {
        u64::from(self.quads_x) * u64::from(self.quads_y)
    }

    pub fn samples(&self) -> u64 {
        4 * self.quads()
    }

    /// The zone column of quad column `q` (0-based in the window).
    pub fn zone_x(&self, q: u32) -> u32 {
        // q < quads_x ≤ 16 384 and zones_x ≤ 32: the product fits u32.
        q * self.zones_x / self.quads_x
    }

    /// The zone row of quad row `q`.
    pub fn zone_y(&self, q: u32) -> u32 {
        q * self.zones_y / self.quads_y
    }
}

/// How the output is cut into workgroup tiles, and what each tile holds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TilePlan {
    pub tile_width: u32,
    pub tile_height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// The widest and tallest raw region a tile loads, every halo included.
    pub raw_span_x: u32,
    pub raw_span_y: u32,
    pub raw_bytes: u64,
    pub workgroup_bytes: u64,
    /// Sensor pixels to the same-colour neighbours of the defect test.
    pub dpc_halo: u32,
    /// The window columns (absolute, whole quads) each tile column owns for
    /// the statistics; together they partition the window exactly.
    pub owned_x: Vec<Range<u32>>,
    /// The window rows each tile row owns.
    pub owned_y: Vec<Range<u32>>,
    /// The sensor columns each tile column corrects (S3) and S5 reads: its
    /// taps, inside the active area. The raw columns it loads are these
    /// widened by `dpc_halo` each side, inside the active area.
    pub taps_x: Vec<Range<u32>>,
    /// The sensor rows each tile row corrects and S5 reads.
    pub taps_y: Vec<Range<u32>>,
}

/// A complete plan for one output stream.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Plan {
    /// The area the read area is centred in (active area or crop).
    pub area: Rect,
    pub output: (u32, u32),
    pub mode: ReductionMode,
    pub entry: EntryPoint,
    pub variant: Option<Variant>,
    pub step: Ratio,
    /// The alignment grid of the origin: 4 or 2.
    pub alignment: u32,
    /// The aligned origin (absolute mode pixels).
    pub read_origin: (u32, u32),
    /// `W·s` × `H·s`.
    pub read_size: (Ratio, Ratio),
    /// Where output pixel 0's footprint starts: the aligned origin, or the
    /// exact centre for the resampling demosaic modes.
    pub sampling_origin: (Ratio, Ratio),
    /// The distance from the exact centre per axis, in output px (P9).
    pub centre_error: (Ratio, Ratio),
    /// The region whose sensor-domain output (S1-S3) the pass uses: every
    /// tap, the window, and for `isp_full` the demosaic's reach.
    pub sensor_rect: Rect,
    pub window: StatsWindow,
    pub tiles: TilePlan,
    pub ladder: Vec<LadderTry>,
    /// The separable tap tables of `isp_reduce` (x then y).
    #[serde(skip)]
    pub tables: Option<(AxisTable, AxisTable)>,
}

/// An index bound the planner asserts before any pipeline exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum IndexBound {
    /// A tile owns window quads outside its own sensor-domain region.
    OwnedOutsideTile,
    /// A dispatch dimension above 65 535 workgroups.
    DispatchSize,
    /// A tap outside the area.
    TapOutsideArea,
    /// The sensor region or the window outside the active area.
    RegionOutsideActive,
}

/// A stream the planner refuses, before any pipeline is created.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PlanError {
    #[error("an output of {width}x{height} is empty, odd or beyond 32766 per side")]
    OutputSize { width: u32, height: u32 },
    #[error("crop {0:?} is not an even rectangle of at least {MIN_ACTIVE} px per side inside the active area")]
    Crop(Rect),
    #[error("the output needs step {0}: the ISP never upscales")]
    Upscale(Ratio),
    #[error("reduction rule bounds must satisfy 1 < area ≤ reduce ≤ block min ≤ block max")]
    Rule,
    #[error("a variant and a mode override were both given")]
    VariantAndOverride,
    #[error("variant {variant:?} needs the block range, but step {step} gives {mode:?}")]
    VariantNeedsBlockRange {
        variant: Variant,
        step: Ratio,
        mode: ReductionMode,
    },
    #[error("no read area centred within 0.5 output px exists for {width}x{height}")]
    NoCentredReadArea { width: u32, height: u32 },
    #[error("{x}x{y} zones: each axis takes 1 to 32x24 zones and no more than its quads")]
    Zones { x: u32, y: u32 },
    #[error("the statistics window holds no whole quad")]
    EmptyWindow,
    #[error("{0} row pairs exceed the profile's {MAX_ROW_PAIRS}")]
    RowPairs(u32),
    #[error("a statistics {what} could reach {bound}, at or beyond 2^31")]
    StatsOverflow { what: &'static str, bound: u64 },
    #[error("per-phase sums need a 4-cell layout")]
    PhaseSumsNeedQuad,
    #[error("no tile fits: the smallest needs {raw_bytes} B of raw tile and {workgroup_bytes} B of workgroup memory, or spans 3 zones")]
    NoTileFits {
        raw_bytes: u64,
        workgroup_bytes: u64,
    },
    #[error("index bound violated: {0:?}")]
    IndexBounds(IndexBound),
    #[error(transparent)]
    Table(#[from] TableError),
}

/// One axis of the area: its lowest coordinate, its extent, the output size
/// along it and the alignment grid's phase.
#[derive(Debug, Clone, Copy)]
struct Axis {
    lo: i128,
    ext: i128,
    out: i128,
    phase: i128,
}

/// The largest grid value at or below `v`.
fn grid_floor(v: i128, a: i128, phase: i128) -> i128 {
    phase + (v - phase).div_euclid(a) * a
}

/// The smallest grid value at or above `v`.
fn grid_ceil(v: i128, a: i128, phase: i128) -> i128 {
    let down = grid_floor(v, a, phase);
    if down == v {
        v
    } else {
        down + a
    }
}

/// The smallest even integer at or above `v`.
fn ceil2(v: Ratio) -> i128 {
    2 * (v * Ratio::HALF).ceil()
}

/// The largest even integer at or below `v`.
fn floor2(v: Ratio) -> i128 {
    2 * (v * Ratio::HALF).floor()
}

/// Places a read extent `r` on one axis: the exact centre, and the grid value
/// nearest it (ties down) clamped inside; `None` when no grid value fits.
fn place(axis: Axis, r: Ratio, a: i128) -> Option<(i128, Ratio)> {
    let ext = Ratio::int(axis.ext);
    if r > ext {
        return None;
    }
    let lo = Ratio::int(axis.lo);
    let centre = lo + (ext - r) * Ratio::HALF;
    let first = grid_ceil(axis.lo, a, axis.phase);
    let last = grid_floor((lo + ext - r).floor(), a, axis.phase);
    if first > last {
        return None;
    }
    let down = grid_floor(centre.floor(), a, axis.phase);
    let up = down + a;
    let nearest = if centre - Ratio::int(down) <= Ratio::int(up) - centre {
        down
    } else {
        up
    };
    Some((nearest.clamp(first, last), centre))
}

/// Converts a coordinate the planner proved inside the frame.
fn coord(v: i128) -> Result<u32, PlanError> {
    u32::try_from(v).map_err(|_| PlanError::IndexBounds(IndexBound::RegionOutsideActive))
}

struct Ladder<'a> {
    request: &'a PlanRequest,
    x: Axis,
    y: Axis,
    alignment: i128,
    entry: EntryPoint,
    fixed: Option<ReductionMode>,
    tries: Vec<LadderTry>,
}

/// An accepted placement.
struct Placed {
    step: Ratio,
    mode: ReductionMode,
    origin: (i128, i128),
    sampling: (Ratio, Ratio),
    error: (Ratio, Ratio),
}

impl Ladder<'_> {
    fn mode_at(&self, s: Ratio) -> Option<ReductionMode> {
        match self.fixed {
            Some(mode) => self.request.rule.allows(mode, s).then_some(mode),
            None => Some(self.request.rule.mode(s)),
        }
    }

    fn try_step(&mut self, stage: LadderStage, step: Ratio) -> Option<Placed> {
        if self.tries.iter().any(|t| t.step == step) || step < Ratio::ONE {
            return None;
        }
        let mut record = LadderTry {
            stage,
            step,
            mode: None,
            origin: None,
            error: None,
            outcome: LadderOutcome::ModeOutOfRange,
        };
        let placed = self.place_at(step, &mut record);
        self.tries.push(record);
        placed
    }

    fn place_at(&self, step: Ratio, record: &mut LadderTry) -> Option<Placed> {
        let mode = self.mode_at(step)?;
        record.mode = Some(mode);
        if mode.entry() != self.entry {
            record.outcome = LadderOutcome::EntryChanged;
            return None;
        }
        let rx = step * Ratio::int(self.x.out);
        let ry = step * Ratio::int(self.y.out);
        let (Some((ox, cx)), Some((oy, cy))) = (
            place(self.x, rx, self.alignment),
            place(self.y, ry, self.alignment),
        ) else {
            record.outcome = LadderOutcome::NoAlignedOrigin;
            return None;
        };
        record.origin = u32::try_from(ox).ok().zip(u32::try_from(oy).ok());
        let sampling = if mode.samples_at_exact_centre() {
            (cx, cy)
        } else {
            (Ratio::int(ox), Ratio::int(oy))
        };
        let err = |at: Ratio, centre: Ratio| (at - centre).abs().checked_div(step);
        let (Some(ex), Some(ey)) = (err(sampling.0, cx), err(sampling.1, cy)) else {
            return None;
        };
        record.error = Some((ex, ey));
        if ex > P9_LIMIT || ey > P9_LIMIT {
            record.outcome = LadderOutcome::CentreError;
            return None;
        }
        record.outcome = LadderOutcome::Accepted;
        Some(Placed {
            step,
            mode,
            origin: (ox, oy),
            sampling,
            error: (ex, ey),
        })
    }

    fn run(&mut self, s0: Ratio) -> Option<Placed> {
        if let Some(p) = self.try_step(LadderStage::Natural, s0) {
            return Some(p);
        }
        // The limiting axis: x when aw/W ≤ ah/H.
        let x_limits = self.x.ext * self.y.out <= self.y.ext * self.x.out;
        let axis = if x_limits { self.x } else { self.y };
        let first = grid_ceil(axis.lo, self.alignment, axis.phase);
        let extent = axis.ext - 2 * (first - axis.lo);
        if extent > 0 {
            if let Some(step) = Ratio::new(extent, axis.out) {
                if let Some(p) = self.try_step(LadderStage::LimitingAxis, step) {
                    return Some(p);
                }
            }
        }
        let top = (s0 * Ratio::int(2)).floor();
        for k in (2..=top).rev() {
            let Some(step) = Ratio::new(k, 2) else {
                continue;
            };
            if let Some(p) = self.try_step(LadderStage::HalfStep, step) {
                return Some(p);
            }
        }
        None
    }
}

/// Plans one output stream on `layout`, or refuses it with the reason.
pub fn plan(layout: &RawLayout, request: &PlanRequest) -> Result<Plan, PlanError> {
    let (w, h) = (request.output_width, request.output_height);
    let side_ok = |v: u32| (2..=32_766).contains(&v) && v.is_multiple_of(2);
    if !side_ok(w) || !side_ok(h) {
        return Err(PlanError::OutputSize {
            width: w,
            height: h,
        });
    }
    let active = layout.active();
    let area = match request.crop {
        None => active,
        Some(crop) => {
            let even = crop.x.is_multiple_of(2)
                && crop.y.is_multiple_of(2)
                && crop.width.is_multiple_of(2)
                && crop.height.is_multiple_of(2);
            if !active.contains_rect(&crop)
                || !even
                || crop.width < MIN_ACTIVE
                || crop.height < MIN_ACTIVE
            {
                return Err(PlanError::Crop(crop));
            }
            crop
        }
    };
    if request.phase_sums && layout.quad().is_none() {
        return Err(PlanError::PhaseSumsNeedQuad);
    }
    let sx = Ratio::new(i128::from(area.width), i128::from(w)).ok_or(PlanError::Rule)?;
    let sy = Ratio::new(i128::from(area.height), i128::from(h)).ok_or(PlanError::Rule)?;
    let s0 = sx.min(sy);
    if s0 < Ratio::ONE {
        return Err(PlanError::Upscale(s0));
    }
    let fixed = match (request.variant, request.mode_override) {
        (Some(_), Some(_)) => return Err(PlanError::VariantAndOverride),
        (Some(variant), None) => {
            let mode = request.rule.mode(s0);
            if mode != ReductionMode::Block4 {
                return Err(PlanError::VariantNeedsBlockRange {
                    variant,
                    step: s0,
                    mode,
                });
            }
            Some(variant.mode())
        }
        (None, forced) => forced,
    };
    let entry = fixed.unwrap_or_else(|| request.rule.mode(s0)).entry();
    let quad_grid = layout.quad().filter(|_| entry == EntryPoint::IspReduce);
    let alignment: i128 = if quad_grid.is_some() { 4 } else { 2 };
    let (phase_x, phase_y) = quad_grid.map_or((0, 0), |q| q.cell_phase);
    let axis = |lo: u32, ext: u32, out: u32, phase: u32| Axis {
        lo: i128::from(lo),
        ext: i128::from(ext),
        out: i128::from(out),
        phase: i128::from(phase),
    };
    let mut ladder = Ladder {
        request,
        x: axis(area.x, area.width, w, phase_x),
        y: axis(area.y, area.height, h, phase_y),
        alignment,
        entry,
        fixed,
        tries: Vec::new(),
    };
    let placed = ladder.run(s0).ok_or(PlanError::NoCentredReadArea {
        width: w,
        height: h,
    })?;
    let step = placed.step;
    let read_size = (
        step * Ratio::int(i128::from(w)),
        step * Ratio::int(i128::from(h)),
    );
    let window = stats_window(request, placed.sampling, read_size)?;
    let tables = match entry {
        EntryPoint::IspReduce => Some(reduce_tables(&placed, area, (w, h))?),
        EntryPoint::IspFull => None,
    };
    let dpc_halo = if layout.cfa().is_mono() { 1 } else { 2 };
    let geometry = Geometry {
        active,
        area,
        output: (w, h),
        mode: placed.mode,
        step,
        sampling: placed.sampling,
        window,
        tables: tables.as_ref(),
        dpc_halo,
    };
    let (tiles, sensor_rect) = geometry.tiles()?;
    if !active.contains_rect(&sensor_rect) || !sensor_rect.contains_rect(&window.rect) {
        return Err(PlanError::IndexBounds(IndexBound::RegionOutsideActive));
    }
    Ok(Plan {
        area,
        output: (w, h),
        mode: placed.mode,
        entry,
        variant: request.variant,
        step,
        alignment: alignment as u32,
        read_origin: (coord(placed.origin.0)?, coord(placed.origin.1)?),
        read_size,
        sampling_origin: placed.sampling,
        centre_error: placed.error,
        sensor_rect,
        window,
        tiles,
        ladder: ladder.tries,
        tables,
    })
}

/// A reduction mode asked as a preference (the camera's `reduction`
/// setting, TREATMENT.md step 12) for one request ([`prefer`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preference {
    /// The rule gives the mode asked: the request as it is.
    Rule,
    /// The mode asked runs: the request with it forced.
    Forced(PlanRequest),
    /// The mode asked does not run at the request's size (the rule's
    /// bounds, a ladder that would read a smaller area, the tile budgets,
    /// the sensor kernels' limits, the ISP kernels' taps): the rule's mode
    /// `rule` runs.
    OutOfRange { rule: ReductionMode },
}

/// `mode` as a preference for `request` on `layout`: forced where it runs
/// at the step of the rule's own plan or a larger one (never a smaller read
/// area: a forced mode never crops the picture more than the rule; the
/// resampling demosaics take the natural step, where the 4-aligned reduce
/// may have narrowed) on a sensor rectangle the sensor kernels take (its
/// x and width even: a resampling demosaic's rectangle can be odd) with
/// taps the ISP kernels take ([`taps_fit`]: the cubic's grow with the
/// step), else the rule's mode. A request the rule refuses gives the
/// rule's error.
pub fn prefer(
    layout: &RawLayout,
    request: &PlanRequest,
    mode: ReductionMode,
) -> Result<Preference, PlanError> {
    let rule = plan(layout, request)?;
    if rule.mode == mode {
        return Ok(Preference::Rule);
    }
    let forced = PlanRequest {
        mode_override: Some(mode),
        ..*request
    };
    Ok(match plan(layout, &forced) {
        Ok(p)
            if p.mode == mode
                && p.step >= rule.step
                && crate::sensor_pass::SensorCut::new(layout, &p).is_ok()
                && taps_fit(&p) =>
        {
            Preference::Forced(forced)
        }
        _ => Preference::OutOfRange { rule: rule.mode },
    })
}

/// Whether the ISP kernels take `plan`'s resampling taps per axis (at most
/// [`MAX_TAPS`](crate::abi::size::MAX_TAPS): the cubic spans four steps,
/// the area one step and a pixel); the reduce entry's tables and plain
/// demosaic carry their own bounds.
fn taps_fit(plan: &Plan) -> bool {
    type Weights = fn(
        u32,
        Ratio,
        Ratio,
        (u32, u32),
    ) -> Result<crate::stream::AxisWeights, crate::stream::StreamError>;
    let weights: Weights = match (plan.entry, plan.mode) {
        (EntryPoint::IspReduce, _) => return true,
        (_, ReductionMode::DemosaicArea) => crate::stream::AxisWeights::area,
        (_, ReductionMode::DemosaicCubic) => crate::stream::AxisWeights::cubic,
        _ => return true,
    };
    let r = plan.sensor_rect;
    let (sx, sy) = plan.sampling_origin;
    let fits = |axis: Result<crate::stream::AxisWeights, _>| {
        axis.is_ok_and(|a| a.max_taps() <= crate::abi::size::MAX_TAPS)
    };
    fits(weights(plan.output.0, sx, plan.step, (r.x, r.right())))
        && fits(weights(plan.output.1, sy, plan.step, (r.y, r.bottom())))
}

/// The read area rounded inward to whole quads, with its zones checked.
fn stats_window(
    request: &PlanRequest,
    sampling: (Ratio, Ratio),
    read_size: (Ratio, Ratio),
) -> Result<StatsWindow, PlanError> {
    let x0 = ceil2(sampling.0);
    let x1 = floor2(sampling.0 + read_size.0);
    let y0 = ceil2(sampling.1);
    let y1 = floor2(sampling.1 + read_size.1);
    if x1 <= x0 || y1 <= y0 {
        return Err(PlanError::EmptyWindow);
    }
    let rect = Rect {
        x: coord(x0)?,
        y: coord(y0)?,
        width: coord(x1 - x0)?,
        height: coord(y1 - y0)?,
    };
    let (quads_x, quads_y) = (rect.width / 2, rect.height / 2);
    let (zx, zy) = request.zones;
    if !(1..=MAX_ZONES.0).contains(&zx)
        || !(1..=MAX_ZONES.1).contains(&zy)
        || zx > quads_x
        || zy > quads_y
    {
        return Err(PlanError::Zones { x: zx, y: zy });
    }
    if quads_y > MAX_ROW_PAIRS {
        return Err(PlanError::RowPairs(quads_y));
    }
    let max_zone_quads = quads_x.div_ceil(zx) * quads_y.div_ceil(zy);
    let zone_bound = u64::from(max_zone_quads) * SIGNAL_CEILING;
    if zone_bound >= STATS_WORD_LIMIT {
        return Err(PlanError::StatsOverflow {
            what: "zone sum",
            bound: zone_bound,
        });
    }
    // A row-profile entry sums the two greens of each quad of its row, or all
    // four samples of a mono quad: four bounds both.
    let row_bound = u64::from(quads_x) * 4 * SIGNAL_CEILING;
    if row_bound >= STATS_WORD_LIMIT {
        return Err(PlanError::StatsOverflow {
            what: "row-profile sum",
            bound: row_bound,
        });
    }
    Ok(StatsWindow {
        rect,
        quads_x,
        quads_y,
        zones_x: zx,
        zones_y: zy,
        max_zone_quads,
        phase_sums: request.phase_sums,
    })
}

/// The separable tap tables of `isp_reduce`.
fn reduce_tables(
    placed: &Placed,
    area: Rect,
    (w, h): (u32, u32),
) -> Result<(AxisTable, AxisTable), PlanError> {
    let table = |out: u32, origin: Ratio, lo: u32, ext: u32| match placed.mode {
        ReductionMode::Block4 => AxisTable::block(out, origin, placed.step, lo, lo + ext),
        _ => AxisTable::footprint(out, origin, placed.step),
    };
    Ok((
        table(w, placed.sampling.0, area.x, area.width)?,
        table(h, placed.sampling.1, area.y, area.height)?,
    ))
}

/// What the tile planner needs from the placed geometry.
struct Geometry<'a> {
    active: Rect,
    area: Rect,
    output: (u32, u32),
    mode: ReductionMode,
    step: Ratio,
    sampling: (Ratio, Ratio),
    window: StatsWindow,
    tables: Option<&'a (AxisTable, AxisTable)>,
    dpc_halo: u32,
}

/// One axis of a tile size: the tile count, the widest raw region, the
/// owned ranges, and the S3 region they all cover.
struct AxisTiles {
    count: u32,
    raw_span: u32,
    owned: Vec<Range<u32>>,
    /// Each tile's taps (its S3 region).
    taps: Vec<Range<u32>>,
    /// Whether some tile's owned range touches 3 or more zones.
    spans_zones: bool,
    /// The union of the tiles' sensor-domain regions.
    region: Range<u32>,
}

/// One axis of the geometry, for the tile planner.
struct TileAxis<'a> {
    out: u32,
    sampling: Ratio,
    active: Range<u32>,
    window: Range<u32>,
    zones: u32,
    quads: u32,
    table: Option<&'a AxisTable>,
}

impl Geometry<'_> {
    fn axis(&self, vertical: bool) -> TileAxis<'_> {
        let a = self.active;
        let w = self.window.rect;
        if vertical {
            TileAxis {
                out: self.output.1,
                sampling: self.sampling.1,
                active: a.y..a.bottom(),
                window: w.y..w.bottom(),
                zones: self.window.zones_y,
                quads: self.window.quads_y,
                table: self.tables.map(|t| &t.1),
            }
        } else {
            TileAxis {
                out: self.output.0,
                sampling: self.sampling.0,
                active: a.x..a.right(),
                window: w.x..w.right(),
                zones: self.window.zones_x,
                quads: self.window.quads_x,
                table: self.tables.map(|t| &t.0),
            }
        }
    }

    /// The sensor columns (or rows) the outputs `outs` need through S5: the
    /// table taps, or for `isp_full` the sampling positions widened by the
    /// filter's support and the demosaic's reach; clamped to the active area.
    fn taps(&self, axis: &TileAxis<'_>, outs: Range<u32>) -> Result<Range<u32>, PlanError> {
        let (start, end) = match axis.table {
            Some(table) => {
                let (s, e) = table
                    .span(outs)
                    .ok_or(PlanError::IndexBounds(IndexBound::TapOutsideArea))?;
                (i128::from(s), i128::from(e))
            }
            None => {
                let at = |o: u32| {
                    axis.sampling + (Ratio::int(i128::from(o)) + Ratio::HALF) * self.step
                        - Ratio::HALF
                };
                let reach = self.mode.filter_support(self.step) + i128::from(DEMOSAIC_HALO);
                let last = outs.end.saturating_sub(1).max(outs.start);
                (at(outs.start).floor() - reach, at(last).ceil() + 1 + reach)
            }
        };
        let lo = start.max(i128::from(axis.active.start));
        let hi = end.min(i128::from(axis.active.end));
        Ok(coord(lo)?..coord(hi)?)
    }

    fn axis_tiles(&self, axis: &TileAxis<'_>, tile: u32) -> Result<AxisTiles, PlanError> {
        let count = axis.out.div_ceil(tile);
        let step_tile = self.step * Ratio::int(i128::from(tile));
        let clamp = |v: i128| {
            let v = v.clamp(i128::from(axis.window.start), i128::from(axis.window.end));
            coord(v)
        };
        let mut owned = Vec::with_capacity(count as usize);
        let mut all_taps = Vec::with_capacity(count as usize);
        let mut raw_span = 0;
        let mut spans_zones = false;
        let (mut region_lo, mut region_hi) = (u32::MAX, 0);
        for i in 0..count {
            let first_out = (i * tile).saturating_sub(OUTPUT_HALO);
            let end_out = ((i + 1) * tile + OUTPUT_HALO).min(axis.out);
            let taps = self.taps(axis, first_out..end_out)?;
            let start = clamp(ceil2(axis.sampling + step_tile * Ratio::int(i128::from(i))))?;
            let end = if i + 1 == count {
                axis.window.end
            } else {
                clamp(ceil2(
                    axis.sampling + step_tile * Ratio::int(i128::from(i + 1)),
                ))?
            };
            if start < end {
                if start < taps.start || end > taps.end {
                    return Err(PlanError::IndexBounds(IndexBound::OwnedOutsideTile));
                }
                let zone = |c: u32| (c - axis.window.start) / 2 * axis.zones / axis.quads;
                if zone(end - 1) - zone(start) > 1 {
                    spans_zones = true;
                }
            }
            let raw_lo = taps
                .start
                .saturating_sub(self.dpc_halo)
                .max(axis.active.start);
            let raw_hi = (taps.end + self.dpc_halo).min(axis.active.end);
            raw_span = raw_span.max(raw_hi - raw_lo);
            region_lo = region_lo.min(taps.start);
            region_hi = region_hi.max(taps.end);
            owned.push(start..end.max(start));
            all_taps.push(taps);
        }
        Ok(AxisTiles {
            count,
            raw_span,
            owned,
            taps: all_taps,
            spans_zones,
            region: region_lo..region_hi,
        })
    }

    /// The first tile size of the ladder that fits every budget, and the
    /// sensor region the pass needs.
    fn tiles(&self) -> Result<(TilePlan, Rect), PlanError> {
        let (ax, ay) = (self.axis(false), self.axis(true));
        let mut smallest = (0, 0);
        for (tw, th) in TILE_LADDER {
            let tx = self.axis_tiles(&ax, tw)?;
            let ty = self.axis_tiles(&ay, th)?;
            let raw_bytes = u64::from(tx.raw_span) * u64::from(ty.raw_span) * RAW_SAMPLE_BYTES;
            let halo_tile = u64::from(tw + 2 * OUTPUT_HALO) * u64::from(th + 2 * OUTPUT_HALO);
            let phase_words = if self.window.phase_sums { 4 * 20 } else { 0 };
            let workgroup_bytes = raw_bytes
                + halo_tile * OUTPUT_PIXEL_BYTES
                + 256 * 4 // histogram
                + 16 * 4 // counters
                + 4 * 8 * 4 // up to 2x2 zones of 8 words
                + phase_words * 4
                + u64::from(ty.raw_span.div_ceil(2)) * 4; // row pairs
            smallest = (raw_bytes, workgroup_bytes);
            if raw_bytes > RAW_TILE_LIMIT
                || workgroup_bytes > WORKGROUP_LIMIT
                || tx.spans_zones
                || ty.spans_zones
            {
                continue;
            }
            if tx.count > 65_535 || ty.count > 65_535 {
                return Err(PlanError::IndexBounds(IndexBound::DispatchSize));
            }
            let w = self.window.rect;
            let x0 = tx.region.start.min(w.x);
            let y0 = ty.region.start.min(w.y);
            let sensor_rect = Rect {
                x: x0,
                y: y0,
                width: tx.region.end.max(w.right()) - x0,
                height: ty.region.end.max(w.bottom()) - y0,
            };
            if !self.active.contains_rect(&self.area) {
                return Err(PlanError::IndexBounds(IndexBound::RegionOutsideActive));
            }
            return Ok((
                TilePlan {
                    tile_width: tw,
                    tile_height: th,
                    tiles_x: tx.count,
                    tiles_y: ty.count,
                    raw_span_x: tx.raw_span,
                    raw_span_y: ty.raw_span,
                    raw_bytes,
                    workgroup_bytes,
                    dpc_halo: self.dpc_halo,
                    owned_x: tx.owned,
                    owned_y: ty.owned,
                    taps_x: tx.taps,
                    taps_y: ty.taps,
                },
                sensor_rect,
            ));
        }
        Err(PlanError::NoTileFits {
            raw_bytes: smallest.0,
            workgroup_bytes: smallest.1,
        })
    }
}

/// The row bands a frame splits into: `N = ceil(p95 / 2 ms)`, at least 1
/// and at most one per tile row.
pub fn band_count(p95_ns: u64, tile_rows: u32) -> u32 {
    let n = p95_ns.div_ceil(BAND_TARGET_NS).max(1);
    u32::try_from(n).unwrap_or(u32::MAX).min(tile_rows.max(1))
}

impl Plan {
    /// The tile rows of each band, for a measured `p95_ns`: band `b` takes
    /// rows `[b·T/N, (b+1)·T/N)`.
    pub fn bands(&self, p95_ns: u64) -> Vec<Range<u32>> {
        let rows = self.tiles.tiles_y;
        let n = band_count(p95_ns, rows);
        (0..n).map(|b| b * rows / n..(b + 1) * rows / n).collect()
    }

    /// The number of quads of the window.
    pub fn window_quads(&self) -> u64 {
        self.window.quads()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing};

    fn sensor() -> RawLayout {
        ov08x40(Packing::Csi2Raw10, 4864).unwrap()
    }

    fn r(n: i128, d: i128) -> Ratio {
        Ratio::new(n, d).unwrap()
    }

    fn plan_for(w: u32, h: u32) -> Plan {
        plan(&sensor(), &PlanRequest::new(w, h)).unwrap()
    }

    /// The design's geometry rows and narrowing cases, from the rule: step,
    /// read width and height, origin, mode.
    #[test]
    fn every_design_geometry_row_follows_from_the_rule() {
        use ReductionMode::{Block4, Demosaic, DemosaicCubic, Footprint};
        // Output size, step, read size, origin, mode.
        type Row = (u32, u32, Ratio, (Ratio, Ratio), (u32, u32), ReductionMode);
        let rows: [Row; 13] = [
            (
                3840,
                2160,
                r(321, 320),
                (Ratio::int(3852), r(8667, 4)),
                (2, 4),
                DemosaicCubic,
            ),
            (
                3852,
                2176,
                Ratio::ONE,
                (Ratio::int(3852), Ratio::int(2176)),
                (2, 0),
                Demosaic,
            ),
            (
                1920,
                1080,
                Ratio::int(2),
                (Ratio::int(3840), Ratio::int(2160)),
                (8, 8),
                Block4,
            ),
            (
                1280,
                720,
                Ratio::int(3),
                (Ratio::int(3840), Ratio::int(2160)),
                (8, 8),
                Block4,
            ),
            (
                2560,
                1440,
                r(3, 2),
                (Ratio::int(3840), Ratio::int(2160)),
                (8, 8),
                Footprint,
            ),
            (
                960,
                540,
                r(3848, 960),
                (Ratio::int(3848), r(4329, 2)),
                (4, 4),
                Footprint,
            ),
            (
                854,
                480,
                r(3848, 854),
                (Ratio::int(3848), r(923_520, 427)),
                (4, 8),
                Footprint,
            ),
            (
                640,
                360,
                r(3848, 640),
                (Ratio::int(3848), r(4329, 2)),
                (4, 4),
                Footprint,
            ),
            (
                640,
                480,
                r(68, 15),
                (r(8704, 3), Ratio::int(2176)),
                (476, 0),
                Footprint,
            ),
            (
                1440,
                1080,
                Ratio::int(2),
                (Ratio::int(2880), Ratio::int(2160)),
                (488, 8),
                Block4,
            ),
            (
                1280,
                960,
                Ratio::int(2),
                (Ratio::int(2560), Ratio::int(1920)),
                (648, 128),
                Block4,
            ),
            (
                1024,
                768,
                r(17, 6),
                (r(8704, 3), Ratio::int(2176)),
                (476, 0),
                Block4,
            ),
            (
                320,
                240,
                r(136, 15),
                (r(8704, 3), Ratio::int(2176)),
                (476, 0),
                Footprint,
            ),
        ];
        for (w, h, step, size, origin, mode) in rows {
            let p = plan_for(w, h);
            assert_eq!(p.step, step, "{w}x{h} step");
            assert_eq!(p.read_size, size, "{w}x{h} read size");
            assert_eq!(p.read_origin, origin, "{w}x{h} origin");
            assert_eq!(p.mode, mode, "{w}x{h} mode");
            assert!(p.centre_error.0 <= P9_LIMIT && p.centre_error.1 <= P9_LIMIT);
            assert_eq!(
                p.ladder.last().map(|t| t.outcome),
                Some(LadderOutcome::Accepted)
            );
        }
    }

    /// The narrowing cases with the centre errors the design quotes.
    #[test]
    fn narrowing_is_a_rule_with_the_quoted_errors() {
        let close = |v: Ratio, want: f64| (v.to_f64() - want).abs() < 0.0005;
        // 16:9 at 1080p, 720p, 1440p: 3848 wide at (4, 4) misses P9 in y.
        for (w, h, err) in [(1920, 1080, 0.873), (1280, 720, 0.582), (2560, 1440, 1.164)] {
            let p = plan_for(w, h);
            let natural = &p.ladder[0];
            assert_eq!(natural.outcome, LadderOutcome::NoAlignedOrigin, "{w}x{h}");
            let limiting = &p.ladder[1];
            assert_eq!(limiting.stage, LadderStage::LimitingAxis);
            assert_eq!(limiting.outcome, LadderOutcome::CentreError, "{w}x{h}");
            assert!(
                close(limiting.error.unwrap().1, err),
                "{w}x{h} {:?}",
                limiting.error
            );
            assert_eq!(p.centre_error, (Ratio::ZERO, Ratio::ZERO));
        }
        // 960x540, 854x480 and 640x360 keep 3848 wide within P9.
        for (w, h, err) in [(960, 540, 0.437), (854, 480, 0.312), (640, 360, 0.291)] {
            let p = plan_for(w, h);
            assert_eq!(p.ladder[1].outcome, LadderOutcome::Accepted);
            assert!(close(p.centre_error.1, err), "{w}x{h} {}", p.centre_error.1);
        }
        // 4:3: (476, 0) misses P9 at 1440x1080 and 1280x960 only.
        for (w, h, err) in [(1440, 1080, 0.662), (1280, 960, 0.588)] {
            let p = plan_for(w, h);
            assert_eq!(p.ladder[0].outcome, LadderOutcome::CentreError);
            assert!(close(p.ladder[0].error.unwrap().0, err), "{w}x{h}");
            assert_eq!(p.ladder.last().unwrap().stage, LadderStage::HalfStep);
        }
        for (w, h, err) in [(1024, 768, 0.4706), (640, 480, 0.2941), (320, 240, 0.1471)] {
            let p = plan_for(w, h);
            assert_eq!(p.ladder.len(), 1, "{w}x{h}");
            assert!(close(p.centre_error.0, err), "{w}x{h} {}", p.centre_error.0);
        }
    }

    #[test]
    fn full_size_samples_at_the_exact_centre() {
        let p = plan_for(3840, 2160);
        assert_eq!(p.entry, EntryPoint::IspFull);
        assert_eq!(p.alignment, 2);
        assert_eq!(p.sampling_origin, (Ratio::int(2), r(37, 8)));
        assert_eq!(p.centre_error, (Ratio::ZERO, Ratio::ZERO));
        let same = plan_for(3852, 2176);
        assert_eq!(same.centre_error, (Ratio::ZERO, Ratio::ZERO));
        assert_eq!(same.sensor_rect, sensor().active());
    }

    /// The statistics window at 1080p and 640x480, against the window model's counts.
    #[test]
    fn stats_windows_have_the_window_model_counts() {
        let p = plan_for(1920, 1080);
        assert_eq!(
            p.window.rect,
            Rect {
                x: 8,
                y: 8,
                width: 3840,
                height: 2160
            }
        );
        assert_eq!(p.window.quads(), 2_073_600);
        assert_eq!(p.window.samples(), 8_294_400);
        assert_eq!(p.window.row_pairs(), 1080);
        let p = plan_for(640, 480);
        assert_eq!(
            p.window.rect,
            Rect {
                x: 476,
                y: 0,
                width: 2900,
                height: 2176
            }
        );
        assert_eq!(p.window.quads(), 1_577_600);
        assert_eq!(p.window.samples(), 6_310_400);
        // The window model counted every 4th quad row: 1926 x 271 = 521 946 over a
        // 3852-wide area at 1080p, 1450 x 272 = 394 400 at 640x480.
        assert_eq!(1926 * 271, 521_946);
        assert_eq!(u64::from(p.window.quads_x) * 272, 394_400);
        let full = plan_for(3840, 2160);
        assert_eq!(
            full.window.rect,
            Rect {
                x: 2,
                y: 6,
                width: 3852,
                height: 2164
            }
        );
    }

    #[test]
    fn zones_split_quads_evenly() {
        let p = plan_for(1920, 1080);
        assert_eq!((p.window.zones_x, p.window.zones_y), (16, 12));
        assert_eq!(p.window.max_zone_quads, 120 * 90);
        assert_eq!(p.window.zone_x(0), 0);
        assert_eq!(p.window.zone_x(119), 0);
        assert_eq!(p.window.zone_x(120), 1);
        assert_eq!(p.window.zone_y(1079), 11);
        let mut req = PlanRequest::new(1920, 1080);
        req.zones = (33, 12);
        assert!(matches!(
            plan(&sensor(), &req),
            Err(PlanError::Zones { .. })
        ));
        req.zones = (1, 1);
        assert!(matches!(
            plan(&sensor(), &req),
            Err(PlanError::StatsOverflow {
                what: "zone sum",
                ..
            })
        ));
        req.zones = (32, 24);
        assert!(plan(&sensor(), &req).is_ok());
    }

    #[test]
    fn variants_and_overrides_follow_the_rule() {
        let mut req = PlanRequest::new(1920, 1080);
        req.variant = Some(Variant::V1);
        assert_eq!(plan(&sensor(), &req).unwrap().mode, ReductionMode::Block4);
        let mut small = PlanRequest::new(640, 480);
        small.variant = Some(Variant::V1);
        assert!(matches!(
            plan(&sensor(), &small),
            Err(PlanError::VariantNeedsBlockRange { .. })
        ));
        small.variant = None;
        small.mode_override = Some(ReductionMode::Block4);
        let forced = plan(&sensor(), &small).unwrap();
        assert_eq!(forced.step, Ratio::int(4));
        assert_eq!(forced.mode, ReductionMode::Block4);
        small.variant = Some(Variant::V1);
        assert!(matches!(
            plan(&sensor(), &small),
            Err(PlanError::VariantAndOverride)
        ));
    }

    /// The `reduction` setting's modes over the offered sizes (TREATMENT.md
    /// step 12): where each one, preferred, plans otherwise than the rule,
    /// on a read area at least the rule's. The block is the rule's own mode
    /// at every size it runs at (steps 2 to 4), so preferring it changes
    /// nothing; the footprint and the cubic change the block's sizes; the
    /// area changes the reduced sizes the sensor kernels and the tile
    /// budgets take; the full size runs plain demosaic only.
    #[test]
    fn a_preferred_mode_runs_where_its_step_allows_it() {
        let offered = crate::isp_pass::OFFERED_SIZES;
        let forced = |mode| {
            let sizes = offered
                .iter()
                .copied()
                .filter(|&(w, h)| {
                    let request = PlanRequest::new(w, h);
                    match prefer(&sensor(), &request, mode).unwrap() {
                        Preference::Forced(forced) => {
                            let p = plan(&sensor(), &forced).unwrap();
                            let rule = plan(&sensor(), &request).unwrap();
                            assert_eq!(p.mode, mode);
                            assert!(p.step >= rule.step, "{w}x{h} {mode:?}");
                            eprintln!(
                                "{mode:?} at {w}x{h}: step {:?} over the rule's {:?} at {:?}",
                                p.step, rule.mode, rule.step
                            );
                            true
                        }
                        Preference::Rule => {
                            assert_eq!(plan(&sensor(), &request).unwrap().mode, mode);
                            false
                        }
                        Preference::OutOfRange { rule } => {
                            assert_eq!(plan(&sensor(), &request).unwrap().mode, rule);
                            let asked = PlanRequest {
                                mode_override: Some(mode),
                                ..request
                            };
                            let why = plan(&sensor(), &asked).map(|p| {
                                let cut = crate::sensor_pass::SensorCut::new(&sensor(), &p);
                                (p.step, cut.err().map(|e| e.to_string()), taps_fit(&p))
                            });
                            eprintln!("{mode:?} at {w}x{h}: the rule's {rule:?} runs ({why:?})");
                            false
                        }
                    }
                })
                .collect::<Vec<_>>();
            eprintln!("{mode:?} forced at {sizes:?}");
            sizes
        };
        let block_sizes = [
            (1920, 1080),
            (1440, 1080),
            (1280, 960),
            (1280, 720),
            (1024, 768),
        ];
        // The resampling demosaics: the area at the reduced sizes but those
        // whose sensor rectangle comes out odd (1024x768, 640x480) and
        // the one past the tile budgets (320x240), and at 3840x2160 (a
        // step of 321/320, where the rule runs the cubic); the cubic, whose
        // taps span four steps, where they stay within the kernels' 16
        // (steps to 3: the block's sizes).
        assert_eq!(
            forced(ReductionMode::DemosaicArea),
            [
                (3840, 2160),
                (1920, 1080),
                (1440, 1080),
                (1280, 960),
                (1280, 720),
                (960, 540),
                (854, 480),
                (640, 360),
            ]
        );
        assert_eq!(forced(ReductionMode::DemosaicCubic), block_sizes);
        assert!(forced(ReductionMode::Block4).is_empty());
        assert_eq!(forced(ReductionMode::Footprint), block_sizes);
        assert!(forced(ReductionMode::Demosaic).is_empty());
        // Out of its range the rule's mode runs: the block past step 4.
        assert_eq!(
            prefer(
                &sensor(),
                &PlanRequest::new(640, 480),
                ReductionMode::Block4
            )
            .unwrap(),
            Preference::OutOfRange {
                rule: ReductionMode::Footprint
            }
        );
    }

    #[test]
    fn bad_requests_are_refused() {
        assert!(matches!(
            plan(&sensor(), &PlanRequest::new(4000, 2000)),
            Err(PlanError::Upscale(_))
        ));
        assert!(matches!(
            plan(&sensor(), &PlanRequest::new(641, 480)),
            Err(PlanError::OutputSize { .. })
        ));
        let mut req = PlanRequest::new(640, 480);
        req.crop = Some(Rect {
            x: 1,
            y: 0,
            width: 640,
            height: 480,
        });
        assert!(matches!(plan(&sensor(), &req), Err(PlanError::Crop(_))));
        req.crop = Some(Rect {
            x: 1000,
            y: 600,
            width: 1280,
            height: 960,
        });
        let cropped = plan(&sensor(), &req).unwrap();
        assert_eq!(cropped.step, Ratio::int(2));
        assert_eq!(cropped.read_origin, (1000, 600));
        assert!(ReductionRule::new(Ratio::ONE, r(3, 2), Ratio::int(2), Ratio::int(4)).is_err());
    }

    /// Tiles: 32x16 up to s = 3, shrunk above; every budget asserted, and
    /// the owned ranges partition the window exactly.
    #[test]
    fn tiles_fit_the_budgets_and_partition_the_window() {
        for (w, h) in [
            (3840, 2160),
            (3852, 2176),
            (1920, 1080),
            (1280, 720),
            (854, 480),
            (640, 480),
            (320, 240),
        ] {
            let p = plan_for(w, h);
            let t = &p.tiles;
            assert!(t.raw_bytes <= RAW_TILE_LIMIT, "{w}x{h}");
            assert!(t.workgroup_bytes <= WORKGROUP_LIMIT, "{w}x{h}");
            if p.step <= Ratio::int(3) {
                assert_eq!((t.tile_width, t.tile_height), (32, 16), "{w}x{h}");
            }
            let covered: u32 = t.owned_x.iter().map(|r| r.end - r.start).sum();
            assert_eq!(covered, p.window.rect.width, "{w}x{h}");
            assert_eq!(t.owned_x.first().unwrap().start, p.window.rect.x);
            assert_eq!(t.owned_y.last().unwrap().end, p.window.rect.bottom());
            for pair in t.owned_x.windows(2) {
                assert_eq!(pair[0].end, pair[1].start);
            }
            assert!(p.sensor_rect.contains_rect(&p.window.rect));
        }
        assert_eq!(plan_for(640, 480).tiles.tile_width, 16);
        assert_eq!(plan_for(320, 240).tiles.tile_width, 4);
    }

    #[test]
    fn bands_follow_the_p95() {
        let p = plan_for(3840, 2160);
        assert_eq!(band_count(0, 135), 1);
        assert_eq!(band_count(2_000_000, 135), 1);
        assert_eq!(band_count(2_000_001, 135), 2);
        assert_eq!(band_count(17_500_000, 135), 9);
        assert_eq!(band_count(u64::MAX, 3), 3);
        let bands = p.bands(5_000_000);
        assert_eq!(bands.len(), 3);
        assert_eq!(bands[0].start, 0);
        assert_eq!(bands[2].end, p.tiles.tiles_y);
        assert!(bands.windows(2).all(|b| b[0].end == b[1].start));
    }
}
