//! The ISP of the Hyprnux camera stack: the planner (read area, reduction
//! mode, tiles), the ISP's WGSL kernels compiled at build time, the statistics slot, and the CPU reference that is both the
//! bit-exact judge of the kernels and the runtime L2 lane.
//!
//! No unsafe code: every Vulkan call goes through the safe API of
//! `hyprnux-camera-stack-gpu`, every kernel call through
//! `hyprnux-camera-stack-uapi`.
//!
//! Modules, in pipeline order:
//!
//! - [`layout`]: the input layout record, validated whole.
//! - [`output`]: the output buffer layouts (NV12, I420, BGRA, YUY2, P010)
//!   and P1's comparison of two output buffers.
//! - [`ratio`] and [`plan`]: the exact geometry planner.
//! - [`tables`]: tap tables, gain grid, histogram bins, noise model, defect
//!   thresholds and map.
//! - [`stream`]: the output stages' per-stream configuration and tables.
//! - [`tone`]: the tone curve, built in one place for the full pipeline
//!   and the light path.
//! - [`abi`]: the interface between the host and the kernels, defined
//!   once: parameter words and flags, table headers, the statistics slot,
//!   the kernels' sizes and the output tile's workgroup memory map, which
//!   `build.rs` writes into every kernel as WGSL constants.
//! - [`params`]: the per-frame parameter block.
//! - [`stats`]: the statistics slot, its decoder and its equality report.
//! - [`quad_field`]: the live per-zone, per-position gain field the
//!   quad-Bayer frames need, from S4's per-phase sums into the S2 gain grid.
//! - [`cpu`]: the whole ISP on the CPU (S1-S8): the reference the kernels
//!   are judged against and the runtime L2 lane.
//! - [`spec`]: the kernels' build-time specializations, one typed value
//!   per choice a stream fixes; the shipped set, and every other
//!   combination behind the `test-kernels` feature.
//! - [`kernels`]: the SPIR-V of the ISP pass's kernels, compiled from
//!   `kernels/*.wgsl` at build time once per specialization, and the
//!   choice of a stream's kernels.
//! - [`sensor_pass`]: S1-S4 on the GPU alone (the ISP pass's plane and
//!   statistics kernels, the sensor plane read back), and the sensor host
//!   side both passes share.
//! - [`isp_pass`]: S1-S8 on the GPU, one submission per frame (the front:
//!   the sense pass and its fix-up where they admit the stream, else the
//!   plane and S5 passes; the statistics pass; S6-S8), the temporal state
//!   on the device.

#![forbid(unsafe_code)]

pub mod abi;
pub mod cpu;
pub mod isp_pass;
pub mod kernels;
pub mod layout;
pub mod output;
pub mod params;
pub mod plan;
pub mod quad_field;
pub mod ratio;
pub mod sensor_pass;
pub mod spec;
pub mod stats;
pub mod stream;
pub mod tables;
pub mod tone;

pub use isp_pass::{
    admission_table, front_of, pass_layout, Admission, Finish, Front, IspCut, IspPass,
    IspPassError, IspStream, PassBytes, OFFERED_FORMATS, OFFERED_SIZES, OV08X40_FULL_IMAGE,
    SENSE_PASS, STANDARD_SIZES,
};
pub use layout::{ov08x40, Cfa, Channel, LayoutError, LayoutSpec, Packing, Quad, RawLayout, Rect};
pub use output::{
    OutputComparison, OutputError, OutputFormat, OutputLayout, OutputTolerance, PlaneLayout,
    RowAlign,
};
pub use params::{
    BandParams, FrameColour, FrameControls, FrameParams, ParamBlock, ParamError, ParamInputs,
    SensorConfig, StageParams, TemporalFrame,
};
pub use plan::{
    band_count, plan, prefer, EntryPoint, Plan, PlanError, PlanRequest, Preference, ReductionMode,
    ReductionRule, StatsWindow, TilePlan, Variant,
};
pub use quad_field::{stream_plan, FieldError, QuadField, QuadTuning, ZoneGrid};
pub use ratio::Ratio;
pub use sensor_pass::{
    GpuDefects, SensorPass, SensorPassError, SensorStream, SensorTables, RING_SLOTS,
};
pub use stats::{
    Counter, DecodedSlot, SlotComparison, SlotError, SlotHeader, SlotShape, StatsSlot,
};
pub use stream::{
    block_factor, AxisWeights, ChromaSiting, Colorimetry, DemosaicConfig, ModeFactors, NoiseFit,
    OutputNoise, SpatialConfig, StreamConfig, StreamError, StreamTables, TemporalVariant, Transfer,
    YcbcrMatrix, YcbcrRange, EXPOSURE_STEP,
};
pub use tables::{
    AxisTable, BinSpacing, DefectMap, DefectThresholds, FoldAxis, FoldEntry, FoldTables, GainGrid,
    HistogramBins, NoiseAtGain, NoiseModel, TableError, OV08X40_DIGITAL_GAIN, READ_AFTER_GAIN_DN2,
};
pub use tone::{Lift, Look, LookError, Shoulder, ShoulderBend, ToneCurve};
