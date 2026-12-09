//! The CPU ISP: the deterministic sensor-domain reference the kernels are
//! compared against bit for bit (P1), the output-stage reference they are
//! compared against within P1's tolerances, and the runtime L2 lane when no
//! GPU lane passes.
//!
//! - [`unpack`]: S1's sample reading for every packing, and packing for the
//!   bench and the tests.
//! - [`plane`]: the u16 12.4 plane with per-sample flags, S5's input.
//! - [`sensor`]: S1-S4 over a frame in row bands.
//! - [`opponent`]: the f32 opponent planes between S5 and S8.
//! - [`resample`]: S5, the reduction or demosaic and resampling to the
//!   output size; [`demosaic`]: its full-size demosaic.
//! - [`fold`]: reduce at load's S5, from the raw frame before the gain.
//! - [`temporal`]: S6. [`spatial`]: S7. [`colour`]: S8 and packing.
//! - [`lane`]: the L2 lane over all of them, with its publish rule.
//! - [`jobs`]: the worker pool the output stages share.

pub mod colour;
pub mod demosaic;
pub mod fold;
pub mod jobs;
pub mod lane;
pub mod opponent;
pub mod plane;
pub mod resample;
pub mod sensor;
pub mod spatial;
pub mod temporal;
pub mod unpack;

pub use colour::{run_s7_s8, OutputInput};
pub use demosaic::{demosaic, DemosaicParams, RegionRgb};
pub use fold::{fold_output, fold_parity, run_fold, FoldInput, OutputFold, ParityFold};
pub use jobs::StageError;
pub use lane::{
    publish_interval, L2Lane, LaneError, LaneFrame, LaneInput, OutputFrame, StageTimes,
    PUBLISH_WINDOW,
};
pub use opponent::{to_opponent, to_rgb, OpponentPlanes};
pub use plane::{flag, PlaneComparison, SampleMismatch, SensorPlane};
pub use resample::{run_s5, S5Input};
pub use sensor::{
    pre_of_replacement, run_sensor_domain, DefectList, SensorError, SensorFrame, SensorInput,
    KIND_COLD, KIND_HOT,
};
pub use spatial::{run_s7, SpatialInput};
pub use temporal::{TemporalClock, TemporalOutcome, TemporalOutput, TemporalState};
pub use unpack::{pack_line, unpack_range, UnpackError};
