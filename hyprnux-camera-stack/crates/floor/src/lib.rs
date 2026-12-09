//! The floor ISP (research front, not wired into the service): the
//! cheapest complete path from the OV08X40's packed RAW10 frame to NV12 on
//! the GPU, in one compute pass that reads each needed raw byte once and
//! writes each output byte once, with everything between in registers:
//! black level, white balance, a demosaic or Bayer reduction, the colour
//! matrix, a tone table and the NV12 store.
//!
//! - [`abi`]: the constants and push words the host and kernels share, and
//!   the kernel variants the build compiles;
//! - [`setup`]: the three sizes' geometry, the integer colour words and the
//!   tone table;
//! - [`cpu`]: the CPU reference the kernels match bit for bit;
//! - [`pass`]: the GPU pass;
//! - [`stats`]: the 3A statistics, the full pipeline's slot, and their
//!   CPU reference;
//! - [`ladder`]: the quality stages added back one at a time (3A
//!   statistics, static defect correction, a temporal blend, sharpening,
//!   the full ISP's spatial denoise), their CPU references and tables.
//!
//! Every floor step is integer arithmetic, on the GPU as on the CPU, so the
//! kernels' output equals the reference exactly (the denoise alone is
//! floating point, equal within a bound).

#![forbid(unsafe_code)]

pub mod abi;
pub mod cpu;
pub mod ladder;
pub mod pass;
pub mod quad_gain;
pub mod setup;
pub mod stats;

/// The floor's compiled kernels (build.rs).
pub mod kernels {
    use hyprnux_camera_stack_gpu::Kernel;
    include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
}

pub use abi::{Reduce, Variant};
pub use ladder::DefectMap;
pub use pass::{Extras, FloorError, FloorPass, Inputs};
pub use setup::{ColourWords, Geometry};
pub use stats::{stats_reference, SlotTemplate, Stamp, StatsError};
