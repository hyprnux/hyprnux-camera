//! The 3A loops of the Hyprnux camera stack (design §4): a pure library,
//! no I/O, shared with gazed.
//!
//! - [`ladder`]: an exposure E as frame length, exposure, analogue gain and
//!   GPU digital gain, on flicker-safe steps;
//! - [`meter`]: what a frame's statistics say about its exposure;
//! - [`flicker`]: which mains frequency lights the scene, or "unknown";
//! - [`ae`]: the exposure loop ([`Ae`]), a [`Controller`] of the sensor;
//! - [`flash`]: the flash-frame counter of §4, the jerk metric;
//! - [`awb`]: the white-balance loop ([`Awb`]);
//! - [`colour`]: the colour matrix and shading grids for a white point;
//! - [`loops`]: all of them for one stream, with its settings and
//!   calibration ([`Loops`]), the [`Controller`] the daemon runs;
//! - [`predictor`]: the Smith-predictor core both exposure loops share;
//! - [`mono`]: statistics of a Y10 frame and the IR exposure loop
//!   ([`MonoStats`], [`MonoAe`]), linked by gazed.
//!
//! After [`Loops::new`] the loops allocate nothing and make no system
//! call (tests/per_frame.rs measures both).
//!
//! [`Controller`]: hyprnux_camera_stack_sensor::Controller

#![forbid(unsafe_code)]

pub mod ae;
pub mod awb;
pub mod colour;
pub mod flash;
pub mod flicker;
pub mod ladder;
pub mod loops;
pub mod meter;
pub mod mono;
pub mod predictor;

pub use ae::{Ae, AeError, Split, WarmStart};
pub use awb::Awb;
pub use flash::FlashCounter;
pub use flicker::{Flicker, FlickerDetector, LightHz};
pub use loops::{Loops, LoopsError, Output, TuningError};
pub use mono::{MonoAe, MonoError, MonoStats};

/// The shipped OV08X40 file, for the unit tests.
#[cfg(test)]
pub(crate) fn shipped_ov08x40() -> hyprnux_camera_stack_sensor::SensorDescription {
    let bytes = include_bytes!("../../../data/sensors/ov08x40.yaml");
    let path = std::path::Path::new("ov08x40.yaml");
    match hyprnux_camera_stack_sensor::SensorDescription::from_yaml(path, bytes) {
        Ok(d) => d,
        Err(e) => panic!("{e}"),
    }
}
