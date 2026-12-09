//! The sensor side of the Hyprnux camera stack (design §4 and §6): what a
//! sensor is, from validated YAML, and how its controls reach the frames.
//!
//! - [`units`]: validated quantities and identifiers;
//! - [`description`], [`platform`], [`catalog`]: sensor, bridge and platform
//!   files, validated whole, and the active set that keeps the last good file;
//! - [`calib`]: a camera module's calibration file (white locus, colour
//!   matrices, lens shading), validated whole;
//! - [`settings`]: what a user or an application sets on a camera;
//! - [`config`]: the settings files, `config.toml` at three levels, read
//!   key by key and merged;
//! - [`tuning`]: a sensor's per-camera image data, `<sensor>.toml` in
//!   levels over its file and a module's calibration;
//! - [`probe`]: the description of a sensor without a file, from what its
//!   driver answers and named assumptions;
//! - [`measured`]: the sensors the stack has been measured on, and the
//!   WirePlumber fragment that follows from that list;
//! - [`served_state`]: the text of the file where the daemon says what it
//!   serves and why, rendered and parsed with no I/O;
//! - [`clock`]: which frame a timestamp belongs to ([`FrameClock`]);
//! - [`ledger`]: the controls in effect on each frame ([`ControlLedger`]);
//! - [`scheduler`]: one control call per frame, inside its window
//!   ([`SensorControl`]);
//! - [`stats`]: a frame's statistics, the contract with the ISP;
//! - [`io`]: the stream a daemon or the simulator drives ([`SensorIo`]);
//! - [`sim`]: a seeded simulated sensor and scene ([`sim::SimSensor`]).
//!
//! A sensor is driven only through a [`SensorDescription`], built only by
//! [`SensorDescription::from_yaml`]: from a shipped file, or from the file
//! [`probe::describe`] writes for a sensor without one.
//!
//! ```compile_fail
//! // No literal, no default: a description comes from a file or not at all.
//! let forged = hyprnux_camera_stack_sensor::SensorDescription { group_hold: true };
//! ```

#![forbid(unsafe_code)]

pub mod calib;
pub mod catalog;
pub mod clock;
pub mod config;
mod de;
pub mod description;
pub mod io;
pub mod ledger;
pub mod measured;
pub mod platform;
pub mod probe;
pub mod scheduler;
pub mod served_state;
pub mod settings;
pub mod sim;
pub mod stats;
pub mod tester;
pub mod tuning;
pub mod units;

pub use catalog::Catalog;
pub use clock::FrameClock;
pub use description::{DataError, SensorDescription};
pub use io::{drive, Controller, Request, SensorEvent, SensorIo, Step};
pub use ledger::ControlLedger;
pub use scheduler::{FrameView, SensorControl};
pub use stats::FrameStats;

/// The shipped OV08X40 file, for the unit tests.
#[cfg(test)]
pub(crate) fn shipped_ov08x40() -> SensorDescription {
    let bytes = include_bytes!("../../../data/sensors/ov08x40.yaml");
    match SensorDescription::from_yaml(std::path::Path::new("ov08x40.yaml"), bytes) {
        Ok(d) => d,
        Err(e) => panic!("{e}"),
    }
}
