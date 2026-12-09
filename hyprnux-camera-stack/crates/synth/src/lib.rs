//! Bench-only inputs and judges of the Hyprnux camera stack: seeded synthetic
//! raw frames (noise model, 4-cell motif and correlated noise, defects, high
//! bits, test scenes) with their ground truth, and the image-quality metrics
//! the stage-1 gates read. The daemon never links this crate.
//!
//! - [`rng`]: the splittable seeded generator and its samplers;
//! - [`sensor`], [`noise`], [`correlation`]: what the sensor is and how it
//!   adds noise;
//! - [`scene`], [`defects`], [`corrupt`]: what is in front of it and what
//!   goes wrong;
//! - [`generate`]: the frame, a pure function of (sensor, scene, seed, index);
//! - [`packing`], [`sidecar`]: the frame's bytes and its JSON ground truth;
//! - [`metrics`]: decoders of output buffers and the stage-1 measurements.

#![forbid(unsafe_code)]

pub mod correlation;
pub mod corrupt;
pub mod defects;
mod error;
pub mod generate;
pub mod metrics;
pub mod noise;
pub mod packing;
mod par;
pub mod rng;
pub mod scene;
pub mod sensor;
pub mod sidecar;

pub use error::SynthError;
