//! The stage-1 measurements, re-derived from their descriptions in the
//! design (each module says how), so the judge shares no code with what it
//! judges.
//!
//! - [`plane`]: the value grid every metric reads, raw channels and quads;
//! - [`decode`]: NV12, I420, BGRA, YUY2 and P010 buffers to planes, and the
//!   test encoder;
//! - [`noise`]: σ from frame pairs, variance-against-level fits, block
//!   factors and lagged correlations;
//! - [`alternation`]: p2 and p4 alternation per flat 64x64 tile;
//! - [`sharpness`]: gradient energy and the slanted-edge MTF50;
//! - [`centring`]: where the centring marks land;
//! - [`dpc`]: the defect-correction truth table;
//! - [`window`]: the read area and the statistics window model;
//! - [`color`]: CIELAB, CIEDE2000 and ΔC;
//! - [`banding`]: flat runs, distinct levels and flicker banding;
//! - [`temporal`]: static σ, ghosts and noise after an exposure step;
//! - [`traffic`]: bytes per frame.

pub mod alternation;
pub mod banding;
pub mod centring;
pub mod color;
pub mod decode;
pub mod dpc;
pub mod noise;
pub mod plane;
pub mod sharpness;
pub mod temporal;
pub mod traffic;
pub mod window;
