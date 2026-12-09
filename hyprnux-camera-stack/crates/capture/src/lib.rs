//! The capture path of the Hyprnux camera stack, for an IPU6 colour camera:
//! the media graph walk and setup ([`graph`]), the V4L2 stream and its
//! per-frame path ([`stream`]), the frame-start events ([`events`]), the
//! sensor control writes ([`controls`]), behind
//! one kernel seam ([`kernel`]), with a trace of every mutating call
//! ([`trace`]).
//!
//! No `unsafe` here: every kernel call is in -uapi. The fake kernel
//! (`fake`, feature `fake`, always on for the crate's own tests) models the
//! graph, the queue, the events and time, driven by the sensor simulator, so
//! the whole path is proven without a camera.

#![forbid(unsafe_code)]

pub mod controls;
pub mod events;
#[cfg(any(test, feature = "fake"))]
pub mod fake;
pub mod graph;
pub mod kernel;
pub mod real;
pub mod stream;
pub mod trace;

pub use events::{FrameStarts, SyncSource};
pub use graph::{GraphError, Opened, Path, Want};
pub use kernel::{Kernel, KernelError, Op};
pub use real::Uapi;
pub use stream::{Lane, Outcome, Outcomes, Stamps, StartError, StopReason, Stream, StreamConfig};
pub use trace::Trace;

#[cfg(test)]
mod tests;
