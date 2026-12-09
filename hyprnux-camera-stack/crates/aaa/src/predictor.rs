//! The predictor core both exposure loops share (design §4, "AE: Smith
//! predictor in log2 EV"): from the exposure a frame asks for and the one
//! commanded, the next commanded exposure.
//!
//! - The error e = log2 E_req − log2 E_cmd, E_cmd what the sensor will
//!   have once every issued write lands: frames in flight never cause a
//!   second reaction, so the approach is first order, monotone, without
//!   overshoot.
//! - The dead-band: the loop starts at once at |e| ≥ 0.5 EV, or at
//!   |e| > 0.08 EV on 2 consecutive frames of one sign, and stops below
//!   0.03 EV. Moving, it steps E_cmd by α·e, clamped to ±1 EV, with
//!   α = 0.5 from 0.5 EV, 0.35 below, and 0.8 over the first 15 frames.

/// Start at once from this error, EV; damping is stronger from it.
pub const FAR_EV: f64 = 0.5;
/// The dead-band: start beyond it on 2 consecutive frames.
pub const DEAD_BAND_EV: f64 = 0.08;
/// Stop below this.
pub const STOP_EV: f64 = 0.03;
/// The most one step moves E, EV.
pub const MAX_STEP_EV: f64 = 1.0;
const ALPHA_FAR: f64 = 0.5;
const ALPHA_NEAR: f64 = 0.35;
/// The first frames of a stream move faster, from the warm start.
const ALPHA_START: f64 = 0.8;
const START_FRAMES: u32 = 15;

/// The state of one loop's predictor.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Predictor {
    moving: bool,
    /// The sign of the last frame's error beyond the dead-band, or 0.
    beyond: i8,
    /// Frames decided.
    decided: u32,
    /// The last frame's |e|, EV.
    error: f64,
}

impl Predictor {
    pub const fn new() -> Predictor {
        Predictor {
            moving: false,
            beyond: 0,
            decided: 0,
            error: 0.0,
        }
    }

    /// The last frame's |e|, EV (0 while held).
    pub const fn error_ev(&self) -> f64 {
        self.error
    }

    /// The loop does not decide (a lock, a manual exposure).
    pub fn hold(&mut self) {
        self.error = 0.0;
    }

    /// The next E_cmd for a frame asking for `wanted` while `commanded` is
    /// commanded (both lines at unity gain).
    pub fn step(&mut self, wanted: f64, commanded: f64) -> f64 {
        let error = (wanted / commanded).log2();
        let size = error.abs();
        self.error = size;
        let sign = if error > 0.0 { 1 } else { -1 };
        if self.moving {
            self.moving = size >= STOP_EV;
        } else {
            self.moving = size >= FAR_EV || (size > DEAD_BAND_EV && self.beyond == sign);
        }
        self.beyond = if size > DEAD_BAND_EV { sign } else { 0 };
        let alpha = if self.decided < START_FRAMES {
            ALPHA_START
        } else if size >= FAR_EV {
            ALPHA_FAR
        } else {
            ALPHA_NEAR
        };
        self.decided = self.decided.saturating_add(1);
        if self.moving {
            commanded * (alpha * error).clamp(-MAX_STEP_EV, MAX_STEP_EV).exp2()
        } else {
            commanded
        }
    }
}
