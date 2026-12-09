//! The infrared exposure loop (design §4, "A pure library, shared with
//! gazed"): statistics from a Y10 frame and an exposure loop on them, for
//! the face-recognition daemon's IR sensor. No ISP behind it, so no digital
//! gain: exposure and analogue gain only.
//!
//! - [`MonoStats`]: every 4th pixel of every 2nd line (29 808 samples at
//!   648 × 368), black subtracted: a histogram of the frame, the clipped
//!   share, and the mean of the samples inside the face area (the whole
//!   frame without one).
//! - [`MonoAe`]: the colour loop's predictor core ([`crate::predictor`]) on
//!   the face area's mean, aimed at mid-grey (0.18 × white); the
//!   highlights' p99.5 goes to 0.90 × white while at most 0.5 % of the
//!   samples clip (beyond, a half-stop probe), but never darkens the face
//!   by more than 1 EV. Exposure first, then analogue gain, on the mode's
//!   shortest frame; no flicker steps (the IR emitter lights the face).
//!
//! Fixed size after `new`: a frame allocates nothing.

use thiserror::Error;

use hyprnux_camera_stack_sensor::description::{Cfa, Mode, SensorDescription};
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::units::Rect;
use hyprnux_camera_stack_sensor::Request;

use crate::ae::{CLIP_SHARE, HIGHLIGHT, MID_GREY, PROBE_EV, PROTECT_EV};
use crate::ladder::Ladder;
use crate::predictor::Predictor;

/// Y10 levels.
pub const LEVELS: usize = 1024;
/// The highest Y10 code: a sample at it is clipped.
const TOP: u16 = (LEVELS - 1) as u16;
/// Samples every this many pixels of a sampled line.
pub const STEP_X: usize = 4;
/// Every this many lines.
pub const STEP_Y: usize = 2;
/// The highlights' percentile.
pub const PERCENTILE: f64 = 0.995;
/// The darkest face mean the loop divides by, DN above black.
const FLOOR_DN: f64 = 0.5;

/// What the mono loop refuses.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum MonoError {
    #[error("mode {0} is not monochrome")]
    NotMono(String),
    #[error("black level {black} leaves no range under {TOP}")]
    Black { black: u32 },
    #[error("a stride of {stride} samples is narrower than the {width}-pixel line")]
    Stride { stride: usize, width: usize },
    #[error("the frame holds {len} samples, {need} needed")]
    Short { len: usize, need: usize },
    #[error("the face area {0:?} leaves the {1} × {2} frame")]
    Face(Rect, u32, u32),
}

/// The statistics of one Y10 frame.
#[derive(Debug, Clone, PartialEq)]
pub struct MonoStats {
    width: usize,
    height: usize,
    black: u16,
    /// Samples per level above black.
    histogram: [u32; LEVELS],
    samples: u32,
    clipped: u32,
    face_sum: u64,
    face_samples: u32,
}

impl MonoStats {
    /// Empty statistics for frames of `mode`, black level from `sensor`.
    pub fn new(sensor: &SensorDescription, mode: &Mode) -> Result<MonoStats, MonoError> {
        if mode.cfa() != Cfa::Mono {
            return Err(MonoError::NotMono(mode.id().to_string()));
        }
        // Y10: the level at 10 bits.
        let levels = sensor.black_level();
        let black = levels.levels()[0] >> levels.bits().saturating_sub(10);
        if black >= u32::from(TOP) {
            return Err(MonoError::Black { black });
        }
        Ok(MonoStats {
            width: mode.size().w() as usize,
            height: mode.size().h() as usize,
            black: black as u16,
            histogram: [0; LEVELS],
            samples: 0,
            clipped: 0,
            face_sum: 0,
            face_samples: 0,
        })
    }

    /// Reads `frame`, Y10 in 16-bit containers (low bits), `stride`
    /// samples per line, the face in `face` (frame pixels; `None`: the
    /// whole frame). Refused whole, the last statistics stay.
    pub fn compute(
        &mut self,
        frame: &[u16],
        stride: usize,
        face: Option<Rect>,
    ) -> Result<(), MonoError> {
        let (w, h) = (self.width, self.height);
        if stride < w {
            return Err(MonoError::Stride { stride, width: w });
        }
        let need = stride * (h - 1) + w;
        if frame.len() < need {
            return Err(MonoError::Short {
                len: frame.len(),
                need,
            });
        }
        let (fx, fy, fw, fh) = match face {
            Some(r) => {
                let inside = (r.x() + r.w()) as usize <= w && (r.y() + r.h()) as usize <= h;
                if !inside {
                    return Err(MonoError::Face(r, w as u32, h as u32));
                }
                (
                    r.x() as usize,
                    r.y() as usize,
                    r.w() as usize,
                    r.h() as usize,
                )
            }
            None => (0, 0, w, h),
        };
        self.histogram = [0; LEVELS];
        self.samples = 0;
        self.clipped = 0;
        self.face_sum = 0;
        self.face_samples = 0;
        for y in (0..h).step_by(STEP_Y) {
            let line = &frame[y * stride..y * stride + w];
            let in_rows = (fy..fy + fh).contains(&y);
            for (x, &raw) in line.iter().enumerate().step_by(STEP_X) {
                let v = raw.min(TOP);
                self.clipped += u32::from(v == TOP);
                let above = v.saturating_sub(self.black);
                self.histogram[usize::from(above)] += 1;
                if in_rows && (fx..fx + fw).contains(&x) {
                    self.face_sum += u64::from(above);
                    self.face_samples += 1;
                }
            }
        }
        self.samples = self.histogram.iter().sum();
        Ok(())
    }

    /// White, DN above black.
    pub fn white(&self) -> f64 {
        f64::from(TOP - self.black)
    }

    pub const fn samples(&self) -> u32 {
        self.samples
    }

    pub const fn face_samples(&self) -> u32 {
        self.face_samples
    }

    /// The face area's mean, DN above black.
    pub fn face_mean(&self) -> Option<f64> {
        (self.face_samples > 0).then(|| self.face_sum as f64 / f64::from(self.face_samples))
    }

    /// The share of samples at the top code.
    pub fn clipped_share(&self) -> f64 {
        f64::from(self.clipped) / f64::from(self.samples.max(1))
    }

    /// The level (DN above black) under which `share` of the samples are.
    pub fn percentile(&self, share: f64) -> f64 {
        let want = (share * f64::from(self.samples)).ceil() as u64;
        let mut seen = 0u64;
        for (level, &n) in self.histogram.iter().enumerate() {
            seen += u64::from(n);
            if seen >= want.max(1) {
                return level as f64;
            }
        }
        (LEVELS - 1) as f64
    }
}

/// The IR exposure loop of one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct MonoAe {
    ladder: Ladder,
    core: Predictor,
    initial: Request,
    goal: f64,
    /// Where the face's mean is put, DN above black.
    target: f64,
}

impl MonoAe {
    /// The loop for `mode`, starting from the shortest frame's longest
    /// exposure at unity gain.
    pub fn new(sensor: &SensorDescription, mode: &Mode) -> Result<MonoAe, MonoError> {
        let stats = MonoStats::new(sensor, mode)?;
        let ladder = Ladder::new(sensor, mode, mode.frame_length().min());
        let goal = f64::from(ladder.top(false, 1.0));
        let initial = ladder.plan(goal, false, 1.0, true).request;
        Ok(MonoAe {
            ladder,
            core: Predictor::new(),
            initial,
            goal,
            target: MID_GREY * stats.white(),
        })
    }

    pub const fn initial_request(&self) -> Request {
        self.initial
    }

    /// The face's target mean, DN above black.
    pub const fn target(&self) -> f64 {
        self.target
    }

    /// The last frame's distance to its wanted exposure, EV.
    pub const fn error_ev(&self) -> f64 {
        self.core.error_ev()
    }

    /// The commanded E, lines at unity gain.
    pub const fn goal(&self) -> f64 {
        self.goal
    }

    /// One frame: `stats` of a frame taken with `had`, while `commanded`
    /// is what the sensor will have once every issued write lands. The
    /// controls to write, when they change.
    pub fn on_frame(
        &mut self,
        had: ControlState,
        commanded: ControlState,
        stats: &MonoStats,
    ) -> Option<Request> {
        let face = stats.face_mean()?;
        let white = stats.white();
        let frame = self
            .ladder
            .exposure(had.exposure.get(), had.analogue_gain.get());
        let mid = frame * self.target / face.max(FLOOR_DN);
        let room = HIGHLIGHT * white / stats.percentile(PERCENTILE).max(1.0);
        let high = if stats.clipped_share() <= CLIP_SHARE {
            frame * room
        } else {
            frame * PROBE_EV.exp2() * room.min(1.0)
        };
        let wanted = mid.min(high).max(mid * (-PROTECT_EV).exp2());
        let now = self
            .ladder
            .exposure(commanded.exposure.get(), commanded.analogue_gain.get());
        self.goal = self.core.step(wanted, now);
        let r = self.ladder.plan(self.goal, false, 1.0, true).request;
        let same = r.frame_length == commanded.frame_length.get()
            && r.exposure == commanded.exposure.get()
            && r.analogue_gain == commanded.analogue_gain.get();
        (!same).then_some(r)
    }
}
