//! The exposure loop (design §4, "AE: Smith predictor in log2 EV"): one
//! decision per frame for exposure, analogue gain and frame length.
//!
//! - E, the exposure, is lines at unity gain with the GPU digital gain
//!   included ([`crate::ladder`] turns it into controls).
//! - Each usable frame: the metered mid-tones M and the exposure the frame
//!   really had give E_req = E_frame·M*/M, M* = 0.18·white·2^EVcomp,
//!   pulled down for the highlights (p99 at 0.90·white while at most 0.5 %
//!   of quads clip; beyond, a half-stop probe) but never more than 1 EV
//!   under the plain metered exposure (0 EV; under E_mid when the target
//!   is darker), so a brightness above 0 never takes the highlights' room;
//!   the GPU tone curve lifts the mid-tones by the gap
//!   ([`Ae::midtone_lift`], [`split`]). The lift is the gap the frame
//!   really has: E_mid over the frame's exposure, at least 1, at most
//!   E_mid/E_req. Converged, the two are the same; while the exposure
//!   still comes down, the frame is not lifted twice.
//! - The highlights' hold ([`Hold`]): once the loop's own climb
//!   brought a frame into the clipping, it keeps the metered mid-tones
//!   [`HOLD_EV`] under the darkest frame that clipped, so the climb back
//!   after the probe stops short of the clipping instead of crossing it
//!   again (the probe on, the probe off: a limit cycle on a steady scene).
//!   The hold follows the light (it is a level of the metered mid-tones,
//!   not an exposure) and goes when the scene's key moves by more than
//!   [`RELEASE_EV`].
//! - The error e = log2 E_req − log2 E_cmd, with E_cmd what the sensor
//!   will have once every issued write lands ([`FrameView::commanded`]),
//!   goes through the predictor core shared with the mono loop
//!   ([`crate::predictor`]: Smith predictor, dead-band, damping).
//! - The frame lengthens (ladder step 3, down to the frame-rate floor) or
//!   shortens after 8 frames in a row asking for it.
//! - Exposure moves on the steps of the detected flicker, or of the
//!   lock (50 Hz mains, 60 Hz when set) while the detector cannot tell;
//!   below the first step unless it reports the flicker in force. Set to
//!   50 Hz or 60 Hz, the other frequency is never taken; set off, there
//!   are no steps. Under the 50 Hz lock's steps both frequencies are
//!   blind (whole 100 Hz periods; 120 Hz under a sinc of at most 0.16),
//!   so "no flicker" can only come from frames below the first step: a
//!   bright scene goes there while the detector cannot tell, and a
//!   flicker it then finds sends exposure back to the steps.
//! - The settings ([`Ae::apply`]): EV compensation moves the target,
//!   a lock keeps the controls in effect, manual exposure and gain go to
//!   the sensor as given (digital gain 1), "slow in the dark" off keeps
//!   the short frame. Under a lock or manual exposure, EV compensation is
//!   a gain on the picture instead ([`Ae::look_gain`]).
//! - The digital gain of each frame follows from the controls it really
//!   had: the frame where the controls land gets their residual.
//! - `highlights` sets the guard's clipped share (0.5 % by default);
//!   `highlights = "off"` or `even-light = "off"` takes the guard, its
//!   hold and the lift away: the exposure puts the mid-tones on the target.
//!   `even-light = "strong"` is "mild" here (its softer shoulder is the
//!   tone curve's).
//! - `digital-gain = "unity"`: E counts the sensor's digital gain against
//!   the driver's default, so the plans raise the analogue gain by what the
//!   register loses and E stays; under a lock the locked E is planned
//!   again at the new code; manual exposure keeps its controls as given.
//! - `digital-gain = "2x"` or `"4x"`: the same, at twice or four times the
//!   unity code, brought into the sensor's `min_code..=max_code` (on the
//!   OV02E10, 512 and 1020, the last code, for 1024).
//!
//! Fixed size after [`Ae::new`]: a frame allocates nothing.

use thiserror::Error;

use hyprnux_camera_stack_sensor::description::{DigitalGain, Mode, SensorDescription};
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::settings::{
    slow_frame_length, CameraSettings, ClipShare, EvenLight, ExposureMode, FlickerMode, Highlights,
};
use hyprnux_camera_stack_sensor::stats::{FrameStats, GR, UNITS_PER_DN};
use hyprnux_camera_stack_sensor::units::{GainCode, Positive, Rect};
use hyprnux_camera_stack_sensor::{Controller, FrameView, Request};

use crate::flicker::{Flicker, FlickerDetector, LightHz};
use crate::ladder::{Ladder, Pinned, Plan};
use crate::meter::{Metering, Reading};
use crate::predictor::Predictor;
pub use crate::predictor::{DEAD_BAND_EV, FAR_EV, MAX_STEP_EV, STOP_EV};

/// The mid-grey target, a share of white.
pub const MID_GREY: f64 = 0.18;
/// Where the highlights' p99 goes, a share of white.
pub const HIGHLIGHT: f64 = 0.90;
/// The clipped share up to which p99 can be placed.
pub const CLIP_SHARE: f64 = 0.005;
/// Beyond it, a probe of half a stop down.
pub const PROBE_EV: f64 = -0.5;
/// The most the highlights hold the exposure under the plain metered one
/// (mid-tones on [`MID_GREY`], brightness 0), EV. A brightness above 0
/// raises the target over that exposure, so the lift reaches up to
/// `PROTECT_EV` plus the brightness (+0.75 EV is the shipped look).
pub const PROTECT_EV: f64 = 1.0;
/// Once the loop climbed into a clip, how far under the clipped frame's
/// metered mid-tones the hold keeps them, EV ([`Hold`]). Smaller
/// than the probe's half stop, so the probe still leads the way down.
pub const HOLD_EV: f64 = 0.25;
/// The move of the scene's key (the metered mid-tones per unit of
/// exposure, read on a frame that does not clip) that drops the hold, EV.
pub const RELEASE_EV: f64 = 0.5;
/// Frames in a row asking for the other frame length before it changes.
pub const HYSTERESIS_FRAMES: u8 = 8;
/// Plans remembered for the frames still in flight.
const PLANS: usize = 8;

/// The converged state saved at stream stop and given back at the next
/// start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WarmStart {
    /// E, lines at unity gain, digital gain included.
    pub exposure: Positive,
    /// The long frame (ladder step 3).
    pub long: bool,
}

/// What one frame's reading asks of the exposure, in E (lines at unity
/// gain), and the lift that gives the mid-tones back.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Split {
    /// The exposure that puts the mid-tones on the target.
    pub mid: f64,
    /// The exposure asked for: `mid`, pulled down for the highlights, at
    /// most [`PROTECT_EV`] under the plain metered exposure (or under
    /// `mid` when the target is darker).
    pub wanted: f64,
    /// The tone curve's mid-tone gain for this frame: `mid` over the
    /// frame's exposure, from 1 to `mid / wanted` (at most
    /// 2^(PROTECT_EV + max(EVcomp, 0))).
    pub lift: f64,
}

/// The split of a frame of exposure `frame` (any unit: only ratios count)
/// read as `reading`, for the mid-tone `target` and the sensor `white`
/// (both in the reading's unit, DN above black), with no hold. The offline
/// render calls this one; the exposure loop calls [`split_held`].
pub fn split(frame: f64, target: f64, white: f64, reading: &Reading) -> Split {
    split_held(frame, target, white, reading, None)
}

/// [`split`] under the highlights' hold: `held`, the metered mid-tones
/// the hold allows (the reading's unit; [`Hold::update`]), caps the
/// highlights' exposure at `frame · held / mean`. The guard's floor still
/// bounds it: never more than [`PROTECT_EV`] under the plain metered
/// exposure. `None` is [`split`], bit for bit.
pub fn split_held(
    frame: f64,
    target: f64,
    white: f64,
    reading: &Reading,
    held: Option<f64>,
) -> Split {
    split_bound(frame, target, white, reading, held, Some(CLIP_SHARE)).0
}

/// What gave a frame's wanted exposure ([`Split::wanted`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    /// The mid-tones' target.
    Mid,
    /// The highlights' p99 placement (at most [`CLIP_SHARE`] clipped).
    Room,
    /// The half-stop probe (more than [`CLIP_SHARE`] clipped).
    Probe,
    /// The highlights' hold ([`Hold`]).
    Hold,
    /// The guard's floor, [`PROTECT_EV`] under the plain metered exposure.
    Guard,
}

impl Bound {
    /// Every bound, in the order of [`Bounds::frames`].
    pub const ALL: [Bound; 5] = [
        Bound::Mid,
        Bound::Room,
        Bound::Probe,
        Bound::Hold,
        Bound::Guard,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Bound::Mid => "mid-tones",
            Bound::Room => "p99 placement",
            Bound::Probe => "probe",
            Bound::Hold => "hold",
            Bound::Guard => "guard",
        }
    }
}

/// [`split_held`] and what gave its wanted exposure: the same arithmetic,
/// bit for bit, with the clipped share `clip` in place of [`CLIP_SHARE`]
/// (`highlights`). `None` (`highlights = "off"`, `even-light = "off"`):
/// no highlight guard, the mid-tones' exposure and no lift.
fn split_bound(
    frame: f64,
    target: f64,
    white: f64,
    reading: &Reading,
    held: Option<f64>,
    clip: Option<f64>,
) -> (Split, Bound) {
    let mid = frame * target / reading.mean;
    let Some(clip) = clip else {
        let split = Split {
            mid,
            wanted: mid,
            lift: 1.0,
        };
        return (split, Bound::Mid);
    };
    // The plain metered exposure (brightness 0): the guard's floor counts
    // from it, so a brighter target leaves the highlights their room.
    let plain = frame * (MID_GREY * white) / reading.mean;
    let room = HIGHLIGHT * white / reading.p99.max(1.0);
    let (mut high, mut bound) = if reading.clipped <= clip {
        (frame * room, Bound::Room)
    } else {
        (frame * PROBE_EV.exp2() * room.min(1.0), Bound::Probe)
    };
    if let Some(level) = held {
        let hold = frame * level / reading.mean;
        if hold < high {
            (high, bound) = (hold, Bound::Hold);
        }
    }
    let floor = mid.min(plain) * (-PROTECT_EV).exp2();
    let wanted = mid.min(high).max(floor);
    let bound = if floor > mid.min(high) {
        Bound::Guard
    } else if mid <= high {
        Bound::Mid
    } else {
        bound
    };
    let lift = (mid / frame).max(1.0).min(mid / wanted);
    (Split { mid, wanted, lift }, bound)
}

/// What gave the wanted exposure over a stream's frames, and the clipped
/// shares they read: the end-of-stream line's numbers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bounds {
    /// Frames per bound, in the order of [`Bound::ALL`].
    pub frames: [u32; 5],
    /// The least and the most clipped share read (`None`: no frame yet).
    pub clipped: Option<(f64, f64)>,
}

impl Bounds {
    const fn new() -> Bounds {
        Bounds {
            frames: [0; 5],
            clipped: None,
        }
    }

    fn count(&mut self, bound: Bound, clipped: f64) {
        let i = Bound::ALL.iter().position(|&b| b == bound).unwrap_or(0);
        self.frames[i] = self.frames[i].saturating_add(1);
        self.clipped = Some(match self.clipped {
            None => (clipped, clipped),
            Some((lo, hi)) => (lo.min(clipped), hi.max(clipped)),
        });
    }
}

/// The highlights' hold of one stream.
///
/// Without it, a scene whose highlights clip under their p99 placement (a
/// small bright area, under 1 % of the quads, clips while p99 still has
/// room) makes a limit cycle: a frame over [`CLIP_SHARE`] gets the
/// half-stop probe (|e| ≥ [`FAR_EV`]: the loop moves at once), the frames
/// under it get the p99 placement again, which lies above the clipping,
/// and so on. At +0.75 EV the mid-tones' wish sits above that edge, so the
/// loop rides it; at 0 EV the mid-tones are usually reached first and the
/// edge is never touched.
///
/// The hold is a level of the metered mid-tones (DN above black), so it
/// follows the light: half the light, twice the exposure, the same level.
/// - It starts when the loop's own climb brings a frame over
///   [`CLIP_SHARE`]: the frame before did not clip and had less exposure.
///   A frame that clips at the exposure of the one before (the light
///   came up), or on the way down, starts nothing: the probe and the p99
///   placement do as they always did, and the hold waits for the climb
///   back into the clipping, if there is one.
/// - Its level is the clipped frame's metered mid-tones × 2^−[`HOLD_EV`];
///   a later frame over [`CLIP_SHARE`] lowers it the same way. It never
///   rises.
/// - The first frame after that which does not clip records the scene's
///   key, its metered mid-tones per unit of exposure. A later frame that
///   does not clip and reads a key more than [`RELEASE_EV`] away drops the
///   hold: the scene changed, and the next climb into a clip sets a new
///   one.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Hold {
    level: Option<f64>,
    key: Option<f64>,
    /// The exposure of the last frame read, when it did not clip.
    below: Option<f64>,
    /// Frames over [`CLIP_SHARE`] the loop read.
    clipped_frames: u32,
    /// Times the level was set or lowered.
    lowered: u32,
    /// Times a scene change dropped it.
    released: u32,
}

impl Hold {
    /// No hold yet.
    pub const fn new() -> Hold {
        Hold {
            level: None,
            key: None,
            below: None,
            clipped_frames: 0,
            lowered: 0,
            released: 0,
        }
    }

    /// Takes one frame of exposure `frame` (any unit, as [`split`]) read
    /// as `reading`; returns the level in force for this frame (`None`: no
    /// hold).
    pub fn update(&mut self, frame: f64, reading: &Reading) -> Option<f64> {
        self.update_at(frame, reading, CLIP_SHARE)
    }

    /// [`Hold::update`] with the clipped share `clip` in place of
    /// [`CLIP_SHARE`] (`highlights`).
    pub fn update_at(&mut self, frame: f64, reading: &Reading, clip: f64) -> Option<f64> {
        if reading.clipped > clip {
            self.clipped_frames = self.clipped_frames.saturating_add(1);
            let climbed = self.below.is_some_and(|below| frame > below);
            let level = reading.mean * (-HOLD_EV).exp2();
            let lower = match self.level {
                Some(held) => level < held,
                None => climbed,
            };
            if lower {
                self.level = Some(level);
                self.key = None;
                self.lowered = self.lowered.saturating_add(1);
            }
            self.below = None;
        } else {
            self.below = Some(frame);
            if self.level.is_some() {
                let key = reading.mean / frame;
                match self.key {
                    None => self.key = Some(key),
                    Some(was) if (key / was).log2().abs() > RELEASE_EV => {
                        self.level = None;
                        self.key = None;
                        self.released = self.released.saturating_add(1);
                    }
                    Some(_) => {}
                }
            }
        }
        self.level
    }

    /// The level in force, DN of the metered mid-tones (`None`: no hold).
    pub const fn level(&self) -> Option<f64> {
        self.level
    }

    /// Frames over [`CLIP_SHARE`], times the level was set or lowered, and
    /// times a scene change dropped it.
    pub const fn counts(&self) -> (u32, u32, u32) {
        (self.clipped_frames, self.lowered, self.released)
    }
}

/// The sensor's white in the reading's unit (10-bit DN above black, green).
pub fn stats_white(sensor: &SensorDescription) -> f64 {
    f64::from(sensor.black_level().white_stats()[GR]) / UNITS_PER_DN as f64
}

/// The mid-tone target for `white` and an EV compensation `ev_comp`.
pub fn target(white: f64, ev_comp: f64) -> f64 {
    MID_GREY * white * ev_comp.exp2()
}

#[derive(Debug, Clone, PartialEq, Error)]
pub enum AeError {
    #[error("the shown area {0:?} leaves the mode's active area")]
    Shown(Rect),
}

/// A plan the sensor may still be running: its exposure, gain code and
/// sensor digital gain code, and the GPU digital gain that goes with them.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Planned {
    exposure: u32,
    gain: u32,
    code: u32,
    digital: f64,
}

/// The clipped share of the highlight guard the settings ask for (`None`:
/// no guard). The default is [`CLIP_SHARE`] itself, bit for bit.
fn clip_of(settings: &CameraSettings) -> Option<f64> {
    match (settings.even_light, settings.highlights) {
        (EvenLight::Off, _) | (_, Highlights::Off) => None,
        (_, Highlights::Clip(share)) if share == ClipShare::DEFAULT => Some(CLIP_SHARE),
        (_, Highlights::Clip(share)) => Some(share.get() / 100.0),
    }
}

/// The exposure loop of one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct Ae {
    ladder: Ladder,
    meter: Metering,
    flicker: FlickerDetector,
    flicker_mode: FlickerMode,
    exposure_mode: ExposureMode,
    slow: bool,
    white: f64,
    target: f64,
    ev_comp: f64,
    core: Predictor,
    long: bool,
    /// Frames in a row asking for the other frame length.
    asking: u8,
    plans: [Option<Planned>; PLANS],
    newest: usize,
    initial: Request,
    goal: f64,
    digital: f64,
    lift: f64,
    hold: Hold,
    bounds: Bounds,
    /// The highlight guard's clipped share (`None`: no guard).
    clip: Option<f64>,
    /// The sensor's digital gain codes, the code the settings ask for and
    /// its ratio to the driver's default (1: the default).
    sensor_digital: DigitalGain,
    code: GainCode,
    ratio: f64,
    /// A frame was given to the loop: the start plan is written.
    started: bool,
}

impl Ae {
    /// The loop for `mode` metering the area `shown` (absolute mode
    /// pixels; `None`: the read area), automatic at 0 EV until
    /// [`Ae::apply`] gives it the settings, from
    /// `warm` (the last stream's state) or from a mid-indoor exposure (the
    /// short frame's top flicker step at unity gain).
    pub fn new(
        sensor: &SensorDescription,
        mode: &Mode,
        shown: Option<Rect>,
        warm: Option<WarmStart>,
    ) -> Result<Ae, AeError> {
        if let Some(shown) = shown {
            if !mode.active_area().contains(shown) {
                return Err(AeError::Shown(shown));
            }
        }
        let ladder = Ladder::new(sensor, mode, slow_frame_length(mode));
        let period = ladder.period(LightHz::Hz100);
        let (goal, long) = warm.map_or((f64::from(ladder.top(false, period)), false), |w| {
            (w.exposure.get(), w.long)
        });
        let white = stats_white(sensor);
        let plan = ladder.plan(goal, long, period, false);
        let mut ae = Ae {
            flicker: FlickerDetector::new(mode.line_time()),
            meter: Metering::new(shown),
            flicker_mode: FlickerMode::Auto,
            exposure_mode: ExposureMode::Auto,
            slow: true,
            white,
            target: target(white, 0.0),
            ev_comp: 0.0,
            core: Predictor::new(),
            long,
            asking: 0,
            plans: [None; PLANS],
            newest: 0,
            initial: plan.request,
            goal,
            digital: plan.digital,
            lift: 1.0,
            hold: Hold::new(),
            bounds: Bounds::new(),
            clip: Some(CLIP_SHARE),
            sensor_digital: *sensor.digital_gain(),
            code: sensor.digital_gain().driver_default(),
            ratio: 1.0,
            started: false,
            ladder,
        };
        ae.remember(plan);
        Ok(ae)
    }

    /// Takes the settings from the next frame on.
    ///
    /// - `highlights` and `even-light` set the guard's clipped share, or
    ///   take the guard and the lift away ([`split_bound`]).
    /// - `digital-gain`: E counts the sensor's digital gain against the
    ///   driver's default, so a new code makes the plans ask for the
    ///   exposure and analogue gain that keep E; the scheduler writes the
    ///   code with them ([`Ae::sensor_digital_gain`]). Before the first
    ///   frame the start plan is made again at the new code.
    pub fn apply(&mut self, settings: &CameraSettings) {
        self.ev_comp = settings.ev_comp.get();
        self.target = target(self.white, self.ev_comp);
        self.flicker_mode = settings.flicker;
        self.exposure_mode = settings.exposure;
        self.slow = settings.slow_in_dark;
        if !self.slow {
            self.long = false;
            self.asking = 0;
        }
        self.clip = clip_of(settings);
        // `Sensor` keeps the driver's code; the other levels are the unity
        // code times 1, 2 or 4, brought into the sensor's codes.
        self.code = match settings.digital_gain.times() {
            None => self.sensor_digital.driver_default(),
            Some(times) => self.sensor_digital.times_unity(times),
        };
        let ratio = self.sensor_digital.ratio(self.code);
        if ratio != self.ratio {
            self.ratio = ratio;
            if !self.started {
                let period = self.ladder.period(LightHz::Hz100);
                let plan = self
                    .ladder
                    .plan(self.goal / self.ratio, self.long, period, false);
                self.initial = plan.request;
                self.digital = plan.digital;
                self.remember(plan);
            }
        }
    }

    /// Holds the controls the driver lacks: the plans move the
    /// others and the GPU digital gain only. Before the first frame the
    /// start plan is made again with them held.
    pub fn pin(&mut self, pinned: Pinned) {
        self.ladder.pin(pinned);
        if pinned.frame_length.is_some() {
            self.long = false;
            self.asking = 0;
        }
        if !self.started {
            let period = self.ladder.period(LightHz::Hz100);
            let plan = self
                .ladder
                .plan(self.goal / self.ratio, self.long, period, false);
            self.initial = plan.request;
            self.digital = plan.digital;
            self.plans = [None; PLANS];
            self.remember(plan);
        }
    }

    /// The sensor's digital gain code the settings ask for (the driver's
    /// default for `digital-gain = "sensor"`, else the unity code times 1,
    /// 2 or 4 for `unity`, `2x` and `4x`, in the sensor's range).
    pub const fn sensor_digital_gain(&self) -> GainCode {
        self.code
    }

    /// The highlight guard's clipped share in force (`None`: no guard).
    pub const fn clip_share(&self) -> Option<f64> {
        self.clip
    }

    /// The last frame's distance to its wanted exposure, |e| in EV (0
    /// while the exposure is locked or manual).
    pub const fn error_ev(&self) -> f64 {
        self.core.error_ev()
    }

    /// The controls to write before the stream starts.
    pub const fn initial_request(&self) -> Request {
        self.initial
    }

    /// The GPU digital gain of the last frame given to the loop.
    pub const fn digital_gain(&self) -> f64 {
        self.digital
    }

    /// How much the tone curve lifts the mid-tones the highlights darkened
    /// (≥ 1, at most 2^(1 + max(EVcomp, 0)): [`PROTECT_EV`] and the
    /// brightness).
    pub const fn midtone_lift(&self) -> f64 {
        self.lift
    }

    /// Where the target puts a mid-grey, a share of white: 0.18 · 2^EVcomp.
    /// The tone curve's lift brings the darkened mid-tones back there.
    pub fn target_share(&self) -> f64 {
        self.target / self.white
    }

    /// The gain EV compensation puts on the picture: 2^EVcomp under a lock
    /// or manual exposure (the loop then never reads its target), else 1.
    pub fn look_gain(&self) -> f64 {
        match self.exposure_mode {
            ExposureMode::Auto => 1.0,
            ExposureMode::Lock | ExposureMode::Manual { .. } => self.ev_comp.exp2(),
        }
    }

    pub fn flicker(&self) -> Flicker {
        self.flicker.verdict()
    }

    /// The highlights' hold ([`Hold`]).
    pub const fn hold(&self) -> &Hold {
        &self.hold
    }

    /// What gave the wanted exposure over the frames the loop decided, and
    /// the clipped shares they read.
    pub const fn bounds(&self) -> &Bounds {
        &self.bounds
    }

    /// The next E_cmd for a frame of sensor exposure `frame` (E, before
    /// the digital gain) read as `reading`, while `commanded` is what the
    /// sensor will have once every write lands: the hold, the split, then
    /// the predictor. Sets the frame's mid-tone lift.
    fn decide(&mut self, frame: f64, reading: &Reading, commanded: f64) -> f64 {
        // Without the guard there is no clip to hold under.
        let held = match self.clip {
            Some(clip) => self.hold.update_at(frame, reading, clip),
            None => None,
        };
        let (Split { wanted, lift, .. }, bound) =
            split_bound(frame, self.target, self.white, reading, held, self.clip);
        self.bounds.count(bound, reading.clipped);
        self.lift = lift;
        self.core.step(wanted, commanded)
    }

    /// The state to save at stream stop (an event, not a timer).
    pub fn warm_start(&self) -> Option<WarmStart> {
        Some(WarmStart {
            exposure: Positive::new(self.goal).ok()?,
            long: self.long,
        })
    }

    /// The flicker steps in force, in lines, and whether exposure may go
    /// below the first one. Off: steps of one line.
    fn steps(&self) -> (f64, bool) {
        let lock = match self.flicker_mode {
            FlickerMode::Off => return (1.0, true),
            FlickerMode::Hz60 => LightHz::Hz120,
            FlickerMode::Auto | FlickerMode::Hz50 => LightHz::Hz100,
        };
        match self.flicker.verdict() {
            Flicker::Present(light) if self.flicker_mode == FlickerMode::Auto || light == lock => {
                (self.ladder.period(light), false)
            }
            _ => (self.ladder.period(lock), true),
        }
    }

    /// The plan's request, when it differs from what is commanded.
    fn changed(plan: Plan, commanded: ControlState) -> Option<Request> {
        let c = commanded;
        let unchanged = plan.request
            == Request {
                frame_length: c.frame_length.get(),
                exposure: c.exposure.get(),
                analogue_gain: c.analogue_gain.get(),
            };
        (!unchanged).then_some(plan.request)
    }

    fn remember(&mut self, plan: Plan) {
        let p = Planned {
            exposure: plan.request.exposure,
            gain: plan.request.analogue_gain,
            code: self.code.get(),
            digital: plan.digital,
        };
        let key = |n: &Planned| (n.exposure, n.gain, n.code);
        let newest = &mut self.plans[self.newest];
        if newest.is_some_and(|n| key(&n) == key(&p)) {
            *newest = Some(p);
        } else {
            self.newest = (self.newest + 1) % PLANS;
            self.plans[self.newest] = Some(p);
        }
    }

    /// The digital gain that goes with `controls`: the newest plan with
    /// their exposure, gain and sensor digital gain, else 1. The daemon
    /// asks it for a frame before the GPU processes it (the frame's
    /// controls from the ledger), so the frame where new controls land
    /// gets their residual at once.
    pub fn digital_for(&self, controls: ControlState) -> f64 {
        let key = (
            controls.exposure.get(),
            controls.analogue_gain.get(),
            controls.digital_gain.get(),
        );
        (0..PLANS)
            .map(|i| self.plans[(self.newest + PLANS - i) % PLANS])
            .find_map(|p| p.filter(|p| (p.exposure, p.gain, p.code) == key))
            .map_or(1.0, |p| p.digital)
    }

    /// The sensor's digital gain of `controls` over the driver's default
    /// (1 at the default, exactly).
    fn ratio_of(&self, controls: ControlState) -> f64 {
        self.sensor_digital.ratio(controls.digital_gain)
    }

    /// E of `controls`, digital gains included.
    fn exposure_of(&self, controls: ControlState) -> f64 {
        self.ladder
            .exposure(controls.exposure.get(), controls.analogue_gain.get())
            * self.digital_for(controls)
            * self.ratio_of(controls)
    }
}

impl Controller for Ae {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        self.started = true;
        // The line time in use is the frame clock's: the file's
        // until it has measured one. Nothing else holds it for the plans.
        if view.line_time != self.ladder.line_time() {
            self.ladder.set_line_time(view.line_time);
            self.flicker.set_line_time(view.line_time);
        }
        let had = view.controls.state;
        self.digital = self.digital_for(had);
        if !view.usable {
            self.flicker.reset();
            return None;
        }
        self.flicker.update(view.landing.frame, had, stats);
        match self.exposure_mode {
            ExposureMode::Auto => {}
            ExposureMode::Lock => {
                self.core.hold();
                // The sensor's digital gain moved under the lock: the
                // controls that keep the locked E at the new code.
                if self.ratio_of(view.commanded) == self.ratio {
                    return None;
                }
                let locked = self.exposure_of(view.commanded);
                let (period, free_below) = self.steps();
                let plan = self
                    .ladder
                    .plan(locked / self.ratio, self.long, period, free_below);
                self.remember(plan);
                return Self::changed(plan, view.commanded);
            }
            ExposureMode::Manual { exposure_us, gain } => {
                self.core.hold();
                let plan = self.ladder.manual(exposure_us, gain);
                let r = plan.request;
                self.goal = self.ladder.exposure(r.exposure, r.analogue_gain);
                self.long = r.frame_length > self.ladder.frame_length(false).get();
                self.remember(plan);
                return Self::changed(plan, view.commanded);
            }
        }
        let reading = self.meter.read(stats)?;

        // E_req from the frame's own sensor exposure (its statistics are
        // taken before the GPU digital gain, after the sensor's).
        let frame = self
            .ladder
            .exposure(had.exposure.get(), had.analogue_gain.get())
            * self.ratio_of(had);
        let commanded = self.exposure_of(view.commanded);
        let goal = self.decide(frame, &reading, commanded);

        let (period, free_below) = self.steps();
        let threshold = if self.slow {
            self.ladder.long_threshold(period)
        } else {
            f64::INFINITY
        };
        if (goal > threshold) == self.long {
            self.asking = 0;
        } else {
            self.asking += 1;
            if self.asking >= HYSTERESIS_FRAMES {
                self.long = !self.long;
                self.asking = 0;
            }
        }
        let plan = self
            .ladder
            .plan(goal / self.ratio, self.long, period, free_below);
        self.goal = goal;
        self.remember(plan);
        Self::changed(plan, view.commanded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::settings::EvComp;

    /// `highlights` is the guard's clipped share: a frame with 0.3 % of
    /// its quads clipped gets the p99 placement under a share of 0.5 % (the
    /// default) or 1 %, the half-stop probe under 0.1 %. "off", and
    /// `even-light = "off"`, take the guard and the lift away, a lamp
    /// clipping 20 % included; "strong" keeps the guard as "mild".
    #[test]
    fn the_highlights_share_bounds_the_guard() {
        let white = 959.0;
        let target = target(white, 0.0);
        let reading = Reading {
            mean: target,
            p99: white,
            clipped: 0.003,
        };
        let share = |percent: f64| {
            let settings = CameraSettings {
                highlights: Highlights::Clip(ClipShare::new(percent).unwrap()),
                ..CameraSettings::default()
            };
            clip_of(&settings)
        };
        assert_eq!(clip_of(&CameraSettings::default()), Some(CLIP_SHARE));
        assert_eq!(share(1.0), Some(0.01));
        assert_eq!(share(0.1), Some(0.001));
        for (clip, want) in [
            (Some(CLIP_SHARE), Bound::Room),
            (share(1.0), Bound::Room),
            (share(0.1), Bound::Probe),
        ] {
            let (s, bound) = split_bound(1.0, target, white, &reading, None, clip);
            assert_eq!(bound, want, "{clip:?}");
            let high = match want {
                Bound::Room => HIGHLIGHT,
                _ => PROBE_EV.exp2() * HIGHLIGHT,
            };
            assert!((s.wanted - high).abs() < 1e-12, "{clip:?}: {}", s.wanted);
        }
        // The default share is `split_held`'s, bit for bit.
        let plain = split_held(1.0, target, white, &reading, None);
        let (with, _) = split_bound(1.0, target, white, &reading, None, Some(CLIP_SHARE));
        assert_eq!(plain, with);
        // The hold counts clipped frames against the same share.
        let mut hold = Hold::new();
        hold.update_at(1.0, &reading, 0.01);
        assert_eq!(hold.counts().0, 0);
        hold.update_at(1.0, &reading, 0.001);
        assert_eq!(hold.counts().0, 1);

        let lamp = Reading {
            mean: target / 4.0,
            p99: white,
            clipped: 0.2,
        };
        for settings in [
            CameraSettings {
                highlights: Highlights::Off,
                ..CameraSettings::default()
            },
            CameraSettings {
                even_light: EvenLight::Off,
                ..CameraSettings::default()
            },
        ] {
            let clip = clip_of(&settings);
            assert_eq!(clip, None);
            let (s, bound) = split_bound(1.0, target, white, &lamp, Some(1.0), clip);
            assert_eq!(bound, Bound::Mid);
            assert_eq!((s.wanted, s.lift), (s.mid, 1.0));
            assert!((s.mid - 4.0).abs() < 1e-12);
        }
        let strong = CameraSettings {
            even_light: EvenLight::Strong,
            ..CameraSettings::default()
        };
        assert_eq!(clip_of(&strong), Some(CLIP_SHARE));
    }

    #[test]
    fn the_lift_gives_back_what_the_frame_really_lost() {
        let white = 959.0;
        let target = target(white, 0.0);
        // A frame on target with a highlight at white: the loop asks for
        // less exposure, but this frame has not lost anything yet.
        let bright = Reading {
            mean: target,
            p99: white,
            clipped: 0.0,
        };
        let s = split(1.0, target, white, &bright);
        assert!((s.mid - 1.0).abs() < 1e-12);
        assert!((s.wanted - HIGHLIGHT).abs() < 1e-12);
        assert_eq!(s.lift, 1.0);
        // Converged on that exposure: the mid-tones sit 0.9× low, and the
        // lift is the gap, mid / wanted.
        let converged = Reading {
            mean: target * HIGHLIGHT,
            p99: white * HIGHLIGHT,
            clipped: 0.0,
        };
        let s = split(HIGHLIGHT, target, white, &converged);
        assert!((s.wanted - HIGHLIGHT).abs() < 1e-12);
        assert!((s.lift - 1.0 / HIGHLIGHT).abs() < 1e-12);
        // Never more than 1 EV.
        let lamp = Reading {
            mean: target / 4.0,
            p99: white,
            clipped: 0.2,
        };
        let s = split(1.0, target, white, &lamp);
        assert!((s.lift - 2.0).abs() < 1e-12);
        assert!((s.mid / s.wanted - 2.0).abs() < 1e-12);
    }

    /// The split before the guard counted from the plain exposure.
    fn split_from_the_target(frame: f64, target: f64, white: f64, reading: &Reading) -> Split {
        let mid = frame * target / reading.mean;
        let room = HIGHLIGHT * white / reading.p99.max(1.0);
        let high = if reading.clipped <= CLIP_SHARE {
            frame * room
        } else {
            frame * PROBE_EV.exp2() * room.min(1.0)
        };
        let wanted = mid.min(high).max(mid * (-PROTECT_EV).exp2());
        let lift = (mid / frame).max(1.0).min(mid / wanted);
        Split { mid, wanted, lift }
    }

    #[test]
    fn the_guard_counts_from_the_plain_exposure() {
        let white = 959.0;
        let plain = target(white, 0.0);
        let readings = [
            (plain, white * HIGHLIGHT * 0.56f64.exp2(), 0.0),
            (plain / 3.0, white, 0.2),
            (plain * 2.0, white * 0.5, 0.0),
            (plain / 8.0, white * 0.95, 0.004),
        ];
        // At 0 EV and below, the split is the one it always was, bit for
        // bit.
        for ev in [-2.0, -1.0, -0.25, 0.0] {
            for (mean, p99, clipped) in readings {
                let reading = Reading { mean, p99, clipped };
                for frame in [0.5, 1.0, 1.7] {
                    let t = target(white, ev);
                    assert_eq!(
                        split(frame, t, white, &reading),
                        split_from_the_target(frame, t, white, &reading),
                        "{ev} {reading:?} {frame}"
                    );
                }
            }
        }
        // A lamp that needs 0.56 EV of guard at 0 EV, converged (the
        // frame on the exposure asked): at the shipped +0.75 EV the guard
        // holds the same exposure, p99 on HIGHLIGHT · white, and the lift
        // is the brightness plus the guard. From the target, it stopped
        // 1 EV under it and the lamp clipped.
        let guard = 0.56f64;
        let frame = (-guard).exp2();
        let lamp = Reading {
            mean: plain * frame,
            p99: white * HIGHLIGHT,
            clipped: 0.0,
        };
        let shipped = target(white, 0.75);
        let s = split(frame, shipped, white, &lamp);
        assert!((s.wanted - frame).abs() < 1e-12, "{s:?}");
        assert!((s.lift.log2() - (0.75 + guard)).abs() < 1e-12, "{s:?}");
        let old = split_from_the_target(frame, shipped, white, &lamp);
        assert!((old.wanted.log2() - (0.75 - 1.0)).abs() < 1e-12, "{old:?}");
        assert!((old.lift - 2.0).abs() < 1e-12, "{old:?}");
        // Whatever the reading, the lift stays in 1..=2^(1 + max(EV, 0)).
        for ev in [-2.0, 0.0, 0.75, 2.0] {
            let most = (PROTECT_EV + f64::max(ev, 0.0)).exp2();
            let t = target(white, ev);
            for (mean, p99, clipped) in readings {
                let reading = Reading { mean, p99, clipped };
                for frame in [0.1, 1.0, 10.0] {
                    let s = split(frame, t, white, &reading);
                    assert!(
                        s.lift >= 1.0 && s.lift <= most * (1.0 + 1e-12),
                        "{ev} {s:?}"
                    );
                }
            }
            let probe = Reading {
                mean: plain / 64.0,
                p99: white,
                clipped: 0.5,
            };
            let s = split(1.0, t, white, &probe);
            assert!((s.mid / s.wanted - most).abs() < 1e-9 * most, "{ev} {s:?}");
        }
    }

    /// A steady room with a small window, as the light times the
    /// exposure, x: the mid-tones sit on the plain target at x = [`PLAIN`],
    /// p99 reaches HIGHLIGHT · white at x = [`ROOM`], and the window,
    /// `share` of the quads (under 1 %), clips from x = [`EDGE`] to
    /// [`EDGE`] + [`WIDTH`]: it crosses [`CLIP_SHARE`] well under the p99
    /// placement, as on the real G5 take of the join (j2).
    #[derive(Debug, Clone, Copy)]
    struct Room {
        light: f64,
        share: f64,
    }
    const PLAIN: f64 = 0.8;
    const ROOM: f64 = 1.29;
    const EDGE: f64 = 0.95;
    const WIDTH: f64 = 0.10;
    const WINDOW: f64 = 0.008;

    impl Room {
        const fn lit(light: f64) -> Room {
            Room {
                light,
                share: WINDOW,
            }
        }

        /// Frame `n` of exposure `e`: the metering wobbles by ±0.2 %,
        /// deterministic (a real frame's noise).
        fn read(self, white: f64, e: f64, n: usize) -> Reading {
            let x = self.light * e;
            let wobble = 1.0 + 0.002 * (((n * 7) % 5) as f64 / 2.0 - 1.0);
            Reading {
                mean: MID_GREY * white * x / PLAIN * wobble,
                p99: (HIGHLIGHT * white * x / ROOM).min(white),
                clipped: self.share * ((x - EDGE) / WIDTH).clamp(0.0, 1.0),
            }
        }
    }

    /// One frame of a take: its exposure, its reading, the E_cmd decided
    /// from it and the mid-tone lift it gets.
    #[derive(Debug, Clone, Copy, PartialEq)]
    struct Step {
        e: f64,
        reading: Reading,
        goal: f64,
        lift: f64,
    }

    /// A take of `frames` frames from the exposure `start`: the sensor has
    /// each E_cmd two frames after the decision (the controls' delay), and
    /// `law` decides from (frame's E, reading, E_cmd in force).
    fn take(
        white: f64,
        frames: usize,
        start: f64,
        scene: impl Fn(usize) -> Room,
        mut law: impl FnMut(f64, &Reading, f64) -> (f64, f64),
    ) -> Vec<Step> {
        let mut issued = vec![start, start];
        let mut steps = Vec::with_capacity(frames);
        for n in 0..frames {
            let e = issued[n];
            let reading = scene(n).read(white, e, n);
            let commanded = issued[issued.len() - 1];
            let (goal, lift) = law(e, &reading, commanded);
            issued.push(goal);
            steps.push(Step {
                e,
                reading,
                goal,
                lift,
            });
        }
        steps
    }

    /// The loop of the shipped sensor at `ev` EV.
    fn ae_at(ev: f64) -> Ae {
        let sensor = crate::shipped_ov08x40();
        let mut ae =
            Ae::new(&sensor, &sensor.modes()[0], None, None).unwrap_or_else(|e| panic!("{e}"));
        let ev_comp = EvComp::new(ev).unwrap_or_else(|e| panic!("{e}"));
        ae.apply(&CameraSettings {
            ev_comp,
            ..CameraSettings::default()
        });
        ae
    }

    /// The law before the hold: the split, then the predictor.
    fn without_hold(white: f64, ev: f64) -> impl FnMut(f64, &Reading, f64) -> (f64, f64) {
        let t = target(white, ev);
        let mut core = Predictor::new();
        move |frame, reading, commanded| {
            let s = split(frame, t, white, reading);
            (core.step(s.wanted, commanded), s.lift)
        }
    }

    /// Changes of E_cmd, reversals of its direction, and the largest
    /// clipped share, over `steps`.
    fn hunting(steps: &[Step]) -> (usize, usize, f64) {
        let (mut changes, mut reversals, mut last) = (0, 0, 0i8);
        for pair in steps.windows(2) {
            if pair[1].goal != pair[0].goal {
                changes += 1;
                let sign = if pair[1].goal > pair[0].goal { 1 } else { -1 };
                if last != 0 && sign != last {
                    reversals += 1;
                }
                last = sign;
            }
        }
        let clipped = steps.iter().map(|s| s.reading.clipped).fold(0.0, f64::max);
        (changes, reversals, clipped)
    }

    /// The last frame whose E_cmd changed.
    fn settled_at(steps: &[Step]) -> usize {
        (1..steps.len())
            .rev()
            .find(|&n| steps[n].goal != steps[n - 1].goal)
            .unwrap_or(0)
    }

    /// 90 s at 30 fps; G5 looks at the last 30 s.
    const FRAMES: usize = 2700;
    const LAST: usize = 900;

    #[test]
    fn the_probe_alone_hunts_and_the_hold_stops_it() {
        let ev = EvComp::DEFAULT.get();
        let mut ae = ae_at(ev);
        let white = ae.white;
        let t = target(white, ev);
        let scene = |_| Room::lit(1.0);
        let old = take(white, FRAMES, 0.5, scene, without_hold(white, ev));
        let new = take(white, FRAMES, 0.5, scene, |frame, reading, commanded| {
            let goal = ae.decide(frame, reading, commanded);
            (goal, ae.midtone_lift())
        });
        let (changes, reversals, clipped) = hunting(&old[FRAMES - LAST..]);
        eprintln!("without the hold, last {LAST} frames: {changes} changes, {reversals} reversals, clipped up to {clipped}");
        // The limit cycle: the probe down, the p99 placement up, again and
        // again on a steady scene, the window clipping on each climb.
        assert!(changes >= 100 && reversals >= 40, "{changes} {reversals}");
        assert!(clipped > CLIP_SHARE, "{clipped}");
        let (changes, reversals, clipped) = hunting(&new[FRAMES - LAST..]);
        let settled = settled_at(&new);
        let (clips, lowered, released) = ae.hold().counts();
        eprintln!(
            "with the hold, last {LAST} frames: {changes} changes, {reversals} reversals, clipped up to {clipped}; settled at frame {settled}; hold {:?}, {clips} clipped frames, {lowered} set or lowered, {released} released",
            ae.hold().level()
        );
        assert_eq!((changes, reversals), (0, 0));
        assert!(clipped <= CLIP_SHARE, "{clipped}");
        assert!(settled < 300, "{settled}");
        assert!(lowered >= 1 && released == 0, "{:?}", ae.hold());
        // Every frame counted once; the hold gives the wanted exposure of
        // the settled frames.
        let bounds = ae.bounds();
        eprintln!("with the hold, bounds {:?}", bounds);
        assert_eq!(bounds.frames.iter().sum::<u32>(), FRAMES as u32);
        assert!(bounds.frames[3] as usize >= FRAMES - 300, "{bounds:?}");
        let (least, most) = bounds.clipped.unwrap_or((1.0, 0.0));
        assert!(least == 0.0 && most > CLIP_SHARE, "{bounds:?}");
        // The highlights stay held: the frame sits under the edge, the
        // window does not clip, and the tone curve lifts the mid-tones
        // back onto the +0.75 EV target (within the predictor's
        // dead-band, where it stops, as without the hold).
        for s in &new[FRAMES - LAST..] {
            assert!(s.e * Room::lit(1.0).light < EDGE, "{s:?}");
            let shown = s.reading.mean * s.lift;
            assert!((shown / t).log2().abs() < DEAD_BAND_EV, "{s:?} {shown} {t}");
        }
    }

    #[test]
    fn at_zero_ev_the_hold_changes_nothing() {
        type Scene = fn(usize) -> Room;
        let scenes: [(&str, Scene); 3] = [
            ("steady", |_| Room::lit(1.0)),
            // N3: the light ×4 (the window clips at once, at the
            // exposure of the frame before), then back.
            ("light x4 and back", |n| {
                Room::lit(if (600..1500).contains(&n) { 4.0 } else { 1.0 })
            }),
            ("dark start", |n| {
                Room::lit(if n < 300 { 0.125 } else { 1.0 })
            }),
        ];
        for (name, scene) in scenes {
            for start in [0.2, 0.8, 3.0] {
                let mut ae = ae_at(0.0);
                let white = ae.white;
                let old = take(white, FRAMES, start, scene, without_hold(white, 0.0));
                let new = take(white, FRAMES, start, scene, |frame, reading, commanded| {
                    let goal = ae.decide(frame, reading, commanded);
                    (goal, ae.midtone_lift())
                });
                assert_eq!(old, new, "{name} from {start}");
                assert_eq!(ae.hold().level(), None, "{name} from {start}");
                assert_eq!(ae.hold().counts().1, 0, "{name} from {start}");
                assert_eq!(ae.bounds().frames[3], 0, "{name} from {start}");
            }
        }
    }

    #[test]
    fn the_hold_follows_the_light_and_goes_with_the_scene() {
        let ev = EvComp::DEFAULT.get();
        let mut ae = ae_at(ev);
        let white = ae.white;
        let t = target(white, ev);
        // Settled under the hold at 900; the light 0.38 EV up (the hold
        // stays: a level of the mid-tones, the window clips at the same
        // one); at 1500 a whole stop down from there (the scene's key
        // moves 1 EV: the hold goes, the climb finds the window again).
        let light = |n: usize| match n {
            0..900 => 1.0,
            900..1500 => 1.3,
            _ => 0.65,
        };
        let steps = take(
            white,
            FRAMES,
            0.5,
            |n| Room::lit(light(n)),
            |frame, reading, commanded| {
                let goal = ae.decide(frame, reading, commanded);
                (goal, ae.midtone_lift())
            },
        );
        let (clips, lowered, released) = ae.hold().counts();
        eprintln!("the light up then down: hold {:?}, {clips} clipped frames, {lowered} set or lowered, {released} released", ae.hold().level());
        assert_eq!(released, 1, "{:?}", ae.hold());
        let brighter = &steps[900..1500];
        let (changes, reversals, _) = hunting(brighter);
        eprintln!("light 0.38 EV up under the hold: {changes} changes, {reversals} reversals");
        assert!(reversals <= 1, "{changes} {reversals}");
        let (changes, reversals, _) = hunting(&steps[1500..2100]);
        eprintln!("light 1 EV down, the hold goes and comes back: {changes} changes, {reversals} reversals, settled at frame {}", settled_at(&steps));
        for part in [&steps[1200..1500], &steps[FRAMES - LAST..]] {
            let (changes, _, clipped) = hunting(part);
            assert_eq!(changes, 0);
            assert!(clipped <= CLIP_SHARE, "{clipped}");
            for s in part {
                let shown = s.reading.mean * s.lift;
                assert!((shown / t).log2().abs() < DEAD_BAND_EV, "{s:?} {shown} {t}");
            }
        }
        assert!(ae.hold().level().is_some());

        // The window goes and the room darkens 0.74 EV: the hold goes, and
        // the exposure climbs to the mid-tones' wish under p99.
        let mut ae = ae_at(ev);
        let steps = take(
            white,
            FRAMES,
            0.5,
            |n| {
                if n < 900 {
                    Room::lit(1.0)
                } else {
                    Room {
                        light: 0.6,
                        share: 0.0,
                    }
                }
            },
            |frame, reading, commanded| {
                let goal = ae.decide(frame, reading, commanded);
                (goal, ae.midtone_lift())
            },
        );
        assert_eq!(ae.hold().level(), None);
        assert_eq!(ae.hold().counts().2, 1);
        let end = &steps[FRAMES - 1];
        let wish = (target(white, ev) / (MID_GREY * white) * PLAIN).min(ROOM) / 0.6;
        assert!(
            (end.e / wish).log2().abs() < STOP_EV + 0.01,
            "{end:?} {wish}"
        );
    }

    /// The settle the real G5 take f1 counted: on a scene that
    /// clips on every frame, the loop sits on the guard's floor, and a
    /// move of the scene by `ev` is one approach of the predictor. Returns
    /// the writes, whether they all went one way, and where it ends, EV
    /// from the wish.
    fn settle(ev: f64) -> (usize, bool, f64) {
        let mut ae = ae_at(EvComp::DEFAULT.get());
        let white = ae.white;
        // A wall that always clips: p99 at white, 2 % of the quads.
        let read = |light: f64, e: f64| Reading {
            mean: MID_GREY * white * light * e,
            p99: white,
            clipped: 0.02,
        };
        let mut commanded = 0.5;
        for _ in 0..100 {
            commanded = ae.decide(commanded, &read(1.0, commanded), commanded);
        }
        let wish = 0.5 * (-ev).exp2();
        let (mut writes, mut one_way, mut was) = (0, true, commanded);
        for _ in 0..40 {
            let next = ae.decide(commanded, &read(ev.exp2(), commanded), commanded);
            if next != commanded {
                writes += 1;
                one_way &= (next - commanded) * (was - commanded) <= 0.0;
                was = commanded;
            }
            commanded = next;
        }
        (writes, one_way, (wish / commanded).log2())
    }

    #[test]
    fn a_small_move_of_a_clipping_scene_settles_in_a_few_writes_one_way() {
        // f1 at 1080: four writes of +0.030, +0.021, +0.015 and +0.019 EV
        // on consecutive frames (gain 1212 to 1286 milli), then none for
        // the last 12 s; 0 reversals. The predictor's near approach (α
        // 0.35 from |e| > 0.08 EV on 2 frames, until |e| < 0.03 EV) makes
        // 3 to 5 writes of a move of 0.085 to 0.2 EV, all one way, without
        // overshoot: the loop settles, and the hold has nothing to do on
        // the guard's floor.
        for (ev, most) in [(0.085, 3), (0.1, 3), (0.2, 5), (-0.085, 3), (-0.2, 5)] {
            let (writes, one_way, left) = settle(ev);
            eprintln!(
                "the scene {ev:+} EV: {writes} writes, one way {one_way}, {left:+.4} EV left"
            );
            assert!(writes >= 3 && writes <= most, "{ev}: {writes}");
            assert!(one_way, "{ev}");
            assert!(left.abs() < STOP_EV && left * ev <= 0.0, "{ev}: {left}");
        }
    }

    #[test]
    fn a_stream_starts_at_the_top_step_or_warm() {
        let sensor = crate::shipped_ov08x40();
        let mode = &sensor.modes()[0];
        let cold = Ae::new(&sensor, mode, None, None).unwrap_or_else(|e| panic!("{e}"));
        let start = |r: Request| (r.frame_length, r.exposure, r.analogue_gain);
        assert_eq!(start(cold.initial_request()), (2500, 2143, 128));
        let warm = WarmStart {
            exposure: Positive::new(4286.0 * 2.0).unwrap_or_else(|e| panic!("{e}")),
            long: true,
        };
        let ae = Ae::new(&sensor, mode, None, Some(warm)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(start(ae.initial_request()), (4760, 4286, 256));
        assert_eq!(ae.warm_start(), Some(warm));
        // The start plan's controls carry its digital gain; controls no
        // plan has carry 1.
        let lines =
            |n| hyprnux_camera_stack_sensor::units::Lines::new(n).unwrap_or_else(|e| panic!("{e}"));
        let initial = ae.initial_request();
        let had = ControlState {
            frame_length: lines(initial.frame_length),
            exposure: lines(initial.exposure),
            analogue_gain: hyprnux_camera_stack_sensor::units::GainCode::new(initial.analogue_gain)
                .unwrap_or_else(|e| panic!("{e}")),
            digital_gain: sensor.digital_gain().driver_default(),
        };
        assert_eq!(ae.digital_for(had), ae.digital_gain());
        let other = ControlState {
            exposure: lines(initial.exposure - 1),
            ..had
        };
        assert_eq!(ae.digital_for(other), 1.0);
        let outside = Rect::new(0, 0, 64, 64).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            Ae::new(&sensor, mode, Some(outside), None).err(),
            Some(AeError::Shown(outside))
        );
    }
}
