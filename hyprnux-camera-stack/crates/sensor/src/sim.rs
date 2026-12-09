//! A simulated sensor behind [`SensorIo`]: no camera, no time of its own,
//! deterministic for a seed.
//!
//! - Timing: frame k + 1 starts its frame length × the true line time after
//!   frame k; frame_sync and buffer timestamps carry a seeded jitter; a
//!   frame's buffer and statistics come after its readout (active height ×
//!   line time) plus a statistics latency; listed frames drop silently (no
//!   buffer; frame_sync still fires).
//! - Controls: a call writes its controls one after another over its
//!   duration, with no group hold. A control written before the sensor's
//!   latch point (a fraction of the frame, the simulator's truth, later
//!   than the scheduler's D) lands on the frame in progress + its delay from
//!   the sensor file, else one frame later. A share of calls can last +25
//!   to +34 ms (late and split writes), a share of windows can see their
//!   batch ready after D.
//! - Driver: its exposure maximum follows the frame length it holds (fix B:
//!   2496 at 2500 lines) or is fixed (4992 on an unpatched kernel); a write
//!   above it is clamped and counted.
//! - Saturation ([`SimConfig::saturating`], off by default): the sensor
//!   integrates at most the frame length minus the margin, whatever the
//!   exposure register holds, the dead zone. Off, the signal follows
//!   the register as it always did.
//! - Scene: a luminance per frame (steps, ramps), a fixed zone texture, an
//!   optional bright object crossing the frame, an optional 100 or 120 Hz
//!   flicker integrated per row over the rolling-shutter exposure; the
//!   light's colour, fixed or on a camera white locus (steps and ramps in
//!   mired), and optionally a share of coloured zones.
//! - Statistics, in [`FrameStats`] units: zone sums with the sensor file's
//!   noise model, a histogram from each zone's spread of values, clip
//!   counts, the row profile. The response is linear in exposure × gain;
//!   values clip at white.
//!
//! [`SimSensor::truth`] tells the tests what really happened. After
//! [`SimSensor::new`] the simulator allocates nothing.

use thiserror::Error;

use crate::calib::{Locus, Mired};
use crate::description::{DigitalGain, Mode, SensorDescription};
use crate::io::{SensorEvent, SensorIo};
use crate::ledger::{CallSpan, Control, ControlBatch, ControlState, ControlWrite, CONTROLS};
use crate::stats::{FrameStats, ShapeError, Zone, B, GB, GR, HISTOGRAM_BINS, MAX_ROW_PAIRS, R};
use crate::units::{Fraction, Lines, Positive, RangeError, Rect, Timestamp};

/// A seeded generator (SplitMix64).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitMix64(u64);

impl SplitMix64 {
    pub const fn new(seed: u64) -> SplitMix64 {
        SplitMix64(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform in [lo, hi].
    pub fn range(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.next_u64() % (hi.max(lo) - lo + 1)
    }

    /// Standard normal (Box-Muller).
    pub fn gauss(&mut self) -> f64 {
        let u1 = 1.0 - self.unit();
        let u2 = self.unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    fn chance(&mut self, share: Option<Fraction>) -> bool {
        share.is_some_and(|s| self.unit() < s.get())
    }
}

/// What the simulator refuses.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum SimError {
    #[error("a control call is still running")]
    Busy,
    #[error("simulator setup: {0}")]
    Setup(&'static str),
    #[error(transparent)]
    Shape(#[from] ShapeError),
    #[error(transparent)]
    Range(#[from] RangeError),
}

/// The light's flicker: twice the mains frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlickerHz {
    /// 50 Hz mains.
    Hz100,
    /// 60 Hz mains.
    Hz120,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Change {
    Step { at: u64, log2: f64 },
    Ramp { from: u64, frames: u64, ev: f64 },
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum WhiteChange {
    Step { at: u64, mired: f64 },
    Ramp { from: u64, frames: u64, to: f64 },
}

/// The light's colour on a camera white locus.
#[derive(Debug, Clone, PartialEq)]
struct Lighting {
    locus: Locus,
    mired: f64,
    changes: Vec<WhiteChange>,
}

/// The light over the frames.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    level: f64,
    changes: Vec<Change>,
    flicker: Option<(FlickerHz, Fraction)>,
    moving: bool,
    lighting: Option<Lighting>,
    colourful: Option<Fraction>,
}

impl Scene {
    /// A steady scene: `level` DN (10-bit, above black) per exposure line
    /// at unity gain on a zone of mean reflectance, green channel.
    pub fn new(level: Positive) -> Scene {
        Scene {
            level: level.get(),
            changes: Vec::new(),
            flicker: None,
            moving: false,
            lighting: None,
            colourful: None,
        }
    }

    /// The light times `factor` from frame `at` on.
    pub fn step(mut self, at: u64, factor: Positive) -> Scene {
        self.changes.push(Change::Step {
            at,
            log2: factor.get().log2(),
        });
        self
    }

    /// The light changing by `ev` stops per frame over `frames` frames from
    /// frame `from` (|ev| ≤ 1).
    pub fn ramp(mut self, from: u64, frames: u64, ev: f64) -> Result<Scene, SimError> {
        if !ev.is_finite() || ev.abs() > 1.0 {
            return Err(SimError::Setup("a ramp moves at most 1 EV per frame"));
        }
        self.changes.push(Change::Ramp { from, frames, ev });
        Ok(self)
    }

    /// A light flickering at `hz` with `depth` (0.05 for 5 %).
    pub fn flicker(mut self, hz: FlickerHz, depth: Fraction) -> Scene {
        self.flicker = Some((hz, depth));
        self
    }

    /// A bright object (4× the light) crossing the frame, one zone column
    /// every 4 frames.
    pub fn moving(mut self) -> Scene {
        self.moving = true;
        self
    }

    /// The light's colour: the camera's white on `locus` at `mired`.
    /// Without it, the default scene's colour (gray-world gains R 1.6738,
    /// B 1.7645).
    pub fn lit(mut self, locus: Locus, mired: Mired) -> Scene {
        self.lighting = Some(Lighting {
            locus,
            mired: mired.get(),
            changes: Vec::new(),
        });
        self
    }

    /// The light's colour at `mired` from frame `at` on (after
    /// [`Scene::lit`], in frame order).
    pub fn white_step(mut self, at: u64, mired: Mired) -> Result<Scene, SimError> {
        self.lit_changes()?.push(WhiteChange::Step {
            at,
            mired: mired.get(),
        });
        Ok(self)
    }

    /// The light's colour moving linearly in mired to `to` over `frames`
    /// frames from frame `from` (after [`Scene::lit`], in frame order).
    pub fn white_ramp(mut self, from: u64, frames: u64, to: Mired) -> Result<Scene, SimError> {
        self.lit_changes()?.push(WhiteChange::Ramp {
            from,
            frames: frames.max(1),
            to: to.get(),
        });
        Ok(self)
    }

    fn lit_changes(&mut self) -> Result<&mut Vec<WhiteChange>, SimError> {
        match &mut self.lighting {
            Some(l) => Ok(&mut l.changes),
            None => Err(SimError::Setup("a white change needs a locus (Scene::lit)")),
        }
    }

    /// A share of the zones get a seeded colour: log-chroma offsets of R/G
    /// and B/G uniform in ±0.7.
    pub fn colourful(mut self, share: Fraction) -> Scene {
        self.colourful = Some(share);
        self
    }

    /// The light's colour temperature on frame `k`, when on a locus.
    pub fn mired_at(&self, k: u64) -> Option<f64> {
        let l = self.lighting.as_ref()?;
        let mut m = l.mired;
        for c in &l.changes {
            match *c {
                WhiteChange::Step { at, mired } if k >= at => m = mired,
                WhiteChange::Ramp { from, frames, to } if k > from => {
                    m += (to - m) * (k - from).min(frames) as f64 / frames as f64;
                }
                _ => {}
            }
        }
        Some(m)
    }

    /// A grey's R, Gr, Gb, B on frame `k`, relative to green: the
    /// white-balance gains that make it grey are the inverses.
    pub fn white_at(&self, k: u64) -> [f64; 4] {
        match (&self.lighting, self.mired_at(k)) {
            (Some(l), Some(m)) => {
                let w = l.locus.log_white(m, 0.0);
                [w[0].exp(), 1.0, 1.0, w[1].exp()]
            }
            _ => COLOUR,
        }
    }

    /// The light on frame `k`.
    pub fn level_at(&self, k: u64) -> f64 {
        let ev: f64 = self
            .changes
            .iter()
            .map(|c| match *c {
                Change::Step { at, log2 } if k >= at => log2,
                Change::Ramp { from, frames, ev } if k > from => ev * (k - from).min(frames) as f64,
                _ => 0.0,
            })
            .sum();
        self.level * ev.exp2()
    }
}

/// The driver's exposure maximum.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Driver {
    /// The frame length the driver holds minus the margin: 2496 at 2500
    /// lines (fix B).
    FollowsFrameLength,
    /// A fixed maximum: 4992 on an unpatched kernel.
    Fixed(Lines),
}

/// The simulator's settings. [`SimConfig::new`] gives the defaults.
#[derive(Debug, Clone, PartialEq)]
pub struct SimConfig {
    pub seed: u64,
    /// Frames before the stream ends.
    pub frames: u64,
    /// The sensor's true line time, in ps.
    pub line_time_ps: u64,
    /// Where in its frame the sensor latches a register (truth).
    pub latch: Fraction,
    /// Timestamp jitter, ± ns.
    pub jitter_ns: u64,
    /// Statistics ready this long after the readout.
    pub stats_latency_ns: u64,
    /// From a frame_sync to the batch being ready, ns.
    pub dispatch_ns: (u64, u64),
    /// Windows whose batch is ready 0.5 to 5 ms after D.
    pub late_dispatch: Option<Fraction>,
    /// A control call's duration, ns.
    pub call_ns: (u64, u64),
    /// Calls that last `late_call_ns` instead.
    pub late_calls: Option<Fraction>,
    pub late_call_ns: (u64, u64),
    /// Frames whose buffers drop silently, ascending.
    pub drops: Vec<u64>,
    /// Each frame's buffer is delivered right after the next start of
    /// frame, at its time (a capture loop that dequeues on the start-of-frame
    /// wake), instead of when it is ready. The random draws stay in the same
    /// order, so a seed gives the same scene either way.
    pub frame_after_next_sof: bool,
    pub driver: Driver,
    /// The sensor integrates at most frame length − margin: an exposure
    /// above it adds no signal (the dead zone). Off: the signal
    /// follows the exposure register.
    pub saturating: bool,
    /// The statistics window and its zones.
    pub window: Rect,
    pub zones: (u32, u32),
}

impl SimConfig {
    /// Defaults for `mode`: the file's line time, latch at 0.75, ±20 µs
    /// jitter, 2 ms statistics latency, 50-300 µs dispatch, 0.3-0.9 ms
    /// calls, late calls of 25-34 ms when enabled, no drops, the driver
    /// with fix B, no saturation, statistics over the active area in
    /// 16 × 12 zones.
    pub fn new(mode: &Mode, seed: u64) -> Result<SimConfig, SimError> {
        Ok(SimConfig {
            seed,
            frames: 3000,
            line_time_ps: mode.line_time().ps(),
            latch: Fraction::new(0.75)?,
            jitter_ns: 20_000,
            stats_latency_ns: 2_000_000,
            dispatch_ns: (50_000, 300_000),
            late_dispatch: None,
            call_ns: (300_000, 900_000),
            late_calls: None,
            late_call_ns: (25_000_000, 34_000_000),
            drops: Vec::new(),
            frame_after_next_sof: false,
            driver: Driver::FollowsFrameLength,
            saturating: false,
            window: mode.active_area(),
            zones: (16, 12),
        })
    }
}

/// What the simulator did, for the tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimCounters {
    pub frames: u64,
    pub dropped: u64,
    /// Frames whose exposure was above frame length − margin.
    pub dead_zone_frames: u64,
    /// Exposure writes the driver clamped.
    pub driver_clamps: u64,
    pub calls: u64,
    /// Calls with a control landing later than issue frame + its delay.
    pub slipped_calls: u64,
}

/// One call as it really landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallTruth {
    /// The frame in progress when the call started.
    pub issue: u64,
    /// The frame each written control landed on.
    pub landed: [Option<u64>; CONTROLS],
    pub slipped: bool,
}

/// What really happened.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SimTruth {
    pub counters: SimCounters,
    /// The last delivered frame and the controls really in effect on it.
    pub last_frame: Option<(u64, ControlState)>,
    pub last_call: Option<CallTruth>,
}

const LANDINGS: usize = 8;
const COLOUR: [f64; 4] = [1.0 / 1.6738, 1.0, 1.0, 1.0 / 1.7645];
const WHITE_DN: f64 = 1023.0;

#[derive(Debug, Clone, Copy)]
struct Call {
    issue: u64,
    start_ps: u64,
    end_ps: u64,
    writes: ControlBatch,
    next: usize,
    landed: [Option<u64>; CONTROLS],
}

/// The simulated sensor.
#[derive(Debug, Clone)]
pub struct SimSensor {
    config: SimConfig,
    scene: Scene,
    rng: SplitMix64,
    delays: [u64; CONTROLS],
    /// The digital gain codes: the signal scales by code / default.
    digital: DigitalGain,
    margin: u32,
    deadline: Fraction,
    readout_ps: u64,
    white: f64,
    noise: (f64, f64, f64),
    /// The next frame to start and when.
    next_frame: u64,
    next_sof_ps: u64,
    frame_start_ps: u64,
    period_ps: u64,
    controls: ControlState,
    /// Per control: (landing frame, write number, value).
    landings: [[Option<(u64, u64, u32)>; LANDINGS]; CONTROLS],
    writes: u64,
    driver_fl: u32,
    driver_e: u32,
    call: Option<Call>,
    buffer: Option<(u64, u64, ControlState)>,
    /// A ready frame waiting for the next start of frame: its index, its
    /// timestamp and controls, its statistics in `held_stats`.
    held: Option<(u64, Timestamp, ControlState)>,
    held_stats: FrameStats,
    /// The held frame goes out before anything else.
    release_held: bool,
    drop_cursor: usize,
    now_ps: u64,
    ended: bool,
    texture: [f64; crate::stats::MAX_ZONES],
    /// Per zone, the R/G and B/G factors of its colour.
    tint: [[f64; 2]; crate::stats::MAX_ZONES],
    row_flicker: [f64; MAX_ROW_PAIRS as usize],
    truth: SimTruth,
}

impl SimSensor {
    /// A stream of `mode` starting with `initial` in effect (as written
    /// before STREAMON).
    pub fn new(
        sensor: &SensorDescription,
        mode: &Mode,
        config: SimConfig,
        scene: Scene,
        initial: ControlState,
    ) -> Result<SimSensor, SimError> {
        let shape = FrameStats::new(config.window, config.zones.0, config.zones.1)?;
        // `shape` becomes the held frame's statistics.
        if !mode.active_area().contains(config.window) {
            return Err(SimError::Setup("the window leaves the active area"));
        }
        if config.drops.windows(2).any(|w| w[0] >= w[1]) {
            return Err(SimError::Setup("drops must ascend"));
        }
        let readout_ps = config.line_time_ps * u64::from(mode.size().h());
        let shortest = config.line_time_ps * u64::from(mode.frame_length().min().get());
        if readout_ps + config.stats_latency_ns * 1000 >= shortest {
            return Err(SimError::Setup(
                "statistics must be ready before the next frame",
            ));
        }
        let n = sensor.noise();
        let mut rng = SplitMix64::new(config.seed);
        let mut texture = [1.0; crate::stats::MAX_ZONES];
        for t in texture.iter_mut().take(shape.zones().len()) {
            *t = 0.5 + rng.unit();
        }
        let mut tint = [[1.0; 2]; crate::stats::MAX_ZONES];
        if let Some(share) = scene.colourful {
            for t in tint.iter_mut().take(shape.zones().len()) {
                if rng.unit() < share.get() {
                    *t = [
                        (1.4 * rng.unit() - 0.7).exp(),
                        (1.4 * rng.unit() - 0.7).exp(),
                    ];
                }
            }
        }
        let black = sensor.black_level().levels()[1];
        Ok(SimSensor {
            delays: Control::ALL.map(|c| c.delay(sensor.delays())),
            digital: *sensor.digital_gain(),
            margin: mode.exposure().margin().get(),
            deadline: sensor.latch().deadline_fraction(),
            readout_ps,
            white: WHITE_DN - f64::from(black),
            noise: (
                n.k_dn_per_e(),
                n.read_dn2(),
                f64::from(n.analogue_code().get()),
            ),
            next_frame: 0,
            next_sof_ps: 1_000_000_000,
            frame_start_ps: 0,
            period_ps: 0,
            controls: initial,
            landings: [[None; LANDINGS]; CONTROLS],
            writes: 0,
            driver_fl: initial.frame_length.get(),
            driver_e: initial.exposure.get(),
            call: None,
            buffer: None,
            held: None,
            held_stats: shape,
            release_held: false,
            drop_cursor: 0,
            now_ps: 0,
            ended: false,
            texture,
            tint,
            row_flicker: [1.0; MAX_ROW_PAIRS as usize],
            truth: SimTruth::default(),
            rng,
            scene,
            config,
        })
    }

    /// Empty statistics of the configured shape, to pass to `next_event`.
    pub fn new_stats(&self) -> Result<FrameStats, SimError> {
        Ok(FrameStats::new(
            self.config.window,
            self.config.zones.0,
            self.config.zones.1,
        )?)
    }

    pub const fn truth(&self) -> &SimTruth {
        &self.truth
    }

    /// When the next [`SensorIo::next_event`] happens, exactly: a held frame
    /// goes out now; else the earliest of the next start of frame (or the
    /// end), a buffer delivered when ready, and the running call's end. A
    /// fake kernel merges its own happenings with the simulator's by it.
    pub fn next_event_at(&self) -> Timestamp {
        if self.release_held || (self.ended && self.held.is_some()) || self.ended {
            return Timestamp::from_ns(self.now_ps / 1000);
        }
        let mut at = self.next_sof_ps;
        if let Some((_, ready, _)) = self.buffer {
            if !self.config.frame_after_next_sof {
                at = at.min(ready);
            }
        }
        if let Some(c) = &self.call {
            at = at.min(c.end_ps);
        }
        Timestamp::from_ns(at / 1000)
    }

    /// The exposure maximum the driver reports now (QUERY_EXT_CTRL): its
    /// fixed maximum, or the frame length it holds minus the margin.
    pub fn driver_exposure_max(&self) -> u32 {
        match self.config.driver {
            Driver::FollowsFrameLength => self.driver_fl.saturating_sub(self.margin),
            Driver::Fixed(max) => max.get(),
        }
    }

    /// Moves the simulator's clock to `t` (a loop that is busy until then),
    /// never back and never past [`SimSensor::next_event_at`]: the next
    /// [`SensorIo::submit`] starts its call there.
    pub fn advance_to(&mut self, t: Timestamp) {
        let limit = self.next_event_at().ns() * 1000;
        self.now_ps = self.now_ps.max((t.ns() * 1000).min(limit));
    }

    fn jittered(&mut self, ps: u64) -> Timestamp {
        let j = self.config.jitter_ns;
        let offset = self.rng.range(0, 2 * j);
        Timestamp::from_ns((ps / 1000 + offset).saturating_sub(j))
    }

    /// The next internal happening: (time, 0 = frame start, 1 = buffer,
    /// 2 = control written, 3 = call end).
    fn next_happening(&self) -> (u64, u8) {
        let mut next = (self.next_sof_ps, 0);
        if let Some((_, ready, _)) = self.buffer {
            next = next.min((ready, 1));
        }
        if let Some(c) = &self.call {
            let n = c.writes.len() as u64;
            let at = if (c.next as u64) < n {
                (
                    c.start_ps + (c.end_ps - c.start_ps) * (c.next as u64 + 1) / n,
                    2,
                )
            } else {
                (c.end_ps, 3)
            };
            next = next.min(at);
        }
        next
    }

    fn start_frame(&mut self) -> SensorEvent {
        let k = self.next_frame;
        if k >= self.config.frames {
            self.ended = true;
            return SensorEvent::End;
        }
        self.frame_start_ps = self.next_sof_ps;
        for (c, slots) in self.landings.iter_mut().enumerate() {
            // The newest write landed by frame k wins (writes land in order).
            let mut newest: Option<(u64, u64, u32)> = None;
            for slot in slots.iter_mut() {
                if let Some(landing) = *slot {
                    if landing.0 <= k {
                        newest = newest.max(Some(landing));
                        *slot = None;
                    }
                }
            }
            if let Some((_, _, value)) = newest {
                self.controls = self.controls.with_raw(Control::ALL[c], value);
            }
        }
        let fl = self.controls.frame_length.get();
        if self.controls.exposure.get() + self.margin > fl {
            self.truth.counters.dead_zone_frames += 1;
        }
        self.period_ps = self.config.line_time_ps * u64::from(fl);
        self.next_sof_ps = self.frame_start_ps + self.period_ps;
        self.next_frame = k + 1;
        self.truth.counters.frames += 1;

        let dropped = self.config.drops.get(self.drop_cursor) == Some(&k);
        if dropped {
            self.drop_cursor += 1;
            self.truth.counters.dropped += 1;
        } else {
            let ready = self.frame_start_ps + self.readout_ps + self.config.stats_latency_ns * 1000;
            self.buffer = Some((k, ready, self.controls));
        }
        let dispatch = if self.rng.chance(self.config.late_dispatch) {
            let d = self.deadline.of_ns(self.period_ps / 1000);
            d + self.rng.range(500_000, 5_000_000)
        } else {
            self.rng
                .range(self.config.dispatch_ns.0, self.config.dispatch_ns.1)
        };
        self.now_ps = self.frame_start_ps + dispatch * 1000;
        SensorEvent::StartOfFrame(self.jittered(self.frame_start_ps))
    }

    /// Schedules control `c` = `value` written at `at_ps` on the frame in
    /// progress; returns the frame it lands on.
    fn latch(&mut self, c: Control, value: u32, at_ps: u64) -> u64 {
        let in_progress = self.next_frame - 1;
        let latch_ps = self.frame_start_ps + self.config.latch.of_ns(self.period_ps / 1000) * 1000;
        let base = if at_ps <= latch_ps {
            in_progress
        } else {
            in_progress + 1
        };
        let lands = base + self.delays[c.index()];
        let slots = &mut self.landings[c.index()];
        let free = slots
            .iter()
            .position(Option::is_none)
            .unwrap_or(LANDINGS - 1);
        slots[free] = Some((lands, self.writes, value));
        self.writes += 1;
        lands
    }

    fn write_control(&mut self, w: ControlWrite, at_ps: u64) -> u64 {
        match w {
            ControlWrite::FrameLength(v) => {
                self.driver_fl = v.get();
                let top = self.driver_fl.saturating_sub(self.margin);
                if self.config.driver == Driver::FollowsFrameLength && self.driver_e > top {
                    self.truth.counters.driver_clamps += 1;
                    self.driver_e = top;
                    self.latch(Control::Exposure, top, at_ps);
                }
                self.latch(Control::FrameLength, v.get(), at_ps)
            }
            ControlWrite::Exposure(v) => {
                let top = match self.config.driver {
                    Driver::FollowsFrameLength => self.driver_fl.saturating_sub(self.margin),
                    Driver::Fixed(max) => max.get(),
                };
                let mut value = v.get();
                if value > top {
                    self.truth.counters.driver_clamps += 1;
                    value = top;
                }
                self.driver_e = value;
                self.latch(Control::Exposure, value, at_ps)
            }
            ControlWrite::AnalogueGain(g) => self.latch(Control::AnalogueGain, g.get(), at_ps),
            ControlWrite::DigitalGain(g) => self.latch(Control::DigitalGain, g.get(), at_ps),
        }
    }

    /// The statistics of frame `k` taken with `controls`.
    fn fill_stats(&mut self, k: u64, sof_ps: u64, controls: ControlState, stats: &mut FrameStats) {
        stats.clear();
        let window = stats.window();
        let (zx, zy) = (stats.zones_x(), stats.zones_y());
        let (qx, qy) = (window.w() / 2, window.h() / 2);
        // What the sensor integrates: the register, or at most the frame
        // length minus the margin when it saturates.
        let register = controls.exposure.get();
        let exposure = f64::from(if self.config.saturating {
            register.min(controls.frame_length.get().saturating_sub(self.margin))
        } else {
            register
        });
        let gain = f64::from(controls.analogue_gain.get());
        // The digital gain scales signal and noise alike (1 at the
        // driver's default, exactly).
        let digital = self.digital.ratio(controls.digital_gain);
        let level = self.scene.level_at(k) * exposure * gain / 128.0 * digital;
        let line_s = self.config.line_time_ps as f64 * 1e-12;
        let (k_dn, read_dn2, at_code) = self.noise;
        let k_g = k_dn * gain / at_code * digital;
        let read_g = read_dn2 * (gain / at_code * digital).powi(2);
        let white = self.white;
        let colour = self.scene.white_at(k);

        // The flicker each quad row sees over its exposure.
        for r in 0..qy as usize {
            self.row_flicker[r] = match self.scene.flicker {
                None => 1.0,
                Some((hz, depth)) => {
                    let w = std::f64::consts::TAU
                        * match hz {
                            FlickerHz::Hz100 => 100.0,
                            FlickerHz::Hz120 => 120.0,
                        };
                    let row = f64::from(window.y()) + 2.0 * r as f64;
                    let end = sof_ps as f64 * 1e-12 + row * line_s;
                    let start = end - exposure * line_s;
                    let mean = ((w * end).sin() - (w * start).sin()) / (w * (end - start));
                    1.0 + depth.get() * mean
                }
            };
        }

        let moving_col = (k / 4) % u64::from(zx);
        for z in 0..(zx * zy) as usize {
            let (cx, cy) = (z as u32 % zx, z as u32 / zx);
            let (x0, x1) = FrameStats::zone_span(qx, zx, cx);
            let (y0, y1) = FrameStats::zone_span(qy, zy, cy);
            let flicker = self.row_flicker[y0 as usize..y1 as usize]
                .iter()
                .sum::<f64>()
                / f64::from(y1 - y0);
            let bright = self.scene.moving
                && u64::from(cx) == moving_col
                && (cy == zy / 2 || cy + 1 == zy / 2);
            let light = level * self.texture[z] * if bright { 4.0 } else { 1.0 };
            let all = (x1 - x0) * (y1 - y0);
            // Zones take every second pair of quad rows.
            let n = ((x1 - x0) * (y1 - y0)).div_ceil(2).max(1);
            let mut zone = Zone {
                valid: n,
                ..Zone::default()
            };
            let mut top = 0.0f64;
            let tint = self.tint[z];
            let factor = |ch: usize| {
                colour[ch]
                    * match ch {
                        R => tint[0],
                        B => tint[1],
                        _ => 1.0,
                    }
            };
            for ch in [R, GR, GB, B] {
                let mean = light * factor(ch) * flicker;
                let (clipped_mean, clipped_share) = clip_uniform(mean, white);
                let var = k_g * clipped_mean + read_g;
                let sum =
                    clipped_mean * f64::from(n) + self.rng.gauss() * (var * f64::from(n)).sqrt();
                zone.sums[ch] = (sum * 16.0).round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
                let clipped = (clipped_share * f64::from(n)).round() as u32;
                zone.clipped = zone.clipped.max(clipped);
                stats.clipped[ch] += (clipped_share * f64::from(all)).round() as u32;
                top = top.max((1.5 * mean).min(white));
            }
            zone.max = (top * 16.0) as u32;
            stats.zones[z] = zone;
            let v = light
                * flicker
                * [R, GR, GB, B]
                    .map(factor)
                    .iter()
                    .fold(0.0, |a: f64, &b| a.max(b));
            spread_histogram(&mut stats.histogram, v, white, n);
            // Rows: ΣGr + ΣGb across this zone's columns.
            for r in y0..y1 {
                let g = light * colour[GR] * self.row_flicker[r as usize];
                let (g, _) = clip_uniform(g, white);
                let samples = f64::from(2 * (x1 - x0));
                let var = k_g * g + read_g;
                let row = g * samples + self.rng.gauss() * (var * samples).sqrt();
                let row = (row * 16.0).round() as i64;
                let slot = &mut stats.rows[r as usize];
                *slot =
                    (i64::from(*slot) + row).clamp(i64::from(i32::MIN), i64::from(i32::MAX)) as i32;
            }
        }
        stats.quads = qx * qy;
        stats.valid_quads = qx * qy;
    }
}

/// The mean and the clipped share of values spread uniformly over
/// [0.5·m, 1.5·m] and clipped at `white`.
fn clip_uniform(m: f64, white: f64) -> (f64, f64) {
    let (a, b) = (0.5 * m, 1.5 * m);
    if b <= white || m <= 0.0 {
        (m.max(0.0), 0.0)
    } else if a >= white {
        (white, 1.0)
    } else {
        let mean = ((white - a) * (white + a) / 2.0 + (b - white) * white) / (b - a);
        (mean, (b - white) / (b - a))
    }
}

/// Adds `n` quads spread uniformly over [0.5·v, 1.5·v] DN (clipped at
/// `white`) to 4-DN bins, keeping the total exact.
fn spread_histogram(histogram: &mut [u32; HISTOGRAM_BINS], v: f64, white: f64, n: u32) {
    let (a, b) = (0.5 * v, 1.5 * v);
    let below = |x: f64| -> u32 {
        let share = if b <= a {
            f64::from(u8::from(x > a))
        } else {
            ((x - a) / (b - a)).clamp(0.0, 1.0)
        };
        (share * f64::from(n)).round() as u32
    };
    let last = HISTOGRAM_BINS - 1;
    let top_bin = ((white / 4.0) as usize).min(last);
    let mut counted = 0;
    for (bin, slot) in histogram.iter_mut().enumerate().take(top_bin) {
        let upto = below(4.0 * (bin as f64 + 1.0));
        *slot += upto - counted;
        counted = upto;
    }
    histogram[top_bin] += n - counted;
}

impl SensorIo for SimSensor {
    type Error = SimError;

    fn next_event(&mut self, stats: &mut FrameStats) -> Result<SensorEvent, SimError> {
        loop {
            if self.release_held || (self.ended && self.held.is_some()) {
                self.release_held = false;
                if let Some((k, ts, controls)) = self.held.take() {
                    // Delivered at the start of frame's time: `now` stays.
                    // A swap, not a copy: both buffers have the same shape.
                    std::mem::swap(stats, &mut self.held_stats);
                    self.truth.last_frame = Some((k, controls));
                    return Ok(SensorEvent::Frame(ts));
                }
            }
            if self.ended {
                return Ok(SensorEvent::End);
            }
            let (at, what) = self.next_happening();
            match what {
                0 => {
                    let event = self.start_frame();
                    if self.ended {
                        // The last frame goes out before the end.
                        continue;
                    }
                    self.release_held = self.held.is_some();
                    return Ok(event);
                }
                1 if self.config.frame_after_next_sof => {
                    let Some((k, _, controls)) = self.buffer.take() else {
                        continue;
                    };
                    let sof = self.frame_start_ps;
                    // Filled where it would be, then kept until released.
                    self.fill_stats(k, sof, controls, stats);
                    std::mem::swap(stats, &mut self.held_stats);
                    let ts = self.jittered(sof);
                    self.held = Some((k, ts, controls));
                }
                1 => {
                    let Some((k, _, controls)) = self.buffer.take() else {
                        continue;
                    };
                    let sof = self.frame_start_ps;
                    self.fill_stats(k, sof, controls, stats);
                    self.truth.last_frame = Some((k, controls));
                    self.now_ps = at;
                    return Ok(SensorEvent::Frame(self.jittered(sof)));
                }
                2 => {
                    let Some(mut c) = self.call else { continue };
                    if let Some(w) = c.writes.iter().nth(c.next) {
                        let lands = self.write_control(w, at);
                        c.landed[w.control().index()] = Some(lands);
                    }
                    c.next += 1;
                    self.call = Some(c);
                }
                _ => {
                    let Some(c) = self.call.take() else { continue };
                    let slipped = c.writes.iter().any(|w| {
                        let i = w.control().index();
                        c.landed[i] != Some(c.issue + self.delays[i])
                    });
                    self.truth.counters.slipped_calls += u64::from(slipped);
                    self.truth.last_call = Some(CallTruth {
                        issue: c.issue,
                        landed: c.landed,
                        slipped,
                    });
                    self.now_ps = at;
                    return Ok(SensorEvent::CallDone(CallSpan {
                        start: Timestamp::from_ns(c.start_ps / 1000),
                        end: Timestamp::from_ns(c.end_ps / 1000),
                    }));
                }
            }
        }
    }

    fn now(&self) -> Timestamp {
        Timestamp::from_ns(self.now_ps / 1000)
    }

    fn submit(&mut self, batch: ControlBatch) -> Result<(), SimError> {
        if self.call.is_some() {
            return Err(SimError::Busy);
        }
        let (lo, hi) = if self.rng.chance(self.config.late_calls) {
            self.config.late_call_ns
        } else {
            self.config.call_ns
        };
        let duration = self.rng.range(lo, hi).max(1);
        self.truth.counters.calls += 1;
        self.call = Some(Call {
            issue: self.next_frame - 1,
            start_ps: self.now_ps,
            end_ps: self.now_ps + duration * 1000,
            writes: batch,
            next: 0,
            landed: [None; CONTROLS],
        });
        Ok(())
    }
}
