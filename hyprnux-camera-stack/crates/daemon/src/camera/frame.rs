//! The per-frame path (service specification 2.5): one frame on the GPU at
//! a time, from the capture buffer to the relay's buffer.
//!
//! - **W1** (a captured frame): the input bound (L0a: the buffer's import;
//!   L1: the frame copied into the staging buffer, the capture buffer
//!   queued again at once), a free output slot bound, the parameters
//!   written, the submit; the completion's sync_file joins the event set.
//! - **W2** (the sync_file readable): the completion read, the frame
//!   finished (a corrupt frame runs again from the state), the capture
//!   buffer queued again (QBUF), the statistics read in place, FrameReady.
//! - **A live rebuild** ([`super::rebuild`]): a pass built while the stream
//!   runs waits beside the running one; at the first frame boundary (no
//!   frame on the GPU, the last one's statistics read) it takes over and
//!   the old pass is released ([`FramePath::swap_pending`]).
//! - **A lost device** (a submission or a completion that answers
//!   [`FrameError::DeviceLost`]): the frame on the GPU is lost, the frames
//!   waiting for it are dropped, every capture buffer and output slot goes
//!   back ([`FramePath::give_up`]); the path that runs on the device the
//!   stream reopens takes over its numbering ([`FramePath::carry`],
//!   [`FramePath::resume`]).
//!
//! A frame that comes while one is still on the GPU waits for that one's
//! completion, holding its capture buffer: one frame on the GPU at a time,
//! [`WAIT_DEPTH`] waiting at most, and never so many that the kernel keeps
//! fewer than [`KEEP_QUEUED`] capture buffers (past either, the oldest
//! waiting frame is dropped, an output skipped, its buffer queued again at
//! once). At W2 the oldest waiting frame goes to the GPU, so a GPU late for
//! a few frames catches up without losing one (the full image's
//! GPU time comes near the period, and the desktop's work or the power
//! limit lengthens a frame now and then); once a frame was dropped for
//! room since the last W2, or the GPU's mean frame time passes the period
//! (the queue would only add delay), the newest goes and the older ones
//! are dropped. Streams above 1080p take the capture buffers that queue
//! needs ([`capture_buffers`]). A frame that finds every output slot held
//! by the relay is an output skipped: its capture buffer goes back at
//! once; at W2 the frames waiting behind it go the same way, so none is
//! published after a frame captured later. Every dropped frame's
//! timestamp is kept until the frame after it lands
//! ([`FramePath::dropped_before`]).
//!
//! With `--check-exact`, the stream's first frame is kept (its input, its
//! S5 records, the output as the relay reads it) and judged against the
//! CPU reference once the stream is down ([`judge`], N14).

use std::collections::VecDeque;
use std::fmt;
use std::os::fd::AsFd;

use hyprnux_camera_stack_capture::kernel::{BufferBytes, Done, Interest, Kernel};
use hyprnux_camera_stack_capture::stream::{Outcome, Outcomes, Stream};
#[cfg(feature = "fault-injection")]
use hyprnux_camera_stack_gpu::ComputeDevice;
use hyprnux_camera_stack_gpu::{ImportedBuffer, InFlight, OwnedBytes};
use hyprnux_camera_stack_isp::abi::s5;
use hyprnux_camera_stack_isp::cpu::{
    run_fold, run_sensor_domain, FoldInput, L2Lane, OpponentPlanes, SensorInput,
};
use hyprnux_camera_stack_isp::{
    DefectMap, DefectThresholds, FoldTables, FrameControls, FrameParams, Front, GainGrid,
    GpuDefects, HistogramBins, Lift, NoiseAtGain, OutputLayout, RawLayout, SensorConfig,
    SpatialConfig, StatsSlot, ToneCurve, RING_SLOTS,
};
use hyprnux_camera_stack_proto::{FrameFlags, FrameReady};
use hyprnux_camera_stack_route::{follow_gain, Floor, Followed, IspShape};
use hyprnux_camera_stack_uapi::{monotonic_ns, store_fence, DmaBuf, MappedMemfd};

#[cfg(feature = "fault-injection")]
use super::inject::Loss;
use super::lanes::{fill_staging, CaptureLane, OutputRing};
use super::light::{Ended, Engine, PassError};
use super::look::LookState;
use super::loops::Tuning;
use super::noise::{FrameNoise, NoiseFollow};
use super::quad::QuadPath;
use super::raw_save::RawSaver;
use super::rebuild::{Built, Runs};
use super::stats::Counters;
use super::{period, GPU, REFERENCE_THREADS, UNITY_GAIN};

/// What every frame of a stream shares.
pub struct Shared<'p, 'd> {
    pub grid: &'p GainGrid,
    /// The capture buffers' imports (L0a; empty on L1).
    pub capture_imports: &'p [ImportedBuffer<'d>],
    /// The relay's buffers' imports, in ring order.
    pub output_imports: &'p [ImportedBuffer<'d>],
    pub lane: CaptureLane,
    /// Keep the first frame for [`judge`].
    pub check: bool,
    pub frame_bytes: u64,
    pub output_bytes: u64,
}

/// Frames that may wait for the GPU, each holding its capture buffer: a
/// first frame on a cold GPU takes up to two periods (50.4 ms at
/// 3852x2176, then 25.2 ms), and at 3852x2176 a frame of 26-31 ms on
/// average took up to 78.3 ms on the bench (the desktop shares
/// the GPU, the package's power limit lowers its clock). Three hold a GPU
/// late by three periods; with fewer capture buffers, [`KEEP_QUEUED`]
/// bounds the queue first.
pub const WAIT_DEPTH: usize = 3;

/// Capture buffers the kernel keeps at the least while frames wait for the
/// GPU: the one the sensor fills and an empty one for the next start of
/// frame. The IPU6 sends no start of frame while it has no buffer to fill
/// (the 3852x2176 takes of 2026-11-19 stopped after 4 starts of frame, 3
/// of the 4 buffers held by the daemon and the 4th filled).
pub const KEEP_QUEUED: usize = 2;

/// Capture buffers a stream above 1080p takes at the least: the frame on
/// the GPU, [`WAIT_DEPTH`] waiting and [`KEEP_QUEUED`] with the kernel (6,
/// the platform files' most). At 1080p and below a frame's GPU time is a
/// fraction of the period: the platform file's count stays.
const ABOVE_1080P_BUFFERS: u32 = 1 + WAIT_DEPTH as u32 + KEEP_QUEUED as u32;

/// The capture buffers of a stream of `size`: the platform file's
/// `raw_buffers`, raised above 1080p to [`ABOVE_1080P_BUFFERS`].
pub fn capture_buffers(platform: u32, (w, h): (u16, u16)) -> u32 {
    if w > 1920 || h > 1080 {
        platform.max(ABOVE_1080P_BUFFERS)
    } else {
        platform
    }
}

/// The weight of the newest GPU time in the GPU's mean frame time (1/8).
/// At 3852x2176 on the bench a frame took 26.2 ms on average and up to
/// 78.3 ms: one such frame lifts the mean to 32.7 ms, under the 35 ms
/// period, and the queue absorbs it; with the desktop on the GPU frames
/// took 48.6 ms on average and the mean passes the period in a few frames.
const GPU_MEAN_WEIGHT: f64 = 8.0;

/// The GPU's mean frame time once a frame took `ns`: the first frame's
/// time, then an exponential mean of weight 1/[`GPU_MEAN_WEIGHT`].
fn gpu_mean(mean: Option<f64>, ns: f64) -> f64 {
    mean.map_or(ns, |mean| mean + (ns - mean) / GPU_MEAN_WEIGHT)
}

/// Dropped frames' timestamps kept for the clock.
const DROPS_KEPT: usize = 64;

/// The frame on the GPU.
struct Flight {
    gpu: Option<InFlight>,
    /// The ISP ring slot it runs in.
    pass_slot: usize,
    /// The output slot (index into the ring).
    output: usize,
    /// The capture buffer it reads (L0a), queued again at W2.
    capture: Option<usize>,
    done: Done,
    /// Its index (the dynamic defect test's band), digital gain, lift and
    /// noise fit.
    frame_index: u32,
    digital: f32,
    lift: Lift,
    noise: NoiseAtGain,
}

/// What W1 did with a captured frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Submitted {
    /// On the GPU; W2 comes with its sync_file.
    Waiting,
    /// On the GPU with no sync_file: complete it now.
    CompleteNow,
    /// An output skipped.
    Skipped,
    /// Waiting for the frame on the GPU (submitted at its W2).
    Held,
}

/// Why the frame path failed.
#[derive(Debug)]
pub enum FrameError {
    /// The GPU device is lost. `sequence` is the buffer sequence of the frame
    /// it struck. The stream recovers ([`FramePath::give_up`]).
    DeviceLost { sequence: u32, why: String },
    /// Anything else: the stream stops with the text.
    Failed(String),
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceLost { why, .. } | Self::Failed(why) => f.write_str(why),
        }
    }
}

impl From<String> for FrameError {
    fn from(why: String) -> Self {
        Self::Failed(why)
    }
}

impl From<&str> for FrameError {
    fn from(why: &str) -> Self {
        Self::Failed(why.to_owned())
    }
}

/// What a path hands to the one that takes over from it when the device is
/// lost and the stream goes on ([`FramePath::carry`]): the numbering, the
/// skips the relay was not told of yet, the dropped frames the clock has not
/// landed, and what the stream keeps for its end. The passes and the
/// device's memory are not in it: the new path builds its own. The checked
/// frame (`--check-exact`) is not either: it is taken again from the first
/// frame of the path that takes over.
pub struct Carry {
    frame_index: u32,
    pending_skips: u32,
    dropped: VecDeque<u64>,
    drop_noted_ns: Option<u64>,
    raw_save: Option<RawSaver>,
    follow: NoiseFollow,
    /// The injected losses not struck yet.
    #[cfg(feature = "fault-injection")]
    injections: VecDeque<Loss>,
}

impl Carry {
    /// What the stream's report reads when no path takes over: the frames
    /// kept for `--save-raw`, the noise fit's follow.
    pub fn into_report(self) -> (Option<RawSaver>, NoiseFollow) {
        (self.raw_save, self.follow)
    }
}

/// The injected device losses of a path ([`FramePath::inject`]).
#[cfg(feature = "fault-injection")]
struct Injection<'d> {
    device: &'d ComputeDevice<'d>,
    /// In frame order: each is armed just before the submission of the first
    /// frame at or after its own.
    pending: VecDeque<Loss>,
}

/// A finished frame for the relay.
pub struct Completed {
    pub ready: FrameReady,
    /// Its output slot (given back if FrameReady cannot go).
    pub ring_index: usize,
    /// The frame's index on the path, its capture buffer's sequence and
    /// start-of-frame time, the digital gain and lift the GPU applied.
    pub frame_index: u32,
    pub sequence: u32,
    pub timestamp_ns: u64,
    pub digital: f32,
    pub lift: Lift,
    /// The noise fit the GPU ran it with.
    pub noise: NoiseAtGain,
    /// The frame ran S4: its statistics are in [`FramePath::stats`].
    pub stats_on: bool,
}

/// The first frame of a checked stream.
pub struct Snapshot {
    pub input: Vec<u8>,
    pub s5: Vec<u32>,
    pub output: Vec<u8>,
    pub params: FrameParams,
    pub noise: NoiseAtGain,
    pub bands: u32,
    pub sequence: u32,
    /// The grid the frame ran with when the quad field had moved it
    /// (`None`: the stream's grid).
    pub grid: Option<GainGrid>,
    /// The tone table the frame ran with (`None`: the stream's own), which
    /// the CPU lane takes too: the look's, with its headroom and squeeze.
    pub tone: Option<ToneCurve>,
    /// S7's spatial σ the frame ran with, luma and chroma (the gain moves
    /// them, [`follow_gain`]), which the CPU lane takes too.
    pub spatial: (f32, f32),
}

/// The per-frame state of one stream.
pub struct FramePath<'p, 'd> {
    /// The full pipeline, or the light path ([`super::light`]).
    pass: Engine<'p, 'd>,
    shared: Shared<'p, 'd>,
    flight: Option<Flight>,
    /// Frames captured while `flight` was on the GPU, oldest first: each
    /// one's capture buffer (held) and what the capture said of it.
    waiting: VecDeque<(usize, Done)>,
    /// A waiting frame was dropped for room since the last W2, or the
    /// GPU's mean frame time passed the period at the last completion: the
    /// next one submitted is the newest ([`FramePath::submit_waiting`]).
    behind: bool,
    /// The GPU's mean frame time in ns ([`gpu_mean`]), once a completion
    /// gave its GPU time.
    gpu_mean_ns: Option<f64>,
    frame_index: u32,
    /// Outputs skipped since the last FrameReady.
    pending_skips: u32,
    /// The next FrameReady is the stream's first: DISCONTINUITY.
    first: bool,
    stats: StatsSlot,
    defects: GpuDefects,
    out: Outcomes,
    snapshot: Option<Snapshot>,
    /// What the next submitted frame is processed with.
    tuning: Tuning,
    /// The look: the tone table in force and the saturation.
    look: LookState,
    /// The tone table last written to the pass (`None`: the stream's own).
    tone: Option<ToneCurve>,
    /// `--save-raw`: the frames kept for the files.
    raw_save: Option<RawSaver>,
    /// Whether each frame's noise fit was at the gain that landed.
    follow: NoiseFollow,
    /// The timestamps of the frames dropped before the GPU, oldest first,
    /// until the clock lands them.
    dropped: VecDeque<u64>,
    /// When a drop was last logged (one line a second at most).
    drop_noted_ns: Option<u64>,
    /// The slow-GPU knob's hold (tests and fake pipelines only).
    #[cfg(feature = "fake-camera")]
    slow: Option<super::slow::Delay>,
    /// The device losses to inject (tests and fake pipelines only).
    #[cfg(feature = "fault-injection")]
    injection: Option<Injection<'d>>,
    /// The quad field: its grid replaces `shared.grid`.
    quad: Option<QuadPath>,
    /// Each frame's noise fit, at the gain the loops give it.
    noise: FrameNoise,
    /// What the pass runs ([`super::rebuild`]).
    runs: Runs,
    /// The GPU allocations the running pass holds.
    allocations: u64,
    /// A pass built while the stream runs, waiting for the frame boundary
    /// ([`FramePath::swap_pending`]).
    next: Option<Built<'p, 'd>>,
    /// Passes that took over while the stream ran.
    generation: u32,
    /// The pass that took over last, until its first frame is submitted.
    fresh: Option<String>,
    /// The detail floor the planner was last asked for: what the gain
    /// imposes on the light path's detail ([`super::rebuild::follow_gain`]).
    floor_asked: Floor,
}

impl<'p, 'd> FramePath<'p, 'd> {
    pub fn new(built: Built<'p, 'd>, shared: Shared<'p, 'd>) -> Self {
        let pass = built.engine;
        let (stats, defects) = pass.stats_buffers();
        let look = LookState::new(pass.transfer());
        Self {
            look,
            tone: None,
            pass,
            shared,
            flight: None,
            // One more than the depth: a new frame joins before the oldest
            // leaves.
            waiting: VecDeque::with_capacity(WAIT_DEPTH + 1),
            behind: false,
            gpu_mean_ns: None,
            frame_index: 0,
            pending_skips: 0,
            first: true,
            stats,
            defects,
            out: Outcomes::new(),
            snapshot: None,
            tuning: Tuning::default(),
            raw_save: None,
            follow: NoiseFollow::default(),
            dropped: VecDeque::with_capacity(DROPS_KEPT),
            drop_noted_ns: None,
            #[cfg(feature = "fake-camera")]
            slow: None,
            #[cfg(feature = "fault-injection")]
            injection: None,
            quad: built.quad,
            noise: built.noise,
            runs: built.runs,
            allocations: built.allocations,
            next: None,
            generation: 0,
            fresh: None,
            floor_asked: Floor::None,
        }
    }

    /// The buffers the running pass owns (G5).
    pub fn owned_bytes(&self) -> OwnedBytes {
        self.pass.owned_bytes()
    }

    /// The GPU allocations the passes hold: the running one's and a pass
    /// built and not yet running.
    pub fn pass_allocations(&self) -> u64 {
        self.allocations + self.next.as_ref().map_or(0, |next| next.allocations)
    }

    /// What the running pass runs.
    pub fn runs(&self) -> &Runs {
        &self.runs
    }

    /// What the next frame carries: the economy profile's controls while
    /// the running pass is that profile, the settings' else, with the
    /// smoothing that follows the gain ([`followed_for`]). The choice
    /// follows the pass in force, so a rebuild's hand-over changes it at
    /// the frame where the pass changes, never before or after.
    fn followed(&self) -> Followed {
        followed_for(&self.tuning, self.runs.economy())
    }

    /// Puts the spatial σ of `followed` in the full pipeline's tables (the
    /// light path has none): written to a slot by its next `prepare`, and
    /// only when the rounded value moved.
    fn set_spatial(&mut self, followed: &Followed) -> Result<(), String> {
        match self.pass.full_mut() {
            Some(pass) => pass
                .set_spatial(followed.luma_sigma, followed.chroma_sigma)
                .map(|_| ())
                .map_err(|e| format!("spatial weights: {e}")),
            None => Ok(()),
        }
    }

    /// The detail floor last asked of the planner for this stream
    /// ([`super::rebuild::follow_gain`]); a stream starts with none.
    pub const fn floor_asked(&self) -> Floor {
        self.floor_asked
    }

    /// Notes the floor a plan was just asked for.
    pub fn ask_floor(&mut self, floor: Floor) {
        self.floor_asked = floor;
    }

    /// What the pass waiting for the frame boundary runs, if any.
    pub fn pending_runs(&self) -> Option<&Runs> {
        self.next.as_ref().map(|next| &next.runs)
    }

    /// Whether the running pass is the light path.
    pub fn is_light(&self) -> bool {
        self.pass.is_light()
    }

    /// A pass built while the stream runs: it takes over at the next frame
    /// boundary, in place of any pass built before it and not running yet.
    pub fn stage(&mut self, built: Built<'p, 'd>) {
        self.next = Some(built);
    }

    /// The structure came back to the running pass's: the pass built for
    /// another one is released unused.
    pub fn cancel_pending(&mut self) -> bool {
        self.next.take().is_some()
    }

    /// At a frame boundary (no frame on the GPU: the old pass's last frame
    /// completed and its statistics were read), the pass built live takes
    /// over and the old one is released. Its tone table is written before
    /// its first frame (a new look state), its statistics and defect list
    /// are its own; the light path counts its variants from that frame.
    /// Returns whether a pass took over.
    pub fn swap_pending(&mut self) -> bool {
        if self.flight.is_some() {
            return false;
        }
        let Some(next) = self.next.take() else {
            return false;
        };
        drop(std::mem::replace(&mut self.pass, next.engine));
        (self.stats, self.defects) = self.pass.stats_buffers();
        self.look = LookState::new(self.pass.transfer());
        self.quad = next.quad;
        self.noise = next.noise;
        self.runs = next.runs;
        self.allocations = next.allocations;
        self.generation += 1;
        self.fresh = Some(next.name);
        true
    }

    /// The quad field's line for the stream's report (`None`: no field).
    pub fn quad_line(&self) -> Option<String> {
        self.quad.as_ref().map(QuadPath::line)
    }

    /// Keeps frames for `--save-raw` ([`RawSaver`]).
    pub fn save_raw(&mut self, saver: RawSaver) {
        self.raw_save = Some(saver);
    }

    /// The exposure and gain landed for `frame` (W2).
    pub fn landed(&mut self, frame: &Completed, exposure_ns: u64, gain_milli: u32) {
        self.follow.record(&frame.noise, frame.digital, gain_milli);
        if let Some(saver) = &mut self.raw_save {
            saver.landed(frame.sequence, exposure_ns, gain_milli);
        }
    }

    /// Every GPU pass of this path takes at least the knob's time
    /// ([`super::slow`]).
    #[cfg(feature = "fake-camera")]
    pub fn slow_gpu(&mut self, delay: super::slow::Delay) {
        self.slow = Some(delay);
    }

    /// At a GPU wake: whether the frame in flight completes now, or the
    /// slow-GPU knob holds it (its timer wakes the loop under the same
    /// token).
    #[cfg(feature = "fake-camera")]
    pub fn slow_gate<K: Kernel>(&mut self, kernel: &mut K) -> Result<bool, String> {
        let (Some(delay), Some(flight)) = (self.slow.as_mut(), self.flight.as_ref()) else {
            return Ok(true);
        };
        let sync = flight.gpu.as_ref().and_then(InFlight::sync_file);
        delay.gate(kernel, GPU, sync)
    }

    /// The device losses to inject on `device`, which the path runs on
    /// ([`super::inject`]): each is armed just before the submission of the
    /// first frame at or after its own.
    #[cfg(feature = "fault-injection")]
    pub fn inject(&mut self, device: &'d ComputeDevice<'d>, losses: VecDeque<Loss>) {
        self.injection = Some(Injection {
            device,
            pending: losses,
        });
    }

    /// Just before the submission of the frame at `sequence`: the next
    /// injected loss is armed on the device once its frame has come.
    #[cfg(feature = "fault-injection")]
    fn arm_injection(&mut self, sequence: u32) -> Result<(), String> {
        let Some(injection) = self.injection.as_mut() else {
            return Ok(());
        };
        let Some(&loss) = injection.pending.front() else {
            return Ok(());
        };
        if u64::from(sequence) < loss.frame {
            return Ok(());
        }
        injection.pending.pop_front();
        injection
            .device
            .inject_device_loss(loss.point)
            .map_err(|e| format!("arming the injected device loss: {e}"))?;
        note!(
            "fault injection (fake pipeline): a device loss armed at the {:?} of frame {sequence}",
            loss.point
        );
        Ok(())
    }

    /// Before STREAMON: each ISP ring slot runs on the GPU, the runs going
    /// through every capture import and every output import, so the first
    /// captured frame finds the pipelines, the memory and the GPU as a
    /// running stream has them (a cold first frame took up to two periods
    /// and its capture buffers starved the queue). The runs are flagged
    /// corrupt: the temporal state stays invalid and unrecorded, and the
    /// path's frame index stays at 0, so the stream starts as without them.
    /// Returns each run's GPU time, ns (0 when the GPU gave none).
    pub fn warm_up(&mut self) -> Result<Vec<f64>, String> {
        let inputs: &'p [ImportedBuffer<'d>] = self.shared.capture_imports;
        let outputs: &'p [ImportedBuffer<'d>] = self.shared.output_imports;
        if outputs.is_empty() {
            return Err("no output import to warm the GPU with".into());
        }
        let runs = RING_SLOTS.max(inputs.len()).max(outputs.len());
        let mut times = Vec::with_capacity(runs);
        for run in 0..runs {
            let pass_slot = run % RING_SLOTS;
            // L1: the staging import is bound to every slot at start.
            if !inputs.is_empty() {
                self.pass
                    .bind_input(pass_slot, &inputs[run % inputs.len()])
                    .map_err(|e| format!("warm-up bind input: {e}"))?;
            }
            self.pass
                .bind_output(pass_slot, &outputs[run % outputs.len()])
                .map_err(|e| format!("warm-up bind output: {e}"))?;
            let followed = self.followed();
            self.set_spatial(&followed)
                .map_err(|e| format!("warm-up: {e}"))?;
            let params = FrameParams {
                frame_index: run as u32,
                white_balance: self.tuning.white_balance,
                digital_gain: self.tuning.digital_gain,
                ccm: self.tuning.ccm,
                controls: followed.controls,
                ..FrameParams::default()
            };
            self.pass
                .prepare(
                    pass_slot,
                    self.shared.grid,
                    &self.noise.at(self.tuning.analogue_gain),
                    &params,
                    Some(true),
                )
                .map_err(|e| format!("warm-up prepare: {e}"))?;
            #[cfg(feature = "fake-camera")]
            if let Some(delay) = &mut self.slow {
                delay.submitted();
            }
            let gpu = self
                .pass
                .submit(pass_slot)
                .map_err(|e| format!("warm-up submit: {e}"))?;
            let completion = self
                .pass
                .complete(gpu)
                .map_err(|e| format!("warm-up completion: {e}"))?;
            times.push(completion.gpu_time_ns.unwrap_or(0.0));
            #[cfg(feature = "fake-camera")]
            if let Some(delay) = &self.slow {
                delay.warm_up_run()?;
            }
            match self
                .pass
                .finish(pass_slot, true)
                .map_err(|e| format!("warm-up finish: {e}"))?
            {
                Ended::Done => {}
                Ended::Rerun => return Err("a warm-up run asked for a rerun".into()),
            }
        }
        Ok(times)
    }

    /// The tuning of the next frame submitted.
    pub fn tune(&mut self, tuning: Tuning) {
        self.tuning = tuning;
    }

    /// The sequence of the frame that goes to the GPU next from the
    /// waiting queue: the oldest, or the newest once the GPU fell behind
    /// by more than the queue holds or its mean frame time passed the
    /// period.
    pub fn next_waiting(&self) -> Option<u32> {
        let next = if self.behind {
            self.waiting.back()
        } else {
            self.waiting.front()
        };
        next.map(|(_, done)| done.sequence)
    }

    /// The oldest dropped frame taken before `ts`, removed: the clock lands
    /// it before the frame taken at `ts`.
    pub fn dropped_before(&mut self, ts: u64) -> Option<u64> {
        let at = *self.dropped.front()?;
        (at < ts).then(|| {
            self.dropped.pop_front();
            at
        })
    }

    /// The statistics and the defect list of the frame completed last.
    pub fn stats(&self) -> &StatsSlot {
        &self.stats
    }

    pub fn defects(&self) -> &GpuDefects {
        &self.defects
    }

    /// Writes the learnt defect map to the GPU (no frame may be on it),
    /// into the pass built live too when one waits.
    pub fn write_defect_map(&mut self, map: &DefectMap) -> Result<(), String> {
        if self.flight.is_some() {
            return Err("a frame is on the GPU".into());
        }
        let next = self.next.as_mut().map(|next| &mut next.engine);
        for pass in std::iter::once(&mut self.pass).chain(next) {
            pass.write_defect_map(map)
                .map_err(|e| format!("the defect map: {e}"))?;
        }
        Ok(())
    }

    /// W1 for capture buffer `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn submit<K: Kernel<Export = DmaBuf>>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        ring: &mut OutputRing,
        slot: usize,
        done: Done,
        staging: Option<&mut MappedMemfd>,
        counters: &mut Counters,
    ) -> Result<Submitted, FrameError> {
        if self.flight.is_some() {
            // Late on the GPU: this frame waits. Past the depth, or when the
            // kernel would keep too few buffers for the sensor, the oldest
            // waiting frame is dropped (the newest is the one worth showing)
            // and the GPU is behind until the next W2.
            self.waiting.push_back((slot, done));
            while self.waiting.len() > WAIT_DEPTH || capture.queued() < KEEP_QUEUED {
                let Some((older, dropped)) = self.waiting.pop_front() else {
                    break;
                };
                self.behind = true;
                self.drop_busy(kernel, capture, older, dropped, counters)?;
            }
            return Ok(Submitted::Held);
        }
        // A pass built live takes over at this frame boundary.
        self.swap_pending();
        let Some(output) = ring.take() else {
            counters.skipped_no_slot += 1;
            self.drop_frame(kernel, capture, slot, done)?;
            return Ok(Submitted::Skipped);
        };
        let pass_slot = self.frame_index as usize % RING_SLOTS;
        let frame_bytes = usize::try_from(self.shared.frame_bytes).unwrap_or(usize::MAX);
        // N14 judges the stream's first frame on the pass the stream
        // started with.
        let keep =
            self.shared.check && self.snapshot.is_none() && self.first && self.generation == 0;
        let frame_index = self.frame_index;
        let save = self.raw_save.as_ref().is_some_and(|s| s.wants(frame_index));
        let held = match self.shared.lane {
            CaptureLane::L0a => {
                let imports: &'p [ImportedBuffer<'d>] = self.shared.capture_imports;
                let import = imports
                    .get(slot)
                    .ok_or_else(|| format!("no import of capture buffer {slot}"))?;
                self.pass
                    .bind_input(pass_slot, import)
                    .map_err(|e| format!("bind input: {e}"))?;
                if keep || save {
                    let export = capture
                        .export(slot)
                        .ok_or_else(|| format!("no export of capture buffer {slot}"))?;
                    let mapping = export
                        .map_read_only()
                        .map_err(|e| format!("map capture buffer {slot}: {e}"))?;
                    if let Some(saver) = self.raw_save.as_mut().filter(|_| save) {
                        saver.keep(frame_bytes, |at| mapping.load_u64(at), &done, frame_index);
                    }
                    if keep {
                        self.keep_input(frame_bytes, |at| mapping.load_u64(at), &done);
                    }
                }
                Some(slot)
            }
            CaptureLane::L1 => {
                let mapping = capture
                    .mapping(slot)
                    .ok_or_else(|| format!("capture buffer {slot} is not mapped"))?;
                let cpu = staging.ok_or("no staging buffer")?;
                let copied = fill_staging(cpu, frame_bytes, |at| mapping.load_u64(at));
                if copied + 8 <= frame_bytes {
                    return Err(format!("L1 copied {copied} of {frame_bytes} bytes").into());
                }
                if let Some(saver) = self.raw_save.as_mut().filter(|_| save) {
                    saver.keep(frame_bytes, |at| mapping.load_u64(at), &done, frame_index);
                }
                if keep {
                    self.keep_input(frame_bytes, |at| mapping.load_u64(at), &done);
                }
                self.release(kernel, capture, slot)?;
                None
            }
        };
        let outputs: &'p [ImportedBuffer<'d>] = self.shared.output_imports;
        let target = outputs
            .get(output)
            .ok_or_else(|| format!("no import of output slot {output}"))?;
        self.pass
            .bind_output(pass_slot, target)
            .map_err(|e| format!("bind output: {e}"))?;
        // The settings' look: a change makes the table below once.
        self.look.set_look(self.tuning.look);
        // The gain's smoothing: S7's spatial σ before the slot is prepared,
        // the controls below with it.
        let followed = self.followed();
        self.set_spatial(&followed)?;
        let params = FrameParams {
            frame_index: self.frame_index,
            timestamp_ns: done.timestamp_ns,
            white_balance: self.tuning.white_balance,
            digital_gain: self.tuning.digital_gain,
            ccm: self.look.colour(self.tuning.ccm),
            // Vibrance, sharpness, denoise, temporal and its strength:
            // words of this frame's block, in force from this frame on;
            // the economy profile's own while the pass is that profile,
            // the settings' with the gain followed else.
            controls: followed.controls,
            ..FrameParams::default()
        };
        // The 3A's lift and the look (with the strong even light's
        // headroom): a new table between two frames, only when it changed.
        if let Some(curve) = self.look.curve_for(self.tuning.lift) {
            self.pass
                .set_tone(&curve)
                .map_err(|e| format!("tone table: {e}"))?;
            self.tone = Some(curve);
        }
        // The noise fit at the frame's gain: the parameter block's words.
        let noise = self.noise.at(self.tuning.analogue_gain);
        // The quad field's grid, written into the slot when it moved; the
        // plain grid while `site-pattern` is off; the economy profile has
        // no such setting: the pattern is always corrected there.
        let pattern = site_pattern_for(&self.tuning, self.runs.economy());
        if let Some(quad) = self.quad.as_mut() {
            quad.set_pattern(pattern);
        }
        let grid = match (&self.quad, self.pass.full_mut()) {
            (Some(quad), Some(pass)) => {
                quad.write(pass, pass_slot)?;
                quad.grid()
            }
            _ => self.shared.grid,
        };
        if let Some(snapshot) = &mut self.snapshot {
            if snapshot.output.is_empty() {
                snapshot.params = params;
                snapshot.noise = noise;
                snapshot.grid = self.quad.as_ref().map(|q| q.grid().clone());
                snapshot.tone.clone_from(&self.tone);
                snapshot.spatial = (followed.luma_sigma, followed.chroma_sigma);
            }
        }
        if let Some(saver) = self.raw_save.as_mut().filter(|_| save) {
            saver.set_params(&params, &noise);
        }
        self.pass
            .prepare(pass_slot, grid, &noise, &params, Some(false))
            .map_err(|e| format!("prepare: {e}"))?;
        #[cfg(feature = "fake-camera")]
        if let Some(delay) = &mut self.slow {
            delay.submitted();
        }
        #[cfg(feature = "fault-injection")]
        self.arm_injection(done.sequence)?;
        let gpu = match self.pass.submit(pass_slot) {
            Ok(gpu) => gpu,
            // The frame is lost with the device: its output slot goes back,
            // its capture buffer is queued again (on L1 it already is).
            Err(error) if error.is_device_lost() => {
                ring.untake(output);
                self.lose(kernel, capture, held, done, counters)?;
                return Err(FrameError::DeviceLost {
                    sequence: done.sequence,
                    why: format!("submit: {error}"),
                });
            }
            Err(error) => return Err(format!("submit: {error}").into()),
        };
        let waiting = match gpu.sync_file() {
            Some(sync) => {
                let interest = Interest {
                    read: true,
                    ..Interest::default()
                };
                kernel
                    .register(sync.as_fd(), GPU, interest)
                    .map_err(|e| format!("watching the GPU completion: {e}"))?;
                counters.calls.epoll_ctl += 1;
                true
            }
            None => false,
        };
        self.flight = Some(Flight {
            gpu: Some(gpu),
            pass_slot,
            output,
            capture: held,
            done,
            frame_index: self.frame_index,
            digital: self.tuning.digital_gain,
            lift: self.tuning.lift,
            noise,
        });
        self.frame_index = self.frame_index.wrapping_add(1);
        if let Some(name) = self.fresh.take() {
            note!(
                "the rebuilt pass ({name}) runs from frame {} on; the old pass is released, its last frame done",
                done.sequence
            );
        }
        Ok(if waiting {
            Submitted::Waiting
        } else {
            Submitted::CompleteNow
        })
    }

    /// At W2, after the completion: the oldest waiting frame goes to the
    /// GPU, the others wait on. Once a frame was dropped for room since the
    /// last W2, or the GPU's mean frame time passed the period at this
    /// completion, the newest goes and the older ones are dropped. With no
    /// free output slot, the one chosen and every frame behind it are
    /// outputs skipped. `None` when no frame waited.
    pub fn submit_waiting<K: Kernel<Export = DmaBuf>>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        ring: &mut OutputRing,
        staging: Option<&mut MappedMemfd>,
        counters: &mut Counters,
    ) -> Result<Option<Submitted>, FrameError> {
        if self.flight.is_some() {
            return Ok(None);
        }
        let next = if std::mem::take(&mut self.behind) {
            let newest = self.waiting.pop_back();
            while let Some((older, dropped)) = self.waiting.pop_front() {
                self.drop_busy(kernel, capture, older, dropped, counters)?;
            }
            newest
        } else {
            self.waiting.pop_front()
        };
        let Some((slot, done)) = next else {
            return Ok(None);
        };
        let submitted = self.submit(kernel, capture, ring, slot, done, staging, counters)?;
        if matches!(submitted, Submitted::Skipped) {
            // No output slot: the frames behind it find none either, and
            // with the GPU idle a frame captured later would go before
            // them. They are dropped in order, their buffers queued again.
            while let Some((later, dropped)) = self.waiting.pop_front() {
                counters.skipped_no_slot += 1;
                self.drop_frame(kernel, capture, later, dropped)?;
            }
        }
        Ok(Some(submitted))
    }

    /// A captured frame that does not go to the GPU: an output skipped, its
    /// capture buffer queued again at once, its timestamp kept for the
    /// clock.
    fn drop_frame<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        slot: usize,
        done: Done,
    ) -> Result<(), String> {
        self.note_dropped(done.timestamp_ns);
        self.release(kernel, capture, slot)
    }

    /// A frame that did not reach the relay: an output skipped, its
    /// timestamp kept for the clock.
    fn note_dropped(&mut self, timestamp_ns: u64) {
        self.pending_skips = self.pending_skips.saturating_add(1);
        if self.dropped.len() == DROPS_KEPT {
            self.dropped.pop_front();
        }
        self.dropped.push_back(timestamp_ns);
    }

    /// A frame the lost device took, or never took: counted with the frames
    /// the GPU was too late for, its timestamp kept for the clock, its
    /// capture buffer (`None`: queued again already, on L1) queued again.
    pub fn lose<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        buffer: Option<usize>,
        done: Done,
        counters: &mut Counters,
    ) -> Result<(), String> {
        counters.skipped_in_flight += 1;
        match buffer {
            Some(slot) => self.drop_frame(kernel, capture, slot, done),
            None => {
                self.note_dropped(done.timestamp_ns);
                Ok(())
            }
        }
    }

    /// A waiting frame dropped because the GPU is behind: counted, and
    /// logged at the first drop, then once a second at most.
    fn drop_busy<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        slot: usize,
        done: Done,
        counters: &mut Counters,
    ) -> Result<(), String> {
        counters.skipped_in_flight += 1;
        self.drop_frame(kernel, capture, slot, done)?;
        let now = monotonic_ns();
        if self
            .drop_noted_ns
            .is_none_or(|at| now.saturating_sub(at) >= 1_000_000_000)
        {
            self.drop_noted_ns = Some(now);
            note!(
                "the GPU is behind: frame {} dropped before it, {} so far; {} capture buffers queued",
                done.sequence,
                counters.skipped_in_flight,
                capture.queued()
            );
        }
        Ok(())
    }

    fn keep_input(&mut self, len: usize, load: impl Fn(usize) -> Option<u64>, done: &Done) {
        let mut input = Vec::with_capacity(len.div_ceil(8) * 8);
        for at in (0..len).step_by(8) {
            input.extend_from_slice(&load(at).unwrap_or(0).to_le_bytes());
        }
        input.truncate(len);
        self.snapshot = Some(Snapshot {
            input,
            s5: Vec::new(),
            output: Vec::new(),
            params: FrameParams::default(),
            noise: self.noise.highest(),
            bands: self.pass.bands(),
            sequence: done.sequence,
            grid: None,
            tone: None,
            spatial: {
                let sigma = SpatialConfig::default();
                (sigma.luma_sigma, sigma.chroma_sigma)
            },
        });
    }

    /// QBUF of a capture buffer; a refused one stops the stream.
    fn release<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        slot: usize,
    ) -> Result<(), String> {
        self.out.clear();
        capture.release(kernel, slot, &mut self.out);
        for outcome in self.out.iter() {
            if let Outcome::Stopped(reason) = outcome {
                return Err(format!("QBUF of buffer {slot}: {reason:?}"));
            }
        }
        Ok(())
    }

    /// W2: the frame in flight completes. `None` when none was in flight.
    pub fn complete<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        ring: &mut OutputRing,
        counters: &mut Counters,
        period_ns: u64,
    ) -> Result<Option<Completed>, FrameError> {
        let Some(mut flight) = self.flight.take() else {
            return Ok(None);
        };
        if let Some(gpu) = flight.gpu.take() {
            if let Some(sync) = gpu.sync_file() {
                let _ = kernel.deregister(sync.as_fd(), GPU);
                counters.calls.epoll_ctl += 1;
            }
            let completion = match self.pass.complete(gpu) {
                Ok(completion) => completion,
                Err(error) => return Err(self.failed(flight, "GPU completion", &error)),
            };
            counters.calls.sync_reads += 1;
            if let Some(ns) = completion.gpu_time_ns {
                // Past the period on average, the GPU cannot catch up: the
                // waiting queue would only delay the frames.
                let mean = gpu_mean(self.gpu_mean_ns, ns);
                self.gpu_mean_ns = Some(mean);
                if mean > period_ns as f64 {
                    self.behind = true;
                }
                counters.gpu_ns += ns;
                counters.gpu_frames += 1;
                counters.gpu_max_ns = counters.gpu_max_ns.max(ns);
                if let Some(first) = counters.gpu_first.get_mut(counters.gpu_frames as usize - 1) {
                    *first = ns;
                }
            }
        }
        let slot = flight.pass_slot;
        let mut runs = 0;
        loop {
            match self
                .pass
                .finish(slot, false)
                .map_err(|e| format!("finish: {e}"))?
            {
                Ended::Done => break,
                Ended::Rerun if runs == 0 => {
                    runs += 1;
                    counters.reruns += 1;
                    let gpu = match self.pass.submit(slot) {
                        Ok(gpu) => gpu,
                        Err(error) => return Err(self.failed(flight, "rerun", &error)),
                    };
                    if let Err(error) = self.pass.complete(gpu) {
                        return Err(self.failed(flight, "rerun completion", &error));
                    }
                }
                Ended::Rerun => return Err("a second rerun of one frame".into()),
            }
        }
        if let Some(buffer) = flight.capture {
            self.release(kernel, capture, buffer)?;
        }
        let stats_on = self
            .pass
            .read_stats_into(slot, &mut self.stats, &mut self.defects)
            .map_err(|e| format!("statistics: {e}"))?;
        if let Some(quad) = self.quad.as_mut().filter(|_| stats_on) {
            quad.update(&self.stats);
        }
        let output = flight.output;
        let Some(target) = ring.slots.get(output) else {
            return Err(format!("output slot {output} vanished").into());
        };
        if let Some(snapshot) = &mut self.snapshot {
            if snapshot.output.is_empty() && snapshot.sequence == flight.done.sequence {
                snapshot.s5 = self
                    .pass
                    .read_s5_records()
                    .map_err(|e| format!("S5 records: {e}"))?;
                snapshot.output = read_evicted(&target.mapping, self.shared.output_bytes);
            }
        }
        let flags = if self.first {
            FrameFlags::DISCONTINUITY
        } else {
            FrameFlags::default()
        };
        let ready = FrameReady {
            slot: target.id,
            sequence: u64::from(flight.done.sequence),
            timestamp_ns: flight.done.timestamp_ns,
            duration_ns: period(period_ns),
            exposure_ns: period_ns,
            gain_milli: UNITY_GAIN,
            outputs_skipped: self.pending_skips,
            flags,
        };
        Ok(Some(Completed {
            ready,
            ring_index: output,
            frame_index: flight.frame_index,
            sequence: flight.done.sequence,
            timestamp_ns: flight.done.timestamp_ns,
            digital: flight.digital,
            lift: flight.lift,
            noise: flight.noise,
            stats_on,
        }))
    }

    /// A submission or a completion of `flight`'s frame failed (`what` says
    /// which). With the device lost, the frame stays in flight with no GPU
    /// work, for [`FramePath::give_up`] to give its buffers back; any other
    /// error stops the stream.
    fn failed(&mut self, flight: Flight, what: &str, error: &PassError) -> FrameError {
        let why = format!("{what}: {error}");
        if error.is_device_lost() {
            let sequence = flight.done.sequence;
            self.flight = Some(flight);
            FrameError::DeviceLost { sequence, why }
        } else {
            FrameError::Failed(why)
        }
    }

    /// The FrameReady went out.
    pub fn published(&mut self) {
        self.pending_skips = 0;
        self.first = false;
    }

    /// The FrameReady could not go: an output skipped.
    pub fn skipped(&mut self) {
        self.pending_skips = self.pending_skips.saturating_add(1);
    }

    /// The stream is down (STREAMOFF done): the frame in flight is waited
    /// for and its capture buffer given back. Returns the checked frame.
    pub fn finish<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
    ) -> Option<Snapshot> {
        #[cfg(feature = "fake-camera")]
        if let Some(delay) = &mut self.slow {
            let passes = delay.stop(kernel, GPU);
            note!("{passes}");
        }
        if let Some(mut flight) = self.flight.take() {
            if let Some(gpu) = flight.gpu.take() {
                if let Some(sync) = gpu.sync_file() {
                    let _ = kernel.deregister(sync.as_fd(), GPU);
                }
                let _ = self.pass.complete(gpu);
            }
            let _ = self.pass.finish(flight.pass_slot, false);
            if let Some(buffer) = flight.capture {
                let _ = self.release(kernel, capture, buffer);
            }
        }
        while let Some((buffer, _)) = self.waiting.pop_front() {
            let _ = self.release(kernel, capture, buffer);
        }
        self.snapshot.take().filter(|s| !s.output.is_empty())
    }

    /// The device is lost and the stream goes on. The frame on the GPU went
    /// with the device and the frames waiting for it are dropped: each one's
    /// output slot is back in `ring` (`None`: the relay's buffers are gone
    /// already) and its capture buffer queued again, the capture itself is
    /// left running. The GPU work in flight is not waited for. The passes
    /// are dropped with this path, before the device; what the path that
    /// takes over needs is [`FramePath::carry`].
    pub fn give_up<K: Kernel>(
        &mut self,
        kernel: &mut K,
        capture: &mut Stream<K>,
        ring: Option<&mut OutputRing>,
        counters: &mut Counters,
    ) {
        #[cfg(feature = "fake-camera")]
        if let Some(delay) = &mut self.slow {
            let _ = delay.stop(kernel, GPU);
        }
        if let Some(mut flight) = self.flight.take() {
            if let Some(gpu) = flight.gpu.take() {
                if let Some(sync) = gpu.sync_file() {
                    let _ = kernel.deregister(sync.as_fd(), GPU);
                }
            }
            if let Some(ring) = ring {
                ring.untake(flight.output);
            }
            let _ = self.lose(kernel, capture, flight.capture, flight.done, counters);
        }
        while let Some((buffer, done)) = self.waiting.pop_front() {
            let _ = self.lose(kernel, capture, Some(buffer), done, counters);
        }
    }

    /// What the stream keeps of this path once it is down, for the path that
    /// takes over from it ([`FramePath::resume`]) or for the stream's report.
    pub fn carry(&mut self) -> Carry {
        Carry {
            frame_index: self.frame_index,
            pending_skips: self.pending_skips,
            dropped: std::mem::take(&mut self.dropped),
            drop_noted_ns: self.drop_noted_ns,
            raw_save: self.raw_save.take(),
            follow: self.follow,
            #[cfg(feature = "fault-injection")]
            injections: self
                .injection
                .take()
                .map(|injection| injection.pending)
                .unwrap_or_default(),
        }
    }

    /// This path goes on from the one the lost device took down: the
    /// numbering, the skips not reported yet, the dropped frames the clock
    /// has not landed, and what the stream keeps for its end. Its first
    /// FrameReady carries DISCONTINUITY, as the stream's first does.
    pub fn resume(&mut self, carry: Carry) {
        self.frame_index = carry.frame_index;
        self.pending_skips = carry.pending_skips;
        self.dropped = carry.dropped;
        self.drop_noted_ns = carry.drop_noted_ns;
        self.raw_save = carry.raw_save;
        self.follow = carry.follow;
        #[cfg(feature = "fault-injection")]
        if let Some(injection) = self.injection.as_mut() {
            injection.pending = carry.injections;
        }
    }
}

/// The first `len` bytes of `mapping` as a consumer reads them, after its
/// cached lines are evicted (the GPU wrote the pages without the CPU
/// caches).
fn read_evicted(mapping: &MappedMemfd, len: u64) -> Vec<u8> {
    let len = usize::try_from(len)
        .unwrap_or(usize::MAX)
        .min(mapping.len());
    let _ = mapping.write_back(0..len);
    store_fence();
    let mut out = Vec::with_capacity(len.div_ceil(8) * 8);
    for at in (0..len).step_by(8) {
        out.extend_from_slice(&mapping.load_u64(at).unwrap_or(0).to_le_bytes());
    }
    out.truncate(len);
    out
}

/// FNV-1a (64-bit) over the sample bytes of every plane's rows (a row's
/// padding and the buffer's tail are not the frame's).
pub fn sample_checksum(layout: &OutputLayout, bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for plane in layout.planes() {
        for row in 0..u64::from(plane.rows) {
            let Ok(at) = usize::try_from(plane.offset + row * u64::from(plane.stride)) else {
                continue;
            };
            let end = (at + plane.row_bytes as usize).min(bytes.len());
            for &byte in bytes.get(at..end).unwrap_or(&[]) {
                hash ^= u64::from(byte);
                hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
    hash
}

/// `cpu::fold`'s output as S5 records (`abi::s5`'s layout).
fn fold_records(out: &OpponentPlanes, clip: &[f32]) -> Vec<u32> {
    let (w, h) = (out.width() as usize, out.height() as usize);
    let (y, c1, c2) = (out.y(), out.c1(), out.c2());
    let mut words = Vec::with_capacity(w * h);
    for cy in 0..h / 2 {
        for cx in 0..w / 2 {
            let at = |dx: usize, dy: usize| (2 * cy + dy) * w + 2 * cx + dx;
            let yc = |dx, dy| s5::y_code(y[at(dx, dy)]);
            let kc = |dx, dy| s5::k_code(clip[at(dx, dy)]);
            let c = cy * (w / 2) + cx;
            words.extend([
                yc(0, 0) | (yc(1, 0) << 16),
                yc(0, 1) | (yc(1, 1) << 16),
                s5::c_code(c1[c]) | (s5::c_code(c2[c]) << 16),
                kc(0, 0) | (kc(1, 0) << 8) | (kc(0, 1) << 16) | (kc(1, 1) << 24),
            ]);
        }
    }
    words
}

/// N14: the checked frame against the CPU reference, in memory; one line
/// with checksums only. On the sense front the GPU's S5 records must equal
/// `cpu::fold`'s bit for bit (the passes front has no fold); the output
/// the relay reads must pass P1 against the CPU lane.
#[allow(clippy::too_many_arguments)]
pub fn judge(
    name: &str,
    snapshot: &Snapshot,
    raw: &RawLayout,
    shape: &IspShape,
    grid: &GainGrid,
    thresholds: &DefectThresholds,
    bins: &HistogramBins,
    map: &DefectMap,
    sensor: &SensorConfig,
) {
    let output_layout = &shape.tables.output;
    let checksum = sample_checksum(output_layout, &snapshot.output);
    let fail = |why: String| {
        eprintln!(
            "N14 FAIL daemon {name} frame {}: {why}; output sample checksum fnv1a64={checksum:016x}",
            snapshot.sequence
        );
    };
    let input = SensorInput {
        layout: raw,
        frame: &snapshot.input,
        plan: &shape.plan,
        grid,
        thresholds,
        bins,
        static_map: Some(map),
        config: sensor,
        frame_params: &snapshot.params,
        slot_bands: snapshot.bands,
    };
    let domain = match run_sensor_domain(&input, REFERENCE_THREADS) {
        Ok(domain) => domain,
        Err(error) => return fail(format!("the CPU sensor domain: {error}")),
    };
    let (fold_ok, fold_text) = match (shape.front(), shape.plan.tables.as_ref()) {
        (Front::Sense, Some(axes)) => {
            let tables = match FoldTables::new(axes, grid) {
                Ok(tables) => tables,
                Err(error) => return fail(format!("the fold tables: {error}")),
            };
            let (w, h) = shape.plan.output;
            let mut planes = OpponentPlanes::new(w, h);
            let mut clip = vec![0.0f32; (w * h) as usize];
            let fold = FoldInput {
                layout: raw,
                frame: &snapshot.input,
                plane: &domain.plane,
                grid,
                tables: &tables,
            };
            if let Err(error) = run_fold(&fold, &mut planes, &mut clip) {
                return fail(format!("cpu::fold: {error}"));
            }
            let records = fold_records(&planes, &clip);
            let differing = if records.len() == snapshot.s5.len() {
                snapshot
                    .s5
                    .chunks(4)
                    .zip(records.chunks(4))
                    .filter(|(g, c)| g != c)
                    .count()
            } else {
                usize::MAX
            };
            (
                differing == 0,
                format!(
                    "S5 records {} of the GPU vs cpu::fold: {} differ (bit for bit; GPU {} words, CPU {})",
                    records.len() / 4,
                    if differing == usize::MAX {
                        "all".to_owned()
                    } else {
                        differing.to_string()
                    },
                    snapshot.s5.len(),
                    records.len()
                ),
            )
        }
        (front, _) => (
            true,
            format!(
                "no cpu::fold reference on the {front:?} front (S5 records {} read)",
                snapshot.s5.len() / 4
            ),
        ),
    };
    // The spatial σ the first frame ran with (the gain moves them).
    let mut config = shape.config.clone();
    (config.spatial.luma_sigma, config.spatial.chroma_sigma) = snapshot.spatial;
    let mut lane = match L2Lane::new(*raw, shape.plan.clone(), config, REFERENCE_THREADS) {
        Ok(lane) => lane,
        Err(error) => return fail(format!("the CPU lane: {error}")),
    };
    if let Some(curve) = &snapshot.tone {
        if let Err(error) = lane.set_tone(curve) {
            return fail(format!("the CPU lane's tone table: {error}"));
        }
    }
    let mut cpu_out = vec![0u8; snapshot.output.len()];
    if let Err(error) = lane.process_plane(
        &domain.plane,
        domain.corrupt,
        &snapshot.params,
        &snapshot.noise,
        grid.mean_gain(),
        &mut cpu_out,
    ) {
        return fail(format!("the CPU lane: {error}"));
    }
    let p1 = match lane.output_layout().compare(&cpu_out, &snapshot.output) {
        Ok(p1) => p1,
        Err(error) => return fail(format!("P1: {error}")),
    };
    let pass = fold_ok && p1.passes();
    eprintln!(
        "N14 {} daemon {name} frame {}: {fold_text}; output vs the CPU lane (P1): {} of {} pixels far, max diff {} ({}); input checksum fnv1a64={:016x}; output sample checksum fnv1a64={checksum:016x}",
        if pass { "PASS" } else { "FAIL" },
        snapshot.sequence,
        p1.far,
        p1.pixels,
        p1.max_diff,
        if p1.passes() { "passes" } else { "fails" },
        fnv1a(&snapshot.input)
    );
}

/// The controls of a frame under `tuning`: the economy profile's when the
/// running pass is that profile (`economy`), the settings' else.
fn controls_for(tuning: &Tuning, economy: bool) -> FrameControls {
    if economy {
        tuning.economy
    } else {
        tuning.controls
    }
}

/// What a frame under `tuning` carries: the controls of [`controls_for`],
/// and S7's spatial σ. The economy profile's frame is its own, at the ISP's
/// default σ (its detail follows the gain by steps, in `tuning.economy`);
/// the full pipeline's follows the gain the frame landed at
/// ([`follow_gain`], `tuning.analogue_gain`): the one function the offline
/// tool evaluates too.
fn followed_for(tuning: &Tuning, economy: bool) -> Followed {
    let controls = controls_for(tuning, economy);
    if economy {
        Followed {
            controls,
            ..follow_gain(&FrameControls::default(), 0.0)
        }
    } else {
        follow_gain(&controls, f64::from(tuning.analogue_gain))
    }
}

/// Whether the quad field corrects the frame under `tuning`: the setting
/// `site-pattern`, but always under the economy profile, where no hidden
/// setting acts.
fn site_pattern_for(tuning: &Tuning, economy: bool) -> bool {
    economy || tuning.site_pattern
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_capture::stream::MAX_SLOTS;
    use hyprnux_camera_stack_sensor::platform::RAW_BUFFERS;

    /// The economy profile forces `site-pattern` on and carries its own
    /// controls; any other pass keeps the settings' (the pattern as set).
    #[test]
    fn the_economy_forces_the_site_pattern_and_carries_its_controls() {
        let settings = FrameControls {
            vibrance: 0.55,
            sharpness: 3.0,
            ..FrameControls::default()
        };
        let economy = FrameControls {
            denoise: 0.0,
            ..FrameControls::default()
        };
        let tuning = |site_pattern| Tuning {
            site_pattern,
            controls: settings,
            economy,
            ..Tuning::default()
        };
        // The economy profile: the pattern is corrected whatever the user's
        // setting says, and the frame carries the profile's controls.
        for set in [true, false] {
            assert!(site_pattern_for(&tuning(set), true), "site-pattern {set}");
            assert_eq!(controls_for(&tuning(set), true), economy);
        }
        // Any other pass: the setting as it is, and the settings' controls.
        assert!(site_pattern_for(&tuning(true), false));
        assert!(!site_pattern_for(&tuning(false), false));
        assert_eq!(controls_for(&tuning(false), false), settings);
        assert_ne!(economy, settings);
    }

    /// The economy profile's frame is its own, at the ISP's default
    /// spatial σ at every gain; the full pipeline's is the settings' as
    /// they are at a gain of 2 or less, and smoother at the sensor's
    /// highest gain.
    #[test]
    fn the_frame_follows_the_gain_outside_the_economy_profile() {
        let settings = FrameControls {
            sharpness: 3.0,
            ..FrameControls::default()
        };
        let economy = FrameControls {
            denoise: 0.0,
            ..FrameControls::default()
        };
        let at = |analogue_gain: f32| Tuning {
            analogue_gain,
            controls: settings,
            economy,
            ..Tuning::default()
        };
        let default = SpatialConfig::default();
        let default = (default.luma_sigma.to_bits(), default.chroma_sigma.to_bits());
        let sigmas = |frame: &Followed| (frame.luma_sigma.to_bits(), frame.chroma_sigma.to_bits());
        for gain in [1.0, 15.5] {
            let frame = followed_for(&at(gain), true);
            assert_eq!(frame.controls, economy, "economy at {gain}");
            assert_eq!(sigmas(&frame), default, "economy at {gain}");
        }
        let calm = followed_for(&at(2.0), false);
        assert_eq!(calm.controls, settings);
        assert_eq!(sigmas(&calm), default);
        let dim = followed_for(&at(15.5), false);
        assert_eq!(
            dim.controls.sharpness.to_bits(),
            settings.sharpness.to_bits()
        );
        assert!(f32::from_bits(sigmas(&dim).0) > f32::from_bits(default.0));
        assert!(f32::from_bits(sigmas(&dim).1) > f32::from_bits(default.1));
    }

    /// Above 1080p a stream takes the frame on the GPU, the waiting queue
    /// and the kernel's buffers: 6 capture buffers from the IPU6 file's 4,
    /// within the platform range and the capture's slots; the platform
    /// file's count stays at 1080p and below.
    #[test]
    fn above_1080p_the_waiting_queue_has_its_buffers() {
        assert_eq!(ABOVE_1080P_BUFFERS, 6);
        assert!(RAW_BUFFERS.contains(&ABOVE_1080P_BUFFERS));
        assert!(usize::try_from(ABOVE_1080P_BUFFERS).unwrap() <= MAX_SLOTS);
        for size in [(3852, 2176), (3840, 2160), (1928, 1088)] {
            assert_eq!(capture_buffers(4, size), 6, "{size:?}");
        }
        for size in [(1920, 1080), (1280, 720), (640, 480)] {
            assert_eq!(capture_buffers(4, size), 4, "{size:?}");
            assert_eq!(capture_buffers(3, size), 3, "{size:?}");
        }
    }

    /// The bench's 3852x2176 frames against the 35 ms period:
    /// one 78.3 ms frame after 26.2 ms ones stays under the period (the
    /// queue absorbs it); 48.6 ms frames pass it from the fourth on.
    #[test]
    fn the_gpu_mean_passes_the_period_only_when_the_gpu_cannot_catch_up() {
        let period = 35.0e6;
        let mut mean = None;
        for _ in 0..30 {
            mean = Some(gpu_mean(mean, 26.2e6));
        }
        let spike = gpu_mean(mean, 78.3e6);
        assert!(spike < period, "{spike}");
        let after = gpu_mean(Some(spike), 26.2e6);
        assert!(after < spike, "{after}");
        let mut busy = mean;
        let passed = (1..=30).find(|_| {
            busy = Some(gpu_mean(busy, 48.6e6));
            busy.is_some_and(|ns| ns > period)
        });
        assert_eq!(passed, Some(4));
        assert_eq!(gpu_mean(None, 50.4e6).to_bits(), 50.4e6_f64.to_bits());
    }
}
