//! The timing harness of S6, written for any pass so that the ISP reruns it
//! unchanged: a stream of frames through a [`TimedPass`], each frame timed
//! from the CPU's side and from the GPU's, on one clock (CLOCK_MONOTONIC).
//!
//! A stream is [`WARM_UP_FRAMES`] frames, recorded apart, then
//! [`RECORDED_FRAMES`] recorded ones. Per frame:
//! - the pass's producer writes the frame into its slot; `ready` is when it
//!   returns (in the stack: when the capture buffer is dequeued);
//! - the pass submits; `vkQueueSubmit2` returning ends the submit path (P16's
//!   "submit-path CPU" time is ready to that point);
//! - the completion sync_file joins the stream's epoll set and the thread
//!   sleeps in `epoll_wait`, no timeout, until it is readable; the kernel's
//!   signal time of the fence is read afterwards;
//! - the two GPU timestamps around the pass's work are unwrapped and placed
//!   on CLOCK_MONOTONIC by the stream's [`GpuTimeline`], calibrated before the
//!   first frame, every [`CALIBRATION_INTERVAL_FRAMES`] frames (counted in
//!   frames, never on a timer) and once after the last. Each calibration
//!   point is [`CALIBRATION_SAMPLES`] calibrations back to back, taken
//!   between two frames (the queue idle), the smallest maxDeviation kept;
//! - each calibration point has an in-flight twin ([`InFlightProbe`]): as
//!   many calibrations taken just after the submission of the frame next to
//!   it (the one that follows it; for the closing point, the last frame),
//!   recorded beside the idle one and never used to place a frame.
//!
//! When the caller asks for it ([`ClockSampling`]), a separate process
//! reads the GT's clock every few milliseconds beside the stream
//! ([`crate::ledger::ClockSampler`]); its reads are joined afterwards on the
//! recorded frames' GPU intervals ([`WorkClock`]). The bench thread reads no
//! clock: a single read after the submission caught the GT ramping out of
//! RC6 and under-read the clock inside the work by 1.2-1.6×.
//!
//! **The resource ledger** ([`crate::ledger`]) records what each frame costs
//! the machine. A frame's interval runs from its start (before its
//! calibration, if one is due, and before its tick) to the next frame's
//! start, the last one to a closing point taken before the closing
//! calibration. At each start: the process's CPU time (every thread), our
//! DRM clients' render-engine time (the previous frame has completed, so
//! our context is idle), and every [`WINDOW_FRAMES`] frames the process's
//! memory, the GT's RC6 residency and the threads' context switches, every
//! [`THERMAL_FRAMES`] the package temperature and fan speeds. The bench
//! thread's CPU time is also read around produce + submit and around the
//! completion. The ledger's own reads, the calibrations and in-flight
//! probes (harness work) and the pass's check against the CPU reference
//! (bench work) are each bracketed with the thread's CPU clock and recorded
//! apart ([`FrameCost`]), so a frame's own CPU time is its interval's
//! process CPU time minus both. The reads never block, so they add no
//! wake-up; they run between frames or right after the submission, never
//! inside the GPU's work. The stream also records VmHWM after resetting it
//! at the stream's start, the device's allocations after the first frame,
//! and the CLOCK_BOOTTIME − CLOCK_MONOTONIC gap (a suspend inside the run
//! grows it). [`ResourceUse`] sums a stream up.
//!
//! Two cadences ([`Cadence`]): back to back, the next frame produced as soon
//! as the previous one completes; or paced by a periodic timerfd in the same
//! epoll set, standing in for the sensor's frame clock. A paced frame starts
//! at the latest tick not yet used; ticks that expire while a frame is in
//! flight, and ticks never used, are counted.
//!
//! [`check_stream`] judges a stream on S6's four conditions ([`CONDITIONS`]):
//! every planned frame recorded; every result equal to the CPU reference;
//! timestamps unwrapped and in order, a replay of the stream with the counter
//! shifted so that it wraps mid-stream placing every frame at the same time;
//! the calibrations taken on schedule, each sample's maxDeviation recorded.
//! It also measures, without judging, where each frame's mapped GPU times
//! fall against its CPU bracket, ready time to the fence's signal time
//! ([`BracketMeasure`]): on ANV a calibration's error is not bounded by its
//! maxDeviation (S6's first run), so a frame can be placed outside its
//! bracket while its timestamps are right.

use std::os::fd::AsFd;

use anyhow::{ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    tick_difference, Anchor, Calibration, CalibrationSet, ComputeDevice, GpuError, GpuTicks,
    GpuTimeline, ImportKind, InFlight, QueueState, CALIBRATION_INTERVAL_FRAMES,
    CALIBRATION_SAMPLES,
};
use hyprnux_camera_stack_uapi::{
    boottime_ns, monotonic_ns, process_cpu_ns, thread_cpu_ns, EventSet, FrameClock,
};
use serde::Serialize;

use crate::ledger::{
    reset_peak_rss, tasks, ClientTotals, ClockSampler, ClockSampling, ClockTrace, Ledger,
    ProcStatus, SamplerCost, TaskCounts, Thermal, Window, WorkClock,
};
use crate::s1::Percentiles;
use crate::s4::Gate;

/// Frames run before the recorded ones.
pub const WARM_UP_FRAMES: u64 = 50;
/// Frames recorded per stream.
pub const RECORDED_FRAMES: u64 = 300;
/// The sensor's frame period at VBLANK 324: 35.0 ms, 28.57 fps.
pub const SENSOR_PERIOD_NS: u64 = 35_000_000;
/// The recorded frame before which the wrap replay makes the counter wrap.
pub const REPLAY_WRAP_FRAME: u64 = 150;
/// Added to every bracket allowance: the CPU reads of CLOCK_MONOTONIC
/// around the submission and the kernel's dating of the fence are not
/// instantaneous.
pub const BRACKET_SLACK_NS: i64 = 1_000;
/// The ledger reads memory, RC6 and context switches every this many
/// frames, counted in frames, never on a timer.
pub const WINDOW_FRAMES: u64 = 30;
/// The ledger reads the package temperature and the fans every this many
/// frames.
pub const THERMAL_FRAMES: u64 = 300;
/// The recorded frame from which the anonymous RSS must stay flat (G4).
pub const RSS_FLAT_FROM_FRAME: u64 = 300;

/// S6's pass conditions, by gate name.
pub const RECORDS: &str = "records";
pub const EQUAL: &str = "equal to the CPU reference";
pub const MONOTONIC: &str = "timestamps unwrapped and monotonic";
pub const CALIBRATED: &str = "calibrations on schedule, maxDeviation recorded";
/// The four, in report order: a stream passes when all four hold. The
/// bracket is a measure, not one of them.
pub const CONDITIONS: [&str; 4] = [RECORDS, EQUAL, MONOTONIC, CALIBRATED];

const FENCE_TOKEN: u64 = 1;
const CLOCK_TOKEN: u64 = 2;

/// What the timing reads, and what it does not.
pub const TIMING_NOTE: &str = "CLOCK_MONOTONIC throughout: CPU times read by the bench thread \
     (pinned), the fence's signal time as the kernel dated it, GPU timestamps unwrapped and mapped \
     through the stream's calibrations; one machine with a desktop session running (see the GT \
     frequency and loadavg); the single Intel queue is shared with the compositor";

/// A pass the harness can time: a ring of slots, a producer, a submission
/// and a completion judged against the CPU reference.
pub trait TimedPass {
    /// Slots in the ring; frame k uses slot k % slots.
    fn slots(&self) -> usize;
    /// Writes the next frame into `slot`; the frame is ready to submit when
    /// this returns.
    fn produce(&mut self, slot: usize) -> Result<()>;
    /// Submits the frame of `slot`.
    fn submit(&mut self, slot: usize) -> Result<InFlight>;
    /// Completes `in_flight` (its sync_file, if any, is already readable)
    /// and compares the results with the CPU reference of `slot`'s frame.
    fn complete(&mut self, slot: usize, in_flight: InFlight) -> Result<TimedOutcome>;
}

/// What a completed frame hands to the harness.
#[derive(Debug, Clone, Copy)]
pub struct TimedOutcome {
    pub ticks: Option<GpuTicks>,
    pub signalled_ns: Option<u64>,
    /// Units of the result compared with the CPU reference (lines, for the
    /// line-sums stand-in), and those equal.
    pub units_compared: u64,
    pub units_equal: u64,
    /// The bench thread's CPU time spent comparing with the CPU reference:
    /// bench work, left out of the frame's CPU cost.
    pub check_cpu_ns: u64,
}

/// When frames start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Cadence {
    /// The next frame is produced as soon as the previous one completes.
    BackToBack,
    /// A frame starts at a tick of a periodic CLOCK_MONOTONIC timerfd.
    Paced { period_ns: u64 },
}

impl Cadence {
    pub fn name(self) -> &'static str {
        match self {
            Self::BackToBack => "back-to-back",
            Self::Paced { .. } => "paced",
        }
    }
}

/// The frames of one stream and their cadence.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct StreamPlan {
    pub cadence: Cadence,
    pub warm_up: u64,
    pub recorded: u64,
}

impl StreamPlan {
    /// [`WARM_UP_FRAMES`] then [`RECORDED_FRAMES`] at `cadence`.
    pub fn standard(cadence: Cadence) -> Self {
        Self {
            cadence,
            warm_up: WARM_UP_FRAMES,
            recorded: RECORDED_FRAMES,
        }
    }

    pub fn total(&self) -> u64 {
        self.warm_up + self.recorded
    }

    /// The calibrations a complete stream takes: before frame 0, before
    /// every multiple of [`CALIBRATION_INTERVAL_FRAMES`] after it, and once
    /// after the last frame.
    pub fn calibration_frames(&self) -> Vec<u64> {
        let total = self.total();
        (0..total)
            .step_by(CALIBRATION_INTERVAL_FRAMES as usize)
            .chain([total])
            .collect()
    }
}

/// The tick a paced frame started at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct TickUse {
    /// Ticks are counted from 0, the first expiry.
    pub index: u64,
    pub due_ns: u64,
    /// When the bench thread saw it: woken by it, or, when it had expired
    /// during the previous frame, when that frame was done.
    pub observed_ns: u64,
    /// Ticks that expired after the previous frame's tick and before this
    /// one, never used.
    pub missed_before: u64,
}

/// A frame's GPU timestamps, unwrapped and placed on CLOCK_MONOTONIC.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Placed {
    pub extended_begin: u64,
    pub extended_end: u64,
    pub begin_ns: i64,
    pub end_ns: i64,
}

/// One frame of a stream, as measured.
#[derive(Debug, Clone, Serialize)]
pub struct FrameRecord {
    /// Counted from 0 in the stream; the first [`StreamPlan::warm_up`] are
    /// warm-up frames.
    pub frame: u64,
    pub recorded: bool,
    pub slot: usize,
    pub ready_ns: u64,
    pub queue_submitted_ns: u64,
    pub submit_returned_ns: u64,
    /// When `epoll_wait` returned with the sync_file readable; `None` when
    /// the completion had no sync_file to wait on.
    pub woke_ns: Option<u64>,
    pub completed_ns: u64,
    pub signalled_ns: Option<u64>,
    pub ticks: Option<GpuTicks>,
    pub placed: Option<Placed>,
    /// The calibration the frame was placed through (index into the
    /// stream's anchors).
    pub anchor: usize,
    pub units_compared: u64,
    pub units_equal: u64,
    pub tick: Option<TickUse>,
    /// Ticks that expired while the frame was in flight.
    pub ticks_while_busy: u64,
    /// An in-flight calibration set was taken between the frame's
    /// submission and the wait for its completion (its wake time includes
    /// it; its CPU-side submit path and its GPU and signal times do not).
    pub in_flight_probe: bool,
    pub cost: FrameCost,
}

/// The resource ledger's reads of one frame (see the module
/// documentation). CPU times in ns.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct FrameCost {
    /// CLOCK_MONOTONIC and the process's CPU time (every thread) at the
    /// frame's start.
    pub start_ns: u64,
    pub process_cpu_ns: u64,
    /// Our DRM clients' render-engine busy time at the frame's start.
    pub own_render_ns: Option<u64>,
    /// The bench thread's CPU time over produce and submit, and from its
    /// wake-up to the frame completed (the check excluded).
    pub submit_cpu_ns: u64,
    pub complete_cpu_ns: u64,
    /// The check against the CPU reference ([`TimedOutcome::check_cpu_ns`]).
    pub check_cpu_ns: u64,
    /// The harness's own work in the frame's interval: the ledger's reads,
    /// the calibration and the in-flight probe.
    pub harness_cpu_ns: u64,
}

/// The ledger's closing point, after the last frame.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct LedgerEnd {
    pub at_ns: u64,
    pub process_cpu_ns: u64,
    pub own: ClientTotals,
    /// VmHWM, in KiB, since the reset at the stream's start.
    pub peak_rss_kib: Option<u64>,
}

/// What the ledger recorded over a stream besides its frames.
#[derive(Debug, Clone, Default, Serialize)]
pub struct StreamLedger {
    /// VmHWM was reset to the current RSS before the first frame (`5` into
    /// `/proc/self/clear_refs`).
    pub peak_reset: bool,
    /// Every [`WINDOW_FRAMES`] frames from frame 0, the first before any
    /// frame ran.
    pub windows: Vec<Window>,
    /// Before the first frame (cooling states too), every
    /// [`THERMAL_FRAMES`] frames, and after the last (cooling states too).
    pub thermal: Vec<Thermal>,
    /// Our threads at the first recorded frame's start, and at the end.
    pub tasks_recorded: Vec<TaskCounts>,
    pub tasks_end: Vec<TaskCounts>,
    pub own_start: ClientTotals,
    pub end: Option<LedgerEnd>,
    /// The device's allocations and imports after the first frame
    /// completed, up to the end.
    pub allocations_after_first_frame: Option<u64>,
    /// The CLOCK_BOOTTIME − CLOCK_MONOTONIC gap's growth over the stream:
    /// the time the system was suspended inside it.
    pub suspended_ns: u64,
    /// `gt_RP0_freq_mhz` and `gt_RPn_freq_mhz`, the GT's highest clock and
    /// its lowest while it runs.
    pub rp0_mhz: Option<u32>,
    pub rpn_mhz: Option<u32>,
    pub throttle_start: Option<String>,
    pub throttle_end: Option<String>,
}

impl FrameRecord {
    pub fn equal(&self) -> bool {
        self.units_compared > 0 && self.units_equal == self.units_compared
    }

    /// Ready to `vkQueueSubmit2` returned.
    pub fn submit_path_us(&self) -> f64 {
        span_us(self.queue_submitted_ns, self.ready_ns)
    }

    /// Ready to the fence's signal: the frame's wall time through the
    /// sync_file.
    pub fn wall_us(&self) -> Option<f64> {
        self.signalled_ns.map(|at| span_us(at, self.ready_ns))
    }

    /// Between the two timestamps, at the nominal tick period.
    pub fn gpu_us(&self, period_ns: f64) -> Option<f64> {
        self.placed.map(|placed| {
            (placed.extended_end as f64 - placed.extended_begin as f64) * period_ns / 1e3
        })
    }
}

/// `later - earlier`, two CLOCK_MONOTONIC times in ns, in µs (negative when
/// `later` is earlier).
fn span_us(later: u64, earlier: u64) -> f64 {
    (i128::from(later) - i128::from(earlier)) as f64 / 1e3
}

/// One stream, as run: its frames and its calibrations, and the error that
/// ended it early, if one did.
#[derive(Debug, Clone)]
pub struct StreamRun {
    pub plan: StreamPlan,
    pub valid_bits: u32,
    pub period_ns: f64,
    pub frames: Vec<FrameRecord>,
    pub anchors: Vec<Anchor>,
    pub probes: Vec<InFlightProbe>,
    pub ledger: StreamLedger,
    /// The dense clock reads beside the stream, when it was sampled.
    pub clock: Option<ClockTrace>,
    pub error: Option<String>,
}

/// A calibration set taken while one of the stream's frames was in flight,
/// beside the scheduled (idle) calibration point next to it: whether the
/// queue's state changes a calibration, recorded, not judged, and never used
/// to place a frame.
#[derive(Debug, Clone, Serialize)]
pub struct InFlightProbe {
    /// The frame in flight: its submission had returned and its completion
    /// was not yet waited for.
    pub frame: u64,
    pub set: CalibrationSet,
    /// The idle calibration point it is compared with (index into the
    /// stream's anchors): the one taken just before the frame or, for the
    /// stream's last frame, just after it; `None` when the stream ended
    /// first.
    pub anchor: Option<usize>,
    /// The samples placed against the frame's own GPU timestamps on the
    /// counter: before its begin (queued), up to its end (running), after
    /// its end (done). All 0 when the frame has no timestamps.
    pub samples_queued: u32,
    pub samples_running: u32,
    pub samples_done: u32,
    /// The kept in-flight sample's offset from the idle point's kept sample
    /// ([`GpuTimeline::offset_ns`]), in ns: positive when the in-flight
    /// calibration places GPU times later.
    pub offset_from_idle_ns: Option<i64>,
    /// The frame's GPU times against its CPU bracket, mapped through the
    /// in-flight set's kept sample, and through the idle point's.
    pub margins_in_flight: Option<Margins>,
    pub margins_idle: Option<Margins>,
}

impl InFlightProbe {
    /// A probe of `frame`, its comparison not yet made.
    fn taken(frame: u64, set: CalibrationSet) -> Self {
        Self {
            frame,
            set,
            anchor: None,
            samples_queued: 0,
            samples_running: 0,
            samples_done: 0,
            offset_from_idle_ns: None,
            margins_in_flight: None,
            margins_idle: None,
        }
    }
}

/// A frame's mapped GPU times against its CPU bracket, in ns: negative is
/// outside.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Margins {
    /// The mapped GPU begin minus the CPU's ready time.
    pub begin_ns: i64,
    /// The fence's signal time minus the mapped GPU end.
    pub end_ns: i64,
}

impl Margins {
    /// How far outside its bracket the frame lies, in ns; 0 when inside.
    pub fn excursion_ns(&self) -> i64 {
        self.begin_ns
            .saturating_neg()
            .max(self.end_ns.saturating_neg())
            .max(0)
    }
}

/// Runs one stream of `plan` through `pass` on `device`, its resource
/// ledger read through `ledger` (opened on `device`), its GT clock sampled
/// beside it when `clock` says how. A failure ends the stream and is
/// recorded in it, with the frames run so far.
pub fn run_stream(
    device: &ComputeDevice<'_>,
    pass: &mut dyn TimedPass,
    plan: StreamPlan,
    ledger: &Ledger,
    clock: Option<&ClockSampling>,
) -> StreamRun {
    let facts = device.facts();
    let mut run = StreamRun {
        plan,
        valid_bits: facts.timestamp_valid_bits,
        period_ns: f64::from(facts.timestamp_period_ns),
        frames: Vec::new(),
        anchors: Vec::new(),
        probes: Vec::new(),
        ledger: StreamLedger::default(),
        clock: None,
        error: None,
    };
    let outcome = clock
        .map(ClockSampler::start)
        .transpose()
        .and_then(|sampler| {
            let mut timeline = GpuTimeline::new(run.valid_bits, run.period_ns)?;
            let result = stream_loop(device, pass, plan, ledger, &mut timeline, &mut run);
            run.anchors = timeline.anchors().to_vec();
            finish_probes(&timeline, &mut run);
            run.clock = sampler.map(ClockSampler::finish).transpose()?;
            result
        });
    if let Err(error) = outcome {
        run.error = Some(format!("{error:#}"));
    }
    run
}

fn stream_loop(
    device: &ComputeDevice<'_>,
    pass: &mut dyn TimedPass,
    plan: StreamPlan,
    ledger: &Ledger,
    timeline: &mut GpuTimeline,
    run: &mut StreamRun,
) -> Result<()> {
    let slots = pass.slots();
    ensure!(slots > 0, "a timed pass needs at least one slot");
    let events = EventSet::new()?;
    let clock = match plan.cadence {
        Cadence::BackToBack => None,
        Cadence::Paced { period_ns } => Some(FrameClock::start(period_ns)?),
    };
    if let Some(clock) = &clock {
        events.add(clock.as_fd(), CLOCK_TOKEN)?;
    }
    let mut ready = Vec::new();
    // Expiries read so far; ticks 0..expirations have expired.
    let mut expirations = 0u64;
    let mut used_tick: Option<u64> = None;
    run.frames.reserve(usize::try_from(plan.total())?);
    let boot_gap = || boottime_ns().saturating_sub(monotonic_ns());
    let gap_at_start = boot_gap();
    let book = &mut run.ledger;
    book.peak_reset = reset_peak_rss();
    book.rp0_mhz = ledger.rp0_mhz();
    book.rpn_mhz = ledger.rpn_mhz();
    book.throttle_start = ledger.throttle();
    book.own_start = ledger.own();
    book.thermal.push(ledger.thermal(true));
    let mut first_frame_ledger = None;
    for frame in 0..plan.total() {
        // Between two frames: the previous one has completed.
        let start_ns = monotonic_ns();
        let process_cpu_ns = process_cpu_ns();
        let harness_start = thread_cpu_ns();
        let own_render_ns = ledger.own().render_ns;
        if frame % WINDOW_FRAMES == 0 {
            run.ledger.windows.push(ledger.window(frame));
        }
        if frame % THERMAL_FRAMES == 0 && frame > 0 {
            run.ledger.thermal.push(ledger.thermal(false));
        }
        if frame == plan.warm_up {
            run.ledger.tasks_recorded = tasks();
        }
        let calibrating = timeline.calibration_due(frame);
        if calibrating {
            let set = calibration_set(device, timeline, QueueState::Idle)?;
            timeline.add_calibration_set(frame, set)?;
        }
        let mut harness_cpu_ns = thread_cpu_ns().saturating_sub(harness_start);
        // The in-flight twin of the point just taken, or of the closing one.
        let probing = calibrating || frame + 1 == plan.total();
        let slot = usize::try_from(frame % slots as u64)?;
        let tick = match &clock {
            None => None,
            Some(clock) => {
                let next = used_tick.map_or(0, |used| used + 1);
                while expirations <= next {
                    events.wait(&mut ready)?;
                    if ready.contains(&CLOCK_TOKEN) {
                        expirations += clock.take_expirations()?;
                    }
                }
                let index = expirations - 1;
                used_tick = Some(index);
                Some(TickUse {
                    index,
                    due_ns: clock.expiry_ns(index),
                    observed_ns: monotonic_ns(),
                    missed_before: index - next,
                })
            }
        };

        let produce_cpu_ns = thread_cpu_ns();
        pass.produce(slot).context("producing the frame")?;
        let ready_ns = monotonic_ns();
        let in_flight = pass.submit(slot).context("submitting the frame")?;
        let submit_returned_ns = monotonic_ns();
        let submitted_cpu_ns = thread_cpu_ns();
        let queue_submitted_ns = in_flight.queue_submitted_ns();
        if probing {
            let set = calibration_set(device, timeline, QueueState::InFlight)?;
            run.probes.push(InFlightProbe::taken(frame, set));
        }
        harness_cpu_ns += thread_cpu_ns().saturating_sub(submitted_cpu_ns);
        let mut ticks_while_busy = 0;
        let woke_ns = match in_flight.sync_file() {
            None => None,
            Some(sync_file) => {
                events.add(sync_file.as_fd(), FENCE_TOKEN)?;
                let woke = loop {
                    events.wait(&mut ready)?;
                    if let Some(clock) = &clock {
                        if ready.contains(&CLOCK_TOKEN) {
                            let expired = clock.take_expirations()?;
                            expirations += expired;
                            ticks_while_busy += expired;
                        }
                    }
                    if ready.contains(&FENCE_TOKEN) {
                        break monotonic_ns();
                    }
                };
                events.remove(sync_file.as_fd())?;
                Some(woke)
            }
        };
        let woke_cpu_ns = thread_cpu_ns();
        let outcome = pass
            .complete(slot, in_flight)
            .context("completing the frame")?;
        let completed_ns = monotonic_ns();
        let completed_cpu_ns = thread_cpu_ns();
        if frame == 0 {
            first_frame_ledger = Some(device.ledger());
        }
        let placed = outcome
            .ticks
            .map(|ticks| place(timeline, ticks, queue_submitted_ns))
            .transpose()?;
        run.frames.push(FrameRecord {
            frame,
            recorded: frame >= plan.warm_up,
            slot,
            ready_ns,
            queue_submitted_ns,
            submit_returned_ns,
            woke_ns,
            completed_ns,
            signalled_ns: outcome.signalled_ns,
            ticks: outcome.ticks,
            placed,
            anchor: timeline.anchors().len().saturating_sub(1),
            units_compared: outcome.units_compared,
            units_equal: outcome.units_equal,
            tick,
            ticks_while_busy,
            in_flight_probe: probing,
            cost: FrameCost {
                start_ns,
                process_cpu_ns,
                own_render_ns,
                submit_cpu_ns: submitted_cpu_ns.saturating_sub(produce_cpu_ns),
                complete_cpu_ns: completed_cpu_ns
                    .saturating_sub(woke_cpu_ns)
                    .saturating_sub(outcome.check_cpu_ns),
                check_cpu_ns: outcome.check_cpu_ns,
                harness_cpu_ns,
            },
        });
    }
    let (at_ns, process_cpu_ns) = (monotonic_ns(), process_cpu_ns());
    let own = ledger.own();
    let last = ledger.window(plan.total());
    let book = &mut run.ledger;
    book.end = Some(LedgerEnd {
        at_ns,
        process_cpu_ns,
        own,
        peak_rss_kib: last.status.map(|s| s.vm_hwm_kib),
    });
    book.windows.push(last);
    book.tasks_end = tasks();
    book.thermal.push(ledger.thermal(true));
    book.throttle_end = ledger.throttle();
    book.suspended_ns = boot_gap().saturating_sub(gap_at_start);
    book.allocations_after_first_frame = first_frame_ledger.map(|first| {
        let now = device.ledger();
        now.owned_since(&first).len() as u64
            + now.imports_since(&first, ImportKind::DmaBuf)
            + now.imports_since(&first, ImportKind::HostPointer)
    });
    let set = calibration_set(device, timeline, QueueState::Idle)?;
    timeline.add_calibration_set(plan.total(), set)?;
    if let Some(clock) = &clock {
        events.remove(clock.as_fd())?;
    }
    Ok(())
}

/// [`CALIBRATION_SAMPLES`] calibrations of `device`, back to back, as a set
/// of `timeline`'s.
fn calibration_set(
    device: &ComputeDevice<'_>,
    timeline: &GpuTimeline,
    queue: QueueState,
) -> Result<CalibrationSet> {
    let calibrations = (0..CALIBRATION_SAMPLES)
        .map(|_| device.calibrate())
        .collect::<Result<Vec<_>, _>>()?;
    Ok(timeline.calibration_set(queue, &calibrations)?)
}

/// Pairs each probe of `run` with its idle calibration point and its frame,
/// once the stream's frames and anchors are known.
fn finish_probes(timeline: &GpuTimeline, run: &mut StreamRun) {
    let bits = run.valid_bits;
    for probe in &mut run.probes {
        probe.anchor = run
            .anchors
            .iter()
            .position(|anchor| anchor.frame == probe.frame)
            .or_else(|| {
                run.anchors
                    .iter()
                    .position(|anchor| anchor.frame == probe.frame + 1)
            });
        let in_flight = probe.set.kept();
        let idle = probe
            .anchor
            .and_then(|index| run.anchors.get(index))
            .map(|anchor| anchor.sampling.kept());
        probe.offset_from_idle_ns = idle.map(|idle| timeline.offset_ns(&in_flight, &idle));
        let Some(frame) = run.frames.iter().find(|frame| frame.frame == probe.frame) else {
            continue;
        };
        let (mut queued, mut running, mut done) = (0, 0, 0);
        if let Some(ticks) = frame.ticks {
            for sample in &probe.set.samples {
                if tick_difference(sample.device_ticks, ticks.begin, bits) < 0 {
                    queued += 1;
                } else if tick_difference(sample.device_ticks, ticks.end, bits) <= 0 {
                    running += 1;
                } else {
                    done += 1;
                }
            }
        }
        probe.samples_queued = queued;
        probe.samples_running = running;
        probe.samples_done = done;
        probe.margins_in_flight = margins_through(timeline, frame, &in_flight);
        probe.margins_idle = idle.and_then(|idle| margins_through(timeline, frame, &idle));
    }
}

/// `frame`'s GPU times mapped through `calibration` alone, against its CPU
/// bracket; `None` without timestamps or a signal time.
fn margins_through(
    timeline: &GpuTimeline,
    frame: &FrameRecord,
    calibration: &Calibration,
) -> Option<Margins> {
    let ticks = frame.ticks?;
    let signalled = frame.signalled_ns?;
    Some(Margins {
        begin_ns: timeline
            .monotonic_through(calibration, ticks.begin)
            .saturating_sub(as_i64(frame.ready_ns)),
        end_ns: as_i64(signalled)
            .saturating_sub(timeline.monotonic_through(calibration, ticks.end)),
    })
}

/// Unwraps `ticks` against `near_ns` (a CPU time close to them) and maps
/// them through the latest anchor of `timeline`.
pub fn place(timeline: &GpuTimeline, ticks: GpuTicks, near_ns: u64) -> Result<Placed, GpuError> {
    let extended_begin = timeline.unwrap(ticks.begin, near_ns)?;
    let extended_end = timeline.unwrap(ticks.end, near_ns)?;
    Ok(Placed {
        extended_begin,
        extended_end,
        begin_ns: timeline.to_monotonic_ns(extended_begin)?,
        end_ns: timeline.to_monotonic_ns(extended_end)?,
    })
}

/// The verdict on one stream, and the bracket measure.
#[derive(Debug, Clone, Serialize)]
pub struct StreamChecks {
    pub frames_planned: u64,
    pub frames_run: u64,
    pub recorded_planned: u64,
    pub recorded_frames: u64,
    /// Recorded frames with GPU ticks placed on the clock and a fence signal
    /// time: what a per-frame record needs.
    pub complete_records: u64,
    /// Frames (warm-up included) whose every result unit equals the CPU
    /// reference.
    pub frames_equal: u64,
    pub units_compared: u64,
    pub units_equal: u64,
    pub timestamps: TimestampCheck,
    pub calibrations: CalibrationCheck,
    pub wrap_replay: WrapReplay,
    /// Recorded, not judged.
    pub bracket: BracketMeasure,
}

/// Unwrapping and order of the stream's timestamps.
#[derive(Debug, Clone, Serialize)]
pub struct TimestampCheck {
    pub frames_placed: u64,
    /// Each placed tick's low bits are the raw tick read.
    pub extended_matches_raw: bool,
    /// Frames whose end tick precedes their begin tick.
    pub begin_after_end: u64,
    /// Frames whose begin tick precedes the previous frame's end tick (the
    /// queue runs one frame at a time, so none should).
    pub overlapping_frames: u64,
    /// Calibrations whose extended ticks are not after the previous one's.
    pub anchors_out_of_order: u64,
    /// Frames placed on the clock before the previous frame's end: a jump
    /// of the mapping at a recalibration (recorded, not a gate).
    pub mapped_order_violations: u64,
    /// Times the extended count crossed a multiple of the wrap during the
    /// stream (a real wrap of the counter).
    pub real_wraps: u64,
}

impl TimestampCheck {
    pub fn monotonic(&self) -> bool {
        self.frames_placed > 0
            && self.extended_matches_raw
            && self.begin_after_end == 0
            && self.overlapping_frames == 0
            && self.anchors_out_of_order == 0
    }
}

/// The calibration points of the stream against their schedule, and their
/// samples.
#[derive(Debug, Clone, Serialize)]
pub struct CalibrationCheck {
    pub expected_at_frames: Vec<u64>,
    pub taken_at_frames: Vec<u64>,
    /// Samples each point takes ([`CALIBRATION_SAMPLES`]).
    pub expected_samples: usize,
    /// Samples taken at each point, in order.
    pub samples_taken: Vec<usize>,
    /// The kept samples' maxDeviation (the anchors').
    pub max_deviation_ns_min: Option<u64>,
    pub max_deviation_ns_max: Option<u64>,
    /// Every sample's maxDeviation.
    pub sample_max_deviation_ns_min: Option<u64>,
    pub sample_max_deviation_ns_max: Option<u64>,
    /// The largest spread within one point, of the samples' maxDeviation and
    /// of where they place the counter.
    pub max_deviation_spread_ns_max: Option<u64>,
    pub offset_spread_ns_max: Option<i64>,
    /// The largest drift of the counter against CLOCK_MONOTONIC between two
    /// calibrations, in ppm and in ns.
    pub max_abs_drift_ppm: Option<f64>,
    pub max_abs_drift_ns: Option<i64>,
}

impl CalibrationCheck {
    pub fn on_schedule(&self) -> bool {
        !self.taken_at_frames.is_empty() && self.taken_at_frames == self.expected_at_frames
    }

    /// On schedule, and every point holds its samples, each with its
    /// maxDeviation.
    pub fn pass(&self) -> bool {
        self.on_schedule()
            && self.samples_taken.len() == self.taken_at_frames.len()
            && self
                .samples_taken
                .iter()
                .all(|&taken| taken == self.expected_samples)
    }
}

/// Each frame's mapped GPU times against its CPU bracket, ready time to the
/// fence's signal time, recorded, not judged.
#[derive(Debug, Clone, Serialize)]
pub struct BracketMeasure {
    pub frames_checked: u64,
    /// Frames whose mapped begin precedes their ready time or whose mapped
    /// end follows their fence's signal.
    pub frames_outside: u64,
    /// Of those, the frames outside by more than their allowance (what the
    /// first run's gate counted).
    pub frames_outside_allowance: u64,
    /// The farthest a frame lay outside its bracket, in µs (0 when none
    /// did).
    pub worst_excursion_us: Option<f64>,
    /// That frame, and its allowance in µs, when one lay outside.
    pub worst_frame: Option<u64>,
    pub worst_allowance_us: Option<f64>,
    /// The allowance over the stream, in µs: both calibrations' maxDeviation
    /// around the frame, the counter's drift over its segment, two ticks and
    /// [`BRACKET_SLACK_NS`].
    pub allowance_us_min: Option<f64>,
    pub allowance_us_max: Option<f64>,
    /// The smallest (begin − ready) and (signal − end), in ns: how close the
    /// mapped GPU times came to the CPU-side bounds (negative: outside).
    pub min_begin_margin_ns: Option<i64>,
    pub min_end_margin_ns: Option<i64>,
}

/// The stream replayed with the counter shifted so that it wraps just
/// before one frame: every frame must map to the same time.
#[derive(Debug, Clone, Serialize)]
pub struct WrapReplay {
    /// The stream frame whose begin tick the shift puts at the wrap (0
    /// after it).
    pub wrap_at_frame: u64,
    /// The shifted counter does wrap within the stream.
    pub wrapped: bool,
    pub frames_compared: u64,
    pub frames_identical: u64,
    pub error: Option<String>,
}

impl WrapReplay {
    pub fn identical(&self) -> bool {
        self.error.is_none()
            && self.wrapped
            && self.frames_compared > 0
            && self.frames_identical == self.frames_compared
    }
}

fn ns_range<T: ToString>(min: Option<T>, max: Option<T>) -> String {
    match (min, max) {
        (Some(min), Some(max)) => format!("{}..{} ns", min.to_string(), max.to_string()),
        _ => "-".to_owned(),
    }
}

impl StreamChecks {
    /// S6's four conditions ([`CONDITIONS`]), in report order.
    pub fn gates(&self) -> Vec<Gate> {
        let recorded = self.recorded_frames == self.recorded_planned
            && self.complete_records == self.recorded_planned
            && self.frames_run == self.frames_planned
            && self.recorded_planned > 0;
        let calibrations = &self.calibrations;
        vec![
            Gate {
                name: RECORDS.into(),
                pass: recorded,
                detail: format!(
                    "{}/{} recorded frames, {} with GPU times and a fence signal time; {}/{} frames \
                     run",
                    self.recorded_frames,
                    self.recorded_planned,
                    self.complete_records,
                    self.frames_run,
                    self.frames_planned
                ),
            },
            Gate {
                name: EQUAL.into(),
                pass: self.frames_run > 0
                    && self.frames_equal == self.frames_run
                    && self.units_compared > 0
                    && self.units_equal == self.units_compared,
                detail: format!(
                    "{}/{} frames, {}/{} units",
                    self.frames_equal, self.frames_run, self.units_equal, self.units_compared
                ),
            },
            Gate {
                name: MONOTONIC.into(),
                pass: self.timestamps.monotonic() && self.wrap_replay.identical(),
                detail: format!(
                    "{} frames placed; low bits match the raw ticks: {}; end before begin {}, \
                     overlapping frames {}, calibrations out of order {} (mapped-order jumps {}, \
                     real wraps {}, recorded); wrap replay before frame {}: wrapped {}, {}/{} \
                     frames identical{}",
                    self.timestamps.frames_placed,
                    self.timestamps.extended_matches_raw,
                    self.timestamps.begin_after_end,
                    self.timestamps.overlapping_frames,
                    self.timestamps.anchors_out_of_order,
                    self.timestamps.mapped_order_violations,
                    self.timestamps.real_wraps,
                    self.wrap_replay.wrap_at_frame,
                    self.wrap_replay.wrapped,
                    self.wrap_replay.frames_identical,
                    self.wrap_replay.frames_compared,
                    self.wrap_replay
                        .error
                        .as_ref()
                        .map(|error| format!(" ({error})"))
                        .unwrap_or_default(),
                ),
            },
            Gate {
                name: CALIBRATED.into(),
                pass: calibrations.pass(),
                detail: format!(
                    "taken before frames {:?} (expected {:?}), samples {:?} (expected {} each); \
                     kept maxDeviation {}, every sample {}; largest spread in one point: \
                     maxDeviation {}, offset {}",
                    calibrations.taken_at_frames,
                    calibrations.expected_at_frames,
                    calibrations.samples_taken,
                    calibrations.expected_samples,
                    ns_range(
                        calibrations.max_deviation_ns_min,
                        calibrations.max_deviation_ns_max
                    ),
                    ns_range(
                        calibrations.sample_max_deviation_ns_min,
                        calibrations.sample_max_deviation_ns_max
                    ),
                    calibrations
                        .max_deviation_spread_ns_max
                        .map_or("-".into(), |ns| format!("{ns} ns")),
                    calibrations
                        .offset_spread_ns_max
                        .map_or("-".into(), |ns| format!("{ns} ns")),
                ),
            },
        ]
    }

    /// All four conditions hold.
    pub fn pass(&self) -> bool {
        self.gates().iter().all(|gate| gate.pass)
    }
}

/// Judges `run` (see the module documentation).
pub fn check_stream(run: &StreamRun) -> StreamChecks {
    let plan = run.plan;
    let frames = &run.frames;
    let recorded: Vec<&FrameRecord> = frames.iter().filter(|frame| frame.recorded).collect();
    StreamChecks {
        frames_planned: plan.total(),
        frames_run: frames.len() as u64,
        recorded_planned: plan.recorded,
        recorded_frames: recorded.len() as u64,
        complete_records: recorded
            .iter()
            .filter(|frame| frame.placed.is_some() && frame.signalled_ns.is_some())
            .count() as u64,
        frames_equal: frames.iter().filter(|frame| frame.equal()).count() as u64,
        units_compared: frames.iter().map(|frame| frame.units_compared).sum(),
        units_equal: frames.iter().map(|frame| frame.units_equal).sum(),
        timestamps: check_timestamps(run),
        calibrations: check_calibrations(run),
        wrap_replay: replay_with_wrap(run, plan.warm_up + REPLAY_WRAP_FRAME),
        bracket: measure_bracket(run),
    }
}

fn mask(valid_bits: u32) -> u64 {
    if valid_bits >= 64 {
        u64::MAX
    } else {
        (1u64 << valid_bits) - 1
    }
}

fn check_timestamps(run: &StreamRun) -> TimestampCheck {
    let mask = mask(run.valid_bits);
    let placed: Vec<(GpuTicks, Placed)> = run
        .frames
        .iter()
        .filter_map(|frame| Some((frame.ticks?, frame.placed?)))
        .collect();
    let extended_matches_raw = !placed.is_empty()
        && placed.iter().all(|(ticks, placed)| {
            placed.extended_begin & mask == ticks.begin && placed.extended_end & mask == ticks.end
        });
    let pairs = || placed.windows(2).map(|pair| (pair[0].1, pair[1].1));
    let wrap_count = |extended: u64| {
        if run.valid_bits >= 64 {
            0
        } else {
            extended >> run.valid_bits
        }
    };
    let mut wraps: Vec<u64> = run
        .anchors
        .iter()
        .map(|anchor| wrap_count(anchor.extended_ticks))
        .chain(
            placed
                .iter()
                .flat_map(|(_, placed)| [placed.extended_begin, placed.extended_end])
                .map(wrap_count),
        )
        .collect();
    wraps.sort_unstable();
    wraps.dedup();
    TimestampCheck {
        frames_placed: placed.len() as u64,
        extended_matches_raw,
        begin_after_end: placed
            .iter()
            .filter(|(_, placed)| placed.extended_end < placed.extended_begin)
            .count() as u64,
        overlapping_frames: pairs()
            .filter(|(previous, next)| next.extended_begin < previous.extended_end)
            .count() as u64,
        anchors_out_of_order: run
            .anchors
            .windows(2)
            .filter(|pair| pair[1].extended_ticks < pair[0].extended_ticks)
            .count() as u64,
        mapped_order_violations: pairs()
            .filter(|(previous, next)| next.begin_ns < previous.end_ns)
            .count() as u64,
        real_wraps: wraps.len().saturating_sub(1) as u64,
    }
}

fn check_calibrations(run: &StreamRun) -> CalibrationCheck {
    let kept = run.anchors.iter().map(|anchor| anchor.max_deviation_ns);
    let samples = run
        .anchors
        .iter()
        .flat_map(|anchor| &anchor.sampling.samples)
        .map(|sample| sample.max_deviation_ns);
    let drift_ppm = run
        .anchors
        .iter()
        .filter_map(|anchor| anchor.drift_ppm)
        .map(f64::abs)
        .max_by(f64::total_cmp);
    CalibrationCheck {
        expected_at_frames: run.plan.calibration_frames(),
        taken_at_frames: run.anchors.iter().map(|anchor| anchor.frame).collect(),
        expected_samples: CALIBRATION_SAMPLES,
        samples_taken: run
            .anchors
            .iter()
            .map(|anchor| anchor.sampling.samples.len())
            .collect(),
        max_deviation_ns_min: kept.clone().min(),
        max_deviation_ns_max: kept.max(),
        sample_max_deviation_ns_min: samples.clone().min(),
        sample_max_deviation_ns_max: samples.max(),
        max_deviation_spread_ns_max: run
            .anchors
            .iter()
            .map(|anchor| anchor.sampling.max_deviation_spread_ns)
            .max(),
        offset_spread_ns_max: run
            .anchors
            .iter()
            .map(|anchor| anchor.sampling.offset_spread_ns)
            .max(),
        max_abs_drift_ppm: drift_ppm,
        max_abs_drift_ns: run
            .anchors
            .iter()
            .filter_map(|anchor| anchor.drift_ns)
            .map(i64::abs)
            .max(),
    }
}

fn measure_bracket(run: &StreamRun) -> BracketMeasure {
    let two_ticks = (2.0 * run.period_ns).ceil() as i64;
    let mut measure = BracketMeasure {
        frames_checked: 0,
        frames_outside: 0,
        frames_outside_allowance: 0,
        worst_excursion_us: None,
        worst_frame: None,
        worst_allowance_us: None,
        allowance_us_min: None,
        allowance_us_max: None,
        min_begin_margin_ns: None,
        min_end_margin_ns: None,
    };
    let mut worst_ns = 0i64;
    let mut allowance_ns: Option<(i64, i64)> = None;
    for frame in &run.frames {
        let (Some(placed), Some(signalled), Some(anchor)) = (
            frame.placed,
            frame.signalled_ns,
            run.anchors.get(frame.anchor),
        ) else {
            continue;
        };
        // The segment's closing calibration bounds the mapping's drift; a
        // stream cut short has none, and its frames get no drift allowance.
        let (next_deviation, drift) = run.anchors.get(frame.anchor + 1).map_or((0, 0), |next| {
            (next.max_deviation_ns, next.drift_ns.unwrap_or(0).abs())
        });
        let allowance = i64::try_from(anchor.max_deviation_ns.saturating_add(next_deviation))
            .unwrap_or(i64::MAX)
            .saturating_add(drift)
            .saturating_add(two_ticks)
            .saturating_add(BRACKET_SLACK_NS);
        let margins = Margins {
            begin_ns: placed.begin_ns.saturating_sub(as_i64(frame.ready_ns)),
            end_ns: as_i64(signalled).saturating_sub(placed.end_ns),
        };
        let excursion = margins.excursion_ns();
        measure.frames_checked += 1;
        if excursion > 0 {
            measure.frames_outside += 1;
        }
        if excursion > allowance {
            measure.frames_outside_allowance += 1;
        }
        if excursion > worst_ns {
            worst_ns = excursion;
            measure.worst_frame = Some(frame.frame);
            measure.worst_allowance_us = Some(allowance as f64 / 1e3);
        }
        allowance_ns = Some(allowance_ns.map_or((allowance, allowance), |(min, max)| {
            (min.min(allowance), max.max(allowance))
        }));
        measure.min_begin_margin_ns = Some(
            measure
                .min_begin_margin_ns
                .map_or(margins.begin_ns, |min| min.min(margins.begin_ns)),
        );
        measure.min_end_margin_ns = Some(
            measure
                .min_end_margin_ns
                .map_or(margins.end_ns, |min| min.min(margins.end_ns)),
        );
    }
    if measure.frames_checked > 0 {
        measure.worst_excursion_us = Some(worst_ns as f64 / 1e3);
    }
    if let Some((min, max)) = allowance_ns {
        measure.allowance_us_min = Some(min as f64 / 1e3);
        measure.allowance_us_max = Some(max as f64 / 1e3);
    }
    measure
}

fn as_i64(ns: u64) -> i64 {
    i64::try_from(ns).unwrap_or(i64::MAX)
}

/// Replays the stream's calibrations and frames, in the order the stream
/// met them, through a new timeline with every tick shifted so that the
/// begin tick of `wrap_at_frame` falls on the wrap (0 after it).
pub fn replay_with_wrap(run: &StreamRun, wrap_at_frame: u64) -> WrapReplay {
    let mut replay = WrapReplay {
        wrap_at_frame,
        wrapped: false,
        frames_compared: 0,
        frames_identical: 0,
        error: None,
    };
    if let Err(error) = replay_into(run, wrap_at_frame, &mut replay) {
        replay.error = Some(format!("{error:#}"));
    }
    replay
}

fn replay_into(run: &StreamRun, wrap_at_frame: u64, replay: &mut WrapReplay) -> Result<()> {
    let mask = mask(run.valid_bits);
    let pivot = run
        .frames
        .iter()
        .find(|frame| frame.frame == wrap_at_frame)
        .and_then(|frame| frame.placed)
        .context("the stream has no placed frame to wrap at")?;
    ensure!(
        run.valid_bits < 64,
        "a 64-bit counter does not wrap within a stream"
    );
    let wrap = mask + 1;
    let shift = (wrap - (pivot.extended_begin & mask)) & mask;
    let shifted = |extended: u64| extended.wrapping_add(shift) & mask;
    let mut timeline = GpuTimeline::new(run.valid_bits, run.period_ns)?;
    let mut anchors = run.anchors.iter().peekable();
    let mut previous_raw = None;
    for frame in &run.frames {
        while let Some(anchor) = anchors.next_if(|anchor| anchor.frame <= frame.frame) {
            timeline.add_calibration(
                anchor.frame,
                shifted_calibration(anchor, shifted(anchor.extended_ticks)),
            )?;
        }
        let Some(original) = frame.placed else {
            continue;
        };
        let ticks = GpuTicks {
            begin: shifted(original.extended_begin),
            end: shifted(original.extended_end),
        };
        if let Some(previous) = previous_raw {
            replay.wrapped |= ticks.begin < previous;
        }
        replay.wrapped |= ticks.end < ticks.begin;
        previous_raw = Some(ticks.end);
        let again = place(&timeline, ticks, frame.queue_submitted_ns)?;
        replay.frames_compared += 1;
        if again.begin_ns == original.begin_ns && again.end_ns == original.end_ns {
            replay.frames_identical += 1;
        }
    }
    Ok(())
}

fn shifted_calibration(anchor: &Anchor, device_ticks: u64) -> Calibration {
    Calibration {
        device_ticks,
        monotonic_ns: anchor.monotonic_ns,
        max_deviation_ns: anchor.max_deviation_ns,
    }
}

/// The timings of a stream's recorded frames, in µs, with the warm-up's
/// apart.
#[derive(Debug, Clone, Serialize)]
pub struct StreamTimings {
    pub note: &'static str,
    /// Ready to `vkQueueSubmit2` returned (P16's submit path).
    pub submit_path_us: Option<Percentiles>,
    /// Ready to the submission call returning, the fence export included.
    pub submit_call_us: Option<Percentiles>,
    /// Between the two GPU timestamps.
    pub gpu_us: Option<Percentiles>,
    /// Ready to the fence's signal: the frame's wall time through the
    /// sync_file.
    pub wall_us: Option<Percentiles>,
    /// Ready to `epoll_wait` returning with the sync_file readable.
    pub wake_us: Option<Percentiles>,
    /// `vkQueueSubmit2` returned to the GPU's begin timestamp.
    pub queue_to_gpu_begin_us: Option<Percentiles>,
    /// The GPU's end timestamp to the fence's signal.
    pub gpu_end_to_signal_us: Option<Percentiles>,
    /// The fence's signal to the bench thread waking.
    pub signal_to_wake_us: Option<Percentiles>,
    /// Waking to the results read and compared.
    pub completion_us: Option<Percentiles>,
    pub warm_up_gpu_us: Option<Percentiles>,
    pub warm_up_wall_us: Option<Percentiles>,
    /// The stream's first frame (a new pipeline, maybe new imports).
    pub first_frame_gpu_us: Option<f64>,
    pub first_frame_wall_us: Option<f64>,
    pub paced: Option<PacedTimings>,
}

/// How a paced stream kept to its clock.
#[derive(Debug, Clone, Serialize)]
pub struct PacedTimings {
    pub period_ns: u64,
    pub ticks_used: u64,
    pub missed_ticks: u64,
    pub ticks_while_busy: u64,
    /// The tick's due time to the bench thread seeing it.
    pub tick_seen_late_us: Option<Percentiles>,
}

impl StreamTimings {
    pub fn of(run: &StreamRun) -> Self {
        let period = run.period_ns;
        let (warm_up, recorded): (Vec<&FrameRecord>, Vec<&FrameRecord>) =
            run.frames.iter().partition(|frame| !frame.recorded);
        let collect = |value: &dyn Fn(&FrameRecord) -> Option<f64>| {
            Percentiles::of(recorded.iter().filter_map(|frame| value(frame)).collect())
        };
        let paced = match run.plan.cadence {
            Cadence::BackToBack => None,
            Cadence::Paced { period_ns } => Some(PacedTimings {
                period_ns,
                ticks_used: run
                    .frames
                    .iter()
                    .filter(|frame| frame.tick.is_some())
                    .count() as u64,
                missed_ticks: run
                    .frames
                    .iter()
                    .filter_map(|frame| frame.tick.map(|tick| tick.missed_before))
                    .sum(),
                ticks_while_busy: run.frames.iter().map(|frame| frame.ticks_while_busy).sum(),
                tick_seen_late_us: Percentiles::of(
                    recorded
                        .iter()
                        .filter_map(|frame| frame.tick)
                        .map(|tick| span_us(tick.observed_ns, tick.due_ns))
                        .collect(),
                ),
            }),
        };
        let first = run.frames.first();
        Self {
            note: TIMING_NOTE,
            submit_path_us: collect(&|frame| Some(frame.submit_path_us())),
            submit_call_us: collect(&|frame| {
                Some(span_us(frame.submit_returned_ns, frame.ready_ns))
            }),
            gpu_us: collect(&|frame| frame.gpu_us(period)),
            wall_us: collect(&FrameRecord::wall_us),
            wake_us: collect(&|frame| frame.woke_ns.map(|at| span_us(at, frame.ready_ns))),
            queue_to_gpu_begin_us: collect(&|frame| {
                frame.placed.map(|placed| {
                    (i128::from(placed.begin_ns) - i128::from(frame.queue_submitted_ns)) as f64
                        / 1e3
                })
            }),
            gpu_end_to_signal_us: collect(&|frame| {
                let placed = frame.placed?;
                let signalled = frame.signalled_ns?;
                Some((i128::from(signalled) - i128::from(placed.end_ns)) as f64 / 1e3)
            }),
            signal_to_wake_us: collect(&|frame| Some(span_us(frame.woke_ns?, frame.signalled_ns?))),
            completion_us: collect(&|frame| {
                frame.woke_ns.map(|woke| span_us(frame.completed_ns, woke))
            }),
            warm_up_gpu_us: Percentiles::of(
                warm_up
                    .iter()
                    .filter_map(|frame| frame.gpu_us(period))
                    .collect(),
            ),
            warm_up_wall_us: Percentiles::of(
                warm_up.iter().filter_map(|frame| frame.wall_us()).collect(),
            ),
            first_frame_gpu_us: first.and_then(|frame| frame.gpu_us(period)),
            first_frame_wall_us: first.and_then(FrameRecord::wall_us),
            paced,
        }
    }
}

/// One of our threads over the recorded frames.
#[derive(Debug, Clone, Serialize)]
pub struct ThreadUse {
    pub tid: u32,
    pub comm: String,
    pub cpu_ms: f64,
    pub voluntary: u64,
    pub involuntary: u64,
}

/// What a stream cost the machine over its recorded frames: from the first
/// recorded frame's start to the ledger's closing point (see the module
/// documentation). Per-frame values in µs.
#[derive(Debug, Clone, Serialize)]
pub struct ResourceUse {
    pub wall_ns: u64,
    /// Our DRM clients' render-engine busy time, and its share of the wall
    /// time.
    pub own_busy_ns: Option<u64>,
    pub busy_fraction: Option<f64>,
    pub own_busy_us: Option<Percentiles>,
    /// The GT clock while our work ran: the dense reads inside the recorded
    /// frames' GPU intervals, when the stream was sampled.
    pub clock: Option<WorkClock>,
    /// The sampler process's own cost (never in our threads' numbers).
    pub sampler: Option<SamplerCost>,
    /// The clock-normalised work W per frame: our busy time × (`clock`'s
    /// mean ÷ RP0), µs at the RP0-equivalent ([`WorkClock::work_at_rp0_us`]),
    /// and its mean.
    pub work_rp0_us: Option<Percentiles>,
    pub work_rp0_mean_us: Option<f64>,
    /// The process's CPU time per frame, every thread, the check and the
    /// harness's work left out.
    pub cpu_us: Option<Percentiles>,
    pub cpu_mean_us: Option<f64>,
    /// The bench thread's part: produce + submit, and wake-up to completed.
    pub submit_cpu_us: Option<Percentiles>,
    pub complete_cpu_us: Option<Percentiles>,
    /// What was left out, per frame.
    pub check_cpu_mean_us: Option<f64>,
    pub harness_cpu_mean_us: Option<f64>,
    /// Context switches per frame over every thread: a voluntary switch is
    /// a sleep, so one wake-up.
    pub voluntary_per_frame: Option<f64>,
    pub involuntary_per_frame: Option<f64>,
    pub threads: Vec<ThreadUse>,
    /// VmRSS before the first frame (just after VmHWM's reset), VmHWM at
    /// the end, in KiB.
    pub post_init_rss_kib: Option<u64>,
    pub peak_rss_kib: Option<u64>,
    pub peak_reset: bool,
    /// VmRSS at recorded frame [`RSS_FLAT_FROM_FRAME`] and the largest
    /// move from it up to the end, then the same for RssAnon, in KiB.
    pub rss_from_kib: Option<u64>,
    pub rss_drift_kib: Option<u64>,
    pub rss_anon_from_kib: Option<u64>,
    pub rss_anon_drift_kib: Option<u64>,
    /// Our DRM clients at the end: memory the kernel counts for them.
    pub own_end: ClientTotals,
    pub allocations_after_first_frame: Option<u64>,
    pub rp0_mhz: Option<u32>,
    /// The whole GT's RC6 residency over the wall time (every client).
    pub rc6_fraction: Option<f64>,
    pub suspended_ns: u64,
    pub thermal: Vec<Thermal>,
    pub throttle_start: Option<String>,
    pub throttle_end: Option<String>,
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

impl ResourceUse {
    pub fn of(run: &StreamRun) -> Self {
        let book = &run.ledger;
        let end = book.end.unwrap_or_default();
        // Each frame with the start of the next one (the closing point for
        // the last): its interval.
        let next = run
            .frames
            .iter()
            .skip(1)
            .map(|f| f.cost)
            .chain(book.end.map(|e| FrameCost {
                start_ns: e.at_ns,
                process_cpu_ns: e.process_cpu_ns,
                own_render_ns: e.own.render_ns,
                ..FrameCost::default()
            }));
        let rows: Vec<(&FrameRecord, FrameCost)> = run
            .frames
            .iter()
            .zip(next)
            .filter(|(frame, _)| frame.recorded)
            .collect();
        let recorded: Vec<(&FrameCost, FrameCost)> = rows
            .iter()
            .map(|&(frame, next)| (&frame.cost, next))
            .collect();
        let us = |ns: u64| ns as f64 / 1e3;
        let clock = run.clock.as_ref().map(|trace| {
            let intervals: Vec<(i64, i64)> = rows
                .iter()
                .filter_map(|(frame, _)| frame.placed.map(|p| (p.begin_ns, p.end_ns)))
                .collect();
            WorkClock::of(trace, &intervals, book.rpn_mhz, book.rp0_mhz)
        });
        let work: Vec<f64> = rows
            .iter()
            .filter_map(|&(frame, next)| {
                let busy = next.own_render_ns?.checked_sub(frame.cost.own_render_ns?)?;
                clock.as_ref()?.work_at_rp0_us(us(busy), book.rp0_mhz?)
            })
            .collect();
        let per_frame = |value: &dyn Fn(&FrameCost, FrameCost) -> Option<f64>| {
            recorded
                .iter()
                .filter_map(|&(cost, next)| value(cost, next))
                .collect::<Vec<f64>>()
        };
        let cpu = per_frame(&|cost, next| {
            Some(us(next
                .process_cpu_ns
                .saturating_sub(cost.process_cpu_ns)
                .saturating_sub(cost.check_cpu_ns)
                .saturating_sub(cost.harness_cpu_ns)))
        });
        let first = recorded.first().map(|(cost, _)| **cost);
        let wall_ns = first.map_or(0, |cost| end.at_ns.saturating_sub(cost.start_ns));
        let own_busy_ns = first
            .and_then(|cost| cost.own_render_ns)
            .zip(end.own.render_ns)
            .map(|(start, end)| end.saturating_sub(start));
        let frames = recorded.len() as u64;
        let threads: Vec<ThreadUse> = book
            .tasks_end
            .iter()
            .map(|now| {
                let was = book.tasks_recorded.iter().find(|t| t.tid == now.tid);
                let since =
                    |field: fn(&TaskCounts) -> u64| field(now).saturating_sub(was.map_or(0, field));
                ThreadUse {
                    tid: now.tid,
                    comm: now.comm.clone(),
                    cpu_ms: since(|t| t.run_ns) as f64 / 1e6,
                    voluntary: since(|t| t.voluntary),
                    involuntary: since(|t| t.involuntary),
                }
            })
            .collect();
        let per_recorded = |total: u64| (frames > 0).then(|| total as f64 / frames as f64);
        let warm_up = run.plan.warm_up;
        let windows = |from: u64| book.windows.iter().filter(move |w| w.frame >= from);
        let rc6 = windows(warm_up)
            .next()
            .zip(book.windows.last())
            .and_then(|(a, b)| {
                let ms = b.rc6_ms?.checked_sub(a.rc6_ms?)?;
                let wall = b.at_ns.checked_sub(a.at_ns).filter(|&ns| ns > 0)?;
                Some(ms as f64 * 1e6 / wall as f64)
            });
        let flat = |field: fn(&ProcStatus) -> u64| {
            let read = |w: &Window| w.status.as_ref().map(field);
            let from = windows(warm_up + RSS_FLAT_FROM_FRAME).next().and_then(read);
            let drift = from.map(|from| {
                windows(warm_up + RSS_FLAT_FROM_FRAME)
                    .filter_map(read)
                    .map(|kib| kib.abs_diff(from))
                    .max()
                    .unwrap_or(0)
            });
            (from, drift)
        };
        let (rss_from_kib, rss_drift_kib) = flat(|s| s.vm_rss_kib);
        let (rss_anon_from_kib, rss_anon_drift_kib) = flat(|s| s.rss_anon_kib);
        Self {
            wall_ns,
            own_busy_ns,
            busy_fraction: own_busy_ns
                .filter(|_| wall_ns > 0)
                .map(|busy| busy as f64 / wall_ns as f64),
            own_busy_us: Percentiles::of(per_frame(&|cost, next| {
                Some(us(next.own_render_ns?.saturating_sub(cost.own_render_ns?)))
            })),
            clock,
            sampler: run.clock.as_ref().map(|trace| trace.cost),
            work_rp0_mean_us: mean(&work),
            work_rp0_us: Percentiles::of(work),
            cpu_mean_us: mean(&cpu),
            cpu_us: Percentiles::of(cpu),
            submit_cpu_us: Percentiles::of(per_frame(&|cost, _| Some(us(cost.submit_cpu_ns)))),
            complete_cpu_us: Percentiles::of(per_frame(&|cost, _| Some(us(cost.complete_cpu_ns)))),
            check_cpu_mean_us: mean(&per_frame(&|cost, _| Some(us(cost.check_cpu_ns)))),
            harness_cpu_mean_us: mean(&per_frame(&|cost, _| Some(us(cost.harness_cpu_ns)))),
            voluntary_per_frame: per_recorded(threads.iter().map(|t| t.voluntary).sum()),
            involuntary_per_frame: per_recorded(threads.iter().map(|t| t.involuntary).sum()),
            threads,
            post_init_rss_kib: book
                .windows
                .first()
                .and_then(|w| w.status)
                .map(|s| s.vm_rss_kib),
            peak_rss_kib: end.peak_rss_kib,
            peak_reset: book.peak_reset,
            rss_from_kib,
            rss_drift_kib,
            rss_anon_from_kib,
            rss_anon_drift_kib,
            own_end: end.own,
            allocations_after_first_frame: book.allocations_after_first_frame,
            rp0_mhz: book.rp0_mhz,
            rc6_fraction: rc6,
            suspended_ns: book.suspended_ns,
            thermal: book.thermal.clone(),
            throttle_start: book.throttle_start.clone(),
            throttle_end: book.throttle_end.clone(),
        }
    }
}

/// The columns of [`frame_row`], tab-separated.
pub const FRAME_COLUMNS: &str = "stream\tframe\trecorded\tslot\tready_ns\tqueue_submitted_ns\t\
     submit_returned_ns\tsignalled_ns\twoke_ns\tcompleted_ns\traw_begin\traw_end\textended_begin\t\
     extended_end\tgpu_begin_ns\tgpu_end_ns\tanchor\tunits_compared\tunits_equal\t\
     tick_index\ttick_due_ns\ttick_observed_ns\tmissed_ticks\tticks_while_busy\tsubmit_path_us\t\
     gpu_us\twall_us\tin_flight_probe\tstart_ns\tprocess_cpu_ns\town_render_ns\tsubmit_cpu_ns\t\
     complete_cpu_ns\tcheck_cpu_ns\tharness_cpu_ns";

/// One frame as a tab-separated row of [`FRAME_COLUMNS`]; a missing value
/// is `-`.
pub fn frame_row(stream: &str, frame: &FrameRecord, period_ns: f64) -> String {
    fn cell<T: ToString>(value: Option<T>) -> String {
        value.map_or_else(|| "-".to_owned(), |value| value.to_string())
    }
    let placed = frame.placed;
    let tick = frame.tick;
    [
        stream.to_owned(),
        frame.frame.to_string(),
        u8::from(frame.recorded).to_string(),
        frame.slot.to_string(),
        frame.ready_ns.to_string(),
        frame.queue_submitted_ns.to_string(),
        frame.submit_returned_ns.to_string(),
        cell(frame.signalled_ns),
        cell(frame.woke_ns),
        frame.completed_ns.to_string(),
        cell(frame.ticks.map(|ticks| ticks.begin)),
        cell(frame.ticks.map(|ticks| ticks.end)),
        cell(placed.map(|placed| placed.extended_begin)),
        cell(placed.map(|placed| placed.extended_end)),
        cell(placed.map(|placed| placed.begin_ns)),
        cell(placed.map(|placed| placed.end_ns)),
        frame.anchor.to_string(),
        frame.units_compared.to_string(),
        frame.units_equal.to_string(),
        cell(tick.map(|tick| tick.index)),
        cell(tick.map(|tick| tick.due_ns)),
        cell(tick.map(|tick| tick.observed_ns)),
        cell(tick.map(|tick| tick.missed_before)),
        frame.ticks_while_busy.to_string(),
        format!("{:.3}", frame.submit_path_us()),
        cell(frame.gpu_us(period_ns).map(|us| format!("{us:.3}"))),
        cell(frame.wall_us().map(|us| format!("{us:.3}"))),
        u8::from(frame.in_flight_probe).to_string(),
        frame.cost.start_ns.to_string(),
        frame.cost.process_cpu_ns.to_string(),
        cell(frame.cost.own_render_ns),
        frame.cost.submit_cpu_ns.to_string(),
        frame.cost.complete_cpu_ns.to_string(),
        frame.cost.check_cpu_ns.to_string(),
        frame.cost.harness_cpu_ns.to_string(),
    ]
    .join("\t")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    const BITS: u32 = 36;
    const PERIOD: f64 = 52.083_332;
    const WRAP: u64 = 1 << BITS;

    /// The counter of a simulated stream: `origin_ticks` (extended) at
    /// `origin_ns`, at the nominal period.
    struct Counter {
        origin_ns: u64,
        origin_ticks: u64,
    }

    impl Counter {
        fn ticks_at(&self, ns: u64) -> u64 {
            self.origin_ticks + ((ns - self.origin_ns) as f64 / PERIOD).round() as u64
        }

        /// A point's calibrations, 15 µs apart from `ns`, the third with the
        /// smallest maxDeviation.
        fn calibrations(&self, ns: u64) -> Vec<Calibration> {
            (0..CALIBRATION_SAMPLES as u64)
                .map(|index| {
                    let at = ns + index * 15_000;
                    Calibration {
                        device_ticks: self.ticks_at(at) & (WRAP - 1),
                        monotonic_ns: at,
                        max_deviation_ns: if index == 2 { 500 } else { 600 + index },
                    }
                })
                .collect()
        }
    }

    /// A stream as a run would record it: frames every 1 ms of 200 µs of GPU
    /// work, starting `ticks_to_wrap` ticks before the counter wraps, its
    /// calibration points on schedule and their in-flight twins, placed
    /// through a timeline as the loop does.
    pub(crate) fn simulated(plan: StreamPlan, ticks_to_wrap: u64) -> StreamRun {
        let origin_ns = 10_000_000_000u64;
        let counter = Counter {
            origin_ns,
            origin_ticks: WRAP - ticks_to_wrap,
        };
        let mut timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        let mut frames = Vec::new();
        let mut probes = Vec::new();
        for frame in 0..plan.total() {
            let ready_ns = origin_ns + 100_000 + frame * 1_000_000;
            let calibrating = timeline.calibration_due(frame);
            if calibrating {
                let set = timeline
                    .calibration_set(QueueState::Idle, &counter.calibrations(ready_ns - 90_000))
                    .unwrap();
                timeline.add_calibration_set(frame, set).unwrap();
            }
            let probing = calibrating || frame + 1 == plan.total();
            let queue_submitted_ns = ready_ns + 20_000;
            if probing {
                let set = timeline
                    .calibration_set(
                        QueueState::InFlight,
                        &counter.calibrations(queue_submitted_ns + 5_000),
                    )
                    .unwrap();
                probes.push(InFlightProbe::taken(frame, set));
            }
            let begin = counter.ticks_at(queue_submitted_ns + 10_000);
            let end = counter.ticks_at(queue_submitted_ns + 210_000);
            let ticks = GpuTicks {
                begin: begin & (WRAP - 1),
                end: end & (WRAP - 1),
            };
            let signalled_ns = queue_submitted_ns + 230_000;
            frames.push(FrameRecord {
                frame,
                recorded: frame >= plan.warm_up,
                slot: (frame % 4) as usize,
                ready_ns,
                queue_submitted_ns,
                submit_returned_ns: queue_submitted_ns + 5_000,
                woke_ns: Some(signalled_ns + 30_000),
                completed_ns: signalled_ns + 60_000,
                signalled_ns: Some(signalled_ns),
                ticks: Some(ticks),
                placed: Some(place(&timeline, ticks, queue_submitted_ns).unwrap()),
                anchor: timeline.anchors().len() - 1,
                units_compared: 10,
                units_equal: 10,
                tick: None,
                ticks_while_busy: 0,
                in_flight_probe: probing,
                // 400 µs of process CPU a frame, 100 of them the check and
                // the harness; 200 µs of render-engine time.
                cost: FrameCost {
                    start_ns: ready_ns - 50_000,
                    process_cpu_ns: frame * 400_000,
                    own_render_ns: Some(frame * 200_000),
                    submit_cpu_ns: 20_000,
                    complete_cpu_ns: 30_000,
                    check_cpu_ns: 60_000,
                    harness_cpu_ns: 40_000,
                },
            });
        }
        let end_ns = origin_ns + plan.total() * 1_000_000 + 2_000;
        let ledger = StreamLedger {
            end: Some(LedgerEnd {
                at_ns: origin_ns + 50_000 + plan.total() * 1_000_000,
                process_cpu_ns: plan.total() * 400_000,
                own: ClientTotals {
                    render_ns: Some(plan.total() * 200_000),
                    ..ClientTotals::default()
                },
                peak_rss_kib: Some(1_000),
            }),
            ..StreamLedger::default()
        };
        let set = timeline
            .calibration_set(QueueState::Idle, &counter.calibrations(end_ns))
            .unwrap();
        timeline.add_calibration_set(plan.total(), set).unwrap();
        let mut run = StreamRun {
            plan,
            valid_bits: BITS,
            period_ns: PERIOD,
            frames,
            anchors: timeline.anchors().to_vec(),
            probes,
            ledger,
            clock: None,
            error: None,
        };
        finish_probes(&timeline, &mut run);
        run
    }

    fn plan() -> StreamPlan {
        StreamPlan::standard(Cadence::BackToBack)
    }

    fn failed(checks: &StreamChecks) -> Vec<String> {
        checks
            .gates()
            .into_iter()
            .filter(|gate| !gate.pass)
            .map(|gate| gate.name)
            .collect()
    }

    #[test]
    fn a_complete_stream_meets_the_four_conditions() {
        let run = simulated(plan(), 1 << 30);
        let checks = check_stream(&run);
        let gates = checks.gates();
        let names: Vec<&str> = gates.iter().map(|gate| gate.name.as_str()).collect();
        assert_eq!(names, CONDITIONS);
        for gate in &gates {
            assert!(gate.pass, "{}: {}", gate.name, gate.detail);
        }
        assert!(checks.pass());
        assert_eq!(checks.calibrations.taken_at_frames, [0, 256, 350]);
        assert_eq!(checks.calibrations.samples_taken, [5, 5, 5]);
        assert_eq!(checks.calibrations.max_deviation_ns_max, Some(500));
        assert_eq!(checks.calibrations.sample_max_deviation_ns_max, Some(604));
        assert_eq!(checks.calibrations.max_deviation_spread_ns_max, Some(104));
        assert!(checks.calibrations.offset_spread_ns_max.unwrap() as f64 <= 2.0 * PERIOD);
        assert_eq!(checks.timestamps.real_wraps, 0);
        assert_eq!(checks.bracket.frames_checked, 350);
        assert_eq!(checks.bracket.frames_outside, 0);
        assert_eq!(checks.bracket.worst_excursion_us, Some(0.0));
        assert_eq!(checks.bracket.worst_frame, None);
        let timings = StreamTimings::of(&run);
        let gpu = timings.gpu_us.unwrap();
        assert_eq!(gpu.samples, 300);
        assert!((gpu.p50 - 200.0).abs() < 0.2, "{}", gpu.p50);
        assert!((timings.submit_path_us.unwrap().p95 - 20.0).abs() < 1e-9);
        assert!((timings.wall_us.unwrap().p50 - 250.0).abs() < 1e-9);
        assert_eq!(timings.warm_up_gpu_us.unwrap().samples, 50);
    }

    #[test]
    fn a_real_wrap_mid_stream_is_unwrapped() {
        // The counter wraps about 100 ms into the stream.
        let run = simulated(plan(), (100_000_000.0 / PERIOD) as u64);
        let checks = check_stream(&run);
        assert_eq!(checks.timestamps.real_wraps, 1);
        for gate in checks.gates() {
            assert!(gate.pass, "{}: {}", gate.name, gate.detail);
        }
    }

    #[test]
    fn the_replay_wraps_where_asked_and_changes_nothing() {
        let run = simulated(plan(), 1 << 30);
        let replay = replay_with_wrap(&run, 200);
        assert!(replay.wrapped);
        assert_eq!(replay.frames_compared, 350);
        assert!(replay.identical(), "{replay:?}");
        assert!(!replay_with_wrap(&run, 10_000).identical(), "no such frame");
    }

    #[test]
    fn missing_or_wrong_frames_fail_their_conditions() {
        let mut run = simulated(plan(), 1 << 30);
        run.frames[120].units_equal = 9;
        run.frames.truncate(340);
        assert_eq!(failed(&check_stream(&run)), [RECORDS, EQUAL]);
    }

    #[test]
    fn the_bracket_is_measured_not_judged() {
        let mut run = simulated(plan(), 1 << 30);
        // A GPU begin 970 µs before the frame's ready time (as a calibration
        // 1 ms off would place it; the CPU side moves here, so the wrap
        // replay still matches).
        run.frames[60].ready_ns += 1_000_000;
        // A GPU end 1 µs after the signal: outside, within its allowance.
        if let Some(signalled) = run.frames[61].signalled_ns.as_mut() {
            *signalled -= 21_000;
        }
        let checks = check_stream(&run);
        assert!(checks.pass(), "{:?}", failed(&checks));
        let bracket = &checks.bracket;
        assert_eq!(bracket.frames_checked, 350);
        assert_eq!(bracket.frames_outside, 2);
        assert_eq!(bracket.frames_outside_allowance, 1);
        assert_eq!(bracket.worst_frame, Some(60));
        let worst = bracket.worst_excursion_us.unwrap();
        assert!((worst - 970.0).abs() <= 0.1, "{worst}");
        // maxDeviation 500 + 500, drift under a tick, two ticks, slack.
        let allowance = bracket.worst_allowance_us.unwrap();
        assert!((2.1..2.2).contains(&allowance), "{allowance}");
        assert!(bracket.allowance_us_min.unwrap() <= allowance);
        assert!(bracket.allowance_us_max.unwrap() >= allowance);
        assert!(bracket.min_begin_margin_ns.unwrap() < -969_000);
        assert!((-1_100..=-900).contains(&bracket.min_end_margin_ns.unwrap()));
        assert_eq!(
            Margins {
                begin_ns: 5,
                end_ns: -7
            }
            .excursion_ns(),
            7
        );
        assert_eq!(
            Margins {
                begin_ns: 5,
                end_ns: 0
            }
            .excursion_ns(),
            0
        );
    }

    #[test]
    fn disorder_and_skipped_or_short_calibrations_fail() {
        let mut run = simulated(plan(), 1 << 30);
        // Frames out of order on the counter.
        run.frames.swap(70, 71);
        run.anchors.remove(1);
        let checks = check_stream(&run);
        assert!(checks.timestamps.overlapping_frames > 0);
        assert!(!checks.calibrations.on_schedule());
        assert_eq!(failed(&checks), [MONOTONIC, CALIBRATED]);
        // On schedule, one point a sample short.
        let mut short = simulated(plan(), 1 << 30);
        short.anchors[2].sampling.samples.pop();
        let checks = check_stream(&short);
        assert!(checks.calibrations.on_schedule());
        assert_eq!(checks.calibrations.samples_taken, [5, 5, 4]);
        assert_eq!(failed(&checks), [CALIBRATED]);
        let empty = StreamRun {
            frames: Vec::new(),
            anchors: Vec::new(),
            probes: Vec::new(),
            ..run
        };
        let gates = check_stream(&empty).gates();
        assert!(gates.iter().all(|gate| !gate.pass), "{gates:?}");
    }

    #[test]
    fn probes_pair_with_their_idle_point() {
        let mut run = simulated(plan(), 1 << 30);
        let frames: Vec<u64> = run.probes.iter().map(|probe| probe.frame).collect();
        assert_eq!(frames, [0, 256, 349]);
        let anchors: Vec<Option<usize>> = run.probes.iter().map(|probe| probe.anchor).collect();
        assert_eq!(anchors, [Some(0), Some(1), Some(2)]);
        let marked: Vec<u64> = run
            .frames
            .iter()
            .filter(|frame| frame.in_flight_probe)
            .map(|frame| frame.frame)
            .collect();
        assert_eq!(marked, frames);
        for probe in &run.probes {
            assert_eq!(probe.set.queue, QueueState::InFlight);
            // Samples 5 to 65 µs after the submission; the GPU begins at 10.
            assert_eq!(
                (
                    probe.samples_queued,
                    probe.samples_running,
                    probe.samples_done
                ),
                (1, 4, 0)
            );
            assert!(probe.offset_from_idle_ns.unwrap().abs() as f64 <= 2.0 * PERIOD);
            let in_flight = probe.margins_in_flight.unwrap();
            let idle = probe.margins_idle.unwrap();
            assert!((in_flight.end_ns - 20_000).abs() as f64 <= 2.0 * PERIOD);
            assert!((in_flight.end_ns - idle.end_ns).abs() as f64 <= 3.0 * PERIOD);
            assert_eq!(in_flight.excursion_ns(), 0);
        }
        // An in-flight set that places the counter 50 µs late.
        let counter_ticks = run.probes[1].set.samples[0].device_ticks;
        let late: Vec<Calibration> = run.probes[1]
            .set
            .samples
            .iter()
            .map(|sample| Calibration {
                device_ticks: sample.device_ticks,
                monotonic_ns: sample.monotonic_ns + 50_000,
                max_deviation_ns: sample.max_deviation_ns,
            })
            .collect();
        let timeline = GpuTimeline::new(BITS, PERIOD).unwrap();
        let set = timeline
            .calibration_set(QueueState::InFlight, &late)
            .unwrap();
        assert_eq!(set.samples[0].device_ticks, counter_ticks);
        run.probes[1] = InFlightProbe::taken(256, set);
        finish_probes(&timeline, &mut run);
        let probe = &run.probes[1];
        assert!((probe.offset_from_idle_ns.unwrap() - 50_000).abs() as f64 <= 2.0 * PERIOD);
        let excursion = probe.margins_in_flight.unwrap().excursion_ns();
        assert!(
            (excursion - 30_000).abs() as f64 <= 2.0 * PERIOD,
            "{excursion}"
        );
        assert_eq!(probe.margins_idle.unwrap().excursion_ns(), 0);
        assert_eq!(run.probes[0].samples_running, 4, "counts are not doubled");
    }

    #[test]
    fn calibration_frames_follow_the_interval() {
        assert_eq!(plan().calibration_frames(), [0, 256, 350]);
        let long = StreamPlan {
            cadence: Cadence::BackToBack,
            warm_up: 0,
            recorded: 512,
        };
        assert_eq!(long.calibration_frames(), [0, 256, 512]);
    }

    #[test]
    fn rows_have_one_cell_per_column() {
        let run = simulated(plan(), 1 << 30);
        let row = frame_row("s", &run.frames[0], PERIOD);
        assert_eq!(row.split('\t').count(), FRAME_COLUMNS.split('\t').count());
        assert!(row.starts_with("s\t0\t0\t0\t"));
        let probe = FRAME_COLUMNS
            .split('\t')
            .position(|column| column == "in_flight_probe")
            .unwrap();
        let cell = |frame: usize| {
            frame_row("s", &run.frames[frame], PERIOD)
                .split('\t')
                .nth(probe)
                .map(str::to_owned)
        };
        assert_eq!(cell(0).as_deref(), Some("1"), "frame 0 carries a probe");
        assert_eq!(cell(1).as_deref(), Some("0"));
        assert!(row.ends_with("\t60000\t40000"), "the check and harness CPU");
    }

    #[test]
    fn the_resource_use_leaves_the_check_and_the_harness_out() {
        let run = simulated(plan(), 1 << 30);
        let used = ResourceUse::of(&run);
        assert_eq!(used.wall_ns, 300 * 1_000_000);
        let cpu = used.cpu_us.unwrap();
        assert_eq!((cpu.samples, cpu.min, cpu.max), (300, 300.0, 300.0));
        assert_eq!(used.cpu_mean_us, Some(300.0));
        assert_eq!(used.check_cpu_mean_us, Some(60.0));
        assert_eq!(used.harness_cpu_mean_us, Some(40.0));
        assert_eq!(used.own_busy_ns, Some(300 * 200_000));
        assert_eq!(used.busy_fraction, Some(0.2));
        assert_eq!(used.own_busy_us.unwrap().p50, 200.0);
        assert_eq!(used.peak_rss_kib, Some(1_000));
        // No task or window was read: no wake-up count, no RSS drift.
        assert_eq!(used.voluntary_per_frame, Some(0.0));
        assert_eq!(used.rss_anon_drift_kib, None);
        assert!(used.clock.is_none() && used.work_rp0_us.is_none());
    }

    #[test]
    fn w_takes_the_clock_inside_the_recorded_work() {
        let mut run = simulated(plan(), 1 << 30);
        run.ledger.rp0_mhz = Some(2300);
        run.ledger.rpn_mhz = Some(800);
        // Each frame's GPU work runs 30-230 µs after its ready time: one
        // read inside it at 1150 MHz, one at RP0 between frames; the
        // warm-up's reads inside the work at RP0 do not count.
        let mut reads = Vec::new();
        for frame in &run.frames {
            let inside = if frame.recorded { 1150 } else { 2300 };
            reads.push((frame.ready_ns + 130_000, inside));
            reads.push((frame.ready_ns + 700_000, 2300));
        }
        run.clock = Some(ClockTrace {
            reads: reads
                .into_iter()
                .map(|(at_ns, mhz)| crate::ledger::ClockRead { at_ns, mhz })
                .collect(),
            cost: SamplerCost::default(),
        });
        let used = ResourceUse::of(&run);
        let clock = used.clock.unwrap();
        assert_eq!(
            (clock.intervals, clock.reads, clock.zero_reads),
            (300, 300, 0)
        );
        assert_eq!((clock.mean_mhz, clock.intervals_at_rp0), (Some(1150.0), 0));
        assert_eq!(clock.at_rpn_share, Some(0.0));
        // 200 µs of render time a frame at half of RP0: W = 100 µs.
        let work = used.work_rp0_us.unwrap();
        assert_eq!((work.samples, work.p50), (300, 100.0));
        assert_eq!(used.work_rp0_mean_us, Some(100.0));
    }
}
