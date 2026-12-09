//! The S9 bench: device loss, first half (design, stage 1, S9: "an injected
//! DEVICE_LOST recreates the device; a second one moves to L2 with the
//! stream kept; <= 1 output sequence gap per injection").
//!
//! A real device loss cannot be caused safely (a hung shader resets the GPU
//! under the desktop), so the loss is injected: the GPU crate's
//! `fault-injection` feature arms it on the stream's device, and the frame's
//! submission or its completion then reports VK_ERROR_DEVICE_LOST through the
//! path a real loss takes ([`LossPoint`]).
//!
//! Each run is a stream of [`FRAMES`] frames of one S1 variant on one input
//! lane, every frame published with its output sequence number (its frame
//! index). The stream:
//! - applies the adapter rule to its ring (trial included), imports the ring
//!   and builds the line-sums pass: one epoch;
//! - per frame k, writes frame k into slot k % [`SLOTS`] with the S1
//!   producer (cache-line write-back), dispatches, waits, compares every
//!   line with the CPU reference and publishes it;
//! - on a lost device, loses frame k, drops the pass, the imports and the
//!   device, in that order, and lets the lane switch ([`LaneSwitch`]) decide:
//!   the device is recreated through the adapter rule, the same ring (same
//!   fds) imported again, the pass rebuilt, and the stream goes on at k + 1;
//!   or, at a second loss within [`L2_LOSS_WINDOW_FRAMES`] frames, the stream
//!   moves to L2 and goes on at k + 1 on the CPU.
//!
//! The CPU ISP does not exist yet: L2 computes the line sums on the CPU from
//! the slot's bytes ([`frame_line_sums`], inside the read bracket) and
//! compares them with the same reference ([`STAND_IN_NOTE`]).
//!
//! The runs ([`plan`]): on each lane, a loss at the completion and one at
//! the submission, each alone at frame 10, 150 and 290; two losses (frames
//! 100 and 200) at the completion, at the submission, and one of each on the
//! CSI-2 variant. Two warm-up streams (one per lane, no loss) run first, so
//! that what the driver opens once per process is open before any count.
//!
//! The verdict ([`S9Report::gates`]) needs every single loss to recreate the
//! device, every double loss to end on L2 with the stream kept, at most one
//! sequence gap per loss, every published frame equal to the reference, the
//! same open fds and the same live allocations before a loss and once the
//! stream is rebuilt, nothing left open or allocated by a torn-down device,
//! no loss but the injected ones, no frame copy, and no NVIDIA device: S9
//! runs only with the Intel ICD alone (VK_ICD_FILENAMES), so the NVIDIA GPU
//! is not even enumerated.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    choose_adapter, frame_line_sums, frame_sized, AdapterFilter, AdapterSummary, ComputeDevice,
    DeviceLoss, FrameLayout, GpuError, ImportKind, ImportMemoryType, ImportedBuffer, L2Reason,
    LaneSwitch, LedgerSnapshot, LineSums, LineSumsPass, LossPoint, OutputSequence, PassOutcome,
    Recovery, RingInput, SequenceGap, StreamLane, TrialProducer, TrialRing, VulkanInstance,
    L2_LOSS_WINDOW_FRAMES, VENDOR_INTEL, VENDOR_NVIDIA,
};
use hyprnux_camera_stack_uapi::{CpuAccess, UdmabufDevice};
use serde::Serialize;

use crate::s1::{
    bracket, judge_frame, zero_copy, InputLane, Percentiles, Producer, ProducerWriteBack, Ring,
    RingParts, SlotWriter, HEIGHT, SLOTS, TIMING_NOTE, TRIAL_FRAME_BASE, VARIANTS,
};
use crate::s4::Gate;
use crate::s7::{mapped_icd_libraries, INTEL_ICD};
use crate::synth::{Content, SyntheticFrame};

/// Frames of each run.
pub const FRAMES: u64 = 300;

/// The frames a single loss strikes, one run each: early, middle, late.
pub const SINGLE_FRAMES: [u64; 3] = [10, 150, 290];

/// The frames of a double loss: 100 apart, within [`L2_LOSS_WINDOW_FRAMES`].
pub const DOUBLE_FRAMES: [u64; 2] = [100, 200];

/// Frames of a warm-up stream.
pub const WARM_UP_FRAMES: u64 = 8;

/// The producer's write-back: the one S1 passes with on both lanes.
pub const WRITE_BACK: ProducerWriteBack = ProducerWriteBack::CacheLines;

/// Frame indices each application of the adapter rule may use for its
/// trial, above [`TRIAL_FRAME_BASE`].
const TRIAL_FRAMES_PER_RULE: u64 = 1024;

/// Mismatched frames listed per run.
const MISMATCHES_KEPT: usize = 16;

/// The two lanes, in run order.
const LANES: [InputLane; 2] = [InputLane::HostPointer, InputLane::Udmabuf];

/// The two loss points, in run order.
const POINTS: [LossPoint; 2] = [LossPoint::Completion, LossPoint::Submit];

/// What stands in for the ISP.
pub const STAND_IN_NOTE: &str = "the -isp kernels and the CPU ISP do not exist yet: the GPU lane \
     runs the line-sums pass, and the L2 lane computes the same line sums on the CPU from the \
     slot's bytes (frame_line_sums, inside the dma-buf read bracket on lane udmabuf). Both are \
     compared line by line with the generator's reference, computed from the values before they \
     were encoded, so neither lane is compared with itself";

/// What is run again once the ISP exists.
pub const ISP_RERUN_NOTE: &str = "once -isp exists, S9 runs again with the ISP pass as the GPU \
     lane and the CPU ISP as L2 (the LaneSwitch and OutputSequence of the GPU crate are kept as \
     they are): the double-loss runs, whose L2 frames must then equal the CPU ISP's reference; \
     every frame comparison, against the ISP's reference; the fd and allocation counts, with \
     the ISP's pipelines and intermediate buffers in the teardown; and the recovery times, \
     which grow with the pipelines to rebuild. The L2 half of S9 (the CPU ISP's own budget, \
     every second frame at the configured rate) is measured then";

/// What S9 needs from outside.
#[derive(Debug, Clone)]
pub struct S9Config {
    pub udmabuf_device: PathBuf,
}

/// A loss to inject: at frame `frame`'s submission or completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Injection {
    pub frame: u64,
    pub point: LossPoint,
}

/// One run of the plan.
#[derive(Debug, Clone, Serialize)]
pub struct RunPlan {
    pub name: String,
    /// Index into the S1 variants.
    pub variant_index: usize,
    pub lane: InputLane,
    pub frames: u64,
    pub injections: Vec<Injection>,
    /// What the lane switch must decide at each injection, in order.
    pub expected: Vec<Recovery>,
}

impl RunPlan {
    fn new(
        lane: InputLane,
        variant_index: usize,
        frames: u64,
        injections: Vec<Injection>,
        expected: Vec<Recovery>,
    ) -> Result<Self> {
        let variant = VARIANTS
            .get(variant_index)
            .with_context(|| format!("no variant {variant_index}"))?;
        ensure!(
            injections.len() == expected.len(),
            "each injection needs its expected recovery"
        );
        ensure!(
            injections
                .windows(2)
                .all(|pair| pair[0].frame < pair[1].frame)
                && injections.iter().all(|injection| injection.frame < frames),
            "injections must strike increasing frames of the run"
        );
        let losses: Vec<String> = injections
            .iter()
            .map(|injection| format!("{}-{}", point_name(injection.point), injection.frame))
            .collect();
        let losses = if losses.is_empty() {
            "warm-up".to_owned()
        } else {
            losses.join("-")
        };
        Ok(Self {
            name: format!("{}-{}-{losses}", lane_label(lane), variant.name),
            variant_index,
            lane,
            frames,
            injections,
            expected,
        })
    }

    fn injection_at(&self, frame: u64) -> Option<Injection> {
        self.injections
            .iter()
            .copied()
            .find(|injection| injection.frame == frame)
    }

    fn is_single(&self) -> bool {
        self.injections.len() == 1
    }

    fn is_double(&self) -> bool {
        self.injections.len() == 2
    }
}

fn point_name(point: LossPoint) -> &'static str {
    match point {
        LossPoint::Submit => "submit",
        LossPoint::Completion => "completion",
    }
}

fn lane_label(lane: InputLane) -> &'static str {
    match lane {
        InputLane::Udmabuf => "udmabuf",
        InputLane::HostPointer => "host-pointer",
    }
}

/// The runs, in order: on each lane, the six single losses, then the three
/// double losses.
pub fn plan() -> Result<Vec<RunPlan>> {
    let mut runs = Vec::new();
    for lane in LANES {
        for point in POINTS {
            for frame in SINGLE_FRAMES {
                runs.push(RunPlan::new(
                    lane,
                    0,
                    FRAMES,
                    vec![Injection { frame, point }],
                    vec![Recovery::RecreateDevice],
                )?);
            }
        }
        let double = vec![Recovery::RecreateDevice, Recovery::MoveToL2];
        for point in POINTS {
            let injections = DOUBLE_FRAMES
                .iter()
                .map(|&frame| Injection { frame, point })
                .collect();
            runs.push(RunPlan::new(lane, 0, FRAMES, injections, double.clone())?);
        }
        let mixed = DOUBLE_FRAMES
            .iter()
            .zip(POINTS)
            .map(|(&frame, point)| Injection { frame, point })
            .collect();
        runs.push(RunPlan::new(lane, 1, FRAMES, mixed, double)?);
    }
    Ok(runs)
}

/// The open fds of the process, by what they name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct FdCensus {
    pub open: usize,
    /// How many fds name each target ([`fd_kind`]).
    pub by_target: BTreeMap<String, usize>,
}

impl FdCensus {
    /// Lists `/proc/self/fd`, leaving out the listing's own fd.
    pub fn take() -> Result<Self> {
        let own = format!("/proc/{}/fd", std::process::id());
        let mut by_target = BTreeMap::new();
        for entry in std::fs::read_dir("/proc/self/fd").context("listing /proc/self/fd")? {
            let entry = entry.context("listing /proc/self/fd")?;
            // An fd a driver thread closed after the listing named it has no
            // link left: it is not open.
            let Ok(target) = std::fs::read_link(entry.path()) else {
                continue;
            };
            let target = target.to_string_lossy();
            if target == own {
                continue;
            }
            *by_target.entry(fd_kind(&target)).or_insert(0) += 1;
        }
        Ok(Self {
            open: by_target.values().sum(),
            by_target,
        })
    }
}

/// What an fd names, without the inode number of a socket or a pipe
/// (`socket:[1234]` is `socket:`), so that two censuses compare by kind.
pub fn fd_kind(target: &str) -> String {
    match target.split_once(":[") {
        Some((kind, inode))
            if inode
                .strip_suffix(']')
                .is_some_and(|digits| digits.bytes().all(|byte| byte.is_ascii_digit())) =>
        {
            format!("{kind}:")
        }
        _ => target.to_owned(),
    }
}

/// The process's memory, recorded around each run (it does not gate).
#[derive(Debug, Clone, Serialize)]
pub struct MemoryCensus {
    pub vm_rss_kib: Option<u64>,
    pub mappings: usize,
}

impl MemoryCensus {
    fn take() -> Result<Self> {
        let status =
            std::fs::read_to_string("/proc/self/status").context("reading /proc/self/status")?;
        let vm_rss_kib = status
            .lines()
            .find_map(|line| line.strip_prefix("VmRSS:"))
            .and_then(|value| value.split_whitespace().next())
            .and_then(|kib| kib.parse().ok());
        let maps = std::fs::read_to_string("/proc/self/maps").context("reading /proc/self/maps")?;
        Ok(Self {
            vm_rss_kib,
            mappings: maps.lines().count(),
        })
    }
}

/// The Vulkan loader's driver variables, and the driver libraries the
/// process maps.
#[derive(Debug, Clone, Serialize)]
pub struct Environment {
    pub vk_icd_filenames: Option<String>,
    pub vk_driver_files: Option<String>,
    pub vk_add_driver_files: Option<String>,
    pub icd_libraries_at_start: Vec<String>,
    pub icd_libraries_at_end: Vec<String>,
}

/// Refuses an environment in which the loader could load another ICD than
/// Intel's: the NVIDIA GPU is enumerated in S7 only.
fn intel_only_environment() -> Result<Environment> {
    let variable = |name: &str| std::env::var(name).ok();
    let environment = Environment {
        vk_icd_filenames: variable("VK_ICD_FILENAMES"),
        vk_driver_files: variable("VK_DRIVER_FILES"),
        vk_add_driver_files: variable("VK_ADD_DRIVER_FILES"),
        icd_libraries_at_start: Vec::new(),
        icd_libraries_at_end: Vec::new(),
    };
    // VK_DRIVER_FILES replaces VK_ICD_FILENAMES when both are set.
    let drivers = environment
        .vk_driver_files
        .as_deref()
        .or(environment.vk_icd_filenames.as_deref());
    ensure!(
        drivers == Some(INTEL_ICD),
        "S9 runs with the Intel ICD alone: set VK_ICD_FILENAMES={INTEL_ICD} (found \
         VK_DRIVER_FILES={:?}, VK_ICD_FILENAMES={:?}); the NVIDIA GPU is enumerated in S7 only",
        environment.vk_driver_files,
        environment.vk_icd_filenames
    );
    ensure!(
        environment.vk_add_driver_files.is_none(),
        "VK_ADD_DRIVER_FILES adds ICDs; S9 runs with the Intel ICD alone"
    );
    Ok(environment)
}

fn has_nvidia(libraries: &[String]) -> bool {
    libraries
        .iter()
        .any(|library| library.to_ascii_lowercase().contains("nvidia"))
}

/// A frame lost to a device loss, with the counts taken just before it.
#[derive(Debug, Clone, Serialize)]
pub struct LossRecord {
    pub frame: u64,
    /// The error the frame path returned.
    pub error: String,
    /// A loss was armed for this frame.
    pub injected: bool,
    /// The fds open before the frame was dispatched, with the pass and the
    /// imports alive.
    pub fds_before: FdCensus,
    pub ledger_before: LedgerSnapshot,
    pub recovery: Recovery,
}

/// One device's life in a stream: the adapter rule, the imports and pass,
/// the frames, and the teardown.
#[derive(Debug, Clone, Serialize)]
pub struct EpochReport {
    pub first_frame: u64,
    pub chosen: AdapterSummary,
    /// The vendor of every device the rule saw.
    pub candidate_vendors: Vec<u32>,
    /// Devices the rule created on an NVIDIA GPU: always 0.
    pub nvidia_devices_created: usize,
    /// The adapter rule, its trial on the ring included.
    pub rule_ms: f64,
    /// Importing the ring and building the pass.
    pub rebuild_ms: f64,
    pub frames_published: u64,
    /// Before the rule: no device.
    pub fds_before_rule: FdCensus,
    /// Once the imports and the pass are built, before the first frame.
    pub fds_steady: FdCensus,
    pub ledger_steady: LedgerSnapshot,
    pub loss: Option<LossRecord>,
    /// Where an injected loss struck this device.
    pub injected_loss: Option<LossPoint>,
    pub ledger_after_pass_drop: LedgerSnapshot,
    /// The device's whole ledger, once the imports are dropped too.
    pub ledger_after_imports_drop: LedgerSnapshot,
    /// Dropping the pass, the imports and the device.
    pub teardown_ms: f64,
    pub fds_after_device_drop: FdCensus,
}

/// From a loss to the next frame published, on whichever lane: the
/// teardown, the recovery, and the next frame's own work (the producer
/// writing it, its reference, its dispatch or CPU-lane sums).
#[derive(Debug, Clone, Serialize)]
pub struct Resume {
    pub lost_frame: u64,
    pub next_frame: u64,
    pub lane: StreamLane,
    pub loss_to_next_frame_ms: f64,
}

/// One stream.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub name: String,
    pub variant: &'static str,
    pub lane: InputLane,
    pub frames: u64,
    pub injections: Vec<Injection>,
    pub expected: Vec<Recovery>,
    pub epochs: Vec<EpochReport>,
    pub losses: Vec<DeviceLoss>,
    pub final_lane: StreamLane,
    pub l2_reason: Option<L2Reason>,
    /// The rule's refusal when no device passed it on recreation.
    pub no_adapter_on_recreation: Option<String>,
    pub published: u64,
    pub next_sequence: u64,
    pub gaps: Vec<SequenceGap>,
    pub gpu_frames: u64,
    pub gpu_frames_equal: u64,
    pub l2_frames: u64,
    pub l2_frames_equal: u64,
    pub l2_first_frame: Option<u64>,
    pub lines_compared: u64,
    pub lines_equal: u64,
    pub mismatched_frames: Vec<u64>,
    pub resumes: Vec<Resume>,
    /// The GPU time of each frame on the GPU lane.
    pub gpu_us: Option<Percentiles>,
    /// The L2 lane's line sums of one frame, read bracket included.
    pub cpu_lane_us: Option<Percentiles>,
    /// Before the ring was made, and once it was dropped.
    pub fds_before_run: Option<FdCensus>,
    pub fds_after_run: Option<FdCensus>,
    pub memory_before: Option<MemoryCensus>,
    pub memory_after: Option<MemoryCensus>,
    pub error: Option<String>,
}

impl RunReport {
    fn new(plan: &RunPlan) -> Self {
        Self {
            name: plan.name.clone(),
            variant: VARIANTS
                .get(plan.variant_index)
                .map_or("unknown", |variant| variant.name),
            lane: plan.lane,
            frames: plan.frames,
            injections: plan.injections.clone(),
            expected: plan.expected.clone(),
            epochs: Vec::new(),
            losses: Vec::new(),
            final_lane: StreamLane::Gpu,
            l2_reason: None,
            no_adapter_on_recreation: None,
            published: 0,
            next_sequence: 0,
            gaps: Vec::new(),
            gpu_frames: 0,
            gpu_frames_equal: 0,
            l2_frames: 0,
            l2_frames_equal: 0,
            l2_first_frame: None,
            lines_compared: 0,
            lines_equal: 0,
            mismatched_frames: Vec::new(),
            resumes: Vec::new(),
            gpu_us: None,
            cpu_lane_us: None,
            fds_before_run: None,
            fds_after_run: None,
            memory_before: None,
            memory_after: None,
            error: None,
        }
    }
}

/// Percentiles over every run, in milliseconds or microseconds as named.
#[derive(Debug, Clone, Serialize)]
pub struct Summary {
    /// From a loss to the next frame, when the device was recreated.
    pub recreate_loss_to_next_frame_ms: Option<Percentiles>,
    /// From the second loss to the first L2 frame.
    pub l2_loss_to_next_frame_ms: Option<Percentiles>,
    /// The adapter rule on recreation.
    pub recreate_rule_ms: Option<Percentiles>,
    /// Re-importing the ring and rebuilding the pass on recreation.
    pub recreate_rebuild_ms: Option<Percentiles>,
    /// Dropping the pass, the imports and a lost device.
    pub lost_teardown_ms: Option<Percentiles>,
    /// Over the runs' GPU-time p50s, in microseconds.
    pub gpu_us: Option<Percentiles>,
    /// Over the L2 runs' CPU-lane p50s, in microseconds.
    pub cpu_lane_us: Option<Percentiles>,
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct S9Report {
    pub pass: bool,
    pub gates: Vec<Gate>,
    /// Facts that do not gate.
    pub recorded: Vec<Gate>,
    pub frames_per_run: u64,
    pub l2_loss_window_frames: u64,
    pub producer_write_back: ProducerWriteBack,
    pub environment: Environment,
    pub warm_ups: Vec<RunReport>,
    pub runs: Vec<RunReport>,
    pub summary: Summary,
    pub stand_in_note: &'static str,
    pub isp_rerun_note: &'static str,
    pub timing_note: &'static str,
}

/// Runs the warm-ups and the plan, and judges.
pub fn run_s9(config: &S9Config) -> Result<S9Report> {
    let mut environment = intel_only_environment()?;
    let plan = plan()?;
    let instance = VulkanInstance::new()?;
    environment.icd_libraries_at_start = mapped_icd_libraries()?;
    // Stop before any device when an NVIDIA library is mapped all the same.
    ensure!(
        !has_nvidia(&environment.icd_libraries_at_start),
        "an NVIDIA library is mapped ({:?}); S9 stops before creating any device",
        environment.icd_libraries_at_start
    );
    let udmabuf = UdmabufDevice::open(&config.udmabuf_device)?;

    let mut warm_ups = Vec::new();
    for lane in LANES {
        let warm_up = RunPlan::new(lane, 0, WARM_UP_FRAMES, Vec::new(), Vec::new())?;
        warm_ups.push(run_one(&instance, &udmabuf, &warm_up));
    }
    let mut runs = Vec::new();
    for run in &plan {
        let report = run_one(&instance, &udmabuf, run);
        eprintln!(
            "s9 {}: published {}/{}, gaps {}, lane {:?}, losses {}{}",
            report.name,
            report.published,
            report.frames,
            report.gaps.len(),
            report.final_lane,
            report.losses.len(),
            report
                .error
                .as_ref()
                .map(|error| format!(" error: {error}"))
                .unwrap_or_default()
        );
        runs.push(report);
    }
    environment.icd_libraries_at_end = mapped_icd_libraries()?;

    let gates = judge(&environment, &plan, &runs);
    let recorded = recorded(&warm_ups);
    Ok(S9Report {
        pass: !gates.is_empty() && gates.iter().all(|gate| gate.pass),
        gates,
        recorded,
        frames_per_run: FRAMES,
        l2_loss_window_frames: L2_LOSS_WINDOW_FRAMES,
        producer_write_back: WRITE_BACK,
        environment,
        summary: summarise(&runs),
        warm_ups,
        runs,
        stand_in_note: STAND_IN_NOTE,
        isp_rerun_note: ISP_RERUN_NOTE,
        timing_note: TIMING_NOTE,
    })
}

/// One stream, its ring made first and dropped last; an error is recorded.
fn run_one(instance: &VulkanInstance, udmabuf: &UdmabufDevice, plan: &RunPlan) -> RunReport {
    let mut report = RunReport::new(plan);
    let outcome = (|| -> Result<()> {
        report.fds_before_run = Some(FdCensus::take()?);
        report.memory_before = Some(MemoryCensus::take()?);
        {
            let variant = VARIANTS
                .get(plan.variant_index)
                .context("the plan names no variant")?;
            let mut ring = Ring::new(Some(udmabuf), variant, plan.lane)?;
            stream(instance, &mut ring, plan, &mut report)?;
        }
        report.fds_after_run = Some(FdCensus::take()?);
        report.memory_after = Some(MemoryCensus::take()?);
        Ok(())
    })();
    if let Err(error) = outcome {
        report.error = Some(format!("{error:#}"));
    }
    report
}

/// Writes the stream's frames into the ring's slots, and reads them back on
/// the CPU lane.
struct Production<'r> {
    layout: FrameLayout,
    variant_index: u64,
    frame: SyntheticFrame,
    producer: Producer,
    writers: Vec<SlotWriter<'r>>,
    /// Applications of the adapter rule so far: each trial writes its own
    /// frames.
    rule_applications: u64,
}

impl Production<'_> {
    /// Writes frame `k` into `slot` and returns its CPU reference.
    fn write(&mut self, slot: usize, k: u64) -> Result<Vec<LineSums>> {
        let Some((dma_buf, mapping)) = self.writers.get_mut(slot) else {
            bail!("the ring has no slot {slot}");
        };
        self.frame.generate(self.variant_index, k);
        self.producer.produce(&self.frame, *dma_buf, mapping, k)?;
        Ok(self.frame.reference())
    }

    /// The L2 lane's stand-in: the line sums of the frame in `slot`, from
    /// its bytes, inside the read bracket.
    fn cpu_lane(&mut self, slot: usize) -> Result<Vec<LineSums>> {
        let layout = self.layout;
        let Some((dma_buf, mapping)) = self.writers.get_mut(slot) else {
            bail!("the ring has no slot {slot}");
        };
        let sums = bracket(*dma_buf, CpuAccess::Read, || {
            frame_line_sums(&layout, mapping.as_mut_slice())
        })??;
        Ok(sums)
    }
}

impl TrialProducer for Production<'_> {
    fn produce(
        &mut self,
        slot: usize,
        round: u32,
    ) -> Result<Vec<LineSums>, Box<dyn std::error::Error + Send + Sync>> {
        let k = TRIAL_FRAME_BASE
            + self.rule_applications * TRIAL_FRAMES_PER_RULE
            + u64::from(round) * SLOTS as u64
            + u64::try_from(slot)?;
        Ok(self.write(slot, k)?)
    }
}

/// The stream's published frames and what they were compared to.
#[derive(Default)]
struct Stream {
    sequence: OutputSequence,
    gpu_frames: u64,
    gpu_frames_equal: u64,
    l2_frames: u64,
    l2_frames_equal: u64,
    l2_first_frame: Option<u64>,
    lines_compared: u64,
    lines_equal: u64,
    mismatched_frames: Vec<u64>,
    gpu_us: Vec<f64>,
    cpu_lane_us: Vec<f64>,
    /// The last loss, until the next frame is published.
    pending_loss: Option<(u64, Instant)>,
    resumes: Vec<Resume>,
}

impl Stream {
    /// Compares frame `k`'s sums with its reference and publishes it.
    fn publish(
        &mut self,
        k: u64,
        lane: StreamLane,
        reference: &[LineSums],
        found: &[LineSums],
    ) -> Result<()> {
        let judgement = judge_frame(HEIGHT, reference, found, None)?;
        let equal = judgement.mismatched.is_empty();
        match lane {
            StreamLane::Gpu => {
                self.gpu_frames += 1;
                self.gpu_frames_equal += u64::from(equal);
            }
            StreamLane::L2 => {
                self.l2_frames += 1;
                self.l2_frames_equal += u64::from(equal);
                self.l2_first_frame.get_or_insert(k);
            }
        }
        self.lines_compared += judgement.lines_compared;
        self.lines_equal += judgement.lines_equal;
        if !equal && self.mismatched_frames.len() < MISMATCHES_KEPT {
            self.mismatched_frames.push(k);
        }
        self.sequence.publish(k)?;
        if let Some((lost_frame, lost_at)) = self.pending_loss.take() {
            self.resumes.push(Resume {
                lost_frame,
                next_frame: k,
                lane,
                loss_to_next_frame_ms: ms_since(lost_at),
            });
        }
        Ok(())
    }
}

/// A frame lost on the GPU lane, before the lane switch decided.
struct LostFrame {
    frame: u64,
    error: String,
    injected: bool,
    fds_before: FdCensus,
    ledger_before: LedgerSnapshot,
}

/// What [`run_epoch`] measured.
struct EpochBody {
    rebuild_ms: f64,
    frames_published: u64,
    fds_steady: FdCensus,
    ledger_steady: LedgerSnapshot,
    lost: Option<LostFrame>,
    ledger_after_pass_drop: LedgerSnapshot,
    ledger_after_imports_drop: LedgerSnapshot,
    teardown_ms: f64,
}

/// Runs `plan` on `ring`: GPU epochs until the stream ends or moves to L2,
/// then the rest on L2.
fn stream(
    instance: &VulkanInstance,
    ring: &mut Ring,
    plan: &RunPlan,
    report: &mut RunReport,
) -> Result<()> {
    let RingParts {
        layout,
        writers,
        inputs,
    } = ring.parts()?;
    let variant = VARIANTS
        .get(plan.variant_index)
        .context("the plan names no variant")?;
    let variant_index = u64::try_from(plan.variant_index)?;
    let mut production = Production {
        layout,
        variant_index,
        frame: SyntheticFrame::new(
            layout,
            Content {
                high_bits: variant.high_bits,
            },
        ),
        producer: Producer::new(layout, WRITE_BACK, variant_index),
        writers,
        rule_applications: 0,
    };
    let mut lanes = LaneSwitch::new();
    let mut stream = Stream::default();
    let mut next = 0;
    while next < plan.frames && lanes.lane() == StreamLane::Gpu {
        let fds_before_rule = FdCensus::take()?;
        let rule_started = Instant::now();
        let trial_ring = TrialRing::new(layout, inputs.clone())?;
        let rule = choose_adapter(
            instance,
            &AdapterFilter::default(),
            &trial_ring,
            &mut production,
        );
        production.rule_applications += 1;
        let (device, choice) = match rule {
            Ok(chosen) => chosen,
            Err(error @ GpuError::NoAdapterPassed { .. }) if !report.epochs.is_empty() => {
                report.no_adapter_on_recreation = Some(error.to_string());
                lanes.no_adapter_passed();
                break;
            }
            Err(error) => return Err(error).context("the adapter rule"),
        };
        let rule_ms = ms_since(rule_started);
        let first_frame = next;
        let body = run_epoch(&device, &inputs, &mut production, plan, next, &mut stream)?;
        let injected_loss = device.injected_loss();
        let drop_started = Instant::now();
        drop(device);
        let device_drop_ms = ms_since(drop_started);
        let fds_after_device_drop = FdCensus::take()?;
        let loss = match body.lost {
            Some(lost) => {
                let recovery = lanes.device_lost(lost.frame)?;
                next = lost.frame + 1;
                Some(LossRecord {
                    frame: lost.frame,
                    error: lost.error,
                    injected: lost.injected,
                    fds_before: lost.fds_before,
                    ledger_before: lost.ledger_before,
                    recovery,
                })
            }
            None => {
                next = plan.frames;
                None
            }
        };
        report.epochs.push(EpochReport {
            first_frame,
            candidate_vendors: choice
                .candidates
                .iter()
                .map(|candidate| candidate.adapter.vendor_id)
                .collect(),
            nvidia_devices_created: choice
                .candidates
                .iter()
                .filter(|candidate| {
                    candidate.adapter.vendor_id == VENDOR_NVIDIA && candidate.device_created
                })
                .count(),
            chosen: choice.chosen,
            rule_ms,
            rebuild_ms: body.rebuild_ms,
            frames_published: body.frames_published,
            fds_before_rule,
            fds_steady: body.fds_steady,
            ledger_steady: body.ledger_steady,
            loss,
            injected_loss,
            ledger_after_pass_drop: body.ledger_after_pass_drop,
            ledger_after_imports_drop: body.ledger_after_imports_drop,
            teardown_ms: body.teardown_ms + device_drop_ms,
            fds_after_device_drop,
        });
    }

    if lanes.lane() == StreamLane::L2 {
        for k in next..plan.frames {
            let slot = slot_of(k)?;
            let reference = production.write(slot, k)?;
            let started = Instant::now();
            let found = production.cpu_lane(slot)?;
            stream.cpu_lane_us.push(us_since(started));
            stream.publish(k, StreamLane::L2, &reference, &found)?;
        }
    }

    report.losses = lanes.losses().to_vec();
    report.final_lane = lanes.lane();
    report.l2_reason = lanes.l2_reason();
    report.published = stream.sequence.published();
    report.next_sequence = stream.sequence.next();
    report.gaps = stream.sequence.gaps().to_vec();
    report.gpu_frames = stream.gpu_frames;
    report.gpu_frames_equal = stream.gpu_frames_equal;
    report.l2_frames = stream.l2_frames;
    report.l2_frames_equal = stream.l2_frames_equal;
    report.l2_first_frame = stream.l2_first_frame;
    report.lines_compared = stream.lines_compared;
    report.lines_equal = stream.lines_equal;
    report.mismatched_frames = stream.mismatched_frames;
    report.resumes = stream.resumes;
    report.gpu_us = Percentiles::of(stream.gpu_us);
    report.cpu_lane_us = Percentiles::of(stream.cpu_lane_us);
    Ok(())
}

/// One device's frames, from `first`: imports the ring, builds the pass,
/// runs frames until the run ends or the device is lost, then drops the pass
/// and the imports, in that order. The caller drops the device.
fn run_epoch(
    device: &ComputeDevice<'_>,
    inputs: &[RingInput<'_>],
    production: &mut Production<'_>,
    plan: &RunPlan,
    first: u64,
    stream: &mut Stream,
) -> Result<EpochBody> {
    let rebuild_started = Instant::now();
    let imports = inputs
        .iter()
        .map(|input| input.import(device, ImportMemoryType::Lowest))
        .collect::<Result<Vec<ImportedBuffer<'_>>, GpuError>>()
        .context("importing the ring: there is no copy fallback")?;
    let mut pass = LineSumsPass::new(device, production.layout, &imports)?;
    let rebuild_ms = ms_since(rebuild_started);
    let fds_steady = FdCensus::take()?;
    let ledger_steady = device.ledger();

    let mut lost = None;
    let mut frames_published = 0;
    for k in first..plan.frames {
        let slot = slot_of(k)?;
        let reference = production.write(slot, k)?;
        let injection = plan.injection_at(k);
        let before = match injection {
            Some(_) => Some((FdCensus::take()?, device.ledger())),
            None => None,
        };
        match frame_on_gpu(
            device,
            &mut pass,
            slot,
            injection.map(|planned| planned.point),
        ) {
            Ok(outcome) => {
                stream
                    .gpu_us
                    .extend(outcome.gpu_time_ns.map(|nanoseconds| nanoseconds / 1e3));
                stream.publish(k, StreamLane::Gpu, &reference, &outcome.sums)?;
                frames_published += 1;
            }
            Err(error) if error.is_device_lost() => {
                stream.pending_loss = Some((k, Instant::now()));
                // A loss nobody armed is counted after it, and fails the
                // injected-only gate.
                let (fds_before, ledger_before) = match before {
                    Some(before) => before,
                    None => (FdCensus::take()?, device.ledger()),
                };
                lost = Some(LostFrame {
                    frame: k,
                    error: error.to_string(),
                    injected: injection.is_some(),
                    fds_before,
                    ledger_before,
                });
                break;
            }
            Err(error) => return Err(error).with_context(|| format!("frame {k}")),
        }
    }

    let teardown_started = Instant::now();
    drop(pass);
    let ledger_after_pass_drop = device.ledger();
    drop(imports);
    let ledger_after_imports_drop = device.ledger();
    Ok(EpochBody {
        rebuild_ms,
        frames_published,
        fds_steady,
        ledger_steady,
        lost,
        ledger_after_pass_drop,
        ledger_after_imports_drop,
        teardown_ms: ms_since(teardown_started),
    })
}

/// Dispatches the frame in `slot` and waits for it, with a loss armed at
/// `injection` first. An armed completion loss lets the submission pass and
/// strikes once its wait returns.
fn frame_on_gpu(
    device: &ComputeDevice<'_>,
    pass: &mut LineSumsPass<'_>,
    slot: usize,
    injection: Option<LossPoint>,
) -> Result<PassOutcome, GpuError> {
    if let Some(point) = injection {
        device.inject_device_loss(point)?;
    }
    let in_flight = pass.submit(slot)?;
    pass.complete(in_flight)
}

fn slot_of(k: u64) -> Result<usize> {
    Ok(usize::try_from(k % SLOTS as u64)?)
}

fn ms_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e3
}

fn us_since(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e6
}

fn gate(name: &str, pass: bool, detail: String) -> Gate {
    Gate {
        name: name.to_owned(),
        pass,
        detail,
    }
}

/// A gate over `runs`: passes when there is at least one and `check` passes
/// on each; the detail names each failure.
fn over_runs<'a>(
    name: &str,
    runs: impl IntoIterator<Item = &'a RunReport>,
    check: impl Fn(&RunReport) -> Result<(), String>,
) -> Gate {
    let mut checked = 0;
    let mut failures = Vec::new();
    for run in runs {
        checked += 1;
        if let Err(reason) = check(run) {
            failures.push(format!("{}: {reason}", run.name));
        }
    }
    let pass = checked > 0 && failures.is_empty();
    let detail = if checked == 0 {
        "no run to judge".to_owned()
    } else if failures.is_empty() {
        format!("{checked}/{checked} runs")
    } else {
        format!(
            "{}/{checked} runs; {}",
            checked - failures.len(),
            failures.join("; ")
        )
    };
    gate(name, pass, detail)
}

fn clean(run: &RunReport) -> Result<(), String> {
    match &run.error {
        Some(error) => Err(format!("the run failed: {error}")),
        None => Ok(()),
    }
}

/// A single loss recreated the device and the stream went on on the GPU.
fn recreated(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    let [injection] = run.injections[..] else {
        return Err("not a single-loss run".to_owned());
    };
    let expected = [DeviceLoss {
        sequence: injection.frame,
        recovery: Recovery::RecreateDevice,
    }];
    if run.losses != expected {
        return Err(format!("losses {:?}", run.losses));
    }
    let [lost, recreated] = &run.epochs[..] else {
        return Err(format!("{} epochs, not 2", run.epochs.len()));
    };
    if lost.injected_loss != Some(injection.point) {
        return Err(format!(
            "the first device's loss struck at {:?}",
            lost.injected_loss
        ));
    }
    if recreated.loss.is_some() || recreated.injected_loss.is_some() {
        return Err("the recreated device was lost too".to_owned());
    }
    if recreated.first_frame != injection.frame + 1 || run.final_lane != StreamLane::Gpu {
        return Err(format!(
            "the recreated device started at frame {} on lane {:?}",
            recreated.first_frame, run.final_lane
        ));
    }
    Ok(())
}

/// The stream reached its last frame with at most one gap per loss, each
/// gap the one lost frame.
fn gaps_bounded(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    if run.next_sequence != run.frames {
        return Err(format!(
            "the stream stopped before frame {}",
            run.next_sequence
        ));
    }
    if run.gaps.len() > run.injections.len() {
        return Err(format!(
            "{} gaps for {} losses",
            run.gaps.len(),
            run.injections.len()
        ));
    }
    let missing: u64 = run.gaps.iter().map(|gap| gap.missing).sum();
    for gap in &run.gaps {
        if gap.missing != 1 || run.injections.iter().all(|i| i.frame != gap.first_missing) {
            return Err(format!("gap {gap:?} is not one injected frame"));
        }
    }
    if run.published + missing != run.frames {
        return Err(format!(
            "{} published and {missing} missing of {}",
            run.published, run.frames
        ));
    }
    Ok(())
}

/// Every published frame equals the reference on every line.
fn frames_equal(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    let compared = run.published * u64::from(HEIGHT);
    if run.published == 0
        || run.gpu_frames + run.l2_frames != run.published
        || run.gpu_frames_equal != run.gpu_frames
        || run.l2_frames_equal != run.l2_frames
        || run.lines_compared != compared
        || run.lines_equal != compared
    {
        return Err(format!(
            "GPU {}/{} and L2 {}/{} frames equal, {}/{} lines (published {}; first mismatches \
             {:?})",
            run.gpu_frames_equal,
            run.gpu_frames,
            run.l2_frames_equal,
            run.l2_frames,
            run.lines_equal,
            run.lines_compared,
            run.published,
            run.mismatched_frames
        ));
    }
    Ok(())
}

/// The same fds before a loss and once rebuilt, none left by a torn-down
/// device, none left by the run.
fn fds_kept(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    let (Some(before), Some(after)) = (&run.fds_before_run, &run.fds_after_run) else {
        return Err("the run's fds were not counted".to_owned());
    };
    if before.open == 0 {
        return Err("the census found no fd at all".to_owned());
    }
    if before != after {
        return Err(format!(
            "{} fds before the run, {} after",
            before.open, after.open
        ));
    }
    if run.epochs.is_empty() {
        return Err("no epoch".to_owned());
    }
    for (index, epoch) in run.epochs.iter().enumerate() {
        if epoch.fds_before_rule != epoch.fds_after_device_drop {
            return Err(format!(
                "epoch {index}: {} fds before the rule, {} after the device was dropped",
                epoch.fds_before_rule.open, epoch.fds_after_device_drop.open
            ));
        }
        let Some(loss) = &epoch.loss else { continue };
        if loss.recovery == Recovery::RecreateDevice {
            let Some(next) = run.epochs.get(index + 1) else {
                return Err(format!("epoch {index}: no epoch after a recreation"));
            };
            if loss.fds_before != next.fds_steady {
                return Err(format!(
                    "epoch {index}: {} fds before the loss, {} once rebuilt",
                    loss.fds_before.open, next.fds_steady.open
                ));
            }
        }
    }
    Ok(())
}

/// The same live allocations before a loss and once rebuilt; the pass is
/// dropped before the imports and nothing outlives the teardown.
fn allocations_kept(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    if run.epochs.is_empty() {
        return Err("no epoch".to_owned());
    }
    let live = |ledger: &LedgerSnapshot| (ledger.owned_live, ledger.imported_live);
    for (index, epoch) in run.epochs.iter().enumerate() {
        let slots = SLOTS as u64;
        if live(&epoch.ledger_steady).1 != slots {
            return Err(format!(
                "epoch {index}: {} live imports for {slots} slots",
                epoch.ledger_steady.imported_live
            ));
        }
        if live(&epoch.ledger_after_pass_drop) != (0, slots) {
            return Err(format!(
                "epoch {index}: (owned, imported) live {:?} once the pass was dropped",
                live(&epoch.ledger_after_pass_drop)
            ));
        }
        if live(&epoch.ledger_after_imports_drop) != (0, 0) {
            return Err(format!(
                "epoch {index}: (owned, imported) live {:?} once the imports were dropped",
                live(&epoch.ledger_after_imports_drop)
            ));
        }
        let Some(loss) = &epoch.loss else { continue };
        if loss.recovery == Recovery::RecreateDevice {
            let Some(next) = run.epochs.get(index + 1) else {
                return Err(format!("epoch {index}: no epoch after a recreation"));
            };
            if live(&loss.ledger_before) != live(&next.ledger_steady) {
                return Err(format!(
                    "epoch {index}: (owned, imported) live {:?} before the loss, {:?} once \
                     rebuilt",
                    live(&loss.ledger_before),
                    live(&next.ledger_steady)
                ));
            }
        }
    }
    Ok(())
}

/// A double loss: recreated at the first, on L2 at the second, the stream
/// kept to its last frame on the CPU lane.
fn moved_to_l2(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    let [first, second] = run.injections[..] else {
        return Err("not a double-loss run".to_owned());
    };
    let expected = [
        DeviceLoss {
            sequence: first.frame,
            recovery: Recovery::RecreateDevice,
        },
        DeviceLoss {
            sequence: second.frame,
            recovery: Recovery::MoveToL2,
        },
    ];
    if run.losses != expected {
        return Err(format!("losses {:?}", run.losses));
    }
    if run.final_lane != StreamLane::L2 || run.l2_reason != Some(L2Reason::RepeatedDeviceLoss) {
        return Err(format!(
            "lane {:?} for reason {:?}",
            run.final_lane, run.l2_reason
        ));
    }
    if run.epochs.len() != 2 {
        return Err(format!("{} epochs, not 2", run.epochs.len()));
    }
    let l2_frames = run.frames - (second.frame + 1);
    if l2_frames == 0
        || run.l2_first_frame != Some(second.frame + 1)
        || run.l2_frames != l2_frames
        || run.l2_frames_equal != l2_frames
        || run.next_sequence != run.frames
    {
        return Err(format!(
            "L2 from frame {:?}: {}/{} frames equal of {l2_frames}, stream at {}",
            run.l2_first_frame, run.l2_frames_equal, run.l2_frames, run.next_sequence
        ));
    }
    Ok(())
}

/// Every loss was an injected one, where and when it was armed.
fn only_injected(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    if run.losses.len() != run.injections.len() {
        return Err(format!(
            "{} losses for {} injections",
            run.losses.len(),
            run.injections.len()
        ));
    }
    for (index, epoch) in run.epochs.iter().enumerate() {
        let planned = epoch
            .loss
            .as_ref()
            .and_then(|loss| run.injections.iter().find(|i| i.frame == loss.frame));
        match (&epoch.loss, planned) {
            (None, _) if epoch.injected_loss.is_none() => {}
            (Some(loss), Some(planned))
                if loss.injected && epoch.injected_loss == Some(planned.point) => {}
            _ => {
                return Err(format!(
                    "epoch {index}: loss {:?}, injected at {:?}",
                    epoch.loss.as_ref().map(|loss| (loss.frame, &loss.error)),
                    epoch.injected_loss
                ))
            }
        }
    }
    Ok(())
}

/// No frame copy, no frame-sized owned allocation, only the lane's imports,
/// on every device.
fn zero_copy_on_every_device(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    let variant = VARIANTS
        .iter()
        .find(|variant| variant.name == run.variant)
        .ok_or("unknown variant")?;
    let frame_bytes = u64::from(variant.stride) * u64::from(HEIGHT);
    if run.epochs.is_empty() {
        return Err("no epoch".to_owned());
    }
    for (index, epoch) in run.epochs.iter().enumerate() {
        let ledger = &epoch.ledger_after_imports_drop;
        let (ours, other) = match run.lane.import_kind() {
            ImportKind::DmaBuf => (
                ledger.imported_dma_buf_allocations,
                ledger.imported_host_allocations,
            ),
            ImportKind::HostPointer => (
                ledger.imported_host_allocations,
                ledger.imported_dma_buf_allocations,
            ),
        };
        let frame_sized_owned = frame_sized(&ledger.owned_allocation_bytes, frame_bytes);
        if !zero_copy(ledger.frame_copies, frame_sized_owned) || ours == 0 || other != 0 {
            return Err(format!(
                "epoch {index}: {} frame copies, {frame_sized_owned} frame-sized owned \
                 allocations, {ours} imports of the lane, {other} of the other",
                ledger.frame_copies
            ));
        }
    }
    Ok(())
}

/// No NVIDIA device chosen, created or enumerated in the run.
fn intel_only(run: &RunReport) -> Result<(), String> {
    clean(run)?;
    if run.epochs.is_empty() {
        return Err("no epoch".to_owned());
    }
    for (index, epoch) in run.epochs.iter().enumerate() {
        if epoch.chosen.vendor_id != VENDOR_INTEL
            || epoch.nvidia_devices_created != 0
            || epoch.candidate_vendors.contains(&VENDOR_NVIDIA)
        {
            return Err(format!(
                "epoch {index}: chose {} (vendor {:#x}) among vendors {:?}",
                epoch.chosen.name, epoch.chosen.vendor_id, epoch.candidate_vendors
            ));
        }
    }
    Ok(())
}

/// The verdict.
fn judge(environment: &Environment, plan: &[RunPlan], runs: &[RunReport]) -> Vec<Gate> {
    let singles = || runs.iter().filter(|run| run.injections.len() == 1);
    let doubles = || runs.iter().filter(|run| run.injections.len() == 2);
    let mut gates = Vec::new();

    let planned_singles = plan.iter().filter(|run| run.is_single()).count();
    let planned_doubles = plan.iter().filter(|run| run.is_double()).count();
    let every_single = LANES.iter().all(|&lane| {
        POINTS.iter().all(|&point| {
            SINGLE_FRAMES.iter().all(|&frame| {
                singles().any(|run| {
                    run.lane == lane
                        && run.frames == FRAMES
                        && run.injections == [Injection { frame, point }]
                })
            })
        })
    });
    let every_double = LANES.iter().all(|&lane| {
        POINTS.iter().all(|&point| {
            doubles().any(|run| run.lane == lane && run.injections.iter().all(|i| i.point == point))
        })
    });
    gates.push(gate(
        "the runs cover the plan",
        runs.len() == plan.len() && every_single && every_double && planned_doubles > 0,
        format!(
            "{} runs of {} planned: {} single losses (each lane x point x frame {:?}), {} \
             double losses ({:?})",
            runs.len(),
            plan.len(),
            planned_singles,
            SINGLE_FRAMES,
            planned_doubles,
            DOUBLE_FRAMES
        ),
    ));
    gates.push(over_runs(
        "a single loss recreates the device",
        singles(),
        recreated,
    ));
    gates.push(over_runs(
        "at most one sequence gap per loss",
        runs,
        gaps_bounded,
    ));
    gates.push(over_runs(
        "every published frame equals the reference",
        runs,
        frames_equal,
    ));
    gates.push(over_runs("no fd leak across a recovery", runs, fds_kept));
    gates.push(over_runs(
        "no allocation leak across a recovery",
        runs,
        allocations_kept,
    ));
    gates.push(over_runs(
        "a double loss ends on L2 with the stream kept",
        doubles(),
        moved_to_l2,
    ));
    gates.push(over_runs(
        "every loss is an injected one",
        runs,
        only_injected,
    ));
    gates.push(over_runs(
        "zero copy on every device",
        runs,
        zero_copy_on_every_device,
    ));
    let libraries_clean = !has_nvidia(&environment.icd_libraries_at_start)
        && !has_nvidia(&environment.icd_libraries_at_end)
        && !environment.icd_libraries_at_end.is_empty();
    let mut no_nvidia = over_runs("no NVIDIA device", runs, intel_only);
    no_nvidia.pass &= libraries_clean;
    no_nvidia.detail = format!(
        "{}; ICD libraries mapped at the end {:?} (loader driver files {:?})",
        no_nvidia.detail,
        environment.icd_libraries_at_end,
        environment
            .vk_driver_files
            .as_ref()
            .or(environment.vk_icd_filenames.as_ref())
    );
    gates.push(no_nvidia);
    gates
}

/// What the warm-ups show; it does not gate. The first device of the
/// process may leave open what the driver keeps for the instance.
fn recorded(warm_ups: &[RunReport]) -> Vec<Gate> {
    warm_ups
        .iter()
        .map(|run| {
            let fds = match (&run.fds_before_run, &run.fds_after_run) {
                (Some(before), Some(after)) => {
                    let added: Vec<String> = after
                        .by_target
                        .iter()
                        .filter_map(|(target, &count)| {
                            let earlier = before.by_target.get(target).copied().unwrap_or(0);
                            (count > earlier).then(|| format!("{target} +{}", count - earlier))
                        })
                        .collect();
                    format!(
                        "{} fds before, {} after; left open: {added:?}",
                        before.open, after.open
                    )
                }
                _ => "fds not counted".to_owned(),
            };
            gate(
                &format!("warm-up {}", run.name),
                run.error.is_none()
                    && run.fds_before_run == run.fds_after_run
                    && run.gpu_frames_equal == run.frames,
                format!(
                    "{}/{} frames equal; {fds}{}",
                    run.gpu_frames_equal,
                    run.frames,
                    run.error
                        .as_ref()
                        .map(|error| format!("; error: {error}"))
                        .unwrap_or_default()
                ),
            )
        })
        .collect()
}

fn summarise(runs: &[RunReport]) -> Summary {
    let resumes = |lane: StreamLane| {
        runs.iter()
            .flat_map(|run| &run.resumes)
            .filter(|resume| resume.lane == lane)
            .map(|resume| resume.loss_to_next_frame_ms)
            .collect::<Vec<f64>>()
    };
    let recreated_epochs = || {
        runs.iter()
            .flat_map(|run| run.epochs.iter().skip(1))
            .collect::<Vec<_>>()
    };
    let lost_epochs = || {
        runs.iter()
            .flat_map(|run| &run.epochs)
            .filter(|epoch| epoch.loss.is_some())
    };
    Summary {
        recreate_loss_to_next_frame_ms: Percentiles::of(resumes(StreamLane::Gpu)),
        l2_loss_to_next_frame_ms: Percentiles::of(resumes(StreamLane::L2)),
        recreate_rule_ms: Percentiles::of(
            recreated_epochs()
                .iter()
                .map(|epoch| epoch.rule_ms)
                .collect(),
        ),
        recreate_rebuild_ms: Percentiles::of(
            recreated_epochs()
                .iter()
                .map(|epoch| epoch.rebuild_ms)
                .collect(),
        ),
        lost_teardown_ms: Percentiles::of(lost_epochs().map(|epoch| epoch.teardown_ms).collect()),
        gpu_us: Percentiles::of(
            runs.iter()
                .filter_map(|run| run.gpu_us.as_ref().map(|gpu| gpu.p50))
                .collect(),
        ),
        cpu_lane_us: Percentiles::of(
            runs.iter()
                .filter_map(|run| run.cpu_lane_us.as_ref().map(|cpu| cpu.p50))
                .collect(),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_plan_covers_each_lane_point_and_frame() {
        let plan = plan().unwrap();
        assert_eq!(plan.len(), 18);
        for lane in LANES {
            let ours: Vec<&RunPlan> = plan.iter().filter(|run| run.lane == lane).collect();
            assert_eq!(ours.iter().filter(|run| run.is_single()).count(), 6);
            assert_eq!(ours.iter().filter(|run| run.is_double()).count(), 3);
        }
        for run in &plan {
            assert_eq!(run.frames, FRAMES);
            if run.is_double() {
                // Both losses fall within the window: the second moves to L2.
                let gap = run.injections[1].frame - run.injections[0].frame;
                assert!(gap < L2_LOSS_WINDOW_FRAMES);
                assert_eq!(run.expected[1], Recovery::MoveToL2);
            }
        }
        let names: std::collections::BTreeSet<&str> =
            plan.iter().map(|run| run.name.as_str()).collect();
        assert_eq!(names.len(), plan.len(), "names are unique");
    }

    #[test]
    fn plans_refuse_bad_injections() {
        let late = Injection {
            frame: FRAMES,
            point: LossPoint::Submit,
        };
        assert!(RunPlan::new(
            InputLane::Udmabuf,
            0,
            FRAMES,
            vec![late],
            vec![Recovery::RecreateDevice]
        )
        .is_err());
        assert!(RunPlan::new(InputLane::Udmabuf, 0, FRAMES, vec![late], Vec::new()).is_err());
        assert!(RunPlan::new(InputLane::Udmabuf, 9, FRAMES, Vec::new(), Vec::new()).is_err());
    }

    #[test]
    fn fd_kinds_drop_inode_numbers_only() {
        assert_eq!(fd_kind("socket:[48213]"), "socket:");
        assert_eq!(fd_kind("pipe:[7]"), "pipe:");
        assert_eq!(fd_kind("anon_inode:[eventfd]"), "anon_inode:[eventfd]");
        assert_eq!(fd_kind("anon_inode:sync_file"), "anon_inode:sync_file");
        assert_eq!(fd_kind("/dev/dri/renderD128"), "/dev/dri/renderD128");
    }

    #[test]
    fn the_census_sees_an_open_fd_and_not_itself() {
        // Other tests open fds meanwhile: only what this one opens is known.
        let pid = std::process::id();
        let file = std::fs::File::open("/proc/self/status").unwrap();
        let census = FdCensus::take().unwrap();
        drop(file);
        assert!(census.open > 0);
        assert!(census
            .by_target
            .contains_key(&format!("/proc/{pid}/status")));
        assert!(!census.by_target.contains_key(&format!("/proc/{pid}/fd")));
        assert_eq!(census.open, census.by_target.values().sum::<usize>());
    }

    #[test]
    fn a_gate_over_no_run_fails() {
        let gate = over_runs("empty", std::iter::empty(), |_| Ok(()));
        assert!(!gate.pass);
        let plan = plan().unwrap();
        let environment = Environment {
            vk_icd_filenames: Some(INTEL_ICD.to_owned()),
            vk_driver_files: None,
            vk_add_driver_files: None,
            icd_libraries_at_start: Vec::new(),
            icd_libraries_at_end: Vec::new(),
        };
        let gates = judge(&environment, &plan, &[]);
        assert!(!gates.is_empty());
        assert!(gates.iter().all(|gate| !gate.pass));
    }

    #[test]
    fn checks_name_what_a_run_lacks() {
        let plan = plan().unwrap();
        let mut run = RunReport::new(&plan[0]);
        // Nothing ran: every check refuses it.
        for check in [
            recreated,
            gaps_bounded,
            frames_equal,
            fds_kept,
            allocations_kept,
            zero_copy_on_every_device,
            intel_only,
        ] {
            assert!(check(&run).is_err());
        }
        assert!(moved_to_l2(&run).is_err(), "a single-loss run");
        run.error = Some("boom".to_owned());
        assert!(only_injected(&run).is_err());
    }
}
