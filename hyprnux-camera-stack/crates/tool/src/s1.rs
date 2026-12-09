//! The S1 bench: the GPU reads, in place, the pages the CPU wrote through a
//! memfd, and its per-line sums equal the CPU reference. S3 runs the same
//! bench through the other input lane ([`InputLane`]).
//!
//! For each variant (packing and stride) and each cache mode, one run:
//! - a ring of [`SLOTS`] input slots, each a sealed memfd imported once as a
//!   Vulkan storage buffer: turned into a udmabuf and imported as a dma-buf
//!   (lane `udmabuf`), or mapped a second time and imported by host pointer
//!   (lane `host-pointer`, which makes no udmabuf);
//! - per frame k, slot k % [`SLOTS`]: generate the values, compute the CPU
//!   reference from them, write the encoded frame through the memfd's shared
//!   mapping (inside a DMA_BUF_IOCTL_SYNC WRITE bracket on the udmabuf, when
//!   the lane has one, with the producer write-back of [`ProducerWriteBack`]),
//!   read it all back first in warm-cache mode, dispatch, wait on the
//!   exported sync_file, and judge every line ([`judge_frame`]);
//! - on three control frames ([`control_frames`]), after the reference and
//!   before the dispatch, one bit of one sample of one line is flipped
//!   through the mapping: the GPU must disagree with the reference on exactly
//!   that line, and agree with the flipped value.
//!
//! Nothing copies a frame: the imports are STORAGE_BUFFER only and of the
//! lane's kind, the kernel's input binding is each import's own buffer, and
//! the device memory ledger shows, per run, the lane's imports and no other,
//! no owned allocation as large as a frame and no frame copy ([`zero_copy`],
//! the gate the L1 lane of S5 fails by design).
//!
//! The producer write-back exists because the bracket alone does not make CPU
//! stores visible to a GPU that does not snoop (see `cpu_cache` in the uapi
//! crate); [`ProducerWriteBack::None`] keeps the bracket alone (on the
//! host-pointer lane, nothing at all), to measure exactly that, and the other
//! modes are the coherency experiments.
//!
//! S7 makes a run's ring first ([`Ring`]), lets the adapter rule try devices
//! on it with this producer ([`Ring::trial`]), then runs on the chosen device
//! ([`run_one_on_ring`]), keeping every frame's GPU sums. S9 takes the ring
//! apart ([`Ring::parts`]) to import it again on each recreated device while
//! its producer keeps writing.

use std::ffi::{CStr, CString};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    frame_sized, gpu_frequency, line_sums, render_node_power, CompletionPath, ComputeDevice,
    DeviceFacts, FrameLayout, GpuFrequency, ImportFacts, ImportKind, ImportMemoryType,
    ImportedBuffer, LedgerSnapshot, LineSums, LineSumsPass, Packing, PassFacts, PassOutcome,
    RenderMinor, RenderNodePower, RingInput, TrialProducer, TrialRing, VulkanInstance,
};
use hyprnux_camera_stack_uapi::{
    cache_line_bytes, page_size, round_up_to_page, store_fence, write_back_instruction, CpuAccess,
    DeviceMapping, DmaBuf, MappedMemfd, SealedMemfd, UdmabufDevice,
};
use serde::{Deserialize, Serialize};

use crate::synth::{frame_seed, Content, SplitMix64, SyntheticFrame};

/// Samples per line of the sensor mode the bench mirrors.
pub const WIDTH: u32 = 3856;
/// Lines per frame.
pub const HEIGHT: u32 = 2176;
/// Frames per run unless told otherwise.
pub const DEFAULT_FRAMES: u64 = 300;
/// Input slots per run, each imported once.
pub const SLOTS: usize = 4;
/// The fewest frames a run accepts: every slot is submitted three times, and
/// the three controls fall on distinct frames after the first round. With
/// the bracket alone, frame 0 was equal and frames 1 to 3 were not
/// [measured]: the first submission after the imports can make the CPU's
/// writes visible by itself [deduced: the kernel writes back a newly bound
/// object], so a run must not stop there.
pub const MIN_FRAMES: u64 = 12;
/// Mismatches kept in a report, per run.
const MISMATCHES_KEPT: usize = 16;

/// What the timing fields are, written into every report.
pub const TIMING_NOTE: &str = "timings are context, not results: one machine with a desktop \
     session running (see loadavg), GPU frequency sampled before and after each run; the \
     steady-state percentiles exclude frames 0..SLOTS (each slot's first submission), which are \
     listed apart";

/// The zero-copy gate (P6's "copy counter 0"): the device ledger counted no
/// frame copy during the run and no owned allocation as large as a frame.
pub fn zero_copy(frame_copies: u64, frame_sized_owned_allocations: usize) -> bool {
    frame_copies == 0 && frame_sized_owned_allocations == 0
}

/// The three frames of a run that carry a flipped bit: the first frame of the
/// second round but one, the middle frame and the last frame. `frames` is at
/// least [`MIN_FRAMES`].
pub fn control_frames(frames: u64) -> [u64; 3] {
    [SLOTS as u64 + 1, frames / 2, frames.saturating_sub(1)]
}

/// One frame format of the bench.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Variant {
    pub name: &'static str,
    pub packing: Packing,
    pub stride: u32,
    /// Samples with bits above bit 9 and garbage lines (16-bit containers only).
    pub high_bits: bool,
}

/// (a) unpacked 16-bit containers; (b) and (c) CSI-2 packed RAW10, with the
/// tight stride and with a 64-byte aligned one.
pub const VARIANTS: [Variant; 3] = [
    Variant {
        name: "a-unpacked16-stride7744",
        packing: Packing::Unpacked16,
        stride: 7744,
        high_bits: true,
    },
    Variant {
        name: "b-csi2-raw10-stride4820",
        packing: Packing::Csi2Raw10,
        stride: 4820,
        high_bits: false,
    },
    Variant {
        name: "c-csi2-raw10-stride4864",
        packing: Packing::Csi2Raw10,
        stride: 4864,
        high_bits: false,
    },
];

/// Whether the CPU reads the whole frame back before the dispatch.
///
/// Warm-cache shows only that clean lines resident in the CPU caches do not
/// change the GPU's reads: after a producer write-back every line the
/// read-back pulls in is clean, so it cannot fail where cold passes. Without
/// one, streaming the frame through the caches evicts some dirty lines to
/// memory, where the GPU sees them (an unflushed control was seen in 8 of 9
/// warm-cache runs and 0 of 9 cold ones [measured, X3]). What dirty lines do
/// is measured by the `none`, `even-half` and unflushed-control runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CacheMode {
    Cold,
    WarmCache,
}

/// Every variant runs in both cache modes, in this order.
pub const CACHE_MODES: [CacheMode; 2] = [CacheMode::Cold, CacheMode::WarmCache];

/// Which import carries the slots' pages to the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum InputLane {
    /// Each slot's memfd becomes a udmabuf, imported as DMA_BUF_EXT (L0a).
    Udmabuf,
    /// A second shared mapping of each slot's memfd, page-aligned, imported
    /// with VK_EXT_external_memory_host (L0c, O0b). No udmabuf is made, so the
    /// producer has no CPU-access bracket.
    HostPointer,
}

impl InputLane {
    /// The kind every import of the lane must have.
    pub fn import_kind(self) -> ImportKind {
        match self {
            Self::Udmabuf => ImportKind::DmaBuf,
            Self::HostPointer => ImportKind::HostPointer,
        }
    }

    /// Udmabufs a run of the lane makes: one per slot, or none.
    pub fn udmabufs_per_run(self) -> usize {
        match self {
            Self::Udmabuf => SLOTS,
            Self::HostPointer => 0,
        }
    }
}

/// What the CPU producer does so that its stores reach memory before the
/// GPU reads them, inside the write bracket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProducerWriteBack {
    /// Nothing: the DMA_BUF_IOCTL_SYNC bracket alone.
    None,
    /// Every line of the buffer is written back (CLFLUSHOPT), then SFENCE.
    CacheLines,
    /// Even frames write back the first half of the frame's bytes
    /// ([0, stride × height / 2)), odd frames nothing (experiment X3).
    EvenHalf,
    /// Every line is written with non-temporal 16-byte stores (MOVNTDQ),
    /// unaligned edges with ordinary stores written back, then SFENCE
    /// (experiment X4).
    NtStores,
}

impl ProducerWriteBack {
    /// The mode as the command line and the reports spell it.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::CacheLines => "cache-lines",
            Self::EvenHalf => "even-half",
            Self::NtStores => "nt-stores",
        }
    }
}

/// Where and how the bench runs.
#[derive(Debug, Clone)]
pub struct S1Config {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    pub frames: u64,
    pub write_back: ProducerWriteBack,
    /// The memory type of the imports (experiment X2).
    pub import_memory_type: ImportMemoryType,
    /// The controls' flipped bit is not written back (experiment X3).
    pub unflushed_control: bool,
    /// A new import and pass per frame instead of a ring imported once
    /// (experiment X6).
    pub reimport_each_frame: bool,
    pub lane: InputLane,
}

impl S1Config {
    /// Refuses a configuration the verdict could not judge.
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.frames >= MIN_FRAMES,
            "a run needs at least {MIN_FRAMES} frames (each slot submitted more than once, three \
             distinct controls after the first round); {} asked",
            self.frames
        );
        Ok(())
    }

    /// The imports a run makes: one per slot, or one per frame.
    pub fn imports_per_run(&self) -> u64 {
        if self.reimport_each_frame {
            self.frames
        } else {
            SLOTS as u64
        }
    }
}

/// The CPU and GPU state around a run: context for its timings.
#[derive(Debug, Clone, Serialize)]
pub struct RunContext {
    pub gpu_frequency_mhz: GpuFrequency,
    /// `/proc/loadavg` as read.
    pub loadavg: Option<String>,
}

/// Reads the run context of the device behind `render_minor`.
pub fn run_context(drm_class_dir: &Path, render_minor: RenderMinor) -> RunContext {
    RunContext {
        gpu_frequency_mhz: gpu_frequency(drm_class_dir, render_minor),
        loadavg: std::fs::read_to_string("/proc/loadavg")
            .ok()
            .map(|text| text.trim().to_owned()),
    }
}

/// The machine around a whole bench: run context and render-node power.
#[derive(Debug, Clone)]
pub struct Surroundings {
    pub context: RunContext,
    pub power: Vec<RenderNodePower>,
}

impl Surroundings {
    /// Reads them for the device behind `render_minor`.
    pub fn read(drm_class_dir: &Path, render_minor: RenderMinor) -> Result<Self> {
        Ok(Self {
            power: render_node_power(drm_class_dir)
                .with_context(|| format!("reading {}", drm_class_dir.display()))?,
            context: run_context(drm_class_dir, render_minor),
        })
    }
}

/// The whole bench, for one lane and one producer write-back.
#[derive(Debug, Clone, Serialize)]
pub struct S1Report {
    pub pass: bool,
    pub lane: InputLane,
    pub frames_per_run: u64,
    /// Runs of each variant in each cache mode: 1 for `s1`; S3 alternates
    /// lanes over several.
    pub rounds: u64,
    pub slots: usize,
    pub producer_write_back: ProducerWriteBack,
    pub import_memory_type: ImportMemoryType,
    pub unflushed_control: bool,
    pub reimport_each_frame: bool,
    pub cache_line_bytes: usize,
    pub write_back_instruction: &'static str,
    pub device: DeviceFacts,
    pub timing_note: &'static str,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub power_before: Vec<RenderNodePower>,
    pub power_after: Vec<RenderNodePower>,
    pub runs: Vec<RunReport>,
    /// Every device allocation of the process, by kind (S3's arms share one
    /// device, so this counts every arm; each run carries its own counts).
    pub ledger: LedgerSnapshot,
}

impl S1Report {
    /// The report of `runs`, made with `config` over `rounds` rounds. It
    /// passes only with every variant in both modes `rounds` times, at least
    /// one run, and every run passing.
    pub fn new(
        config: &S1Config,
        rounds: u64,
        device: DeviceFacts,
        before: Surroundings,
        after: Surroundings,
        runs: Vec<RunReport>,
        ledger: LedgerSnapshot,
    ) -> Self {
        let expected = VARIANTS.len() as u64 * CACHE_MODES.len() as u64 * rounds;
        Self {
            pass: !runs.is_empty()
                && runs.len() as u64 == expected
                && runs.iter().all(|run| run.pass && run.lane == config.lane),
            lane: config.lane,
            frames_per_run: config.frames,
            rounds,
            slots: SLOTS,
            producer_write_back: config.write_back,
            import_memory_type: config.import_memory_type,
            unflushed_control: config.unflushed_control,
            reimport_each_frame: config.reimport_each_frame,
            cache_line_bytes: cache_line_bytes(),
            write_back_instruction: write_back_instruction().name(),
            device,
            timing_note: TIMING_NOTE,
            context_before: before.context,
            context_after: after.context,
            power_before: before.power,
            power_after: after.power,
            runs,
            ledger,
        }
    }
}

/// One variant in one cache mode.
#[derive(Debug, Clone, Serialize)]
pub struct RunReport {
    pub name: String,
    pub lane: InputLane,
    pub variant: Variant,
    pub cache_mode: CacheMode,
    pub pass: bool,
    pub error: Option<String>,
    pub frame_bytes: u64,
    pub memfd_bytes: u64,
    pub memfd_pages: u64,
    /// Udmabufs made for the slots: one each on lane `udmabuf`, none on lane
    /// `host-pointer`.
    pub udmabufs_created: usize,
    /// One per slot (with a new import per frame, those of the first round).
    pub imports: Vec<ImportFacts>,
    /// Every import has STORAGE_BUFFER usage only: no transfer usage.
    pub inputs_storage_only: bool,
    /// Every import is of the lane's kind.
    pub imports_match_lane: bool,
    /// The imports the run must make: one per slot, or one per frame.
    pub expected_imports: u64,
    /// Imports of the lane's kind the device ledger counted during the run.
    pub ledger_imports_of_lane_kind: u64,
    /// Imports of the other kind it counted: must be 0.
    pub ledger_imports_of_other_kind: u64,
    pub pass_facts: Option<PassFacts>,
    /// The kernel's input binding (0) of every slot (of every frame, with a
    /// new import per frame) is that slot's import buffer.
    pub inputs_are_the_imports: bool,
    /// Device memory the run allocated for itself (result buffers), bytes.
    pub owned_allocations_during_run: Vec<u64>,
    /// Owned allocations as large as a frame: a copy would need one. Must be 0.
    pub frame_sized_owned_allocations: usize,
    /// Frame copies into device memory the ledger counted during the run.
    /// Must be 0.
    pub frame_copies: u64,
    pub frames: u64,
    /// Frames whose every line, the control line excepted, equals the reference.
    pub frames_equal: u64,
    /// Lines compared against the reference, control lines excluded.
    pub lines_compared: u64,
    /// Of those, the lines whose GPU sums equal the reference, counted.
    pub lines_equal: u64,
    /// Lines that differ, control lines excluded, over the run.
    pub mismatched_lines_total: u64,
    pub mismatches: Vec<Mismatch>,
    pub controls: Vec<ControlReport>,
    pub controls_detected: u64,
    /// With unflushed controls: every control line's GPU sums equal the
    /// unflipped reference, and no line differs.
    pub unflushed_controls_invisible: Option<bool>,
    /// Frames whose wrap line has an exact W above 2^32 - 1, so the GPU's W
    /// is right only if it wraps.
    pub frames_with_wrapped_line: u64,
    pub high_bit_samples: u64,
    pub garbage_lines: u64,
    pub completions: CompletionCounts,
    pub timings: Timings,
    pub per_frame: Vec<FrameRecord>,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub run_seconds: f64,
}

/// A line whose GPU sums differ from the reference.
#[derive(Debug, Clone, Serialize)]
pub struct Mismatch {
    pub frame: u64,
    pub line: u32,
    pub expected: LineSums,
    pub found: LineSums,
}

/// One flipped bit and what the GPU made of it.
#[derive(Debug, Clone, Serialize)]
pub struct ControlReport {
    pub frame: u64,
    pub line: u32,
    pub x: u32,
    pub bit: u32,
    /// Offset of the flipped byte from the start of the buffer.
    pub byte_offset: u64,
    /// The flipped byte's cache line was written back.
    pub flushed: bool,
    /// The GPU disagrees with the reference on that line and on no other.
    pub detected: bool,
    /// The GPU's sums of that line equal those of the flipped values.
    pub gpu_matches_flipped: bool,
    /// The GPU's sums of that line equal the unflipped reference.
    pub gpu_matches_reference: bool,
    pub mismatched_lines: Vec<u32>,
}

/// How each dispatch's completion was learnt.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CompletionCounts {
    /// Waited with poll(POLLIN) on the exported sync_file.
    pub sync_file_poll: u64,
    /// The export reported the fence already signalled.
    pub already_signalled: u64,
    /// Waited with vkWaitForFences.
    pub wait_for_fences: u64,
}

/// One frame, as measured.
#[derive(Debug, Clone, Serialize)]
pub struct FrameRecord {
    pub frame: u64,
    pub slot: usize,
    /// Import and pass creation, with a new import per frame.
    pub setup_us: Option<f64>,
    /// Writing the frame through the mapping (with non-temporal stores, the
    /// whole producer).
    pub encode_us: f64,
    /// Writing cache lines back, then SFENCE, when the mode does it.
    pub write_back_us: Option<f64>,
    pub wall_us: f64,
    pub gpu_us: Option<f64>,
    /// The lines [start, end) the producer wrote back (or stored
    /// non-temporally) this frame.
    pub written_back_lines: [u32; 2],
    /// Mismatched lines (the control line excepted) inside and outside that
    /// range.
    pub mismatched_inside: u32,
    pub mismatched_outside: u32,
    pub control: bool,
}

/// Percentiles of the steady state, and the first round apart.
#[derive(Debug, Clone, Serialize)]
pub struct Timings {
    pub note: &'static str,
    /// Wall time of frames 0..SLOTS, each a slot's first submission.
    pub first_round_wall_us: Vec<f64>,
    /// GPU time of the same frames, when the queue has timestamps.
    pub first_round_gpu_us: Vec<Option<f64>>,
    pub wall_us: Option<Percentiles>,
    pub gpu_us: Option<Percentiles>,
    pub encode_us: Option<Percentiles>,
    pub write_back_us: Option<Percentiles>,
    /// Encode plus write-back: what the producer spends per frame.
    pub producer_us: Option<Percentiles>,
    pub setup_us: Option<Percentiles>,
}

/// Nearest-rank percentiles, in microseconds.
#[derive(Debug, Clone, Serialize)]
pub struct Percentiles {
    pub samples: usize,
    /// The smallest sample and the 10th percentile: on a GPU shared with
    /// the desktop, other clients only ever add time, so these are the
    /// quantiles least moved by them.
    pub min: f64,
    pub p10: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub max: f64,
}

impl Percentiles {
    /// `None` for no sample.
    pub fn of(mut values: Vec<f64>) -> Option<Self> {
        values.sort_by(f64::total_cmp);
        let rank = |percent: usize| {
            let index = (values.len() * percent).div_ceil(100).max(1) - 1;
            values[index.min(values.len() - 1)]
        };
        let max = *values.last()?;
        Some(Self {
            samples: values.len(),
            min: values[0],
            p10: rank(10),
            p50: rank(50),
            p95: rank(95),
            p99: rank(99),
            max,
        })
    }
}

impl Timings {
    fn of(records: &[FrameRecord]) -> Self {
        let first = SLOTS.min(records.len());
        let (first_round, steady) = records.split_at(first);
        let collect = |value: &dyn Fn(&FrameRecord) -> Option<f64>| {
            Percentiles::of(steady.iter().filter_map(value).collect())
        };
        Self {
            note: TIMING_NOTE,
            first_round_wall_us: first_round.iter().map(|record| record.wall_us).collect(),
            first_round_gpu_us: first_round.iter().map(|record| record.gpu_us).collect(),
            wall_us: collect(&|record| Some(record.wall_us)),
            gpu_us: collect(&|record| record.gpu_us),
            encode_us: collect(&|record| Some(record.encode_us)),
            write_back_us: collect(&|record| record.write_back_us),
            producer_us: collect(&|record| {
                Some(record.encode_us + record.write_back_us.unwrap_or(0.0))
            }),
            setup_us: collect(&|record| record.setup_us),
        }
    }
}

/// One frame judged against its reference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Judgement {
    /// Lines compared, the control line excepted.
    pub lines_compared: u64,
    /// Of those, the lines whose sums are equal, counted one by one.
    pub lines_equal: u64,
    /// Every line whose sums differ, the control line included.
    pub mismatched: Vec<u32>,
    /// The lines that differ, the control line excepted.
    pub others: Vec<u32>,
}

/// Compares every line of `found` (the GPU's sums) with `reference`. Both
/// must hold exactly `height` lines, and `height` must not be 0; the control
/// line, when given, is left out of the comparison counts.
pub fn judge_frame(
    height: u32,
    reference: &[LineSums],
    found: &[LineSums],
    control_line: Option<u32>,
) -> Result<Judgement> {
    ensure!(height > 0, "a frame of no line cannot be judged");
    ensure!(
        reference.len() == height as usize,
        "the reference holds {} lines, the frame {height}",
        reference.len()
    );
    ensure!(
        found.len() == height as usize,
        "the GPU returned {} lines, the frame has {height}",
        found.len()
    );
    if let Some(line) = control_line {
        ensure!(line < height, "control line {line} is outside the frame");
    }
    let mut judgement = Judgement {
        lines_compared: 0,
        lines_equal: 0,
        mismatched: Vec::new(),
        others: Vec::new(),
    };
    for (line, (found, expected)) in (0u32..).zip(found.iter().zip(reference)) {
        let differs = found != expected;
        if differs {
            judgement.mismatched.push(line);
        }
        if Some(line) == control_line {
            continue;
        }
        judgement.lines_compared += 1;
        if differs {
            judgement.others.push(line);
        } else {
            judgement.lines_equal += 1;
        }
    }
    Ok(judgement)
}

/// Runs every variant in both cache modes on the device of
/// `config.render_minor` (an NVIDIA device is refused by
/// `ComputeDevice::open`). The host-pointer lane does not open the udmabuf
/// device.
pub fn run_s1(config: &S1Config) -> Result<S1Report> {
    config.check()?;
    let before = Surroundings::read(&config.drm_class_dir, config.render_minor)?;
    let (device, runs, ledger) = {
        let instance = VulkanInstance::new()?;
        let device = ComputeDevice::open(&instance, config.render_minor)?;
        let udmabuf = match config.lane {
            InputLane::Udmabuf => Some(UdmabufDevice::open(&config.udmabuf_device)?),
            InputLane::HostPointer => None,
        };
        let mut runs = Vec::new();
        for (index, variant) in (0u64..).zip(&VARIANTS) {
            for cache_mode in CACHE_MODES {
                runs.push(run_one(
                    &device,
                    udmabuf.as_ref(),
                    index,
                    variant,
                    cache_mode,
                    config,
                ));
            }
        }
        (device.facts().clone(), runs, device.ledger())
    };
    let after = Surroundings::read(&config.drm_class_dir, config.render_minor)?;
    Ok(S1Report::new(
        config, 1, device, before, after, runs, ledger,
    ))
}

/// One run of `variant` (the `variant_index`-th) in `cache_mode` on the lane
/// of `config`, on a ring of its own; `udmabuf` is needed by lane `udmabuf`
/// only. A failure is recorded in the run, never returned.
pub fn run_one(
    device: &ComputeDevice<'_>,
    udmabuf: Option<&UdmabufDevice>,
    variant_index: u64,
    variant: &Variant,
    cache_mode: CacheMode,
    config: &S1Config,
) -> RunReport {
    run_with(device, variant, cache_mode, config, |run, records| {
        let mut ring = Ring::new(udmabuf, variant, config.lane)?;
        measure(
            device,
            &mut ring,
            variant_index,
            config,
            run,
            records,
            &mut |_| Ok(()),
        )
    })
}

/// One run of the ring's variant (the `variant_index`-th) in `cache_mode` on
/// `ring`, whose lane must be that of `config`; `sink` receives the GPU's
/// sums of every frame, in order, and its error fails the run. A failure is
/// recorded in the run, never returned.
pub fn run_one_on_ring(
    device: &ComputeDevice<'_>,
    ring: &mut Ring,
    variant_index: u64,
    cache_mode: CacheMode,
    config: &S1Config,
    sink: &mut dyn FnMut(&[LineSums]) -> Result<()>,
) -> RunReport {
    let variant = ring.variant;
    run_with(device, &variant, cache_mode, config, |run, records| {
        measure(device, ring, variant_index, config, run, records, sink)
    })
}

/// The body of a run: `measure_fn` makes the frames, and the run's ledger,
/// imports and verdict are read around it.
fn run_with(
    device: &ComputeDevice<'_>,
    variant: &Variant,
    cache_mode: CacheMode,
    config: &S1Config,
    measure_fn: impl FnOnce(&mut RunReport, &mut Vec<FrameRecord>) -> Result<()>,
) -> RunReport {
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let mut run = RunReport::new(
        config.lane,
        variant,
        cache_mode,
        config.frames,
        context_before,
    );
    run.expected_imports = config.imports_per_run();
    let ledger_before = device.ledger();
    let started = Instant::now();
    let mut records = Vec::new();
    if let Err(error) = measure_fn(&mut run, &mut records) {
        run.error = Some(format!("{error:#}"));
    }
    run.run_seconds = started.elapsed().as_secs_f64();
    let ledger_after = device.ledger();
    run.owned_allocations_during_run = ledger_after.owned_since(&ledger_before).to_vec();
    run.frame_sized_owned_allocations =
        frame_sized(&run.owned_allocations_during_run, run.frame_bytes);
    run.frame_copies = ledger_after.frame_copies_since(&ledger_before);
    let kind = config.lane.import_kind();
    let other = match kind {
        ImportKind::DmaBuf => ImportKind::HostPointer,
        ImportKind::HostPointer => ImportKind::DmaBuf,
    };
    run.ledger_imports_of_lane_kind = ledger_after.imports_since(&ledger_before, kind);
    run.ledger_imports_of_other_kind = ledger_after.imports_since(&ledger_before, other);
    run.timings = Timings::of(&records);
    run.per_frame = records;
    run.inputs_storage_only =
        !run.imports.is_empty() && run.imports.iter().all(ImportFacts::storage_only);
    run.imports_match_lane =
        !run.imports.is_empty() && run.imports.iter().all(|facts| facts.kind == kind);
    if config.unflushed_control {
        run.unflushed_controls_invisible = Some(
            !run.controls.is_empty()
                && run.controls.iter().all(|control| {
                    control.gpu_matches_reference && control.mismatched_lines.is_empty()
                }),
        );
    }
    run.context_after = run_context(&config.drm_class_dir, config.render_minor);
    run.pass = run.passed();
    run
}

impl RunReport {
    /// An empty run (no frame, failing) to be filled by [`run_one`].
    pub(crate) fn new(
        lane: InputLane,
        variant: &Variant,
        cache_mode: CacheMode,
        frames: u64,
        context: RunContext,
    ) -> Self {
        let mode = match cache_mode {
            CacheMode::Cold => "cold",
            CacheMode::WarmCache => "warm-cache",
        };
        Self {
            name: format!("{}/{mode}", variant.name),
            lane,
            variant: *variant,
            cache_mode,
            pass: false,
            error: None,
            frame_bytes: 0,
            memfd_bytes: 0,
            memfd_pages: 0,
            udmabufs_created: 0,
            imports: Vec::new(),
            inputs_storage_only: false,
            imports_match_lane: false,
            expected_imports: 0,
            ledger_imports_of_lane_kind: 0,
            ledger_imports_of_other_kind: 0,
            pass_facts: None,
            inputs_are_the_imports: false,
            owned_allocations_during_run: Vec::new(),
            frame_sized_owned_allocations: 0,
            frame_copies: 0,
            frames,
            frames_equal: 0,
            lines_compared: 0,
            lines_equal: 0,
            mismatched_lines_total: 0,
            mismatches: Vec::new(),
            controls: Vec::new(),
            controls_detected: 0,
            unflushed_controls_invisible: None,
            frames_with_wrapped_line: 0,
            high_bit_samples: 0,
            garbage_lines: 0,
            completions: CompletionCounts::default(),
            timings: Timings::of(&[]),
            per_frame: Vec::new(),
            context_after: context.clone(),
            context_before: context,
            run_seconds: 0.0,
        }
    }

    /// The S1 verdict of a run. A run of no frame, of too few frames, without
    /// its three controls, whose imports (in the report or in the ledger) are
    /// not all of its lane, or that copied a frame fails, whatever its counts
    /// say.
    pub fn passed(&self) -> bool {
        self.error.is_none()
            && self.frames >= MIN_FRAMES
            && self.per_frame.len() as u64 == self.frames
            && self.frames_equal == self.frames
            && self.lines_compared > 0
            && self.lines_equal == self.lines_compared
            && self.mismatched_lines_total == 0
            && self.frames_with_wrapped_line == self.frames
            && self.controls.len() == control_frames(self.frames).len()
            && self
                .controls
                .iter()
                .all(|control| control.detected && control.gpu_matches_flipped)
            && self.inputs_storage_only
            && self.inputs_are_the_imports
            && self.imports.len() == SLOTS
            && self.imports_match_lane
            && self.expected_imports >= SLOTS as u64
            && self.ledger_imports_of_lane_kind == self.expected_imports
            && self.ledger_imports_of_other_kind == 0
            && self.udmabufs_created == self.lane.udmabufs_per_run()
            && zero_copy(self.frame_copies, self.frame_sized_owned_allocations)
    }
}

/// One input slot: the CPU's mapping of its memfd and, on lane `udmabuf`,
/// the udmabuf over that memfd. S5's copy lane uses it with no udmabuf.
pub(crate) struct Slot {
    pub(crate) dma_buf: Option<DmaBuf>,
    pub(crate) mapping: MappedMemfd,
}

/// Runs `access_fn` inside the CPU-access bracket of `dma_buf`, or bare when
/// the slot has no udmabuf (lane `host-pointer`: no exporter to tell, and
/// the import is of the same pages the CPU maps).
pub(crate) fn bracket<R>(
    dma_buf: Option<&DmaBuf>,
    access: CpuAccess,
    access_fn: impl FnOnce() -> R,
) -> Result<R> {
    match dma_buf {
        Some(dma_buf) => Ok(dma_buf.with_cpu_access(access, access_fn)?),
        None => Ok(access_fn()),
    }
}

/// The flipped bit of a control frame.
pub(crate) struct ControlPlan {
    pub(crate) line: u32,
    pub(crate) x: u32,
    pub(crate) bit: u32,
    pub(crate) byte_offset: u64,
    pub(crate) flushed: bool,
    pub(crate) expected: LineSums,
}

/// A frame written into its slot, before the dispatch.
struct Prepared {
    reference: Vec<LineSums>,
    produced: Produced,
    control: Option<ControlPlan>,
}

/// What the producer did for one frame.
pub(crate) struct Produced {
    encode_us: f64,
    write_back_us: Option<f64>,
    written_back_lines: Range<u32>,
}

/// Makes the [`SLOTS`] slots: a sealed memfd each (named `name`) and its CPU
/// mapping, plus its udmabuf (lane `udmabuf`) or a second mapping for the
/// device (lane `host-pointer`).
pub(crate) fn create_slots(
    udmabuf: Option<&UdmabufDevice>,
    name: &CStr,
    memfd_bytes: u64,
    lane: InputLane,
) -> Result<(Vec<Slot>, Vec<DeviceMapping>)> {
    let mut slots = Vec::with_capacity(SLOTS);
    let mut device_mappings = Vec::new();
    for _ in 0..SLOTS {
        let memfd = SealedMemfd::create(name, memfd_bytes)?;
        let dma_buf = match lane {
            InputLane::Udmabuf => Some(
                udmabuf
                    .context("lane udmabuf needs the udmabuf device")?
                    .create(&memfd)?,
            ),
            InputLane::HostPointer => {
                device_mappings.push(memfd.map_for_device()?);
                None
            }
        };
        slots.push(Slot {
            dma_buf,
            mapping: memfd.into_mapped()?,
        });
    }
    Ok((slots, device_mappings))
}

/// Imports slot `index` by the lane: its udmabuf, or its device mapping.
pub(crate) fn import_slot<'d>(
    device: &'d ComputeDevice<'d>,
    slots: &[Slot],
    device_mappings: &'d [DeviceMapping],
    index: usize,
    lane: InputLane,
    memory_type: ImportMemoryType,
) -> Result<ImportedBuffer<'d>> {
    let imported = match lane {
        InputLane::HostPointer => match device_mappings.get(index) {
            Some(mapping) => device.import_host_mapping(mapping, memory_type),
            None => bail!("slot {index} has no device mapping"),
        },
        InputLane::Udmabuf => match slots.get(index).and_then(|slot| slot.dma_buf.as_ref()) {
            Some(dma_buf) => device.import_dma_buf(dma_buf, memory_type),
            None => bail!("slot {index} has no udmabuf"),
        },
    };
    imported.context("the import failed, so the run fails: there is no copy fallback")
}

/// The input ring of one run: [`SLOTS`] slots of one variant's frames on one
/// lane, made before the device is chosen so that the adapter rule's trial
/// imports these very buffers.
pub struct Ring {
    variant: Variant,
    lane: InputLane,
    layout: FrameLayout,
    memfd_bytes: u64,
    slots: Vec<Slot>,
    device_mappings: Vec<DeviceMapping>,
}

/// The first frame index of a trial's frames, far above any run's, so that
/// the trial never writes a frame of the run.
pub(crate) const TRIAL_FRAME_BASE: u64 = 1 << 20;

/// What the producer writes one slot through: its udmabuf for the CPU-access
/// bracket (lane `udmabuf`), and the CPU mapping.
pub(crate) type SlotWriter<'r> = (Option<&'r DmaBuf>, &'r mut MappedMemfd);

/// A ring taken apart: what the producer writes through, and what a device
/// imports, slot by slot.
pub(crate) struct RingParts<'r> {
    pub(crate) layout: FrameLayout,
    pub(crate) writers: Vec<SlotWriter<'r>>,
    pub(crate) inputs: Vec<RingInput<'r>>,
}

impl Ring {
    /// Makes the slots of `variant` on `lane` (`udmabuf` is needed by lane
    /// `udmabuf` only).
    pub fn new(
        udmabuf: Option<&UdmabufDevice>,
        variant: &Variant,
        lane: InputLane,
    ) -> Result<Self> {
        let layout = FrameLayout::new(WIDTH, HEIGHT, variant.stride, variant.packing)?;
        let memfd_bytes = round_up_to_page(layout.frame_bytes());
        let name = CString::new(format!("hyprnux-s1-{}", variant.name))?;
        let (slots, device_mappings) = create_slots(udmabuf, &name, memfd_bytes, lane)?;
        Ok(Self {
            variant: *variant,
            lane,
            layout,
            memfd_bytes,
            slots,
            device_mappings,
        })
    }

    /// The ring as the adapter rule's trial imports it, and the producer that
    /// writes the trial's frames into it: the run's producer (variant
    /// `variant_index`, write-back `write_back`) on frames numbered from
    /// [`TRIAL_FRAME_BASE`].
    pub fn trial(
        &mut self,
        variant_index: u64,
        write_back: ProducerWriteBack,
    ) -> Result<(TrialRing<'_>, RingTrial<'_>)> {
        let high_bits = self.variant.high_bits;
        let RingParts {
            layout,
            writers,
            inputs,
        } = self.parts()?;
        let ring = TrialRing::new(layout, inputs)?;
        let frame = SyntheticFrame::new(layout, Content { high_bits });
        Ok((
            ring,
            RingTrial {
                frame,
                producer: Producer::new(layout, write_back, variant_index),
                writers,
            },
        ))
    }

    /// The ring's slots, as the producer writes them and as a device imports
    /// them by the lane: the udmabufs, or the device mappings.
    pub(crate) fn parts(&mut self) -> Result<RingParts<'_>> {
        let writers: Vec<SlotWriter<'_>> = self
            .slots
            .iter_mut()
            .map(|slot| (slot.dma_buf.as_ref(), &mut slot.mapping))
            .collect();
        let inputs = match self.lane {
            InputLane::Udmabuf => writers
                .iter()
                .map(|(dma_buf, _)| dma_buf.map(RingInput::DmaBuf))
                .collect::<Option<Vec<_>>>()
                .context("a slot of lane udmabuf has no udmabuf")?,
            InputLane::HostPointer => self
                .device_mappings
                .iter()
                .map(RingInput::HostMapping)
                .collect(),
        };
        Ok(RingParts {
            layout: self.layout,
            writers,
            inputs,
        })
    }
}

/// The trial's producer on a [`Ring`]: the S1 producer, writing frame
/// [`TRIAL_FRAME_BASE`] + round × [`SLOTS`] + slot into the slot.
pub struct RingTrial<'r> {
    frame: SyntheticFrame,
    producer: Producer,
    writers: Vec<SlotWriter<'r>>,
}

impl TrialProducer for RingTrial<'_> {
    fn produce(
        &mut self,
        slot: usize,
        round: u32,
    ) -> Result<Vec<LineSums>, Box<dyn std::error::Error + Send + Sync>> {
        let k = TRIAL_FRAME_BASE + u64::from(round) * SLOTS as u64 + u64::try_from(slot)?;
        let Some((dma_buf, mapping)) = self.writers.get_mut(slot) else {
            return Err(format!("the ring has no slot {slot}").into());
        };
        self.frame.generate(self.producer.variant_index, k);
        self.producer.produce(&self.frame, *dma_buf, mapping, k)?;
        Ok(self.frame.reference())
    }
}

fn measure(
    device: &ComputeDevice<'_>,
    ring: &mut Ring,
    variant_index: u64,
    config: &S1Config,
    run: &mut RunReport,
    records: &mut Vec<FrameRecord>,
    sink: &mut dyn FnMut(&[LineSums]) -> Result<()>,
) -> Result<()> {
    config.check()?;
    ensure!(
        ring.lane == config.lane,
        "the ring is of lane {:?}, the run of lane {:?}",
        ring.lane,
        config.lane
    );
    let variant = run.variant;
    let layout = ring.layout;
    run.frame_bytes = layout.frame_bytes();
    run.memfd_bytes = ring.memfd_bytes;
    run.memfd_pages = run.memfd_bytes / page_size();
    let Ring {
        slots,
        device_mappings,
        ..
    } = ring;
    let device_mappings: &[DeviceMapping] = device_mappings;
    run.udmabufs_created = slots.iter().filter(|slot| slot.dma_buf.is_some()).count();
    let mut frame = SyntheticFrame::new(
        layout,
        Content {
            high_bits: variant.high_bits,
        },
    );
    let mut producer = Producer::new(layout, config.write_back, variant_index);
    let controls = control_frames(run.frames);
    let flush_controls = config.write_back != ProducerWriteBack::None && !config.unflushed_control;

    if config.reimport_each_frame {
        run.inputs_are_the_imports = true;
        for k in 0..run.frames {
            let slot_index = usize::try_from(k % SLOTS as u64)?;
            let prepared = prepare(
                &mut frame,
                &mut producer,
                &mut slots[slot_index],
                k,
                controls.contains(&k).then_some(flush_controls),
                run,
            )?;
            let started = Instant::now();
            let import = import_slot(
                device,
                slots,
                device_mappings,
                slot_index,
                config.lane,
                config.import_memory_type,
            )?;
            if k < SLOTS as u64 {
                run.imports.push(import.facts().clone());
            }
            let handle = import.facts().buffer_handle;
            let inputs = [import];
            let mut pass = LineSumsPass::new(device, layout, &inputs)?;
            let setup_us = started.elapsed().as_secs_f64() * 1e6;
            let facts = pass.facts();
            run.inputs_are_the_imports &= facts.input_binding_handles == [handle];
            let completion = facts.completion_path;
            if run.pass_facts.is_none() {
                run.pass_facts = Some(facts);
            }
            let in_flight = pass.submit(0)?;
            let outcome = pass.complete(in_flight)?;
            sink(&outcome.sums)?;
            records.push(judge(
                run,
                k,
                slot_index,
                prepared,
                &outcome,
                completion,
                Some(setup_us),
            )?);
        }
        return Ok(());
    }

    let imports = (0..SLOTS)
        .map(|index| {
            import_slot(
                device,
                slots,
                device_mappings,
                index,
                config.lane,
                config.import_memory_type,
            )
        })
        .collect::<Result<Vec<_>>>()?;
    run.imports = imports.iter().map(|input| input.facts().clone()).collect();
    let mut pass = LineSumsPass::new(device, layout, &imports)?;
    let facts = pass.facts();
    run.inputs_are_the_imports = facts.input_binding_handles
        == run
            .imports
            .iter()
            .map(|facts| facts.buffer_handle)
            .collect::<Vec<_>>();
    let completion = facts.completion_path;
    run.pass_facts = Some(facts);
    for k in 0..run.frames {
        let slot_index = usize::try_from(k % SLOTS as u64)?;
        let slot = &mut slots[slot_index];
        let prepared = prepare(
            &mut frame,
            &mut producer,
            slot,
            k,
            controls.contains(&k).then_some(flush_controls),
            run,
        )?;
        if run.cache_mode == CacheMode::WarmCache {
            let digest = bracket(slot.dma_buf.as_ref(), CpuAccess::Read, || {
                slot.mapping.read_digest()
            })?;
            std::hint::black_box(digest);
        }
        let in_flight = pass.submit(slot_index)?;
        let outcome = pass.complete(in_flight)?;
        sink(&outcome.sums)?;
        records.push(judge(
            run, k, slot_index, prepared, &outcome, completion, None,
        )?);
    }
    Ok(())
}

/// Generates frame `k`, takes its reference, writes it into `slot`, and,
/// when `control` is `Some(flush)`, flips one bit (written back if `flush`).
fn prepare(
    frame: &mut SyntheticFrame,
    producer: &mut Producer,
    slot: &mut Slot,
    k: u64,
    control: Option<bool>,
    run: &mut RunReport,
) -> Result<Prepared> {
    frame.generate(producer.variant_index, k);
    let reference = frame.reference();
    run.high_bit_samples += u64::from(frame.high_bit_samples());
    run.garbage_lines += u64::from(frame.corrupted_line().is_some());
    run.frames_with_wrapped_line += u64::from(frame.wrap_line_wraps());
    let produced = producer.produce(frame, slot.dma_buf.as_ref(), &mut slot.mapping, k)?;
    let control = match control {
        Some(flush) => Some(flip_one_bit(
            &producer.layout,
            frame,
            slot,
            producer.variant_index,
            k,
            flush,
        )?),
        None => None,
    };
    Ok(Prepared {
        reference,
        produced,
        control,
    })
}

/// Judges one dispatch and enters it in the run.
fn judge(
    run: &mut RunReport,
    k: u64,
    slot: usize,
    prepared: Prepared,
    outcome: &PassOutcome,
    completion: CompletionPath,
    setup_us: Option<f64>,
) -> Result<FrameRecord> {
    let Prepared {
        reference,
        produced,
        control,
    } = prepared;
    let control_line = control.as_ref().map(|plan| plan.line);
    let judgement = judge_frame(HEIGHT, &reference, &outcome.sums, control_line)?;
    run.lines_compared += judgement.lines_compared;
    run.lines_equal += judgement.lines_equal;
    run.mismatched_lines_total += judgement.others.len() as u64;
    if judgement.others.is_empty() {
        run.frames_equal += 1;
    }
    for &line in &judgement.others {
        if run.mismatches.len() < MISMATCHES_KEPT {
            run.mismatches.push(Mismatch {
                frame: k,
                line,
                expected: reference[line as usize],
                found: outcome.sums[line as usize],
            });
        }
    }
    let inside = judgement
        .others
        .iter()
        .filter(|line| produced.written_back_lines.contains(line))
        .count();
    match (completion, outcome.already_signalled) {
        (CompletionPath::SyncFilePoll, false) => run.completions.sync_file_poll += 1,
        (CompletionPath::SyncFilePoll, true) => run.completions.already_signalled += 1,
        (CompletionPath::WaitForFences, _) => run.completions.wait_for_fences += 1,
    }
    if let Some(plan) = &control {
        let detected = judgement.mismatched == [plan.line];
        run.controls_detected += u64::from(detected);
        let found = outcome.sums.get(plan.line as usize);
        run.controls.push(ControlReport {
            frame: k,
            line: plan.line,
            x: plan.x,
            bit: plan.bit,
            byte_offset: plan.byte_offset,
            flushed: plan.flushed,
            detected,
            gpu_matches_flipped: found == Some(&plan.expected),
            gpu_matches_reference: found == reference.get(plan.line as usize),
            mismatched_lines: judgement
                .mismatched
                .iter()
                .copied()
                .take(MISMATCHES_KEPT)
                .collect(),
        });
    }
    // Line counts fit a u32: a frame has HEIGHT lines.
    let inside = u32::try_from(inside)?;
    let outside = u32::try_from(judgement.others.len())? - inside;
    Ok(FrameRecord {
        frame: k,
        slot,
        setup_us,
        encode_us: produced.encode_us,
        write_back_us: produced.write_back_us,
        wall_us: outcome.submit_to_complete.as_secs_f64() * 1e6,
        gpu_us: outcome.gpu_time_ns.map(|nanoseconds| nanoseconds / 1e3),
        written_back_lines: [
            produced.written_back_lines.start,
            produced.written_back_lines.end,
        ],
        mismatched_inside: inside,
        mismatched_outside: outside,
        control: control.is_some(),
    })
}

/// The CPU producer of one run.
pub(crate) struct Producer {
    layout: FrameLayout,
    mode: ProducerWriteBack,
    variant_index: u64,
    /// One line (or the tail), for non-temporal stores.
    scratch: Vec<u8>,
}

impl Producer {
    pub(crate) fn new(layout: FrameLayout, mode: ProducerWriteBack, variant_index: u64) -> Self {
        Self {
            layout,
            mode,
            variant_index,
            scratch: Vec::new(),
        }
    }

    /// Writes `frame` into a slot's `mapping` inside a WRITE bracket (when the
    /// slot has a udmabuf, `dma_buf`), with the mode's write-back before the
    /// bracket ends.
    pub(crate) fn produce(
        &mut self,
        frame: &SyntheticFrame,
        dma_buf: Option<&DmaBuf>,
        mapping: &mut MappedMemfd,
        k: u64,
    ) -> Result<Produced> {
        let layout = self.layout;
        let mode = self.mode;
        let variant_index = self.variant_index;
        let scratch = &mut self.scratch;
        bracket(dma_buf, CpuAccess::Write, || -> Result<Produced> {
            let started = Instant::now();
            if mode == ProducerWriteBack::NtStores {
                store_frame_non_temporal(frame, variant_index, &layout, mapping, scratch)?;
                return Ok(Produced {
                    encode_us: started.elapsed().as_secs_f64() * 1e6,
                    write_back_us: None,
                    written_back_lines: 0..layout.height(),
                });
            }
            frame.encode_into(variant_index, mapping.as_mut_slice())?;
            let encode_us = started.elapsed().as_secs_f64() * 1e6;
            let Some(bytes) = write_back_bytes(mode, k, &layout, mapping.len()) else {
                return Ok(Produced {
                    encode_us,
                    write_back_us: None,
                    written_back_lines: 0..0,
                });
            };
            let started = Instant::now();
            mapping.write_back(bytes.clone());
            store_fence();
            Ok(Produced {
                encode_us,
                write_back_us: Some(started.elapsed().as_secs_f64() * 1e6),
                written_back_lines: lines_of(&bytes, &layout),
            })
        })?
    }
}

/// The bytes `mode` writes back for frame `k`, `None` when it writes none.
fn write_back_bytes(
    mode: ProducerWriteBack,
    k: u64,
    layout: &FrameLayout,
    len: usize,
) -> Option<Range<usize>> {
    match mode {
        ProducerWriteBack::None | ProducerWriteBack::NtStores => None,
        ProducerWriteBack::CacheLines => Some(0..len),
        ProducerWriteBack::EvenHalf => k.is_multiple_of(2).then(|| {
            let half = usize::try_from(layout.frame_bytes() / 2).unwrap_or(usize::MAX);
            0..half.min(len)
        }),
    }
}

/// The lines whose every byte lies in `bytes`.
fn lines_of(bytes: &Range<usize>, layout: &FrameLayout) -> Range<u32> {
    let stride = layout.stride() as usize;
    let start = u32::try_from(bytes.start.div_ceil(stride)).unwrap_or(u32::MAX);
    let end = u32::try_from(bytes.end / stride).unwrap_or(u32::MAX);
    start.min(layout.height())..end.min(layout.height())
}

/// Encodes each line into `scratch`, stores it with non-temporal stores,
/// then the tail, then SFENCE.
fn store_frame_non_temporal(
    frame: &SyntheticFrame,
    variant_index: u64,
    layout: &FrameLayout,
    mapping: &mut MappedMemfd,
    scratch: &mut Vec<u8>,
) -> Result<()> {
    let stride = layout.stride() as usize;
    let frame_bytes = usize::try_from(layout.frame_bytes())?;
    ensure!(
        mapping.len() >= frame_bytes,
        "the slot is smaller than a frame"
    );
    let mut encoder = frame.encoder(variant_index);
    scratch.resize(stride, 0);
    for y in 0..layout.height() {
        encoder.line(y, scratch)?;
        ensure!(
            mapping.store_non_temporal(y as usize * stride, scratch),
            "line {y} does not fit the slot"
        );
    }
    scratch.resize(mapping.len() - frame_bytes, 0);
    encoder.tail(scratch);
    ensure!(
        mapping.store_non_temporal(frame_bytes, scratch),
        "the tail does not fit the slot"
    );
    store_fence();
    Ok(())
}

/// Flips one bit (0..=9) of one sample of one line (never line 0, which
/// holds the stamp) through the mapping, after the reference was taken; the
/// byte's cache line is written back when `flush` is set.
pub(crate) fn flip_one_bit(
    layout: &FrameLayout,
    frame: &SyntheticFrame,
    slot: &mut Slot,
    variant_index: u64,
    k: u64,
    flush: bool,
) -> Result<ControlPlan> {
    let mut rng = SplitMix64::new(frame_seed(variant_index, k, 2));
    let line = 1 + rng.below(layout.height() - 1);
    let x = rng.below(layout.width());
    let bit = rng.below(10);
    let (offset, bit_in_byte) = layout.packing().bit_location(x, bit)?;
    let byte_offset = u64::from(line) * u64::from(layout.stride()) + offset;
    let index = usize::try_from(byte_offset)?;
    let mapping = &mut slot.mapping;
    let flipped = bracket(slot.dma_buf.as_ref(), CpuAccess::ReadWrite, || {
        let flipped = mapping
            .as_mut_slice()
            .get_mut(index)
            .map(|byte| *byte ^= 1 << bit_in_byte)
            .is_some();
        if flush {
            mapping.write_back(index..index + 1);
            store_fence();
        }
        flipped
    })?;
    if !flipped {
        bail!("control byte {byte_offset} is outside the mapping");
    }
    let mut samples = frame.line(line).to_vec();
    samples[x as usize] ^= 1 << bit;
    Ok(ControlPlan {
        line,
        x,
        bit,
        byte_offset,
        flushed: flush,
        expected: line_sums(&samples),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sums(values: &[u32]) -> Vec<LineSums> {
        values
            .iter()
            .map(|&s| LineSums { s, w: s * 3, c: 0 })
            .collect()
    }

    #[test]
    fn percentiles_use_the_nearest_rank() {
        let values: Vec<f64> = (1..=100).map(f64::from).collect();
        let percentiles = Percentiles::of(values).unwrap();
        assert_eq!(percentiles.min, 1.0);
        assert_eq!(percentiles.p10, 10.0);
        assert_eq!(percentiles.p50, 50.0);
        assert_eq!(percentiles.p95, 95.0);
        assert_eq!(percentiles.p99, 99.0);
        assert_eq!(percentiles.max, 100.0);
        assert!(Percentiles::of(Vec::new()).is_none());
        assert_eq!(Percentiles::of(vec![7.0]).unwrap().p99, 7.0);
        // 296 steady frames: p99 is the 294th value, not the maximum.
        let steady = Percentiles::of((1..=296).map(f64::from).collect()).unwrap();
        assert_eq!((steady.p95, steady.p99, steady.max), (282.0, 294.0, 296.0));
    }

    #[test]
    fn variants_match_the_bench_sizes() {
        let sizes: Vec<u64> = VARIANTS
            .iter()
            .map(|variant| {
                FrameLayout::new(WIDTH, HEIGHT, variant.stride, variant.packing)
                    .unwrap()
                    .frame_bytes()
            })
            .collect();
        assert_eq!(sizes, [16_850_944, 10_488_320, 10_584_064]);
        assert_eq!(Packing::Csi2Raw10.line_bytes(WIDTH), 4820);
    }

    #[test]
    fn controls_are_distinct_and_after_the_first_round() {
        for frames in [MIN_FRAMES, 13, 20, 60, 300] {
            let controls = control_frames(frames);
            assert!(controls[0] >= SLOTS as u64, "{frames}");
            assert!(
                controls[0] < controls[1] && controls[1] < controls[2],
                "{frames}"
            );
            assert_eq!(controls[2], frames - 1);
        }
        assert_eq!(control_frames(300), [5, 150, 299]);
    }

    fn config(frames: u64) -> S1Config {
        S1Config {
            render_minor: RenderMinor::FIRST,
            udmabuf_device: PathBuf::from("/nonexistent"),
            drm_class_dir: PathBuf::from("/nonexistent"),
            frames,
            write_back: ProducerWriteBack::CacheLines,
            import_memory_type: ImportMemoryType::Lowest,
            unflushed_control: false,
            reimport_each_frame: false,
            lane: InputLane::Udmabuf,
        }
    }

    #[test]
    fn too_few_frames_are_refused() {
        assert!(config(0).check().is_err());
        assert!(config(10).check().is_err());
        assert!(config(MIN_FRAMES - 1).check().is_err());
        assert!(config(MIN_FRAMES).check().is_ok());
    }

    #[test]
    fn a_run_imports_once_per_slot_or_once_per_frame() {
        let mut config = config(60);
        assert_eq!(config.imports_per_run(), SLOTS as u64);
        config.reimport_each_frame = true;
        assert_eq!(config.imports_per_run(), 60);
        assert_eq!(InputLane::Udmabuf.import_kind(), ImportKind::DmaBuf);
        assert_eq!(
            InputLane::HostPointer.import_kind(),
            ImportKind::HostPointer
        );
        assert_eq!(InputLane::Udmabuf.udmabufs_per_run(), SLOTS);
        assert_eq!(InputLane::HostPointer.udmabufs_per_run(), 0);
    }

    fn context() -> RunContext {
        RunContext {
            gpu_frequency_mhz: GpuFrequency::default(),
            loadavg: None,
        }
    }

    /// A run of `lane` whose every count is consistent with `frames` frames
    /// all equal.
    fn clean_lane_run(lane: InputLane, frames: u64) -> RunReport {
        let mut run = RunReport::new(lane, &VARIANTS[1], CacheMode::Cold, frames, context());
        run.frames_equal = frames;
        run.lines_compared = (frames * u64::from(HEIGHT)).saturating_sub(3);
        run.lines_equal = run.lines_compared;
        run.frames_with_wrapped_line = frames;
        run.per_frame = (0..frames)
            .map(|frame| FrameRecord {
                frame,
                slot: 0,
                setup_us: None,
                encode_us: 0.0,
                write_back_us: None,
                wall_us: 0.0,
                gpu_us: None,
                written_back_lines: [0, HEIGHT],
                mismatched_inside: 0,
                mismatched_outside: 0,
                control: false,
            })
            .collect();
        run.controls = control_frames(frames)
            .iter()
            .map(|&frame| ControlReport {
                frame,
                line: 7,
                x: 0,
                bit: 0,
                byte_offset: 0,
                flushed: true,
                detected: true,
                gpu_matches_flipped: true,
                gpu_matches_reference: false,
                mismatched_lines: vec![7],
            })
            .collect();
        run.inputs_storage_only = true;
        run.inputs_are_the_imports = true;
        run.imports_match_lane = true;
        run.expected_imports = SLOTS as u64;
        run.ledger_imports_of_lane_kind = SLOTS as u64;
        run.udmabufs_created = lane.udmabufs_per_run();
        run.imports = vec![
            ImportFacts {
                kind: lane.import_kind(),
                handle_type: "DMA_BUF_EXT".into(),
                size_bytes: 0,
                usage: Vec::new(),
                usage_flags: Default::default(),
                buffer_handle: 0,
                handle_memory_type_bits: 0,
                buffer_memory_type_bits: 0,
                memory_type_choice: ImportMemoryType::Lowest,
                memory_type_index: 0,
                memory_type_flags: Vec::new(),
                dedicated_required: false,
                dedicated_preferred: false,
                dedicated_used: false,
            };
            SLOTS
        ];
        run
    }

    fn clean_run(frames: u64) -> RunReport {
        clean_lane_run(InputLane::Udmabuf, frames)
    }

    #[test]
    fn a_consistent_run_passes() {
        assert!(clean_run(MIN_FRAMES).passed());
        assert!(clean_run(300).passed());
        assert!(clean_lane_run(InputLane::HostPointer, 300).passed());
    }

    /// The ledger and the import facts must both show the lane's imports
    /// and no other; the host-pointer lane makes no udmabuf.
    #[test]
    fn imports_off_the_lane_fail_the_run() {
        let mut other_kind = clean_lane_run(InputLane::HostPointer, 60);
        other_kind.ledger_imports_of_other_kind = 1;
        assert!(!other_kind.passed(), "a dma-buf import on the host lane");
        let mut missing = clean_lane_run(InputLane::HostPointer, 60);
        missing.ledger_imports_of_lane_kind = SLOTS as u64 - 1;
        assert!(!missing.passed(), "fewer host imports than slots");
        let mut extra = clean_lane_run(InputLane::Udmabuf, 60);
        extra.ledger_imports_of_lane_kind = SLOTS as u64 + 1;
        assert!(!extra.passed(), "an import the run did not report");
        let mut mislabelled = clean_lane_run(InputLane::HostPointer, 60);
        mislabelled.imports_match_lane = false;
        assert!(!mislabelled.passed(), "an import of the wrong kind");
        let mut udmabuf_made = clean_lane_run(InputLane::HostPointer, 60);
        udmabuf_made.udmabufs_created = 1;
        assert!(!udmabuf_made.passed(), "a udmabuf on the host lane");
        let mut nothing_expected = clean_lane_run(InputLane::HostPointer, 60);
        nothing_expected.expected_imports = 0;
        nothing_expected.ledger_imports_of_lane_kind = 0;
        assert!(!nothing_expected.passed(), "no import expected nor made");
    }

    #[test]
    fn a_report_needs_every_run_of_every_round() {
        let surroundings = || Surroundings {
            context: context(),
            power: Vec::new(),
        };
        let device = DeviceFacts {
            adapter: hyprnux_camera_stack_gpu::AdapterSummary {
                name: String::new(),
                vendor_id: 0x8086,
                device_id: 0,
                api_version: String::new(),
                render_minor: Some(RenderMinor::FIRST),
                primary_minor: None,
                pci_address: None,
            },
            driver_version: 0,
            queue_family: 0,
            queue_family_flags: Vec::new(),
            enabled_extensions: Vec::new(),
            fence_sync_fd_export: true,
            timestamp_valid_bits: 36,
            timestamp_period_ns: 52.0,
            host_pointer_alignment: Some(4096),
            subgroups: hyprnux_camera_stack_gpu::SubgroupFacts {
                reported_size: 32,
                min_size: 8,
                max_size: 32,
                max_compute_workgroup_subgroups: 64,
                size_control: true,
                full_subgroups: true,
                executable_properties: true,
                arithmetic: true,
                shuffle: true,
            },
        };
        let mut config = config(60);
        config.lane = InputLane::HostPointer;
        let report = |runs: Vec<RunReport>, rounds: u64| {
            S1Report::new(
                &config,
                rounds,
                device.clone(),
                surroundings(),
                surroundings(),
                runs,
                LedgerSnapshot::default(),
            )
            .pass
        };
        let judged = |lane| {
            let mut run = clean_lane_run(lane, 60);
            run.pass = run.passed();
            run
        };
        let host = || judged(InputLane::HostPointer);
        assert!(report((0..6).map(|_| host()).collect(), 1));
        assert!(report((0..12).map(|_| host()).collect(), 2));
        assert!(
            !report((0..6).map(|_| host()).collect(), 2),
            "a round short"
        );
        assert!(!report(Vec::new(), 0), "no run at all");
        let mut wrong_lane: Vec<RunReport> = (0..6).map(|_| host()).collect();
        wrong_lane[3] = judged(InputLane::Udmabuf);
        assert!(!report(wrong_lane, 1), "a run of the other lane");
        let mut one_failed: Vec<RunReport> = (0..6).map(|_| host()).collect();
        one_failed[5].pass = false;
        assert!(!report(one_failed, 1), "a failed run");
    }

    /// The vacuous runs of the verifier's findings must fail.
    #[test]
    fn empty_short_and_uncontrolled_runs_fail() {
        let mut empty = clean_run(0);
        empty.controls.clear();
        assert!(!empty.passed(), "0 frames");
        assert!(!clean_run(10).passed(), "10 frames");
        let mut uncontrolled = clean_run(60);
        uncontrolled.controls.clear();
        assert!(!uncontrolled.passed(), "no control");
        let mut undetected = clean_run(60);
        undetected.controls[1].detected = false;
        assert!(!undetected.passed(), "a control missed");
        let mut unwrapped = clean_run(60);
        unwrapped.frames_with_wrapped_line -= 1;
        assert!(!unwrapped.passed(), "a frame without its wrap line");
    }

    #[test]
    fn a_frame_sized_owned_allocation_fails_the_run() {
        let mut run = clean_run(60);
        run.frame_bytes = 10_488_320;
        run.owned_allocations_during_run = vec![34_816, 10_488_320];
        run.frame_sized_owned_allocations =
            frame_sized(&run.owned_allocations_during_run, run.frame_bytes);
        assert_eq!(run.frame_sized_owned_allocations, 1);
        assert!(!run.passed());
        let mut copied = clean_run(60);
        copied.frame_copies = 60;
        assert!(!copied.passed(), "a counted frame copy");
        assert!(zero_copy(0, 0));
        assert!(!zero_copy(1, 0) && !zero_copy(0, 1));
        let mut not_in_place = clean_run(60);
        not_in_place.inputs_are_the_imports = false;
        assert!(!not_in_place.passed());
    }

    #[test]
    fn judging_counts_every_line() {
        let reference = sums(&[1, 2, 3, 4]);
        let same = judge_frame(4, &reference, &reference, None).unwrap();
        assert_eq!(same.lines_compared, 4);
        assert_eq!(same.lines_equal, 4);
        assert!(same.mismatched.is_empty() && same.others.is_empty());

        let found = sums(&[1, 9, 3, 8]);
        let differing = judge_frame(4, &reference, &found, None).unwrap();
        assert_eq!(differing.lines_equal, 2);
        assert_eq!(differing.others, [1, 3]);

        let controlled = judge_frame(4, &reference, &found, Some(1)).unwrap();
        assert_eq!(controlled.lines_compared, 3);
        assert_eq!(controlled.lines_equal, 2);
        assert_eq!(controlled.mismatched, [1, 3]);
        assert_eq!(controlled.others, [3]);
    }

    #[test]
    fn judging_refuses_short_and_empty_frames() {
        let reference = sums(&[1, 2, 3, 4]);
        assert!(judge_frame(4, &reference, &reference[..3], None).is_err());
        assert!(judge_frame(4, &reference[..3], &reference, None).is_err());
        assert!(judge_frame(0, &[], &[], None).is_err());
        assert!(judge_frame(4, &reference, &reference, Some(4)).is_err());
    }

    #[test]
    fn write_back_ranges_follow_the_mode() {
        let layout = FrameLayout::new(WIDTH, HEIGHT, 4864, Packing::Csi2Raw10).unwrap();
        let len = 10_584_064;
        assert_eq!(
            write_back_bytes(ProducerWriteBack::None, 0, &layout, len),
            None
        );
        assert_eq!(
            write_back_bytes(ProducerWriteBack::NtStores, 0, &layout, len),
            None
        );
        assert_eq!(
            write_back_bytes(ProducerWriteBack::CacheLines, 1, &layout, len),
            Some(0..len)
        );
        let half = write_back_bytes(ProducerWriteBack::EvenHalf, 2, &layout, len).unwrap();
        assert_eq!(half, 0..4864 * 1088);
        assert_eq!(lines_of(&half, &layout), 0..1088);
        assert_eq!(
            write_back_bytes(ProducerWriteBack::EvenHalf, 3, &layout, len),
            None
        );
        assert_eq!(lines_of(&(0..len), &layout), 0..HEIGHT);
    }
}
