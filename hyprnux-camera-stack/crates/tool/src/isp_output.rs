//! C2: the ISP pass (S1-S8) on the GPU, judged against the CPU lane with
//! P1's tolerance, then timed through S6's harness.
//!
//! **Inputs.** Every frame comes from the synth crate's OV08X40 generator
//! with the bench defects (one device, seed [`SEED`]), runs under the
//! static map and the mild shading grid of [`crate::isp_sensor`] and a
//! white balance away from unity. Each GPU frame is compared with the CPU
//! lane on the same frame: S1-S4, then S5-S8 through
//! `L2Lane::process_plane` on every frame (the lane's publish rule, which
//! skips frames when the CPU is slow, is a runtime policy not judged
//! here). A frame passes when its output buffer is within P1's tolerance
//! ([`OutputLayout::compare`](hyprnux_camera_stack_isp::OutputLayout::compare)),
//! its statistics slot is equal word for word (S8's ClippedOutputs counter
//! excepted), its defect list agrees (see [`DefectCounts`]), and S6
//! reports the same outcome. In `temporal`, a separate gate also compares
//! the state's ages after each frame ([`AgeDigests`]): S6 decides them in
//! integers, so they differ only where S5's f32 inputs did. ClippedOutputs
//! counts S8's pixels the CCM took above white: a floating-point decision, so it passes within P1's
//! share of far pixels (one in a thousand) instead of exactly. These checks
//! run one tile row per dispatch, a frame in submissions of eight
//! dispatches, so no dispatch and no submission runs long whatever the
//! kernel's speed. Every stream takes the driver's subgroup size.
//!
//! **Sections.**
//! - `sizes`: the quality bench's six output configurations (640x480 to
//!   the full 3852x2176; 1080p in V1), NV12, two frames (the second
//!   filtered against the first), RAW10 packed at stride 4820 and in
//!   16-bit containers at 7744. The two GPU outputs must
//!   be byte-identical where both run the same front (the sense front
//!   takes the packed streams at 1280x720 and 1080p V1, not the
//!   containers).
//! - `formats`: 1080p V1 in NV12, I420, BGRA, YUY2 and P010.
//! - `generic`: RAW12 RGGB, RAW8 GBRG on a 4-cell grid and 14-bit mono (the
//!   c1 cases) at 640x480, and at 1080p but on the 4-cell grid, where no
//!   1080p plans through `isp_reduce`.
//! - `temporal`: 30 frames of a moving edge (8 pixels a frame) and of an AE
//!   step (twice the exposure from frame 15), under both S6 motion tests,
//!   at 1080p V1; and the edge at full size (the `isp_full` kernel).
//! - `corrupt`: six frames of the corruption plan in 16-bit containers at
//!   640x480. The corrupt frame runs again to repeat the state.
//! - `dispatch`: 640x480 in two bands, whose output must be byte-identical
//!   to the one-row-per-band output.
//! - `settings`: the frame's words of lot L7 at 1080p V1, packed. Checked
//!   (P1): the two check frames under vibrance 0.5, −1 and 2, sharpness 1
//!   and 4, denoise 0 and 2, all of them away at once, and the strong even
//!   light's tone table; 12 frames of the moving edge under the temporal
//!   strengths 0.25, 0.625 and 2 and with `temporal` off on frames 4 to 7
//!   (ages compared). Measured on synthetic charts ([`SettingEffect`],
//!   each frame checked too): the slanted edge's contrast against
//!   sharpness, the colour chart's dull and vivid chroma and flat greys'
//!   codes against vibrance, a flat field's noise against denoise
//!   and against the temporal strength, and a ramp's top G codes under the
//!   strong even light. Then
//!   what each step costs at 1280x720, 1080p V1 and full size
//!   ([`SettingCost`]), recorded, not judged.
//! - `profile`: at 640x480, 1080p V1 and full size, RAW10 packed 4820, a
//!   probe frame at one tile row per dispatch sets the size's band count:
//!   the fewest bands that keep a dispatch under 100 ms. A size whose probe
//!   frame takes more than 4 s is not timed (the kernel driver cancels a
//!   submission after 20 s). At each timed size, S1-S8 runs thirty timed
//!   frames after ten untimed.
//! - `timing`: S6's harness, 50 warm-up and 300 recorded frames on the
//!   host-pointer lane, of S1-S8 with statistics in NV12 at 640x480,
//!   1280x720, 1080p V1, 3840x2160 and full size, RAW10 packed
//!   4820 and in 16-bit containers, back to back and, when the probe allows
//!   a period of at most 600 ms, paced at 1.25 times the probe frame. At
//!   640x480, 1080p V1 and full size, packed, S1-S8 without statistics runs
//!   back to back too: the statistics' cost is the difference of medians
//!   (and of p95s) of the two streams [deduced]. Each pass's GPU time comes
//!   from the stage stamps between the passes ([`PassTiming`]); both are
//!   set against the design's cost budget ([`StageCost`]). Probes and CPU
//!   references run before the thread is pinned. Each frame's statistics and defect list are
//!   compared with the CPU reference of its slot. ClippedOutputs is left out
//!   of that comparison: it counts S8's output, which follows the temporal
//!   history. Each stream records the device's other DRM clients over its
//!   run ([`crate::gpu_clients`]) and the load average at its end.
//! - `quick` (on request only): 10 warm-up and 60 recorded frames, back to
//!   back, at the same three sizes, the packed case with and without
//!   statistics: a short run for comparing two builds of the kernels by
//!   their minimum, p10 and median. Every checked frame of the other
//!   sections carries a digest of the GPU's side, so two builds' bits can
//!   be compared too.
//! - `resource` (on request only): the resource gates' round. S1-S8 with
//!   statistics in NV12, RAW10 packed, paced at 30 fps
//!   ([`PACED_30FPS_NS`], so a frame longer than it runs on the next tick
//!   and the missed ticks are counted),
//!   150 warm-up and 1800 recorded frames at 1280x720, 1080p V1 and full
//!   size, each stream after 60 s of our process idle (the heat and the
//!   other clients' baseline). The harness's resource ledger
//!   ([`crate::timing`], [`crate::ledger`]) gives each stream's GPU busy
//!   time and memory, CPU time, wake-ups, RSS and GT clock, judged by
//!   G1-G6 ([`ResourceGate`]); heat and fans against the idle stretch are
//!   reported, never judged (G7).
//! - `control` (on request only): the GT clock's answer to less work. The
//!   1280x720 and full-size streams of `resource`, each frame cut into
//!   [`CONTROL_DUTY`]'s 16 bands, of which each stream submits the first 1,
//!   2, 4, 8 or 16: that share of the frame's dispatches, in pass order;
//!   then the whole frame with a tail cut ([`TAIL_CUTS`]: S6, S7's luma or
//!   chroma filter, S7 or all three off, the tests-only tail kernels), so
//!   the tail's cost splits into S6, S7 and S8. Paced at 30 fps, 150
//!   warm-up and 600 recorded frames, no idle stretch, nothing judged (a
//!   partial frame never equals its reference). The ledger's busy share,
//!   clock and clock-normalised work per level map how much the GT clock
//!   falls with the work.
//!
//! Every timed stream has its GT clock sampled beside it by a separate
//! process ([`ClockSampling`]); each stream's and each pass's clock is the
//! sampler's reads inside their GPU intervals, and W their time at that
//! clock, at the RP0-equivalent ([`WorkClock`]).
//! - `lifecycle` (on request only): 50 cycles of create (instance, device,
//!   ring imports, pass), 30 paced 1080p V1 frames, destroy; every cycle
//!   back to the first one's fds, DRM clients, GPU memory and RSS
//!   ([`Lifecycle`]).
//! - `bands`: the full-size frame at the probe's band count, twice and four
//!   times as many, and one tile row per band; what each costs against the
//!   fewest, and how much of the input the plane pass loads again as its
//!   tiles' defect halo.
//! - `copy`: a copy kernel's bandwidth on this GPU (64 MiB between two
//!   device-local buffers), which turns each timed stream's bytes per frame
//!   (P15) into the time a pure copy of them would take.
//! - `zero-copy`: P6's input half. 1080p V1 frames go through the ISP
//!   pass from a udmabuf ring and from a host-pointer ring; the ledger must
//!   count the imports and no frame copy, and both lanes' outputs must be
//!   byte-identical and within P1 of the CPU lane.
//!
//! [`p8_frames`] gives [`crate::isp_adapter`] its ISP outputs on whatever
//! device the adapter rule chose.

use std::num::NonZeroUsize;
use std::ops::Range;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context as _, Result};
use gen::corrupt::CorruptPlan;
use gen::generate::Generator;
use gen::scene::{Chart, Content, Effects, ExposurePlan, PatchKind, Scene};
use gen::sensor::SensorDesc;
use hyprnux_camera_stack_gpu::{
    tick_difference, Binding, BufferMemory, BufferSpec, ComputeDevice, DeviceFacts, ImportKind,
    ImportedBuffer, InFlight, KernelCompletion, KernelPass, LedgerSnapshot, OwnedBytes, PassLayout,
    RenderMinor, Step, VulkanInstance, COPY_WORDS,
};
use hyprnux_camera_stack_isp::abi::s5;
use hyprnux_camera_stack_isp::cpu::temporal::{s5_differences, trace_cell, CellTrace, StateCopy};
use hyprnux_camera_stack_isp::cpu::{
    flag, run_fold, run_sensor_domain, DefectList, FoldInput, L2Lane, OpponentPlanes, SensorInput,
    SensorPlane, TemporalOutcome, TemporalState, KIND_COLD, KIND_HOT,
};
use hyprnux_camera_stack_isp::params::DPC_BANDS;
use hyprnux_camera_stack_isp::stats::{slot_flag, word as slot_word};
use hyprnux_camera_stack_isp::stream_plan;
use hyprnux_camera_stack_isp::{
    front_of, Counter, DefectMap, DefectThresholds, EntryPoint, Finish, FoldTables, FrameControls,
    FrameParams, Front, GainGrid, GpuDefects, HistogramBins, IspCut, IspPass, IspStream, Lift,
    Look, NoiseAtGain, NoiseModel, OutputComparison, OutputFormat, OutputLayout, OutputNoise,
    PassBytes, Plan, RawLayout, Rect, SensorConfig, SensorTables, SlotComparison, StatsSlot,
    StreamConfig, StreamTables, TemporalVariant, ToneCurve, Variant, RING_SLOTS,
};
use hyprnux_camera_stack_isp::{kernels, pass_layout, spec};
use hyprnux_camera_stack_route::FrameNoise;
use hyprnux_camera_stack_synth as gen;
use hyprnux_camera_stack_uapi::{pin_current_thread, thread_cpu_ns, DeviceMapping, UdmabufDevice};
use serde::Serialize;

use crate::gpu_clients::{self, SharedUse};
use crate::isp_quad::{FullField, PatternFacts, PatternMode};
use crate::isp_quality::rig::{frame_params as generated_params, OutputSize, CONFIGS};
use crate::isp_quality::sensor::split_padding;
use crate::isp_sensor::{
    cases, defect_effects, gain_grid, pack_frame, plan_name, plan_of, static_map, Case, Ring,
    ACTIVE, SEED, SENSOR_GAIN,
};
use crate::ledger::{
    load_average, open_fds, own_clients_now, proc_status, ClientTotals, ClockSampling, ClockTrace,
    IdleBaseline, Ledger, ThermalOutcome, WorkClock,
};
use crate::s1::{run_context, InputLane, Percentiles, RunContext};
use crate::s4::{lane_name, Gate};
use crate::timing::{
    check_stream, frame_row, run_stream, Cadence, FrameRecord, ResourceUse, StreamChecks,
    StreamPlan, StreamTimings, TimedOutcome, TimedPass, FRAME_COLUMNS, MONOTONIC, RECORDED_FRAMES,
    WARM_UP_FRAMES,
};

/// The report and the per-frame timing rows, written into the output
/// directory.
pub const REPORT_NAME: &str = "isp-output.json";
pub const FRAMES_NAME: &str = "isp-output-frames.tsv";

/// The bench's sections, in the order they run.
pub const SECTIONS: [&str; 12] = [
    "sizes",
    "formats",
    "generic",
    "temporal",
    "corrupt",
    "dispatch",
    "settings",
    "profile",
    "timing",
    "bands",
    "copy",
    "zero-copy",
];

/// The sections run by name only, never in a full run: `quick` (a short
/// run for comparing two builds of the kernels), `resource` (the resource
/// gates, paced at 30 fps), `control` (less work at the same cadence, for
/// the GT clock's answer), `lifecycle` (create, stream, destroy, 50
/// times), `code` (the compiler's statistics of every shipped kernel's
/// pipeline against the code budget), `corrupt-full` (`corrupt` at the full size, where the
/// sensor plane lives in the back state copy), `probe` (`quick` at 1280x720
/// and 1080p V1, packed: the sense front's streams) and `sense` (S5
/// records, defect lists and statistics against the CPU reference's, bit
/// for bit, on the sense front; today's Bayer reduce S5 off `cpu::fold`
/// reported per stream). A run holds one
/// timing section at most (`lifecycle`, `code`, `corrupt-full` and `sense`
/// are not ones).
pub const EXTRA_SECTIONS: [&str; 8] = [
    "quick",
    "resource",
    "control",
    "lifecycle",
    "code",
    "corrupt-full",
    "probe",
    "sense",
];

/// The design's capture period.
const PERIOD_NS: u64 = 35_000_000;
/// R, Gr, Gb, B: a daylight balance, away from unity.
const WHITE_BALANCE: [f32; 4] = [1.85, 1.0, 1.0, 1.55];
/// Frames of the exactness checks: the first fills the state, the second
/// is filtered against it.
const CHECK_FRAMES: u32 = 2;
/// Frames of a temporal sequence, the AE step's frame and factor, the
/// edge's speed (sensor pixels a frame).
const SEQUENCE_FRAMES: u64 = 30;
const AE_STEP_FRAME: u64 = 15;
const AE_STEP_FACTOR: f64 = 2.0;
const EDGE_SPEED: f64 = 8.0;
/// Frames of the corruption sequence.
const CORRUPT_FRAMES: u64 = 6;
/// Bands of the band check.
const CHECK_BANDS: u32 = 2;
/// The longest a timed dispatch may be planned to run.
const DISPATCH_BUDGET_NS: f64 = 100e6;
/// P5: full-size p95 (µs), and the stop rule's threshold.
const P5_P95_US: f64 = 17_500.0;
const P5_STOP_US: f64 = 35_000.0;
/// P16: the ISP pass with statistics and NV12, p95 (µs) at 1080p and at
/// full size, and the core medians (µs) at 640x480, 1080p and full size.
const P16_P95_1080P_US: f64 = 1650.0;
const P16_P95_FULL_US: f64 = 4800.0;
const P16_MEDIAN_VGA_US: f64 = 1000.0;
const P16_MEDIAN_1080P_US: f64 = 1350.0;
const P16_MEDIAN_FULL_US: f64 = 4400.0;
/// P16: the submit path's CPU p95 (µs).
const P16_SUBMIT_P95_US: f64 = 300.0;
/// P10: the GPU time statistics add at 1080p, p95 (µs).
const P10_STATS_P95_US: f64 = 150.0;

/// The profile and cost-budget sizes: 640x480, 1080p V1 and full size.
const VGA: OutputSize = OutputSize::new(640, 480);
const HD: OutputSize = OutputSize::with_variant(1920, 1080, Variant::V1);
const FULL: OutputSize = OutputSize::new(3852, 2176);

/// Where and how the bench runs.
#[derive(Debug, Clone)]
pub struct OutputBenchConfig {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    /// The CPU the bench thread is pinned to for the timed streams.
    pub cpu: usize,
    /// Only these sections (names as in [`SECTIONS`]); a partial run is
    /// for tuning and never passes.
    pub sections: Option<Vec<String>>,
    /// The checked frames start from the CPU lane's temporal state (the
    /// state, its ages and its clock copied into the GPU pass before each
    /// frame): P1 then judges each frame's arithmetic, not the stream's
    /// history. A diagnostic: a seeded run never passes.
    pub p1_seed_state: bool,
    /// The static map's defects times this (1: the bench's map): a scaling
    /// run of the sense front's fix-up, whose cost grows with the map.
    pub map_density: u32,
    /// This tool, which the timed streams run as `gt-clock` beside them.
    pub executable: PathBuf,
}

/// What every run shares.
struct Shared {
    sensor: SensorDesc,
    noise: NoiseAtGain,
    thresholds: DefectThresholds,
    bins: HistogramBins,
    map: DefectMap,
    threads: NonZeroUsize,
}

/// The device, the ring's imports and the shared tables.
struct Env<'p, 'd> {
    device: &'d ComputeDevice<'d>,
    imports: &'p [ImportedBuffer<'d>],
    shared: &'p Shared,
    /// The checked pairs seed the GPU's temporal state from the CPU's
    /// before each frame ([`OutputBenchConfig::p1_seed_state`]).
    seed_state: bool,
    /// How a timed stream samples the GT clock beside it (none for frames
    /// that are only checked).
    clock: Option<&'p ClockSampling>,
}

/// One stream to check: a case, an output size and its configuration.
struct Spec<'c> {
    case: &'c Case,
    size: OutputSize,
    config: StreamConfig,
    /// Row bands; `None` is one tile row per band.
    bands: Option<u32>,
    label: String,
    /// Compare the state's ages after each frame (the GPU's state then
    /// host-visible).
    ages: bool,
    /// Plan as the service's streams (with the quad field's phase sums,
    /// [`stream_plan`]) rather than the plain plan.
    stream: bool,
}

fn format_name(format: OutputFormat) -> &'static str {
    match format {
        OutputFormat::Nv12 => "nv12",
        OutputFormat::I420 => "i420",
        OutputFormat::Bgra => "bgra",
        OutputFormat::Yuy2 => "yuy2",
        OutputFormat::P010 => "p010",
    }
}

pub(crate) fn outcome_name(outcome: TemporalOutcome) -> &'static str {
    match outcome {
        TemporalOutcome::Updated => "updated",
        TemporalOutcome::Repeated => "repeated",
        TemporalOutcome::PassedCorrupt => "passed-corrupt",
    }
}

fn nv12() -> StreamConfig {
    StreamConfig::default()
}

/// The parameters of check frame `index`.
fn check_params(index: u32) -> FrameParams {
    FrameParams {
        frame_index: index,
        timestamp_ns: 1_000_000_000 + u64::from(index) * PERIOD_NS,
        white_balance: WHITE_BALANCE,
        ..FrameParams::default()
    }
}

/// The facts of one GPU stream.
#[derive(Debug, Clone, Serialize)]
pub struct PlanFacts {
    pub name: String,
    pub entry: EntryPoint,
    pub cut: IspCut,
    pub bands: u32,
    pub compiled_subgroup: Option<u32>,
    pub state_words: usize,
    /// The subgroup size of each of the pass's kernels.
    pub compiled_subgroups: Vec<Option<u32>>,
    /// The front that ran: `sense`, or `passes` with why the sense front
    /// refused the stream.
    pub front: String,
}

/// One GPU frame against the CPU lane.
#[derive(Debug, Clone, Serialize)]
pub struct FrameCheck {
    pub section: &'static str,
    pub stream: String,
    pub frame: u32,
    pub pass: bool,
    pub output: OutputComparison,
    /// The slot without S8's ClippedOutputs counter: the sensor domain's
    /// words, which must be equal.
    pub stats: Option<SlotComparison>,
    /// ClippedOutputs, CPU and GPU: S8's count of pixels the CCM took
    /// above white, decided in floating point, so a pixel at the edge may
    /// fall either side; it passes within P1's share of far pixels (one
    /// in a thousand).
    pub clipped_outputs: Option<(u32, u32)>,
    pub clipped_pass: bool,
    pub defects: DefectCounts,
    pub defects_pass: bool,
    pub cpu_outcome: &'static str,
    pub gpu_outcome: &'static str,
    pub reruns: u32,
    pub gpu_us: Option<f64>,
    /// The GPU's side of the frame hashed ([`gpu_digest`]): two builds of
    /// the kernels gave the same bits when every digest is equal.
    pub gpu_digest: String,
    /// The output samples alone hashed ([`output_digest`]): the image
    /// unchanged when the statistics change.
    pub output_digest: String,
    /// The state's ages after the frame, both sides (`temporal` only).
    pub ages: Option<AgeDigests>,
}

/// The temporal state's ages hashed ([`fnv1a`]) on each side: S6 decides
/// them in integers, so they are equal wherever both sides' S5 inputs and
/// states were. With them, where those inputs differ this frame, and the
/// first cell whose age differs traced on both sides' inputs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AgeDigests {
    pub cpu: String,
    pub gpu: String,
    /// Cells whose ages differ, and the largest difference (1/32 frame).
    pub differing: usize,
    pub max_difference: u8,
    /// S5's values differing CPU vs GPU: luma pixels, chroma cells.
    pub s5_differing: (usize, usize),
    /// The state copy each side wrote (S6's output as codes): luma
    /// pixels, chroma cells.
    pub state_differing: (usize, usize),
    /// The stream's first filtered frame with differing ages: its first
    /// such cell.
    pub trace: Option<Box<AgeTrace>>,
}

/// S6's age rule at one cell, on the CPU's inputs and on the GPU's (its S5
/// records and state copy read back), by the CPU's arithmetic
/// ([`trace_cell`]); `gpu_age` is the age the GPU stored.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AgeTrace {
    pub cell: (usize, usize),
    pub cpu: CellTrace,
    pub gpu: CellTrace,
    pub gpu_age: u8,
}

impl AgeDigests {
    fn of(cpu: &[u8], gpu: &[u8]) -> AgeDigests {
        let hash = |ages: &[u8]| format!("{:016x}", fnv1a(FNV_OFFSET, ages));
        let diffs = || cpu.iter().zip(gpu).map(|(c, g)| c.abs_diff(*g));
        AgeDigests {
            cpu: hash(cpu),
            gpu: hash(gpu),
            differing: diffs().filter(|&d| d > 0).count() + cpu.len().abs_diff(gpu.len()),
            max_difference: diffs().max().unwrap_or(0),
            s5_differing: (0, 0),
            state_differing: (0, 0),
            trace: None,
        }
    }

    fn equal(&self) -> bool {
        self.cpu == self.gpu
    }
}

/// The defect lists on both sides. Below the list capacity the listed
/// entries must be the same set. Past it, each side keeps the first
/// `capacity` detections in its own order (the GPU's atomic order is not
/// the CPU's scan order), so the two lists hold different entries by
/// design: there the counts must agree, both lists must be full, and every
/// GPU entry must be a detection of its kind at its sample in the CPU's
/// plane, inside the statistics window, listed once.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct DefectCounts {
    pub cpu_detections: u32,
    pub gpu_detections: u32,
    pub cpu_listed: usize,
    pub gpu_listed: usize,
    /// Either side found more detections than its list holds.
    pub overflow: bool,
    /// Listed entries the other side did not list.
    pub cpu_only: usize,
    pub gpu_only: usize,
    /// GPU entries that are no CPU detection of their kind, fall outside
    /// the window, or repeat.
    pub gpu_unconfirmed: usize,
}

impl DefectCounts {
    /// Compares `gpu` (any order) with `cpu`, confirming each GPU entry in
    /// the CPU's `plane` and `window`.
    pub(crate) fn of(
        cpu: &DefectList,
        gpu: &GpuDefects,
        plane: &SensorPlane,
        window: Rect,
    ) -> Self {
        let cpu_sorted = cpu.sorted();
        let mut gpu_sorted = gpu.entries.clone();
        gpu_sorted.sort_unstable();
        let only = |a: &[u32], b: &[u32]| a.iter().filter(|e| b.binary_search(e).is_err()).count();
        let mut gpu_unconfirmed = 0;
        for (i, &entry) in gpu_sorted.iter().enumerate() {
            let (x, y, kind) = DefectList::decode(entry);
            let wanted = match kind {
                KIND_HOT => flag::HOT,
                KIND_COLD => flag::COLD,
                _ => 0,
            };
            let inside =
                x >= window.x && x < window.right() && y >= window.y && y < window.bottom();
            let detected = plane.at(x, y).is_some_and(|(_, flags)| flags & wanted != 0);
            let repeated = i > 0 && gpu_sorted[i - 1] == entry;
            if !inside || !detected || repeated {
                gpu_unconfirmed += 1;
            }
        }
        Self {
            cpu_detections: cpu.entries().len() as u32 + cpu.dropped(),
            gpu_detections: gpu.detections,
            cpu_listed: cpu_sorted.len(),
            gpu_listed: gpu_sorted.len(),
            overflow: cpu.dropped() > 0 || gpu.detections as usize > gpu_sorted.len(),
            cpu_only: only(&cpu_sorted, &gpu_sorted),
            gpu_only: only(&gpu_sorted, &cpu_sorted),
            gpu_unconfirmed,
        }
    }

    pub(crate) fn pass(&self) -> bool {
        self.cpu_detections == self.gpu_detections
            && self.cpu_listed == self.gpu_listed
            && self.gpu_unconfirmed == 0
            && (self.overflow || (self.cpu_only == 0 && self.gpu_only == 0))
    }
}

/// Two GPU outputs that must be the same bytes.
#[derive(Debug, Clone, Serialize)]
pub struct IdentityCheck {
    pub section: &'static str,
    pub name: String,
    pub frame: u32,
    pub bytes: usize,
    pub differing_bytes: usize,
    pub identical: bool,
}

/// The checks' results.
#[derive(Debug, Default)]
struct Results {
    plans: Vec<PlanFacts>,
    checks: Vec<FrameCheck>,
    identities: Vec<IdentityCheck>,
}

impl Results {
    fn identity(&mut self, section: &'static str, name: String, frame: u32, a: &[u8], b: &[u8]) {
        let differing = if a.len() == b.len() {
            a.iter().zip(b).filter(|(x, y)| x != y).count()
        } else {
            a.len().max(b.len())
        };
        eprintln!(
            "{section} {name} f{frame}: {}",
            if differing == 0 {
                "identical".to_owned()
            } else {
                format!("{differing} bytes differ")
            }
        );
        self.identities.push(IdentityCheck {
            section,
            name,
            frame,
            bytes: a.len(),
            differing_bytes: differing,
            identical: differing == 0 && !a.is_empty(),
        });
    }
}

/// What one frame gave on both sides.
struct FrameRun {
    output: OutputComparison,
    stats: Option<SlotComparison>,
    clipped: Option<(u32, u32)>,
    defects: DefectCounts,
    cpu_outcome: TemporalOutcome,
    gpu_outcome: TemporalOutcome,
    reruns: u32,
    gpu_ns: Option<f64>,
    gpu_digest: String,
    output_digest: String,
    ages: Option<AgeDigests>,
}

/// One stream on both sides: the ISP pass and the CPU lane, each with its
/// own temporal state.
struct Pair<'p, 'd> {
    name: String,
    gpu: IspPass<'p, 'd>,
    cpu: L2Lane,
    case: Case,
    sensor: SensorConfig,
    cpu_out: Vec<u8>,
    gpu_out: Vec<u8>,
    /// Each frame starts from the CPU's temporal state.
    seeded: bool,
    /// The state's ages are compared after each frame.
    ages: bool,
    /// The GPU's state copy S6 reads next (`ages` only), and whether the
    /// stream has traced its first differing age.
    gpu_front: Option<StateCopy>,
    traced: bool,
}

/// The front `pass` took ([`PlanFacts::front`]): `sense`, or `passes`
/// with why the sense front refused the stream.
fn front_name(pass: &IspPass, layout: &RawLayout, plan: &Plan, sensor: &SensorConfig) -> String {
    match pass.front() {
        Front::Sense => "sense".to_string(),
        Front::Passes => {
            let (_, why) = front_of(layout, plan, sensor, true);
            format!("passes ({})", why.unwrap_or_default())
        }
    }
}

impl<'p, 'd> Pair<'p, 'd> {
    fn new(
        env: &Env<'p, 'd>,
        results: &mut Results,
        grid: &GainGrid,
        spec: &Spec<'_>,
    ) -> Result<Pair<'p, 'd>> {
        let shared = env.shared;
        let case = *spec.case;
        let size = spec.size;
        let plan = if spec.stream {
            stream_plan_size(&case.layout, size)?
        } else {
            plan_size(&case.layout, size)?
        };
        let name = format!(
            "{}/{}/{}{}",
            plan_name(&plan),
            case.name,
            format_name(spec.config.format),
            spec.label
        );
        let cpu = L2Lane::new(
            case.layout,
            plan.clone(),
            spec.config.clone(),
            shared.threads,
        )
        .with_context(|| format!("the CPU lane of {name}"))?;
        let sensor = SensorConfig::default();
        let mut gpu = IspPass::new(
            env.device,
            &IspStream {
                layout: &case.layout,
                plan: &plan,
                tables: cpu.tables(),
                sensor,
                static_map: Some(&shared.map),
                bands: 1,
                host_state: env.seed_state || spec.ages,
            },
        )
        .with_context(|| format!("the ISP pass of {name}"))?;
        let front = front_name(&gpu, &case.layout, &plan, &sensor);
        let rows = gpu.tiles().1;
        gpu.set_bands(spec.bands.unwrap_or(rows))?;
        for (slot, input) in env.imports.iter().enumerate() {
            gpu.bind_input(slot, input)?;
            gpu.write_tables(
                slot,
                &SensorTables {
                    grid,
                    thresholds: &shared.thresholds,
                    bins: &shared.bins,
                },
            )?;
        }
        results.plans.push(PlanFacts {
            name: name.clone(),
            entry: plan.entry,
            cut: gpu.cut(),
            bands: gpu.bands().len() as u32,
            compiled_subgroup: gpu.compiled_subgroup_size(),
            state_words: gpu.state_words()?,
            compiled_subgroups: gpu.compiled_subgroup_sizes(),
            front,
        });
        let bytes = usize::try_from(cpu.output_layout().size())?;
        Ok(Pair {
            name,
            gpu,
            cpu,
            case,
            sensor,
            cpu_out: vec![0; bytes],
            gpu_out: vec![0; bytes],
            seeded: env.seed_state,
            ages: spec.ages,
            gpu_front: None,
            traced: false,
        })
    }

    /// The ages after a frame on both sides, where S6's inputs differ, and
    /// the stream's first differing age traced (`before`: the CPU's state
    /// before the frame).
    fn trace_ages(
        &mut self,
        shared: &Shared,
        frame: &FrameParams,
        grid: &GainGrid,
        corrupt: bool,
        before: &TemporalState,
    ) -> Result<AgeDigests> {
        let gpu_x = self.gpu.read_s5()?;
        let gpu_after = self.gpu.read_state()?;
        let cpu_after = self.cpu.temporal().front_copy();
        let mut ages = AgeDigests::of(&cpu_after.age, &gpu_after.age);
        ages.s5_differing = s5_differences(self.cpu.linear(), &gpu_x);
        let count = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(u, v)| u != v).count();
        let chroma = cpu_after
            .c1
            .iter()
            .zip(&cpu_after.c2)
            .zip(gpu_after.c1.iter().zip(&gpu_after.c2))
            .filter(|(c, g)| c != g)
            .count();
        ages.state_differing = (count(&cpu_after.luma, &gpu_after.luma), chroma);
        let c = &self.cpu.tables().config;
        let period = c.period_ns.saturating_mul(u64::from(self.cpu.interval()));
        let tf = before.plan_frame(frame, c.temporal, c.temporal_variant, corrupt, period);
        let gpu_before = if self.seeded {
            Some(before.front_copy())
        } else {
            self.gpu_front.as_ref()
        };
        let first = cpu_after
            .age
            .iter()
            .zip(&gpu_after.age)
            .position(|(a, b)| a != b);
        if let (false, true, Some(i), Some(gpu_before)) = (
            self.traced,
            tf.update && tf.state_valid && tf.on,
            first,
            gpu_before,
        ) {
            let cw = self.cpu.plan().output.0 as usize / 2;
            let cell = (i % cw, i / cw);
            let noise =
                OutputNoise::new(&shared.noise, grid.mean_gain(), &self.cpu.tables().factors);
            ages.trace = Some(Box::new(AgeTrace {
                cell,
                cpu: trace_cell(self.cpu.linear(), before.front_copy(), &tf, &noise, cell),
                gpu: trace_cell(&gpu_x, gpu_before, &tf, &noise, cell),
                gpu_age: gpu_after.age[i],
            }));
            self.traced = true;
        }
        self.gpu_front = Some(gpu_after);
        Ok(ages)
    }

    /// Frame `frame` (already in ring slot `slot` as `bytes`) on both sides.
    fn run(
        &mut self,
        shared: &Shared,
        slot: usize,
        bytes: &[u8],
        frame: &FrameParams,
        grid: &GainGrid,
    ) -> Result<FrameRun> {
        if self.seeded {
            // The CPU lane's state as it is before this frame.
            self.gpu.seed_state(self.cpu.temporal())?;
        }
        self.gpu.prepare(slot, grid, &shared.noise, frame, None)?;
        let mut reruns = 0u32;
        let mut gpu_ns = 0.0;
        let gpu_outcome = loop {
            gpu_ns += submit_in_parts(&mut self.gpu, slot)?;
            let corrupt = self
                .gpu
                .read_stats(slot)?
                .is_some_and(|s| s.words()[slot_word::FLAGS] & slot_flag::CORRUPT != 0);
            match self.gpu.finish(slot, corrupt)? {
                Finish::Rerun if reruns == 0 => reruns += 1,
                Finish::Rerun => bail!("{}: a second rerun", self.name),
                Finish::Done(outcome) => break outcome,
            }
        };
        self.gpu.read_output(slot, &mut self.gpu_out)?;
        let gpu_stats = self.gpu.read_stats(slot)?;
        let gpu_defects = self.gpu.read_defects(slot)?;
        let gpu_digest = gpu_digest(
            self.gpu.output_layout(),
            &self.gpu_out,
            gpu_stats.as_ref(),
            &gpu_defects,
        )?;
        let output_digest = output_digest(self.gpu.output_layout(), &self.gpu_out)?;

        let input = SensorInput {
            layout: &self.case.layout,
            frame: bytes,
            plan: self.cpu.plan(),
            grid,
            thresholds: &shared.thresholds,
            bins: &shared.bins,
            static_map: Some(&shared.map),
            config: &self.sensor,
            frame_params: frame,
            slot_bands: self.gpu.bands().len() as u32,
        };
        let mut sensor = run_sensor_domain(&input, shared.threads)?;
        let cpu_before = self.ages.then(|| self.cpu.temporal().clone());
        let output = self.cpu.process_plane(
            &sensor.plane,
            sensor.corrupt,
            frame,
            &shared.noise,
            grid.mean_gain(),
            &mut self.cpu_out,
        )?;
        if let Some(stats) = sensor.stats.as_mut() {
            stats.counters_mut()[Counter::ClippedOutputs.index()] = output.clipped_outputs;
        }
        let ages = match cpu_before {
            Some(before) => Some(self.trace_ages(shared, frame, grid, sensor.corrupt, &before)?),
            None => None,
        };
        let comparison = self
            .cpu
            .output_layout()
            .compare(&self.cpu_out, &self.gpu_out)?;
        let (stats, clipped) = match (&sensor.stats, &gpu_stats) {
            (Some(cpu), Some(gpu)) => {
                let (mut cpu, mut gpu) = (cpu.clone(), gpu.clone());
                let i = Counter::ClippedOutputs.index();
                let clipped = (cpu.counters_mut()[i], gpu.counters_mut()[i]);
                cpu.counters_mut()[i] = 0;
                gpu.counters_mut()[i] = 0;
                (Some(cpu.compare(&gpu)), Some(clipped))
            }
            _ => (None, None),
        };
        Ok(FrameRun {
            output: comparison,
            stats,
            clipped,
            defects: DefectCounts::of(
                &sensor.defects,
                &gpu_defects,
                &sensor.plane,
                self.cpu.plan().window.rect,
            ),
            cpu_outcome: output.outcome,
            gpu_outcome,
            reruns,
            gpu_ns: Some(gpu_ns),
            gpu_digest,
            output_digest,
            ages,
        })
    }

    /// Runs frame `index` and records its check.
    #[allow(clippy::too_many_arguments)]
    fn check(
        &mut self,
        shared: &Shared,
        results: &mut Results,
        section: &'static str,
        slot: usize,
        bytes: &[u8],
        frame: &FrameParams,
        grid: &GainGrid,
    ) -> Result<()> {
        let run = self.run(shared, slot, bytes, frame, grid)?;
        let clipped_pass = run
            .clipped
            .is_some_and(|(cpu, gpu)| u64::from(cpu.abs_diff(gpu)) * 1000 <= run.output.pixels);
        let pass = run.output.passes()
            && matches!(run.stats, Some(SlotComparison::Equal { .. }))
            && clipped_pass
            && run.defects.pass()
            && run.gpu_outcome == run.cpu_outcome;
        let check = FrameCheck {
            section,
            stream: self.name.clone(),
            frame: frame.frame_index,
            pass,
            output: run.output,
            stats: run.stats,
            clipped_outputs: run.clipped,
            clipped_pass,
            defects: run.defects,
            defects_pass: run.defects.pass(),
            cpu_outcome: outcome_name(run.cpu_outcome),
            gpu_outcome: outcome_name(run.gpu_outcome),
            reruns: run.reruns,
            gpu_us: run.gpu_ns.map(|ns| ns / 1e3),
            gpu_digest: run.gpu_digest,
            output_digest: run.output_digest,
            ages: run.ages,
        };
        eprintln!(
            "{section} {} f{}: {} far {}/{} max {} stats {} clipped {:?} defects {} {:?} {}/{}{} gpu {} µs",
            check.stream,
            check.frame,
            if pass { "ok" } else { "FAIL" },
            check.output.far,
            check.output.pixels,
            check.output.max_diff,
            match &check.stats {
                Some(SlotComparison::Equal { .. }) => "equal".to_owned(),
                other => format!("{other:?}"),
            },
            check.clipped_outputs,
            check.defects_pass,
            check.defects,
            check.cpu_outcome,
            check.gpu_outcome,
            match &check.ages {
                Some(a) if a.equal() => " ages equal".to_owned(),
                Some(a) => format!(
                    " ages DIFFER ({} cells, max {}/32)",
                    a.differing, a.max_difference
                ),
                None => String::new(),
            },
            check.gpu_us.map_or("-".to_owned(), |us| format!("{us:.0}")),
        );
        results.checks.push(check);
        Ok(())
    }
}

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0100_0000_01b3;

fn fnv1a(hash: u64, bytes: &[u8]) -> u64 {
    bytes
        .iter()
        .fold(hash, |h, &b| (h ^ u64::from(b)).wrapping_mul(FNV_PRIME))
}

/// FNV-1a (64 bits) of the GPU's side of a frame: the output samples (row
/// padding and page tail left out, no stage writes them), the statistics
/// slot's words, the detection count and the listed defects sorted. Past
/// the list's capacity the listed entries are left out: which detections
/// get listed then follows the GPU's atomic order.
fn gpu_digest(
    layout: &OutputLayout,
    output: &[u8],
    stats: Option<&StatsSlot>,
    defects: &GpuDefects,
) -> Result<String> {
    let (samples, _) = split_padding(layout, output)?;
    let mut hash = fnv1a(FNV_OFFSET, &samples);
    for word in stats.map(StatsSlot::words).unwrap_or_default() {
        hash = fnv1a(hash, &word.to_le_bytes());
    }
    hash = fnv1a(hash, &defects.detections.to_le_bytes());
    if usize::try_from(defects.detections)? == defects.entries.len() {
        let mut entries = defects.entries.clone();
        entries.sort_unstable();
        for entry in entries {
            hash = fnv1a(hash, &entry.to_le_bytes());
        }
    }
    Ok(format!("{hash:016x}"))
}

/// FNV-1a (64 bits) of the GPU's output samples alone (row padding and
/// page tail left out): the first part of [`gpu_digest`].
fn output_digest(layout: &OutputLayout, output: &[u8]) -> Result<String> {
    let (samples, _) = split_padding(layout, output)?;
    Ok(format!("{:016x}", fnv1a(FNV_OFFSET, &samples)))
}

/// The texture scene's generator (the bench defects, no corruption).
fn texture(sensor: &SensorDesc) -> Result<Generator> {
    let scene = Scene::new(
        "texture",
        Content::Texture {
            low: 40.0,
            high: 700.0,
        },
    )?
    .with_effects(defect_effects(None))?;
    Ok(Generator::new(sensor.clone(), scene, SEED)?)
}

fn case_named<'c>(cases: &'c [Case], name: &str) -> Result<&'c Case> {
    cases
        .iter()
        .find(|case| case.name == name)
        .with_context(|| format!("no case {name}"))
}

/// The mild grid of `case` (its 4-cell phase).
fn mild_grid(case: &Case) -> Result<GainGrid> {
    gain_grid(2, 1.5, case.layout.quad().map_or((0, 0), |q| q.cell_phase))
}

/// The plan of `size` on `layout`, its crop included.
pub(crate) fn plan_size(layout: &RawLayout, size: OutputSize) -> Result<Plan> {
    hyprnux_camera_stack_isp::plan(layout, &size.request())
        .with_context(|| format!("planning {}", size.name()))
}

fn spec(case: &Case, size: OutputSize, config: StreamConfig) -> Spec<'_> {
    Spec {
        case,
        size,
        config,
        bands: None,
        label: String::new(),
        ages: false,
        stream: false,
    }
}

/// The plan of `size` on `layout` as a service stream with statistics and a
/// static map plans it ([`stream_plan`]: the quad field's phase sums where
/// the front takes them).
pub(crate) fn stream_plan_size(layout: &RawLayout, size: OutputSize) -> Result<Plan> {
    stream_plan(layout, &size.request(), &SensorConfig::default(), true)
        .with_context(|| format!("planning {}", size.name()))
}

/// `sizes`: every output configuration, packed and in containers: the
/// packed frames in slots 0 and 1, each container frame written into the
/// last slot before its check (the ring has three).
fn run_sizes(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    samples: &[Vec<u16>],
    packed: &Case,
    containers: &Case,
) -> Result<()> {
    let grid = mild_grid(packed)?;
    let packed_bytes = samples
        .iter()
        .map(|s| pack_frame(packed, s))
        .collect::<Result<Vec<_>>>()?;
    let container_bytes = samples
        .iter()
        .map(|s| pack_frame(containers, s))
        .collect::<Result<Vec<_>>>()?;
    let n = samples.len();
    let container_slot = RING_SLOTS - 1;
    ensure!(
        n <= container_slot,
        "the sizes section needs {n} packed slots and one more"
    );
    for (f, p) in packed_bytes.iter().enumerate() {
        ring.write(f, p)?;
    }
    for size in CONFIGS {
        let mut a = Pair::new(env, results, &grid, &spec(packed, size, nv12()))?;
        let mut b = Pair::new(env, results, &grid, &spec(containers, size, nv12()))?;
        // Packed and containers give the same bytes on the same front only:
        // the sense front's S5 is not the passes'.
        let same_front = a.gpu.front() == b.gpu.front();
        if !same_front {
            eprintln!(
                "sizes {} packed = containers: not compared, packed on {:?}, containers on {:?}",
                size.name(),
                a.gpu.front(),
                b.gpu.front()
            );
        }
        for f in 0..n {
            let frame = check_params(f as u32);
            a.check(
                env.shared,
                results,
                "sizes",
                f,
                &packed_bytes[f],
                &frame,
                &grid,
            )?;
            ring.write(container_slot, &container_bytes[f])?;
            b.check(
                env.shared,
                results,
                "sizes",
                container_slot,
                &container_bytes[f],
                &frame,
                &grid,
            )?;
            if same_front {
                results.identity(
                    "sizes",
                    format!("{} packed = containers", size.name()),
                    frame.frame_index,
                    &a.gpu_out,
                    &b.gpu_out,
                );
            }
        }
    }
    Ok(())
}

/// `formats`: 1080p V1 in every output format.
fn run_formats(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    samples: &[Vec<u16>],
    packed: &Case,
) -> Result<()> {
    let grid = mild_grid(packed)?;
    let bytes = samples
        .iter()
        .map(|s| pack_frame(packed, s))
        .collect::<Result<Vec<_>>>()?;
    for (f, b) in bytes.iter().enumerate() {
        ring.write(f, b)?;
    }
    for format in [
        OutputFormat::Nv12,
        OutputFormat::I420,
        OutputFormat::Bgra,
        OutputFormat::Yuy2,
        OutputFormat::P010,
    ] {
        let config = StreamConfig {
            format,
            ..StreamConfig::default()
        };
        let mut pair = Pair::new(env, results, &grid, &spec(packed, HD, config))?;
        for (f, b) in bytes.iter().enumerate() {
            let frame = check_params(f as u32);
            pair.check(env.shared, results, "formats", f, b, &frame, &grid)?;
        }
    }
    Ok(())
}

/// `generic`: the RAW12, RAW8 4-cell and mono cases.
fn run_generic(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    samples: &[Vec<u16>],
    cases: &[Case],
) -> Result<()> {
    for name in [
        "raw12-rggb-5784",
        "raw8-gbrg-quad-3904",
        "mono14-unpacked-7744",
    ] {
        let case = case_named(cases, name)?;
        let grid = mild_grid(case)?;
        let bytes = samples
            .iter()
            .map(|s| pack_frame(case, s))
            .collect::<Result<Vec<_>>>()?;
        for (f, b) in bytes.iter().enumerate() {
            ring.write(f, b)?;
        }
        // On the 4-cell grid (4-aligned, cell phase 2) no 1080p read area
        // centres within half an output pixel through `isp_reduce`, plain or
        // V1. Plain Bayer and mono take the planner's own 1080p.
        let sizes: &[OutputSize] = if case.layout.quad().is_some() {
            &[VGA]
        } else {
            &[VGA, OutputSize::new(1920, 1080)]
        };
        for &size in sizes {
            let mut pair = Pair::new(env, results, &grid, &spec(case, size, nv12()))?;
            for (f, b) in bytes.iter().enumerate() {
                let frame = check_params(f as u32);
                pair.check(env.shared, results, "generic", f, b, &frame, &grid)?;
            }
        }
    }
    Ok(())
}

/// One generated sequence through `pair`, each frame's parameters from its
/// AE metadata.
#[allow(clippy::too_many_arguments)]
fn run_sequence(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    pair: &mut Pair,
    generator: &Generator,
    frames: u64,
    section: &'static str,
    grid: &GainGrid,
) -> Result<()> {
    for index in 0..frames {
        let frame = generator.frame(index)?;
        let bytes = pack_frame(&pair.case, &frame.samples)?;
        let params = generated_params(&frame, WHITE_BALANCE, 1.0)?;
        let slot = (index as usize) % RING_SLOTS;
        ring.write(slot, &bytes)?;
        pair.check(env.shared, results, section, slot, &bytes, &params, grid)?;
    }
    Ok(())
}

/// `temporal`: the moving edge and the AE step under both motion tests at
/// 1080p V1, and the edge at full size.
fn run_temporal(env: &Env, ring: &mut Ring, results: &mut Results, packed: &Case) -> Result<()> {
    let grid = mild_grid(packed)?;
    let sensor = &env.shared.sensor;
    let edge = Scene::new(
        "moving-edge",
        Content::MovingEdge {
            speed: EDGE_SPEED,
            start: 1200.0,
            dark: 40.0,
            bright: 700.0,
        },
    )?
    .with_effects(defect_effects(None))?;
    let step = Scene::new(
        "ae-step",
        Content::Texture {
            low: 40.0,
            high: 350.0,
        },
    )?
    .with_effects(defect_effects(None))?
    .with_exposure(ExposurePlan::Step {
        at_frame: AE_STEP_FRAME,
        factor: AE_STEP_FACTOR,
    })?;
    let runs = [
        ("moving-edge", edge.clone(), HD),
        ("ae-step", step, HD),
        ("moving-edge", edge, FULL),
    ];
    for (label, scene, size) in runs {
        let generator = Generator::new(sensor.clone(), scene, SEED)?;
        for variant in TemporalVariant::ALL {
            let config = StreamConfig {
                temporal_variant: variant,
                ..StreamConfig::default()
            };
            let mut s = spec(packed, size, config);
            s.label = format!("/{label}/{}", variant.name());
            s.ages = true;
            let mut pair = Pair::new(env, results, &grid, &s)?;
            run_sequence(
                env,
                ring,
                results,
                &mut pair,
                &generator,
                SEQUENCE_FRAMES,
                "temporal",
                &grid,
            )?;
        }
    }
    Ok(())
}

/// `corrupt` (640x480) and `corrupt-full` (the full size): the corruption
/// plan's frames in containers.
fn run_corrupt(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    containers: &Case,
    size: OutputSize,
    section: &'static str,
) -> Result<()> {
    let grid = mild_grid(containers)?;
    let scene = Scene::new(
        "corrupt",
        Content::Texture {
            low: 40.0,
            high: 700.0,
        },
    )?
    .with_effects(defect_effects(Some(CorruptPlan::bench())))?;
    let generator = Generator::new(env.shared.sensor.clone(), scene, SEED)?;
    let mut s = spec(containers, size, nv12());
    s.label = "/corrupt".into();
    let mut pair = Pair::new(env, results, &grid, &s)?;
    run_sequence(
        env,
        ring,
        results,
        &mut pair,
        &generator,
        CORRUPT_FRAMES,
        section,
        &grid,
    )
}

/// `dispatch`: two bands at 640x480.
fn run_dispatch(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    samples: &[Vec<u16>],
    packed: &Case,
) -> Result<()> {
    let grid = mild_grid(packed)?;
    let bytes = samples
        .iter()
        .map(|s| pack_frame(packed, s))
        .collect::<Result<Vec<_>>>()?;
    for (f, b) in bytes.iter().enumerate() {
        ring.write(f, b)?;
    }
    let mut rows = Pair::new(env, results, &grid, &spec(packed, VGA, nv12()))?;
    let mut s = spec(packed, VGA, nv12());
    s.bands = Some(CHECK_BANDS);
    s.label = format!("/{CHECK_BANDS}-bands");
    let mut two = Pair::new(env, results, &grid, &s)?;
    for (f, b) in bytes.iter().enumerate() {
        let frame = check_params(f as u32);
        rows.check(env.shared, results, "dispatch", f, b, &frame, &grid)?;
        two.check(env.shared, results, "dispatch", f, b, &frame, &grid)?;
        results.identity(
            "dispatch",
            format!("{CHECK_BANDS} bands = one row per band"),
            frame.frame_index,
            &rows.gpu_out,
            &two.gpu_out,
        );
    }
    Ok(())
}

/// Frames of the settings' temporal sequences (the moving edge), with the
/// switch's off stretch.
const SETTINGS_SEQUENCE: u64 = 12;
const SETTINGS_OFF: Range<u64> = 4..8;
/// The flat field of the noise measures (DN above black, a mid-grey), and
/// the frames the temporal strengths average before the measure.
const FLAT_LEVEL: f64 = 200.0;
const FLAT_FRAMES: u64 = 16;
/// The ramp of the strong even light's measure (DN above black): its top
/// part is clipped by the sensor and, under the mild table, by the tone.
const RAMP_TOP: f64 = 1200.0;
/// The flat greys of vibrance's grey measure (DN above black): near
/// black, a mid-grey, a light grey and one just under the sensor's clip.
/// Not past it: a flat field there puts every pixel's CCM result on the
/// clipped-output counter's threshold (1.0), where the CPU and the GPU
/// part at the last bit and P1's clip count fails whatever the setting.
const GREY_LEVELS: [f64; 4] = [12.0, 200.0, 700.0, 900.0];
/// The values of each setting the effects run.
const SHARPNESS_STEPS: [f32; 4] = [0.0, 1.0, 2.0, 4.0];
const VIBRANCE_STEPS: [f32; 4] = [0.0, 0.5, 2.0, -1.0];
const DENOISE_STEPS: [f32; 3] = [0.0, 1.0, 2.0];
const STRENGTH_STEPS: [f32; 4] = [0.25, 0.625, 1.0, 2.0];

/// One value of a setting on a synthetic chart, and its measures.
#[derive(Debug, Clone, Serialize)]
pub struct EffectValue {
    pub value: String,
    pub measures: Vec<(&'static str, f64)>,
}

/// One setting's effect: its measure on a synthetic chart (the GPU output
/// of the stream's frames, each frame also checked against the CPU lane)
/// for each value, and whether it moved as the setting's page says.
#[derive(Debug, Clone, Serialize)]
pub struct SettingEffect {
    pub setting: &'static str,
    pub chart: &'static str,
    pub rule: &'static str,
    pub values: Vec<EffectValue>,
    pub pass: bool,
}

/// What one of the settings' steps costs at one size: S1-S8 with
/// statistics, NV12, packed, at the probe's bands, GPU time (µs). On the
/// same pass, after an untimed block at the defaults, each round runs
/// every step as a block at the defaults then a block at the step (each
/// [`PROFILE_FRAMES`] timed frames after [`PROFILE_WARM_UP`]);
/// [`COST_ROUNDS`] rounds. The pairing keeps the GPU's clock changes, which
/// moved whole blocks by more than the steps cost, out of the deltas; the
/// step `defaults` against itself shows what is left of them.
#[derive(Debug, Clone, Serialize)]
pub struct SettingCost {
    pub plan: String,
    pub step: &'static str,
    pub bands: u32,
    /// Over the step's frames of every round.
    pub min_us: f64,
    pub median_us: f64,
    pub p95_us: f64,
    /// The median over the rounds of the step block's median less its
    /// paired defaults block's [deduced].
    pub median_delta_us: f64,
}

/// Rounds of the settings' costs.
const COST_ROUNDS: usize = 3;

/// `settings`' measures; its checks are in the bench's checks.
#[derive(Debug, Clone, Serialize)]
pub struct SettingsBench {
    pub effects: Vec<SettingEffect>,
    pub costs: Vec<SettingCost>,
    /// `/proc/loadavg` before and after the cost runs: other lots' GPU and
    /// CPU work runs beside this bench, so the costs are read with it.
    pub load_before: String,
    pub load_after: String,
}

/// The settings' values the exactness checks run on the texture's check
/// frames, each with the others at their defaults, and all of them away
/// at once.
fn settings_cases() -> Vec<(&'static str, FrameControls)> {
    let d = FrameControls::default();
    vec![
        ("vibrance-0.5", FrameControls { vibrance: 0.5, ..d }),
        (
            "vibrance-minus-1",
            FrameControls {
                vibrance: -1.0,
                ..d
            },
        ),
        ("vibrance-2", FrameControls { vibrance: 2.0, ..d }),
        (
            "sharpness-1",
            FrameControls {
                sharpness: 1.0,
                ..d
            },
        ),
        (
            "sharpness-4",
            FrameControls {
                sharpness: 4.0,
                ..d
            },
        ),
        ("denoise-0", FrameControls { denoise: 0.0, ..d }),
        ("denoise-2", FrameControls { denoise: 2.0, ..d }),
        (
            "all",
            FrameControls {
                temporal: true,
                temporal_strength: 2.0,
                denoise: 2.0,
                sharpness: 4.0,
                vibrance: 2.0,
            },
        ),
    ]
}

/// The strong even light's tone table on `transfer` (no lift, the neutral
/// look with its headroom).
fn strong_curve(transfer: hyprnux_camera_stack_isp::Transfer) -> ToneCurve {
    ToneCurve::of_look(Lift::NONE, &Look::NEUTRAL.with_headroom(true), transfer)
}

/// Takes the strong even light's table on both sides of `pair`.
fn strong_tone(pair: &mut Pair) -> Result<()> {
    let curve = strong_curve(pair.gpu.transfer());
    pair.gpu.set_tone(&curve)?;
    pair.cpu.set_tone(&curve)?;
    Ok(())
}

/// A frame's controls by its index in a sequence.
type ControlsOf = Box<dyn Fn(u64) -> FrameControls>;

/// `frames` of `generator` through `pair`, frame `i` under `controls(i)`
/// and the white balance `wb`, each checked in `settings`.
#[allow(clippy::too_many_arguments)]
fn run_controlled(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    pair: &mut Pair,
    generator: &Generator,
    frames: u64,
    grid: &GainGrid,
    wb: [f32; 4],
    controls: &dyn Fn(u64) -> FrameControls,
) -> Result<()> {
    for index in 0..frames {
        let frame = generator.frame(index)?;
        let bytes = pack_frame(&pair.case, &frame.samples)?;
        let params = FrameParams {
            controls: controls(index),
            ..generated_params(&frame, wb, 1.0)?
        };
        let slot = (index as usize) % RING_SLOTS;
        ring.write(slot, &bytes)?;
        pair.check(env.shared, results, "settings", slot, &bytes, &params, grid)?;
    }
    Ok(())
}

/// One 8-bit plane of an output buffer: every `step`-th byte of `plane`'s
/// rows from byte `first` (NV12's Y: 1, 0; its Cb and Cr: 2, 0 and 2, 1;
/// BGRA's G: 4, 1).
struct Codes<'b> {
    buf: &'b [u8],
    offset: usize,
    stride: usize,
    step: usize,
    first: usize,
}

impl<'b> Codes<'b> {
    fn of(layout: &OutputLayout, buf: &'b [u8], plane: usize, step: usize, first: usize) -> Self {
        let p = layout.planes()[plane];
        Codes {
            buf,
            offset: p.offset as usize,
            stride: p.stride as usize,
            step,
            first,
        }
    }

    fn at(&self, x: usize, y: usize) -> f64 {
        f64::from(self.buf[self.offset + y * self.stride + x * self.step + self.first])
    }

    fn mean(&self, xs: Range<usize>, ys: Range<usize>) -> f64 {
        let n = (xs.len() * ys.len()).max(1) as f64;
        ys.flat_map(|y| xs.clone().map(move |x| (x, y)))
            .map(|(x, y)| self.at(x, y))
            .sum::<f64>()
            / n
    }

    /// The standard deviation over the rectangle.
    fn deviation(&self, xs: Range<usize>, ys: Range<usize>) -> f64 {
        let m = self.mean(xs.clone(), ys.clone());
        let n = (xs.len() * ys.len()).max(1) as f64;
        let sum: f64 = ys
            .flat_map(|y| xs.clone().map(move |x| (x, y)))
            .map(|(x, y)| (self.at(x, y) - m).powi(2))
            .sum();
        (sum / n).sqrt()
    }
}

/// The central half of a `w` × `h` plane, per axis.
fn central_half(w: usize, h: usize) -> (Range<usize>, Range<usize>) {
    (w / 4..3 * w / 4, h / 4..3 * h / 4)
}

/// The slanted edge's contrast: over the central half's rows, the largest
/// step between two neighbouring Y′ codes, averaged.
fn edge_contrast(y: &Codes, w: usize, h: usize) -> f64 {
    let (xs, ys) = central_half(w, h);
    let rows = ys.len().max(1) as f64;
    ys.map(|row| {
        xs.clone()
            .map(|x| (y.at(x + 1, row) - y.at(x, row)).abs())
            .fold(0.0, f64::max)
    })
    .sum::<f64>()
        / rows
}

/// Each chart patch's chroma (the distance of its mean Cb, Cr from the
/// centre, 8-bit codes) by kind, inside the patch 4 output pixels from its
/// edges ([`crate::isp_quality::output`]'s rule).
fn patch_chroma(
    plan: &Plan,
    patches: &[gen::scene::ChartPatch],
    layout: &OutputLayout,
    buf: &[u8],
) -> Vec<(PatchKind, f64)> {
    let (ox, oy, s) = crate::isp_quality::sampling(plan);
    let (cb, cr) = (
        Codes::of(layout, buf, 1, 2, 0),
        Codes::of(layout, buf, 1, 2, 1),
    );
    let (w, h) = (plan.output.0 as i64, plan.output.1 as i64);
    patches
        .iter()
        .filter_map(|patch| {
            let r = patch.rect;
            let to_out = |v: u32, o: f64| (f64::from(v) - o) / s;
            let x0 = to_out(r.x, ox).ceil() as i64 + 4;
            let y0 = to_out(r.y, oy).ceil() as i64 + 4;
            let x1 = to_out(r.x + r.w, ox).floor() as i64 - 4;
            let y1 = to_out(r.y + r.h, oy).floor() as i64 - 4;
            if x0 < 0 || y0 < 0 || x1 > w || y1 > h || x1 <= x0 + 2 || y1 <= y0 + 2 {
                return None;
            }
            let xs = (x0 as usize).div_ceil(2)..x1 as usize / 2;
            let ys = (y0 as usize).div_ceil(2)..y1 as usize / 2;
            let (u, v) = (cb.mean(xs.clone(), ys.clone()), cr.mean(xs, ys));
            Some((patch.kind, (u - 128.0).hypot(v - 128.0)))
        })
        .collect()
}

/// The texture's check frames under each of [`settings_cases`], the
/// strong even light's table, and the moving edge under the temporal
/// strengths and the switch (ages compared).
fn settings_checks(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    samples: &[Vec<u16>],
    packed: &Case,
) -> Result<()> {
    let grid = mild_grid(packed)?;
    let bytes = samples
        .iter()
        .map(|s| pack_frame(packed, s))
        .collect::<Result<Vec<_>>>()?;
    for (f, b) in bytes.iter().enumerate() {
        ring.write(f, b)?;
    }
    for (label, controls) in settings_cases() {
        let mut s = spec(packed, HD, nv12());
        s.label = format!("/{label}");
        let mut pair = Pair::new(env, results, &grid, &s)?;
        for (f, b) in bytes.iter().enumerate() {
            let frame = FrameParams {
                controls,
                ..check_params(f as u32)
            };
            pair.check(env.shared, results, "settings", f, b, &frame, &grid)?;
        }
    }
    let mut s = spec(packed, HD, nv12());
    s.label = "/even-light-strong".into();
    let mut pair = Pair::new(env, results, &grid, &s)?;
    strong_tone(&mut pair)?;
    for (f, b) in bytes.iter().enumerate() {
        let frame = check_params(f as u32);
        pair.check(env.shared, results, "settings", f, b, &frame, &grid)?;
    }
    drop(pair);
    let edge = Scene::new(
        "moving-edge",
        Content::MovingEdge {
            speed: EDGE_SPEED,
            start: 1200.0,
            dark: 40.0,
            bright: 700.0,
        },
    )?
    .with_effects(defect_effects(None))?;
    let generator = Generator::new(env.shared.sensor.clone(), edge, SEED)?;
    let d = FrameControls::default();
    let mut runs: Vec<(String, ControlsOf)> = STRENGTH_STEPS
        .into_iter()
        .filter(|&s| s != 1.0)
        .map(|s| {
            let f: ControlsOf = Box::new(move |_| FrameControls {
                temporal_strength: s,
                ..d
            });
            (format!("/strength-{s}"), f)
        })
        .collect();
    runs.push((
        format!(
            "/temporal-off-{}-{}",
            SETTINGS_OFF.start,
            SETTINGS_OFF.end - 1
        ),
        Box::new(move |i| FrameControls {
            temporal: !SETTINGS_OFF.contains(&i),
            ..d
        }),
    ));
    for (label, controls) in runs {
        let mut s = spec(packed, HD, nv12());
        s.label = format!("/moving-edge{label}");
        s.ages = true;
        let mut pair = Pair::new(env, results, &grid, &s)?;
        run_controlled(
            env,
            ring,
            results,
            &mut pair,
            &generator,
            SETTINGS_SEQUENCE,
            &grid,
            WHITE_BALANCE,
            &controls,
        )?;
    }
    Ok(())
}

/// A static scene's generator (the bench's defects, no corruption).
fn still(sensor: &SensorDesc, name: &str, content: Content) -> Result<Generator> {
    let scene = Scene::new(name, content)?.with_effects(defect_effects(None))?;
    Ok(Generator::new(sensor.clone(), scene, SEED)?)
}

/// A static scene's generator with no noise, motif or defect: the
/// expected value, rounded.
fn clean(sensor: &SensorDesc, name: &str, content: Content) -> Result<Generator> {
    let scene = Scene::new(name, content)?.with_effects(Effects::none())?;
    Ok(Generator::new(sensor.clone(), scene, SEED)?)
}

/// The largest difference between two NV12 frames' Cb and Cr codes.
fn chroma_step(layout: &OutputLayout, a: &[u8], b: &[u8]) -> u8 {
    let p = layout.planes()[1];
    (0..p.rows as usize)
        .flat_map(|row| {
            let start = p.offset as usize + row * p.stride as usize;
            start..start + p.row_bytes as usize
        })
        .map(|i| a[i].abs_diff(b[i]))
        .max()
        .unwrap_or(0)
}

/// A fresh pair of `config` at 1080p V1 labelled `label` on `grid`, its
/// frames of `generator` under `controls` (and the strong even light's
/// table when `strong`): the GPU output of the last frame and the plan.
#[allow(clippy::too_many_arguments)]
fn settings_frame(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    packed: &Case,
    grid: &GainGrid,
    generator: &Generator,
    frames: u64,
    config: StreamConfig,
    label: String,
    wb: [f32; 4],
    controls: FrameControls,
    strong: bool,
) -> Result<(Vec<u8>, OutputLayout, Plan)> {
    let mut s = spec(packed, HD, config);
    s.label = label;
    let mut pair = Pair::new(env, results, grid, &s)?;
    if strong {
        strong_tone(&mut pair)?;
    }
    run_controlled(
        env,
        ring,
        results,
        &mut pair,
        generator,
        frames,
        grid,
        wb,
        &|_| controls,
    )?;
    let layout = pair.gpu.output_layout().clone();
    let plan = pair.cpu.plan().clone();
    Ok((std::mem::take(&mut pair.gpu_out), layout, plan))
}

/// Whether `values` fall strictly.
fn falling(values: &[f64]) -> bool {
    values.windows(2).all(|w| w[1] < w[0])
}

/// The settings' effects on synthetic charts at 1080p V1 (each frame also
/// checked against the CPU lane).
fn settings_effects(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    packed: &Case,
) -> Result<Vec<SettingEffect>> {
    let sensor = &env.shared.sensor;
    let mild = mild_grid(packed)?;
    let d = FrameControls::default();
    let value = |v: String, measures: Vec<(&'static str, f64)>| EffectValue { value: v, measures };
    let mut effects = Vec::new();

    // Sharpness: the slanted edge's contrast, frame 0.
    let edge = still(
        sensor,
        "slanted-edge",
        Content::SlantedEdge {
            angle_deg: 5.0,
            dark: 60.0,
            bright: 600.0,
        },
    )?;
    let mut values = Vec::new();
    for a in SHARPNESS_STEPS {
        let controls = FrameControls { sharpness: a, ..d };
        let (buf, layout, plan) = settings_frame(
            env,
            ring,
            results,
            packed,
            &mild,
            &edge,
            1,
            nv12(),
            format!("/slanted-edge/sharpness-{a}"),
            WHITE_BALANCE,
            controls,
            false,
        )?;
        let (w, h) = (plan.output.0 as usize, plan.output.1 as usize);
        let c = edge_contrast(&Codes::of(&layout, &buf, 0, 1, 0), w, h);
        values.push(value(a.to_string(), vec![("edge-contrast", c)]));
    }
    let contrasts: Vec<f64> = values.iter().map(|v| v.measures[0].1).collect();
    effects.push(SettingEffect {
        setting: "sharpness",
        chart: "slanted edge, 5°, 60 to 600 DN, frame 0",
        rule: "the edge's contrast rises with every step (0, 1, 2, 4)",
        pass: contrasts.windows(2).all(|w| w[1] > w[0]),
        values,
    });

    // Vibrance: the chart's chroma, dull and vivid colour patches (the
    // lowest and the highest third at 0) and the grey patches, frame 0;
    // then flat greys from black to the sensor's clip, with no noise,
    // the identity lens grid and unity white balance (camera RGB equal at
    // every pixel: grey into the vibrance step), every Cb and Cr code
    // against its value at 0. The chart's greys come out of the bench's
    // lens grid tinted (its channels' gains part away from the centre),
    // and vibrance moves that tint as it moves the dull colour it is: they
    // are listed, the flat greys are judged.
    let chart = Chart::bench();
    let chart_wb = [
        chart.wb_gains[0] as f32,
        chart.wb_gains[1] as f32,
        chart.wb_gains[1] as f32,
        chart.wb_gains[2] as f32,
    ];
    let patches = chart.patches(sensor.active());
    let charted = still(sensor, "chart", Content::Chart(chart))?;
    let identity = GainGrid::identity(1, packed.layout.width(), packed.layout.height())?;
    let greys_flat = GREY_LEVELS
        .iter()
        .map(|&level| clean(sensor, "grey", Content::Flat { level }))
        .collect::<Result<Vec<_>>>()?;
    let mut chroma = Vec::new();
    let mut grey_frames: Vec<Vec<(Vec<u8>, OutputLayout)>> = Vec::new();
    for v in VIBRANCE_STEPS {
        let controls = FrameControls { vibrance: v, ..d };
        let (buf, layout, plan) = settings_frame(
            env,
            ring,
            results,
            packed,
            &mild,
            &charted,
            1,
            nv12(),
            format!("/chart/vibrance-{v}"),
            chart_wb,
            controls,
            false,
        )?;
        chroma.push((v, patch_chroma(&plan, &patches, &layout, &buf)));
        let mut frames = Vec::new();
        for (generator, level) in greys_flat.iter().zip(GREY_LEVELS) {
            let (buf, layout, _) = settings_frame(
                env,
                ring,
                results,
                packed,
                &identity,
                generator,
                1,
                nv12(),
                format!("/grey-{level}/vibrance-{v}"),
                [1.0; 4],
                controls,
                false,
            )?;
            frames.push((buf, layout));
        }
        grey_frames.push(frames);
    }
    let base = &chroma[0].1;
    let mut colours: Vec<(usize, f64)> = base
        .iter()
        .enumerate()
        .filter(|(_, (kind, _))| *kind == PatchKind::Color)
        .map(|(i, &(_, c))| (i, c))
        .collect();
    colours.sort_by(|a, b| a.1.total_cmp(&b.1));
    let third = colours.len() / 3;
    let dull: Vec<usize> = colours[..third].iter().map(|c| c.0).collect();
    let vivid: Vec<usize> = colours[colours.len() - third..]
        .iter()
        .map(|c| c.0)
        .collect();
    let greys: Vec<usize> = (0..base.len())
        .filter(|&i| base[i].0 == PatchKind::Gray)
        .collect();
    let ratio = |of: &[(PatchKind, f64)], set: &[usize]| {
        set.iter().map(|&i| of[i].1).sum::<f64>() / set.iter().map(|&i| base[i].1).sum::<f64>()
    };
    let mut pass = !dull.is_empty() && !greys.is_empty();
    let mut values = Vec::new();
    for ((v, of), frames) in chroma.iter().zip(&grey_frames) {
        let (dr, vr) = (ratio(of, &dull), ratio(of, &vivid));
        let grey_step = frames
            .iter()
            .zip(&grey_frames[0])
            .map(|((buf, layout), (base, _))| chroma_step(layout, buf, base))
            .max()
            .unwrap_or(u8::MAX);
        let chart_grey = greys.iter().map(|&i| of[i].1).fold(0.0, f64::max);
        pass &= grey_step <= 1;
        if *v > 0.0 {
            pass &= dr > vr && dr > 1.0;
        } else if *v < 0.0 {
            pass &= dr < 1.0 && vr < 1.0;
        }
        values.push(value(
            v.to_string(),
            vec![
                ("dull-chroma-ratio", dr),
                ("vivid-chroma-ratio", vr),
                ("flat-grey-chroma-step", f64::from(grey_step)),
                ("chart-grey-chroma-max", chart_grey),
            ],
        ));
    }
    effects.push(SettingEffect {
        setting: "vibrance",
        chart: "the colour chart (24 colours, 12 greys) at its white balance, and flat greys at 12, 200, 700 and 900 DN (no noise, identity lens grid, unity white balance), frame 0",
        rule: "above 0 the dull third's chroma rises, and more than the vivid third's; at −1 both fall; every Cb and Cr code of the flat greys stays within 1 of its value at 0. The chart's greys carry the bench lens grid's tint (about 2 codes at 0), which vibrance scales as it scales any dull colour and −1 takes away: listed, not judged",
        pass,
        values,
    });

    // Denoise: the flat field's Y′ deviation, frame 0.
    let flat = still(sensor, "flat", Content::Flat { level: FLAT_LEVEL })?;
    let mut values = Vec::new();
    for k in DENOISE_STEPS {
        let controls = FrameControls { denoise: k, ..d };
        let (buf, layout, plan) = settings_frame(
            env,
            ring,
            results,
            packed,
            &mild,
            &flat,
            1,
            nv12(),
            format!("/flat/denoise-{k}"),
            WHITE_BALANCE,
            controls,
            false,
        )?;
        let (xs, ys) = central_half(plan.output.0 as usize, plan.output.1 as usize);
        let n = Codes::of(&layout, &buf, 0, 1, 0).deviation(xs, ys);
        values.push(value(k.to_string(), vec![("flat-noise", n)]));
    }
    let noise: Vec<f64> = values.iter().map(|v| v.measures[0].1).collect();
    effects.push(SettingEffect {
        setting: "denoise",
        chart: "flat field, 200 DN, frame 0",
        rule: "the flat field's noise falls from 0 to 1 to 2",
        pass: falling(&noise),
        values,
    });

    // Temporal strength: the flat field's Y′ deviation after FLAT_FRAMES
    // frames, temporal off first.
    let mut values = Vec::new();
    let off = FrameControls {
        temporal: false,
        ..d
    };
    let steps = std::iter::once(("off".to_owned(), off)).chain(STRENGTH_STEPS.iter().map(|&s| {
        (
            s.to_string(),
            FrameControls {
                temporal_strength: s,
                ..d
            },
        )
    }));
    for (name, controls) in steps {
        let (buf, layout, plan) = settings_frame(
            env,
            ring,
            results,
            packed,
            &mild,
            &flat,
            FLAT_FRAMES,
            nv12(),
            format!("/flat/temporal-{name}"),
            WHITE_BALANCE,
            controls,
            false,
        )?;
        let (xs, ys) = central_half(plan.output.0 as usize, plan.output.1 as usize);
        let n = Codes::of(&layout, &buf, 0, 1, 0).deviation(xs, ys);
        values.push(value(name, vec![("flat-noise", n)]));
    }
    let noise: Vec<f64> = values.iter().map(|v| v.measures[0].1).collect();
    effects.push(SettingEffect {
        setting: "temporal-strength",
        chart: "flat field, 200 DN, frame 15",
        rule: "the flat field's noise falls from temporal off through the strengths 0.25, 0.625, 1 and 2",
        pass: falling(&noise),
        values,
    });

    // Even light strong: the ramp's G codes in BGRA, mild then strong.
    let ramp = still(
        sensor,
        "ramp",
        Content::Ramp {
            from: 0.0,
            to: RAMP_TOP,
        },
    )?;
    let bgra = StreamConfig {
        format: OutputFormat::Bgra,
        ..StreamConfig::default()
    };
    let mut columns = Vec::new();
    let mut values = Vec::new();
    for (name, strong) in [("mild", false), ("strong", true)] {
        let (buf, layout, plan) = settings_frame(
            env,
            ring,
            results,
            packed,
            &mild,
            &ramp,
            1,
            bgra.clone(),
            format!("/ramp/even-light-{name}"),
            WHITE_BALANCE,
            d,
            strong,
        )?;
        let g = Codes::of(&layout, &buf, 0, 4, 1);
        let (w, h) = (plan.output.0 as usize, plan.output.1 as usize);
        let (_, ys) = central_half(w, h);
        let at_top = ys
            .clone()
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .filter(|&(x, y)| g.at(x, y) >= 255.0)
            .count() as f64
            / (w * ys.len()) as f64;
        let means: Vec<f64> = (0..w).map(|x| g.mean(x..x + 1, ys.clone())).collect();
        let top = means.iter().copied().fold(0.0, f64::max);
        values.push(value(
            name.to_owned(),
            vec![("g-share-at-255", at_top), ("g-top-column-mean", top)],
        ));
        columns.push(means);
    }
    // Where the mild table's columns sit at 255, the strong one's still
    // rise: their span in codes.
    let clipped: Vec<usize> = (0..columns[0].len())
        .filter(|&x| columns[0][x] >= 254.5)
        .collect();
    let span = clipped
        .iter()
        .map(|&x| columns[1][x])
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v), hi.max(v))
        });
    let span = if clipped.is_empty() {
        0.0
    } else {
        span.1 - span.0
    };
    values[1].measures.push(("g-span-where-mild-clips", span));
    effects.push(SettingEffect {
        setting: "even-light strong",
        chart: "horizontal ramp, 0 to 1200 DN (the sensor clips its top), BGRA, frame 0",
        rule: "under strong no G code reaches 255 where the mild table clips a part, and those columns keep a gradient of at least 4 codes",
        pass: values[0].measures[0].1 > 0.0 && values[1].measures[0].1 == 0.0 && span >= 4.0,
        values,
    });
    Ok(effects)
}

/// What each settings step costs at 1280x720, 1080p V1 and full size
/// ([`SettingCost`]).
fn settings_costs(
    env: &Env,
    ring: &mut Ring,
    samples: &[Vec<u16>],
    packed: &Case,
    probes: &mut Vec<Probe>,
) -> Result<Vec<SettingCost>> {
    let grid = mild_grid(packed)?;
    fill_ring(ring, packed, samples)?;
    let d = FrameControls::default();
    let steps: [(&'static str, FrameControls, bool); 9] = [
        ("defaults", d, false),
        ("vibrance 0.5", FrameControls { vibrance: 0.5, ..d }, false),
        (
            "sharpness 1",
            FrameControls {
                sharpness: 1.0,
                ..d
            },
            false,
        ),
        ("denoise 0", FrameControls { denoise: 0.0, ..d }, false),
        ("denoise 2", FrameControls { denoise: 2.0, ..d }, false),
        (
            "temporal off",
            FrameControls {
                temporal: false,
                ..d
            },
            false,
        ),
        (
            "temporal-strength 0.25",
            FrameControls {
                temporal_strength: 0.25,
                ..d
            },
            false,
        ),
        (
            "temporal-strength 2",
            FrameControls {
                temporal_strength: 2.0,
                ..d
            },
            false,
        ),
        ("even-light strong", d, true),
    ];
    let mut costs = Vec::new();
    for size in RESOURCE_SIZES {
        let plan = plan_of(&packed.layout, (size.width, size.height), size.variant)?;
        let tables = StreamTables::new(&packed.layout, &plan, nv12())?;
        let p = probe_of(env, packed, &plan, &tables, &grid, probes)?;
        if !p.timed {
            continue;
        }
        let mut pass = timed_pass(env, packed, &plan, &tables, true, Some(p.bands), &grid)?;
        let plain = ToneCurve::new(None, pass.transfer())?;
        let strong = strong_curve(pass.transfer());
        // One block at the defaults first, not kept: a size's first block
        // ran at the idle GPU's clock (1280x720: 4061 µs against 1583 µs
        // later).
        row_frames_with(env, &mut pass, &grid, samples.len(), d)?;
        let mut times = vec![Vec::new(); steps.len()];
        let mut deltas = vec![Vec::new(); steps.len()];
        for _ in 0..COST_ROUNDS {
            for (i, &(_, controls, tone)) in steps.iter().enumerate() {
                pass.set_tone(&plain)?;
                let base = row_frames_with(env, &mut pass, &grid, samples.len(), d)?;
                pass.set_tone(if tone { &strong } else { &plain })?;
                let step = row_frames_with(env, &mut pass, &grid, samples.len(), controls)?;
                let (_, base_median, _) = spread(&base).context("no settings frame")?;
                let (_, step_median, _) = spread(&step).context("no settings frame")?;
                deltas[i].push(step_median - base_median);
                times[i].extend(step);
            }
        }
        pass.set_tone(&plain)?;
        for ((&(step, _, _), times), deltas) in steps.iter().zip(&times).zip(&deltas) {
            let (min_us, median_us, p95_us) = spread(times).context("no settings frame")?;
            let (_, median_delta_us, _) = spread(deltas).context("no settings round")?;
            eprintln!(
                "settings cost {} {step}: min {min_us:.0} median {median_us:.0} p95 {p95_us:.0} µs, {median_delta_us:+.1} µs",
                plan_name(&plan),
            );
            costs.push(SettingCost {
                plan: plan_name(&plan),
                step,
                bands: p.bands,
                min_us,
                median_us,
                p95_us,
                median_delta_us,
            });
        }
    }
    Ok(costs)
}

/// `settings`: lot L7's frame words. The exactness checks, the effects on
/// synthetic charts, then the costs.
fn run_settings(
    env: &Env,
    ring: &mut Ring,
    results: &mut Results,
    check_samples: &[Vec<u16>],
    samples: &[Vec<u16>],
    packed: &Case,
    probes: &mut Vec<Probe>,
) -> Result<SettingsBench> {
    settings_checks(env, ring, results, check_samples, packed)?;
    let effects = settings_effects(env, ring, results, packed)?;
    for e in &effects {
        eprintln!(
            "settings {} ({}): {} {:?}",
            e.setting,
            e.chart,
            if e.pass { "ok" } else { "FAIL" },
            e.values
        );
    }
    let load_before = load_average();
    let costs = settings_costs(env, ring, samples, packed, probes)?;
    Ok(SettingsBench {
        effects,
        costs,
        load_before,
        load_after: load_average(),
    })
}

/// Frames each profile and band row runs untimed first: a fresh pass's
/// first frames and an idle GPU's clock ramp make them several times slower.
const PROFILE_WARM_UP: u32 = 10;
/// Frames each profile and band row times, after its warm-up.
const PROFILE_FRAMES: u32 = 30;
/// Bands per submission when a frame goes to the queue in parts.
const PART_BANDS: usize = 8;
/// The longest a whole frame may be planned to run in one submission (the
/// kernel driver cancels a request after 20 s).
const SUBMISSION_BUDGET_NS: f64 = 4e9;

/// `bands` in parts of [`PART_BANDS`].
fn parts(bands: usize) -> impl Iterator<Item = Range<usize>> {
    (0..bands.div_ceil(PART_BANDS)).map(move |p| p * PART_BANDS..((p + 1) * PART_BANDS).min(bands))
}

/// Runs `slot`'s prepared frame in parts; the GPU time of all parts.
pub(crate) fn submit_in_parts(pass: &mut IspPass, slot: usize) -> Result<f64> {
    let mut ns = 0.0;
    for part in parts(pass.bands().len()) {
        let in_flight = pass.submit_part(slot, part)?;
        let completion = pass.complete(in_flight)?;
        ns += completion
            .gpu_time_ns
            .context("the queue has no timestamps")?;
    }
    Ok(ns)
}

/// The smallest, the median and the p95 (nearest rank) of `values`; `None`
/// for an empty set.
fn spread(values: &[f64]) -> Option<(f64, f64, f64)> {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let rank = |q: f64| sorted[((q * n as f64).ceil() as usize).clamp(1, n) - 1];
    (n > 0).then(|| (sorted[0], rank(0.5), rank(0.95)))
}

/// The band plan of one timing size: a probe frame at one tile row per
/// band (in parts), and the fewest bands that keep a dispatch under
/// [`DISPATCH_BUDGET_NS`]. A size is timed in one submission per frame
/// only when the probe stays under [`SUBMISSION_BUDGET_NS`].
#[derive(Debug, Clone, Serialize)]
pub struct Probe {
    pub plan: String,
    pub case: &'static str,
    pub tile_rows: u32,
    pub probe_us: f64,
    pub bands: u32,
    pub timed: bool,
}

/// One profile row: S1-S8 at one size, GPU times over [`PROFILE_FRAMES`]
/// frames.
#[derive(Debug, Clone, Serialize)]
pub struct ProfileRow {
    pub plan: String,
    pub compiled_subgroup: Option<u32>,
    pub bands: u32,
    pub gpu_us: Vec<f64>,
    pub min_us: f64,
    pub median_us: f64,
    pub p95_us: f64,
}

/// The probe of `plan` (ring slot 0 holds a frame of `case`).
fn probe(
    env: &Env,
    case: &Case,
    plan: &hyprnux_camera_stack_isp::Plan,
    tables: &StreamTables,
    grid: &GainGrid,
) -> Result<Probe> {
    let mut pass = timed_pass(env, case, plan, tables, true, None, grid)?;
    let rows = pass.tiles().1;
    pass.prepare(0, grid, &env.shared.noise, &check_params(0), Some(false))?;
    let ns = submit_in_parts(&mut pass, 0)?;
    pass.finish(0, false)?;
    let bands = ((ns / DISPATCH_BUDGET_NS).ceil() as u32).clamp(1, rows);
    let probe = Probe {
        plan: plan_name(plan),
        case: case.name,
        tile_rows: rows,
        probe_us: ns / 1e3,
        bands,
        timed: ns <= SUBMISSION_BUDGET_NS,
    };
    eprintln!(
        "probe {}/{}: {:.0} µs over {rows} rows: {bands} bands, timed {}",
        probe.plan, probe.case, probe.probe_us, probe.timed
    );
    Ok(probe)
}

/// The probe of `plan` on `case`: an earlier one, or a new one (ring slot 0
/// holds a frame of `case`).
fn probe_of(
    env: &Env,
    case: &Case,
    plan: &hyprnux_camera_stack_isp::Plan,
    tables: &StreamTables,
    grid: &GainGrid,
    probes: &mut Vec<Probe>,
) -> Result<Probe> {
    let name = plan_name(plan);
    if let Some(p) = probes
        .iter()
        .find(|p| p.plan == name && p.case == case.name)
    {
        return Ok(p.clone());
    }
    let p = probe(env, case, plan, tables, grid)?;
    probes.push(p.clone());
    Ok(p)
}

/// Runs [`PROFILE_WARM_UP`] untimed then [`PROFILE_FRAMES`] timed frames of
/// `pass` over the first `slots` ring slots, each frame in parts; the timed
/// frames' GPU times (µs).
fn row_frames(env: &Env, pass: &mut IspPass, grid: &GainGrid, slots: usize) -> Result<Vec<f64>> {
    row_frames_with(env, pass, grid, slots, FrameControls::default())
}

/// [`row_frames`] with the frame's `controls`.
fn row_frames_with(
    env: &Env,
    pass: &mut IspPass,
    grid: &GainGrid,
    slots: usize,
    controls: FrameControls,
) -> Result<Vec<f64>> {
    let mut times = Vec::new();
    for index in 0..PROFILE_WARM_UP + PROFILE_FRAMES {
        let slot = index as usize % slots;
        let frame = FrameParams {
            controls,
            ..check_params(index)
        };
        pass.prepare(slot, grid, &env.shared.noise, &frame, Some(false))?;
        let ns = submit_in_parts(pass, slot)?;
        pass.finish(slot, false)?;
        if index >= PROFILE_WARM_UP {
            times.push(ns / 1e3);
        }
    }
    Ok(times)
}

/// Writes one frame of `case` into every ring slot; the frames' bytes.
fn fill_ring(ring: &mut Ring, case: &Case, samples: &[Vec<u16>]) -> Result<Vec<Vec<u8>>> {
    let bytes = samples
        .iter()
        .map(|s| pack_frame(case, s))
        .collect::<Result<Vec<_>>>()?;
    for (slot, b) in bytes.iter().enumerate() {
        ring.write(slot, b)?;
    }
    Ok(bytes)
}

/// `profile`: at 640x480, 1080p V1 and full size (packed), the probe,
/// then (when the size is timed) S1-S8 at the probe's bands, recorded, not
/// judged.
fn run_profile(
    env: &Env,
    ring: &mut Ring,
    samples: &[Vec<u16>],
    packed: &Case,
    probes: &mut Vec<Probe>,
    rows_out: &mut Vec<ProfileRow>,
) -> Result<()> {
    let grid = mild_grid(packed)?;
    fill_ring(ring, packed, samples)?;
    for size in BUDGET_SIZES {
        let plan = plan_of(&packed.layout, (size.width, size.height), size.variant)?;
        let tables = StreamTables::new(&packed.layout, &plan, nv12())?;
        let p = probe_of(env, packed, &plan, &tables, &grid, probes)?;
        if !p.timed {
            continue;
        }
        let mut pass = timed_pass(env, packed, &plan, &tables, true, Some(p.bands), &grid)?;
        let times = row_frames(env, &mut pass, &grid, samples.len())?;
        let (min_us, median_us, p95_us) = spread(&times).context("no profile frame")?;
        let row = ProfileRow {
            plan: plan_name(&plan),
            compiled_subgroup: pass.compiled_subgroup_size(),
            bands: p.bands,
            gpu_us: times,
            min_us,
            median_us,
            p95_us,
        };
        eprintln!(
            "profile {}/sg{:?}: min {:.0} median {:.0} p95 {:.0} µs, {} bands",
            row.plan, row.compiled_subgroup, row.min_us, row.median_us, row.p95_us, row.bands
        );
        rows_out.push(row);
    }
    Ok(())
}

/// One band count of the full-size band split.
#[derive(Debug, Clone, Serialize)]
pub struct BandRow {
    pub bands: u32,
    /// Tile rows per band (the last band may hold fewer).
    pub rows_per_band: u32,
    pub gpu_us: Vec<f64>,
    pub min_us: f64,
    pub median_us: f64,
    pub p95_us: f64,
}

/// The band split at full size: GPU time against the band count, and the
/// halo the plane pass's tiles load (which does not depend on the bands).
#[derive(Debug, Clone, Serialize)]
pub struct BandSplit {
    pub plan: String,
    pub case: &'static str,
    pub tile_rows: u32,
    pub cut: IspCut,
    /// Raw samples loaded per frame over the active samples the plan reads.
    pub raw_load_factor: f64,
    pub rows: Vec<BandRow>,
    /// (median at the most bands − median at the fewest) / (band
    /// difference): what one more dispatch costs [deduced].
    pub per_band_us: Option<f64>,
}

/// `bands`: full size, packed, S1-S8 with statistics at the probe's band
/// count, twice and four times it, and one tile row per band.
fn run_bands(
    env: &Env,
    ring: &mut Ring,
    samples: &[Vec<u16>],
    packed: &Case,
    probes: &mut Vec<Probe>,
) -> Result<BandSplit> {
    let grid = mild_grid(packed)?;
    fill_ring(ring, packed, samples)?;
    let plan = plan_of(&packed.layout, (FULL.width, FULL.height), FULL.variant)?;
    let tables = StreamTables::new(&packed.layout, &plan, nv12())?;
    let p = probe_of(env, packed, &plan, &tables, &grid, probes)?;
    ensure!(
        p.timed,
        "the full-size probe took {:.0} µs: not timed",
        p.probe_us
    );
    let mut counts = vec![p.bands, 2 * p.bands, 4 * p.bands, p.tile_rows];
    counts.retain(|&n| n <= p.tile_rows);
    counts.sort_unstable();
    counts.dedup();
    let mut rows = Vec::new();
    let mut cut = None;
    for bands in counts {
        let mut pass = timed_pass(env, packed, &plan, &tables, true, Some(bands), &grid)?;
        cut = Some(pass.cut());
        let times = row_frames(env, &mut pass, &grid, samples.len())?;
        let (min_us, median_us, p95_us) = spread(&times).context("no band frame")?;
        eprintln!("bands {bands}: min {min_us:.0} median {median_us:.0} p95 {p95_us:.0} µs");
        rows.push(BandRow {
            bands,
            rows_per_band: p.tile_rows.div_ceil(bands),
            gpu_us: times,
            min_us,
            median_us,
            p95_us,
        });
    }
    let cut = cut.context("no band count")?;
    let read = plan.sensor_rect;
    let active = u64::from(read.width) * u64::from(read.height);
    let per_band_us = match (rows.first(), rows.last()) {
        (Some(a), Some(b)) if b.bands > a.bands => {
            Some((b.median_us - a.median_us) / f64::from(b.bands - a.bands))
        }
        _ => None,
    };
    Ok(BandSplit {
        plan: plan_name(&plan),
        case: packed.name,
        tile_rows: p.tile_rows,
        raw_load_factor: cut.raw_samples as f64 / active.max(1) as f64,
        cut,
        rows,
        per_band_us,
    })
}

/// The CPU reference of a timed slot; ClippedOutputs zeroed.
struct Expected {
    stats: Option<Vec<u32>>,
    detections: u32,
    sorted: Vec<u32>,
}

/// `slot`'s statistics with ClippedOutputs zeroed.
fn without_clipped(mut stats: StatsSlot) -> Vec<u32> {
    stats.counters_mut()[Counter::ClippedOutputs.index()] = 0;
    stats.words().to_vec()
}

/// The CPU reference of `bytes` in ring slot `slot` (statistics on, the
/// slot written for `bands` bands).
#[allow(clippy::too_many_arguments)]
fn expected_of(
    env: &Env,
    case: &Case,
    plan: &hyprnux_camera_stack_isp::Plan,
    grid: &GainGrid,
    bytes: &[u8],
    frame_index: u32,
    bands: u32,
) -> Result<Expected> {
    let shared = env.shared;
    let frame = check_params(frame_index);
    let cpu = run_sensor_domain(
        &SensorInput {
            layout: &case.layout,
            frame: bytes,
            plan,
            grid,
            thresholds: &shared.thresholds,
            bins: &shared.bins,
            static_map: Some(&shared.map),
            config: &SensorConfig::default(),
            frame_params: &frame,
            slot_bands: bands,
        },
        shared.threads,
    )?;
    Ok(Expected {
        stats: cpu.stats.map(without_clipped),
        detections: cpu.defects.entries().len() as u32 + cpu.defects.dropped(),
        sorted: cpu.defects.sorted(),
    })
}

/// The words of `found` (ClippedOutputs zeroed) that equal the reference
/// of `expected` for `frame` (its index and timestamp put in), and the
/// words compared.
fn slot_words_equal(expected: &[u32], frame: &FrameParams, found: StatsSlot) -> (u64, u64) {
    let mut words = expected.to_vec();
    words[slot_word::FRAME_INDEX] = frame.frame_index;
    words[slot_word::TIMESTAMP_LO] = frame.timestamp_ns as u32;
    words[slot_word::TIMESTAMP_HI] = (frame.timestamp_ns >> 32) as u32;
    let found = without_clipped(found);
    let equal = words.iter().zip(&found).filter(|(a, b)| a == b).count() as u64;
    (equal, words.len() as u64)
}

/// The ISP pass as a [`TimedPass`]: the ring holds five frames written
/// once; each frame prepares its slot anew and is compared with the slot's
/// reference for the frame's band of the dynamic defect test (the frame
/// index and timestamp follow the frame).
struct TimedIsp<'s, 'p, 'd> {
    pass: IspPass<'p, 'd>,
    /// The bands of each frame submitted (the first ones): all of them but
    /// in a control stream.
    bands_run: usize,
    grid: &'s GainGrid,
    noise: &'s NoiseAtGain,
    /// Per slot, per band of the dynamic defect test.
    expected: &'s [Vec<Expected>],
    stats: bool,
    frames: Vec<FrameParams>,
    next: u32,
    /// The device's timestamp bits and tick length.
    valid_bits: u32,
    period_ns: f64,
    /// Each pass's GPU time (µs) per completed frame, warm-up included.
    pass_us: Vec<(&'static str, Vec<f64>)>,
}

impl TimedIsp<'_, '_, '_> {
    /// Each pass's GPU time in the completed program: from the stage stamp
    /// before it (the program's begin for the first) to its own.
    fn record_passes(&mut self, completion: &KernelCompletion) {
        let Some(ticks) = completion.ticks else {
            return;
        };
        let (bits, period_ns) = (self.valid_bits, self.period_ns);
        let us = |later: u64, earlier: u64| {
            tick_difference(later, earlier, bits) as f64 * period_ns / 1e3
        };
        let mut times = Vec::new();
        let mut earlier = ticks.begin;
        for (&pass, &stamp) in self
            .pass
            .stamped_passes()
            .iter()
            .zip(&completion.stage_ticks)
        {
            times.push((pass, us(stamp, earlier)));
            earlier = stamp;
        }
        for (pass, time) in times {
            match self.pass_us.iter_mut().find(|(name, _)| *name == pass) {
                Some((_, values)) => values.push(time),
                None => self.pass_us.push((pass, vec![time])),
            }
        }
    }
}

/// Each pass's GPU times over the recorded frames (the last
/// `begins.len()` of its samples; the warm-up frames come first), with its
/// memory traffic per frame from `bytes`, the GT clock while it ran and its
/// clock-normalised work. A pass's interval in a frame starts at the
/// frame's GPU begin (`begins`, CLOCK_MONOTONIC ns; `None` for a frame not
/// placed) plus the times of the passes before it; its clock is `trace`'s
/// reads inside those intervals ([`WorkClock`], with the GT's `rpn_mhz` and
/// `rp0_mhz`) and its W each frame's time at that clock's mean. The
/// intervals need one time per recorded frame from every pass.
fn pass_timings(
    samples: &[(&'static str, Vec<f64>)],
    begins: &[Option<i64>],
    trace: Option<&ClockTrace>,
    rpn_mhz: Option<u32>,
    rp0_mhz: Option<u32>,
    bytes: &[PassBytes],
) -> Vec<PassTiming> {
    let recorded = begins.len();
    let placed = samples.iter().all(|(_, values)| values.len() >= recorded);
    let mut offsets_us = vec![0.0; recorded];
    samples
        .iter()
        .map(|(pass, values)| {
            let times = &values[values.len().saturating_sub(recorded)..];
            let intervals: Vec<(i64, i64)> = begins
                .iter()
                .zip(times)
                .zip(&mut offsets_us)
                .filter_map(|((begin, &us), offset)| {
                    let start = *offset;
                    *offset += us;
                    let at = |us: f64| begin.map(|ns| ns + (us * 1e3).round() as i64);
                    Some((at(start)?, at(start + us)?))
                })
                .collect();
            let clock = trace
                .filter(|_| placed)
                .map(|trace| WorkClock::of(trace, &intervals, rpn_mhz, rp0_mhz));
            let work = clock.as_ref().zip(rp0_mhz).and_then(|(clock, rp0)| {
                Percentiles::of(
                    times
                        .iter()
                        .filter_map(|&us| clock.work_at_rp0_us(us, rp0))
                        .collect(),
                )
            });
            PassTiming {
                pass,
                gpu_us: Percentiles::of(times.to_vec()),
                clock,
                work_rp0_us: work,
                bytes: bytes.iter().find(|b| b.pass == *pass).copied(),
            }
        })
        .collect()
}

impl TimedPass for TimedIsp<'_, '_, '_> {
    fn slots(&self) -> usize {
        self.expected.len()
    }

    fn produce(&mut self, slot: usize) -> Result<()> {
        self.next += 1;
        let frame = check_params(self.next);
        self.pass
            .prepare(slot, self.grid, self.noise, &frame, Some(false))?;
        *self.frames.get_mut(slot).context("no such slot")? = frame;
        Ok(())
    }

    fn submit(&mut self, slot: usize) -> Result<InFlight> {
        Ok(self.pass.submit_part(slot, 0..self.bands_run)?)
    }

    fn complete(&mut self, slot: usize, in_flight: InFlight) -> Result<TimedOutcome> {
        let completion = self.pass.complete(in_flight)?;
        // The bench's own work (the pass timings, the comparisons) is
        // bracketed; the reads of the defect list and the statistics stay
        // in the frame's cost, as the stack reads them too.
        let since = |start: u64| thread_cpu_ns().saturating_sub(start);
        let start = thread_cpu_ns();
        self.record_passes(&completion);
        let mut check_cpu_ns = since(start);
        let frame = self.frames.get(slot).context("no such slot")?;
        let expected = self
            .expected
            .get(slot)
            .and_then(|bands| bands.get((frame.frame_index % DPC_BANDS) as usize))
            .context("no such slot")?;
        let mut compared = 2u64;
        let mut equal = 0u64;
        let defects = self.pass.read_defects(slot)?;
        let start = thread_cpu_ns();
        let mut found = defects.entries.clone();
        found.sort_unstable();
        equal += u64::from(defects.detections == expected.detections && found == expected.sorted);
        check_cpu_ns += since(start);
        if self.stats {
            let words = expected
                .stats
                .as_deref()
                .context("no reference statistics")?;
            let stats = self.pass.read_stats(slot)?.context("no statistics slot")?;
            let start = thread_cpu_ns();
            let (e, c) = slot_words_equal(words, frame, stats);
            equal += e;
            compared += c;
            check_cpu_ns += since(start);
        }
        let finished = self.pass.finish(slot, false)?;
        equal += u64::from(finished == Finish::Done(TemporalOutcome::Updated));
        Ok(TimedOutcome {
            ticks: completion.ticks,
            signalled_ns: completion.signalled_ns,
            units_compared: compared,
            units_equal: equal,
            check_cpu_ns,
        })
    }
}

/// One timed stream.
#[derive(Debug, Clone, Serialize)]
pub struct TimedStream {
    pub name: String,
    pub plan: String,
    pub case: &'static str,
    /// The stream computes the statistics (the primary stream's work);
    /// without, a secondary stream's.
    pub stats: bool,
    /// "back-to-back", or "paced" at `paced_period_ns`.
    pub cadence: &'static str,
    pub paced_period_ns: Option<u64>,
    pub bands: u32,
    pub compiled_subgroup: Option<u32>,
    pub cut: IspCut,
    /// The subgroup size of each of the pass's kernels.
    pub compiled_subgroups: Vec<Option<u32>>,
    /// Each pass's GPU time over the recorded frames, in pass order.
    pub passes: Vec<PassTiming>,
    /// Raw bytes per sample × 4 (5 packed, 8 in containers).
    pub bytes_per_sample_x4: u64,
    /// Both copies of the temporal state (one read, one written a frame).
    pub state_bytes: u64,
    /// The output buffer (NV12, rows aligned to 64 bytes).
    pub output_bytes: u64,
    /// The bytes of every buffer the pass created, by memory (the input
    /// ring it imports excluded).
    pub owned_bytes: OwnedBytes,
    pub pass: bool,
    pub error: Option<String>,
    pub gates: Vec<Gate>,
    pub checks: StreamChecks,
    pub timings: StreamTimings,
    /// The device's other clients over the run, and their engine time.
    pub shared: SharedUse,
    /// `/proc/loadavg` when the run ended.
    pub load_average: String,
    /// The bytes of the input ring the pass imports (every slot).
    pub ring_bytes: u64,
    /// What the stream cost the machine ([`ResourceUse`]).
    pub resources: ResourceUse,
    /// A `resource` stream's idle stretch just before it, its heat against
    /// that stretch (G7) and its G1-G6.
    pub idle: Option<IdleBaseline>,
    pub thermal: Option<ThermalOutcome>,
    pub resource_gates: Vec<ResourceGate>,
    #[serde(skip)]
    pub frames: Vec<FrameRecord>,
    #[serde(skip)]
    pub period_ns: f64,
}

/// One pass of a timed stream: its GPU time over the recorded frames,
/// from the stage stamp before it (the program's begin for the first) to
/// its own. Stamps are taken at ALL_COMMANDS between passes the program
/// separates with a barrier anyway, so they add no wait of their own.
#[derive(Debug, Clone, Serialize)]
pub struct PassTiming {
    pub pass: &'static str,
    pub gpu_us: Option<Percentiles>,
    /// The GT clock while the pass ran, and its clock-normalised work W per
    /// frame, µs at the RP0-equivalent ([`ResourceUse::work_rp0_us`]'s
    /// rule, with the pass's own time and clock).
    pub clock: Option<WorkClock>,
    pub work_rp0_us: Option<Percentiles>,
    /// Its memory traffic per frame, intermediates included.
    pub bytes: Option<PassBytes>,
}

/// A cost of the primary streams against the design's budget: the whole
/// frame, the statistics (the stream with them minus the stream without
/// [deduced]) or one pass (its stage stamps).
#[derive(Debug, Clone, Serialize)]
pub struct StageCost {
    pub plan: String,
    pub case: &'static str,
    pub stage: &'static str,
    /// Where the value comes from.
    pub source: &'static str,
    pub median_us: Option<f64>,
    pub p95_us: Option<f64>,
    /// The design's cost-budget median for the stage (µs).
    pub budget_us: Option<f64>,
}

/// One resource gate of a stream: what it measured against its threshold.
#[derive(Debug, Clone, Serialize)]
pub struct ResourceGate {
    pub gate: &'static str,
    pub measured: String,
    pub threshold: String,
    pub pass: bool,
}

/// One size's resource thresholds: G1's clock-normalised work W per frame
/// (ms at RP0, the mean; the resource plan's busy budget at 1.2 GHz), G2's
/// mean CPU time per frame (µs) and G5's GPU memory (MB, 10⁶ bytes).
struct ResourceLimits {
    size: OutputSize,
    work_ms: f64,
    cpu_mean_us: f64,
    gpu_mb: f64,
}

const RESOURCE_LIMITS: [ResourceLimits; 3] = [
    ResourceLimits {
        size: RESOURCE_SIZES[0],
        work_ms: 1.74,
        cpu_mean_us: 300.0,
        gpu_mb: 76.0,
    },
    ResourceLimits {
        size: HD,
        work_ms: 2.09,
        cpu_mean_us: 300.0,
        gpu_mb: 91.0,
    },
    ResourceLimits {
        size: FULL,
        work_ms: 6.96,
        cpu_mean_us: 500.0,
        gpu_mb: 175.0,
    },
];
/// G2's p99 of the CPU time per frame (µs), every size.
const CPU_P99_US: f64 = 600.0;
/// G3: voluntary context switches (sleeps, so wake-ups) per frame.
const WAKE_UPS_PER_FRAME: f64 = 3.0;
/// G4: the RSS peak's margin over post-init + the mapped ring, and the RSS
/// move allowed from recorded frame 300 to the end (bytes).
const RSS_MARGIN_BYTES: u64 = 8_000_000;
const RSS_FLAT_BYTES: u64 = 1_000_000;
/// G6: the p95 of the GT clock's dense reads inside our work (MHz); no
/// read there at RP0 after 2 s (every recorded frame: the warm-up lasts
/// 5 s).
const GT_P95_MHZ: f64 = 1200.0;

/// G1-G6 of a `resource` stream at `size` (G7 is reported, never judged).
/// G1 judges the mean W per frame (our busy time at the clock inside our
/// work, [`ResourceUse::work_rp0_us`]); the busy share of the wall time is
/// printed beside it. G4's mapped ring is the output ring: the pass's
/// host-read buffers, which the CPU maps; its flatness is RssAnon's. G5
/// counts the buffers the pass created and the input ring it imports.
fn resource_gates(
    size: OutputSize,
    used: &ResourceUse,
    owned: OwnedBytes,
    ring_bytes: u64,
) -> Vec<ResourceGate> {
    let Some(limits) = RESOURCE_LIMITS.iter().find(|l| l.size == size) else {
        return Vec::new();
    };
    let row = |gate, pass, measured: String, threshold: String| ResourceGate {
        gate,
        measured,
        threshold,
        pass,
    };
    let kib = |v: Option<u64>| v.map(|kib| kib * 1024);
    let mb = |bytes: u64| bytes as f64 / 1e6;
    let mapped = owned.host_read;
    let rss_limit = kib(used.post_init_rss_kib).map(|b| b + mapped + RSS_MARGIN_BYTES);
    let peak = kib(used.peak_rss_kib);
    let drift = kib(used.rss_anon_drift_kib);
    let gpu = owned.total() + ring_bytes;
    let allocations = used.allocations_after_first_frame;
    let clock = used.clock.as_ref();
    let mhz = clock.and_then(|c| c.mhz.as_ref());
    let number =
        |v: Option<f64>, scale: f64| v.map_or("-".to_owned(), |v| format!("{:.2}", v * scale));
    let whole = |v: Option<f64>| v.map_or("-".to_owned(), |v| format!("{v:.0}"));
    vec![
        row(
            "G1 GPU work W",
            used.work_rp0_mean_us
                .is_some_and(|w| w <= limits.work_ms * 1e3),
            format!(
                "W mean {} ms (p50 {}) at RP0, at the clock inside our work (mean {} MHz); \
                 busy {} % of the wall time",
                number(used.work_rp0_mean_us, 1e-3),
                number(used.work_rp0_us.as_ref().map(|q| q.p50), 1e-3),
                whole(clock.and_then(|c| c.mean_mhz)),
                number(used.busy_fraction, 100.0)
            ),
            format!("W mean ≤ {:.2} ms", limits.work_ms),
        ),
        row(
            "G2 CPU per frame",
            used.cpu_mean_us.is_some_and(|m| m <= limits.cpu_mean_us)
                && used.cpu_us.as_ref().is_some_and(|q| q.p99 <= CPU_P99_US),
            format!(
                "mean {} p99 {} µs",
                used.cpu_mean_us
                    .map_or("-".to_owned(), |v| format!("{v:.0}")),
                used.cpu_us
                    .as_ref()
                    .map_or("-".to_owned(), |q| format!("{:.0}", q.p99))
            ),
            format!("mean ≤ {:.0}, p99 ≤ {CPU_P99_US:.0} µs", limits.cpu_mean_us),
        ),
        row(
            "G3 wake-ups",
            used.voluntary_per_frame
                .is_some_and(|v| v <= WAKE_UPS_PER_FRAME),
            used.voluntary_per_frame
                .map_or("-".to_owned(), |v| format!("{v:.2} a frame")),
            format!("≤ {WAKE_UPS_PER_FRAME:.0} a frame"),
        ),
        row(
            "G4 RSS",
            peak.zip(rss_limit).is_some_and(|(p, l)| p <= l)
                && drift.is_some_and(|d| d <= RSS_FLAT_BYTES),
            format!(
                "peak {} MB (post-init {} MB); RssAnon move from frame 300 {} MB (VmRSS {} MB)",
                peak.map_or("-".to_owned(), |b| format!("{:.1}", mb(b))),
                kib(used.post_init_rss_kib).map_or("-".to_owned(), |b| format!("{:.1}", mb(b))),
                drift.map_or("-".to_owned(), |b| format!("{:.2}", mb(b))),
                kib(used.rss_drift_kib).map_or("-".to_owned(), |b| format!("{:.2}", mb(b)))
            ),
            format!(
                "peak ≤ {} MB (post-init + output ring {:.1} + 8), RssAnon move ≤ 1 MB",
                rss_limit.map_or("-".to_owned(), |b| format!("{:.1}", mb(b))),
                mb(mapped)
            ),
        ),
        row(
            "G5 GPU memory",
            mb(gpu) <= limits.gpu_mb && allocations == Some(0),
            format!(
                "{:.1} MB (pass {:.1} + ring {:.1}; fdinfo {:.1}), {} allocations after frame 0",
                mb(gpu),
                mb(owned.total()),
                mb(ring_bytes),
                mb(used.own_end.total_bytes),
                allocations.map_or("-".to_owned(), |a| a.to_string())
            ),
            format!("≤ {:.0} MB, 0 allocations", limits.gpu_mb),
        ),
        row(
            "G6 GT clock",
            mhz.is_some_and(|q| q.p95 <= GT_P95_MHZ) && clock.is_some_and(|c| c.at_rp0_reads == 0),
            format!(
                "inside our work: p50 {} p95 {} MHz, {} % of reads at RPn, {} reads at RP0 {} \
                 in {} frames ({} reads, {} of them 0)",
                whole(mhz.map(|q| q.p50)),
                whole(mhz.map(|q| q.p95)),
                number(clock.and_then(|c| c.at_rpn_share), 100.0),
                clock.map_or(0, |c| c.at_rp0_reads),
                used.rp0_mhz.map_or("-".to_owned(), |v| v.to_string()),
                clock.map_or(0, |c| c.intervals_at_rp0),
                clock.map_or(0, |c| c.reads),
                clock.map_or(0, |c| c.zero_reads)
            ),
            format!("p95 ≤ {GT_P95_MHZ:.0} MHz, never RP0"),
        ),
    ]
}

/// An ISP pass for timing: stats as asked, the stream's tables, every
/// slot bound with the grid's tables.
#[allow(clippy::too_many_arguments)]
fn timed_pass<'p, 'd>(
    env: &Env<'p, 'd>,
    case: &Case,
    plan: &hyprnux_camera_stack_isp::Plan,
    tables: &StreamTables,
    stats: bool,
    bands: Option<u32>,
    grid: &GainGrid,
) -> Result<IspPass<'p, 'd>> {
    let shared = env.shared;
    let mut pass = IspPass::new(
        env.device,
        &IspStream {
            layout: &case.layout,
            plan,
            tables,
            sensor: SensorConfig {
                stats,
                ..SensorConfig::default()
            },
            static_map: Some(&shared.map),
            bands: 1,
            host_state: false,
        },
    )?;
    let rows = pass.tiles().1;
    pass.set_bands(bands.unwrap_or(rows))?;
    for (slot, input) in env.imports.iter().enumerate() {
        pass.bind_input(slot, input)?;
        pass.write_tables(
            slot,
            &SensorTables {
                grid,
                thresholds: &shared.thresholds,
                bins: &shared.bins,
            },
        )?;
    }
    Ok(pass)
}

/// S6's timing sizes: 640x480, 1280x720, 1080p V1, 3840x2160 and full
/// size.
const TIMING_SIZES: [OutputSize; 5] = [
    VGA,
    OutputSize::new(1280, 720),
    HD,
    OutputSize::new(3840, 2160),
    FULL,
];
/// The design's cost-budget columns: the sizes the packed case also runs
/// without statistics.
const BUDGET_SIZES: [OutputSize; 3] = [VGA, HD, FULL];

/// A timing section: its sizes, whether the packed case also runs without
/// statistics at [`BUDGET_SIZES`], whether S1-S8 runs back to back,
/// whether it also runs paced and at which period (none: the probe's
/// [`paced_period`]), its frame counts, and whether it is judged on its
/// resource use (the packed case only, each stream after an idle stretch).
struct Scope {
    section: &'static str,
    sizes: &'static [OutputSize],
    nostats: bool,
    back_to_back: bool,
    paced: bool,
    period_ns: Option<u64>,
    warm_up: u64,
    recorded: u64,
    resources: bool,
    /// The work levels of a control section: each stream submits a part of
    /// the frame, or the whole frame with a tail cut.
    duty: Option<Duty>,
}

/// A frame cut into `bands`, of which a stream submits the first `part`
/// (each of `parts` is one stream); then one stream per tail cut, of the
/// whole frame.
struct Duty {
    bands: u32,
    parts: &'static [u32],
    tails: &'static [TailCut],
}

/// The whole frame through a tail with some of S6 and S7 off (tests-only
/// kernels; S6 off still records each good frame in the state).
#[derive(Debug, Clone, Copy)]
struct TailCut {
    name: &'static str,
    temporal: bool,
    luma: bool,
    chroma: bool,
}

impl TailCut {
    fn config(self) -> StreamConfig {
        let mut config = nv12();
        config.temporal = self.temporal;
        config.spatial.luma = self.luma;
        config.spatial.chroma = self.chroma;
        config
    }
}

/// `control`'s tail cuts: against the whole tail, each one's saving is
/// S6, S7's luma filter, its chroma filter, S7, and S6 with S7 (what is
/// left is S8, the loads and the packing).
const TAIL_CUTS: [TailCut; 5] = [
    TailCut {
        name: "no-s6",
        temporal: false,
        luma: true,
        chroma: true,
    },
    TailCut {
        name: "no-s7-luma",
        temporal: true,
        luma: false,
        chroma: true,
    },
    TailCut {
        name: "no-s7-chroma",
        temporal: true,
        luma: true,
        chroma: false,
    },
    TailCut {
        name: "no-s7",
        temporal: true,
        luma: false,
        chroma: false,
    },
    TailCut {
        name: "s8-only",
        temporal: false,
        luma: false,
        chroma: false,
    },
];

/// `control`'s work levels and frames.
const CONTROL_DUTY: Duty = Duty {
    bands: 16,
    parts: &[1, 2, 4, 8, 16],
    tails: &TAIL_CUTS,
};
const CONTROL_RECORDED: u64 = 600;

/// A control stream's lighter frame: the first `submitted` of `bands`
/// bands, through the tail `tail` cuts when set.
#[derive(Debug, Clone, Copy)]
struct Lighter {
    bands: u32,
    submitted: u32,
    tail: Option<TailCut>,
}

/// `quick`'s frames: enough for its minimum, p10 and median.
const QUICK_WARM_UP: u64 = 10;
const QUICK_RECORDED: u64 = 60;
/// The resource gates' frame period: 30 fps.
pub const PACED_30FPS_NS: u64 = 33_333_333;
/// `probe`'s sizes: the reduce sizes at Block4, which the sense front
/// admits.
const PROBE_SIZES: [OutputSize; 2] = [OutputSize::new(1280, 720), HD];
/// `resource`'s sizes, those of the resource gates.
const RESOURCE_SIZES: [OutputSize; 3] = [OutputSize::new(1280, 720), HD, FULL];
/// `resource`'s frames: 5 s of warm-up, then 60 s recorded at 30 fps.
const RESOURCE_WARM_UP: u64 = 150;
const RESOURCE_RECORDED: u64 = 1800;
/// The idle stretch before each `resource` stream (G7's baseline).
const IDLE_BASELINE: Duration = Duration::from_secs(60);
/// `lifecycle`'s cycles and the frames each streams.
const LIFECYCLE_CYCLES: u32 = 50;
const LIFECYCLE_FRAMES: u64 = 30;

/// The timing sections: `timing` (S6's sizes, the packed case also without
/// statistics at the cost-budget sizes), `quick` (the cost-budget sizes,
/// the packed case with and without statistics, back to back only, short)
/// and `resource` (the resource gates' sizes, packed, S1-S8 paced at 30 fps
/// for 60 s).
static SCOPES: [Scope; 5] = [
    Scope {
        section: "timing",
        sizes: &TIMING_SIZES,
        nostats: true,
        back_to_back: true,
        paced: true,
        period_ns: None,
        warm_up: WARM_UP_FRAMES,
        recorded: RECORDED_FRAMES,
        resources: false,
        duty: None,
    },
    Scope {
        section: "quick",
        sizes: &BUDGET_SIZES,
        nostats: true,
        back_to_back: true,
        paced: false,
        period_ns: None,
        warm_up: QUICK_WARM_UP,
        recorded: QUICK_RECORDED,
        resources: false,
        duty: None,
    },
    Scope {
        section: "probe",
        sizes: &PROBE_SIZES,
        nostats: false,
        back_to_back: true,
        paced: false,
        period_ns: None,
        warm_up: QUICK_WARM_UP,
        recorded: QUICK_RECORDED,
        resources: false,
        duty: None,
    },
    Scope {
        section: "resource",
        sizes: &RESOURCE_SIZES,
        nostats: false,
        back_to_back: false,
        paced: true,
        period_ns: Some(PACED_30FPS_NS),
        warm_up: RESOURCE_WARM_UP,
        recorded: RESOURCE_RECORDED,
        resources: true,
        duty: None,
    },
    Scope {
        section: "control",
        sizes: &[OutputSize::new(1280, 720), FULL],
        nostats: false,
        back_to_back: false,
        paced: true,
        period_ns: Some(PACED_30FPS_NS),
        warm_up: RESOURCE_WARM_UP,
        recorded: CONTROL_RECORDED,
        resources: false,
        duty: Some(CONTROL_DUTY),
    },
];

/// `lifecycle`'s stream in each cycle: 1080p V1, packed, paced at 30 fps,
/// no warm-up (each cycle is a stream's start).
static LIFECYCLE: Scope = Scope {
    section: "lifecycle",
    sizes: &[HD],
    nostats: false,
    back_to_back: false,
    paced: true,
    period_ns: Some(PACED_30FPS_NS),
    warm_up: 0,
    recorded: LIFECYCLE_FRAMES,
    resources: false,
    duty: None,
};

/// The timing section among `sections`, if any.
fn timing_scope(sections: &[&str]) -> Option<&'static Scope> {
    SCOPES.iter().find(|s| sections.contains(&s.section))
}
/// A paced stream's period is the design's 35 ms, or the smallest multiple
/// of it that holds this many probe frames, so that the GPU idles between
/// frames as it does at the capture rate.
const PACED_HEADROOM: f64 = 1.25;
/// A size whose paced period would pass this is not paced: its frames
/// already hold the GPU busy back to back, and 350 paced frames would take
/// minutes more.
const PACED_MAX_PERIOD_NS: u64 = 600_000_000;

/// The paced period of a size whose probe frame took `probe_us`.
fn paced_period(probe_us: f64) -> Option<u64> {
    let periods = (probe_us * 1e3 * PACED_HEADROOM / PERIOD_NS as f64)
        .ceil()
        .max(1.0) as u64;
    let period = periods * PERIOD_NS;
    (period <= PACED_MAX_PERIOD_NS).then_some(period)
}

/// One timing size of one case, ready to run.
struct Prepared<'c> {
    case: &'c Case,
    size: OutputSize,
    grid: GainGrid,
    plan: hyprnux_camera_stack_isp::Plan,
    tables: StreamTables,
    bands: u32,
    paced: Option<u64>,
    /// Per slot, per band of the dynamic defect test.
    expected: Vec<Vec<Expected>>,
}

/// One size of `case` ready for `scope`'s streams: its probe (which may
/// refuse the size) and its CPU references over the ring's `bytes`.
#[allow(clippy::too_many_arguments)]
fn prepare<'c>(
    scope: &Scope,
    env: &Env,
    case: &'c Case,
    size: OutputSize,
    grid: &GainGrid,
    bytes: &[Vec<u8>],
    probes: &mut Vec<Probe>,
    skipped: &mut Vec<String>,
) -> Result<Option<Prepared<'c>>> {
    let plan = plan_of(&case.layout, (size.width, size.height), size.variant)?;
    let tables = StreamTables::new(&case.layout, &plan, nv12())?;
    let p = probe_of(env, case, &plan, &tables, grid, probes)?;
    if !p.timed {
        let why = format!(
            "{}/{}: not timed, the probe frame took {:.0} µs",
            p.plan, case.name, p.probe_us
        );
        eprintln!("timing {why}");
        skipped.push(why);
        return Ok(None);
    }
    let expected = bytes
        .iter()
        .map(|b| {
            (0..DPC_BANDS)
                .map(|band| expected_of(env, case, &plan, grid, b, band, p.bands))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let paced = scope
        .paced
        .then(|| scope.period_ns.or_else(|| paced_period(p.probe_us)))
        .flatten();
    if scope.paced && paced.is_none() {
        skipped.push(format!(
            "{}/{}: not paced, the probe frame took {:.0} µs",
            p.plan, case.name, p.probe_us
        ));
    }
    Ok(Some(Prepared {
        case,
        size,
        grid: grid.clone(),
        plan,
        tables,
        bands: p.bands,
        paced,
        expected,
    }))
}

/// A timing section ([`Scope`]) through S6's harness, at every size of the
/// scope whose probe allows it, for each of `cases`: S1-S8 with statistics
/// and NV12 back to back when the scope runs so, and paced
/// ([`paced_period`]) when it paces; at [`BUDGET_SIZES`] also without
/// statistics back to back (the packed case, when the scope says so). The
/// probes and
/// the CPU references come first, before the bench thread is pinned (the
/// reference's threads would inherit the pin).
#[allow(clippy::too_many_arguments)]
fn run_timing(
    scope: &Scope,
    env: &Env,
    ring: &mut Ring,
    samples: &[Vec<u16>],
    cases: &[&Case],
    cpu: usize,
    ledger: &Ledger,
    probes: &mut Vec<Probe>,
    skipped: &mut Vec<String>,
) -> Result<Vec<TimedStream>> {
    let mut prepared = Vec::new();
    for &case in cases {
        let grid = mild_grid(case)?;
        let bytes = fill_ring(ring, case, samples)?;
        for &size in scope.sizes {
            prepared.extend(prepare(
                scope, env, case, size, &grid, &bytes, probes, skipped,
            )?);
        }
    }
    pin_current_thread(cpu).context("pinning the bench")?;
    let primary = cases.first().context("no timing case")?.name;
    let mut streams = Vec::new();
    for &case in cases {
        fill_ring(ring, case, samples)?;
        for p in prepared.iter().filter(|p| p.case.name == case.name) {
            let mut runs = Vec::new();
            if scope.back_to_back {
                runs.push((true, Cadence::BackToBack));
            }
            if let Some(period_ns) = p.paced {
                runs.push((true, Cadence::Paced { period_ns }));
            }
            if scope.nostats && case.name == primary && BUDGET_SIZES.contains(&p.size) {
                runs.push((false, Cadence::BackToBack));
            }
            for (stats, cadence) in runs {
                match &scope.duty {
                    None => {
                        streams.push(timed_stream(scope, env, p, stats, cadence, ledger, None)?)
                    }
                    Some(duty) => {
                        let parts = duty.parts.iter().map(|&submitted| Lighter {
                            bands: duty.bands,
                            submitted,
                            tail: None,
                        });
                        let tails = duty.tails.iter().map(|&cut| Lighter {
                            bands: duty.bands,
                            submitted: duty.bands,
                            tail: Some(cut),
                        });
                        for lighter in parts.chain(tails) {
                            streams.push(timed_stream(
                                scope,
                                env,
                                p,
                                stats,
                                cadence,
                                ledger,
                                Some(lighter),
                            )?);
                        }
                    }
                }
            }
        }
    }
    Ok(streams)
}

/// A work clock in one line: mean, p50 and p95 of the nonzero reads, the
/// RPn and RP0 shares and how many reads it holds.
fn clock_label(clock: &WorkClock) -> String {
    format!(
        "mean {} p50 {} p95 {} MHz RPn {} RP0 {} ({} reads, {} zero)",
        clock.mean_mhz.map_or("-".to_owned(), |v| format!("{v:.0}")),
        clock
            .mhz
            .as_ref()
            .map_or("-".to_owned(), |q| format!("{:.0}", q.p50)),
        clock
            .mhz
            .as_ref()
            .map_or("-".to_owned(), |q| format!("{:.0}", q.p95)),
        clock
            .at_rpn_share
            .map_or("-".to_owned(), |v| format!("{:.0} %", v * 100.0)),
        clock
            .at_rp0_share
            .map_or("-".to_owned(), |v| format!("{:.0} %", v * 100.0)),
        clock.reads,
        clock.zero_reads
    )
}

/// One stream of `p` through S6's harness, with the device's other
/// clients over the run, the load average at its end and what it cost
/// (`ledger`'s reads); a `resource` scope's stream comes after an idle
/// stretch and is judged on its resource gates. `lighter` cuts the frame
/// into that many bands and submits the first ones only, through the tail
/// it cuts.
fn timed_stream(
    scope: &Scope,
    env: &Env,
    p: &Prepared,
    stats: bool,
    cadence: Cadence,
    ledger: &Ledger,
    lighter: Option<Lighter>,
) -> Result<TimedStream> {
    let bands = lighter.map_or(p.bands, |l| l.bands);
    let cut_tables = lighter
        .and_then(|l| l.tail)
        .map(|cut| StreamTables::new(&p.case.layout, &p.plan, cut.config()))
        .transpose()?;
    let tables = cut_tables.as_ref().unwrap_or(&p.tables);
    let pass = timed_pass(env, p.case, &p.plan, tables, stats, Some(bands), &p.grid)?;
    let submitted = lighter.map_or(bands, |l| l.submitted);
    let compiled = pass.compiled_subgroup_size();
    let compiled_subgroups = pass.compiled_subgroup_sizes();
    let cut = pass.cut();
    let state_bytes = 4 * u64::try_from(pass.state_words()?)?;
    let output_bytes = pass.output_layout().size();
    let owned_bytes = pass.owned_bytes();
    let pass_bytes = pass.pass_bytes()?;
    let layout = &p.case.layout;
    let bytes_per_sample_x4 = u64::from(layout.stride()) * 4 / u64::from(layout.width());
    let mut timed = TimedIsp {
        bands_run: usize::try_from(submitted)?,
        pass,
        grid: &p.grid,
        noise: &env.shared.noise,
        expected: &p.expected,
        stats,
        frames: vec![check_params(0); RING_SLOTS],
        next: 0,
        valid_bits: env.device.facts().timestamp_valid_bits,
        period_ns: f64::from(env.device.facts().timestamp_period_ns),
        pass_us: Vec::new(),
    };
    let idle = scope
        .resources
        .then(|| ledger.idle(IDLE_BASELINE))
        .transpose()?;
    let before = gpu_clients::sample(ledger.pdev());
    let started = Instant::now();
    let run = run_stream(
        env.device,
        &mut timed,
        StreamPlan {
            cadence,
            warm_up: scope.warm_up,
            recorded: scope.recorded,
        },
        ledger,
        env.clock,
    );
    let wall_ns = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let shared = gpu_clients::shared_use(
        &before,
        &gpu_clients::sample(ledger.pdev()),
        std::process::id(),
        ledger.node(),
        wall_ns,
    );
    let load_average = load_average();
    let resources = ResourceUse::of(&run);
    let ring_bytes = env.imports.iter().map(ImportedBuffer::size).sum();
    let begins: Vec<Option<i64>> = run
        .frames
        .iter()
        .filter(|f| f.recorded)
        .map(|f| f.placed.map(|placed| placed.begin_ns))
        .collect();
    let passes = pass_timings(
        &timed.pass_us,
        &begins,
        run.clock.as_ref(),
        run.ledger.rpn_mhz,
        run.ledger.rp0_mhz,
        &pass_bytes,
    );
    drop(timed);
    let checks = check_stream(&run);
    let gates = checks.gates();
    let plan_label = plan_name(&p.plan);
    let timings = StreamTimings::of(&run);
    let paced_period_ns = match cadence {
        Cadence::BackToBack => None,
        Cadence::Paced { period_ns } => Some(period_ns),
    };
    let name = format!(
        "{plan_label}/{}/{}/{}{}",
        p.case.name,
        stats_label(stats),
        cadence.name(),
        paced_period_ns.map_or(String::new(), |ns| format!("-{}ms", ns / 1_000_000))
    ) + &lighter.map_or(String::new(), |l| {
        format!("/part-{}-of-{}", l.submitted, l.bands)
            + &l.tail.map_or(String::new(), |cut| format!("/{}", cut.name))
    });
    eprintln!(
        "timing {name}: gpu {} submit path p95 {} others busy {:.1} ms holders {:?} load {} \
         error {:?}",
        timings.gpu_us.as_ref().map_or("-".to_owned(), |q| format!(
            "p50 {:.0} p95 {:.0} p99 {:.0} µs",
            q.p50, q.p95, q.p99
        )),
        timings
            .submit_path_us
            .as_ref()
            .map_or("-".to_owned(), |q| format!("{:.0} µs", q.p95)),
        shared.others_busy_ns as f64 / 1e6,
        shared.holders,
        load_average,
        run.error
    );
    let thermal = idle
        .as_ref()
        .map(|idle| ThermalOutcome::of(&idle.thermal, &resources.thermal));
    let resource_gates = if scope.resources {
        resource_gates(p.size, &resources, owned_bytes, ring_bytes)
    } else {
        Vec::new()
    };
    eprintln!(
        "resources {name}: busy {} W mean {} p50 {} µs clock {} sampler {} cpu/frame mean {} \
         p99 {} µs wake-ups/frame {} rss {} → {} KiB gpu {} B allocs after frame 0 {:?} \
         suspended {} ns{}",
        resources
            .busy_fraction
            .map_or("-".to_owned(), |f| format!("{:.1} %", f * 100.0)),
        resources
            .work_rp0_mean_us
            .map_or("-".to_owned(), |v| format!("{v:.0}")),
        resources
            .work_rp0_us
            .as_ref()
            .map_or("-".to_owned(), |q| format!("{:.0}", q.p50)),
        resources.clock.as_ref().map_or("-".to_owned(), clock_label),
        resources
            .sampler
            .as_ref()
            .map_or("-".to_owned(), |c| format!(
                "{} reads {} failed cpu {:.1} ms",
                c.reads,
                c.failed_reads,
                c.cpu_ns as f64 / 1e6
            )),
        resources
            .cpu_mean_us
            .map_or("-".to_owned(), |v| format!("{v:.0}")),
        resources
            .cpu_us
            .as_ref()
            .map_or("-".to_owned(), |q| format!("{:.0}", q.p99)),
        resources
            .voluntary_per_frame
            .map_or("-".to_owned(), |v| format!("{v:.2}")),
        resources.post_init_rss_kib.unwrap_or(0),
        resources.peak_rss_kib.unwrap_or(0),
        owned_bytes.total() + ring_bytes,
        resources.allocations_after_first_frame,
        resources.suspended_ns,
        resource_gates
            .iter()
            .map(|g| format!(" {} {}", g.gate, if g.pass { "PASS" } else { "FAIL" }))
            .collect::<String>()
    );
    let medians: Vec<String> = passes
        .iter()
        .map(|p| {
            let time = p.gpu_us.as_ref().map_or("-".to_owned(), |q| {
                format!("p10 {:.0} p50 {:.0} µs", q.p10, q.p50)
            });
            let work = p
                .work_rp0_us
                .as_ref()
                .map_or("-".to_owned(), |q| format!("{:.0}", q.p50));
            let bytes = p.bytes.map_or("-".to_owned(), |b| {
                format!(
                    "read {:.2} written {:.2} MB",
                    b.read as f64 / 1e6,
                    b.written as f64 / 1e6
                )
            });
            let clock = p.clock.as_ref().map_or("-".to_owned(), clock_label);
            format!("{} {time} W p50 {work} µs clock {clock} {bytes}", p.pass)
        })
        .collect();
    eprintln!("timing {name} passes: {}", medians.join(", "));
    Ok(TimedStream {
        name,
        plan: plan_label,
        case: p.case.name,
        stats,
        cadence: cadence.name(),
        paced_period_ns,
        bands: p.bands,
        compiled_subgroup: compiled,
        cut,
        compiled_subgroups,
        passes,
        bytes_per_sample_x4,
        state_bytes,
        output_bytes,
        owned_bytes,
        pass: run.error.is_none() && !gates.is_empty() && gates.iter().all(|g| g.pass),
        error: run.error.clone(),
        gates,
        timings,
        checks,
        shared,
        load_average,
        ring_bytes,
        resources,
        idle,
        thermal,
        resource_gates,
        frames: run.frames,
        period_ns: run.period_ns,
    })
}

/// A timed stream's name segment: S1-S8 with statistics or without.
fn stats_label(stats: bool) -> &'static str {
    if stats {
        "s1-s8"
    } else {
        "s1-s8-nostats"
    }
}

/// The back-to-back timed stream of `plan` and `case`, with statistics or
/// without.
fn stream_of<'s>(
    streams: &'s [TimedStream],
    plan: &str,
    case: &str,
    stats: bool,
) -> Option<&'s TimedStream> {
    streams.iter().find(|s| {
        s.plan == plan && s.case == case && s.stats == stats && s.cadence == "back-to-back"
    })
}

/// The primary timed stream of `plan`: packed at 4820, back to back, with
/// statistics or without.
fn primary_stream<'s>(
    streams: &'s [TimedStream],
    plan: &str,
    stats: bool,
) -> Option<&'s TimedStream> {
    stream_of(streams, plan, PRIMARY_CASE, stats)
}

/// The case the primary streams, the stream without statistics and the
/// band split run on.
const PRIMARY_CASE: &str = "raw10-packed-4820";

/// The design's cost budget (GPU medians, µs) of `stage` in the column of
/// `plan`: full size (the table's 3840x2160 column), 1080p V1 or 640x480.
/// A pass's budget is that of the stages it runs: the plane pass S1-S4,
/// S5's pass S5; the statistics pass has no row of its own (it is part of
/// `statistics`), nor have S6's pass and the tail (the design budgets S6,
/// S7 and S8 together, a sum of two passes).
fn budget_us(plan: &str, stage: &str) -> Option<f64> {
    let column = if plan == FULL.name() {
        0
    } else if plan == HD.name() {
        1
    } else if plan == VGA.name() {
        2
    } else {
        return None;
    };
    let row: [f64; 3] = match stage {
        "all stages" => [7200.0, 2200.0, 1300.0],
        "statistics" => [150.0, 150.0, 150.0],
        "plane" => [1250.0, 1150.0, 950.0],
        "s5" => [2500.0, 200.0, 100.0],
        _ => return None,
    };
    Some(row[column])
}

/// The costs of every plan the primary case ran without statistics too:
/// the whole frame, the statistics (the two streams' difference) and each
/// pass of the stream with statistics, each beside its budget.
fn stage_costs(streams: &[TimedStream]) -> Vec<StageCost> {
    let mut costs = Vec::new();
    for without in streams
        .iter()
        .filter(|s| !s.stats && s.cadence == "back-to-back")
    {
        let (plan, case) = (without.plan.as_str(), without.case);
        let Some(with) = stream_of(streams, plan, case, true) else {
            continue;
        };
        let quantiles = |s: &TimedStream| s.timings.gpu_us.as_ref().map(|q| (q.p50, q.p95));
        let row = |stage, source, value: Option<(f64, f64)>| StageCost {
            plan: plan.to_owned(),
            case,
            stage,
            source,
            median_us: value.map(|v| v.0),
            p95_us: value.map(|v| v.1),
            budget_us: budget_us(plan, stage),
        };
        costs.push(row("all stages", "s1-s8", quantiles(with)));
        let difference = quantiles(with)
            .zip(quantiles(without))
            .map(|(a, b)| (a.0 - b.0, a.1 - b.1));
        costs.push(row("statistics", "s1-s8 − s1-s8-nostats", difference));
        for pass in &with.passes {
            costs.push(row(
                pass.pass,
                "stage stamps",
                pass.gpu_us.as_ref().map(|q| (q.p50, q.p95)),
            ));
        }
    }
    costs
}

/// P15's yardstick: a copy kernel between two device-local buffers.
#[derive(Debug, Clone, Serialize)]
pub struct CopyBandwidth {
    pub bytes: u64,
    pub gpu_us: Vec<f64>,
    pub median_us: f64,
    /// Bytes read plus bytes written over the median time.
    pub median_gb_per_s: f64,
    pub best_gb_per_s: f64,
}

/// The bytes one timed stream's kernels move per frame [deduced from its
/// cut]: the raw loads (halos reloaded), the temporal state read and
/// written, the output written; and that traffic's time at the copy
/// kernel's median bandwidth.
#[derive(Debug, Clone, Serialize)]
pub struct KernelBytes {
    pub plan: String,
    pub case: &'static str,
    pub raw_load_bytes: u64,
    pub state_bytes: u64,
    pub output_bytes: u64,
    pub total_bytes: u64,
    pub at_copy_bandwidth_us: f64,
}

/// Bytes of each copy buffer (64 MiB).
const COPY_BYTES: u64 = 64 << 20;

/// `copy`: [`COPY_BYTES`] copied by `copy_words` between two device-local
/// buffers (the source filled once), [`PROFILE_WARM_UP`] untimed then
/// [`PROFILE_FRAMES`] timed submissions of the one dispatch.
fn run_copy(env: &Env) -> Result<CopyBandwidth> {
    let words = usize::try_from(COPY_BYTES / 4)?;
    let mut pass = KernelPass::new(
        env.device,
        COPY_WORDS,
        PassLayout {
            bindings: 2,
            push_constant_words: 1,
            slots: 1,
            subgroup_size: None,
            subgroup_arithmetic: false,
            subgroup_shuffle: false,
            stage_stamps: 0,
        },
    )?;
    let spec = BufferSpec {
        words,
        memory: BufferMemory::Device,
        clearable: true,
    };
    let src = pass.add_buffer(spec)?;
    let dst = pass.add_buffer(spec)?;
    pass.bind(0, &[Binding::Owned(src), Binding::Owned(dst)])?;
    let vectors = u32::try_from(COPY_BYTES / 16)?;
    let copy = [Step::Dispatch {
        push: vec![vectors],
        groups: [vectors.div_ceil(256), 1, 1],
    }];
    // The pass runs no program without a dispatch: the fill carries one
    // untimed copy after it (ordered by the clear's barrier).
    let fill = pass.submit(
        0,
        &[
            Step::Clear {
                buffer: src,
                first: 0,
                words: words as u64,
                value: 0x5a5a_5a5a,
            },
            copy[0].clone(),
        ],
    )?;
    pass.complete(fill)?;
    let mut times = Vec::new();
    for index in 0..PROFILE_WARM_UP + PROFILE_FRAMES {
        let in_flight = pass.submit(0, &copy)?;
        let completion = pass.complete(in_flight)?;
        if index >= PROFILE_WARM_UP {
            let ns = completion
                .gpu_time_ns
                .context("the queue has no timestamps")?;
            times.push(ns / 1e3);
        }
    }
    let (min_us, median_us, _) = spread(&times).context("no copy frame")?;
    let moved = 2.0 * COPY_BYTES as f64;
    let report = CopyBandwidth {
        bytes: COPY_BYTES,
        median_gb_per_s: moved / (median_us * 1e3),
        best_gb_per_s: moved / (min_us * 1e3),
        median_us,
        gpu_us: times,
    };
    eprintln!(
        "copy {} MiB: median {:.0} µs, {:.1} GB/s (best {:.1})",
        COPY_BYTES >> 20,
        report.median_us,
        report.median_gb_per_s,
        report.best_gb_per_s
    );
    Ok(report)
}

/// The kernel bytes of every primary S1-S8 stream (back to back, each
/// case) at `copy`'s median bandwidth.
fn kernel_bytes(streams: &[TimedStream], copy: &CopyBandwidth) -> Vec<KernelBytes> {
    streams
        .iter()
        .filter(|s| s.stats && s.cadence == "back-to-back")
        .map(|s| {
            let raw_load_bytes = s.cut.raw_samples * s.bytes_per_sample_x4 / 4;
            let total_bytes = raw_load_bytes + s.state_bytes + s.output_bytes;
            KernelBytes {
                plan: s.plan.clone(),
                case: s.case,
                raw_load_bytes,
                state_bytes: s.state_bytes,
                output_bytes: s.output_bytes,
                total_bytes,
                at_copy_bandwidth_us: total_bytes as f64 / (copy.median_gb_per_s * 1e3),
            }
        })
        .collect()
}

/// The code budget of one pipeline: at most this many instructions, and
/// no spill at the subgroup size the driver chose.
const CODE_INSTRUCTIONS: u64 = 6000;

/// One shipped kernel's pipeline against the code budget, from the
/// compiler's statistics (VK_KHR_pipeline_executable_properties, under
/// the names Mesa's Intel driver gives them: Instructions, Spills, Fills;
/// a driver without them fails the budget).
#[derive(Debug, Clone, Serialize)]
pub struct CodeBudget {
    pub kernel: String,
    pub subgroup_size: Option<u32>,
    pub instructions: Option<u64>,
    pub spills: Option<u64>,
    pub fills: Option<u64>,
    pub pass: bool,
    /// Every integer statistic the driver gave.
    pub statistics: Vec<(String, u64)>,
}

/// `code`: every shipped kernel's pipeline, built as the ISP pass builds
/// it (its layout, the driver's subgroup size), against the code budget.
fn run_code(env: &Env) -> Result<Vec<CodeBudget>> {
    let shipped = spec::shipped();
    let built = shipped
        .iter()
        .map(kernels::kernel)
        .collect::<Result<Vec<_>, _>>()?;
    // The sense front's layout: the shipped set holds its kernels.
    let pass = KernelPass::with_kernels(env.device, &built, pass_layout(1, Front::Sense))?;
    let rows: Vec<CodeBudget> = shipped
        .iter()
        .zip(pass.pipeline_code())
        .map(|(kernel, code)| {
            let statistic = |name: &str| code.as_ref().and_then(|c| c.statistic(name));
            let instructions = statistic("Instructions");
            let spills = statistic("Spills");
            let fills = statistic("Fills");
            CodeBudget {
                kernel: kernel.name(),
                subgroup_size: code.as_ref().map(|c| c.subgroup_size),
                instructions,
                spills,
                fills,
                pass: spills == Some(0) && instructions.is_some_and(|n| n <= CODE_INSTRUCTIONS),
                statistics: code.map(|c| c.statistics).unwrap_or_default(),
            }
        })
        .collect();
    let shown = |v: Option<u64>| v.map_or("-".to_owned(), |v| v.to_string());
    for row in &rows {
        eprintln!(
            "code {}: SIMD{} {} instructions, {} spills, {} fills: {}",
            row.kernel,
            row.subgroup_size.map_or("-".to_owned(), |s| s.to_string()),
            shown(row.instructions),
            shown(row.spills),
            shown(row.fills),
            if row.pass { "PASS" } else { "FAIL" }
        );
    }
    Ok(rows)
}

/// Frames of the `sense` section, from the bench's generator: one whole
/// sweep of the dynamic test's bands.
const SENSE_FRAMES: u64 = DPC_BANDS as u64;

/// The output sizes of the `sense` section: the sense front's
/// ([`PROBE_SIZES`]) and the smallest the checks run.
const SENSE_SIZES: [OutputSize; 3] = [VGA, OutputSize::new(1280, 720), HD];

/// One stream of the `sense` section: its front's S5 records and defect
/// list against the CPU reference's (`cpu::fold` on the sensor domain's
/// plane) on the same frames, S3 on both sides (the shared static map and
/// the dynamic band). On the sense front they must be equal; a stream on
/// the passes is a diagnostic (their S5 is not `cpu::fold`'s).
#[derive(Debug, Clone, Serialize)]
pub struct SenseCheck {
    pub stream: String,
    /// The front that ran ([`PlanFacts::front`]).
    pub front: String,
    pub frames: u32,
    /// Records compared (cells × frames).
    pub records: u64,
    /// Records that differ in any word.
    pub differing: u64,
    pub first_difference: Option<SenseDifference>,
    /// The CPU's detections over every frame, and the frames whose defect
    /// lists differ ([`DefectCounts::pass`]).
    pub detections: u64,
    pub defect_frames_differing: u32,
    /// The frames whose statistics slot differs from the CPU's (the
    /// clipped outputs, S5's count, left out), and the first's comparison.
    pub stats_frames_differing: u32,
    pub first_stats_difference: Option<String>,
    /// FNV-1a (64 bits) of the GPU's records over every frame.
    pub digest: String,
}

/// The first record of a [`SenseCheck`] that differs.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct SenseDifference {
    pub frame: u32,
    pub cell: (u32, u32),
    pub gpu: [u32; 4],
    pub cpu: [u32; 4],
}

/// `cpu::fold`'s output as S5 records ([`s5`]'s layout).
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

/// `sense`: every stream at [`SENSE_SIZES`] (the mild grid) that runs the
/// sense front or today's Bayer reduce S5 (`isp_s5_reduce_bayer`) against
/// `cpu::fold` after the CPU's sensor domain, both with S3 (the shared
/// static map, the dynamic band) and S4, record for record, defect list for
/// list and statistics slot for slot.
fn run_sense(
    env: &Env,
    ring: &mut Ring,
    cases: &[Case],
    samples: &[Vec<u16>],
) -> Result<Vec<SenseCheck>> {
    let shared = env.shared;
    let sensor = SensorConfig::default();
    ensure!(sensor.stats, "the sense check needs statistics");
    let mut checks = Vec::new();
    for case in cases {
        let grid = mild_grid(case)?;
        let frames = samples
            .iter()
            .map(|s| pack_frame(case, s))
            .collect::<Result<Vec<_>>>()?;
        for size in SENSE_SIZES {
            let Ok(plan) = plan_of(&case.layout, (size.width, size.height), size.variant) else {
                eprintln!("sense {}/{}: no plan", size.name(), case.name);
                continue;
            };
            let stream = format!("{}/{}", plan_name(&plan), case.name);
            let (front, _) = front_of(&case.layout, &plan, &sensor, true);
            let bayer_reduce = matches!(
                kernels::s5_spec(&case.layout, plan.entry, &nv12()),
                spec::S5::Reduce(spec::Colour::Bayer)
            );
            if front == Front::Passes && !bayer_reduce {
                continue;
            }
            let tables = StreamTables::new(&case.layout, &plan, nv12())?;
            let mut pass = IspPass::new(
                env.device,
                &IspStream {
                    layout: &case.layout,
                    plan: &plan,
                    tables: &tables,
                    sensor,
                    static_map: Some(&shared.map),
                    bands: 1,
                    host_state: true,
                },
            )
            .with_context(|| format!("the ISP pass of {stream}"))?;
            for (slot, input) in env.imports.iter().enumerate() {
                pass.bind_input(slot, input)?;
                pass.write_tables(
                    slot,
                    &SensorTables {
                        grid: &grid,
                        thresholds: &shared.thresholds,
                        bins: &shared.bins,
                    },
                )?;
            }
            ensure!(
                pass.front() == front,
                "{stream}: the pass took another front than front_of"
            );
            let fold = FoldTables::new(plan.tables.as_ref().context("not a reduce plan")?, &grid)?;
            let (w, h) = plan.output;
            let mut check = SenseCheck {
                stream,
                front: front_name(&pass, &case.layout, &plan, &sensor),
                frames: 0,
                records: 0,
                differing: 0,
                first_difference: None,
                detections: 0,
                defect_frames_differing: 0,
                stats_frames_differing: 0,
                first_stats_difference: None,
                digest: String::new(),
            };
            let mut digest = FNV_OFFSET;
            for (f, bytes) in frames.iter().enumerate() {
                let slot = f % RING_SLOTS;
                let index = u32::try_from(f)?;
                ring.write(slot, bytes)?;
                let frame = check_params(index);
                pass.prepare(slot, &grid, &shared.noise, &frame, Some(false))?;
                submit_in_parts(&mut pass, slot)?;
                pass.finish(slot, false)?;
                let gpu = pass.read_s5_records()?;
                let gpu_defects = pass.read_defects(slot)?;
                let gpu_stats = pass.read_stats(slot)?.context("no statistics slot")?;
                let input = SensorInput {
                    layout: &case.layout,
                    frame: bytes,
                    plan: &plan,
                    grid: &grid,
                    thresholds: &shared.thresholds,
                    bins: &shared.bins,
                    static_map: Some(&shared.map),
                    config: &sensor,
                    frame_params: &frame,
                    slot_bands: pass.bands().len() as u32,
                };
                let domain = run_sensor_domain(&input, shared.threads)?;
                let defects = DefectCounts::of(
                    &domain.defects,
                    &gpu_defects,
                    &domain.plane,
                    plan.window.rect,
                );
                check.detections += u64::from(defects.cpu_detections);
                if !defects.pass() {
                    check.defect_frames_differing += 1;
                }
                let mut cpu_stats = domain.stats.clone().context("no CPU statistics")?;
                let mut gpu_stats = gpu_stats;
                let clipped_outputs = Counter::ClippedOutputs.index();
                cpu_stats.counters_mut()[clipped_outputs] = 0;
                gpu_stats.counters_mut()[clipped_outputs] = 0;
                let stats = cpu_stats.compare(&gpu_stats);
                if !matches!(stats, SlotComparison::Equal { .. }) {
                    check.stats_frames_differing += 1;
                    if check.first_stats_difference.is_none() {
                        check.first_stats_difference = Some(format!("frame {index}: {stats:?}"));
                    }
                }
                let mut out = OpponentPlanes::new(w, h);
                let mut clip = vec![0.0f32; (w * h) as usize];
                let fold_input = FoldInput {
                    layout: &case.layout,
                    frame: bytes,
                    plane: &domain.plane,
                    grid: &grid,
                    tables: &fold,
                };
                run_fold(&fold_input, &mut out, &mut clip)?;
                let cpu = fold_records(&out, &clip);
                ensure!(
                    gpu.len() == cpu.len(),
                    "{}: {} GPU words, {} CPU words",
                    check.stream,
                    gpu.len(),
                    cpu.len()
                );
                let (gpu_records, _) = gpu.as_chunks::<4>();
                let (cpu_records, _) = cpu.as_chunks::<4>();
                for (n, (g, c)) in gpu_records.iter().zip(cpu_records).enumerate() {
                    if g != c {
                        check.differing += 1;
                        if check.first_difference.is_none() {
                            let n = u32::try_from(n)?;
                            check.first_difference = Some(SenseDifference {
                                frame: index,
                                cell: (n % (w / 2), n / (w / 2)),
                                gpu: *g,
                                cpu: *c,
                            });
                        }
                    }
                }
                for word in &gpu {
                    digest = fnv1a(digest, &word.to_le_bytes());
                }
                check.records += (gpu.len() / 4) as u64;
                check.frames += 1;
            }
            check.digest = format!("{digest:016x}");
            eprintln!(
                "sense {} ({}): {} frames, {} records, {} differing, {} detections, {} frames with other defect lists, {} frames with other statistics{}{}",
                check.stream,
                check.front,
                check.frames,
                check.records,
                check.differing,
                check.detections,
                check.defect_frames_differing,
                check.stats_frames_differing,
                check
                    .first_difference
                    .map_or(String::new(), |d| format!(", first {d:x?}")),
                check
                    .first_stats_difference
                    .as_ref()
                    .map_or(String::new(), |d| format!(", first statistics {d}")),
            );
            checks.push(check);
        }
    }
    Ok(checks)
}

/// Frames of the zero-copy run on each input lane.
const ZERO_COPY_FRAMES: u32 = 30;

/// One input lane of P6's input half: the ISP pass on a ring of that
/// lane, what the ledger counted while its frames ran, and how its output
/// compared.
#[derive(Debug, Clone, Serialize)]
pub struct ZeroCopyLane {
    pub lane: &'static str,
    pub plan: String,
    pub frames: u32,
    /// Imports of the lane's kind made for its ring.
    pub imports: u64,
    /// Frames the CPU copied into device memory while the frames ran.
    pub frame_copies: u64,
    pub frame_copy_bytes: u64,
    /// Device allocations made while the frames ran (a staging copy would
    /// need one).
    pub allocations_during_frames: usize,
    /// The pass's own allocations (made once, before the frames).
    pub pass_allocation_bytes: Vec<u64>,
    /// Frames whose statistics slot and defect list equal the CPU's.
    pub frames_equal_cpu: u32,
    /// Frames whose output bytes equal the first lane's frame.
    pub outputs_equal_first_lane: Option<u32>,
}

/// `zero-copy` (P6, input half): 1080p V1 from RAW10 packed at 4820,
/// S1-S8 with statistics, [`ZERO_COPY_FRAMES`] frames over the five slots
/// of a udmabuf ring, then of a host-pointer ring, both imported (no copy
/// path exists). The ledger is read before the ring, after the pass is
/// made and after the frames.
fn run_zero_copy(
    env: &Env,
    udmabuf: &UdmabufDevice,
    samples: &[Vec<u16>],
    packed: &Case,
) -> Result<Vec<ZeroCopyLane>> {
    let shared = env.shared;
    let grid = mild_grid(packed)?;
    let plan = plan_of(&packed.layout, (HD.width, HD.height), HD.variant)?;
    let tables = StreamTables::new(&packed.layout, &plan, nv12())?;
    let bytes = samples
        .iter()
        .map(|s| pack_frame(packed, s))
        .collect::<Result<Vec<_>>>()?;
    let mut lanes = Vec::new();
    let mut first: Vec<Vec<u8>> = Vec::new();
    for lane in [InputLane::Udmabuf, InputLane::HostPointer] {
        let before = env.device.ledger();
        let (mut ring, mappings) = Ring::new(udmabuf, lane, packed.layout.frame_bytes())?;
        let imports = ring.import(env.device, &mappings)?;
        for (slot, b) in bytes.iter().enumerate() {
            ring.write(slot, b)?;
        }
        let made = env.device.ledger();
        let ring_env = Env {
            device: env.device,
            imports: &imports,
            shared,
            seed_state: false,
            clock: env.clock,
        };
        let mut pass = timed_pass(&ring_env, packed, &plan, &tables, true, None, &grid)?;
        let bands = pass.bands().len() as u32;
        let expected = (0..ZERO_COPY_FRAMES)
            .map(|index| {
                let b = &bytes[index as usize % RING_SLOTS];
                expected_of(env, packed, &plan, &grid, b, index, bands)
            })
            .collect::<Result<Vec<_>>>()?;
        let ready = env.device.ledger();
        let mut equal_cpu = 0u32;
        let mut equal_first = 0u32;
        let mut outputs = Vec::new();
        for index in 0..ZERO_COPY_FRAMES {
            let slot = index as usize % RING_SLOTS;
            let frame = check_params(index);
            pass.prepare(slot, &grid, &shared.noise, &frame, Some(false))?;
            submit_in_parts(&mut pass, slot)?;
            let reference = &expected[index as usize];
            let stats = pass.read_stats(slot)?.context("no statistics slot")?;
            let words = reference
                .stats
                .as_deref()
                .context("no reference statistics")?;
            let (e, c) = slot_words_equal(words, &frame, stats);
            let defects = pass.read_defects(slot)?;
            let mut found = defects.entries.clone();
            found.sort_unstable();
            let defects_equal =
                defects.detections == reference.detections && found == reference.sorted;
            pass.finish(slot, false)?;
            let mut out = vec![0u8; usize::try_from(pass.output_layout().size())?];
            pass.read_output(slot, &mut out)?;
            equal_cpu += u32::from(e == c && defects_equal);
            if let Some(f) = first.get(index as usize) {
                equal_first += u32::from(*f == out);
            }
            outputs.push(out);
        }
        let after = env.device.ledger();
        drop(pass);
        let kind = match lane {
            InputLane::Udmabuf => ImportKind::DmaBuf,
            InputLane::HostPointer => ImportKind::HostPointer,
        };
        let row = ZeroCopyLane {
            lane: lane_name(lane),
            plan: plan_name(&plan),
            frames: ZERO_COPY_FRAMES,
            imports: made.imports_since(&before, kind),
            frame_copies: after.frame_copies_since(&before),
            frame_copy_bytes: after.frame_copy_bytes_since(&before),
            allocations_during_frames: after.owned_since(&ready).len(),
            pass_allocation_bytes: ready.owned_since(&made).to_vec(),
            frames_equal_cpu: equal_cpu,
            outputs_equal_first_lane: (!first.is_empty()).then_some(equal_first),
        };
        eprintln!(
            "zero-copy {}: {} imports, {} frame copies, {} allocations during frames, {}/{} frames equal the CPU, outputs equal the first lane: {:?}",
            row.lane,
            row.imports,
            row.frame_copies,
            row.allocations_during_frames,
            row.frames_equal_cpu,
            row.frames,
            row.outputs_equal_first_lane
        );
        lanes.push(row);
        if first.is_empty() {
            first = outputs;
        }
    }
    Ok(lanes)
}

fn gate(name: &str, pass: bool, detail: String) -> Gate {
    Gate {
        name: name.to_owned(),
        pass,
        detail,
    }
}

/// A section's gate over its checks (an empty set fails).
fn checks_gate(name: &str, checks: &[&FrameCheck]) -> Gate {
    let failed: Vec<String> = checks
        .iter()
        .filter(|c| !c.pass)
        .map(|c| format!("{} f{}", c.stream, c.frame))
        .collect();
    let max = checks.iter().map(|c| c.output.max_diff).max().unwrap_or(0);
    let worst_far = checks
        .iter()
        .map(|c| c.output.far as f64 / c.output.pixels.max(1) as f64)
        .fold(0.0, f64::max);
    gate(
        name,
        !checks.is_empty() && failed.is_empty(),
        format!(
            "{} frames, {} failing{}; largest difference {max} codes, worst far fraction {:.5}",
            checks.len(),
            failed.len(),
            if failed.is_empty() {
                String::new()
            } else {
                format!(" ({})", failed.join(", "))
            },
            worst_far
        ),
    )
}

/// A gate on the ages of `checks`' frames that compared them: identical CPU
/// vs GPU on every one.
fn ages_gate(name: &str, checks: &[&FrameCheck]) -> Gate {
    let ages: Vec<&AgeDigests> = checks.iter().filter_map(|c| c.ages.as_ref()).collect();
    let differing: Vec<&&AgeDigests> = ages.iter().filter(|a| !a.equal()).collect();
    gate(
        name,
        !ages.is_empty() && differing.is_empty(),
        format!(
            "{} frames, {} differing; worst {} cells, largest difference {}/32 frame",
            ages.len(),
            differing.len(),
            differing.iter().map(|a| a.differing).max().unwrap_or(0),
            differing
                .iter()
                .map(|a| a.max_difference)
                .max()
                .unwrap_or(0)
        ),
    )
}

/// A gate on the primary stream's GPU percentile (S1-S8 with statistics,
/// back to back) at `plan`.
fn timing_gate(streams: &[TimedStream], name: &str, plan: &str, p95: bool, limit_us: f64) -> Gate {
    let value = primary_stream(streams, plan, true)
        .and_then(|s| s.timings.gpu_us.as_ref())
        .map(|p| if p95 { p.p95 } else { p.p50 });
    let what = if p95 { "p95" } else { "median" };
    gate(
        name,
        value.is_some_and(|v| v <= limit_us),
        match value {
            Some(v) => format!("{plan} s1-s8 GPU {what} {v:.0} µs, limit {limit_us:.0} µs"),
            None => format!("{plan} s1-s8 has no GPU time"),
        },
    )
}

/// Our process at one point of a lifecycle cycle.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Footprint {
    pub fds: usize,
    pub vm_rss_kib: u64,
    pub rss_anon_kib: u64,
    /// Every DRM client we hold on the device (the bench's own included).
    pub gpu: ClientTotals,
}

fn footprint(pdev: &str) -> Footprint {
    let status = proc_status().unwrap_or_default();
    Footprint {
        fds: open_fds(),
        vm_rss_kib: status.vm_rss_kib,
        rss_anon_kib: status.rss_anon_kib,
        gpu: own_clients_now(pdev),
    }
}

/// One cycle: the footprint with the cycle's instance, device and ring
/// imports created, its stream's verdict, and the footprint once they are
/// destroyed.
#[derive(Debug, Clone, Serialize)]
pub struct LifecycleCycle {
    pub cycle: u32,
    pub created: Footprint,
    pub stream: String,
    pub stream_pass: bool,
    pub error: Option<String>,
    pub allocations_after_first_frame: Option<u64>,
    pub destroyed: Footprint,
}

/// `lifecycle`: [`LIFECYCLE_CYCLES`] cycles of create (a Vulkan instance,
/// a device, the ring's imports, the pass), stream [`LIFECYCLE_FRAMES`]
/// paced frames, destroy. Each cycle must come back to the first cycle's
/// open fds, DRM clients and GPU memory exactly, and to its VmRSS within
/// G4's 1 MB, at both points; every stream must pass (its wrap replay
/// aside: a 30-frame stream is too short for it).
#[derive(Debug, Clone, Serialize)]
pub struct Lifecycle {
    pub plan: String,
    pub cycles: Vec<LifecycleCycle>,
    pub pass: bool,
    pub detail: String,
}

impl Lifecycle {
    fn judge(plan: String, cycles: Vec<LifecycleCycle>) -> Self {
        let limit_kib = RSS_FLAT_BYTES / 1024;
        let mut fds_moved = 0;
        let mut gpu_moved = 0;
        let (mut rss_up_kib, mut anon_up_kib) = (0u64, 0u64);
        if let Some(first) = cycles.first() {
            for cycle in &cycles {
                for (now, was) in [
                    (&cycle.created, &first.created),
                    (&cycle.destroyed, &first.destroyed),
                ] {
                    fds_moved += usize::from(now.fds != was.fds);
                    gpu_moved += usize::from(!same_gpu(now.gpu, was.gpu));
                    rss_up_kib = rss_up_kib.max(now.vm_rss_kib.saturating_sub(was.vm_rss_kib));
                    anon_up_kib =
                        anon_up_kib.max(now.rss_anon_kib.saturating_sub(was.rss_anon_kib));
                }
            }
        }
        let failing: Vec<u32> = cycles
            .iter()
            .filter(|c| !c.stream_pass)
            .map(|c| c.cycle)
            .collect();
        let pass = cycles.len() == LIFECYCLE_CYCLES as usize
            && fds_moved == 0
            && gpu_moved == 0
            && rss_up_kib <= limit_kib
            && failing.is_empty();
        let detail = format!(
            "{} cycles; points off cycle 1: fds {fds_moved}, GPU memory or clients \
             {gpu_moved}; VmRSS up to {rss_up_kib} KiB, RssAnon up to {anon_up_kib} KiB \
             (≤ {limit_kib}); failing streams {failing:?}",
            cycles.len()
        );
        Self {
            plan,
            cycles,
            pass,
            detail,
        }
    }
}

/// Two DRM footprints hold the same memory with the same clients (the busy
/// time moves on).
fn same_gpu(a: ClientTotals, b: ClientTotals) -> bool {
    (a.clients, a.total_bytes, a.resident_bytes) == (b.clients, b.total_bytes, b.resident_bytes)
}

/// Runs `lifecycle` (see [`Lifecycle`]) over the ring, filled with `case`'s
/// frames, the probe and the CPU references taken on `env` first.
#[allow(clippy::too_many_arguments)]
fn run_lifecycle(
    env: &Env,
    ring: &mut Ring,
    mappings: &[DeviceMapping],
    samples: &[Vec<u16>],
    case: &Case,
    config: &OutputBenchConfig,
    pdev: &str,
    probes: &mut Vec<Probe>,
    skipped: &mut Vec<String>,
) -> Result<Lifecycle> {
    let grid = mild_grid(case)?;
    let bytes = fill_ring(ring, case, samples)?;
    let prepared = prepare(&LIFECYCLE, env, case, HD, &grid, &bytes, probes, skipped)?
        .context("the lifecycle size is not timed")?;
    let period_ns = prepared
        .paced
        .context("the lifecycle stream is not paced")?;
    pin_current_thread(config.cpu).context("pinning the bench")?;
    let mut cycles = Vec::new();
    for cycle in 1..=LIFECYCLE_CYCLES {
        let (created, stream) = {
            let instance = VulkanInstance::new()?;
            let device = ComputeDevice::open(&instance, config.render_minor)?;
            let imports = ring.import(&device, mappings)?;
            let cycle_env = Env {
                device: &device,
                imports: &imports,
                shared: env.shared,
                seed_state: false,
                clock: env.clock,
            };
            let ledger = Ledger::open(&device, &config.drm_class_dir);
            let created = footprint(pdev);
            let stream = timed_stream(
                &LIFECYCLE,
                &cycle_env,
                &prepared,
                true,
                Cadence::Paced { period_ns },
                &ledger,
                None,
            )?;
            (created, stream)
        };
        // 30 frames are too few for the harness's wrap replay (it wraps at
        // recorded frame 150): every other condition must hold.
        let stream_pass = stream.error.is_none()
            && stream.checks.timestamps.monotonic()
            && stream
                .gates
                .iter()
                .filter(|g| g.name != MONOTONIC)
                .all(|g| g.pass);
        cycles.push(LifecycleCycle {
            cycle,
            created,
            stream: stream.name,
            stream_pass,
            error: stream.error,
            allocations_after_first_frame: stream.resources.allocations_after_first_frame,
            destroyed: footprint(pdev),
        });
    }
    let lifecycle = Lifecycle::judge(plan_name(&prepared.plan), cycles);
    eprintln!(
        "lifecycle {}: {} ({})",
        lifecycle.plan,
        if lifecycle.pass { "PASS" } else { "FAIL" },
        lifecycle.detail
    );
    Ok(lifecycle)
}

/// What the sections measured, for the gates.
struct Measured<'m> {
    results: &'m Results,
    streams: &'m [TimedStream],
    bands: Option<&'m BandSplit>,
    copy: Option<&'m CopyBandwidth>,
    zero_copy: &'m [ZeroCopyLane],
    costs: &'m [StageCost],
    lifecycle: Option<&'m Lifecycle>,
    code: &'m [CodeBudget],
    sense: &'m [SenseCheck],
    settings: Option<&'m SettingsBench>,
}

/// The bench's gates; each refuses an empty set.
fn gates(m: &Measured, sections: &[&str]) -> Vec<Gate> {
    let (results, streams) = (m.results, m.streams);
    let mut gates = Vec::new();
    let of = |section: &str| -> Vec<&FrameCheck> {
        results
            .checks
            .iter()
            .filter(|c| c.section == section)
            .collect()
    };
    let has = |section: &str| sections.contains(&section);
    let identities = |section: &str| -> Gate {
        let set: Vec<&IdentityCheck> = results
            .identities
            .iter()
            .filter(|i| i.section == section)
            .collect();
        let differing = set.iter().filter(|i| !i.identical).count();
        gate(
            &format!("{section}: byte-identical outputs"),
            !set.is_empty() && differing == 0,
            format!("{} pairs, {differing} differing", set.len()),
        )
    };
    if has("sizes") {
        gates.push(checks_gate(
            "P1 sizes (packed and containers)",
            &of("sizes"),
        ));
        gates.push(identities("sizes"));
    }
    if has("formats") {
        gates.push(checks_gate("P1 formats at 1080p V1", &of("formats")));
    }
    if has("generic") {
        gates.push(checks_gate(
            "P1 generic (RAW12, RAW8 4-cell, mono)",
            &of("generic"),
        ));
    }
    if has("temporal") {
        let set = of("temporal");
        gates.push(checks_gate("P1 temporal sequences (30 frames)", &set));
        gates.push(ages_gate("temporal: ages identical CPU vs GPU", &set));
    }
    for (section, name) in [
        ("corrupt", "P1 corrupt frames, state repeated"),
        (
            "corrupt-full",
            "P1 corrupt frames at full size (plane in the back state copy), state repeated",
        ),
    ] {
        if !has(section) {
            continue;
        }
        let set = of(section);
        let mut g = checks_gate(name, &set);
        let repeated = set
            .iter()
            .any(|c| c.gpu_outcome == "repeated" && c.reruns == 1);
        g.pass &= repeated;
        g.detail
            .push_str(&format!("; a repeated frame after a rerun: {repeated}"));
        gates.push(g);
    }
    if has("dispatch") {
        gates.push(checks_gate("P1 bands", &of("dispatch")));
        gates.push(identities("dispatch"));
    }
    if has("settings") {
        let set = of("settings");
        let (strengths, controls): (Vec<&FrameCheck>, Vec<&FrameCheck>) = set
            .iter()
            .copied()
            .partition(|c| c.stream.contains("/moving-edge/strength-"));
        gates.push(checks_gate(
            "P1 settings (vibrance, sharpness, denoise, strong even light, the temporal switch)",
            &controls,
        ));
        gates.push(checks_gate(
            "P1 settings: temporal strengths 0.25, 0.625 and 2 (moving edge)",
            &strengths,
        ));
        // While temporal is off every age is 0 on both sides; the other
        // frames' ages carry S5's CPU and GPU differences, as in the
        // temporal section's gate.
        let (off, on): (Vec<&FrameCheck>, Vec<&FrameCheck>) = set.iter().copied().partition(|c| {
            c.stream.contains("/moving-edge/temporal-off-")
                && SETTINGS_OFF.contains(&u64::from(c.frame))
        });
        gates.push(ages_gate(
            "settings: ages identical CPU vs GPU while temporal is off",
            &off,
        ));
        gates.push(ages_gate(
            "settings: ages identical CPU vs GPU under the temporal strengths and around the switch",
            &on,
        ));
        let effects = m.settings.map_or(&[][..], |s| &s.effects[..]);
        gates.push(gate(
            "settings: effects on the synthetic charts",
            !effects.is_empty() && effects.iter().all(|e| e.pass),
            effects
                .iter()
                .map(|e| format!("{} {}", e.setting, if e.pass { "ok" } else { "FAIL" }))
                .collect::<Vec<_>>()
                .join(", "),
        ));
    }
    if let Some(scope) = timing_scope(sections).filter(|s| s.resources) {
        for stream in streams {
            let failing: Vec<&str> = stream
                .resource_gates
                .iter()
                .filter(|g| !g.pass)
                .map(|g| g.gate)
                .collect();
            gates.push(gate(
                &format!("resource {}: every frame equal, G1-G6", stream.name),
                stream.pass && !stream.resource_gates.is_empty() && failing.is_empty(),
                format!("failing: {failing:?}, error {:?}", stream.error),
            ));
        }
        gates.push(gate(
            "resource: one stream a size",
            streams.len() == scope.sizes.len(),
            format!("{} streams, {} sizes", streams.len(), scope.sizes.len()),
        ));
    }
    if has("lifecycle") {
        gates.push(m.lifecycle.map_or_else(
            || gate("lifecycle: back to cycle 1", false, "not run".to_owned()),
            |l| gate("lifecycle: back to cycle 1", l.pass, l.detail.clone()),
        ));
    }
    if let Some(scope) = timing_scope(sections).filter(|s| !s.resources && s.duty.is_none()) {
        let failing: Vec<&str> = streams
            .iter()
            .filter(|s| !s.pass)
            .map(|s| s.name.as_str())
            .collect();
        gates.push(gate(
            "timed streams: every frame equal, harness conditions",
            !streams.is_empty() && failing.is_empty(),
            format!("{} streams, failing: {failing:?}", streams.len()),
        ));
        let full = FULL.name();
        let hd = HD.name();
        let vga = VGA.name();
        let rows = [
            ("P5: full-size p95 ≤ 17.5 ms", &full, true, P5_P95_US),
            (
                "P16: stats + NV12 p95 ≤ 1650 µs at 1080p",
                &hd,
                true,
                P16_P95_1080P_US,
            ),
            (
                "P16: stats + NV12 p95 ≤ 4800 µs at full size",
                &full,
                true,
                P16_P95_FULL_US,
            ),
            (
                "P16 core: median ≤ 1.0 ms at 640x480 (packed)",
                &vga,
                false,
                P16_MEDIAN_VGA_US,
            ),
            (
                "P16 core: median ≤ 1.35 ms at 1080p (packed)",
                &hd,
                false,
                P16_MEDIAN_1080P_US,
            ),
            (
                "P16 core: median ≤ 4.4 ms at full size (packed)",
                &full,
                false,
                P16_MEDIAN_FULL_US,
            ),
            (
                "cost budget: all stages median ≤ 1.3 ms at 640x480",
                &vga,
                false,
                1300.0,
            ),
            (
                "cost budget: all stages p95 ≤ 3 ms at 640x480",
                &vga,
                true,
                3000.0,
            ),
            (
                "cost budget: all stages median ≤ 2.2 ms at 1080p V1",
                &hd,
                false,
                2200.0,
            ),
            (
                "cost budget: all stages p95 ≤ 5 ms at 1080p V1",
                &hd,
                true,
                5000.0,
            ),
            (
                "cost budget: all stages median ≤ 7.2 ms at full size",
                &full,
                false,
                7200.0,
            ),
        ];
        for &(name, plan, p95, limit) in &rows {
            if scope.sizes.iter().any(|s| s.name() == *plan) {
                gates.push(timing_gate(streams, name, plan, p95, limit));
            }
        }
        let submit: Vec<(&str, f64)> = streams
            .iter()
            .filter_map(|s| {
                s.timings
                    .submit_path_us
                    .as_ref()
                    .map(|q| (s.name.as_str(), q.p95))
            })
            .collect();
        let worst = submit.iter().copied().max_by(|a, b| a.1.total_cmp(&b.1));
        gates.push(gate(
            "P16: submit-path CPU p95 ≤ 300 µs (every stream)",
            !submit.is_empty()
                && submit.len() == streams.len()
                && submit.iter().all(|s| s.1 <= P16_SUBMIT_P95_US),
            match worst {
                Some((name, v)) => {
                    format!("{} streams; worst p95 {v:.1} µs ({name})", submit.len())
                }
                None => "no submit-path time".to_owned(),
            },
        ));
        let with = primary_stream(streams, &hd, true);
        let without = primary_stream(streams, &hd, false);
        let q = |s: Option<&TimedStream>| s.and_then(|s| s.timings.gpu_us.clone());
        // Every frame (warm-up included) equal means every recorded slot is.
        let slots = with.map_or(0, |s| {
            if s.checks.frames_equal == s.checks.frames_run {
                s.checks.recorded_frames
            } else {
                0
            }
        });
        // P10 needs the stream without statistics.
        if scope.nostats {
            gates.push(match (q(with), q(without)) {
                (Some(a), Some(b)) => gate(
                    "P10: statistics add ≤ 150 µs p95 at 1080p, one slot equal for each of 300 frames",
                    a.p95 - b.p95 <= P10_STATS_P95_US && slots >= RECORDED_FRAMES,
                    format!(
                        "p95 {:.0} − {:.0} = {:.0} µs, medians {:.0} − {:.0} = {:.0} µs [deduced: differences of two streams]; {slots} recorded frames with every slot word equal",
                        a.p95, b.p95, a.p95 - b.p95, a.p50, b.p50, a.p50 - b.p50
                    ),
                ),
                _ => gate(
                    "P10: statistics add ≤ 150 µs p95 at 1080p, one slot equal for each of 300 frames",
                    false,
                    "the 1080p stream with or without statistics has no GPU time".to_owned(),
                ),
            });
        }
        for cost in m.costs.iter().filter(|c| c.stage == "statistics") {
            gates.push(gate(
                &format!(
                    "statistics ≤ 150 µs p95 at {} [{}] ({})",
                    cost.plan, cost.case, cost.source
                ),
                cost.p95_us.is_some_and(|v| v <= P10_STATS_P95_US),
                match (cost.p95_us, cost.median_us) {
                    (Some(p95), Some(median)) => format!(
                        "p95 {p95:.0} µs, median {median:.0} µs [deduced: differences of two \
                         streams]"
                    ),
                    _ => "a stream has no GPU time".to_owned(),
                },
            ));
        }
    }
    if has("bands") {
        let rows = m.bands.map_or(0, |b| b.rows.len());
        gates.push(gate(
            "band split at full size measured",
            rows >= 2,
            match m.bands {
                Some(b) => format!(
                    "{rows} band counts ({:?}); per extra band {:?} µs; raw load ×{:.2}",
                    b.rows
                        .iter()
                        .map(|r| (r.bands, r.median_us.round()))
                        .collect::<Vec<_>>(),
                    b.per_band_us.map(f64::round),
                    b.raw_load_factor
                ),
                None => "not run".to_owned(),
            },
        ));
    }
    if has("sense") {
        // The sense front's streams; those on the passes are a diagnostic,
        // reported per stream, not gated.
        let sense: Vec<&SenseCheck> = m.sense.iter().filter(|c| c.front == "sense").collect();
        let records: u64 = sense.iter().map(|c| c.records).sum();
        let differing: u64 = sense.iter().map(|c| c.differing).sum();
        let detections: u64 = sense.iter().map(|c| c.detections).sum();
        let lists: u32 = sense.iter().map(|c| c.defect_frames_differing).sum();
        let stats: u32 = sense.iter().map(|c| c.stats_frames_differing).sum();
        gates.push(gate(
            "sense: S5 records, defect lists and statistics bit-identical to the CPU reference",
            records > 0 && differing == 0 && lists == 0 && stats == 0,
            format!(
                "{records} records over {} sense streams, {differing} differing; \
                 {detections} detections, {lists} frames with other defect lists; \
                 {stats} frames with other statistics; {} streams on the passes \
                 reported apart",
                sense.len(),
                m.sense.len() - sense.len()
            ),
        ));
    }
    if has("code") {
        let failing: Vec<&str> = m
            .code
            .iter()
            .filter(|c| !c.pass)
            .map(|c| c.kernel.as_str())
            .collect();
        gates.push(gate(
            "code budget: every shipped pipeline without spill, at most 6000 instructions",
            !m.code.is_empty() && failing.is_empty(),
            format!(
                "{} pipelines, {} over budget: {}",
                m.code.len(),
                failing.len(),
                failing.join(", ")
            ),
        ));
    }
    if has("copy") {
        gates.push(gate(
            "P15: the copy kernel's GB/s measured on this GPU",
            m.copy.is_some_and(|c| {
                c.gpu_us.len() == PROFILE_FRAMES as usize && c.median_gb_per_s > 0.0
            }),
            m.copy.map_or("not run".to_owned(), |c| {
                format!(
                    "{:.1} GB/s median, {:.1} best, {} MiB read and written",
                    c.median_gb_per_s,
                    c.best_gb_per_s,
                    c.bytes >> 20
                )
            }),
        ));
    }
    if has("zero-copy") {
        let lanes = m.zero_copy;
        let pass = lanes.len() == 2
            && lanes.iter().all(|l| {
                l.imports == RING_SLOTS as u64
                    && l.frame_copies == 0
                    && l.frame_copy_bytes == 0
                    && l.allocations_during_frames == 0
                    && l.frames_equal_cpu == l.frames
                    && l.outputs_equal_first_lane.is_none_or(|n| n == l.frames)
            });
        gates.push(gate(
            "P6 input half: udmabuf and host-pointer input, 0 frame copies, slots equal the CPU, outputs identical",
            pass,
            lanes
                .iter()
                .map(|l| {
                    format!(
                        "{}: {} imports, {} copies, {} allocations during frames, {}/{} equal the CPU, outputs equal: {:?}",
                        l.lane, l.imports, l.frame_copies, l.allocations_during_frames, l.frames_equal_cpu, l.frames, l.outputs_equal_first_lane
                    )
                })
                .collect::<Vec<_>>()
                .join("; "),
        ));
    }
    gates
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct OutputBenchReport {
    pub pass: bool,
    /// Only some sections ran: the run never passes.
    pub partial: bool,
    pub sections: Vec<&'static str>,
    /// The checked frames started from the CPU's temporal state
    /// ([`OutputBenchConfig::p1_seed_state`]): the run never passes.
    pub p1_seed_state: bool,
    /// P5's stop rule: the full-size p95 above 35.0 ms.
    pub p5_stop: Option<bool>,
    pub gates: Vec<Gate>,
    pub device: DeviceFacts,
    pub plans: Vec<PlanFacts>,
    pub checks: Vec<FrameCheck>,
    pub identities: Vec<IdentityCheck>,
    pub probes: Vec<Probe>,
    pub profile: Vec<ProfileRow>,
    pub streams: Vec<TimedStream>,
    /// Sizes not timed or not paced, and why.
    pub timing_skipped: Vec<String>,
    pub stage_costs: Vec<StageCost>,
    pub band_split: Option<BandSplit>,
    pub copy: Option<CopyBandwidth>,
    pub kernel_bytes: Vec<KernelBytes>,
    pub code: Vec<CodeBudget>,
    /// `sense`'s streams.
    pub sense: Vec<SenseCheck>,
    /// `settings`' effects and costs.
    pub settings: Option<SettingsBench>,
    pub zero_copy: Vec<ZeroCopyLane>,
    pub lifecycle: Option<Lifecycle>,
    pub warm_up_frames: u64,
    pub recorded_frames: u64,
    pub pinned_cpu: usize,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub ledger: LedgerSnapshot,
}

impl OutputBenchReport {
    /// Every timed frame as tab-separated rows under a header line.
    pub fn frames_tsv(&self) -> String {
        let mut text = String::from(FRAME_COLUMNS);
        text.push('\n');
        for stream in &self.streams {
            for frame in &stream.frames {
                text.push_str(&frame_row(&stream.name, frame, stream.period_ns));
                text.push('\n');
            }
        }
        text
    }
}

/// The sections to run, in [`SECTIONS`] order; unknown names refused.
fn chosen_sections(asked: Option<&[String]>) -> Result<Vec<&'static str>> {
    let Some(asked) = asked else {
        return Ok(SECTIONS.to_vec());
    };
    let known = || SECTIONS.into_iter().chain(EXTRA_SECTIONS);
    for name in asked {
        ensure!(
            known().any(|s| s == name),
            "unknown section {name}: the sections are {}, and on request {}",
            SECTIONS.join(", "),
            EXTRA_SECTIONS.join(", ")
        );
    }
    let chosen: Vec<&'static str> = known().filter(|s| asked.iter().any(|a| a == s)).collect();
    ensure!(!chosen.is_empty(), "no section asked");
    let timed = SCOPES
        .iter()
        .filter(|s| chosen.contains(&s.section))
        .count();
    ensure!(
        timed <= 1,
        "one timing section a run (timing, quick, resource or control)"
    );
    Ok(chosen)
}

/// The tables every run shares, and the texture generator its frames
/// come from (its defects make the static map, each `map_density` times:
/// again every 778 columns along its row, inside the active area).
fn shared_tables(map_density: u32) -> Result<(Shared, Generator)> {
    let sensor = SensorDesc::ov08x40();
    let noise = *NoiseModel::ov08x40().at(SENSOR_GAIN);
    let thresholds = DefectThresholds::new(
        &noise,
        DefectThresholds::DEFAULT_K,
        DefectThresholds::DEFAULT_T0_DN,
    )?;
    let generator = texture(&sensor)?;
    let mut defects: Vec<(u32, u32)> = generator
        .defects()
        .context("the texture has no defects")?
        .positions()
        .into_iter()
        .flat_map(|(x, y)| {
            let again = move |k| (ACTIVE.x + (x + 778 * k - ACTIVE.x) % ACTIVE.width, y);
            std::iter::once((x, y)).chain((1..map_density).map(again))
        })
        .collect();
    defects.sort_unstable();
    let (map, _) = static_map(&defects)?;
    let shared = Shared {
        noise,
        thresholds,
        bins: HistogramBins::default(),
        map,
        threads: std::thread::available_parallelism().context("counting CPUs")?,
        sensor,
    };
    Ok((shared, generator))
}

/// Frames P8 compares across loader settings, per size: 640x480 and 1080p
/// V1 from RAW10 packed at 4820, the default stream (NV12, temporal and
/// spatial filtering on).
const P8_FRAMES: [(OutputSize, u64); 2] = [(VGA, 2), (HD, 4)];

/// P8's ISP frames on `device` (whichever the adapter rule chose): the
/// texture frames of [`P8_FRAMES`] through S1-S8 with statistics, one tile
/// row per band in parts, from a host-pointer ring; each output with its
/// name (`<plan>-f<i>`).
pub(crate) fn p8_frames(
    device: &ComputeDevice<'_>,
    udmabuf: &UdmabufDevice,
) -> Result<Vec<(String, Vec<u8>)>> {
    let (shared, generator) = shared_tables(1)?;
    let cases = cases()?;
    let packed = case_named(&cases, PRIMARY_CASE)?;
    let (mut ring, mappings) =
        Ring::new(udmabuf, InputLane::HostPointer, packed.layout.frame_bytes())?;
    let imports = ring.import(device, &mappings)?;
    let env = Env {
        device,
        imports: &imports,
        shared: &shared,
        seed_state: false,
        clock: None,
    };
    let grid = mild_grid(packed)?;
    let mut outputs = Vec::new();
    for (size, frames) in P8_FRAMES {
        let plan = plan_of(&packed.layout, (size.width, size.height), size.variant)?;
        let tables = StreamTables::new(&packed.layout, &plan, nv12())?;
        let mut pass = timed_pass(&env, packed, &plan, &tables, true, None, &grid)?;
        for index in 0..frames {
            let slot = index as usize % RING_SLOTS;
            ring.write(slot, &pack_frame(packed, &generator.frame(index)?.samples)?)?;
            pass.prepare(
                slot,
                &grid,
                &shared.noise,
                &check_params(u32::try_from(index)?),
                Some(false),
            )?;
            submit_in_parts(&mut pass, slot)?;
            pass.finish(slot, false)?;
            let mut out = vec![0u8; usize::try_from(pass.output_layout().size())?];
            pass.read_output(slot, &mut out)?;
            outputs.push((format!("{}-f{index}", size.name()), out));
        }
    }
    Ok(outputs)
}

/// What `isp-render` asks of the full pipeline (S1-S8, `crate::isp_render`).
pub(crate) struct FullRender<'a> {
    /// The input case: `raw10-packed-4820` or `raw10-unpacked-7744`.
    pub case: &'a str,
    pub size: OutputSize,
    /// The frames in the case's layout, in order; the output is the last's.
    pub frames: &'a [Vec<u8>],
    /// Every frame's white balance, gains and CCM (index and time are set
    /// per frame, as the bench's check frames).
    pub params: FrameParams,
    /// The stream's 3A tone before its transfer (`None`: the identity),
    /// on the pass and the CPU lane alike.
    pub tone: Option<Vec<f32>>,
    /// The sensor tables.
    pub tables: FullTables<'a>,
    pub gain: f32,
    /// Timing runs of the last frame after the burst.
    pub repeat: u32,
    /// Each frame of the burst also through the CPU lane, judged with P1.
    pub check: bool,
    /// The quad gain correction ([`crate::isp_quad`]).
    pub pattern: PatternMode,
    /// `--daemon-path`: the plan, the stream's configuration, the noise and
    /// the defect thresholds the daemon's route gives, in place of the
    /// bench's (no reference check runs then).
    pub daemon: Option<DaemonFull<'a>>,
}

/// What the daemon's route gives the full pipeline (`isp-render
/// --daemon-path`, [`hyprnux_camera_stack_route::Route`]).
pub(crate) struct DaemonFull<'a> {
    /// The route's plan: its reduction mode and read window, not the
    /// floor's crop.
    pub plan: &'a Plan,
    /// The route's stream configuration (format, period, temporal); the
    /// render's tone goes over it.
    pub config: &'a StreamConfig,
    /// The noise model at the sensor file's noise point.
    pub noise: &'a FrameNoise,
    /// The dynamic defect test's thresholds, at the model's highest gain.
    pub thresholds: &'a DefectThresholds,
}

/// The full pipeline's sensor tables in `isp-render`.
#[derive(Debug, Clone, Copy)]
pub(crate) enum FullTables<'a> {
    /// The bench's (the texture's static map at density 1, the mild grid,
    /// the noise at the bench gain): the frames P8 renders.
    P8,
    /// `map` as the static map, a unity grid and the noise model at the
    /// render's gain: what the light path reads too.
    Given { map: &'a DefectMap },
}

/// What the full pipeline gave.
pub(crate) struct FullRendered {
    pub plan: String,
    /// The plan's sampling origin (where output pixel 0's footprint
    /// starts, sensor pixels) and step, and its distance from the exact
    /// centre per axis in output pixels (P9).
    pub sampling_origin: (f64, f64),
    pub step: f64,
    pub centre_error: (f64, f64),
    pub layout: OutputLayout,
    /// The last frame's output buffer (the layout's size).
    pub output: Vec<u8>,
    /// Each burst frame's output digest ([`output_digest`]).
    pub digests: Vec<String>,
    /// Each burst frame against the CPU lane (`check`).
    pub comparisons: Vec<OutputComparison>,
    /// The burst frames' GPU ns, then the timing runs'.
    pub burst_ns: Vec<f64>,
    pub repeat_ns: Vec<f64>,
    /// The GT clock read after each timing run, MHz.
    pub clock_mhz: Vec<u32>,
    /// The correction the last frame ran with.
    pub pattern: PatternFacts,
}

/// One frame already prepared-for on `slot`: submitted in parts, finished
/// (run again once when S6 asks); its GPU ns.
fn render_frame(pass: &mut IspPass, slot: usize) -> Result<f64> {
    let mut ns = 0.0;
    for rerun in 0..2 {
        ns += submit_in_parts(pass, slot)?;
        match pass.finish(slot, false)? {
            Finish::Done(_) => return Ok(ns),
            Finish::Rerun if rerun == 0 => {}
            Finish::Rerun => break,
        }
    }
    bail!("a second rerun")
}

/// `isp-render`'s full pipeline: `job.frames` through S1-S8 from a
/// host-pointer ring (the bench's lane), one tile row per band in parts,
/// then the last frame `job.repeat` times for its GPU time.
pub(crate) fn render_full(
    device: &ComputeDevice<'_>,
    udmabuf: &UdmabufDevice,
    clock: Option<&hyprnux_camera_stack_gpu::ActualFrequency>,
    job: &FullRender,
) -> Result<FullRendered> {
    ensure!(
        job.daemon.is_none() || (!job.check && matches!(job.tables, FullTables::Given { .. })),
        "the daemon's route runs no reference check and no bench tables"
    );
    let all = cases()?;
    let case = case_named(&all, job.case)?;
    let (shared, grid) = if let FullTables::Given { map } = job.tables {
        // The daemon's noise model sits at the sensor file's noise point.
        let noise = match &job.daemon {
            Some(daemon) => daemon.noise.at_total(job.gain),
            None => NoiseModel::ov08x40().for_gain(job.gain),
        };
        let thresholds = match &job.daemon {
            Some(daemon) => daemon.thresholds.clone(),
            None => DefectThresholds::new(
                &noise,
                DefectThresholds::DEFAULT_K,
                DefectThresholds::DEFAULT_T0_DN,
            )?,
        };
        let shared = Shared {
            sensor: SensorDesc::ov08x40(),
            noise,
            thresholds,
            bins: HistogramBins::default(),
            map: map.clone(),
            threads: std::thread::available_parallelism().context("counting CPUs")?,
        };
        let grid = GainGrid::identity(1, case.layout.width(), case.layout.height())?;
        (shared, grid)
    } else {
        (shared_tables(1)?.0, mild_grid(case)?)
    };
    let frame_bytes = usize::try_from(case.layout.frame_bytes())?;
    ensure!(
        !job.frames.is_empty() && job.frames.iter().all(|f| f.len() == frame_bytes),
        "the full pipeline needs frames of {frame_bytes} bytes ({})",
        case.name
    );
    let (mut ring, mappings) =
        Ring::new(udmabuf, InputLane::HostPointer, case.layout.frame_bytes())?;
    let imports = ring.import(device, &mappings)?;
    let env = Env {
        device,
        imports: &imports,
        shared: &shared,
        seed_state: false,
        clock: None,
    };
    let size = job.size;
    // With the correction, the service's plan (the quad field's phase sums);
    // off, the plan before it.
    let stream = job.pattern != PatternMode::Off;
    // The daemon's route plans it itself (the planner's reduction mode, the
    // read window the front takes).
    let plan = match &job.daemon {
        Some(daemon) => daemon.plan.clone(),
        None if stream => stream_plan_size(&case.layout, size)?,
        None => plan_size(&case.layout, size)?,
    };
    let params = |index: usize| -> Result<FrameParams> {
        let index = u32::try_from(index)?;
        Ok(FrameParams {
            frame_index: index,
            timestamp_ns: 1_000_000_000 + u64::from(index) * PERIOD_NS,
            ..job.params
        })
    };
    let mut digests = Vec::new();
    let mut comparisons = Vec::new();
    let mut burst_ns = Vec::new();
    // With the check, the bench's pair (the pass on the CPU lane's tables);
    // without, the pass P8 times.
    let mut pair = None;
    let mut timed = None;
    let base = match &job.daemon {
        Some(daemon) => daemon.config.clone(),
        None => nv12(),
    };
    let config = StreamConfig {
        tone: job.tone.clone(),
        ..base
    };
    if job.check {
        let mut results = Results::default();
        pair = Some(Pair::new(
            &env,
            &mut results,
            &grid,
            &Spec {
                stream,
                ..spec(case, size, config)
            },
        )?);
    } else {
        let tables = StreamTables::new(&case.layout, &plan, config)?;
        timed = Some(timed_pass(&env, case, &plan, &tables, true, None, &grid)?);
    }
    let (layout, front) = match (&pair, &timed) {
        (Some(p), _) => (p.gpu.output_layout().clone(), p.gpu.front()),
        (_, Some(t)) => (t.output_layout().clone(), t.front()),
        _ => bail!("no pass"),
    };
    // The grid each frame runs with: the field of the frames before it.
    let mut field = FullField::new(
        job.pattern,
        &case.layout,
        &plan,
        &grid,
        front == Front::Passes,
    )?;
    let mut output = vec![0u8; usize::try_from(layout.size())?];
    let count = job.frames.len();
    for (index, bytes) in job.frames.iter().enumerate() {
        let slot = index % RING_SLOTS;
        ring.write(slot, bytes)?;
        let frame = params(index)?;
        let stats = if let Some(pair) = pair.as_mut() {
            pair.gpu.write_grid(slot, field.grid())?;
            let run = pair.run(&shared, slot, bytes, &frame, field.grid())?;
            digests.push(run.output_digest);
            comparisons.push(run.output);
            burst_ns.push(run.gpu_ns.unwrap_or(0.0));
            output.copy_from_slice(&pair.gpu_out);
            pair.gpu.read_stats(slot)?
        } else if let Some(pass) = timed.as_mut() {
            pass.write_grid(slot, field.grid())?;
            pass.prepare(slot, field.grid(), &shared.noise, &frame, Some(false))?;
            burst_ns.push(render_frame(pass, slot)?);
            pass.read_output(slot, &mut output)?;
            digests.push(output_digest(&layout, &output)?);
            pass.read_stats(slot)?
        } else {
            None
        };
        // The last frame's statistics move nothing: the timing runs repeat
        // it with its own grid.
        if index + 1 < count {
            field.update(stats.as_ref())?;
        }
    }
    // The timing runs: the last frame in every slot, frames numbered on.
    if let Some(last) = job.frames.last() {
        for slot in 0..RING_SLOTS {
            ring.write(slot, last)?;
        }
    }
    let pass = match (pair.as_mut(), timed.as_mut()) {
        (Some(p), _) => &mut p.gpu,
        (_, Some(t)) => t,
        _ => bail!("no pass"),
    };
    let mut repeat_ns = Vec::new();
    let mut clock_mhz = Vec::new();
    for run in 0..job.repeat as usize {
        let index = job.frames.len() + run;
        let slot = index % RING_SLOTS;
        pass.write_grid(slot, field.grid())?;
        pass.prepare(
            slot,
            field.grid(),
            &shared.noise,
            &params(index)?,
            Some(false),
        )?;
        repeat_ns.push(render_frame(pass, slot)?);
        if let Some(mhz) = clock.and_then(|c| c.read_mhz()) {
            clock_mhz.push(mhz);
        }
    }
    Ok(FullRendered {
        plan: plan_name(&plan),
        sampling_origin: (
            plan.sampling_origin.0.to_f64(),
            plan.sampling_origin.1.to_f64(),
        ),
        step: plan.step.to_f64(),
        centre_error: (plan.centre_error.0.to_f64(), plan.centre_error.1.to_f64()),
        layout,
        output,
        digests,
        comparisons,
        burst_ns,
        repeat_ns,
        clock_mhz,
        pattern: field.facts(),
    })
}

/// Runs the bench (see the module documentation).
pub fn run_isp_output(config: &OutputBenchConfig) -> Result<OutputBenchReport> {
    let sections = chosen_sections(config.sections.as_deref())?;
    let has = |section: &str| sections.contains(&section);
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let udmabuf = UdmabufDevice::open(&config.udmabuf_device)
        .with_context(|| format!("opening {}", config.udmabuf_device.display()))?;
    let (shared, generator) = shared_tables(config.map_density)?;
    let cases = cases()?;
    let packed = case_named(&cases, "raw10-packed-4820")?;
    let containers = case_named(&cases, "raw10-unpacked-7744")?;
    let check_samples = (0..u64::from(CHECK_FRAMES))
        .map(|i| Ok(generator.frame(i)?.samples))
        .collect::<Result<Vec<_>>>()?;
    // The resource sections run the packed case only: the ring holds its
    // frames, not the containers'.
    let frame_bytes = if sections
        .iter()
        .all(|s| ["resource", "control", "lifecycle", "code"].contains(s))
    {
        packed.layout.frame_bytes()
    } else {
        cases
            .iter()
            .map(|case| case.layout.frame_bytes())
            .max()
            .context("no case")?
    };
    let (mut ring, mappings) = Ring::new(&udmabuf, InputLane::HostPointer, frame_bytes)?;
    let instance = VulkanInstance::new()?;
    let device = ComputeDevice::open(&instance, config.render_minor)?;
    let imports = ring.import(&device, &mappings)?;
    let ledger = Ledger::open(&device, &config.drm_class_dir);
    let clock = ClockSampling {
        executable: config.executable.clone(),
        render_minor: config.render_minor,
        bench_cpu: config.cpu,
    };
    let env = Env {
        device: &device,
        imports: &imports,
        shared: &shared,
        seed_state: config.p1_seed_state,
        clock: Some(&clock),
    };
    let mut results = Results::default();
    if has("sizes") {
        run_sizes(
            &env,
            &mut ring,
            &mut results,
            &check_samples,
            packed,
            containers,
        )?;
    }
    if has("formats") {
        run_formats(&env, &mut ring, &mut results, &check_samples, packed)?;
    }
    if has("generic") {
        run_generic(&env, &mut ring, &mut results, &check_samples, &cases)?;
    }
    if has("temporal") {
        run_temporal(&env, &mut ring, &mut results, packed)?;
    }
    if has("corrupt") {
        run_corrupt(&env, &mut ring, &mut results, containers, VGA, "corrupt")?;
    }
    if has("corrupt-full") {
        run_corrupt(
            &env,
            &mut ring,
            &mut results,
            containers,
            FULL,
            "corrupt-full",
        )?;
    }
    if has("dispatch") {
        run_dispatch(&env, &mut ring, &mut results, &check_samples, packed)?;
    }
    let mut probes = Vec::new();
    let settings = if has("settings") {
        let samples = (0..RING_SLOTS as u64)
            .map(|i| Ok(generator.frame(i)?.samples))
            .collect::<Result<Vec<_>>>()?;
        Some(run_settings(
            &env,
            &mut ring,
            &mut results,
            &check_samples,
            &samples,
            packed,
            &mut probes,
        )?)
    } else {
        None
    };
    drop(check_samples);
    let sense = if has("sense") {
        let samples = (0..SENSE_FRAMES)
            .map(|i| Ok(generator.frame(i)?.samples))
            .collect::<Result<Vec<_>>>()?;
        run_sense(&env, &mut ring, &cases, &samples)?
    } else {
        Vec::new()
    };
    let mut profile = Vec::new();
    let samples = if [
        "profile",
        "timing",
        "quick",
        "probe",
        "resource",
        "control",
        "lifecycle",
        "bands",
        "zero-copy",
    ]
    .iter()
    .any(|s| has(s))
    {
        (0..RING_SLOTS as u64)
            .map(|i| Ok(generator.frame(i)?.samples))
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    if has("profile") {
        run_profile(&env, &mut ring, &samples, packed, &mut probes, &mut profile)?;
    }
    let mut timing_skipped = Vec::new();
    let scope = timing_scope(&sections);
    let streams = if let Some(scope) = scope {
        let packed_only = scope.resources || scope.duty.is_some() || scope.section == "probe";
        let timed_cases: &[&Case] = if packed_only {
            &[packed]
        } else {
            &[packed, containers]
        };
        run_timing(
            scope,
            &env,
            &mut ring,
            &samples,
            timed_cases,
            config.cpu,
            &ledger,
            &mut probes,
            &mut timing_skipped,
        )?
    } else {
        Vec::new()
    };
    let lifecycle = if has("lifecycle") {
        Some(run_lifecycle(
            &env,
            &mut ring,
            &mappings,
            &samples,
            packed,
            config,
            ledger.pdev(),
            &mut probes,
            &mut timing_skipped,
        )?)
    } else {
        None
    };
    let band_split = if has("bands") {
        Some(run_bands(&env, &mut ring, &samples, packed, &mut probes)?)
    } else {
        None
    };
    let copy = if has("copy") {
        Some(run_copy(&env)?)
    } else {
        None
    };
    let kernel_bytes = copy
        .as_ref()
        .map(|c| kernel_bytes(&streams, c))
        .unwrap_or_default();
    let code = if has("code") {
        run_code(&env)?
    } else {
        Vec::new()
    };
    let zero_copy = if has("zero-copy") {
        run_zero_copy(&env, &udmabuf, &samples, packed)?
    } else {
        Vec::new()
    };
    let stage_costs = stage_costs(&streams);
    let gates = gates(
        &Measured {
            results: &results,
            streams: &streams,
            bands: band_split.as_ref(),
            copy: copy.as_ref(),
            zero_copy: &zero_copy,
            costs: &stage_costs,
            lifecycle: lifecycle.as_ref(),
            code: &code,
            sense: &sense,
            settings: settings.as_ref(),
        },
        &sections,
    );
    let partial = sections.len() < SECTIONS.len();
    let p5_stop = primary_stream(&streams, &FULL.name(), true)
        .and_then(|s| s.timings.gpu_us.as_ref())
        .map(|p| p.p95 > P5_STOP_US);
    Ok(OutputBenchReport {
        pass: !partial
            && !config.p1_seed_state
            && !gates.is_empty()
            && gates.iter().all(|g| g.pass),
        partial,
        sections,
        p1_seed_state: config.p1_seed_state,
        p5_stop,
        gates,
        device: device.facts().clone(),
        plans: results.plans,
        checks: results.checks,
        identities: results.identities,
        probes,
        profile,
        streams,
        timing_skipped,
        stage_costs,
        band_split,
        copy,
        kernel_bytes,
        code,
        sense,
        settings,
        zero_copy,
        lifecycle,
        warm_up_frames: scope.map_or(WARM_UP_FRAMES, |s| s.warm_up),
        recorded_frames: scope.map_or(RECORDED_FRAMES, |s| s.recorded),
        pinned_cpu: config.cpu,
        context_before,
        context_after: run_context(&config.drm_class_dir, config.render_minor),
        ledger: device.ledger(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{ClockRead, SamplerCost};

    #[test]
    fn the_sections_parse_in_order_and_refuse_unknown_names() {
        assert_eq!(chosen_sections(None).unwrap(), SECTIONS.to_vec());
        let asked = vec!["timing".to_owned(), "sizes".to_owned()];
        assert_eq!(
            chosen_sections(Some(&asked)).unwrap(),
            vec!["sizes", "timing"]
        );
        assert!(chosen_sections(Some(&["p7".to_owned()])).is_err());
        assert!(chosen_sections(Some(&[])).is_err());
        let quick = vec!["quick".to_owned(), "sizes".to_owned()];
        assert_eq!(
            chosen_sections(Some(&quick)).unwrap(),
            vec!["sizes", "quick"]
        );
        let two = vec!["timing".to_owned(), "quick".to_owned()];
        assert!(chosen_sections(Some(&two)).is_err());
        assert!(chosen_sections(Some(&["ab".to_owned()])).is_err());
        assert_eq!(timing_scope(&["sizes"]).map(|s| s.section), None);
        assert_eq!(timing_scope(&["quick"]).map(|s| s.recorded), Some(60));
        let resource = timing_scope(&["resource"]).expect("resource is a timing section");
        assert!(resource.resources && resource.paced && !resource.back_to_back);
        assert_eq!(
            (resource.warm_up, resource.recorded, resource.period_ns),
            (150, 1800, Some(PACED_30FPS_NS))
        );
        assert_eq!(resource.sizes, RESOURCE_SIZES);
        assert!(RESOURCE_LIMITS
            .iter()
            .zip(RESOURCE_SIZES)
            .all(|(limits, size)| limits.size == size));
        let both = vec!["lifecycle".to_owned(), "resource".to_owned()];
        assert_eq!(
            chosen_sections(Some(&both)).unwrap(),
            vec!["resource", "lifecycle"]
        );
        assert_eq!(timing_scope(&["lifecycle"]).map(|s| s.section), None);
        let control = timing_scope(&["control"]).expect("control is a timing section");
        assert!(control.paced && !control.resources && !control.back_to_back);
        let duty = control.duty.as_ref().expect("control has work levels");
        assert!(duty.parts.iter().all(|&p| p >= 1 && p <= duty.bands));
        assert_eq!(duty.parts.last(), Some(&duty.bands));
        assert_eq!(control.sizes, [OutputSize::new(1280, 720), FULL]);
        // Each tail cut is its own pair of S6 and tail kernels, none the
        // whole tail's, and each one is built.
        let pair = |config: &StreamConfig| (kernels::s6_spec(config), kernels::tail_spec(config));
        let whole = pair(&nv12());
        let cuts: Vec<(spec::Temporal, spec::Tail)> =
            duty.tails.iter().map(|cut| pair(&cut.config())).collect();
        assert_eq!(cuts.len(), 5);
        assert!(cuts.iter().all(|cut| *cut != whole));
        assert!(cuts
            .iter()
            .enumerate()
            .all(|(i, cut)| !cuts[..i].contains(cut)));
        assert_eq!(cuts[0].0, spec::Temporal::Off);
        assert!(!cuts[4].1.spatial_luma && !cuts[4].1.spatial_chroma);
    }

    #[test]
    fn a_lifecycle_passes_only_back_to_its_first_cycle() {
        let point = |fds, rss, total| Footprint {
            fds,
            vm_rss_kib: rss,
            rss_anon_kib: rss,
            gpu: ClientTotals {
                clients: 1,
                render_ns: Some(fds as u64),
                total_bytes: total,
                resident_bytes: total,
            },
        };
        let cycle = |n, destroyed| LifecycleCycle {
            cycle: n,
            created: point(20, 100_000, 9 << 20),
            stream: "s".to_owned(),
            stream_pass: true,
            error: None,
            allocations_after_first_frame: Some(0),
            destroyed,
        };
        let cycles = |last| {
            let mut all: Vec<LifecycleCycle> = (1..LIFECYCLE_CYCLES)
                .map(|n| cycle(n, point(12, 90_000, 1 << 20)))
                .collect();
            all.push(cycle(LIFECYCLE_CYCLES, last));
            all
        };
        let judged = |last| Lifecycle::judge("p".to_owned(), cycles(last)).pass;
        assert!(judged(point(12, 90_900, 1 << 20)));
        assert!(!judged(point(13, 90_000, 1 << 20)));
        assert!(!judged(point(12, 90_000, 2 << 20)));
        assert!(!judged(point(12, 91_000, 1 << 20)));
        assert!(
            !Lifecycle::judge(
                "p".to_owned(),
                cycles(point(12, 90_000, 1 << 20))[1..].to_vec()
            )
            .pass
        );
    }

    #[test]
    fn the_budget_columns_and_the_spread() {
        assert_eq!(budget_us(&FULL.name(), "s5"), Some(2500.0));
        assert_eq!(budget_us(&HD.name(), "all stages"), Some(2200.0));
        assert_eq!(budget_us(&VGA.name(), "statistics"), Some(150.0));
        assert_eq!(budget_us(&FULL.name(), "plane"), Some(1250.0));
        assert_eq!(budget_us(&HD.name(), "s7-s8"), None);
        assert_eq!(budget_us(&HD.name(), "stats"), None);
        assert_eq!(budget_us("1280x720", "s5"), None);
        assert!(stage_costs(&[]).is_empty());
        assert_eq!(spread(&[]), None);
        let values: Vec<f64> = (1..=20).map(f64::from).collect();
        assert_eq!(spread(&values), Some((1.0, 10.0, 19.0)));
    }

    #[test]
    fn the_paced_period_holds_the_frame_or_is_refused() {
        assert_eq!(paced_period(1000.0), Some(PERIOD_NS));
        assert_eq!(paced_period(60_000.0), Some(3 * PERIOD_NS));
        assert_eq!(paced_period(700_000.0), None);
    }

    #[test]
    fn the_pass_timings_keep_the_recorded_frames() {
        let samples = vec![
            ("plane", vec![9.0, 9.0, 1.0, 2.0, 3.0]),
            ("stats", vec![4.0, 4.0, 4.0]),
        ];
        let bytes = [PassBytes {
            pass: "plane",
            read: 5,
            written: 8,
        }];
        // Three recorded frames, the middle one not placed. The plane pass
        // runs [1.000, 1.001] ms and [3.000, 3.003] ms, the statistics
        // right after it for 4 µs.
        let begins = [Some(1_000_000), None, Some(3_000_000)];
        let read = |at_ns, mhz| ClockRead { at_ns, mhz };
        let trace = ClockTrace {
            reads: vec![
                read(1_000_500, 1150),
                read(1_003_000, 2300),
                read(3_001_000, 0),
                read(3_005_000, 800),
            ],
            cost: SamplerCost::default(),
        };
        let timings = pass_timings(
            &samples,
            &begins,
            Some(&trace),
            Some(800),
            Some(2300),
            &bytes,
        );
        assert_eq!(timings.len(), 2);
        assert_eq!(timings[0].pass, "plane");
        assert_eq!(timings[0].bytes, Some(bytes[0]));
        assert_eq!(timings[1].bytes, None);
        let plane = timings[0].gpu_us.as_ref().unwrap();
        assert_eq!((plane.samples, plane.max), (3, 3.0));
        let clock = timings[0].clock.as_ref().unwrap();
        assert_eq!((clock.intervals, clock.reads, clock.zero_reads), (2, 2, 1));
        assert_eq!((clock.mean_mhz, clock.unread_intervals), (Some(1150.0), 1));
        let work = timings[0].work_rp0_us.as_ref().unwrap();
        assert_eq!((work.samples, work.min, work.max), (3, 0.5, 1.5));
        let stats = timings[1].clock.as_ref().unwrap();
        assert_eq!((stats.reads, stats.mean_mhz), (2, Some(1550.0)));
        assert_eq!((stats.intervals_at_rp0, stats.at_rp0_reads), (1, 1));
        assert_eq!(
            (stats.at_rpn_share, stats.at_rp0_share),
            (Some(0.5), Some(0.5))
        );
        assert_eq!(timings[1].gpu_us.as_ref().unwrap().samples, 3);
        // Without a time per recorded frame from every pass, no pass is
        // placed; without a trace, no clock.
        let unplaced = pass_timings(
            &[("s5", Vec::new())],
            &begins,
            Some(&trace),
            None,
            Some(2300),
            &[],
        );
        assert!(unplaced[0].gpu_us.is_none() && unplaced[0].clock.is_none());
        let untraced = pass_timings(&samples, &begins, None, Some(800), Some(2300), &[]);
        assert!(untraced[0].clock.is_none() && untraced[0].work_rp0_us.is_none());
    }

    #[test]
    fn the_parts_cover_the_bands_in_order() {
        let all: Vec<Range<usize>> = parts(20).collect();
        assert_eq!(all, vec![0..8, 8..16, 16..20]);
        assert_eq!(parts(0).count(), 0);
    }

    #[test]
    fn a_section_gate_refuses_an_empty_set() {
        assert!(!checks_gate("empty", &[]).pass);
        let results = Results::default();
        let measured = Measured {
            results: &results,
            streams: &[],
            bands: None,
            copy: None,
            zero_copy: &[],
            costs: &[],
            lifecycle: None,
            code: &[],
            sense: &[],
            settings: None,
        };
        let mut sections = SECTIONS.to_vec();
        sections.push("code");
        let gates = gates(&measured, &sections);
        assert!(!gates.is_empty());
        assert!(gates.iter().all(|g| !g.pass));
    }

    #[test]
    fn the_timing_sizes_are_the_task_s() {
        assert_eq!(VGA.name(), "640x480");
        assert_eq!(HD.name(), "1920x1080-V1");
        assert_eq!(FULL.name(), "3852x2176");
        assert!(TIMING_SIZES.iter().all(|s| CONFIGS.contains(s)));
        assert!(BUDGET_SIZES.iter().all(|s| TIMING_SIZES.contains(s)));
        assert_eq!(TIMING_SIZES.len(), 5);
    }
}
