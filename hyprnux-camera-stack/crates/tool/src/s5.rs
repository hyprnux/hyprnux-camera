//! S5: the cost of the L1 lane, for condition C3 (design §2, fallback ladder).
//!
//! L1 is the lane the stack falls back to when no L0 import works: the CPU
//! copies each frame from the capture buffer's mapping into a frame-sized
//! storage buffer the Vulkan device owns, and the GPU reads it there. C3
//! allows it only if the p95 of the copy of a full unpacked frame
//! (16 850 944 B) is at most [`C3_LIMIT_MS`].
//!
//! For each variant of S1 (unpacked at stride 7744, packed at 4820 and 4864),
//! each cache mode and each copy method, one run:
//! - a ring of [`SLOTS`] sources, each a sealed memfd the CPU maps, as a
//!   capture buffer would be (the copy lane needs no udmabuf), and as many L1
//!   buffers (`FrameCopyBuffer`, HOST_COHERENT memory) read by one line-sums
//!   pass;
//! - per frame k, slot k % [`SLOTS`]: generate the values, take the CPU
//!   reference, encode the frame into the source; on the three control frames
//!   flip one bit in the source; make the source cold (every line written back
//!   and evicted with CLFLUSHOPT) or warm (read through once); copy it, timed,
//!   into the slot's L1 buffer; dispatch; wait on the exported sync_file; judge
//!   every line. The flipped bit reaches the GPU only through the copy, so a
//!   detected control proves that the copy carried it;
//! - the device ledger must count, during the run, one frame-sized owned
//!   allocation per slot, one copy per frame with a frame's bytes, and no
//!   import: S1's zero-copy gate ([`zero_copy`]) is false here by design.
//!
//! The two copy methods (plain `copy_from_slice` and non-temporal stores) are
//! alternated within each variant and cache mode, so they run side by side.
//! Four recorded runs copy the unpacked frame into HOST_CACHED memory instead,
//! flushed after each copy, to show what a cached destination costs.
//!
//! The verdict for C3 ([`c3_verdict`]) reads the unpacked runs into coherent
//! memory: for each method, the larger of the cold and the warm p95 over every
//! frame of the run; the lane uses the method with the lower one, and is
//! allowed if that is at most [`C3_LIMIT_MS`]. The verdict is the measurement,
//! not a gate of the bench: S5 passes when its runs are valid.
//!
//! The process is pinned to one CPU ([`S5Config::cpu`]) once the device is
//! open; that CPU's frequency and the load average are recorded around every
//! run.

use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    render_node_power, CompletionPath, ComputeDevice, CopyBufferFacts, CopyMemory, CopyMethod,
    DeviceFacts, FrameCopyBuffer, FrameLayout, ImportKind, LedgerSnapshot, LineSums, LineSumsPass,
    PassFacts, PassOutcome, RenderMinor, RenderNodePower, VulkanInstance,
};
use hyprnux_camera_stack_uapi::{pin_current_thread, round_up_to_page, store_fence, SealedMemfd};
use serde::Serialize;

use crate::s1::{
    control_frames, flip_one_bit, judge_frame, run_context, zero_copy, CacheMode, CompletionCounts,
    ControlPlan, ControlReport, Mismatch, Percentiles, RunContext, Slot, Variant, CACHE_MODES,
    HEIGHT, MIN_FRAMES, SLOTS, VARIANTS, WIDTH,
};
use crate::s4::Gate;
use crate::synth::{Content, SyntheticFrame};

/// The C3 limit on the p95 of the full unpacked copy, in milliseconds.
pub const C3_LIMIT_MS: f64 = 5.0;
/// The CPU the bench is pinned to unless told otherwise: a P-core on this
/// machine (Core Ultra 7 265H: CPUs 0-5 are P-cores, 6-13 E-cores, 14-15
/// low-power E-cores [measured, lscpu]).
pub const DEFAULT_CPU: usize = 2;
/// Where the kernel lists the CPUs' frequency attributes.
pub const CPU_SYS_DIR: &str = "/sys/devices/system/cpu";
/// The copy methods, in the order they alternate.
pub const METHODS: [CopyMethod; 2] = [CopyMethod::Plain, CopyMethod::NonTemporal];
/// The runs the verdict and the gates read: every variant in both cache
/// modes with both methods, into coherent memory.
pub const GATING_RUNS: usize = VARIANTS.len() * CACHE_MODES.len() * METHODS.len();
/// Mismatches kept in a report, per run.
const MISMATCHES_KEPT: usize = 16;
/// The longest sysfs attribute read here.
const ATTRIBUTE_LIMIT: usize = 64;

/// What the timings are.
pub const TIMING_NOTE: &str = "copy times are the result C3 reads: wall-clock time of the copy \
     and its SFENCE (and flush, on a cached destination) on one pinned CPU, CLOCK_MONOTONIC, every \
     frame of the run counted (the first round, whose copies fault the L1 buffers' pages in, is \
     also listed apart); GPU and encode times are context; one machine with a desktop session \
     running (see loadavg and the CPU frequency)";

/// Where and how S5 runs.
#[derive(Debug, Clone)]
pub struct S5Config {
    pub render_minor: RenderMinor,
    pub drm_class_dir: PathBuf,
    pub cpu_sys_dir: PathBuf,
    pub frames: u64,
    /// The CPU the process is pinned to.
    pub cpu: usize,
}

/// One run's settings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Arm {
    /// Index into [`VARIANTS`].
    pub variant: usize,
    pub cache_mode: CacheMode,
    pub method: CopyMethod,
    pub memory: CopyMemory,
    /// The gates and the C3 verdict read this run; otherwise it is recorded.
    pub gating: bool,
}

impl Arm {
    /// `<variant>/<cache mode>/<method>/<memory>`.
    pub fn name(&self) -> String {
        let variant = VARIANTS
            .get(self.variant)
            .map_or("?", |variant| variant.name);
        format!(
            "{variant}/{}/{}/{}",
            cache_mode_name(self.cache_mode),
            method_name(self.method),
            memory_name(self.memory)
        )
    }
}

/// The runs of S5, in order: the gating runs (variant, cache mode, then the
/// methods side by side), then the recorded cached-destination runs of the
/// unpacked variant.
pub fn arms() -> Vec<Arm> {
    let mut arms = Vec::new();
    for variant in 0..VARIANTS.len() {
        for cache_mode in CACHE_MODES {
            for method in METHODS {
                arms.push(Arm {
                    variant,
                    cache_mode,
                    method,
                    memory: CopyMemory::Coherent,
                    gating: true,
                });
            }
        }
    }
    for cache_mode in CACHE_MODES {
        for method in METHODS {
            arms.push(Arm {
                variant: 0,
                cache_mode,
                method,
                memory: CopyMemory::Cached,
                gating: false,
            });
        }
    }
    arms
}

pub fn cache_mode_name(mode: CacheMode) -> &'static str {
    match mode {
        CacheMode::Cold => "cold",
        CacheMode::WarmCache => "warm-cache",
    }
}

pub fn method_name(method: CopyMethod) -> &'static str {
    match method {
        CopyMethod::Plain => "plain",
        CopyMethod::NonTemporal => "non-temporal",
    }
}

pub fn memory_name(memory: CopyMemory) -> &'static str {
    match memory {
        CopyMemory::Coherent => "coherent",
        CopyMemory::Cached => "cached",
    }
}

/// One CPU's frequency state, from sysfs (kHz, as the kernel writes it).
#[derive(Debug, Clone, Default, Serialize)]
pub struct CpuFrequency {
    pub cpu: usize,
    /// `scaling_cur_freq`: the frequency the governor last saw.
    pub current_khz: Option<u64>,
    /// `cpuinfo_avg_freq`: the average over the last few milliseconds
    /// (APERF/MPERF), on kernels that have it.
    pub average_khz: Option<u64>,
    /// `cpuinfo_max_freq`: tells a P-core from an E-core.
    pub max_khz: Option<u64>,
    pub governor: Option<String>,
    pub energy_performance_preference: Option<String>,
}

/// Reads the frequency state of `cpu` under `cpu_sys_dir`; each field is
/// `None` when its attribute is missing.
pub fn cpu_frequency(cpu_sys_dir: &Path, cpu: usize) -> CpuFrequency {
    let dir = cpu_sys_dir.join(format!("cpu{cpu}")).join("cpufreq");
    let read = |name: &str| read_attribute(&dir.join(name));
    CpuFrequency {
        cpu,
        current_khz: read("scaling_cur_freq").as_deref().and_then(parse_khz),
        average_khz: read("cpuinfo_avg_freq").as_deref().and_then(parse_khz),
        max_khz: read("cpuinfo_max_freq").as_deref().and_then(parse_khz),
        governor: read("scaling_governor"),
        energy_performance_preference: read("energy_performance_preference"),
    }
}

/// A short sysfs attribute, trimmed; `None` when it cannot be read or is
/// longer than a value should be.
fn read_attribute(path: &Path) -> Option<String> {
    let text = std::fs::read_to_string(path).ok()?;
    let text = text.trim();
    (text.len() <= ATTRIBUTE_LIMIT).then(|| text.to_owned())
}

/// A frequency attribute: a decimal number of kHz.
pub fn parse_khz(text: &str) -> Option<u64> {
    text.trim().parse().ok()
}

/// Gigabytes per second of `bytes` copied in `micros` microseconds.
pub fn gb_per_s(bytes: u64, micros: f64) -> Option<f64> {
    (micros > 0.0).then(|| bytes as f64 / (micros * 1e3))
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct S5Report {
    /// Every gate passed: the runs are valid. C3's verdict is apart.
    pub pass: bool,
    pub gates: Vec<Gate>,
    /// What the recorded runs showed; never part of the verdict.
    pub recorded: Vec<Gate>,
    pub c3: C3Verdict,
    pub frames_per_run: u64,
    pub slots: usize,
    pub pinned_cpu: usize,
    pub device: DeviceFacts,
    pub timing_note: &'static str,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub cpu_before: CpuFrequency,
    pub cpu_after: CpuFrequency,
    pub power_before: Vec<RenderNodePower>,
    pub power_after: Vec<RenderNodePower>,
    pub runs: Vec<S5Run>,
    /// Every device allocation and frame copy of the process.
    pub ledger: LedgerSnapshot,
}

/// One run.
#[derive(Debug, Clone, Serialize)]
pub struct S5Run {
    pub name: String,
    pub arm: Arm,
    pub variant: Variant,
    pub pass: bool,
    pub error: Option<String>,
    pub frame_bytes: u64,
    pub memfd_bytes: u64,
    /// The L1 buffers, one per slot.
    pub copy_buffers: Vec<CopyBufferFacts>,
    pub pass_facts: Option<PassFacts>,
    /// Every L1 buffer has STORAGE_BUFFER usage only: no transfer usage.
    pub inputs_storage_only: bool,
    /// The kernel's input binding of every slot is that slot's L1 buffer.
    pub inputs_are_the_copies: bool,
    /// Device memory the run allocated (the L1 buffers and the result
    /// buffer), bytes.
    pub owned_allocations_during_run: Vec<u64>,
    /// Of those, the ones as large as a frame: one per slot.
    pub frame_sized_owned_allocations: usize,
    /// Frame copies the device ledger counted during the run: one per frame.
    pub frame_copies: u64,
    /// Their bytes: a frame's each.
    pub frame_copy_bytes: u64,
    /// Imports (dma-buf or host pointer) during the run: none.
    pub imports_during_run: u64,
    /// S1's zero-copy gate applied to this run: false, since the lane copies.
    pub s1_zero_copy_gate: bool,
    pub frames: u64,
    /// Frames whose every line, the control line excepted, equals the
    /// reference.
    pub frames_equal: u64,
    pub lines_compared: u64,
    pub lines_equal: u64,
    pub mismatched_lines_total: u64,
    pub mismatches: Vec<Mismatch>,
    pub controls: Vec<ControlReport>,
    pub controls_detected: u64,
    pub frames_with_wrapped_line: u64,
    pub high_bit_samples: u64,
    pub garbage_lines: u64,
    pub completions: CompletionCounts,
    pub timings: CopyTimings,
    pub per_frame: Vec<CopyFrame>,
    pub cpu_before: CpuFrequency,
    pub cpu_after: CpuFrequency,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub run_seconds: f64,
}

/// One frame, as measured.
#[derive(Debug, Clone, Serialize)]
pub struct CopyFrame {
    pub frame: u64,
    pub slot: usize,
    /// The copy into the L1 buffer, with its SFENCE (and flush).
    pub copy_us: f64,
    /// Writing the frame into the source.
    pub encode_us: f64,
    /// Evicting the source (cold) or reading it through (warm).
    pub cache_us: f64,
    /// From submit to the completion wait returning.
    pub wall_us: f64,
    pub gpu_us: Option<f64>,
    /// Lines that differ from the reference, the control line excepted.
    pub mismatched_lines: u32,
    pub control: bool,
}

/// The run's timings.
#[derive(Debug, Clone, Serialize)]
pub struct CopyTimings {
    /// Every frame's copy: what C3 reads.
    pub copy_us: Option<Percentiles>,
    /// The copies of frames SLOTS.., each slot's first copy left out.
    pub copy_us_steady: Option<Percentiles>,
    /// The copies of frames 0..SLOTS, each a slot's first.
    pub first_round_copy_us: Vec<f64>,
    /// The frame's bytes over the p50 and the p95 copy time.
    pub gb_per_s_at_p50: Option<f64>,
    pub gb_per_s_at_p95: Option<f64>,
    pub encode_us: Option<Percentiles>,
    pub cache_us: Option<Percentiles>,
    pub wall_us: Option<Percentiles>,
    pub gpu_us: Option<Percentiles>,
}

impl CopyTimings {
    fn of(records: &[CopyFrame], frame_bytes: u64) -> Self {
        let first = SLOTS.min(records.len());
        let all = |value: &dyn Fn(&CopyFrame) -> Option<f64>| {
            Percentiles::of(records.iter().filter_map(value).collect())
        };
        let copy_us = all(&|record| Some(record.copy_us));
        Self {
            copy_us_steady: Percentiles::of(
                records[first..]
                    .iter()
                    .map(|record| record.copy_us)
                    .collect(),
            ),
            first_round_copy_us: records[..first]
                .iter()
                .map(|record| record.copy_us)
                .collect(),
            gb_per_s_at_p50: copy_us
                .as_ref()
                .and_then(|copy| gb_per_s(frame_bytes, copy.p50)),
            gb_per_s_at_p95: copy_us
                .as_ref()
                .and_then(|copy| gb_per_s(frame_bytes, copy.p95)),
            copy_us,
            encode_us: all(&|record| Some(record.encode_us)),
            cache_us: all(&|record| Some(record.cache_us)),
            wall_us: all(&|record| Some(record.wall_us)),
            gpu_us: all(&|record| record.gpu_us),
        }
    }
}

impl S5Run {
    /// An empty run (no frame, failing) to be filled by [`run_one`].
    fn new(arm: Arm, frames: u64, context: RunContext, cpu: CpuFrequency) -> Self {
        Self {
            name: arm.name(),
            arm,
            variant: VARIANTS[arm.variant.min(VARIANTS.len() - 1)],
            pass: false,
            error: None,
            frame_bytes: 0,
            memfd_bytes: 0,
            copy_buffers: Vec::new(),
            pass_facts: None,
            inputs_storage_only: false,
            inputs_are_the_copies: false,
            owned_allocations_during_run: Vec::new(),
            frame_sized_owned_allocations: 0,
            frame_copies: 0,
            frame_copy_bytes: 0,
            imports_during_run: 0,
            s1_zero_copy_gate: true,
            frames,
            frames_equal: 0,
            lines_compared: 0,
            lines_equal: 0,
            mismatched_lines_total: 0,
            mismatches: Vec::new(),
            controls: Vec::new(),
            controls_detected: 0,
            frames_with_wrapped_line: 0,
            high_bit_samples: 0,
            garbage_lines: 0,
            completions: CompletionCounts::default(),
            timings: CopyTimings::of(&[], 0),
            per_frame: Vec::new(),
            cpu_after: cpu.clone(),
            cpu_before: cpu,
            context_after: context.clone(),
            context_before: context,
            run_seconds: 0.0,
        }
    }

    /// Every line of every frame equals the reference (the controls'
    /// lines excepted), over at least [`MIN_FRAMES`] frames with their wrap
    /// line, and the three controls were seen with their flipped value.
    pub fn sums_and_controls_pass(&self) -> bool {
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
    }

    /// The kernel read the L1 buffers, one per slot, storage usage only.
    pub fn reads_the_copies(&self) -> bool {
        self.inputs_storage_only && self.inputs_are_the_copies && self.copy_buffers.len() == SLOTS
    }

    /// The ledger counted the lane's cost and nothing else: one frame-sized
    /// owned allocation per slot, one copy of a frame's bytes per frame, no
    /// import; so S1's zero-copy gate is false.
    pub fn copies_counted(&self) -> bool {
        self.frames > 0
            && self.frame_copies == self.frames
            && self.frame_copy_bytes == self.frames * self.frame_bytes
            && self.frame_sized_owned_allocations == SLOTS
            && self.imports_during_run == 0
            && !self.s1_zero_copy_gate
    }

    /// The run's verdict.
    pub fn passed(&self) -> bool {
        self.sums_and_controls_pass() && self.reads_the_copies() && self.copies_counted()
    }
}

/// C3 for one copy method: the unpacked runs into coherent memory.
#[derive(Debug, Clone, Serialize)]
pub struct C3Row {
    pub method: CopyMethod,
    pub cold_p95_ms: Option<f64>,
    pub warm_p95_ms: Option<f64>,
    /// The larger of the two, when both runs exist and passed.
    pub worst_p95_ms: Option<f64>,
    pub runs_passed: bool,
    pub within_limit: bool,
}

/// The verdict for C3.
#[derive(Debug, Clone, Serialize)]
pub struct C3Verdict {
    pub rule: &'static str,
    pub limit_ms: f64,
    /// The bytes of the copy C3 is about: one unpacked frame.
    pub frame_bytes: u64,
    pub rows: Vec<C3Row>,
    /// The method the lane would use: the row with the lowest worst p95.
    pub method: Option<CopyMethod>,
    pub p95_ms: Option<f64>,
    /// The limit minus that p95 (negative when over).
    pub margin_ms: Option<f64>,
    pub allowed: bool,
}

/// What [`c3_verdict`] decides by.
pub const C3_RULE: &str = "L1 is allowed iff, for the copy method with the lower worst p95, the \
     p95 over every frame of the full unpacked copy (16 850 944 B) into HOST_COHERENT memory is at \
     most 5 ms in both the cold and the warm-cache run, and both runs pass their checksums, \
     controls and ledger counts";

/// The C3 verdict over `runs`: the gating unpacked runs, per method.
pub fn c3_verdict(runs: &[S5Run]) -> C3Verdict {
    let frame_bytes = crate::PROBE_UDMABUF_BYTES;
    let find = |method: CopyMethod, mode: CacheMode| {
        runs.iter().find(|run| {
            run.arm.gating
                && run.arm.variant == 0
                && run.arm.memory == CopyMemory::Coherent
                && run.arm.method == method
                && run.arm.cache_mode == mode
        })
    };
    let p95_ms = |run: Option<&S5Run>| {
        run.and_then(|run| run.timings.copy_us.as_ref())
            .map(|copy| copy.p95 / 1e3)
    };
    let rows: Vec<C3Row> = METHODS
        .iter()
        .map(|&method| {
            let cold = find(method, CacheMode::Cold);
            let warm = find(method, CacheMode::WarmCache);
            let runs_passed = [cold, warm]
                .iter()
                .all(|run| run.is_some_and(|run| run.passed() && run.frame_bytes == frame_bytes));
            let (cold_p95_ms, warm_p95_ms) = (p95_ms(cold), p95_ms(warm));
            let worst_p95_ms = match (cold_p95_ms, warm_p95_ms) {
                (Some(cold), Some(warm)) if runs_passed => Some(cold.max(warm)),
                _ => None,
            };
            C3Row {
                method,
                cold_p95_ms,
                warm_p95_ms,
                worst_p95_ms,
                runs_passed,
                within_limit: worst_p95_ms.is_some_and(|worst| worst <= C3_LIMIT_MS),
            }
        })
        .collect();
    let best = rows
        .iter()
        .filter(|row| row.worst_p95_ms.is_some())
        .min_by(|a, b| {
            a.worst_p95_ms
                .unwrap_or(f64::INFINITY)
                .total_cmp(&b.worst_p95_ms.unwrap_or(f64::INFINITY))
        });
    C3Verdict {
        rule: C3_RULE,
        limit_ms: C3_LIMIT_MS,
        frame_bytes,
        method: best.map(|row| row.method),
        p95_ms: best.and_then(|row| row.worst_p95_ms),
        margin_ms: best
            .and_then(|row| row.worst_p95_ms)
            .map(|worst| C3_LIMIT_MS - worst),
        allowed: best.is_some_and(|row| row.within_limit),
        rows,
    }
}

/// The gates of the bench (the runs are valid), and what the recorded runs
/// showed.
pub fn gates(runs: &[S5Run], c3: &C3Verdict) -> (Vec<Gate>, Vec<Gate>) {
    let gating: Vec<&S5Run> = runs.iter().filter(|run| run.arm.gating).collect();
    let count = |test: &dyn Fn(&S5Run) -> bool| gating.iter().filter(|run| test(run)).count();
    let every = |test: &dyn Fn(&S5Run) -> bool| {
        gating.len() == GATING_RUNS && gating.iter().all(|run| test(run))
    };
    let frames: u64 = gating.iter().map(|run| run.frames).sum();
    let frames_equal: u64 = gating.iter().map(|run| run.frames_equal).sum();
    let controls: usize = gating.iter().map(|run| run.controls.len()).sum();
    let controls_seen: usize = gating
        .iter()
        .flat_map(|run| &run.controls)
        .filter(|control| control.detected && control.gpu_matches_flipped)
        .count();
    let gates = vec![
        Gate {
            name: "runs".into(),
            pass: every(&|run| run.error.is_none()),
            detail: format!(
                "{} gating runs of {GATING_RUNS}, {} without an error",
                gating.len(),
                count(&|run| run.error.is_none())
            ),
        },
        Gate {
            name: "checksums-and-controls".into(),
            pass: every(&S5Run::sums_and_controls_pass),
            detail: format!(
                "frames equal {frames_equal}/{frames}, controls seen with their flipped value \
                 {controls_seen}/{controls}, runs passing {}/{}",
                count(&S5Run::sums_and_controls_pass),
                gating.len()
            ),
        },
        Gate {
            name: "kernel-reads-the-copies".into(),
            pass: every(&S5Run::reads_the_copies),
            detail: format!(
                "input binding = the slot's L1 buffer (storage usage only) in {}/{} runs",
                count(&S5Run::reads_the_copies),
                gating.len()
            ),
        },
        Gate {
            name: "copies-counted".into(),
            pass: every(&S5Run::copies_counted),
            detail: format!(
                "one copy per frame, {SLOTS} frame-sized owned allocations, no import, S1 \
                 zero-copy gate false, in {}/{} runs",
                count(&S5Run::copies_counted),
                gating.len()
            ),
        },
        Gate {
            name: "c3-measured".into(),
            pass: c3.rows.len() == METHODS.len()
                && c3.rows.iter().all(|row| row.worst_p95_ms.is_some()),
            detail: c3
                .rows
                .iter()
                .map(|row| {
                    format!(
                        "{}: cold p95 {} ms, warm p95 {} ms",
                        method_name(row.method),
                        milliseconds(row.cold_p95_ms),
                        milliseconds(row.warm_p95_ms)
                    )
                })
                .collect::<Vec<_>>()
                .join("; "),
        },
    ];
    let recorded = runs
        .iter()
        .filter(|run| !run.arm.gating)
        .map(|run| Gate {
            name: run.name.clone(),
            pass: run.passed(),
            detail: format!(
                "frames equal {}/{}, controls {}/{}, memory type {} {}, copy p95 {} ms",
                run.frames_equal,
                run.frames,
                run.controls_detected,
                run.controls.len(),
                run.copy_buffers
                    .first()
                    .map_or(0, |buffer| buffer.memory_type_index),
                run.copy_buffers
                    .first()
                    .map(|buffer| buffer.memory_type_flags.join("|"))
                    .unwrap_or_default(),
                milliseconds(run.timings.copy_us.as_ref().map(|copy| copy.p95 / 1e3)),
            ),
        })
        .collect();
    (gates, recorded)
}

/// A time in milliseconds for a gate's detail, or `-`.
fn milliseconds(value: Option<f64>) -> String {
    value.map_or_else(|| "-".to_owned(), |ms| format!("{ms:.3}"))
}

/// Runs S5 on the device of `config.render_minor` (an NVIDIA device is
/// refused by `ComputeDevice::open`). The calling thread is pinned to
/// `config.cpu` once the device is open (the driver's own threads, made
/// before, keep their affinity).
pub fn run_s5(config: &S5Config) -> Result<S5Report> {
    ensure!(
        config.frames >= MIN_FRAMES,
        "a run needs at least {MIN_FRAMES} frames (each slot copied more than once, three \
         distinct controls after the first round); {} asked",
        config.frames
    );
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let power_before = render_node_power(&config.drm_class_dir)
        .with_context(|| format!("reading {}", config.drm_class_dir.display()))?;
    let (device, runs, ledger, cpu_before) = {
        let instance = VulkanInstance::new()?;
        let device = ComputeDevice::open(&instance, config.render_minor)?;
        pin_current_thread(config.cpu).context("pinning the bench")?;
        let cpu_before = cpu_frequency(&config.cpu_sys_dir, config.cpu);
        let runs: Vec<S5Run> = arms()
            .into_iter()
            .map(|arm| run_one(&device, arm, config))
            .collect();
        (device.facts().clone(), runs, device.ledger(), cpu_before)
    };
    let c3 = c3_verdict(&runs);
    let (gates, recorded) = gates(&runs, &c3);
    Ok(S5Report {
        pass: !gates.is_empty() && gates.iter().all(|gate| gate.pass),
        gates,
        recorded,
        c3,
        frames_per_run: config.frames,
        slots: SLOTS,
        pinned_cpu: config.cpu,
        device,
        timing_note: TIMING_NOTE,
        context_before,
        context_after: run_context(&config.drm_class_dir, config.render_minor),
        cpu_before,
        cpu_after: cpu_frequency(&config.cpu_sys_dir, config.cpu),
        power_before,
        power_after: render_node_power(&config.drm_class_dir)
            .with_context(|| format!("reading {}", config.drm_class_dir.display()))?,
        runs,
        ledger,
    })
}

/// One run of `arm`. A failure is recorded in the run, never returned.
pub fn run_one(device: &ComputeDevice<'_>, arm: Arm, config: &S5Config) -> S5Run {
    let mut run = S5Run::new(
        arm,
        config.frames,
        run_context(&config.drm_class_dir, config.render_minor),
        cpu_frequency(&config.cpu_sys_dir, config.cpu),
    );
    let ledger_before = device.ledger();
    let started = Instant::now();
    let mut records = Vec::new();
    if let Err(error) = measure(device, &mut run, &mut records) {
        run.error = Some(format!("{error:#}"));
    }
    run.run_seconds = started.elapsed().as_secs_f64();
    let ledger_after = device.ledger();
    run.owned_allocations_during_run = ledger_after.owned_since(&ledger_before).to_vec();
    run.frame_sized_owned_allocations =
        hyprnux_camera_stack_gpu::frame_sized(&run.owned_allocations_during_run, run.frame_bytes);
    run.frame_copies = ledger_after.frame_copies_since(&ledger_before);
    run.frame_copy_bytes = ledger_after.frame_copy_bytes_since(&ledger_before);
    run.imports_during_run = ledger_after.imports_since(&ledger_before, ImportKind::DmaBuf)
        + ledger_after.imports_since(&ledger_before, ImportKind::HostPointer);
    run.s1_zero_copy_gate = zero_copy(run.frame_copies, run.frame_sized_owned_allocations);
    run.timings = CopyTimings::of(&records, run.frame_bytes);
    run.per_frame = records;
    run.cpu_after = cpu_frequency(&config.cpu_sys_dir, config.cpu);
    run.context_after = run_context(&config.drm_class_dir, config.render_minor);
    run.pass = run.passed();
    run
}

fn micros(started: Instant) -> f64 {
    started.elapsed().as_secs_f64() * 1e6
}

fn measure(
    device: &ComputeDevice<'_>,
    run: &mut S5Run,
    records: &mut Vec<CopyFrame>,
) -> Result<()> {
    let arm = run.arm;
    let variant = run.variant;
    let layout = FrameLayout::new(WIDTH, HEIGHT, variant.stride, variant.packing)?;
    run.frame_bytes = layout.frame_bytes();
    run.memfd_bytes = round_up_to_page(run.frame_bytes);
    let frame_len = usize::try_from(run.frame_bytes)?;
    let name = CString::new(format!("hyprnux-s5-{}", variant.name))?;
    let mut slots = (0..SLOTS)
        .map(|_| {
            Ok(Slot {
                dma_buf: None,
                mapping: SealedMemfd::create(&name, run.memfd_bytes)?.into_mapped()?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let copies = (0..SLOTS)
        .map(|_| FrameCopyBuffer::new(device, run.frame_bytes, arm.memory))
        .collect::<Result<Vec<_>, _>>()?;
    run.copy_buffers = copies.iter().map(|copy| copy.facts().clone()).collect();
    run.inputs_storage_only = run.copy_buffers.iter().all(CopyBufferFacts::storage_only);
    let mut pass = LineSumsPass::over_copies(device, layout, &copies)?;
    let facts = pass.facts();
    run.inputs_are_the_copies = facts.input_binding_handles
        == run
            .copy_buffers
            .iter()
            .map(|buffer| buffer.buffer_handle)
            .collect::<Vec<_>>();
    let completion = facts.completion_path;
    run.pass_facts = Some(facts);

    let mut frame = SyntheticFrame::new(
        layout,
        Content {
            high_bits: variant.high_bits,
        },
    );
    let variant_index = arm.variant as u64;
    let controls = control_frames(run.frames);
    for k in 0..run.frames {
        let slot_index = usize::try_from(k % SLOTS as u64)?;
        let slot = &mut slots[slot_index];
        frame.generate(variant_index, k);
        let reference = frame.reference();
        run.high_bit_samples += u64::from(frame.high_bit_samples());
        run.garbage_lines += u64::from(frame.corrupted_line().is_some());
        run.frames_with_wrapped_line += u64::from(frame.wrap_line_wraps());

        let started = Instant::now();
        frame.encode_into(variant_index, slot.mapping.as_mut_slice())?;
        let encode_us = micros(started);
        // The flip goes into the source only; the copy must carry it.
        let control = if controls.contains(&k) {
            Some(flip_one_bit(
                &layout,
                &frame,
                slot,
                variant_index,
                k,
                false,
            )?)
        } else {
            None
        };
        let started = Instant::now();
        match arm.cache_mode {
            CacheMode::Cold => {
                slot.mapping.write_back(0..slot.mapping.len());
                store_fence();
            }
            CacheMode::WarmCache => {
                std::hint::black_box(slot.mapping.read_digest());
            }
        }
        let cache_us = micros(started);

        let source = slot
            .mapping
            .as_mut_slice()
            .get(..frame_len)
            .context("the source is smaller than a frame")?;
        let copy = copies.get(slot_index).context("a slot has no L1 buffer")?;
        let started = Instant::now();
        copy.copy_frame(source, arm.method)?;
        let copy_us = micros(started);

        let in_flight = pass.submit(slot_index)?;
        let outcome = pass.complete(in_flight)?;
        let mismatched_lines = judge(run, k, &reference, control, &outcome, completion)?;
        records.push(CopyFrame {
            frame: k,
            slot: slot_index,
            copy_us,
            encode_us,
            cache_us,
            wall_us: outcome.submit_to_complete.as_secs_f64() * 1e6,
            gpu_us: outcome.gpu_time_ns.map(|nanoseconds| nanoseconds / 1e3),
            mismatched_lines,
            control: controls.contains(&k),
        });
    }
    Ok(())
}

/// Judges one dispatch against `reference`, enters it in the run, and
/// returns the lines that differ, the control line excepted.
fn judge(
    run: &mut S5Run,
    k: u64,
    reference: &[LineSums],
    control: Option<ControlPlan>,
    outcome: &PassOutcome,
    completion: CompletionPath,
) -> Result<u32> {
    let control_line = control.as_ref().map(|plan| plan.line);
    let judgement = judge_frame(HEIGHT, reference, &outcome.sums, control_line)?;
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
    match (completion, outcome.already_signalled) {
        (CompletionPath::SyncFilePoll, false) => run.completions.sync_file_poll += 1,
        (CompletionPath::SyncFilePoll, true) => run.completions.already_signalled += 1,
        (CompletionPath::WaitForFences, _) => run.completions.wait_for_fences += 1,
    }
    if let Some(plan) = control {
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
    // A frame has HEIGHT lines, which fit a u32.
    Ok(u32::try_from(judgement.others.len())?)
}

#[cfg(test)]
mod tests {
    use hyprnux_camera_stack_gpu::GpuFrequency;

    use super::*;

    #[test]
    fn the_arms_cover_every_gating_case_then_the_recorded_ones() {
        let arms = arms();
        assert_eq!(arms.len(), GATING_RUNS + 4);
        assert_eq!(GATING_RUNS, 12);
        let gating: Vec<&Arm> = arms.iter().filter(|arm| arm.gating).collect();
        assert_eq!(gating.len(), GATING_RUNS);
        for variant in 0..VARIANTS.len() {
            for mode in CACHE_MODES {
                for method in METHODS {
                    assert_eq!(
                        gating
                            .iter()
                            .filter(|arm| arm.variant == variant
                                && arm.cache_mode == mode
                                && arm.method == method
                                && arm.memory == CopyMemory::Coherent)
                            .count(),
                        1
                    );
                }
            }
        }
        // The methods run side by side.
        assert_eq!(arms[0].method, CopyMethod::Plain);
        assert_eq!(arms[1].method, CopyMethod::NonTemporal);
        assert_eq!(arms[0].cache_mode, arms[1].cache_mode);
        assert!(arms[GATING_RUNS..]
            .iter()
            .all(|arm| !arm.gating && arm.variant == 0 && arm.memory == CopyMemory::Cached));
        assert_eq!(
            arms[0].name(),
            "a-unpacked16-stride7744/cold/plain/coherent"
        );
    }

    #[test]
    fn rates_and_frequencies_parse() {
        assert_eq!(gb_per_s(16_850_944, 1000.0), Some(16.850944));
        assert_eq!(gb_per_s(16_850_944, 0.0), None);
        assert_eq!(parse_khz("4482421\n"), Some(4_482_421));
        assert_eq!(parse_khz("<unknown>"), None);
        let missing = cpu_frequency(Path::new("/nonexistent"), 2);
        assert_eq!(missing.cpu, 2);
        assert!(missing.current_khz.is_none() && missing.governor.is_none());
    }

    fn context() -> RunContext {
        RunContext {
            gpu_frequency_mhz: GpuFrequency::default(),
            loadavg: None,
        }
    }

    fn facts(handle: u64) -> CopyBufferFacts {
        CopyBufferFacts {
            size_bytes: 16_850_944,
            usage: vec!["STORAGE_BUFFER".into()],
            usage_flags: Default::default(),
            buffer_handle: handle,
            memory_choice: CopyMemory::Coherent,
            memory_type_index: 0,
            memory_type_flags: Vec::new(),
            coherent: true,
        }
    }

    /// A run of `arm` whose every count is consistent with `frames` frames
    /// all equal and every frame copied, with the copy p95 at `p95_us`.
    fn clean_run(arm: Arm, frames: u64, p95_us: f64) -> S5Run {
        let mut run = S5Run::new(arm, frames, context(), CpuFrequency::default());
        run.frame_bytes = 16_850_944;
        run.frames_equal = frames;
        run.lines_compared = (frames * u64::from(HEIGHT)).saturating_sub(3);
        run.lines_equal = run.lines_compared;
        run.frames_with_wrapped_line = frames;
        run.per_frame = (0..frames)
            .map(|frame| CopyFrame {
                frame,
                slot: 0,
                copy_us: p95_us,
                encode_us: 0.0,
                cache_us: 0.0,
                wall_us: 0.0,
                gpu_us: None,
                mismatched_lines: 0,
                control: false,
            })
            .collect();
        run.timings = CopyTimings::of(&run.per_frame, run.frame_bytes);
        run.controls = control_frames(frames)
            .iter()
            .map(|&frame| ControlReport {
                frame,
                line: 7,
                x: 0,
                bit: 0,
                byte_offset: 0,
                flushed: false,
                detected: true,
                gpu_matches_flipped: true,
                gpu_matches_reference: false,
                mismatched_lines: vec![7],
            })
            .collect();
        run.copy_buffers = (0..SLOTS as u64).map(facts).collect();
        run.inputs_storage_only = true;
        run.inputs_are_the_copies = true;
        run.frame_copies = frames;
        run.frame_copy_bytes = frames * run.frame_bytes;
        run.frame_sized_owned_allocations = SLOTS;
        run.s1_zero_copy_gate = zero_copy(run.frame_copies, run.frame_sized_owned_allocations);
        run.pass = run.passed();
        run
    }

    fn arm(method: CopyMethod, cache_mode: CacheMode) -> Arm {
        Arm {
            variant: 0,
            cache_mode,
            method,
            memory: CopyMemory::Coherent,
            gating: true,
        }
    }

    #[test]
    fn a_consistent_run_passes_and_vacuous_ones_fail() {
        let good = arm(CopyMethod::Plain, CacheMode::Cold);
        assert!(clean_run(good, 300, 1000.0).passed());
        assert!(!clean_run(good, 300, 1000.0).s1_zero_copy_gate);
        assert!(!clean_run(good, 0, 1000.0).passed(), "0 frames");
        assert!(!clean_run(good, 10, 1000.0).passed(), "too few frames");
        let mut uncontrolled = clean_run(good, 60, 1000.0);
        uncontrolled.controls.clear();
        assert!(!uncontrolled.passed(), "no control");
        let mut missed = clean_run(good, 60, 1000.0);
        missed.controls[2].gpu_matches_flipped = false;
        assert!(!missed.passed(), "a control not carried by the copy");
        let mut uncounted = clean_run(good, 60, 1000.0);
        uncounted.frame_copies = 59;
        assert!(!uncounted.passed(), "a copy not counted");
        let mut no_copy = clean_run(good, 60, 1000.0);
        no_copy.frame_copies = 0;
        no_copy.frame_copy_bytes = 0;
        no_copy.frame_sized_owned_allocations = 0;
        no_copy.s1_zero_copy_gate = true;
        assert!(!no_copy.passed(), "the zero-copy state is not this lane's");
        let mut imported = clean_run(good, 60, 1000.0);
        imported.imports_during_run = 1;
        assert!(!imported.passed(), "an import on the copy lane");
        let mut elsewhere = clean_run(good, 60, 1000.0);
        elsewhere.inputs_are_the_copies = false;
        assert!(!elsewhere.passed(), "the kernel reads something else");
        let mut transfer = clean_run(good, 60, 1000.0);
        transfer.inputs_storage_only = false;
        assert!(!transfer.passed(), "an L1 buffer with transfer usage");
        let mut short_ring = clean_run(good, 60, 1000.0);
        short_ring.copy_buffers.pop();
        assert!(!short_ring.passed(), "a slot without its L1 buffer");
    }

    fn c3_runs(plain: [f64; 2], nt: [f64; 2]) -> Vec<S5Run> {
        vec![
            clean_run(arm(CopyMethod::Plain, CacheMode::Cold), 300, plain[0]),
            clean_run(arm(CopyMethod::NonTemporal, CacheMode::Cold), 300, nt[0]),
            clean_run(arm(CopyMethod::Plain, CacheMode::WarmCache), 300, plain[1]),
            clean_run(
                arm(CopyMethod::NonTemporal, CacheMode::WarmCache),
                300,
                nt[1],
            ),
        ]
    }

    #[test]
    fn c3_takes_the_method_with_the_lower_worst_p95() {
        let verdict = c3_verdict(&c3_runs([1500.0, 2500.0], [1800.0, 1900.0]));
        assert_eq!(verdict.method, Some(CopyMethod::NonTemporal));
        assert_eq!(verdict.p95_ms, Some(1.9));
        assert!(verdict.allowed);
        assert!((verdict.margin_ms.unwrap() - 3.1).abs() < 1e-9);
        assert_eq!(verdict.rows[0].worst_p95_ms, Some(2.5));

        let over = c3_verdict(&c3_runs([4000.0, 5200.0], [5100.0, 4000.0]));
        assert!(!over.allowed);
        assert_eq!(over.p95_ms, Some(5.1));
        assert!(over.margin_ms.unwrap() < 0.0);

        let exactly = c3_verdict(&c3_runs([5000.0, 5000.0], [6000.0, 6000.0]));
        assert!(exactly.allowed, "the limit itself is allowed");
    }

    #[test]
    fn c3_refuses_missing_failed_or_other_runs() {
        assert!(!c3_verdict(&[]).allowed);
        let mut runs = c3_runs([1000.0, 1000.0], [1000.0, 1000.0]);
        runs[1].frames_equal -= 1;
        runs[2].controls.clear();
        let verdict = c3_verdict(&runs);
        assert!(!verdict.allowed, "both methods have a failed run");
        assert!(verdict.rows.iter().all(|row| row.worst_p95_ms.is_none()));
        let mut packed = c3_runs([1000.0, 1000.0], [1000.0, 1000.0]);
        for run in &mut packed {
            run.arm.variant = 1;
        }
        assert!(!c3_verdict(&packed).allowed, "no unpacked run");
        let mut cached = c3_runs([1000.0, 1000.0], [1000.0, 1000.0]);
        for run in &mut cached {
            run.arm.memory = CopyMemory::Cached;
        }
        assert!(!c3_verdict(&cached).allowed, "a cached destination");
    }

    #[test]
    fn the_gates_need_every_gating_run() {
        let (gates, recorded) = gates(&[], &c3_verdict(&[]));
        assert!(!gates.is_empty() && gates.iter().all(|gate| !gate.pass));
        assert!(recorded.is_empty());
        let all: Vec<S5Run> = arms()
            .into_iter()
            .map(|arm| clean_run(arm, 300, 1200.0))
            .collect();
        let c3 = c3_verdict(&all);
        let (gates, recorded) = super::gates(&all, &c3);
        assert!(gates.iter().all(|gate| gate.pass), "{gates:?}");
        assert_eq!(recorded.len(), 4);
        let mut one_short = all.clone();
        one_short.remove(3);
        let (gates, _) = super::gates(&one_short, &c3_verdict(&one_short));
        assert!(gates.iter().any(|gate| !gate.pass));
    }

    #[test]
    fn copy_timings_list_the_first_round_apart() {
        let records: Vec<CopyFrame> = (0..20u32)
            .map(|frame| CopyFrame {
                frame: u64::from(frame),
                slot: 0,
                copy_us: if frame < 4 { 9000.0 } else { 1000.0 },
                encode_us: 0.0,
                cache_us: 0.0,
                wall_us: 0.0,
                gpu_us: Some(500.0),
                mismatched_lines: 0,
                control: false,
            })
            .collect();
        let timings = CopyTimings::of(&records, 16_850_944);
        assert_eq!(timings.first_round_copy_us, [9000.0; 4]);
        assert_eq!(timings.copy_us_steady.as_ref().unwrap().max, 1000.0);
        assert_eq!(timings.copy_us.as_ref().unwrap().max, 9000.0);
        assert_eq!(timings.gb_per_s_at_p50, Some(16.850944));
        assert!(CopyTimings::of(&[], 0).copy_us.is_none());
    }
}
