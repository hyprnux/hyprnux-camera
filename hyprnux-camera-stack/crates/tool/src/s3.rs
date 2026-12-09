//! The S3 bench, input half: S1 again through the host-pointer lane, in one
//! session with the udmabuf lane, and the input half of the lane rule.
//!
//! One process and one device run four arms (a lane and a producer
//! write-back each). For each variant and cache mode, in this order:
//! udmabuf with cache-line write-back, host pointer with cache-line
//! write-back, repeated [`S3Config::rounds`] times (with two rounds: lane A,
//! lane B, lane A, lane B), then host pointer with no write-back and udmabuf
//! with no write-back. The alternation puts the two lanes' cache-line runs
//! side by side in time, so that their GPU p95 is compared under the same
//! load and clocks. Every run is an S1 run ([`run_one`]) with its whole
//! verdict: equal sums on every line, three detected controls, the wrap line,
//! imports of the lane's kind only in the report and in the ledger, the
//! kernel's input binding on each import, no frame-sized owned allocation.
//!
//! The lane rule ([`decide`]), input half:
//! 1. a lane takes part only if it passes in at least one write-back mode;
//! 2. coherency first: a lane that passes with no write-back beats one that
//!    does not;
//! 3. then the GPU p95 of the alternated cache-line runs (the same producer
//!    work on both lanes): the host-pointer lane wins only if its p95 is more
//!    than [`TIE_MARGIN`] below the udmabuf lane's; within it, the tie goes
//!    to udmabuf.
//!
//! The output half of the rule (O0a against O0b) waits for S2.

use std::path::PathBuf;

use anyhow::{anyhow, bail, ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{ComputeDevice, ImportMemoryType, RenderMinor, VulkanInstance};
use hyprnux_camera_stack_uapi::UdmabufDevice;
use serde::Serialize;

use crate::s1::{
    run_one, CacheMode, FrameRecord, InputLane, Percentiles, ProducerWriteBack, RunReport,
    S1Config, S1Report, Surroundings, CACHE_MODES, SLOTS, VARIANTS,
};

/// Rounds of the alternated arms unless told otherwise.
pub const DEFAULT_ROUNDS: u64 = 2;
/// The fewest rounds: lane A, lane B, lane A, lane B.
pub const MIN_ROUNDS: u64 = 2;
/// Relative GPU p95 difference within which the lanes tie (and udmabuf wins).
pub const TIE_MARGIN: f64 = 0.05;

/// One lane with one producer write-back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Arm {
    pub lane: InputLane,
    pub write_back: ProducerWriteBack,
}

impl Arm {
    /// The report's file name: `s3-<lane>-<write-back>.json`.
    pub fn file_name(&self) -> String {
        format!("s3-{}.json", self.label().replace('/', "-"))
    }

    /// `<lane>/<write-back>`, as in the run order.
    pub fn label(&self) -> String {
        let lane = match self.lane {
            InputLane::Udmabuf => "udmabuf",
            InputLane::HostPointer => "host",
        };
        let write_back = match self.write_back {
            ProducerWriteBack::None => "none",
            ProducerWriteBack::CacheLines => "cache-lines",
            ProducerWriteBack::EvenHalf => "even-half",
            ProducerWriteBack::NtStores => "nt-stores",
        };
        format!("{lane}/{write_back}")
    }
}

const UDMABUF_CACHE_LINES: Arm = Arm {
    lane: InputLane::Udmabuf,
    write_back: ProducerWriteBack::CacheLines,
};
const HOST_CACHE_LINES: Arm = Arm {
    lane: InputLane::HostPointer,
    write_back: ProducerWriteBack::CacheLines,
};
const HOST_NONE: Arm = Arm {
    lane: InputLane::HostPointer,
    write_back: ProducerWriteBack::None,
};
const UDMABUF_NONE: Arm = Arm {
    lane: InputLane::Udmabuf,
    write_back: ProducerWriteBack::None,
};

/// The arms, in report order: the two alternated ones first.
pub const ARMS: [Arm; 4] = [
    UDMABUF_CACHE_LINES,
    HOST_CACHE_LINES,
    HOST_NONE,
    UDMABUF_NONE,
];
/// The arms run `rounds` times, alternating, for each variant and mode.
const ALTERNATED: [Arm; 2] = [UDMABUF_CACHE_LINES, HOST_CACHE_LINES];
/// The arms run once after them.
const ONCE: [Arm; 2] = [HOST_NONE, UDMABUF_NONE];

/// Where and how the bench runs.
#[derive(Debug, Clone)]
pub struct S3Config {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    pub frames: u64,
    pub rounds: u64,
}

impl S3Config {
    /// Refuses a configuration the verdict could not judge.
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.rounds >= MIN_ROUNDS,
            "S3 alternates the lanes at least {MIN_ROUNDS} times; {} asked",
            self.rounds
        );
        self.arm_config(HOST_NONE).check()
    }

    /// The S1 configuration of `arm`.
    pub fn arm_config(&self, arm: Arm) -> S1Config {
        S1Config {
            render_minor: self.render_minor,
            udmabuf_device: self.udmabuf_device.clone(),
            drm_class_dir: self.drm_class_dir.clone(),
            frames: self.frames,
            write_back: arm.write_back,
            import_memory_type: ImportMemoryType::Lowest,
            unflushed_control: false,
            reimport_each_frame: false,
            lane: arm.lane,
        }
    }

    /// How many times `arm` runs each variant in each mode.
    pub fn rounds_of(&self, arm: Arm) -> u64 {
        if ALTERNATED.contains(&arm) {
            self.rounds
        } else {
            1
        }
    }
}

/// Everything S3 writes: one S1 report per arm, and the rule.
#[derive(Debug, Clone)]
pub struct S3Outcome {
    pub reports: Vec<(Arm, S1Report)>,
    pub rule: LaneRuleReport,
}

/// Runs the four arms on the device of `config.render_minor`, alternating
/// the cache-line arms, and applies the input half of the lane rule.
pub fn run_s3(config: &S3Config) -> Result<S3Outcome> {
    config.check()?;
    let before = Surroundings::read(&config.drm_class_dir, config.render_minor)?;
    let mut runs: Vec<Vec<RunReport>> = ARMS.iter().map(|_| Vec::new()).collect();
    let mut order = Vec::new();
    let (device, ledger) = {
        let instance = VulkanInstance::new()?;
        let device = ComputeDevice::open(&instance, config.render_minor)?;
        let udmabuf = UdmabufDevice::open(&config.udmabuf_device)?;
        for (index, variant) in (0u64..).zip(&VARIANTS) {
            for cache_mode in CACHE_MODES {
                let alternated =
                    (1..=config.rounds).flat_map(|round| ALTERNATED.map(|arm| (arm, round)));
                for (arm, round) in alternated.chain(ONCE.map(|arm| (arm, 1))) {
                    let run = run_one(
                        &device,
                        Some(&udmabuf),
                        index,
                        variant,
                        cache_mode,
                        &config.arm_config(arm),
                    );
                    order.push(format!(
                        "{} {} {} round {round}: {}",
                        order.len() + 1,
                        arm.label(),
                        run.name,
                        if run.pass { "PASS" } else { "FAIL" }
                    ));
                    let position = ARMS
                        .iter()
                        .position(|known| *known == arm)
                        .context("every scheduled arm is one of ARMS")?;
                    runs[position].push(run);
                }
            }
        }
        (device.facts().clone(), device.ledger())
    };
    let after = Surroundings::read(&config.drm_class_dir, config.render_minor)?;
    let reports: Vec<(Arm, S1Report)> = ARMS
        .iter()
        .zip(runs)
        .map(|(&arm, runs)| {
            let report = S1Report::new(
                &config.arm_config(arm),
                config.rounds_of(arm),
                device.clone(),
                before.clone(),
                after.clone(),
                runs,
                ledger.clone(),
            );
            (arm, report)
        })
        .collect();
    let rule = LaneRuleReport::new(config, &reports, order)?;
    Ok(S3Outcome { reports, rule })
}

/// The steady-state percentiles of `value` over every run of `runs` (frames
/// 0..SLOTS of each run excluded); `None` for no sample.
pub fn pooled(runs: &[RunReport], value: fn(&FrameRecord) -> Option<f64>) -> Option<Percentiles> {
    Percentiles::of(
        runs.iter()
            .flat_map(|run| &run.per_frame)
            .filter(|record| record.frame >= SLOTS as u64)
            .filter_map(value)
            .collect(),
    )
}

fn gpu_us(record: &FrameRecord) -> Option<f64> {
    record.gpu_us
}

fn wall_us(record: &FrameRecord) -> Option<f64> {
    Some(record.wall_us)
}

fn producer_us(record: &FrameRecord) -> Option<f64> {
    Some(record.encode_us + record.write_back_us.unwrap_or(0.0))
}

/// What the rule needs to know about one lane.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LaneStanding {
    pub lane: InputLane,
    /// It passes with no producer write-back.
    pub coherent: bool,
    /// It passes with cache-line write-back.
    pub passes_with_write_back: bool,
    /// The GPU p95 of its alternated cache-line runs, pooled, µs.
    pub gpu_p95_us: f64,
}

impl LaneStanding {
    fn takes_part(&self) -> bool {
        self.coherent || self.passes_with_write_back
    }
}

/// What decided the lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Decision {
    /// Neither lane passes in any mode: no lane.
    NoLanePasses,
    /// Only one lane passes in some mode.
    OnlyLaneThatPasses,
    /// Both pass; one of them without write-back, the other not.
    Coherency,
    /// Same coherency; the GPU p95 differ by more than the margin.
    GpuP95,
    /// Same coherency; the GPU p95 within the margin: udmabuf.
    Tie,
}

/// The input half of the lane rule. A standing with a GPU p95 that is not a
/// positive number refuses the decision (no samples to judge).
pub fn decide(
    udmabuf: &LaneStanding,
    host: &LaneStanding,
) -> Result<(Option<InputLane>, Decision)> {
    ensure!(
        udmabuf.lane == InputLane::Udmabuf && host.lane == InputLane::HostPointer,
        "the rule compares the udmabuf lane with the host-pointer lane"
    );
    for standing in [udmabuf, host] {
        ensure!(
            standing.gpu_p95_us.is_finite() && standing.gpu_p95_us > 0.0,
            "lane {:?} has no GPU p95 to compare ({})",
            standing.lane,
            standing.gpu_p95_us
        );
    }
    Ok(match (udmabuf.takes_part(), host.takes_part()) {
        (false, false) => (None, Decision::NoLanePasses),
        (true, false) => (Some(InputLane::Udmabuf), Decision::OnlyLaneThatPasses),
        (false, true) => (Some(InputLane::HostPointer), Decision::OnlyLaneThatPasses),
        (true, true) if udmabuf.coherent != host.coherent => {
            let coherent = if host.coherent { host } else { udmabuf };
            (Some(coherent.lane), Decision::Coherency)
        }
        (true, true) => {
            let margin = TIE_MARGIN * udmabuf.gpu_p95_us;
            if host.gpu_p95_us < udmabuf.gpu_p95_us - margin {
                (Some(InputLane::HostPointer), Decision::GpuP95)
            } else if host.gpu_p95_us > udmabuf.gpu_p95_us + margin {
                (Some(InputLane::Udmabuf), Decision::GpuP95)
            } else {
                (Some(InputLane::Udmabuf), Decision::Tie)
            }
        }
    })
}

/// One lane's evidence, pooled over its arms.
#[derive(Debug, Clone, Serialize)]
pub struct LaneEvidence {
    pub standing: LaneStanding,
    /// Runs and passing runs of its cache-line arm, then of its none arm.
    pub write_back_runs: [usize; 2],
    pub none_runs: [usize; 2],
    /// Steady-state percentiles of the cache-line arm (all rounds, variants
    /// and modes): GPU dispatch, submit-to-completion wall, producer.
    pub gpu_us: Percentiles,
    pub wall_us: Option<Percentiles>,
    pub producer_us: Option<Percentiles>,
    /// The same three of the none arm.
    pub none_gpu_us: Option<Percentiles>,
    pub none_wall_us: Option<Percentiles>,
    pub none_producer_us: Option<Percentiles>,
    /// The memory types its imports used, and whether any needed or used a
    /// dedicated allocation, over every run of both arms.
    pub import_memory_types: Vec<ImportMemory>,
    pub dedicated_required: bool,
    pub dedicated_used: bool,
}

/// One memory type an import used.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImportMemory {
    pub index: u32,
    pub flags: Vec<String>,
    pub handle_memory_type_bits: u32,
    pub buffer_memory_type_bits: u32,
}

impl LaneEvidence {
    /// Gathers a lane's evidence from its cache-line and none reports; a
    /// report with no run, or a cache-line arm with no GPU sample, is
    /// refused.
    fn gather(lane: InputLane, write_back: &S1Report, none: &S1Report) -> Result<Self> {
        for report in [write_back, none] {
            ensure!(
                !report.runs.is_empty() && report.lane == lane,
                "lane {lane:?} has an empty or foreign report"
            );
        }
        let Some(gpu) = pooled(&write_back.runs, gpu_us) else {
            bail!("lane {lane:?} has no GPU timestamp to compare");
        };
        let count = |report: &S1Report| {
            [
                report.runs.len(),
                report.runs.iter().filter(|run| run.pass).count(),
            ]
        };
        let imports = || {
            write_back
                .runs
                .iter()
                .chain(&none.runs)
                .flat_map(|run| &run.imports)
        };
        let mut import_memory_types: Vec<ImportMemory> = Vec::new();
        for facts in imports() {
            let memory = ImportMemory {
                index: facts.memory_type_index,
                flags: facts.memory_type_flags.clone(),
                handle_memory_type_bits: facts.handle_memory_type_bits,
                buffer_memory_type_bits: facts.buffer_memory_type_bits,
            };
            if !import_memory_types.contains(&memory) {
                import_memory_types.push(memory);
            }
        }
        Ok(Self {
            standing: LaneStanding {
                lane,
                coherent: none.pass,
                passes_with_write_back: write_back.pass,
                gpu_p95_us: gpu.p95,
            },
            write_back_runs: count(write_back),
            none_runs: count(none),
            gpu_us: gpu,
            wall_us: pooled(&write_back.runs, wall_us),
            producer_us: pooled(&write_back.runs, producer_us),
            none_gpu_us: pooled(&none.runs, gpu_us),
            none_wall_us: pooled(&none.runs, wall_us),
            none_producer_us: pooled(&none.runs, producer_us),
            import_memory_types,
            dedicated_required: imports().any(|facts| facts.dedicated_required),
            dedicated_used: imports().any(|facts| facts.dedicated_used),
        })
    }
}

/// The two lanes' alternated cache-line runs of one variant in one mode.
#[derive(Debug, Clone, Serialize)]
pub struct CaseComparison {
    pub name: String,
    pub cache_mode: CacheMode,
    /// GPU p95 of each round's run, µs.
    pub udmabuf_gpu_p95_us: Vec<f64>,
    pub host_pointer_gpu_p95_us: Vec<f64>,
    /// GPU percentiles over the rounds, pooled.
    pub udmabuf_gpu_us: Option<Percentiles>,
    pub host_pointer_gpu_us: Option<Percentiles>,
}

/// The input half of the lane rule, with its evidence.
#[derive(Debug, Clone, Serialize)]
pub struct LaneRuleReport {
    /// S3's input half passes: the host-pointer lane passes in at least one
    /// write-back mode (every run of every round), and the rule decided.
    pub pass: bool,
    pub half: &'static str,
    pub output_half: &'static str,
    pub chosen: Option<InputLane>,
    pub decided_by: Decision,
    pub rule: &'static str,
    pub tie_margin: f64,
    pub frames_per_run: u64,
    pub rounds: u64,
    /// minImportedHostPointerAlignment of the device, bytes.
    pub host_pointer_alignment: Option<u64>,
    pub udmabuf: LaneEvidence,
    pub host_pointer: LaneEvidence,
    pub cases: Vec<CaseComparison>,
    /// Every run in the order it ran.
    pub order: Vec<String>,
}

const RULE: &str = "a lane takes part if it passes in at least one write-back mode; coherency \
     first (passing with no write-back beats needing it); then the GPU p95 of the alternated \
     cache-line runs, the host-pointer lane winning only when more than the margin below udmabuf; \
     a tie goes to udmabuf";

impl LaneRuleReport {
    fn new(config: &S3Config, reports: &[(Arm, S1Report)], order: Vec<String>) -> Result<Self> {
        let report = |arm: Arm| {
            reports
                .iter()
                .find(|(known, _)| *known == arm)
                .map(|(_, report)| report)
                .ok_or_else(|| anyhow!("arm {} has no report", arm.label()))
        };
        let udmabuf_cache_lines = report(UDMABUF_CACHE_LINES)?;
        let host_cache_lines = report(HOST_CACHE_LINES)?;
        let udmabuf = LaneEvidence::gather(
            InputLane::Udmabuf,
            udmabuf_cache_lines,
            report(UDMABUF_NONE)?,
        )?;
        let host_pointer =
            LaneEvidence::gather(InputLane::HostPointer, host_cache_lines, report(HOST_NONE)?)?;
        let (chosen, decided_by) = decide(&udmabuf.standing, &host_pointer.standing)?;
        let cases = compare_cases(&udmabuf_cache_lines.runs, &host_cache_lines.runs);
        Ok(Self {
            pass: host_pointer.standing.takes_part() && chosen.is_some(),
            half: "input",
            output_half: "waits for S2 (O0a against O0b)",
            chosen,
            decided_by,
            rule: RULE,
            tie_margin: TIE_MARGIN,
            frames_per_run: config.frames,
            rounds: config.rounds,
            host_pointer_alignment: host_cache_lines.device.host_pointer_alignment,
            udmabuf,
            host_pointer,
            cases,
            order,
        })
    }
}

/// Pairs the two lanes' runs by variant and mode (run name).
fn compare_cases(udmabuf: &[RunReport], host: &[RunReport]) -> Vec<CaseComparison> {
    let mut cases: Vec<CaseComparison> = Vec::new();
    for run in udmabuf {
        if cases.iter().any(|case| case.name == run.name) {
            continue;
        }
        let of = |runs: &[RunReport]| -> Vec<RunReport> {
            runs.iter()
                .filter(|other| other.name == run.name)
                .cloned()
                .collect()
        };
        let (udmabuf_runs, host_runs) = (of(udmabuf), of(host));
        let p95s = |runs: &[RunReport]| {
            runs.iter()
                .filter_map(|run| run.timings.gpu_us.as_ref().map(|gpu| gpu.p95))
                .collect()
        };
        cases.push(CaseComparison {
            name: run.name.clone(),
            cache_mode: run.cache_mode,
            udmabuf_gpu_p95_us: p95s(&udmabuf_runs),
            host_pointer_gpu_p95_us: p95s(&host_runs),
            udmabuf_gpu_us: pooled(&udmabuf_runs, gpu_us),
            host_pointer_gpu_us: pooled(&host_runs, gpu_us),
        });
    }
    cases
}

#[cfg(test)]
mod tests {
    use super::*;

    fn standing(lane: InputLane, coherent: bool, with_write_back: bool, p95: f64) -> LaneStanding {
        LaneStanding {
            lane,
            coherent,
            passes_with_write_back: with_write_back,
            gpu_p95_us: p95,
        }
    }

    fn udmabuf(coherent: bool, with_write_back: bool, p95: f64) -> LaneStanding {
        standing(InputLane::Udmabuf, coherent, with_write_back, p95)
    }

    fn host(coherent: bool, with_write_back: bool, p95: f64) -> LaneStanding {
        standing(InputLane::HostPointer, coherent, with_write_back, p95)
    }

    #[test]
    fn coherency_comes_before_the_p95() {
        // The host lane is coherent, udmabuf needs write-back: host wins even
        // when slower.
        assert_eq!(
            decide(&udmabuf(false, true, 500.0), &host(true, true, 900.0)).unwrap(),
            (Some(InputLane::HostPointer), Decision::Coherency)
        );
        assert_eq!(
            decide(&udmabuf(true, true, 900.0), &host(false, true, 500.0)).unwrap(),
            (Some(InputLane::Udmabuf), Decision::Coherency)
        );
    }

    #[test]
    fn the_p95_decides_between_equally_coherent_lanes() {
        assert_eq!(
            decide(&udmabuf(false, true, 1000.0), &host(false, true, 940.0)).unwrap(),
            (Some(InputLane::HostPointer), Decision::GpuP95)
        );
        assert_eq!(
            decide(&udmabuf(true, true, 1000.0), &host(true, true, 1060.0)).unwrap(),
            (Some(InputLane::Udmabuf), Decision::GpuP95)
        );
    }

    #[test]
    fn a_tie_within_the_margin_goes_to_udmabuf() {
        for host_p95 in [950.0, 960.0, 1000.0, 1040.0, 1050.0] {
            assert_eq!(
                decide(&udmabuf(false, true, 1000.0), &host(false, true, host_p95)).unwrap(),
                (Some(InputLane::Udmabuf), Decision::Tie),
                "{host_p95}"
            );
        }
    }

    #[test]
    fn a_lane_that_never_passes_takes_no_part() {
        assert_eq!(
            decide(&udmabuf(false, false, 100.0), &host(false, true, 900.0)).unwrap(),
            (Some(InputLane::HostPointer), Decision::OnlyLaneThatPasses)
        );
        assert_eq!(
            decide(&udmabuf(false, true, 900.0), &host(false, false, 100.0)).unwrap(),
            (Some(InputLane::Udmabuf), Decision::OnlyLaneThatPasses)
        );
        assert_eq!(
            decide(&udmabuf(false, false, 100.0), &host(false, false, 100.0)).unwrap(),
            (None, Decision::NoLanePasses)
        );
    }

    #[test]
    fn the_rule_refuses_missing_or_swapped_evidence() {
        assert!(decide(&udmabuf(false, true, 0.0), &host(true, true, 500.0)).is_err());
        assert!(decide(&udmabuf(false, true, f64::NAN), &host(true, true, 500.0)).is_err());
        assert!(decide(&host(true, true, 500.0), &udmabuf(false, true, 500.0)).is_err());
    }

    #[test]
    fn the_arms_alternate_and_name_their_files() {
        let names: Vec<String> = ARMS.iter().map(Arm::file_name).collect();
        assert_eq!(
            names,
            [
                "s3-udmabuf-cache-lines.json",
                "s3-host-cache-lines.json",
                "s3-host-none.json",
                "s3-udmabuf-none.json"
            ]
        );
        assert_eq!(ALTERNATED[0].lane, InputLane::Udmabuf);
        assert_eq!(ALTERNATED[1].lane, InputLane::HostPointer);
        assert!(ALTERNATED
            .iter()
            .all(|arm| arm.write_back == ProducerWriteBack::CacheLines));
        assert!(ONCE
            .iter()
            .all(|arm| arm.write_back == ProducerWriteBack::None));
    }

    fn config(frames: u64, rounds: u64) -> S3Config {
        S3Config {
            render_minor: RenderMinor::FIRST,
            udmabuf_device: PathBuf::from("/nonexistent"),
            drm_class_dir: PathBuf::from("/nonexistent"),
            frames,
            rounds,
        }
    }

    #[test]
    fn too_few_rounds_or_frames_are_refused() {
        assert!(config(300, DEFAULT_ROUNDS).check().is_ok());
        assert!(config(300, 1).check().is_err());
        assert!(config(300, 0).check().is_err());
        assert!(config(0, DEFAULT_ROUNDS).check().is_err());
        let config = config(300, 3);
        assert_eq!(config.rounds_of(HOST_CACHE_LINES), 3);
        assert_eq!(config.rounds_of(HOST_NONE), 1);
        let arm = config.arm_config(HOST_NONE);
        assert_eq!(arm.lane, InputLane::HostPointer);
        assert_eq!(arm.write_back, ProducerWriteBack::None);
        assert!(!arm.unflushed_control && !arm.reimport_each_frame);
    }

    fn record(frame: u64, gpu: f64) -> FrameRecord {
        FrameRecord {
            frame,
            slot: 0,
            setup_us: None,
            encode_us: 10.0,
            write_back_us: Some(1.0),
            wall_us: gpu + 100.0,
            gpu_us: Some(gpu),
            written_back_lines: [0, 0],
            mismatched_inside: 0,
            mismatched_outside: 0,
            control: false,
        }
    }

    #[test]
    fn pooling_leaves_the_first_round_out() {
        let context = crate::s1::RunContext {
            gpu_frequency_mhz: Default::default(),
            loadavg: None,
        };
        let mut run = RunReport::new(
            InputLane::HostPointer,
            &VARIANTS[0],
            CacheMode::Cold,
            8,
            context,
        );
        run.per_frame = (0..8).map(|frame| record(frame, frame as f64)).collect();
        let gpu = pooled(std::slice::from_ref(&run), gpu_us).unwrap();
        assert_eq!(gpu.samples, 8 - SLOTS);
        assert_eq!(gpu.max, 7.0);
        assert_eq!(
            pooled(std::slice::from_ref(&run), producer_us).unwrap().p50,
            11.0
        );
        run.per_frame.truncate(SLOTS);
        assert!(pooled(&[run], gpu_us).is_none(), "no steady frame");
        assert!(pooled(&[], gpu_us).is_none());
    }
}
