//! `hyprnux-camera-stack-tool`: the S0 probe, the S1, S3, S4, S5, S6, S7 and
//! S9 benches and the X8 reverse bench of the camera stack's GPU path, and
//! the ISP's quality bench on synthetic scenes.
//!
//! ```text
//! hyprnux-camera-stack-tool probe [--out FILE] [--render-minor N]
//! hyprnux-camera-stack-tool s1 --out FILE [--frames N] [--render-minor N]
//!     [--lane udmabuf|host-pointer]
//!     [--write-back none|cache-lines|even-half|nt-stores]
//!     [--import-memory-type lowest|N] [--unflushed-control]
//!     [--reimport-each-frame]
//! hyprnux-camera-stack-tool s3 --out-dir DIR [--frames N] [--rounds N]
//!     [--render-minor N]
//! hyprnux-camera-stack-tool x8 --out FILE [--frames N] [--render-minor N]
//!     [--import-memory-type lowest|N]
//! hyprnux-camera-stack-tool s4 --out FILE [--iterations N] [--render-minor N]
//! hyprnux-camera-stack-tool s5 --out FILE [--frames N] [--render-minor N]
//!     [--cpu N]
//! hyprnux-camera-stack-tool s6 --out FILE [--rounds N] [--render-minor N]
//!     [--cpu N]
//! hyprnux-camera-stack-tool s7 --out-dir DIR
//! hyprnux-camera-stack-tool s7-arm --out FILE [--render-minor N]
//!     [--pci-address A] [--lane udmabuf|host-pointer]
//!     [--write-back none|cache-lines|even-half|nt-stores] [--rule-only]
//! hyprnux-camera-stack-tool s9 --out FILE
//! hyprnux-camera-stack-tool isp-quality --out-dir DIR [--frames PAIRS]
//!     [--sections NAME,...] [--temporal-variant doc|local3x3|both]
//!     [--isp-lane cpu|gpu] [--render-minor N] [--p1-seed-state]
//! hyprnux-camera-stack-tool isp-sensor --out-dir DIR [--render-minor N]
//!     [--cpu N]
//! hyprnux-camera-stack-tool isp-output --out-dir DIR [--render-minor N]
//!     [--cpu N] [--sections NAME,...] [--p1-seed-state] [--front passes|sense]
//!     [--map-density N]
//! hyprnux-camera-stack-tool isp-adapter --out-dir DIR
//! hyprnux-camera-stack-tool isp-adapter-arm --out-dir DIR
//! hyprnux-camera-stack-tool isp-floor --out-dir DIR --variants SET[,SET...] (research; see isp_floor.rs)
//! hyprnux-camera-stack-tool isp-render (--raw FILE... [--layout packed10:STRIDE|u16:7744] | --synthetic N)
//!     --size full|1080p|720p --treatment light|balanced|full --out DIR (see isp_render.rs)
//! hyprnux-camera-stack-tool isp-render [--raw FILE... | --synthetic N] --size full|1080p|720p
//!     --daemon-path [--preset NAME | --settings FILE] [--data-dir DIR] --out DIR
//!     (the daemon's own path; see isp_route.rs)
//! hyprnux-camera-stack-tool isp-render --daemon-path --plan-only [--sensor NAME] --size
//!     full|1080p|720p [--preset NAME | --settings FILE] [--data-dir DIR] --out DIR
//! hyprnux-camera-stack-tool gt-clock --render-minor N --cpu N
//! hyprnux-camera-stack-tool settings [--json] [--sensor NAME] [--data-dir DIR] [--config-dir DIR]
//! hyprnux-camera-stack-tool settings --check FILE
//! hyprnux-camera-stack-tool settings provider
//! hyprnux-camera-stack-tool sensor-file SENSOR [--data-dir DIR] [--state-dir DIR]
//! hyprnux-camera-stack-tool sensor-file SENSOR --defaults FILE [--data-dir DIR]
//! hyprnux-camera-stack-tool sensor-file --config FILE --kelvin K
//! hyprnux-camera-stack-tool graph-check FILE [--data-dir DIR]
//! ```
//!
//! `graph-check` says in one line whether the stack serves a recorded camera
//! graph (the `media-ctl -p` of each `/dev/media*`, end to end) or why not
//! (`graph_check.rs`); exit status 0 served, 1 refused.
//!
//! `sensor-file` prints a tester's starting `sensors/<sensor>.toml`, each
//! value commented with its source (`sensor_file.rs`); with `--defaults FILE`
//! it prints the keys of a tuned settings file that differ from the common
//! defaults as a `sensor-defaults/<sensor>.toml`; with `--config FILE
//! --kelvin K` it prints the `ccm-fallback-kelvin` and `ccm-K` lines of the
//! colour a `config.toml` sets (`matrix`, the six `mix-*`). `settings --sensor NAME`
//! shows the settings of a camera with that sensor, its defaults file
//! included; without it, `settings` takes the sensor the daemon serves.
//!
//! `gt-clock` is the clock sampler `isp-output` runs beside its timed
//! streams: it reads the GT's actual clock every few milliseconds off CPU N
//! until its stdin closes, then writes its cost and the reads to stdout.
//!
//! `probe` writes its JSON report to FILE or to stdout; `s1`, `x8`, `s4`, `s5`
//! and `s6` write theirs to FILE (`s4`, `s5` and `s6` refuse an existing one;
//! `s6` also writes every frame to `<stem>-frames.tsv` beside it, which must
//! not exist either); `s3` writes one report per arm and `s3-lane-rule.json`
//! into DIR, which must exist. `s7` runs itself as `s7-arm` once per arm and
//! writes every arm's report, loader log and sums, and `s7-report.json`, into
//! DIR, which must exist and hold none of them; `s7-arm` (S7's child, whose
//! `--render-minor` and `--pci-address` are the adapter rule's filter, with
//! no filter by default) refuses an existing FILE. `s9` writes its report to
//! FILE, which must not exist, and runs only with VK_ICD_FILENAMES naming the
//! Intel ICD alone. `isp-quality` runs the ISP's CPU lane on synthetic scenes
//! and writes `isp-quality.json` and `p7-equivalence.json` into DIR, which it
//! creates and which must not exist; `--frames` is P7's frame pairs per scene
//! (36 by default, no fewer); `--sections` runs only the named sections
//! (for tuning: such a partial run never passes); `--temporal-variant` picks
//! the S6 motion test P12 runs (`doc` by default; `both` runs the two and
//! reports them side by side); `--isp-lane gpu` runs every section on the
//! GPU ISP pass of `--render-minor` (renderD128 by default), each frame
//! judged against the CPU lane (P1), the indicators read from the GPU's
//! output; `--p1-seed-state` (GPU lane only) starts each temporal stream's
//! GPU frame from the CPU's state, so P1 judges one frame's arithmetic and
//! not the stream's history. `isp-sensor` runs the sensor domain (S1-S4)
//! on the GPU against the CPU reference and times it through S6's harness;
//! it creates DIR, which must not exist, and writes `isp-sensor.json` and
//! `isp-sensor-frames.tsv` into it. `isp-output` does the same for the
//! ISP pass (S1-S8), its output judged with P1's tolerance, and writes
//! `isp-output.json` and `isp-output-frames.tsv` into DIR, which it creates
//! and which must not exist; `--sections` runs only the named sections (a
//! partial run never passes); `--map-density N` puts each defect of
//! the static map N times (a scaling run of the sense fix-up).
//! `isp-adapter` (P8 with the ISP) runs itself
//! as `isp-adapter-arm` once with VK_ICD_FILENAMES naming the Intel ICD and
//! once with no loader variable, and writes each arm's directory and log
//! and `isp-adapter.json` into DIR, which it creates and which must not
//! exist; `isp-adapter-arm` creates its DIR, which must not exist, and
//! writes its ISP outputs and `isp-adapter-arm.json` into it. Each prints a
//! short
//! summary on stderr and exits
//! with 0 on PASS (for `x8`: a valid bench; for `s5`: valid runs, whatever
//! C3's verdict; for `s6`: its four conditions in every stream, the bracket,
//! the calibration comparison and the subgroup check recorded, P5 and P16
//! not evaluated), 1 on FAIL
//! and 2 when it could not run.

#![forbid(unsafe_code)]

use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use anyhow::{bail, ensure, Context, Result};
use hyprnux_camera_stack_gpu::{
    run_probe, AdapterFilter, ImportMemoryType, PciAddress, ProbeConfig, RenderMinor, DRM_CLASS_DIR,
};
use hyprnux_camera_stack_isp::TemporalVariant;
use hyprnux_camera_stack_tool::isp_adapter::{
    run_arm as run_adapter_arm, run_isp_adapter, ARM_REPORT_NAME, REPORT_NAME as ADAPTER_REPORT,
};
use hyprnux_camera_stack_tool::isp_output::{
    run_isp_output, OutputBenchConfig, FRAMES_NAME as OUTPUT_FRAMES, REPORT_NAME as OUTPUT_REPORT,
};
use hyprnux_camera_stack_tool::isp_quality::{
    run_isp_quality, GpuTarget, QualityConfig, DEFAULT_PAIRS, EQUIVALENCE_NAME,
    REPORT_NAME as QUALITY_REPORT,
};
use hyprnux_camera_stack_tool::isp_sensor::{
    run_isp_sensor, SensorBenchConfig, FRAMES_NAME as SENSOR_FRAMES, REPORT_NAME as SENSOR_REPORT,
};
use hyprnux_camera_stack_tool::ledger::run_clock_sampler;
use hyprnux_camera_stack_tool::s1::{
    run_s1, InputLane, ProducerWriteBack, RunReport, S1Config, DEFAULT_FRAMES,
};
use hyprnux_camera_stack_tool::s3::{run_s3, S3Config, DEFAULT_ROUNDS};
use hyprnux_camera_stack_tool::s4::{lane_name, run_s4, S4Config, DEFAULT_ITERATIONS};
use hyprnux_camera_stack_tool::s5::{method_name, run_s5, S5Config, CPU_SYS_DIR, DEFAULT_CPU};
use hyprnux_camera_stack_tool::s6::{
    frames_path, frames_tsv, packing_name, run_s6, S6Config, SubgroupChoice,
    DEFAULT_ROUNDS as S6_DEFAULT_ROUNDS,
};
use hyprnux_camera_stack_tool::s7::{run_arm, run_s7, ArmConfig, S7Config, REPORT_NAME};
use hyprnux_camera_stack_tool::s9::{run_s9, S9Config};
use hyprnux_camera_stack_tool::x8::{run_x8, X8Config};
use hyprnux_camera_stack_tool::{DEFAULT_RENDER_MINOR, PROBE_UDMABUF_BYTES};
use hyprnux_camera_stack_uapi::UDMABUF_DEVICE;
use serde::Serialize;

const USAGE: &str = "usage:
  hyprnux-camera-stack-tool probe [--out FILE] [--render-minor N]
  hyprnux-camera-stack-tool s1 --out FILE [--frames N] [--render-minor N]
      [--lane udmabuf|host-pointer]
      [--write-back none|cache-lines|even-half|nt-stores]
      [--import-memory-type lowest|N] [--unflushed-control]
      [--reimport-each-frame]
  hyprnux-camera-stack-tool s3 --out-dir DIR [--frames N] [--rounds N]
      [--render-minor N]
  hyprnux-camera-stack-tool x8 --out FILE [--frames N] [--render-minor N]
      [--import-memory-type lowest|N]
  hyprnux-camera-stack-tool s4 --out FILE [--iterations N] [--render-minor N]
  hyprnux-camera-stack-tool s5 --out FILE [--frames N] [--render-minor N]
      [--cpu N]
  hyprnux-camera-stack-tool s6 --out FILE [--rounds N] [--render-minor N]
      [--cpu N]
  hyprnux-camera-stack-tool s7 --out-dir DIR
  hyprnux-camera-stack-tool s7-arm --out FILE [--render-minor N]
      [--pci-address A] [--lane udmabuf|host-pointer]
      [--write-back none|cache-lines|even-half|nt-stores] [--rule-only]
  hyprnux-camera-stack-tool s9 --out FILE
  hyprnux-camera-stack-tool isp-quality --out-dir DIR [--frames PAIRS]
      [--sections NAME,...] [--temporal-variant doc|local3x3|both]
      [--isp-lane cpu|gpu] [--render-minor N] [--p1-seed-state]
  hyprnux-camera-stack-tool isp-sensor --out-dir DIR [--render-minor N]
      [--cpu N]
  hyprnux-camera-stack-tool isp-output --out-dir DIR [--render-minor N]
      [--cpu N] [--sections NAME,...] [--p1-seed-state] [--map-density N]
  hyprnux-camera-stack-tool isp-adapter --out-dir DIR
  hyprnux-camera-stack-tool isp-adapter-arm --out-dir DIR
  hyprnux-camera-stack-tool isp-floor --out-dir DIR --variants SET[,SET...] [--period-ns N] [--warm-up N] [--frames N] [--framelog FILE] [--check-rows N] [--cpu N]
  hyprnux-camera-stack-tool isp-render (--raw FILE [--raw FILE...] [--layout packed10:STRIDE|u16:7744] | --synthetic N)
      --size full|1080p|720p --treatment light|balanced|full --out DIR [--detail smooth|natural|sharp]
      [--temporal on|off] [--variants K+K] [--wb R,Gr,Gb,B] [--ccm 9|12 numbers] [--gain G] [--noise A,B]
      [--repeat N] [--no-check] [--flat-metrics] [--write-rgb]
      [--scene texture|chart|marks|ramp|flat] [--no-noise] [--p8-tables] (the last three with --synthetic)
      [--light K] [--patch-level X] (synthetic chart or flat) [--brightness EV] [--contrast C] [--gamma G]
      [--saturation S] [--lift auto|off|GAIN] [--shoulder KNEE_EV[,firm|gentle]]
      [--daemon-look] (the shipped look, instead of the look options)
      [--preset NAME | --settings FILE] [--data-dir DIR] (the settings the camera reads, instead of
      the look options; needs --data-dir outside an install)
      [--synthetic-gain max|middle|min] [--texture LOW,HIGH]
      [--pattern on|off|neutral]
      [--daemon-path] (the path the daemon would take, from the settings: no --treatment, --detail,
      --temporal, --variants, --pattern, --noise, --p8-tables, --daemon-look, --ccm or look option)
      [--plan-only [--sensor NAME]] (with --daemon-path: the route in render.json, no GPU, no image;
      with --size, --preset/--settings, --data-dir and --out only; --sensor names another sensor file)
  hyprnux-camera-stack-tool gt-clock --render-minor N --cpu N
  hyprnux-camera-stack-tool settings [--json] [--sensor NAME] [--data-dir DIR] [--config-dir DIR]
  hyprnux-camera-stack-tool settings --check FILE
  hyprnux-camera-stack-tool settings provider
  hyprnux-camera-stack-tool sensor-file SENSOR [--data-dir DIR] [--state-dir DIR]
  hyprnux-camera-stack-tool sensor-file SENSOR --defaults FILE [--data-dir DIR]
  hyprnux-camera-stack-tool sensor-file --config FILE --kelvin K
  hyprnux-camera-stack-tool graph-check FILE [--data-dir DIR]";

fn main() -> ExitCode {
    // `settings` reads files only and gives its own exit statuses (65, 66).
    if std::env::args().nth(1).as_deref() == Some("settings") {
        // `settings provider`: the Camera page's provider (Settings' protocol 1).
        if std::env::args().nth(2).as_deref() == Some("provider") {
            return hyprnux_camera_stack_tool::provider::main();
        }
        return hyprnux_camera_stack_tool::settings::main(std::env::args().skip(2));
    }
    // `sensor-file` reads files only, with the same exit statuses.
    if std::env::args().nth(1).as_deref() == Some("sensor-file") {
        return hyprnux_camera_stack_tool::sensor_file::main(std::env::args().skip(2));
    }
    // `graph-check` reads a recorded graph and the description files only.
    if std::env::args().nth(1).as_deref() == Some("graph-check") {
        return hyprnux_camera_stack_tool::graph_check::main(std::env::args().skip(2));
    }
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(1),
        Err(error) => {
            eprintln!("error: {error:#}");
            ExitCode::from(2)
        }
    }
}

/// The parsed options; each command accepts a subset.
#[derive(Debug, Default)]
struct Options {
    out: Option<PathBuf>,
    out_dir: Option<PathBuf>,
    frames: Option<u64>,
    rounds: Option<u64>,
    iterations: Option<u64>,
    cpu: Option<usize>,
    render_minor: Option<RenderMinor>,
    pci_address: Option<PciAddress>,
    lane: Option<InputLane>,
    write_back: Option<ProducerWriteBack>,
    import_memory_type: Option<ImportMemoryType>,
    unflushed_control: bool,
    reimport_each_frame: bool,
    rule_only: bool,
    sections: Option<Vec<String>>,
    temporal_variants: Option<Vec<TemporalVariant>>,
    gpu_lane: Option<bool>,
    p1_seed_state: bool,
    map_density: Option<u32>,
}

impl Options {
    fn parse(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut options = Self::default();
        while let Some(arg) = args.next() {
            let mut value = || {
                args.next()
                    .with_context(|| format!("{arg} needs a value\n{USAGE}"))
            };
            match arg.as_str() {
                "--out" => options.out = Some(PathBuf::from(value()?)),
                "--out-dir" => options.out_dir = Some(PathBuf::from(value()?)),
                "--frames" => options.frames = Some(value()?.parse().context("--frames")?),
                "--rounds" => options.rounds = Some(value()?.parse().context("--rounds")?),
                "--iterations" => {
                    options.iterations = Some(value()?.parse().context("--iterations")?);
                }
                "--cpu" => options.cpu = Some(value()?.parse().context("--cpu")?),
                "--lane" => {
                    options.lane = Some(match value()?.as_str() {
                        "udmabuf" => InputLane::Udmabuf,
                        "host-pointer" => InputLane::HostPointer,
                        other => bail!("--lane takes udmabuf or host-pointer, not {other}"),
                    });
                }
                "--render-minor" => {
                    let minor: i64 = value()?.parse().context("--render-minor")?;
                    options.render_minor = Some(RenderMinor::new(minor)?);
                }
                "--pci-address" => {
                    options.pci_address = Some(PciAddress::parse(&value()?)?);
                }
                "--write-back" => {
                    options.write_back = Some(match value()?.as_str() {
                        "none" => ProducerWriteBack::None,
                        "cache-lines" => ProducerWriteBack::CacheLines,
                        "even-half" => ProducerWriteBack::EvenHalf,
                        "nt-stores" => ProducerWriteBack::NtStores,
                        other => bail!(
                            "--write-back takes none, cache-lines, even-half or nt-stores, not \
                             {other}"
                        ),
                    });
                }
                "--import-memory-type" => {
                    options.import_memory_type = Some(match value()?.as_str() {
                        "lowest" => ImportMemoryType::Lowest,
                        index => {
                            ImportMemoryType::Index(index.parse().context("--import-memory-type")?)
                        }
                    });
                }
                "--unflushed-control" => options.unflushed_control = true,
                "--reimport-each-frame" => options.reimport_each_frame = true,
                "--rule-only" => options.rule_only = true,
                "--p1-seed-state" => options.p1_seed_state = true,
                "--map-density" => {
                    let n: u32 = value()?.parse().context("--map-density")?;
                    ensure!(n > 0, "--map-density takes 1 or more");
                    options.map_density = Some(n);
                }
                "--isp-lane" => {
                    options.gpu_lane = Some(match value()?.as_str() {
                        "cpu" => false,
                        "gpu" => true,
                        other => bail!("--isp-lane takes cpu or gpu, not {other}"),
                    });
                }
                "--sections" => {
                    options.sections = Some(value()?.split(',').map(str::to_owned).collect());
                }
                "--temporal-variant" => {
                    let name = value()?;
                    options.temporal_variants = Some(if name == "both" {
                        TemporalVariant::ALL.to_vec()
                    } else {
                        match TemporalVariant::ALL.into_iter().find(|v| v.name() == name) {
                            Some(variant) => vec![variant],
                            None => {
                                bail!("--temporal-variant takes doc, local3x3 or both, not {name}")
                            }
                        }
                    });
                }
                other => bail!("unknown argument {other}\n{USAGE}"),
            }
        }
        Ok(options)
    }

    /// The options given, by name.
    fn given(&self) -> Vec<&'static str> {
        [
            ("--out", self.out.is_some()),
            ("--out-dir", self.out_dir.is_some()),
            ("--sections", self.sections.is_some()),
            ("--temporal-variant", self.temporal_variants.is_some()),
            ("--isp-lane", self.gpu_lane.is_some()),
            ("--frames", self.frames.is_some()),
            ("--rounds", self.rounds.is_some()),
            ("--iterations", self.iterations.is_some()),
            ("--cpu", self.cpu.is_some()),
            ("--render-minor", self.render_minor.is_some()),
            ("--pci-address", self.pci_address.is_some()),
            ("--lane", self.lane.is_some()),
            ("--write-back", self.write_back.is_some()),
            ("--import-memory-type", self.import_memory_type.is_some()),
            ("--unflushed-control", self.unflushed_control),
            ("--reimport-each-frame", self.reimport_each_frame),
            ("--rule-only", self.rule_only),
            ("--p1-seed-state", self.p1_seed_state),
            ("--map-density", self.map_density.is_some()),
        ]
        .into_iter()
        .filter_map(|(name, given)| given.then_some(name))
        .collect()
    }

    /// Refuses the options `command` does not take.
    fn only(&self, command: &str, takes: &[&str]) -> Result<()> {
        let refused: Vec<&str> = self
            .given()
            .into_iter()
            .filter(|name| !takes.contains(name))
            .collect();
        if !refused.is_empty() {
            bail!("{command} does not take {}\n{USAGE}", refused.join(", "));
        }
        Ok(())
    }
}

const PROBE_OPTIONS: [&str; 2] = ["--out", "--render-minor"];
const S1_OPTIONS: [&str; 8] = [
    "--out",
    "--frames",
    "--render-minor",
    "--lane",
    "--write-back",
    "--import-memory-type",
    "--unflushed-control",
    "--reimport-each-frame",
];
const S3_OPTIONS: [&str; 4] = ["--out-dir", "--frames", "--rounds", "--render-minor"];
const X8_OPTIONS: [&str; 4] = [
    "--out",
    "--frames",
    "--render-minor",
    "--import-memory-type",
];
const S4_OPTIONS: [&str; 3] = ["--out", "--iterations", "--render-minor"];
const S5_OPTIONS: [&str; 4] = ["--out", "--frames", "--render-minor", "--cpu"];
const S6_OPTIONS: [&str; 4] = ["--out", "--rounds", "--render-minor", "--cpu"];
const S7_OPTIONS: [&str; 1] = ["--out-dir"];
const S7_ARM_OPTIONS: [&str; 6] = [
    "--out",
    "--render-minor",
    "--pci-address",
    "--lane",
    "--write-back",
    "--rule-only",
];
const S9_OPTIONS: [&str; 1] = ["--out"];
const ISP_QUALITY_OPTIONS: [&str; 7] = [
    "--out-dir",
    "--frames",
    "--sections",
    "--temporal-variant",
    "--isp-lane",
    "--render-minor",
    "--p1-seed-state",
];
const ISP_SENSOR_OPTIONS: [&str; 3] = ["--out-dir", "--render-minor", "--cpu"];
const ISP_OUTPUT_OPTIONS: [&str; 6] = [
    "--out-dir",
    "--render-minor",
    "--cpu",
    "--sections",
    "--p1-seed-state",
    "--map-density",
];
const ISP_ADAPTER_OPTIONS: [&str; 1] = ["--out-dir"];
const GT_CLOCK_OPTIONS: [&str; 2] = ["--render-minor", "--cpu"];

/// Runs the command; `Ok(true)` on PASS.
fn run() -> Result<bool> {
    let mut args = std::env::args().skip(1);
    let command = args.next().unwrap_or_default();
    match command.as_str() {
        "probe" => probe(Options::parse(args)?),
        "s1" => s1(Options::parse(args)?),
        "s3" => s3(Options::parse(args)?),
        "x8" => x8(Options::parse(args)?),
        "s4" => s4(Options::parse(args)?),
        "s5" => s5(Options::parse(args)?),
        "s6" => s6(Options::parse(args)?),
        "s7" => s7(Options::parse(args)?),
        "s7-arm" => s7_arm(Options::parse(args)?),
        "s9" => s9(Options::parse(args)?),
        "isp-quality" => isp_quality(Options::parse(args)?),
        "isp-sensor" => isp_sensor(Options::parse(args)?),
        "isp-output" => isp_output(Options::parse(args)?),
        "isp-adapter" => isp_adapter(Options::parse(args)?),
        "isp-floor" => hyprnux_camera_stack_tool::isp_floor::command(args),
        "isp-render" => hyprnux_camera_stack_tool::isp_render::command(args),
        "isp-adapter-arm" => isp_adapter_arm(Options::parse(args)?),
        "gt-clock" => gt_clock(Options::parse(args)?),
        "-h" | "--help" => {
            println!("{USAGE}");
            Ok(true)
        }
        _ => bail!("{USAGE}"),
    }
}

fn probe(options: Options) -> Result<bool> {
    options.only("probe", &PROBE_OPTIONS)?;
    let config = ProbeConfig {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: Path::new(UDMABUF_DEVICE),
        udmabuf_bytes: PROBE_UDMABUF_BYTES,
        drm_class_dir: Path::new(DRM_CLASS_DIR),
    };
    let report = run_probe(&config)?;
    match &options.out {
        Some(path) => write_json(path, &report)?,
        None => println!("{}", serde_json::to_string_pretty(&report)?),
    }
    for check in &report.verdict.checks {
        let state = if check.passed { "ok  " } else { "FAIL" };
        let gating = if check.gating { "" } else { " (recorded)" };
        eprintln!("{state} {}{gating}: {}", check.name, check.detail);
    }
    eprintln!("S0 {}", if report.verdict.pass { "PASS" } else { "FAIL" });
    Ok(report.verdict.pass)
}

fn s1(options: Options) -> Result<bool> {
    options.only("s1", &S1_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("s1 needs --out FILE\n{USAGE}");
    };
    let config = S1Config {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        frames: options.frames.unwrap_or(DEFAULT_FRAMES),
        write_back: options.write_back.unwrap_or(ProducerWriteBack::CacheLines),
        import_memory_type: options
            .import_memory_type
            .unwrap_or(ImportMemoryType::Lowest),
        unflushed_control: options.unflushed_control,
        reimport_each_frame: options.reimport_each_frame,
        lane: options.lane.unwrap_or(InputLane::Udmabuf),
    };
    let report = run_s1(&config)?;
    write_json(&out, &report)?;
    for run in &report.runs {
        print_run("", run);
    }
    eprintln!(
        "S1 {} on lane {:?} with producer write-back {:?} (report: {})",
        if report.pass { "PASS" } else { "FAIL" },
        report.lane,
        report.producer_write_back,
        out.display()
    );
    Ok(report.pass)
}

/// One line per run on stderr, after `prefix`.
fn print_run(prefix: &str, run: &RunReport) {
    let timings = &run.timings;
    let gpu = timings
        .gpu_us
        .as_ref()
        .map(|gpu| format!("gpu p50 {:.0} us p95 {:.0} us, ", gpu.p50, gpu.p95))
        .unwrap_or_default();
    let wall = timings
        .wall_us
        .as_ref()
        .map(|wall| format!("wall p50 {:.0} us p95 {:.0} us", wall.p50, wall.p95))
        .unwrap_or_default();
    let producer = timings
        .producer_us
        .as_ref()
        .map(|producer| format!(", producer p50 {:.0} us", producer.p50))
        .unwrap_or_default();
    let error = run
        .error
        .as_ref()
        .map(|error| format!(" error: {error}"))
        .unwrap_or_default();
    eprintln!(
        "{prefix}{} {}: frames {}/{} equal, lines {}/{}, controls {}/{}, imports {} of the lane \
         ({} other), frame-sized owned allocations {}, frame copies {}, {gpu}{wall}{producer}{error}",
        if run.pass { "PASS" } else { "FAIL" },
        run.name,
        run.frames_equal,
        run.frames,
        run.lines_equal,
        run.lines_compared,
        run.controls_detected,
        run.controls.len(),
        run.ledger_imports_of_lane_kind,
        run.ledger_imports_of_other_kind,
        run.frame_sized_owned_allocations,
        run.frame_copies,
    );
}

fn s3(options: Options) -> Result<bool> {
    options.only("s3", &S3_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("s3 needs --out-dir DIR\n{USAGE}");
    };
    if !out_dir.is_dir() {
        bail!("{} is not a directory", out_dir.display());
    }
    let config = S3Config {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        frames: options.frames.unwrap_or(DEFAULT_FRAMES),
        rounds: options.rounds.unwrap_or(DEFAULT_ROUNDS),
    };
    // Every name the bench writes must be free: earlier results stay.
    let mut paths: Vec<PathBuf> = hyprnux_camera_stack_tool::s3::ARMS
        .iter()
        .map(|arm| out_dir.join(arm.file_name()))
        .collect();
    let rule_path = out_dir.join("s3-lane-rule.json");
    paths.push(rule_path.clone());
    if let Some(taken) = paths.iter().find(|path| path.exists()) {
        bail!("{} exists; S3 never overwrites a result", taken.display());
    }
    let outcome = run_s3(&config)?;
    for (arm, report) in &outcome.reports {
        let path = out_dir.join(arm.file_name());
        write_json(&path, report)?;
        for run in &report.runs {
            print_run(&format!("{} ", arm.label()), run);
        }
        eprintln!(
            "{} {} ({} runs)",
            if report.pass { "PASS" } else { "FAIL" },
            path.display(),
            report.runs.len()
        );
    }
    let rule = &outcome.rule;
    write_json(&rule_path, rule)?;
    for evidence in [&rule.udmabuf, &rule.host_pointer] {
        let standing = &evidence.standing;
        eprintln!(
            "lane {:?}: coherent (passes with no write-back) {}, passes with cache-line \
             write-back {}, GPU p50 {:.0} p95 {:.0} p99 {:.0} us",
            standing.lane,
            standing.coherent,
            standing.passes_with_write_back,
            evidence.gpu_us.p50,
            evidence.gpu_us.p95,
            evidence.gpu_us.p99,
        );
    }
    eprintln!(
        "S3 input half {}: lane {:?}, decided by {:?} (output half waits for S2; rule: {})",
        if rule.pass { "PASS" } else { "FAIL" },
        rule.chosen,
        rule.decided_by,
        rule_path.display()
    );
    Ok(rule.pass)
}

fn x8(options: Options) -> Result<bool> {
    options.only("x8", &X8_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("x8 needs --out FILE\n{USAGE}");
    };
    let config = X8Config {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        frames: options
            .frames
            .unwrap_or(hyprnux_camera_stack_tool::x8::DEFAULT_FRAMES),
        import_memory_type: options
            .import_memory_type
            .unwrap_or(ImportMemoryType::Lowest),
    };
    let report = run_x8(&config)?;
    write_json(&out, &report)?;
    for run in &report.runs {
        let error = run
            .error
            .as_ref()
            .map(|error| format!(" error: {error}"))
            .unwrap_or_default();
        eprintln!(
            "{} {:?}: stale lines {} in {}/{} frames (steady {} in {}), sentinels {}{error}",
            run.size.name,
            run.arm,
            run.stale_lines_total,
            run.frames_with_stale,
            run.frames,
            run.steady_stale_lines,
            run.steady_frames_with_stale,
            run.sentinel_lines_total,
        );
    }
    eprintln!(
        "X8 {} (dirty-line hazard seen: {}; report: {})",
        if report.valid { "VALID" } else { "NOT VALID" },
        report.dirty_line_hazard_seen,
        out.display()
    );
    Ok(report.valid)
}

fn s4(options: Options) -> Result<bool> {
    options.only("s4", &S4_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("s4 needs --out FILE\n{USAGE}");
    };
    if out.exists() {
        bail!("{} exists; S4 never overwrites a result", out.display());
    }
    let config = S4Config {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        iterations: options.iterations.unwrap_or(DEFAULT_ITERATIONS),
    };
    let report = run_s4(&config)?;
    write_json(&out, &report)?;
    let long = report.shape.long;
    eprintln!(
        "long chain: {} words, {} rounds x {} dispatches; GPU p50 {:.2} ms, min {:.2} ms",
        long.count(),
        long.rounds(),
        long.dispatches(),
        report.readiness.gpu_ms.as_ref().map_or(0.0, |gpu| gpu.p50),
        report.readiness.min_gpu_ms.unwrap_or(0.0),
    );
    for lane in &report.ordering {
        let gap = |arm: &hyprnux_camera_stack_tool::s4::ArmSummary| {
            arm.writer_start_after_reader_end_us
                .as_ref()
                .map(|gap| format!("p50 {:.0} us", gap.p50))
                .unwrap_or_default()
        };
        eprintln!(
            "lane {}: semaphore W after R {}/{} ({}), control overlapped {}/{} ({}), fence on \
             the slot before our import {}/{}",
            lane_name(lane.lane),
            lane.semaphore.ordered,
            lane.semaphore.iterations,
            gap(&lane.semaphore),
            lane.control.overlapped,
            lane.control.iterations,
            gap(&lane.control),
            lane.semaphore.fence_on_slot_before_import + lane.control.fence_on_slot_before_import,
            lane.semaphore.iterations + lane.control.iterations,
        );
    }
    for gate in &report.gates {
        let state = if gate.pass { "ok  " } else { "FAIL" };
        eprintln!("{state} {}: {}", gate.name, gate.detail);
    }
    eprintln!(
        "S4 {} (report: {})",
        if report.pass { "PASS" } else { "FAIL" },
        out.display()
    );
    Ok(report.pass)
}

fn s5(options: Options) -> Result<bool> {
    options.only("s5", &S5_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("s5 needs --out FILE\n{USAGE}");
    };
    if out.exists() {
        bail!("{} exists; S5 never overwrites a result", out.display());
    }
    let config = S5Config {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        cpu_sys_dir: PathBuf::from(CPU_SYS_DIR),
        frames: options.frames.unwrap_or(DEFAULT_FRAMES),
        cpu: options.cpu.unwrap_or(DEFAULT_CPU),
    };
    let report = run_s5(&config)?;
    write_json(&out, &report)?;
    for run in &report.runs {
        let copy = run.timings.copy_us.as_ref();
        eprintln!(
            "{} {}: frames equal {}/{}, controls {}/{}, copies {}, copy p50 {:.0} us p95 {:.0} us \
             p99 {:.0} us, {:.1} GB/s at p50{}",
            if run.pass { "ok  " } else { "FAIL" },
            run.name,
            run.frames_equal,
            run.frames,
            run.controls_detected,
            run.controls.len(),
            run.frame_copies,
            copy.map_or(0.0, |copy| copy.p50),
            copy.map_or(0.0, |copy| copy.p95),
            copy.map_or(0.0, |copy| copy.p99),
            run.timings.gb_per_s_at_p50.unwrap_or(0.0),
            run.error
                .as_ref()
                .map(|error| format!(" ({error})"))
                .unwrap_or_default(),
        );
    }
    for gate in &report.gates {
        let state = if gate.pass { "ok  " } else { "FAIL" };
        eprintln!("{state} {}: {}", gate.name, gate.detail);
    }
    for row in &report.c3.rows {
        eprintln!(
            "C3 {}: cold p95 {:.3} ms, warm-cache p95 {:.3} ms",
            method_name(row.method),
            row.cold_p95_ms.unwrap_or(f64::NAN),
            row.warm_p95_ms.unwrap_or(f64::NAN),
        );
    }
    eprintln!(
        "C3 {} (method {}, p95 {:.3} ms, margin {:.3} ms)",
        if report.c3.allowed {
            "ALLOWED"
        } else {
            "REFUSED"
        },
        report.c3.method.map_or("-", method_name),
        report.c3.p95_ms.unwrap_or(f64::NAN),
        report.c3.margin_ms.unwrap_or(f64::NAN),
    );
    eprintln!(
        "S5 {} (report: {})",
        if report.pass { "PASS" } else { "FAIL" },
        out.display()
    );
    Ok(report.pass)
}

fn s6(options: Options) -> Result<bool> {
    options.only("s6", &S6_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("s6 needs --out FILE\n{USAGE}");
    };
    let frames = frames_path(&out)?;
    if let Some(taken) = [&out, &frames].into_iter().find(|path| path.exists()) {
        bail!("{} exists; S6 never overwrites a result", taken.display());
    }
    let config = S6Config {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        cpu_sys_dir: PathBuf::from(CPU_SYS_DIR),
        cpu: options.cpu.unwrap_or(DEFAULT_CPU),
        rounds: options.rounds.unwrap_or(S6_DEFAULT_ROUNDS),
    };
    let report = run_s6(&config)?;
    write_json(&out, &report)?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&frames)
        .with_context(|| format!("creating {}", frames.display()))?;
    file.write_all(frames_tsv(&report.streams).as_bytes())
        .with_context(|| format!("writing {}", frames.display()))?;
    let us = |value: Option<f64>| value.map_or("-".to_owned(), |value| format!("{value:.0}"));
    for stream in &report.streams {
        let timings = stream.timings.as_ref();
        let gpu = timings.and_then(|timings| timings.gpu_us.as_ref());
        let submit = timings.and_then(|timings| timings.submit_path_us.as_ref());
        let wall = timings.and_then(|timings| timings.wall_us.as_ref());
        let bracket = stream.checks.as_ref().map(|checks| &checks.bracket);
        eprintln!(
            "{} {}: GPU p50 {} p95 {} us, submit path p95 {} us, wall p95 {} us; bracket {} \
             frames outside ({} beyond the allowance), worst {} us{}",
            if stream.pass { "ok  " } else { "FAIL" },
            stream.name,
            us(gpu.map(|gpu| gpu.p50)),
            us(gpu.map(|gpu| gpu.p95)),
            us(submit.map(|submit| submit.p95)),
            us(wall.map(|wall| wall.p95)),
            bracket.map_or("-".to_owned(), |bracket| bracket.frames_outside.to_string()),
            bracket.map_or("-".to_owned(), |bracket| bracket
                .frames_outside_allowance
                .to_string()),
            us(bracket.and_then(|bracket| bracket.worst_excursion_us)),
            stream
                .error
                .as_ref()
                .map(|error| format!(" ({error})"))
                .unwrap_or_default(),
        );
    }
    for comparison in &report.subgroups.comparisons {
        let arms: Vec<String> = comparison
            .arms
            .iter()
            .map(|arm| {
                format!(
                    "{} {}",
                    arm.choice.label(),
                    us(arm.gpu_us.as_ref().map(|gpu| gpu.p50))
                )
            })
            .collect();
        eprintln!(
            "subgroups {} {}: GPU p50 {} us; winner {}",
            comparison.size,
            packing_name(comparison.packing),
            arms.join(", "),
            comparison
                .verdict
                .winner
                .map_or("-".to_owned(), SubgroupChoice::label)
        );
    }
    for row in &report.thresholds {
        eprintln!(
            "{} {}: {} (stand-in worst {} us against {} us)",
            row.criterion,
            row.measure,
            row.status,
            us(row.stand_in_worst_us),
            row.limit_us
        );
    }
    let calibration = &report.calibration;
    let p50 = |value: &Option<hyprnux_camera_stack_tool::s1::Percentiles>| {
        value
            .as_ref()
            .map_or("-".to_owned(), |value| format!("{:.1}", value.p50))
    };
    for (kind, set) in [
        ("idle", &calibration.idle),
        ("in-flight", &calibration.in_flight),
    ] {
        eprintln!(
            "calibration {kind}: {} sets of {}; median kept maxDeviation {} us, median offset \
             spread {} us; probe frames outside {}/{}, worst {} us",
            set.sets,
            calibration.samples_per_point,
            p50(&set.kept_max_deviation_us),
            p50(&set.offset_spread_us),
            set.probe_frames_outside,
            set.probe_frames,
            us(set.probe_frame_worst_excursion_us),
        );
    }
    eprintln!(
        "calibration: consecutive back-to-back points disagree by median {} us (max {} us); \
         in-flight vs idle median {} us; idle tighter {:?}, idle as accurate {:?}",
        p50(&calibration.consecutive_back_to_back_us),
        us(calibration
            .consecutive_back_to_back_us
            .as_ref()
            .map(|value| value.max)),
        p50(&calibration.pair_disagreement_us),
        calibration.idle_tighter,
        calibration.idle_as_accurate,
    );
    let bracket = &report.bracket;
    eprintln!(
        "recorded bracket: {}/{} frames outside in {} streams, {} beyond the allowance in {} \
         streams; worst {} us ({}, allowance {} us)",
        bracket.frames_outside,
        bracket.frames_checked,
        bracket.streams_with_frames_outside,
        bracket.frames_outside_allowance,
        bracket.streams_with_frames_outside_allowance,
        us(bracket.worst_excursion_us),
        bracket.worst_stream.as_deref().unwrap_or("-"),
        us(bracket.worst_allowance_us),
    );
    let check = &report.subgroup_check;
    eprintln!(
        "recorded {} {}: {}",
        if check.pass { "ok  " } else { "FAIL" },
        check.name,
        check.detail
    );
    for gate in &report.gates {
        let state = if gate.pass { "ok  " } else { "FAIL" };
        eprintln!("{state} {}: {}", gate.name, gate.detail);
    }
    eprintln!(
        "S6 {} (report: {}, frames: {})",
        if report.pass { "PASS" } else { "FAIL" },
        out.display(),
        frames.display()
    );
    Ok(report.pass)
}

fn s7(options: Options) -> Result<bool> {
    options.only("s7", &S7_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("s7 needs --out-dir DIR\n{USAGE}");
    };
    if !out_dir.is_dir() {
        bail!("{} is not a directory", out_dir.display());
    }
    let config = S7Config {
        out_dir: out_dir.clone(),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        executable: std::env::current_exe().context("finding this tool")?,
    };
    // run_s7 refuses to start when any file it writes, this one included,
    // exists.
    let report = run_s7(&config)?;
    let path = out_dir.join(REPORT_NAME);
    write_json(&path, &report)?;
    for comparison in &report.comparisons {
        eprintln!(
            "{} {} against {}: {:?} bytes of {}",
            if comparison.identical { "same" } else { "DIFF" },
            comparison.file,
            comparison.reference_file,
            comparison.bytes,
            comparison.expected_bytes
        );
    }
    for (kind, gates) in [("", &report.gates), (" (recorded)", &report.recorded)] {
        for gate in gates {
            let state = if gate.pass { "ok  " } else { "FAIL" };
            eprintln!("{state} {}{kind}: {}", gate.name, gate.detail);
        }
    }
    eprintln!(
        "S7 {} (report: {})",
        if report.pass { "PASS" } else { "FAIL" },
        path.display()
    );
    Ok(report.pass)
}

fn s7_arm(options: Options) -> Result<bool> {
    options.only("s7-arm", &S7_ARM_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("s7-arm needs --out FILE\n{USAGE}");
    };
    if out.exists() {
        bail!("{} exists; S7 never overwrites a result", out.display());
    }
    let config = ArmConfig {
        out: out.clone(),
        filter: AdapterFilter {
            render_minor: options.render_minor,
            pci_address: options.pci_address,
        },
        lane: options.lane.unwrap_or(InputLane::Udmabuf),
        write_back: options.write_back.unwrap_or(ProducerWriteBack::CacheLines),
        rule_only: options.rule_only,
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
    };
    let report = run_arm(&config)?;
    write_json(&out, &report)?;
    for run in &report.summary.runs {
        let outcome = match (&run.chosen, &run.refusal, &run.error) {
            (Some(chosen), _, _) => format!(
                "chose {} (renderD{}), run {}",
                chosen.name,
                chosen.render_minor.unwrap_or(0),
                match run.run_pass {
                    Some(true) => "PASS",
                    Some(false) => "FAIL",
                    None => "not run",
                }
            ),
            (None, Some(refusal), _) => format!("refused: {refusal}"),
            (None, None, Some(error)) => format!("error: {error}"),
            (None, None, None) => "nothing chosen".to_owned(),
        };
        eprintln!(
            "s7-arm {} {}: {outcome}",
            report.summary.filter, run.variant
        );
    }
    Ok(report.summary.pass)
}

fn s9(options: Options) -> Result<bool> {
    options.only("s9", &S9_OPTIONS)?;
    let Some(out) = options.out else {
        bail!("s9 needs --out FILE\n{USAGE}");
    };
    if out.exists() {
        bail!("{} exists; S9 never overwrites a result", out.display());
    }
    let config = S9Config {
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
    };
    let report = run_s9(&config)?;
    write_json(&out, &report)?;
    let ms = |value: Option<&hyprnux_camera_stack_tool::s1::Percentiles>| {
        value.map_or("-".to_owned(), |value| {
            format!("p50 {:.1} max {:.1}", value.p50, value.max)
        })
    };
    let summary = &report.summary;
    eprintln!(
        "recovery (loss to next frame, ms): recreate {}, L2 {}; rule on recreation {}, rebuild {}, \
         teardown {}",
        ms(summary.recreate_loss_to_next_frame_ms.as_ref()),
        ms(summary.l2_loss_to_next_frame_ms.as_ref()),
        ms(summary.recreate_rule_ms.as_ref()),
        ms(summary.recreate_rebuild_ms.as_ref()),
        ms(summary.lost_teardown_ms.as_ref()),
    );
    for (kind, gates) in [("", &report.gates), (" (recorded)", &report.recorded)] {
        for gate in gates {
            let state = if gate.pass { "ok  " } else { "FAIL" };
            eprintln!("{state} {}{kind}: {}", gate.name, gate.detail);
        }
    }
    eprintln!(
        "S9 {} (report: {})",
        if report.pass { "PASS" } else { "FAIL" },
        out.display()
    );
    Ok(report.pass)
}

fn isp_quality(options: Options) -> Result<bool> {
    options.only("isp-quality", &ISP_QUALITY_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("isp-quality needs --out-dir DIR\n{USAGE}");
    };
    let pairs = match options.frames {
        Some(n) => u32::try_from(n).context("--frames")?,
        None => DEFAULT_PAIRS,
    };
    let report = run_isp_quality(&QualityConfig {
        out_dir: out_dir.clone(),
        pairs,
        sections: options.sections,
        temporal_variants: options
            .temporal_variants
            .unwrap_or_else(|| vec![TemporalVariant::Doc]),
        gpu: match (options.gpu_lane, options.render_minor) {
            (Some(true), minor) => Some(GpuTarget {
                render_minor: minor.unwrap_or(DEFAULT_RENDER_MINOR),
                udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
            }),
            (_, Some(_)) => bail!("--render-minor is the GPU lane's (--isp-lane gpu)"),
            _ if options.p1_seed_state => {
                bail!("--p1-seed-state is the GPU lane's (--isp-lane gpu)")
            }
            _ => None,
        },
        p1_seed_state: options.p1_seed_state,
    })?;
    for (id, verdict) in &report.verdicts {
        eprintln!(
            "{} {id}: {}/{} checks pass{}",
            if verdict.pass { "ok  " } else { "FAIL" },
            verdict.checks - verdict.failed,
            verdict.checks,
            if verdict.counted {
                ""
            } else {
                " (not counted)"
            },
        );
    }
    eprintln!(
        "isp-quality on {} {}{} ({} and {} in {})",
        report.lane,
        if report.pass { "PASS" } else { "FAIL" },
        if report.partial {
            " (partial run: never a pass)"
        } else {
            ""
        },
        QUALITY_REPORT,
        EQUIVALENCE_NAME,
        out_dir.display()
    );
    Ok(report.pass)
}

fn isp_sensor(options: Options) -> Result<bool> {
    options.only("isp-sensor", &ISP_SENSOR_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("isp-sensor needs --out-dir DIR\n{USAGE}");
    };
    std::fs::create_dir(&out_dir).with_context(|| {
        format!(
            "creating {} (it must not exist: the bench never overwrites a result)",
            out_dir.display()
        )
    })?;
    let report = run_isp_sensor(&SensorBenchConfig {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        cpu: options.cpu.unwrap_or(DEFAULT_CPU),
    })?;
    write_json(&out_dir.join(SENSOR_REPORT), &report)?;
    let frames = out_dir.join(SENSOR_FRAMES);
    std::fs::File::options()
        .write(true)
        .create_new(true)
        .open(&frames)
        .and_then(|mut file| file.write_all(report.frames_tsv().as_bytes()))
        .with_context(|| format!("writing {}", frames.display()))?;
    for gate in &report.gates {
        let state = if gate.pass { "ok  " } else { "FAIL" };
        eprintln!("{state} {}: {}", gate.name, gate.detail);
    }
    eprintln!(
        "isp-sensor {} ({SENSOR_REPORT} and {SENSOR_FRAMES} in {})",
        if report.pass { "PASS" } else { "FAIL" },
        out_dir.display()
    );
    Ok(report.pass)
}

fn gt_clock(options: Options) -> Result<bool> {
    options.only("gt-clock", &GT_CLOCK_OPTIONS)?;
    let (Some(minor), Some(cpu)) = (options.render_minor, options.cpu) else {
        bail!("gt-clock needs --render-minor N and --cpu N\n{USAGE}");
    };
    run_clock_sampler(Path::new(DRM_CLASS_DIR), minor, cpu)?;
    Ok(true)
}

fn isp_output(options: Options) -> Result<bool> {
    options.only("isp-output", &ISP_OUTPUT_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("isp-output needs --out-dir DIR\n{USAGE}");
    };
    std::fs::create_dir(&out_dir).with_context(|| {
        format!(
            "creating {} (it must not exist: the bench never overwrites a result)",
            out_dir.display()
        )
    })?;
    let report = run_isp_output(&OutputBenchConfig {
        render_minor: options.render_minor.unwrap_or(DEFAULT_RENDER_MINOR),
        udmabuf_device: PathBuf::from(UDMABUF_DEVICE),
        drm_class_dir: PathBuf::from(DRM_CLASS_DIR),
        cpu: options.cpu.unwrap_or(DEFAULT_CPU),
        sections: options.sections,
        p1_seed_state: options.p1_seed_state,
        map_density: options.map_density.unwrap_or(1),
        executable: std::env::current_exe().context("finding this tool")?,
    })?;
    write_json(&out_dir.join(OUTPUT_REPORT), &report)?;
    let frames = out_dir.join(OUTPUT_FRAMES);
    std::fs::File::options()
        .write(true)
        .create_new(true)
        .open(&frames)
        .and_then(|mut file| file.write_all(report.frames_tsv().as_bytes()))
        .with_context(|| format!("writing {}", frames.display()))?;
    for gate in &report.gates {
        let state = if gate.pass { "ok  " } else { "FAIL" };
        eprintln!("{state} {}: {}", gate.name, gate.detail);
    }
    if report.p5_stop == Some(true) {
        eprintln!("P5 STOP: the full-size p95 is above 35.0 ms");
    }
    eprintln!(
        "isp-output {}{} ({OUTPUT_REPORT} and {OUTPUT_FRAMES} in {})",
        if report.pass { "PASS" } else { "FAIL" },
        if report.partial { " (partial run)" } else { "" },
        out_dir.display()
    );
    Ok(report.pass)
}

fn isp_adapter(options: Options) -> Result<bool> {
    options.only("isp-adapter", &ISP_ADAPTER_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("isp-adapter needs --out-dir DIR\n{USAGE}");
    };
    std::fs::create_dir(&out_dir).with_context(|| {
        format!(
            "creating {} (it must not exist: the bench never overwrites a result)",
            out_dir.display()
        )
    })?;
    let executable = std::env::current_exe().context("finding this tool")?;
    let report = run_isp_adapter(&out_dir, &executable)?;
    let path = out_dir.join(ADAPTER_REPORT);
    write_json(&path, &report)?;
    for comparison in &report.comparisons {
        eprintln!(
            "{} {} ({}): {:?} bytes",
            if comparison.identical { "same" } else { "DIFF" },
            comparison.file,
            comparison.arm,
            comparison.bytes
        );
    }
    for gate in &report.gates {
        let state = if gate.pass { "ok  " } else { "FAIL" };
        eprintln!("{state} {}: {}", gate.name, gate.detail);
    }
    eprintln!(
        "isp-adapter {} (report: {})",
        if report.pass { "PASS" } else { "FAIL" },
        path.display()
    );
    Ok(report.pass)
}

fn isp_adapter_arm(options: Options) -> Result<bool> {
    options.only("isp-adapter-arm", &ISP_ADAPTER_OPTIONS)?;
    let Some(out_dir) = options.out_dir else {
        bail!("isp-adapter-arm needs --out-dir DIR\n{USAGE}");
    };
    let report = run_adapter_arm(
        &out_dir,
        Path::new(UDMABUF_DEVICE),
        Path::new(DRM_CLASS_DIR),
    )?;
    write_json(&out_dir.join(ARM_REPORT_NAME), &report)?;
    let chosen = report.chosen.as_ref().map_or_else(
        || {
            format!(
                "nothing chosen: {}",
                report.refusal.as_deref().unwrap_or("")
            )
        },
        |c| format!("chose {} (renderD{:?})", c.name, c.render_minor),
    );
    eprintln!(
        "isp-adapter-arm: {chosen}, {} outputs, {} candidates",
        report.frames.len(),
        report.candidates.len()
    );
    Ok(report.chosen.is_some() && !report.frames.is_empty())
}

fn write_json(path: &Path, report: &impl Serialize) -> Result<()> {
    let mut text = serde_json::to_string_pretty(report)?;
    text.push('\n');
    std::fs::write(path, text).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Options> {
        Options::parse(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn options_parse_and_refuse() {
        let options = parse(&[
            "--out",
            "x.json",
            "--frames",
            "12",
            "--render-minor",
            "129",
            "--write-back",
            "nt-stores",
            "--import-memory-type",
            "1",
            "--unflushed-control",
            "--reimport-each-frame",
            "--lane",
            "host-pointer",
            "--rounds",
            "3",
            "--out-dir",
            "bench",
            "--iterations",
            "100",
            "--cpu",
            "6",
        ])
        .unwrap();
        assert_eq!(options.iterations, Some(100));
        assert_eq!(options.cpu, Some(6));
        assert!(parse(&["--cpu", "-1"]).is_err());
        assert_eq!(options.write_back, Some(ProducerWriteBack::NtStores));
        assert_eq!(options.lane, Some(InputLane::HostPointer));
        assert_eq!(options.rounds, Some(3));
        assert_eq!(options.out_dir, Some(PathBuf::from("bench")));
        assert_eq!(options.out, Some(PathBuf::from("x.json")));
        assert_eq!(options.frames, Some(12));
        assert_eq!(options.render_minor, Some(RenderMinor::new(129).unwrap()));
        assert_eq!(options.import_memory_type, Some(ImportMemoryType::Index(1)));
        assert!(options.unflushed_control && options.reimport_each_frame);
        assert_eq!(
            parse(&["--lane", "udmabuf"]).unwrap().lane,
            Some(InputLane::Udmabuf)
        );
        assert!(parse(&["--lane", "copy"]).is_err());
        assert!(parse(&["--host-import"]).is_err(), "replaced by --lane");
        assert!(parse(&["--rounds", "two"]).is_err());
        assert!(parse(&["--iterations", "-1"]).is_err());
        assert_eq!(
            parse(&["--import-memory-type", "lowest"])
                .unwrap()
                .import_memory_type,
            Some(ImportMemoryType::Lowest)
        );
        assert!(parse(&["--frames"]).is_err());
        assert!(parse(&["--frames", "many"]).is_err());
        assert!(parse(&["--bogus"]).is_err());
        assert!(parse(&["--write-back", "sometimes"]).is_err());
        assert!(parse(&["--render-minor", "127"]).is_err());
        assert!(parse(&["--render-minor", "192"]).is_err());
        assert!(parse(&["--import-memory-type", "high"]).is_err());
    }

    #[test]
    fn commands_refuse_options_they_do_not_take() {
        let s1_only = parse(&["--write-back", "none", "--lane", "host-pointer"]).unwrap();
        assert!(s1_only.only("probe", &PROBE_OPTIONS).is_err());
        assert!(s1_only.only("x8", &X8_OPTIONS).is_err());
        assert!(s1_only.only("s3", &S3_OPTIONS).is_err());
        assert!(s1_only.only("s1", &S1_OPTIONS).is_ok());
        let frames = parse(&["--frames", "20"]).unwrap();
        assert!(frames.only("probe", &PROBE_OPTIONS).is_err());
        assert!(frames.only("x8", &X8_OPTIONS).is_ok());
        assert!(frames.only("s3", &S3_OPTIONS).is_ok());
        let s3_only = parse(&["--out-dir", "bench", "--rounds", "2"]).unwrap();
        assert_eq!(s3_only.given(), ["--out-dir", "--rounds"]);
        assert!(s3_only.only("s3", &S3_OPTIONS).is_ok());
        assert!(s3_only.only("s1", &S1_OPTIONS).is_err());
        assert!(parse(&["--out", "x.json"])
            .unwrap()
            .only("s3", &S3_OPTIONS)
            .is_err());
        let s4_only = parse(&["--out", "x.json", "--iterations", "200"]).unwrap();
        assert!(s4_only.only("s4", &S4_OPTIONS).is_ok());
        assert!(s4_only.only("x8", &X8_OPTIONS).is_err());
        assert!(frames.only("s4", &S4_OPTIONS).is_err());
        assert!(frames.only("s5", &S5_OPTIONS).is_ok());
        let s5_only = parse(&["--out", "x.json", "--cpu", "2"]).unwrap();
        assert!(s5_only.only("s5", &S5_OPTIONS).is_ok());
        assert!(s5_only.only("s1", &S1_OPTIONS).is_err());
        assert!(s4_only.only("s5", &S5_OPTIONS).is_err());
        let s6_only = parse(&["--out", "x.json", "--rounds", "4", "--cpu", "3"]).unwrap();
        assert!(s6_only.only("s6", &S6_OPTIONS).is_ok());
        assert!(s6_only.only("s5", &S5_OPTIONS).is_err());
        assert!(s5_only.only("s6", &S6_OPTIONS).is_ok());
        assert!(frames.only("s6", &S6_OPTIONS).is_err());
        let s7_arm_only = parse(&[
            "--out",
            "x.json",
            "--pci-address",
            "0000:01:00.0",
            "--rule-only",
        ])
        .unwrap();
        assert_eq!(
            s7_arm_only.given(),
            ["--out", "--pci-address", "--rule-only"]
        );
        assert!(s7_arm_only.only("s7-arm", &S7_ARM_OPTIONS).is_ok());
        assert!(s7_arm_only.only("s1", &S1_OPTIONS).is_err());
        assert!(s3_only.only("s7", &S7_OPTIONS).is_err());
        assert!(parse(&["--out-dir", "bench"])
            .unwrap()
            .only("s7", &S7_OPTIONS)
            .is_ok());
        assert!(frames.only("s7-arm", &S7_ARM_OPTIONS).is_err());
        assert!(parse(&["--out", "x.json"])
            .unwrap()
            .only("s9", &S9_OPTIONS)
            .is_ok());
        assert!(frames.only("s9", &S9_OPTIONS).is_err());
        assert!(s7_arm_only.only("s9", &S9_OPTIONS).is_err());
        let quality = parse(&[
            "--out-dir",
            "q",
            "--frames",
            "40",
            "--sections",
            "p4-defects",
        ])
        .unwrap();
        assert_eq!(quality.sections, Some(vec!["p4-defects".to_owned()]));
        assert!(quality.only("isp-quality", &ISP_QUALITY_OPTIONS).is_ok());
        assert_eq!(quality.temporal_variants, None);
        let both = parse(&["--out-dir", "q", "--temporal-variant", "both"]).unwrap();
        assert_eq!(both.temporal_variants, Some(TemporalVariant::ALL.to_vec()));
        assert!(both.only("isp-quality", &ISP_QUALITY_OPTIONS).is_ok());
        assert!(both.only("s7", &S7_OPTIONS).is_err());
        assert_eq!(
            parse(&["--temporal-variant", "local3x3"])
                .unwrap()
                .temporal_variants,
            Some(vec![TemporalVariant::Local3x3])
        );
        assert_eq!(
            parse(&["--temporal-variant", "doc"])
                .unwrap()
                .temporal_variants,
            Some(vec![TemporalVariant::Doc])
        );
        assert!(parse(&["--temporal-variant", "fast"]).is_err());
        assert!(s4_only.only("isp-quality", &ISP_QUALITY_OPTIONS).is_err());
        assert!(s3_only.only("isp-quality", &ISP_QUALITY_OPTIONS).is_err());
        assert!(parse(&["--layout", "x"]).is_err());
    }

    #[test]
    fn pci_addresses_are_parsed_strictly() {
        assert_eq!(
            parse(&["--pci-address", "0000:00:02.0"])
                .unwrap()
                .pci_address
                .unwrap()
                .as_str(),
            "0000:00:02.0"
        );
        assert!(parse(&["--pci-address", "00:02.0"]).is_err());
        assert!(parse(&["--pci-address", "0000:00:02.8"]).is_err());
        assert!(parse(&["--pci-address"]).is_err());
    }
}
