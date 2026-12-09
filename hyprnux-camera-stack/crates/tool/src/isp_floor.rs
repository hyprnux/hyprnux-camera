//! `isp-floor`: the floor research bench (`hyprnux-camera-stack-floor`,
//! not the service's ISP). For each requested kernel set, on the OV08X40's
//! packed RAW10 texture frames in the host-pointer ring:
//!
//! 1. exactness: every (ring slot, kernel) pair once, in frame order (at
//!    least six frames when the set blends in time), the whole NV12 output
//!    compared with the CPU reference of the set's stages (byte for byte;
//!    within 2 codes for the floating-point denoise) and the statistics
//!    word for word;
//! 2. a paced stream (35 ms by default; 150 warm-up and 2 000 recorded
//!    frames) through the shared harness (`crate::timing`), each frame's
//!    rotating band of output rows compared again (not with the temporal
//!    blend, whose output depends on the past) and the statistics read
//!    back and compared on every frame that gathers them (the read is part
//!    of the frame's cost, the comparisons' CPU time is not), the GT clock
//!    sampled beside it.
//!
//! The ladder's sets take the texture scene's defect map (DPC) and the
//! sensor's noise model at the bench gain (the denoise).
//!
//! It prints one line per stream and writes `isp-floor.json` into
//! `--out-dir` (which must not exist). The raw ms per image is our DRM
//! clients' render busy time over the recorded frames (fdinfo) divided by
//! their count, the figure the external meter also gives.
//!
//! Usage: `isp-floor --out-dir DIR --variants SET[,SET...] [--period-ns N]
//! [--warm-up N] [--frames N] [--framelog FILE] [--check-rows N] [--cpu N]`,
//! where a SET is kernel names joined by `+` (frame n runs the set's
//! kernel n mod its size) and `list` prints the kernel names.

use std::io::Write as _;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context as _, Result};
use gen::generate::Generator;
use gen::scene::{Content, Scene};
use gen::sensor::SensorDesc;
use hyprnux_camera_stack_floor::abi::{stage, variants, Variant};
use hyprnux_camera_stack_floor::cpu::{compare, compare_rows, reference, Raw};
use hyprnux_camera_stack_floor::ladder::{
    denoise_reference, luma_noise, sharpen_reference, temporal_reference,
};
use hyprnux_camera_stack_floor::setup::tone_lut;
use hyprnux_camera_stack_floor::stats::{self as floor_stats, stats_reference, Stamp};
use hyprnux_camera_stack_floor::{DefectMap, Extras, FloorPass, Inputs};
use hyprnux_camera_stack_gpu::{ComputeDevice, InFlight, OwnedBytes, RenderMinor, VulkanInstance};
use hyprnux_camera_stack_isp::{NoiseModel, StatsSlot, RING_SLOTS};
use hyprnux_camera_stack_synth as gen;
use hyprnux_camera_stack_uapi::{pin_current_thread, thread_cpu_ns, UdmabufDevice};
use serde::Serialize;

use crate::isp_sensor::{cases, defect_effects, pack_frame, Ring, SEED, SENSOR_GAIN};
use crate::ledger::{ClockSampling, Ledger};
use crate::s1::InputLane;
use crate::timing::{
    run_stream, Cadence, ResourceUse, StreamPlan, StreamTimings, TimedOutcome, TimedPass,
};

pub const REPORT_NAME: &str = "isp-floor.json";

/// The largest difference allowed between the denoise kernels' codes and
/// the CPU reference's (floating point).
const DENOISE_BOUND: u8 = 2;

/// What the command was asked.
#[derive(Debug, Clone)]
pub struct FloorConfig {
    pub out_dir: PathBuf,
    pub sets: Vec<Vec<Variant>>,
    pub period_ns: u64,
    pub warm_up: u64,
    pub recorded: u64,
    pub framelog: Option<PathBuf>,
    pub check_rows: u32,
    pub cpu: usize,
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    pub executable: PathBuf,
}

/// The variant named `name`.
fn variant_named(name: &str) -> Result<Variant> {
    variants()
        .into_iter()
        .find(|v| v.name() == name)
        .with_context(|| format!("no floor kernel {name} (`--variants list` prints them)"))
}

/// Parses the command's arguments (after `isp-floor`); `None` when it only
/// listed the kernels.
pub fn parse(
    args: impl Iterator<Item = String>,
    defaults: FloorConfig,
) -> Result<Option<FloorConfig>> {
    let mut config = defaults;
    let mut args = args;
    let mut out_dir = None;
    while let Some(arg) = args.next() {
        let mut value = || args.next().with_context(|| format!("{arg} needs a value"));
        match arg.as_str() {
            "--out-dir" => out_dir = Some(PathBuf::from(value()?)),
            "--variants" => {
                let text = value()?;
                if text == "list" {
                    for v in variants() {
                        println!("{}", v.name());
                    }
                    return Ok(None);
                }
                config.sets = text
                    .split(',')
                    .map(|set| set.split('+').map(variant_named).collect())
                    .collect::<Result<_>>()?;
            }
            "--period-ns" => config.period_ns = value()?.parse().context("--period-ns")?,
            "--warm-up" => config.warm_up = value()?.parse().context("--warm-up")?,
            "--frames" => config.recorded = value()?.parse().context("--frames")?,
            "--framelog" => config.framelog = Some(PathBuf::from(value()?)),
            "--check-rows" => config.check_rows = value()?.parse().context("--check-rows")?,
            "--cpu" => config.cpu = value()?.parse().context("--cpu")?,
            other => bail!("isp-floor: unknown option {other}"),
        }
    }
    config.out_dir = out_dir.context("isp-floor needs --out-dir DIR")?;
    if config.sets.is_empty() {
        bail!("isp-floor needs --variants SET[,SET...]");
    }
    Ok(Some(config))
}

/// One stream's results.
#[derive(Debug, Clone, Serialize)]
pub struct FloorStream {
    pub name: String,
    pub kernels: Vec<String>,
    pub output: (u32, u32),
    pub groups: [u32; 3],
    pub period_ns: u64,
    pub warm_up: u64,
    pub recorded: u64,
    /// The ladder stages of the set's kernels (bits, `abi::stage`).
    pub stages: Vec<u32>,
    /// Bytes compared with the CPU reference before the stream (every ring
    /// slot, whole output), those that differ and the largest difference.
    pub exact_compared: u64,
    pub exact_differ: u64,
    pub exact_max_diff: u8,
    /// The statistics compared before the stream, and those equal.
    pub exact_stats: u64,
    pub exact_stats_equal: u64,
    /// The stream's statistics frames read back, and those equal.
    pub stats_frames: u64,
    pub stats_equal: u64,
    /// The defect map's pixels (DPC sets).
    pub defects: usize,
    /// The stream's band checks: frames compared and equal.
    pub band_frames: u64,
    pub band_equal: u64,
    /// Our render busy time per recorded frame (fdinfo), ms.
    pub raw_ms_per_image: Option<f64>,
    pub gpu_p50_us: Option<f64>,
    pub gpu_p95_us: Option<f64>,
    pub clock_mean_mhz: Option<f64>,
    pub clock_p95_mhz: Option<f64>,
    pub at_rpn_share: Option<f64>,
    pub rc6_fraction: Option<f64>,
    pub busy_fraction: Option<f64>,
    pub cpu_mean_us: Option<f64>,
    pub voluntary_per_frame: Option<f64>,
    pub missed_ticks: Option<u64>,
    pub owned: OwnedBytes,
    pub gpu_total_bytes: u64,
    pub gpu_resident_bytes: u64,
    pub peak_rss_kib: Option<u64>,
    pub error: Option<String>,
    pub resources: ResourceUse,
    pub timings: StreamTimings,
}

#[derive(Debug, Clone, Serialize)]
pub struct FloorReport {
    pub streams: Vec<FloorStream>,
    pub pass: bool,
}

/// The timed pass: frames already in the ring, a band of rows checked.
struct TimedFloor<'s, 'p, 'd> {
    pass: FloorPass<'p, 'd>,
    expected: &'s [Vec<u8>],
    expected_stats: &'s [Option<StatsSlot>],
    stats: StatsSlot,
    stats_frames: u64,
    stats_equal: u64,
    scratch: Vec<u8>,
    check_rows: u32,
    next_row: u32,
    frames: Vec<u32>,
    next: u32,
    framelog: Option<(std::fs::File, u64)>,
}

impl TimedPass for TimedFloor<'_, '_, '_> {
    fn slots(&self) -> usize {
        self.pass.slots()
    }

    fn produce(&mut self, slot: usize) -> Result<()> {
        self.next += 1;
        *self.frames.get_mut(slot).context("no such slot")? = self.next;
        Ok(())
    }

    fn submit(&mut self, slot: usize) -> Result<InFlight> {
        let frame = *self.frames.get(slot).context("no such slot")?;
        Ok(self.pass.submit(slot, frame)?)
    }

    fn complete(&mut self, slot: usize, in_flight: InFlight) -> Result<TimedOutcome> {
        let completion = self.pass.complete(in_flight)?;
        let gathered = self.pass.read_stats(slot, &mut self.stats)?;
        let start = thread_cpu_ns();
        if gathered {
            self.stats_frames += 1;
            let want = self
                .expected_stats
                .get(slot)
                .and_then(Option::as_ref)
                .context("no expected statistics for this slot")?;
            self.stats_equal += u64::from(floor_stats::equal_but_stamp(&self.stats, want));
        }
        let (mut compared, mut equal) = (0, 0);
        if self.check_rows > 0 {
            let h = self.pass.geometry().size().1;
            let first = self.next_row;
            let end = (first + self.check_rows).min(h);
            self.next_row = if end >= h { 0 } else { end };
            self.pass.read_rows(slot, first, end, &mut self.scratch)?;
            let expected = self.expected.get(slot).context("no such slot")?;
            let m = compare_rows(self.pass.geometry(), &self.scratch, expected, first, end);
            compared = 1;
            equal = u64::from(m.differ == 0);
        }
        if let Some((file, from)) = &mut self.framelog {
            if u64::from(self.next) >= *from {
                writeln!(file, "frame {}", self.next).context("writing the frame log")?;
            }
        }
        Ok(TimedOutcome {
            ticks: completion.ticks,
            signalled_ns: completion.signalled_ns,
            units_compared: compared,
            units_equal: equal,
            check_cpu_ns: thread_cpu_ns().saturating_sub(start),
        })
    }
}

fn texture() -> Result<Generator> {
    let scene = Scene::new(
        "texture",
        Content::Texture {
            low: 40.0,
            high: 700.0,
        },
    )?
    .with_effects(defect_effects(None))?;
    Ok(Generator::new(SensorDesc::ov08x40(), scene, SEED)?)
}

/// The geometry of a set's kernels (their first's reduction).
fn geometry_of(set: &[Variant]) -> Result<hyprnux_camera_stack_floor::Geometry> {
    let first = set.first().context("an empty kernel set")?;
    Ok(hyprnux_camera_stack_floor::Geometry::new(first.reduce)?)
}

/// Runs the bench (see the module documentation).
pub fn run_isp_floor(config: &FloorConfig) -> Result<FloorReport> {
    let udmabuf = UdmabufDevice::open(&config.udmabuf_device)
        .with_context(|| format!("opening {}", config.udmabuf_device.display()))?;
    let all = cases()?;
    let packed = all
        .iter()
        .find(|c| c.name == "raw10-packed-4820")
        .context("no case raw10-packed-4820")?;
    let generator = texture()?;
    let frames: Vec<Vec<u8>> = (0..RING_SLOTS as u64)
        .map(|i| pack_frame(packed, &generator.frame(i)?.samples))
        .collect::<Result<_>>()?;
    let (mut ring, mappings) = Ring::new(
        &udmabuf,
        InputLane::HostPointer,
        packed.layout.frame_bytes(),
    )?;
    for (slot, bytes) in frames.iter().enumerate() {
        ring.write(slot, bytes)?;
    }
    let instance = VulkanInstance::new()?;
    let device = ComputeDevice::open(&instance, config.render_minor)?;
    let imports = ring.import(&device, &mappings)?;
    let ledger = Ledger::open(&device, &config.drm_class_dir);
    let clock = ClockSampling {
        executable: config.executable.clone(),
        render_minor: config.render_minor,
        bench_cpu: config.cpu,
    };
    let lut = tone_lut();
    let defect_map = DefectMap::new(
        &generator
            .defects()
            .context("the texture scene has no defect map")?
            .positions()
            .into_iter()
            .collect::<Vec<_>>(),
    );
    let sensor_noise = *NoiseModel::ov08x40().at(SENSOR_GAIN);
    pin_current_thread(config.cpu).context("pinning the bench")?;
    let mut streams = Vec::new();
    for set in &config.sets {
        let names: Vec<String> = set.iter().map(Variant::name).collect();
        let name = names.join("+");
        let any = |bit| set.iter().any(|v| v.has(bit));
        let stages: Vec<u32> = set.iter().map(|v| v.stages).collect();
        let mut pass = FloorPass::new(
            &device,
            set,
            Inputs::Imported(&imports),
            Extras {
                defect_words: defect_map.buffer(&geometry_of(set)?).0.len(),
            },
        )?;
        let geometry = pass.geometry().clone();
        if any(stage::DPC) {
            let (words, pixels) = defect_map.buffer(&geometry);
            pass.write_defects(&words, pixels)?;
        }
        let noise = luma_noise(geometry.reduce, (sensor_noise.a, sensor_noise.b));
        pass.set_noise(noise);
        // Per slot: the output of the set's stages without the temporal
        // blend, and the statistics.
        let (mut expected, expected_stats): (Vec<Vec<u8>>, Vec<Option<StatsSlot>>) = frames
            .iter()
            .map(|bytes| {
                let raw = Raw::new(bytes).context("a short frame")?;
                let raw = if any(stage::DPC) {
                    raw.with_defects(&defect_map)
                } else {
                    raw
                };
                let mut out = vec![0u8; geometry.output_bytes()];
                if any(stage::DENOISE) {
                    denoise_reference(&raw, &geometry, pass.colour(), &lut, noise, &mut out);
                } else {
                    reference(&raw, &geometry, pass.colour(), &lut, &mut out);
                }
                if any(stage::SHARPEN) {
                    sharpen_reference(&geometry, &mut out);
                }
                let stats = any(stage::STATS)
                    .then(|| {
                        stats_reference(
                            bytes,
                            &geometry,
                            any(stage::DPC).then_some(&defect_map),
                            Stamp::default(),
                        )
                    })
                    .transpose()?;
                Ok((out, stats))
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .unzip();
        let (mut exact_compared, mut exact_differ, mut exact_max_diff) = (0, 0, 0u8);
        let (mut exact_stats, mut exact_stats_equal) = (0, 0);
        let bound = if any(stage::DENOISE) {
            DENOISE_BOUND
        } else {
            0
        };
        let checks = (pass.slots() * set.len()).max(if any(stage::TEMPORAL) { 6 } else { 0 });
        let mut got = Vec::new();
        let mut got_stats = pass.stats_slot();
        let mut past = vec![0u8; geometry.output_bytes()];
        for f in 0..checks as u32 {
            let slot = f as usize % pass.slots();
            let mut want = expected[slot].clone();
            if any(stage::TEMPORAL) {
                temporal_reference(&geometry, &past, &mut want);
                past.clone_from(&want);
            }
            let in_flight = pass.submit(slot, f)?;
            pass.complete(in_flight)?;
            pass.read_output(slot, &mut got)?;
            let m = compare(&geometry, &got, &want);
            exact_compared += m.compared;
            exact_differ += m.differ;
            exact_max_diff = exact_max_diff.max(m.max_diff);
            if m.max_diff > bound {
                eprintln!("{name} frame {f} slot {slot}: {m:?}");
            }
            if pass.read_stats(slot, &mut got_stats)? {
                let want = expected_stats[slot]
                    .as_ref()
                    .context("no expected statistics for this slot")?;
                let c = floor_stats::compare(&got_stats, want)?;
                if !c.passes() {
                    eprintln!("{name} frame {f} slot {slot}: statistics {c:?}");
                }
                exact_stats += 1;
                exact_stats_equal += u64::from(c.passes());
            }
            // The floating-point denoise's band checks compare with its own
            // first output (it is deterministic), the reference being met
            // within the bound above. Not with the temporal blend: `got` is
            // then the blended output, and `expected` must stay the stages'
            // output before the blend (a temporal set has no band checks).
            if any(stage::DENOISE) && !any(stage::TEMPORAL) && (f as usize) < pass.slots() {
                expected[slot].clone_from(&got);
            }
        }
        let check_rows = if any(stage::TEMPORAL) {
            0
        } else {
            config.check_rows
        };
        let framelog = config
            .framelog
            .as_ref()
            .map(|path| {
                std::fs::File::options()
                    .create(true)
                    .append(true)
                    .open(path)
                    .with_context(|| format!("opening {}", path.display()))
                    .map(|file| (file, config.warm_up + 1))
            })
            .transpose()?;
        let owned = pass.owned_bytes();
        let groups = pass.groups();
        let stats = pass.stats_slot();
        let mut timed = TimedFloor {
            pass,
            expected: &expected,
            expected_stats: &expected_stats,
            stats,
            stats_frames: 0,
            stats_equal: 0,
            scratch: vec![0u8; geometry.output_bytes()],
            check_rows,
            next_row: 0,
            frames: vec![0; RING_SLOTS],
            next: 0,
            framelog,
        };
        let run = run_stream(
            &device,
            &mut timed,
            StreamPlan {
                cadence: Cadence::Paced {
                    period_ns: config.period_ns,
                },
                warm_up: config.warm_up,
                recorded: config.recorded,
            },
            &ledger,
            Some(&clock),
        );
        let (stats_frames, stats_equal) = (timed.stats_frames, timed.stats_equal);
        drop(timed);
        let resources = ResourceUse::of(&run);
        let timings = StreamTimings::of(&run);
        let recorded: Vec<_> = run.frames.iter().filter(|f| f.recorded).collect();
        let band_frames = recorded.iter().map(|f| f.units_compared).sum();
        let band_equal = recorded.iter().map(|f| f.units_equal).sum();
        let raw_ms_per_image = resources
            .own_busy_ns
            .filter(|_| !recorded.is_empty())
            .map(|ns| ns as f64 / 1e6 / recorded.len() as f64);
        let clock = resources.clock.as_ref();
        let stream = FloorStream {
            name: name.clone(),
            kernels: names,
            output: geometry.size(),
            groups,
            period_ns: config.period_ns,
            warm_up: config.warm_up,
            recorded: recorded.len() as u64,
            stages,
            exact_compared,
            exact_differ,
            exact_max_diff,
            exact_stats,
            exact_stats_equal,
            stats_frames,
            stats_equal,
            defects: if any(stage::DPC) {
                defect_map.positions().len()
            } else {
                0
            },
            band_frames,
            band_equal,
            raw_ms_per_image,
            gpu_p50_us: timings.gpu_us.as_ref().map(|q| q.p50),
            gpu_p95_us: timings.gpu_us.as_ref().map(|q| q.p95),
            clock_mean_mhz: clock.and_then(|c| c.mean_mhz),
            clock_p95_mhz: clock.and_then(|c| c.mhz.as_ref()).map(|q| q.p95),
            at_rpn_share: clock.and_then(|c| c.at_rpn_share),
            rc6_fraction: resources.rc6_fraction,
            busy_fraction: resources.busy_fraction,
            cpu_mean_us: resources.cpu_mean_us,
            voluntary_per_frame: resources.voluntary_per_frame,
            missed_ticks: timings.paced.as_ref().map(|p| p.missed_ticks),
            owned,
            gpu_total_bytes: resources.own_end.total_bytes,
            gpu_resident_bytes: resources.own_end.resident_bytes,
            peak_rss_kib: resources.peak_rss_kib,
            error: run.error.clone(),
            resources,
            timings,
        };
        print_stream(&stream);
        streams.push(stream);
    }
    let pass = streams.iter().all(|s| {
        let denoise = s.stages.iter().any(|&b| b & stage::DENOISE != 0);
        s.error.is_none()
            && (s.exact_differ == 0 || (denoise && s.exact_max_diff <= DENOISE_BOUND))
            && s.exact_compared > 0
            && s.exact_stats_equal == s.exact_stats
            && s.stats_equal == s.stats_frames
            && s.band_equal == s.band_frames
    });
    Ok(FloorReport { streams, pass })
}

fn opt(v: Option<f64>, scale: f64, digits: usize) -> String {
    v.map_or("-".to_owned(), |v| format!("{:.*}", digits, v * scale))
}

fn print_stream(s: &FloorStream) {
    println!(
        "{} {}x{}: raw {} ms/image | gpu p50 {} p95 {} us | clock mean {} p95 {} MHz, at RPn {} % \
         | rc6 {} % | busy {} % | cpu {} us/frame | wake-ups {} /frame | missed {} | gpu mem {} MiB \
         (owned {} MiB) | rss peak {} MiB | exact {}/{} bytes differ (max {}) | stats {}/{} + {}/{} equal \
         | bands {}/{} equal{}",
        s.name,
        s.output.0,
        s.output.1,
        opt(s.raw_ms_per_image, 1.0, 3),
        opt(s.gpu_p50_us, 1.0, 0),
        opt(s.gpu_p95_us, 1.0, 0),
        opt(s.clock_mean_mhz, 1.0, 0),
        opt(s.clock_p95_mhz, 1.0, 0),
        opt(s.at_rpn_share, 100.0, 1),
        opt(s.rc6_fraction, 100.0, 1),
        opt(s.busy_fraction, 100.0, 1),
        opt(s.cpu_mean_us, 1.0, 1),
        opt(s.voluntary_per_frame, 1.0, 2),
        s.missed_ticks.map_or("-".to_owned(), |m| m.to_string()),
        s.gpu_total_bytes / (1 << 20),
        s.owned.total() / (1 << 20),
        s.peak_rss_kib.map_or("-".to_owned(), |k| (k / 1024).to_string()),
        s.exact_differ,
        s.exact_compared,
        s.exact_max_diff,
        s.exact_stats_equal,
        s.exact_stats,
        s.stats_equal,
        s.stats_frames,
        s.band_equal,
        s.band_frames,
        s.error
            .as_ref()
            .map_or(String::new(), |e| format!(" | ERROR {e}"))
    );
}

impl FloorConfig {
    /// The defaults: 35 ms pacing, 150 + 2 000 frames, 8 rows checked a
    /// frame, the bench CPU, renderD128.
    pub fn defaults(executable: PathBuf) -> FloorConfig {
        FloorConfig {
            out_dir: PathBuf::new(),
            sets: Vec::new(),
            period_ns: 35_000_000,
            warm_up: 150,
            recorded: 2000,
            framelog: None,
            check_rows: 8,
            cpu: crate::s5::DEFAULT_CPU,
            render_minor: crate::DEFAULT_RENDER_MINOR,
            udmabuf_device: PathBuf::from(hyprnux_camera_stack_uapi::UDMABUF_DEVICE),
            drm_class_dir: PathBuf::from(hyprnux_camera_stack_gpu::DRM_CLASS_DIR),
            executable,
        }
    }
}

/// The command: parse, run, write the report; `Ok(true)` on PASS.
pub fn command(args: impl Iterator<Item = String>) -> Result<bool> {
    let executable = std::env::current_exe().context("finding this tool")?;
    let Some(config) = parse(args, FloorConfig::defaults(executable))? else {
        return Ok(true);
    };
    std::fs::create_dir(&config.out_dir).with_context(|| {
        format!(
            "creating {} (it must not exist: the bench never overwrites a result)",
            config.out_dir.display()
        )
    })?;
    let report = run_isp_floor(&config)?;
    write_report(&config.out_dir.join(REPORT_NAME), &report)?;
    eprintln!(
        "isp-floor {} ({REPORT_NAME} in {})",
        if report.pass { "PASS" } else { "FAIL" },
        config.out_dir.display()
    );
    Ok(report.pass)
}

fn write_report(path: &Path, report: &FloorReport) -> Result<()> {
    let mut text = serde_json::to_string_pretty(report)?;
    text.push('\n');
    std::fs::File::options()
        .write(true)
        .create_new(true)
        .open(path)
        .and_then(|mut file| file.write_all(text.as_bytes()))
        .with_context(|| format!("writing {}", path.display()))
}
