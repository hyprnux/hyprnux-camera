//! Step a2's report: the L2 lane (the whole ISP on the CPU, S1-S8) timed per
//! output size from a full-size RAW10 frame, writing NV12 straight into a
//! sealed memfd mapping and writing its cache lines back for a device, with
//! the publish rule applied as at runtime.
//!
//! ```text
//! cargo run --offline -p hyprnux-camera-stack-isp --example a2_report -- \
//!     --out <new file> [--frames N]
//! ```
//!
//! The report goes to stdout and to `--out`, which must not exist yet.

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::process::ExitCode;
use std::time::Instant;

use hyprnux_camera_stack_isp::cpu::{pack_line, L2Lane, LaneInput, StageTimes, TemporalOutcome};
use hyprnux_camera_stack_isp::{
    ov08x40, plan, DefectMap, DefectThresholds, FrameParams, GainGrid, HistogramBins, NoiseModel,
    Packing, PlanRequest, RawLayout, SensorConfig, StreamConfig,
};
use hyprnux_camera_stack_uapi::{store_fence, SealedMemfd};

/// The sizes the lane is timed at, all from the full-size frame: the
/// footprint (640x480), the block (1280x720, 1920x1080), the cubic
/// demosaic (3840x2160) and the demosaic alone (full size).
const SIZES: [(u32, u32); 5] = [
    (640, 480),
    (1280, 720),
    (1920, 1080),
    (3840, 2160),
    (3852, 2176),
];

/// The bench stride of a RAW10 line (3856 · 10 / 8 = 4820, aligned to 64).
const RAW10_STRIDE: u32 = 4864;
/// Frames run before the timed ones (they fill the publish window too).
const WARM_UP: usize = 10;
/// Distinct noisy frames the lane cycles through, so S6 sees noise.
const SCENES: u64 = 4;
/// The capture period of the design: 35.0 ms.
const PERIOD_NS: u64 = 35_000_000;

struct Args {
    out: String,
    frames: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut out = None;
    let mut frames = 100;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = Some(args.next().ok_or("--out needs a path")?),
            "--frames" => {
                let v = args.next().ok_or("--frames needs a count")?;
                frames = v.parse().map_err(|_| format!("bad --frames {v}"))?;
                if !(20..=2000).contains(&frames) {
                    return Err(format!("--frames {frames} is outside 20..=2000"));
                }
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        out: out.ok_or("--out <new file> is required")?,
        frames,
    })
}

/// A deterministic synthetic scene: a horizontal ramp from black to about
/// 940 DN (the bright end clips once white balance is applied), a gentle
/// vertical tilt, ±6 DN of noise drawn from `seed`, and one hot or cold
/// sample in about 20 000.
fn scene(layout: &RawLayout, seed: u64) -> Result<Vec<u8>, String> {
    let (w, h) = (layout.width(), layout.height());
    let mut state = 0x9E37_79B9_7F4A_7C15u64 ^ seed.wrapping_mul(0xD1B5_4A32_D192_ED03);
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let stride = layout.stride() as usize;
    let mut bytes = vec![0u8; layout.frame_bytes() as usize];
    let mut row = vec![0u16; w as usize];
    for (y, line) in (0..h).zip(bytes.chunks_exact_mut(stride)) {
        for (x, v) in (0..w).zip(row.iter_mut()) {
            let r = next();
            let base = 64 + i64::from(x * 880 / w) + i64::from(y * 60 / h);
            let noisy = base + (r % 13) as i64 - 6;
            *v = match (r >> 32) % 20_000 {
                0 => 1023,
                1 => 0,
                _ => noisy.clamp(0, 1023) as u16,
            };
        }
        pack_line(layout.packing(), &row, line).map_err(|e| e.to_string())?;
    }
    Ok(bytes)
}

/// Sorted nanoseconds with their order statistics.
struct Spread(Vec<u64>);

impl Spread {
    fn new(mut ns: Vec<u64>) -> Spread {
        ns.sort_unstable();
        Spread(ns)
    }

    fn at(&self, percent: usize) -> u64 {
        let n = self.0.len();
        if n == 0 {
            return 0;
        }
        self.0[(n * percent).div_ceil(100).max(1) - 1]
    }

    fn line(&self) -> String {
        format!(
            "p50 {:.2} ms, p95 {:.2} ms, max {:.2} ms (n = {})",
            ms(self.at(50)),
            ms(self.at(95)),
            ms(self.at(100)),
            self.0.len()
        )
    }
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn elapsed_ns(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX)
}

/// What one size's run gathered.
struct SizeRun {
    published: Vec<StageTimes>,
    write_back_ns: Vec<u64>,
    skipped_ns: Vec<u64>,
    outcomes: [usize; 3],
    last_clipped: u32,
    interval: u32,
    lane_p95_ns: Option<u64>,
}

struct Inputs<'a> {
    scenes: &'a [Vec<u8>],
    grid: GainGrid,
    thresholds: DefectThresholds,
    bins: HistogramBins,
    map: DefectMap,
    config: SensorConfig,
    noise: NoiseModel,
}

fn run_size(inputs: &Inputs<'_>, lane: &mut L2Lane, frames: usize) -> Result<SizeRun, String> {
    let size = lane.output_layout().size();
    let mut out = SealedMemfd::create(c"a2-l2-output", size)
        .and_then(SealedMemfd::into_mapped)
        .map_err(|e| e.to_string())?;
    let len = out.len();
    let mut run = SizeRun {
        published: Vec::with_capacity(frames),
        write_back_ns: Vec::with_capacity(frames),
        skipped_ns: Vec::new(),
        outcomes: [0; 3],
        last_clipped: 0,
        interval: 1,
        lane_p95_ns: None,
    };
    for i in 0..WARM_UP + frames {
        let frame_params = FrameParams {
            frame_index: i as u32,
            timestamp_ns: 1_000_000_000 + i as u64 * PERIOD_NS,
            white_balance: [1.9, 1.0, 1.0, 1.6],
            ..FrameParams::default()
        };
        let input = LaneInput {
            frame: &inputs.scenes[i % inputs.scenes.len()],
            grid: &inputs.grid,
            thresholds: &inputs.thresholds,
            bins: &inputs.bins,
            static_map: Some(&inputs.map),
            config: &inputs.config,
            frame_params: &frame_params,
            noise: inputs.noise.at(38.75),
        };
        let frame = lane
            .process(&input, out.as_mut_slice())
            .map_err(|e| format!("frame {i}: {e}"))?;
        let wb = Instant::now();
        if frame.output.is_some() {
            out.write_back(0..len);
            store_fence();
        }
        let wb_ns = elapsed_ns(wb);
        if i < WARM_UP {
            continue;
        }
        match frame.output {
            Some(o) => {
                run.published.push(frame.times);
                run.write_back_ns.push(wb_ns);
                run.outcomes[match o.outcome {
                    TemporalOutcome::Updated => 0,
                    TemporalOutcome::Repeated => 1,
                    TemporalOutcome::PassedCorrupt => 2,
                }] += 1;
                run.last_clipped = o.clipped_outputs;
            }
            None => run.skipped_ns.push(frame.times.total_ns),
        }
    }
    run.interval = lane.interval();
    run.lane_p95_ns = lane.p95_ns();
    Ok(run)
}

fn report_size(report: &mut String, lane: &L2Lane, run: &SizeRun) {
    let p = lane.plan();
    let (w, h) = p.output;
    let r = p.sensor_rect;
    let layout = lane.output_layout();
    let f = &lane.tables().factors;
    let _ = writeln!(
        report,
        "### {w}x{h} ({:?}, step {} = {:.4})",
        p.mode,
        p.step,
        p.step.to_f64()
    );
    let _ = writeln!(
        report,
        "sensor rect {}x{} = {} samples -> {} output px, NV12 {} B; 3x3-mean ratios luma {:.4} chroma {:.4}",
        r.width,
        r.height,
        r.area(),
        u64::from(w) * u64::from(h),
        layout.size(),
        f.luma_mean3,
        f.chroma_mean3
    );
    let pick = |g: fn(&StageTimes) -> u64| Spread::new(run.published.iter().map(g).collect());
    let total = pick(|t| t.total_ns);
    let _ = writeln!(report, "published S1-S8: {}", total.line());
    let _ = writeln!(report, "  S1-S4:   {}", pick(|t| t.sensor_ns).line());
    let _ = writeln!(report, "  S5:      {}", pick(|t| t.s5_ns).line());
    let _ = writeln!(report, "  S6:      {}", pick(|t| t.s6_ns).line());
    let _ = writeln!(report, "  S7+S8:   {}", pick(|t| t.s7_s8_ns).line());
    let _ = writeln!(
        report,
        "  write-back of the {} B mapping + sfence: {}",
        layout.size(),
        Spread::new(run.write_back_ns.clone()).line()
    );
    if !run.skipped_ns.is_empty() {
        let _ = writeln!(
            report,
            "not published (S1-S4 only): {}",
            Spread::new(run.skipped_ns.clone()).line()
        );
    }
    let threshold = PERIOD_NS * 8 / 10;
    let _ = writeln!(
        report,
        "publish rule: lane window p95 {:.2} ms against 0.8 x 35.0 ms = {:.1} ms -> every {} frame(s); \
         {} of {} timed frames published",
        run.lane_p95_ns.map_or(0.0, ms),
        ms(threshold),
        run.interval,
        run.published.len(),
        run.published.len() + run.skipped_ns.len()
    );
    let _ = writeln!(
        report,
        "S6 outcomes updated {} repeated {} passed-corrupt {}; ClippedOutputs on the last published frame {}\n",
        run.outcomes[0], run.outcomes[1], run.outcomes[2], run.last_clipped
    );
}

fn run() -> Result<bool, String> {
    let args = parse_args()?;
    // Refuse before any work: the report never replaces an earlier one.
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.out)
        .map_err(|e| format!("{}: {e} (the report never overwrites)", args.out))?;
    let layout = ov08x40(Packing::Csi2Raw10, RAW10_STRIDE).map_err(|e| e.to_string())?;
    let threads = std::thread::available_parallelism().map_err(|e| e.to_string())?;
    let scenes = (0..SCENES)
        .map(|k| scene(&layout, k))
        .collect::<Result<Vec<_>, _>>()?;
    let noise = NoiseModel::ov08x40();
    let points: Vec<(u32, u32)> = (0..64u32).map(|i| (100 + 59 * i, 40 + 33 * i)).collect();
    let inputs = Inputs {
        scenes: &scenes,
        grid: GainGrid::identity(1, layout.width(), layout.height()).map_err(|e| e.to_string())?,
        thresholds: DefectThresholds::new(noise.at(38.75), 4.0, 2.0).map_err(|e| e.to_string())?,
        bins: HistogramBins::default(),
        map: DefectMap::from_points(layout.width(), layout.height(), &points)
            .map_err(|e| e.to_string())?,
        config: SensorConfig::default(),
        noise,
    };
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|m| m.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    let mut report = String::from("# ISP step a2: the L2 lane (S1-S8 on the CPU)\n\n");
    let _ = writeln!(
        report,
        "cpu {cpu}; {threads} worker threads; dev profile, isp crate at opt-level 3, overflow \
         checks on; {} warm-up + {} timed frames per size, cycling {SCENES} noisy full-size \
         RAW10 frames (ramp 64..~944 DN, +-6 DN, 1/20 000 hot and cold, 64 static-map \
         entries), identity gain grid, white balance R 1.9 B 1.6, default stream: NV12 BT.709 \
         limited, sRGB, temporal and spatial on, 35.0 ms period\n",
        WARM_UP, args.frames
    );
    print!("{report}");
    let mut every_size_published = true;
    for (w, h) in SIZES {
        let p = plan(&layout, &PlanRequest::new(w, h)).map_err(|e| format!("{w}x{h}: {e}"))?;
        let mut lane = L2Lane::new(layout, p, StreamConfig::default(), threads)
            .map_err(|e| format!("{w}x{h}: {e}"))?;
        let run = run_size(&inputs, &mut lane, args.frames)?;
        every_size_published &= !run.published.is_empty();
        let mut section = String::new();
        report_size(&mut section, &lane, &run);
        print!("{section}");
        report.push_str(&section);
    }
    let verdict = format!(
        "verdict: {}\n",
        if every_size_published {
            "every size published frames"
        } else {
            "a size published NO frame"
        }
    );
    print!("{verdict}");
    report.push_str(&verdict);
    file.write_all(report.as_bytes())
        .map_err(|e| e.to_string())?;
    Ok(every_size_published)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("a2_report: {e}");
            ExitCode::FAILURE
        }
    }
}
