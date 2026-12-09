//! Step a1's report: the planner's table for the design's output sizes on
//! the OV08X40 mode (mode, step, origin, centre error, windows, tiles, slot
//! size, narrowing ladder), then the CPU sensor domain (S1-S4) timed on a
//! full-size synthetic RAW10 frame, many threads against one, with the two
//! results compared bit for bit.
//!
//! ```text
//! cargo run --offline -p hyprnux-camera-stack-isp --example a1_report -- \
//!     --out <new file> [--runs N]
//! ```
//!
//! The report goes to stdout and to `--out`, which must not exist yet.

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::num::NonZeroUsize;
use std::process::ExitCode;
use std::time::Instant;

use hyprnux_camera_stack_isp::cpu::{pack_line, run_sensor_domain, SensorFrame, SensorInput};
use hyprnux_camera_stack_isp::{
    ov08x40, plan, BandParams, Counter, DefectMap, DefectThresholds, FrameParams, GainGrid,
    HistogramBins, NoiseModel, Packing, ParamBlock, ParamInputs, Plan, PlanRequest, RawLayout,
    SensorConfig, SlotShape,
};

/// The output sizes of the design's geometry table.
const SIZES: [(u32, u32); 13] = [
    (3840, 2160),
    (3852, 2176),
    (1920, 1080),
    (1280, 720),
    (2560, 1440),
    (960, 540),
    (854, 480),
    (640, 360),
    (640, 480),
    (1440, 1080),
    (1280, 960),
    (1024, 768),
    (320, 240),
];

/// The sizes the sensor domain is timed at: the common stream, the full
/// (demosaic) entry, and the narrowest window.
const TIMED: [(u32, u32); 3] = [(1920, 1080), (3840, 2160), (640, 480)];

/// The bench stride of a RAW10 line (3856 · 10 / 8 = 4820, aligned to 64).
const RAW10_STRIDE: u32 = 4864;

struct Args {
    out: String,
    runs: usize,
}

fn parse_args() -> Result<Args, String> {
    let mut out = None;
    let mut runs = 15;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--out" => out = Some(args.next().ok_or("--out needs a path")?),
            "--runs" => {
                let v = args.next().ok_or("--runs needs a count")?;
                runs = v.parse().map_err(|_| format!("bad --runs {v}"))?;
                if !(3..=1000).contains(&runs) {
                    return Err(format!("--runs {runs} is outside 3..=1000"));
                }
            }
            other => return Err(format!("unknown argument {other}")),
        }
    }
    Ok(Args {
        out: out.ok_or("--out <new file> is required")?,
        runs,
    })
}

/// A deterministic synthetic scene: a horizontal ramp from black to about
/// 860 DN, a gentle vertical tilt, ±4 DN of noise, and one hot or cold
/// sample in about 20 000.
fn scene(layout: &RawLayout) -> Vec<u16> {
    let (w, h) = (layout.width(), layout.height());
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut samples = Vec::with_capacity((w * h) as usize);
    for y in 0..h {
        for x in 0..w {
            let r = next();
            let base = 64 + i64::from(x * 800 / w) + i64::from(y * 60 / h);
            let noisy = base + (r % 9) as i64 - 4;
            let value = match (r >> 32) % 20_000 {
                0 => 1023,
                1 => 0,
                _ => noisy.clamp(0, 1023),
            };
            samples.push(value as u16);
        }
    }
    samples
}

fn pack_frame(layout: &RawLayout, samples: &[u16]) -> Result<Vec<u8>, String> {
    let stride = layout.stride() as usize;
    let mut bytes = vec![0u8; layout.frame_bytes() as usize];
    let rows = samples.chunks_exact(layout.width() as usize);
    for (line, row) in bytes.chunks_exact_mut(stride).zip(rows) {
        pack_line(layout.packing(), row, line).map_err(|e| e.to_string())?;
    }
    Ok(bytes)
}

fn ratio_f(r: hyprnux_camera_stack_isp::Ratio) -> String {
    format!("{r} ({:.4})", r.to_f64())
}

fn plan_section(report: &mut String, layout: &RawLayout) -> Result<(), String> {
    let _ = writeln!(
        report,
        "## Plans (OV08X40 SGRBG10, active (2,0) 3852x2176)\n"
    );
    let grid = GainGrid::identity(1, layout.width(), layout.height()).map_err(|e| e.to_string())?;
    let noise = NoiseModel::ov08x40();
    for (w, h) in SIZES {
        let p = plan(layout, &PlanRequest::new(w, h)).map_err(|e| format!("{w}x{h}: {e}"))?;
        let win = p.window;
        let t = &p.tiles;
        let shape = SlotShape::from_window(&win);
        let params = ParamBlock::new(&ParamInputs {
            layout,
            plan: &p,
            grid: &grid,
            noise: noise.at(38.75),
            config: &SensorConfig::default(),
            frame: &FrameParams::default(),
            band: BandParams {
                index: 0,
                count: 1,
                first_row: 0,
                end_row: p.tiles.tiles_y,
            },
            stages: None,
        })
        .map_err(|e| format!("{w}x{h} params: {e}"))?;
        let _ = writeln!(report, "### {w}x{h}");
        let _ = writeln!(
            report,
            "mode {:?} entry {:?} variant {:?} step {} alignment {}",
            p.mode,
            p.entry,
            p.variant,
            ratio_f(p.step),
            p.alignment
        );
        let _ = writeln!(
            report,
            "read origin {:?} size {} x {} sampling origin ({}, {})",
            p.read_origin, p.read_size.0, p.read_size.1, p.sampling_origin.0, p.sampling_origin.1
        );
        let _ = writeln!(
            report,
            "centre error (output px) x {} y {}",
            ratio_f(p.centre_error.0),
            ratio_f(p.centre_error.1)
        );
        let r = p.sensor_rect;
        let _ = writeln!(
            report,
            "sensor rect ({}, {}) {}x{}, dpc halo {}",
            r.x, r.y, r.width, r.height, t.dpc_halo
        );
        let wr = win.rect;
        let _ = writeln!(
            report,
            "window ({}, {}) {}x{}: {} quads ({} samples), {} row pairs, zones {}x{} (max {} quads/zone)",
            wr.x,
            wr.y,
            wr.width,
            wr.height,
            win.quads(),
            win.samples(),
            win.row_pairs(),
            win.zones_x,
            win.zones_y,
            win.max_zone_quads
        );
        let _ = writeln!(
            report,
            "tiles {}x{} -> {}x{} = {} workgroups, raw tile {}x{} = {} B, workgroup {} B",
            t.tile_width,
            t.tile_height,
            t.tiles_x,
            t.tiles_y,
            u64::from(t.tiles_x) * u64::from(t.tiles_y),
            t.raw_span_x,
            t.raw_span_y,
            t.raw_bytes,
            t.workgroup_bytes
        );
        let _ = writeln!(
            report,
            "stats slot {} words = {} B; parameter block {} words",
            shape.words(),
            shape.bytes(),
            params.to_words().len()
        );
        for (i, step) in p.ladder.iter().enumerate() {
            let err = step
                .error
                .map(|(ex, ey)| format!("({:.4}, {:.4})", ex.to_f64(), ey.to_f64()))
                .unwrap_or_else(|| "-".into());
            let _ = writeln!(
                report,
                "  ladder {i}: {:?} s={} mode {:?} origin {:?} error {err} -> {:?}",
                step.stage, step.step, step.mode, step.origin, step.outcome
            );
        }
        let _ = writeln!(report);
    }
    Ok(())
}

struct Timing {
    sorted_ns: Vec<u64>,
    frame: SensorFrame,
}

impl Timing {
    fn median(&self) -> u64 {
        self.sorted_ns[self.sorted_ns.len() / 2]
    }

    fn p95(&self) -> u64 {
        let n = self.sorted_ns.len();
        self.sorted_ns[(n * 95).div_ceil(100) - 1]
    }
}

fn time(input: &SensorInput<'_>, threads: NonZeroUsize, runs: usize) -> Result<Timing, String> {
    let mut frame = run_sensor_domain(input, threads).map_err(|e| e.to_string())?;
    let mut ns = Vec::with_capacity(runs);
    for _ in 0..runs {
        let start = Instant::now();
        frame = run_sensor_domain(input, threads).map_err(|e| e.to_string())?;
        ns.push(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX));
    }
    ns.sort_unstable();
    Ok(Timing {
        sorted_ns: ns,
        frame,
    })
}

fn ms(ns: u64) -> f64 {
    ns as f64 / 1e6
}

fn timing_section(report: &mut String, layout: &RawLayout, runs: usize) -> Result<bool, String> {
    let threads = std::thread::available_parallelism().map_err(|e| e.to_string())?;
    let one = NonZeroUsize::MIN;
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|m| m.trim().to_string())
        })
        .unwrap_or_else(|| "unknown".into());
    let samples = scene(layout);
    let bytes = pack_frame(layout, &samples)?;
    let grid = GainGrid::identity(1, layout.width(), layout.height()).map_err(|e| e.to_string())?;
    let thresholds = DefectThresholds::new(NoiseModel::ov08x40().at(38.75), 4.0, 2.0)
        .map_err(|e| e.to_string())?;
    let bins = HistogramBins::default();
    let points: Vec<(u32, u32)> = (0..64u32).map(|i| (100 + 59 * i, 40 + 33 * i)).collect();
    let map = DefectMap::from_points(layout.width(), layout.height(), &points)
        .map_err(|e| e.to_string())?;
    let config = SensorConfig::default();
    let frame_params = FrameParams::default();
    let _ = writeln!(
        report,
        "## CPU sensor domain (S1-S4), full-size RAW10 frame\n"
    );
    let _ = writeln!(
        report,
        "cpu {cpu}; {threads} threads available; {runs} timed runs after one warm-up; \
         dev profile, isp crate at opt-level 3, overflow checks on"
    );
    let _ = writeln!(
        report,
        "scene: ramp 64..~924 DN, +-4 DN noise, 1/20 000 hot and 1/20 000 cold samples, \
         64 static-map entries, identity gain grid\n"
    );
    let mut all_equal = true;
    for (w, h) in TIMED {
        let p: Plan = plan(layout, &PlanRequest::new(w, h)).map_err(|e| e.to_string())?;
        let input = SensorInput {
            layout,
            frame: &bytes,
            plan: &p,
            grid: &grid,
            thresholds: &thresholds,
            bins: &bins,
            static_map: Some(&map),
            config: &config,
            frame_params: &frame_params,
            slot_bands: 1,
        };
        let many = time(&input, threads, runs)?;
        let single = time(&input, one, runs)?;
        let plane_check = many.frame.plane.compare(&single.frame.plane);
        let slot_equal = match (&many.frame.stats, &single.frame.stats) {
            (Some(a), Some(b)) => a.compare(b).passes(),
            _ => false,
        };
        let lists_equal = many.frame.defects.sorted() == single.frame.defects.sorted();
        let equal = plane_check.passes() && slot_equal && lists_equal;
        all_equal &= equal;
        let r = p.sensor_rect;
        let input_bytes = u64::from(r.height) * Packing::Csi2Raw10.line_bytes(r.width);
        let plane_bytes = r.area() * 3;
        let traffic = (input_bytes + plane_bytes) as f64;
        let f = &many.frame;
        let _ = writeln!(report, "### {w}x{h} ({:?})", p.mode);
        let _ = writeln!(
            report,
            "sensor rect {}x{} = {} samples; reads {} B of RAW10, writes {} B of plane",
            r.width,
            r.height,
            r.area(),
            input_bytes,
            plane_bytes
        );
        let _ = writeln!(
            report,
            "{} bands: median {:.2} ms, p95 {:.2} ms, min {:.2} ms ({:.2} GB/s at the median)",
            f.bands,
            ms(many.median()),
            ms(many.p95()),
            ms(many.sorted_ns[0]),
            traffic / many.median() as f64
        );
        let _ = writeln!(
            report,
            "1 band:   median {:.2} ms, p95 {:.2} ms, min {:.2} ms ({:.2} GB/s at the median)",
            ms(single.median()),
            ms(single.p95()),
            ms(single.sorted_ns[0]),
            traffic / single.median() as f64
        );
        let _ = writeln!(
            report,
            "window quads {}, valid {}, hot {}, cold {}, static {}, listed {}, dropped {}, clipped R/Gr/Gb/B {}/{}/{}/{}",
            f.counter(Counter::Quads),
            f.counter(Counter::ValidQuads),
            f.counter(Counter::Hot),
            f.counter(Counter::Cold),
            f.counter(Counter::Static),
            f.counter(Counter::Listed),
            f.counter(Counter::ListDropped),
            f.counter(Counter::ClippedR),
            f.counter(Counter::ClippedGr),
            f.counter(Counter::ClippedGb),
            f.counter(Counter::ClippedB)
        );
        let _ = writeln!(
            report,
            "{} bands vs 1 band: plane {} ({} samples, {} value / {} flag mismatches), slot {}, list {}\n",
            f.bands,
            if plane_check.passes() { "EQUAL" } else { "DIFFERS" },
            plane_check.samples,
            plane_check.value_mismatches,
            plane_check.flag_mismatches,
            if slot_equal { "EQUAL" } else { "DIFFERS" },
            if lists_equal { "EQUAL" } else { "DIFFERS" }
        );
        let _ = writeln!(
            report,
            "timings ns (many): {:?}\ntimings ns (one): {:?}\n",
            many.sorted_ns, single.sorted_ns
        );
    }
    Ok(all_equal)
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
    let mut report = String::from("# ISP step a1: plans and CPU sensor-domain timing\n\n");
    plan_section(&mut report, &layout)?;
    let equal = timing_section(&mut report, &layout, args.runs)?;
    let _ = writeln!(
        report,
        "verdict: many bands {} one band on every timed plan",
        if equal { "equal to" } else { "DIFFER from" }
    );
    file.write_all(report.as_bytes())
        .map_err(|e| e.to_string())?;
    print!("{report}");
    Ok(equal)
}

fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) => {
            eprintln!("a1_report: {e}");
            ExitCode::FAILURE
        }
    }
}
