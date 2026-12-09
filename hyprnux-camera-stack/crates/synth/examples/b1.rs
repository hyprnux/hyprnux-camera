//! The b1 bench run: generates the stage-1 synthetic frames on the OV08X40
//! description, measures them with the crate's own metrics, and writes
//! `b1-report.json` plus three frame dumps (raw, sidecar, one truth plane)
//! into `--out-dir`.
//!
//! What it checks is the generator against its model, and the metrics
//! against known answers on generated frames (no ISP exists yet): the
//! correlated-noise fit, the noise slope and intercept at three gains, the
//! block factors, lag correlations and per-phase variances of the correlated
//! noise, the motif's alternation and the white-noise floors, defects and
//! high bits, flicker banding detection, packings, the slanted edge, the
//! centring marks through three read areas, the chart's truth, the
//! statistics window model, bytes per frame, the temporal scenes, and the
//! generator's speed. Each check states its tolerance; the run ends in error
//! when one fails or when there is none. It refuses an existing report or
//! frames directory, and never overwrites a file.
//!
//! Usage: `cargo run --offline --frozen -p hyprnux-camera-stack-synth
//! --example b1 -- --out-dir <dir>`

use std::collections::BTreeMap;
use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use serde_json::{json, Map, Value};

use hyprnux_camera_stack_synth::correlation::CorrelationModel;
use hyprnux_camera_stack_synth::corrupt::CorruptPlan;
use hyprnux_camera_stack_synth::defects::{DefectKind, DefectPlan};
use hyprnux_camera_stack_synth::generate::{Frame, Generator};
use hyprnux_camera_stack_synth::metrics::alternation::{alternation, grid_tiles};
use hyprnux_camera_stack_synth::metrics::banding::row_banding;
use hyprnux_camera_stack_synth::metrics::centring::centring;
use hyprnux_camera_stack_synth::metrics::color::patch_error;
use hyprnux_camera_stack_synth::metrics::decode::{ImageLayout, PixelFormat};
use hyprnux_camera_stack_synth::metrics::dpc::dpc_truth_table;
use hyprnux_camera_stack_synth::metrics::noise::{
    block_factor, lag_correlation, linear_fit, pair_sigma,
};
use hyprnux_camera_stack_synth::metrics::plane::{mean_sd, raw_channel, raw_quads, Plane};
use hyprnux_camera_stack_synth::metrics::sharpness::{
    box_edge_mtf50, gradient_energy, slanted_edge_mtf,
};
use hyprnux_camera_stack_synth::metrics::temporal::temporal_sigma;
use hyprnux_camera_stack_synth::metrics::traffic::frame_traffic;
use hyprnux_camera_stack_synth::metrics::window::{statistics_window, ReadArea};
use hyprnux_camera_stack_synth::noise::{GainPoint, NoiseDraw, MOTIF_HALF_RANGE};
use hyprnux_camera_stack_synth::packing::{Packing, Padding, RawLayout};
use hyprnux_camera_stack_synth::scene::{
    Chart, Content, Effects, ExposurePlan, Flicker, Marks, PatchKind, Scene, EDGE_SPEEDS,
    FLAT_LEVELS,
};
use hyprnux_camera_stack_synth::sensor::{Channel, Rect, SensorDesc};
use hyprnux_camera_stack_synth::sidecar::{write_frame, WriteOptions};

type Res<T> = Result<T, Box<dyn Error>>;

/// The run's base seed; each section adds its own offset.
const SEED: u64 = 0xB1;

/// One stated check.
struct Checks(Vec<Value>);

impl Checks {
    fn add(&mut self, name: &str, value: Value, expected: &str, pass: bool) {
        println!(
            "  [{}] {name}: {value} (expected {expected})",
            if pass { "ok" } else { "FAIL" }
        );
        self.0.push(json!({
            "name": name,
            "value": value,
            "expected": expected,
            "pass": pass,
        }));
    }
}

fn parse_out_dir() -> Res<PathBuf> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [flag, dir] if flag == "--out-dir" => Ok(PathBuf::from(dir)),
        _ => Err("usage: b1 --out-dir <dir>".into()),
    }
}

fn ov() -> SensorDesc {
    SensorDesc::ov08x40()
}

fn flat(level: f64, effects: Effects) -> Res<Scene> {
    Ok(Scene::new(&format!("flat-{level}"), Content::Flat { level })?.with_effects(effects)?)
}

fn motif_only() -> Effects {
    Effects {
        motif: true,
        ..Effects::none()
    }
}

fn ms_since(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.0
}

/// The truth signal of `frame` over `region`, as a plane.
fn truth_plane(sensor: &SensorDesc, frame: &Frame, region: Rect) -> Res<Plane> {
    let w = sensor.width() as usize;
    Ok(Plane::from_fn(
        region.w as usize,
        region.h as usize,
        |i, j| f64::from(frame.signal[(region.y as usize + j) * w + region.x as usize + i]),
    )?)
}

/// The raw samples (high bits masked, black subtracted) over `region`.
fn raw_plane(sensor: &SensorDesc, frame: &Frame, region: Rect) -> Res<Plane> {
    let w = sensor.width() as usize;
    let (mask, black) = (sensor.max_code(), f64::from(sensor.black()));
    Ok(Plane::from_fn(
        region.w as usize,
        region.h as usize,
        |i, j| {
            let s = frame.samples[(region.y as usize + j) * w + region.x as usize + i];
            f64::from(s & mask) - black
        },
    )?)
}

/// `plane` averaged over `n`×`n` blocks starting at (x0, y0), `out_w`×`out_h`
/// of them.
fn bin(plane: &Plane, x0: usize, y0: usize, n: usize, out_w: usize, out_h: usize) -> Res<Plane> {
    let area = (n * n) as f64;
    Ok(Plane::from_fn(out_w, out_h, |i, j| {
        let mut sum = 0.0;
        for dy in 0..n {
            for dx in 0..n {
                sum += plane.get(x0 + n * i + dx, y0 + n * j + dy);
            }
        }
        sum / area
    })?)
}

fn fit_section(checks: &mut Checks) -> Res<Value> {
    println!("correlated-noise fit");
    let t = Instant::now();
    let model = CorrelationModel::fitted()?;
    let fit_ms = ms_since(t);
    for f in &model.fit {
        checks.add(
            &format!("fit {:?} F({})", f.class, f.k),
            json!(f.model),
            &format!("{} ± 0.001", f.target),
            (f.model - f.target).abs() <= 1e-3,
        );
    }
    for c in model.emergent.iter().filter(|c| c.name == "Gr→Gb") {
        checks.add(
            "model Gr→Gb correlation inside its measured range",
            json!(c.model),
            &format!("{:?}", c.measured_range),
            c.inside,
        );
    }
    Ok(json!({
        "fit_ms": fit_ms,
        "green": model.green,
        "red_blue": model.red_blue,
        "phase_variance": model.phase_variance,
        "fit": model.fit,
        "emergent": model.emergent,
        "emergent_inside": model.emergent.iter().filter(|c| c.inside).count(),
        "emergent_total": model.emergent.len(),
    }))
}

fn noise_section(checks: &mut Checks) -> Res<Value> {
    println!("noise model (white-noise flats, pair variance against level)");
    let sensor = ov();
    let active = sensor.active();
    let black = f64::from(sensor.black());
    let mut cases = Vec::new();
    let mut frame_ms = Vec::new();
    for (case, (gain, draw)) in [
        (GainPoint::Max, NoiseDraw::Nominal),
        (GainPoint::Middle, NoiseDraw::Nominal),
        (GainPoint::Min, NoiseDraw::Nominal),
        (GainPoint::Max, NoiseDraw::Drawn),
    ]
    .into_iter()
    .enumerate()
    {
        let mut points: Vec<Vec<(f64, f64)>> = vec![Vec::new(); 4];
        let mut model = None;
        for (li, &level) in FLAT_LEVELS.iter().enumerate() {
            let scene = flat(level, Effects::white_noise())?.with_gain(gain, draw);
            // One device per case (one seed), fresh noise per level (frames).
            let g = Generator::new(sensor.clone(), scene, SEED + 10 + case as u64)?;
            let t = Instant::now();
            let (a, b) = (g.frame(2 * li as u64)?, g.frame(2 * li as u64 + 1)?);
            frame_ms.push(ms_since(t) / 2.0);
            for (c, &channel) in sensor.cfa().channels().iter().enumerate() {
                let pa = raw_channel(&sensor, &a.samples, channel, active)?;
                let pb = raw_channel(&sensor, &b.samples, channel, active)?;
                let sigma = pair_sigma(pa.data(), pb.data())?;
                let mean = (pa.mean() + pb.mean()) / 2.0 - black;
                points[c].push((mean, sigma * sigma));
            }
            model = Some(g.noise().clone());
        }
        let model = model.ok_or("no level")?;
        let mut channels = Vec::new();
        for (c, &channel) in sensor.cfa().channels().iter().enumerate() {
            let (x, y): (Vec<f64>, Vec<f64>) = points[c].iter().copied().unzip();
            let fit = linear_fit(&x, &y)?;
            let k = model.k(channel);
            let intercept = model.read_variance() + 1.0 / 12.0;
            let slope_ok = (fit.slope - k).abs() <= 0.02 * k;
            let intercept_ok = (fit.intercept - intercept).abs() <= 2.0;
            checks.add(
                &format!("noise {gain:?}/{draw:?} {channel:?} slope"),
                json!(fit.slope),
                &format!("K {k:.4} ± 2 %"),
                slope_ok,
            );
            checks.add(
                &format!("noise {gain:?}/{draw:?} {channel:?} intercept"),
                json!(fit.intercept),
                &format!("{intercept:.4} ± 2 DN²"),
                intercept_ok,
            );
            channels.push(json!({
                "channel": format!("{channel:?}"),
                "points_mean_variance": points[c],
                "fit": fit,
                "k_model": k,
                "intercept_model": intercept,
                "slope_z": (fit.slope - k) / fit.slope_se,
                "intercept_z": (fit.intercept - intercept) / fit.intercept_se,
            }));
        }
        cases.push(json!({
            "gain": gain,
            "gain_code": gain.code(),
            "draw": draw,
            "read_variance_model": model.read_variance(),
            "channels": channels,
        }));
    }
    let mean_ms = frame_ms.iter().sum::<f64>() / frame_ms.len() as f64;
    Ok(json!({
        "region": active,
        "levels": FLAT_LEVELS,
        "tolerance": "slope within 2 % of K, intercept within 2 DN² of read variance + 1/12",
        "white_noise_frame_ms_mean": mean_ms,
        "cases": cases,
    }))
}

/// The mean of `value(sample index)` on each of a channel's four sites in the
/// 4x4 cell inside `region`, with each site's first position.
fn site_means(
    sensor: &SensorDesc,
    channel: Channel,
    region: Rect,
    value: impl Fn(usize) -> f64,
) -> Res<[(f64, (u32, u32)); 4]> {
    let (px, py) = sensor.cfa().position(channel).ok_or("no site")?;
    let [cx, cy] = sensor.cell_phase().ok_or("no cell grid")?;
    let w = sensor.width() as usize;
    let mut out = [(0.0, (0, 0)); 4];
    for (s, (i, j)) in [(0u32, 0u32), (1, 0), (0, 1), (1, 1)]
        .into_iter()
        .enumerate()
    {
        let (sx, sy) = (cx + px + 2 * i, cy + py + 2 * j);
        let first = (
            region.x + (sx + 4 - region.x % 4) % 4,
            region.y + (sy + 4 - region.y % 4) % 4,
        );
        let (mut sum, mut n) = (0.0, 0u64);
        for y in (first.1..region.y + region.h).step_by(4) {
            for x in (first.0..region.x + region.w).step_by(4) {
                sum += value(y as usize * w + x as usize);
                n += 1;
            }
        }
        if n == 0 {
            return Err(format!("no {channel:?} site {s} in {region:?}").into());
        }
        out[s] = (sum / n as f64, first);
    }
    Ok(out)
}

/// Measured and model values of the four sites, each over their mean.
fn site_ratios(measured: [f64; 4], model: [f64; 4]) -> Vec<Value> {
    let (mm, mo) = (
        measured.iter().sum::<f64>() / 4.0,
        model.iter().sum::<f64>() / 4.0,
    );
    (0..4)
        .map(|s| json!({"site": s, "measured": measured[s] / mm, "model": model[s] / mo}))
        .collect()
}

/// Adds one check per site: measured within `tolerance` of the model.
fn check_sites(checks: &mut Checks, what: &str, ratios: &[Value], tolerance: f64) {
    for r in ratios {
        let (m, w) = (
            r["measured"].as_f64().unwrap_or(f64::NAN),
            r["model"].as_f64().unwrap_or(f64::NAN),
        );
        checks.add(
            &format!("{what} site {}", r["site"]),
            json!(m),
            &format!("{w:.4} ± {tolerance}"),
            (m - w).abs() <= tolerance,
        );
    }
}

fn correlated_section(checks: &mut Checks) -> Res<Value> {
    println!("correlated noise on a full-size flat (120 DN, maximum gain)");
    let sensor = ov();
    let active = sensor.active();
    let g = Generator::new(sensor.clone(), flat(120.0, Effects::sensor())?, SEED + 20)?;
    let model = CorrelationModel::fitted()?;
    let t = Instant::now();
    let (a, b) = (g.frame(0)?, g.frame(1)?);
    let frame_ms = ms_since(t) / 2.0;
    let diff: Vec<f64> = a
        .samples
        .iter()
        .zip(&b.samples)
        .map(|(x, y)| f64::from(*x) - f64::from(*y))
        .collect();
    let mut factors = Vec::new();
    for &channel in sensor.cfa().channels() {
        for k in [2u32, 4, 8, 16] {
            let measured = block_factor(&sensor, &diff, channel, k, active)?;
            let want = model.block_factor(channel.class(), k as usize);
            if k == 2 || k == 16 {
                checks.add(
                    &format!("generated F({k}) {channel:?}"),
                    json!(measured),
                    &format!("model {want:.4} ± 5 %"),
                    (measured - want).abs() <= 0.05 * want,
                );
            }
            factors.push(json!({
                "channel": format!("{channel:?}"),
                "k": k,
                "measured": measured,
                "model": want,
            }));
        }
    }
    let mut correlations = Vec::new();
    for c in &model.emergent {
        let channel = if c.name.starts_with("R/B") {
            Channel::R
        } else {
            Channel::Gr
        };
        let measured = lag_correlation(&sensor, &diff, channel, c.lag, active)?;
        checks.add(
            &format!("generated correlation {} {:?}", c.name, c.lag),
            json!(measured),
            &format!("model {:.4} ± 0.03", c.model),
            (measured - c.model).abs() <= 0.03,
        );
        correlations.push(json!({
            "name": c.name,
            "from": format!("{channel:?}"),
            "lag": c.lag,
            "measured": measured,
            "model": c.model,
            "measured_range": c.measured_range,
        }));
    }
    let mut phases = Vec::new();
    for &channel in sensor.cfa().channels() {
        let sites = site_means(&sensor, channel, active, |i| diff[i] * diff[i])?;
        let ratios = site_ratios(
            sites.map(|(v, _)| v),
            sites.map(|(_, (x, y))| g.sample_variance(x, y, 120.0)),
        );
        check_sites(
            checks,
            &format!("phase variance {channel:?}"),
            &ratios,
            0.01,
        );
        phases.push(json!({"channel": format!("{channel:?}"), "sites": ratios}));
    }
    let mut sigmas = Vec::new();
    for &channel in sensor.cfa().channels() {
        let pa = raw_channel(&sensor, &a.samples, channel, active)?;
        let pb = raw_channel(&sensor, &b.samples, channel, active)?;
        let measured = pair_sigma(pa.data(), pb.data())?;
        let (px, py) = sensor.cfa().position(channel).ok_or("no site")?;
        let model_var = [(0, 0), (2, 0), (0, 2), (2, 2)]
            .iter()
            .map(|(dx, dy)| g.sample_variance(4 + px + dx, 4 + py + dy, 120.0))
            .sum::<f64>()
            / 4.0;
        checks.add(
            &format!("σ {channel:?} at 120 DN"),
            json!(measured),
            &format!("{:.4} ± 1 %", model_var.sqrt()),
            (measured - model_var.sqrt()).abs() <= 0.01 * model_var.sqrt(),
        );
        sigmas.push(json!({
            "channel": format!("{channel:?}"),
            "measured": measured,
            "model": model_var.sqrt(),
        }));
    }
    Ok(json!({
        "level": 120.0,
        "frame_ms": frame_ms,
        "block_factors": factors,
        "correlations": correlations,
        "phase_variance_ratios": phases,
        "sigma": sigmas,
    }))
}

fn motif_section(checks: &mut Checks) -> Res<Value> {
    println!("motif and alternation floors on raw quads");
    let sensor = ov();
    let active = sensor.active();
    let g = Generator::new(sensor.clone(), flat(120.0, motif_only())?, SEED + 30)?;
    let quads = raw_quads(&sensor, &g.frame(0)?.samples, active)?;
    let tiles = grid_tiles(&quads);
    let motif = alternation(&quads, &tiles)?;
    // Noiseless samples are rounded, so the quads hold round(64 + L·g) − 64
    // for the gains 1 + a, 1 and 1 − a: the expected amplitude is that of
    // the rounded values (1.185 % before rounding).
    let level = 120.0;
    let black = f64::from(sensor.black());
    let r = |gain: f64| (black + level * gain).round() - black;
    let (hi, mid, lo) = (r(1.0 + MOTIF_HALF_RANGE), r(1.0), r(1.0 - MOTIF_HALF_RANGE));
    let want = 100.0 * (hi - lo) / (hi + 2.0 * mid + lo);
    checks.add(
        "noiseless motif p2 median on quads (%)",
        json!(motif.p2_median),
        &format!("{want:.6} (rounded samples) ± 1e-6"),
        (motif.p2_median - want).abs() <= 1e-6,
    );
    // With noise the rounding is dithered: the per-site means of a noisy
    // flat show the motif's gains themselves.
    let noisy = Generator::new(sensor.clone(), flat(300.0, Effects::sensor())?, SEED + 39)?;
    let frame = noisy.frame(0)?;
    let mask = sensor.max_code();
    let mut gains = Vec::new();
    for &channel in sensor.cfa().channels() {
        let sites = site_means(&sensor, channel, active, |i| {
            f64::from(frame.samples[i] & mask) - black
        })?;
        let ratios = site_ratios(
            sites.map(|(v, _)| v),
            sites.map(|(_, (x, y))| noisy.motif_gain(x, y)),
        );
        check_sites(
            checks,
            &format!("motif gain at 300 DN {channel:?}"),
            &ratios,
            0.001,
        );
        gains.push(json!({"channel": format!("{channel:?}"), "sites": ratios}));
    }
    let mut levels = Vec::new();
    for (li, &level) in FLAT_LEVELS.iter().enumerate() {
        let white = Generator::new(
            sensor.clone(),
            flat(level, Effects::white_noise())?,
            SEED + 31 + li as u64,
        )?;
        let full = Generator::new(
            sensor.clone(),
            flat(level, Effects::sensor())?,
            SEED + 41 + li as u64,
        )?;
        let wq = raw_quads(&sensor, &white.frame(0)?.samples, active)?;
        let fq = raw_quads(&sensor, &full.frame(0)?.samples, active)?;
        levels.push(json!({
            "level": level,
            "floor_white_noise": alternation(&wq, &tiles)?,
            "sensor_effects": alternation(&fq, &tiles)?,
        }));
    }
    Ok(json!({
        "tiles": tiles.len(),
        "quads": [quads.width(), quads.height()],
        "motif_noiseless_120": motif,
        "expected_motif_p2_percent_rounded": want,
        "expected_motif_p2_percent_unrounded": 100.0 * MOTIF_HALF_RANGE / 2.0,
        "motif_site_gains_300": gains,
        "levels": levels,
    }))
}

fn defects_section(checks: &mut Checks) -> Res<Value> {
    println!("defects and high bits");
    let sensor = ov();
    let active = sensor.active();
    let effects = Effects {
        defects: Some(DefectPlan::bench()),
        corrupt: Some(CorruptPlan::bench()),
        ..Effects::sensor()
    };
    let g = Generator::new(sensor.clone(), flat(120.0, effects)?, SEED + 50)?;
    let map = g.defects().ok_or("no defect map")?;
    let mut counts: BTreeMap<String, u64> = BTreeMap::new();
    for d in map.defects() {
        let kind = match d.kind {
            DefectKind::Hot { .. } => "hot",
            DefectKind::Dead => "dead",
            DefectKind::Stuck { .. } => "stuck",
        };
        *counts.entry(format!("{:?}/{kind}", d.group)).or_default() += 1;
    }
    let get = |k: &str| counts.get(k).copied().unwrap_or(0);
    let split = DefectPlan::bench().isolated_split();
    let isolated = (
        get("Isolated/hot"),
        get("Isolated/dead"),
        get("Isolated/stuck"),
    );
    checks.add(
        "isolated defects hot/dead/stuck",
        json!([isolated.0, isolated.1, isolated.2]),
        &format!("{split:?}"),
        isolated == (u64::from(split.0), u64::from(split.1), u64::from(split.2)),
    );
    let couplet_px: u64 = counts
        .iter()
        .filter(|(k, _)| k.starts_with("Couplet"))
        .map(|(_, v)| v)
        .sum();
    let cluster_px: u64 = counts
        .iter()
        .filter(|(k, _)| k.starts_with("Cluster"))
        .map(|(_, v)| v)
        .sum();
    checks.add(
        "couplet and cluster pixels",
        json!([couplet_px, cluster_px]),
        "[80, 40]",
        couplet_px == 80 && cluster_px == 40,
    );

    let t = Instant::now();
    let frames = [g.frame(0)?, g.frame(1)?, g.frame(2)?];
    let frame_ms = ms_since(t) / 3.0;
    let max = sensor.max_code();
    let w = sensor.width() as usize;
    let mut high_bits = Vec::new();
    for f in &frames {
        let flagged = f.samples.iter().filter(|&&s| s > max).count() as u64;
        let truth = f.corrupt.as_ref().map_or(0, |c| c.total);
        let share = flagged as f64 / sensor.samples() as f64;
        let line = f.corrupt.as_ref().and_then(|c| c.line);
        let line_full = line.map(|row| {
            f.samples[row as usize * w..(row as usize + 1) * w]
                .iter()
                .all(|&s| s > max)
        });
        let frame_flagged = share > 0.001;
        checks.add(
            &format!("frame {} high-bit samples found", f.index),
            json!(flagged),
            &format!("{truth} (the truth)"),
            flagged == truth && truth > 0,
        );
        checks.add(
            &format!("frame {} flagged corrupt (> 0.1 %)", f.index),
            json!(frame_flagged),
            &format!("{}", f.index == 2),
            frame_flagged == (f.index == 2),
        );
        if let Some(full) = line_full {
            checks.add(
                &format!("frame {} corrupted line is whole", f.index),
                json!(full),
                "true",
                full,
            );
        }
        high_bits.push(json!({
            "frame": f.index,
            "found": flagged,
            "truth": truth,
            "share": share,
            "line": line,
            "line_full": line_full,
            "heavy_fraction": f.corrupt.as_ref().and_then(|c| c.heavy_fraction),
            "flagged_corrupt": frame_flagged,
        }));
    }

    let f0 = &frames[0];
    let truth = |x: u32, y: u32| {
        let s = f64::from(f0.signal[y as usize * w + x as usize]);
        (g.expected_raw(x, y, s), g.sample_variance(x, y, s).sqrt())
    };
    let mut visible: BTreeMap<&str, (u64, u64)> = BTreeMap::new();
    for d in map.defects() {
        let (expected, sigma) = truth(d.x, d.y);
        let value = f64::from(f0.samples[d.y as usize * w + d.x as usize] & max);
        let kind = match d.kind {
            DefectKind::Hot { .. } => "hot",
            DefectKind::Dead => "dead",
            DefectKind::Stuck { .. } => "stuck",
        };
        let e = visible.entry(kind).or_default();
        e.1 += 1;
        if (value - expected).abs() > 3.0 * sigma {
            e.0 += 1;
        }
    }
    let untouched = dpc_truth_table(
        &sensor,
        map.defects(),
        &f0.samples,
        &f0.samples,
        truth,
        active,
    )?;
    let mut oracle = f0.samples.clone();
    for d in map.defects() {
        let i = d.y as usize * w + d.x as usize;
        let code = truth(d.x, d.y).0.round() as u16;
        oracle[i] = (oracle[i] & !max) | code;
    }
    let fixed = dpc_truth_table(&sensor, map.defects(), &f0.samples, &oracle, truth, active)?;
    checks.add(
        "DPC table on an oracle correction: isolated, all, false positives",
        json!([fixed.isolated_rate, fixed.all_rate, fixed.false_positives]),
        "[1.0, 1.0, 0]",
        fixed.isolated_rate == 1.0 && fixed.all_rate == 1.0 && fixed.false_positives == 0,
    );
    checks.add(
        "DPC table without correction: false positives",
        json!(untouched.false_positives),
        "0",
        untouched.false_positives == 0,
    );
    Ok(json!({
        "frame_ms": frame_ms,
        "counts": counts,
        "visible_beyond_3_sigma_at_120": visible
            .iter()
            .map(|(k, (v, n))| json!({"kind": k, "visible": v, "total": n}))
            .collect::<Vec<_>>(),
        "high_bits": high_bits,
        "dpc_uncorrected": untouched,
        "dpc_oracle": fixed,
    }))
}

fn banding_section(checks: &mut Checks) -> Res<Value> {
    println!("flicker banding: 36 banded and 36 clean frames");
    let sensor = ov();
    let active = sensor.active();
    let flicker = Flicker::bench();
    // Quad rows are two sensor rows.
    let cycles = flicker.frequency_hz * flicker.line_time_s * 2.0;
    let mut banded = Vec::new();
    let mut clean = Vec::new();
    for (li, &level) in FLAT_LEVELS.iter().enumerate() {
        let with = Generator::new(
            sensor.clone(),
            flat(level, Effects::sensor())?.with_flicker(flicker)?,
            SEED + 60 + li as u64,
        )?;
        let without = Generator::new(
            sensor.clone(),
            flat(level, Effects::sensor())?,
            SEED + 70 + li as u64,
        )?;
        for frame in 0..6 {
            let q = raw_quads(&sensor, &with.frame(frame)?.samples, active)?;
            banded.push((level, frame, row_banding(&q.row_means(), cycles)?));
            let q = raw_quads(&sensor, &without.frame(frame)?.samples, active)?;
            clean.push((level, frame, row_banding(&q.row_means(), cycles)?));
        }
    }
    let detected = banded.iter().filter(|b| b.2.detected).count();
    let false_hits = clean.iter().filter(|b| b.2.detected).count();
    checks.add(
        "banded frames detected",
        json!(detected),
        &format!("{} of {}", banded.len(), banded.len()),
        detected == banded.len() && !banded.is_empty(),
    );
    checks.add(
        "clean frames flagged",
        json!(false_hits),
        &format!("0 of {}", clean.len()),
        false_hits == 0 && !clean.is_empty(),
    );
    let row = |v: &(f64, u64, _)| json!({"level": v.0, "frame": v.1, "detection": v.2});
    let amplitudes: Vec<f64> = banded.iter().map(|b| b.2.amplitude).collect();
    let clean_amplitudes: Vec<f64> = clean.iter().map(|b| b.2.amplitude).collect();
    Ok(json!({
        "cycles_per_quad_row": cycles,
        "detected": detected,
        "banded_frames": banded.len(),
        "false_positives": false_hits,
        "clean_frames": clean.len(),
        "banded_amplitude_min": amplitudes.iter().copied().fold(f64::MAX, f64::min),
        "banded_amplitude_max": amplitudes.iter().copied().fold(f64::MIN, f64::max),
        "clean_amplitude_max": clean_amplitudes.iter().copied().fold(f64::MIN, f64::max),
        "banded": banded.iter().map(row).collect::<Vec<_>>(),
        "clean": clean.iter().map(row).collect::<Vec<_>>(),
    }))
}

fn packing_section(checks: &mut Checks) -> Res<Value> {
    println!("packings");
    let mut rows = Vec::new();
    let cases: [(SensorDesc, Effects, Packing, usize); 6] = [
        (ov(), Effects::sensor(), Packing::Csi2Raw10, 4820),
        (ov(), Effects::sensor(), Packing::Csi2Raw10, 4864),
        (ov(), Effects::sensor(), Packing::Unpacked16, 7744),
        (
            SensorDesc::rggb12(),
            Effects::white_noise(),
            Packing::Csi2Raw12,
            6084,
        ),
        (
            SensorDesc::rggb12(),
            Effects::white_noise(),
            Packing::Csi2Raw12,
            6144,
        ),
        (
            SensorDesc::mono8(),
            Effects::white_noise(),
            Packing::Raw8,
            1280,
        ),
    ];
    for (i, (sensor, effects, packing, stride)) in cases.into_iter().enumerate() {
        let g = Generator::new(sensor.clone(), flat(120.0, effects)?, SEED + 80)?;
        let frame = g.frame(0)?;
        let layout = RawLayout::new(&sensor, packing, stride)?;
        let padding = if i % 2 == 1 {
            Padding::Seeded {
                seed: SEED,
                frame: 0,
            }
        } else {
            Padding::Zero
        };
        let t = Instant::now();
        let bytes = layout.pack(&frame.samples, padding)?;
        let pack_ms = ms_since(t);
        let t = Instant::now();
        let back = layout.unpack(&bytes)?;
        let unpack_ms = ms_since(t);
        let round_trip = back == frame.samples;
        checks.add(
            &format!("{} {packing:?} stride {stride} round trip", sensor.name()),
            json!(round_trip),
            "true, and stride × rows bytes",
            round_trip && bytes.len() == stride * sensor.height() as usize,
        );
        rows.push(json!({
            "sensor": sensor.name(),
            "packing": format!("{packing:?}"),
            "stride": stride,
            "line_bytes": layout.line_bytes(),
            "frame_bytes": bytes.len(),
            "padding": if i % 2 == 1 { "seeded" } else { "zero" },
            "round_trip": round_trip,
            "pack_ms": pack_ms,
            "unpack_ms": unpack_ms,
        }));
    }
    Ok(json!(rows))
}

fn sharpness_section(checks: &mut Checks) -> Res<Value> {
    println!("slanted edge and gradient energy");
    let sensor = ov();
    let edge = Content::SlantedEdge {
        angle_deg: 5.0,
        dark: 100.0,
        bright: 600.0,
    };
    let clean = Generator::new(
        sensor.clone(),
        Scene::new("edge", edge.clone())?.with_effects(Effects::none())?,
        SEED + 90,
    )?;
    let noisy = Generator::new(sensor.clone(), Scene::new("edge", edge)?, SEED + 91)?;
    let region = Rect::new(1928 - 64, 1088 - 128, 128, 256);
    let f = clean.frame(0)?;
    let truth = truth_plane(&sensor, &f, region)?;
    let rounded = raw_plane(&sensor, &f, region)?;
    let want = box_edge_mtf50(5.0, 1.0);
    let truth_mtf = slanted_edge_mtf(&truth, truth.bounds())?;
    let rounded_mtf = slanted_edge_mtf(&rounded, rounded.bounds())?;
    checks.add(
        "noiseless 5° edge MTF50 (c/px)",
        json!(truth_mtf.mtf50),
        &format!("{want:.4} ± 2 %"),
        (truth_mtf.mtf50 - want).abs() <= 0.02 * want,
    );
    checks.add(
        "noiseless 5° edge angle (°)",
        json!(truth_mtf.angle_deg),
        "5 ± 0.05",
        (truth_mtf.angle_deg - 5.0).abs() <= 0.05,
    );
    let n = noisy.frame(0)?;
    let quads = raw_quads(&sensor, &n.samples, region)?;
    let quad_mtf = slanted_edge_mtf(&quads, quads.bounds())?;
    let zone = Generator::new(
        sensor.clone(),
        Scene::new(
            "zone plate",
            Content::ZonePlate {
                mean: 300.0,
                amplitude: 200.0,
            },
        )?
        .with_effects(Effects::none())?,
        SEED + 92,
    )?;
    let zf = zone.frame(0)?;
    let zone_region = Rect::new(1928 - 256, 1088 - 256, 512, 512);
    let zone_truth = truth_plane(&sensor, &zf, zone_region)?;
    Ok(json!({
        "region": region,
        "expected_box_mtf50": want,
        "noiseless_truth": truth_mtf,
        "noiseless_rounded_raw": rounded_mtf,
        "sensor_effects_quads": quad_mtf,
        "expected_quads_mtf50": want,
        "gradient_energy_edge_truth": gradient_energy(&truth, truth.bounds(), &[1, 2, 4, 8])?,
        "gradient_energy_zone_plate_truth": gradient_energy(
            &zone_truth,
            zone_truth.bounds(),
            &[1, 2, 4, 8]
        )?,
    }))
}

fn centring_section(checks: &mut Checks) -> Res<Value> {
    println!("centring marks through three read areas");
    let sensor = ov();
    let active = sensor.active();
    let marks = Marks::bench();
    let g = Generator::new(
        sensor.clone(),
        Scene::new("marks", Content::Marks(marks.clone()))?.with_effects(Effects::none())?,
        SEED + 100,
    )?;
    let f = g.frame(0)?;
    let full = truth_plane(
        &sensor,
        &f,
        Rect::new(0, 0, sensor.width(), sensor.height()),
    )?;
    let centres = marks.centres(active);
    let table = ReadArea::design_table();
    let mut rows = Vec::new();
    for (index, n, radius) in [(1usize, 1usize, 40.0), (3, 2, 20.0), (6, 3, 14.0)] {
        let area = table[index];
        let (ox, oy) = (
            area.origin.0.floor() as usize,
            area.origin.1.floor() as usize,
        );
        let (w, h) = (area.output.0 as usize, area.output.1 as usize);
        let plane = bin(&full, ox, oy, n, w, h)?;
        let report = centring(&plane, &area, &centres, radius)?;
        checks.add(
            &format!("centring {w}x{h}: failed marks, largest offset (output px)"),
            json!([report.failed, report.max_offset]),
            "[0, ≤ 0.01]",
            report.failed == 0 && report.max_offset <= 0.01,
        );
        rows.push(json!({
            "output": area.output,
            "origin": area.origin,
            "step": area.step,
            "radius": radius,
            "failed": report.failed,
            "max_offset": report.max_offset,
            "mean_offset": report.mean_offset,
        }));
    }
    Ok(json!({"marks": centres.len(), "outputs": rows}))
}

fn chart_section(checks: &mut Checks) -> Res<Value> {
    println!("chart truth");
    let sensor = ov();
    let active = sensor.active();
    let chart = Chart::bench();
    let g = Generator::new(
        sensor.clone(),
        Scene::new("chart", Content::Chart(chart.clone()))?.with_effects(Effects::none())?,
        SEED + 110,
    )?;
    let f = g.frame(0)?;
    let w = sensor.width() as usize;
    let (black, max) = (f64::from(sensor.black()), sensor.max_code());
    let mut patches = Vec::new();
    let (mut worst_signal, mut worst_truth_de) = (0.0f64, 0.0f64);
    for patch in chart.patches(active) {
        let (mut signal, mut raw, mut n) = ([0.0; 3], [0.0; 3], [0.0; 3]);
        for y in patch.rect.y..patch.rect.y + patch.rect.h {
            for x in patch.rect.x..patch.rect.x + patch.rect.w {
                let c = sensor.channel_at(x, y).rgb().ok_or("mono site")?;
                let i = y as usize * w + x as usize;
                signal[c] += f64::from(f.signal[i]);
                raw[c] += f64::from(f.samples[i] & max) - black;
                n[c] += 1.0;
            }
        }
        let signal = [0, 1, 2].map(|c| signal[c] / n[c]);
        let raw = [0, 1, 2].map(|c| raw[c] / n[c]);
        let to_linear = |v: [f64; 3]| [0, 1, 2].map(|c| v[c] * chart.wb_gains[c] / chart.white);
        let truth_error = patch_error(to_linear(signal), patch.linear_srgb);
        let raw_error = patch_error(to_linear(raw), patch.linear_srgb);
        if patch.kind != PatchKind::Saturated {
            for (got, want) in signal.iter().zip(&patch.camera_dn) {
                worst_signal = worst_signal.max((got - want).abs());
            }
            worst_truth_de = worst_truth_de.max(truth_error.delta_e2000);
        }
        patches.push(json!({
            "name": patch.name,
            "kind": patch.kind,
            "camera_dn": patch.camera_dn,
            "truth_mean": signal,
            "raw_mean": raw,
            "truth_delta_e2000": truth_error.delta_e2000,
            "raw_delta_e2000": raw_error.delta_e2000,
            "raw_delta_c": raw_error.delta_c,
        }));
    }
    checks.add(
        "chart truth means against camera DN (largest |error|, DN)",
        json!(worst_signal),
        "≤ 0.001",
        worst_signal <= 1e-3 && !patches.is_empty(),
    );
    checks.add(
        "chart truth ΔE2000 (largest, colour and grey patches)",
        json!(worst_truth_de),
        "≤ 0.001",
        worst_truth_de <= 1e-3,
    );
    Ok(json!({"chart": chart, "patches": patches}))
}

fn window_section(checks: &mut Checks) -> Res<Value> {
    println!("statistics window model");
    let active = ov().active();
    let (cx, cy) = active.center();
    let mut rows = Vec::new();
    for area in ReadArea::design_table() {
        let window = statistics_window(area, (16, 12))?;
        let (rw, rh) = area.size();
        let ex = area.origin.0.to_f64() + rw.to_f64() / 2.0 - cx;
        let ey = area.origin.1.to_f64() + rh.to_f64() / 2.0 - cy;
        let s = area.step.to_f64();
        rows.push(json!({
            "window": window,
            "read_area": [rw.to_f64(), rh.to_f64()],
            "centre_error_sensor_px": [ex, ey],
            "centre_error_output_px": [ex / s, ey / s],
        }));
        checks.add(
            &format!("window {:?}: zones cover every quad", area.output),
            json!(window.zones_cover),
            "true",
            window.zones_cover,
        );
        if area.output == (640, 480) {
            checks.add(
                "640x480 window 4x4 blocks",
                json!(window.blocks_4x4),
                "394400 (measured count)",
                window.blocks_4x4 == 394_400,
            );
        }
    }
    Ok(json!(rows))
}

fn traffic_section(checks: &mut Checks) -> Res<Value> {
    println!("bytes per frame");
    let sensor = ov();
    let mut rows = Vec::new();
    for stride in [4820usize, 4864] {
        let raw = RawLayout::new(&sensor, Packing::Csi2Raw10, stride)?;
        for (format, (w, h)) in [
            (PixelFormat::Nv12, (1920, 1080)),
            (PixelFormat::P010, (1920, 1080)),
            (PixelFormat::I420, (1920, 1080)),
            (PixelFormat::Yuy2, (1920, 1080)),
            (PixelFormat::Bgra, (1920, 1080)),
            (PixelFormat::Nv12, (1280, 720)),
            (PixelFormat::Nv12, (640, 480)),
            (PixelFormat::Nv12, (3840, 2160)),
            (PixelFormat::Nv12, (3852, 2176)),
        ] {
            let layout = ImageLayout::aligned(format, w, h, 64, 4096)?;
            let t = frame_traffic(&raw, &layout, true);
            if stride == 4820 && format == PixelFormat::Nv12 && (w, h) == (1920, 1080) {
                checks.add(
                    "1080p NV12 bytes per frame, every stage on",
                    json!(t.total),
                    "28 130 304 (the design's ≈ 28 MB), ≤ 30 MB",
                    t.total == 28_130_304 && t.total <= 30_000_000,
                );
            }
            rows.push(json!({
                "raw_stride": stride,
                "format": format,
                "output": [w, h],
                "traffic": t,
                "total_mb": t.total as f64 / 1e6,
            }));
        }
    }
    Ok(json!(rows))
}

fn temporal_section(checks: &mut Checks) -> Res<Value> {
    println!("temporal scenes");
    let sensor = ov();
    let active = sensor.active();
    let w = sensor.width() as usize;
    let mut edges = Vec::new();
    for &speed in &EDGE_SPEEDS {
        let content = Content::MovingEdge {
            speed,
            start: 1000.0,
            dark: 100.0,
            bright: 500.0,
        };
        let g = Generator::new(
            sensor.clone(),
            Scene::new("moving edge", content.clone())?.with_effects(Effects::none())?,
            SEED + 120,
        )?;
        let mut worst = 0.0f64;
        for frame in 0..9u64 {
            // The signal is an exact area mean, so the bright share of a row
            // sums to the edge's distance from the active area's left side.
            let signal = g.signal_plane(frame);
            let y = 1088usize;
            let bright_share: f64 = (active.x as usize..(active.x + active.w) as usize)
                .map(|x| (f64::from(signal[y * w + x]) - 100.0) / 400.0)
                .sum();
            let want = content.edge_position(active, frame).ok_or("no edge")?;
            worst = worst.max((f64::from(active.x) + bright_share - want).abs());
        }
        checks.add(
            &format!("moving edge {speed} px/frame position (largest error, px)"),
            json!(worst),
            "≤ 0.001",
            worst <= 1e-3,
        );
        edges.push(json!({"speed": speed, "frames": 9, "largest_position_error_px": worst}));
    }

    let step = Generator::new(
        sensor.clone(),
        flat(120.0, Effects::sensor())?.with_exposure(ExposurePlan::Step {
            at_frame: 5,
            factor: 2.0,
        })?,
        SEED + 121,
    )?;
    let region = Rect::new(1928 - 256, 1088 - 256, 512, 512);
    let mut frames = Vec::new();
    for index in 3..9u64 {
        let f = step.frame(index)?;
        let q = raw_quads(&sensor, &f.samples, region)?;
        let (mean, sd) = mean_sd(q.data())?;
        frames.push(json!({
            "frame": index,
            "mean": mean,
            "sd": sd,
            "exposure": f.exposure,
        }));
    }
    let mean_of = |i: usize| frames[i]["mean"].as_f64().unwrap_or(f64::NAN);
    let lines_of = |i: usize| {
        frames[i]["exposure"]["exposure_lines"]
            .as_f64()
            .unwrap_or(f64::NAN)
    };
    let ratio = (mean_of(2) + mean_of(3) + mean_of(4) + mean_of(5))
        / 4.0
        / ((mean_of(0) + mean_of(1)) / 2.0);
    checks.add(
        "×2 AE step: mean after over mean before",
        json!(ratio),
        "2 ± 1 %",
        (ratio - 2.0).abs() <= 0.02,
    );
    checks.add(
        "×2 AE step metadata: exposure lines before, after",
        json!([lines_of(1), lines_of(2)]),
        "[1000, 2000]",
        lines_of(1) == 1000.0 && lines_of(2) == 2000.0,
    );

    let still = Generator::new(sensor.clone(), flat(120.0, Effects::sensor())?, SEED + 122)?;
    let mut quads = Vec::new();
    for index in 0..8u64 {
        quads.push(raw_quads(&sensor, &still.frame(index)?.samples, region)?);
    }
    let bounds = quads[0].bounds();
    let temporal = temporal_sigma(&quads, bounds)?;
    let pair = pair_sigma(quads[0].data(), quads[1].data())?;
    checks.add(
        "static temporal σ over pair σ (quads, 8 frames)",
        json!(temporal / pair),
        "1 ± 3 %",
        (temporal / pair - 1.0).abs() <= 0.03,
    );
    Ok(json!({
        "moving_edges": edges,
        "ae_step": {"at_frame": 5, "factor": 2.0, "region": region, "frames": frames, "mean_ratio": ratio},
        "static": {"frames": 8, "temporal_sigma": temporal, "pair_sigma": pair},
    }))
}

fn throughput_section() -> Res<Value> {
    println!("generator speed, full-size frames, every sensor effect");
    let scenes: Vec<(&str, Content)> = vec![
        ("flat 120", Content::Flat { level: 120.0 }),
        (
            "ramp",
            Content::Ramp {
                from: 8.0,
                to: 900.0,
            },
        ),
        ("marks", Content::Marks(Marks::bench())),
        ("chart", Content::Chart(Chart::bench())),
        (
            "slanted edge",
            Content::SlantedEdge {
                angle_deg: 5.0,
                dark: 100.0,
                bright: 600.0,
            },
        ),
        (
            "zone plate",
            Content::ZonePlate {
                mean: 300.0,
                amplitude: 200.0,
            },
        ),
        (
            "texture",
            Content::Texture {
                low: 40.0,
                high: 700.0,
            },
        ),
        (
            "moving edge",
            Content::MovingEdge {
                speed: 2.0,
                start: 1000.0,
                dark: 100.0,
                bright: 500.0,
            },
        ),
    ];
    let mut rows = Vec::new();
    for (name, content) in scenes {
        let effects = Effects {
            defects: Some(DefectPlan::bench()),
            corrupt: Some(CorruptPlan::bench()),
            ..Effects::sensor()
        };
        let g = Generator::new(
            ov(),
            Scene::new(name, content)?.with_effects(effects)?,
            SEED + 130,
        )?;
        let mut times = Vec::new();
        for index in 0..3u64 {
            let t = Instant::now();
            let frame = g.frame(index)?;
            times.push(ms_since(t));
            drop(frame);
        }
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        let min = times.iter().copied().fold(f64::MAX, f64::min);
        println!("  {name}: {mean:.1} ms per frame (min {min:.1})");
        rows.push(json!({"scene": name, "frames": times.len(), "ms": times, "mean_ms": mean, "min_ms": min}));
    }
    Ok(json!({
        "threads": std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
        "scenes": rows,
    }))
}

fn dumps(dir: &std::path::Path) -> Res<Value> {
    println!("frame dumps");
    let sensor = ov();
    let mut written = Vec::new();
    let defects = Effects {
        defects: Some(DefectPlan::bench()),
        corrupt: Some(CorruptPlan::bench()),
        ..Effects::sensor()
    };
    let cases: [(&str, Scene, u64, Packing, usize, bool, bool); 3] = [
        (
            "flat120-defects-f1",
            flat(120.0, defects)?,
            1,
            Packing::Csi2Raw10,
            4820,
            false,
            true,
        ),
        (
            "edge5-f0",
            Scene::new(
                "edge",
                Content::SlantedEdge {
                    angle_deg: 5.0,
                    dark: 100.0,
                    bright: 600.0,
                },
            )?,
            0,
            Packing::Csi2Raw10,
            4864,
            true,
            false,
        ),
        (
            "chart-f0",
            Scene::new("chart", Content::Chart(Chart::bench()))?,
            0,
            Packing::Unpacked16,
            7744,
            false,
            false,
        ),
    ];
    for (stem, scene, index, packing, stride, seeded, truth) in cases {
        let g = Generator::new(sensor.clone(), scene, SEED + 140)?;
        let frame = g.frame(index)?;
        let layout = RawLayout::new(&sensor, packing, stride)?;
        let padding = if seeded {
            Padding::Seeded {
                seed: SEED + 140,
                frame: index,
            }
        } else {
            Padding::Zero
        };
        let options = WriteOptions {
            raw: Some((layout, padding)),
            truth,
        };
        for path in write_frame(dir, stem, &g, &frame, options)? {
            let bytes = fs::metadata(&path)?.len();
            println!("  {} ({bytes} bytes)", path.display());
            written.push(json!({"path": path, "bytes": bytes}));
        }
    }
    Ok(json!(written))
}

fn main() -> Res<()> {
    let out_dir = parse_out_dir()?;
    let report_path = out_dir.join("b1-report.json");
    let frames_dir = out_dir.join("frames");
    if report_path.exists() || frames_dir.exists() {
        return Err(format!(
            "{} or {} exists already: nothing is overwritten",
            report_path.display(),
            frames_dir.display()
        )
        .into());
    }
    let started = Instant::now();
    let mut checks = Checks(Vec::new());
    let mut report = Map::new();
    report.insert("sensor".into(), json!(ov()));
    report.insert("seed".into(), json!(SEED));
    report.insert("fit".into(), fit_section(&mut checks)?);
    report.insert("noise".into(), noise_section(&mut checks)?);
    report.insert("correlated".into(), correlated_section(&mut checks)?);
    report.insert("motif".into(), motif_section(&mut checks)?);
    report.insert("defects".into(), defects_section(&mut checks)?);
    report.insert("banding".into(), banding_section(&mut checks)?);
    report.insert("packing".into(), packing_section(&mut checks)?);
    report.insert("sharpness".into(), sharpness_section(&mut checks)?);
    report.insert("centring".into(), centring_section(&mut checks)?);
    report.insert("chart".into(), chart_section(&mut checks)?);
    report.insert("window".into(), window_section(&mut checks)?);
    report.insert("traffic".into(), traffic_section(&mut checks)?);
    report.insert("temporal".into(), temporal_section(&mut checks)?);
    report.insert("throughput".into(), throughput_section()?);
    fs::create_dir(&frames_dir)?;
    report.insert("dumps".into(), dumps(&frames_dir)?);
    let failed = checks.0.iter().filter(|c| c["pass"] != json!(true)).count();
    let total = checks.0.len();
    let verdict = if total > 0 && failed == 0 {
        "PASS"
    } else {
        "FAIL"
    };
    report.insert("checks".into(), json!(checks.0));
    report.insert(
        "verdict".into(),
        json!({"verdict": verdict, "checks": total, "failed": failed}),
    );
    report.insert("runtime_s".into(), json!(started.elapsed().as_secs_f64()));
    let mut file = File::create_new(&report_path)?;
    file.write_all(serde_json::to_string_pretty(&Value::Object(report))?.as_bytes())?;
    println!(
        "{verdict}: {} of {total} checks pass; report {}",
        total - failed,
        report_path.display()
    );
    if verdict == "PASS" {
        Ok(())
    } else {
        Err(format!("{failed} of {total} checks failed").into())
    }
}
