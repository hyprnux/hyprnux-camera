//! P4, P10 and the packing parity: what the sensor domain (S1-S4) does with
//! defects, corrupted high bits and the statistics window.
//!
//! **P4.** Full-size plans (the sensor region is the whole active area),
//! identity gain grid, so a sensor-plane value `v` maps back to the raw code
//! exactly: `(v − 1024)/16 + black`, rounded. The synth crate's truth table
//! scores the injected defects (1255 isolated, 40 couplets, 10 clusters per
//! frame): corrected when within 3 σ_local of the clean expected value; its
//! false positives are the non-defect samples whose code changed. Flat
//! fields at 55, 120 and 300 DN carry the correction rule (≥ 95 % of all
//! defects, ≥ 99 % of the isolated ones); the texture and chart scenes carry
//! the false-positive rule (< 0.01 % of the samples), their correction rates
//! reported too. S3 runs as the design builds it: each scene's device gets
//! its static map from a synthetic dark/flat calibration (see
//! [`calibrate_static_map`]), then the dynamic test at the default k and
//! t₀; the same frames without the map (a device before calibration or
//! learning) are reported beside it, not judged. High bits: unpacked frames 0, 1 and 2 of the corruption
//! plan (1390 scattered samples each, line 1000 of frame 1, 5 % of frame 2):
//! every corrupted sample in the region flagged, nothing else, and only
//! frame 2 flagged corrupt.
//!
//! **P10.** Per configuration: the plan's statistics window against the
//! synth crate's window model of the area the plan samples (bounds, quads,
//! row pairs, zones covering the quads); the slot's quad counter equal to
//! the model's quads; and the slot bit-identical over three runs of the same
//! frame and across the three raw layouts. The sampled area starts at the
//! aligned origin, except in the resampling demosaic mode (3840x2160),
//! which samples from the exact centre, (2, 37/8), where the design table
//! prints the aligned (2, 4) and a 0.625 sensor px centre error; the model of the aligned origin is reported beside it.
//!
//! **Parity.** Per configuration, one textured frame with defects through the
//! unpacked, packed and padded layouts gives the same sensor plane, slot and
//! output bytes.

use std::collections::HashSet;

use anyhow::{bail, Context, Result};
use gen::corrupt::CorruptPlan;
use gen::defects::{Defect, DefectGroup, DefectPlan};
use gen::generate::Generator;
use gen::metrics::dpc::{dpc_truth_table, DpcTable};
use gen::metrics::window::{statistics_window, Rational, ReadArea};
use gen::scene::{Chart, Content, Effects, Scene};
use gen::sensor::{Rect, SensorDesc};
use hyprnux_camera_stack_isp::cpu::{flag, SensorFrame};
use hyprnux_camera_stack_isp::{
    Colorimetry, Counter, DefectMap, DefectThresholds, OutputFormat, OutputLayout, Rect as IspRect,
};
use hyprnux_camera_stack_synth as gen;
use serde_json::{json, Value};

use super::rig::{Bench, OutputSize, RawPacking, Rig, CONFIGS, UNITY_WB};
use super::{round, stream, Indicators, SEED};

/// The full-size configuration: its sensor region is the active area.
const FULL: OutputSize = OutputSize::new(3852, 2176);
/// P4's frames per scene.
const P4_FRAMES: u64 = 2;
/// The static-map calibration: frames per level, the first frame, the
/// levels in DN above black, the noise margin and the motif allowance.
const MAP_FRAMES: u64 = 16;
const MAP_FIRST_FRAME: u64 = 1000;
const MAP_LEVELS: [f64; 3] = [0.0, 200.0, 600.0];
const MAP_K: f64 = 6.0;
const MAP_RELATIVE: f64 = 0.05;
/// P4's correction bounds and false-positive bound.
const ALL_RATE: f64 = 0.95;
const ISOLATED_RATE: f64 = 0.99;
const FALSE_POSITIVE_RATE: f64 = 1e-4;

fn synth_rect(r: IspRect) -> Rect {
    Rect::new(r.x, r.y, r.width, r.height)
}

/// The raw frame as the sensor domain left it: the input's codes (high bits
/// masked) outside the plane, the plane's values brought back to codes
/// inside it (identity gain only).
fn corrected_raw(sensor: &SensorDesc, before: &[u16], frame: &SensorFrame) -> Result<Vec<u16>> {
    let mask = sensor.max_code();
    let black = f64::from(sensor.black());
    let width = sensor.width() as usize;
    let mut after: Vec<u16> = before.iter().map(|v| v & mask).collect();
    let rect = frame.plane.rect();
    let values = frame.plane.values();
    for y in 0..rect.height as usize {
        for x in 0..rect.width as usize {
            let v = f64::from(values[y * rect.width as usize + x]);
            let code = ((v - 1024.0) / 16.0 + black)
                .round()
                .clamp(0.0, f64::from(mask));
            after[(rect.y as usize + y) * width + rect.x as usize + x] = code as u16;
        }
    }
    Ok(after)
}

fn defect_scene(name: &str, content: Content) -> Result<Scene> {
    Ok(Scene::new(name, content)?.with_effects(Effects {
        defects: Some(DefectPlan::bench()),
        ..Effects::sensor()
    })?)
}

/// The truth-table totals of one scene over its frames.
#[derive(Debug, Default)]
struct Score {
    all: (u64, u64),
    isolated: (u64, u64),
    false_positives: u64,
    checked: u64,
    tables: Vec<DpcTable>,
}

impl Score {
    fn rates(&self) -> (f64, f64, f64) {
        (
            self.all.0 as f64 / self.all.1 as f64,
            self.isolated.0 as f64 / self.isolated.1 as f64,
            self.false_positives as f64 / self.checked as f64,
        )
    }

    fn summary(&self) -> Value {
        let (all_rate, isolated_rate, fp_rate) = self.rates();
        json!({
            "all_rate": round(all_rate, 5),
            "isolated_rate": round(isolated_rate, 5),
            "false_positives": self.false_positives,
            "checked_samples": self.checked,
            "false_positive_pct": round(100.0 * fp_rate, 5),
        })
    }
}

/// Frames 0..P4_FRAMES of `generator` through `rig`, scored against the
/// truth table; refuses a scene with no defect or no checked sample.
fn score(
    bench: &Bench,
    rig: &mut Rig<'_>,
    generator: &Generator,
    defects: &[Defect],
    region: Rect,
) -> Result<Score> {
    let width = bench.sensor.width() as usize;
    let mut score = Score::default();
    for i in 0..P4_FRAMES {
        let (frame, sensor) =
            rig.run_generated(generator, RawPacking::Unpacked, i, UNITY_WB, 1.0)?;
        let after = corrected_raw(&bench.sensor, &frame.samples, &sensor)?;
        let table = dpc_truth_table(
            &bench.sensor,
            defects,
            &frame.samples,
            &after,
            |x, y| {
                let s = f64::from(frame.signal[y as usize * width + x as usize]);
                (
                    generator.expected_raw(x, y, s),
                    generator.sample_variance(x, y, s).sqrt(),
                )
            },
            region,
        )?;
        for row in &table.rows {
            score.all.0 += row.corrected;
            score.all.1 += row.total;
            if row.group == DefectGroup::Isolated {
                score.isolated.0 += row.corrected;
                score.isolated.1 += row.total;
            }
        }
        score.false_positives += table.false_positives;
        score.checked += table.checked_samples;
        score.tables.push(table);
    }
    if score.all.1 == 0 || score.isolated.1 == 0 || score.checked == 0 {
        bail!("the truth table scored no defect or no sample");
    }
    Ok(score)
}

/// The per-device static map, as the design's S3 builds it from "a
/// dark-frame/flat-frame calibration": [`MAP_FRAMES`] frames of the device
/// at each of [`MAP_LEVELS`] (lens covered, then two flat fields), frames
/// [`MAP_FIRST_FRAME`] onwards so none is a test frame. On each level's
/// mean frame a pixel is flagged when it differs from the median of its 8
/// same-colour neighbours at distance 2 (reflected inside the active area,
/// as S3 does) by more than `MAP_K·σ(m)/√N + MAP_RELATIVE·m`, with `m` the
/// median in DN above black and σ the noise model at the bench gain; the
/// relative term covers the uncorrected 4-cell motif (±2.4 %). The map is
/// the union over the levels. The generator's truth is read only to report
/// the map's hits, misses and extras.
fn calibrate_static_map(
    bench: &Bench,
    seed: u64,
    truth: &HashSet<(u32, u32)>,
) -> Result<(DefectMap, Value)> {
    let sensor = &bench.sensor;
    let (w, h) = (sensor.width(), sensor.height());
    let active = sensor.active();
    let (black, mask) = (f64::from(sensor.black()), sensor.max_code());
    let noise = bench.noise_at();
    let (a, b) = (f64::from(noise.a), f64::from(noise.b));
    let n = MAP_FRAMES as f64;
    let mut flagged = vec![false; sensor.samples()];
    let mut per_level = Vec::new();
    for level in MAP_LEVELS {
        let generator = Generator::new(
            sensor.clone(),
            defect_scene("defect calibration", Content::Flat { level })?,
            seed,
        )?;
        // At most 16 × 1023 per pixel: exact in u32.
        let mut sums = vec![0u32; sensor.samples()];
        for i in 0..MAP_FRAMES {
            let frame = generator.frame(MAP_FIRST_FRAME + i)?;
            for (sum, &v) in sums.iter_mut().zip(&frame.samples) {
                *sum += u32::from(v & mask);
            }
        }
        let mean = |x: u32, y: u32| f64::from(sums[(y * w + x) as usize]) / n - black;
        let reflect = |c: u32, lo: u32, hi: u32, up: bool| {
            if up {
                if c + 2 < hi {
                    c + 2
                } else {
                    c - 2
                }
            } else if c >= lo + 2 {
                c - 2
            } else {
                c + 2
            }
        };
        let (x_end, y_end) = (active.x + active.w, active.y + active.h);
        let mut count = 0u64;
        for y in active.y..y_end {
            let (ym, yp) = (
                reflect(y, active.y, y_end, false),
                reflect(y, active.y, y_end, true),
            );
            for x in active.x..x_end {
                let (xm, xp) = (
                    reflect(x, active.x, x_end, false),
                    reflect(x, active.x, x_end, true),
                );
                let mut around = [
                    mean(xm, y),
                    mean(xp, y),
                    mean(x, ym),
                    mean(x, yp),
                    mean(xm, ym),
                    mean(xp, yp),
                    mean(xp, ym),
                    mean(xm, yp),
                ];
                around.sort_by(f64::total_cmp);
                let median = ((around[3] + around[4]) / 2.0).max(0.0);
                let limit = MAP_K * ((a * median + b) / n).sqrt() + MAP_RELATIVE * median;
                if (mean(x, y) - median).abs() > limit {
                    flagged[(y * w + x) as usize] = true;
                    count += 1;
                }
            }
        }
        per_level.push(json!({ "level": level, "flagged": count }));
    }
    let points: Vec<(u32, u32)> = (0..h)
        .flat_map(|y| (0..w).map(move |x| (x, y)))
        .filter(|&(x, y)| flagged[(y * w + x) as usize])
        .collect();
    if points.is_empty() {
        bail!("the defect calibration flagged no pixel");
    }
    let hits = points.iter().filter(|p| truth.contains(p)).count();
    let map = DefectMap::from_points(w, h, &points)?;
    let value = json!({
        "seed": seed,
        "levels": per_level,
        "frames_per_level": MAP_FRAMES,
        "first_frame": MAP_FIRST_FRAME,
        "k": MAP_K,
        "relative": MAP_RELATIVE,
        "mapped": points.len(),
        "true_defects": truth.len(),
        "hits": hits,
        "missed": truth.len() - hits,
        "extras": points.len() - hits,
    });
    Ok((map, value))
}

pub fn p4(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(OutputFormat::Nv12, Colorimetry::default(), false, false);
    let mut rig = Rig::new(
        bench,
        RawPacking::Unpacked,
        FULL,
        &bench.identity,
        std::slice::from_ref(&config),
    )?;
    let region = synth_rect(rig.plan().sensor_rect);
    let scenes = [
        ("flat 55", Content::Flat { level: 55.0 }, true),
        ("flat 120", Content::Flat { level: 120.0 }, true),
        ("flat 300", Content::Flat { level: 300.0 }, true),
        (
            "texture",
            Content::Texture {
                low: 40.0,
                high: 700.0,
            },
            false,
        ),
        ("chart", Content::Chart(Chart::bench()), false),
    ];
    let mut rows = Vec::new();
    for (si, (name, content, correction_rule)) in scenes.into_iter().enumerate() {
        let seed = SEED + 0x40 + si as u64;
        let generator = Generator::new(bench.sensor.clone(), defect_scene(name, content)?, seed)?;
        let device = generator.defects().context("the scene has no defect map")?;
        let defects = device.defects().to_vec();
        let (map, calibration) = calibrate_static_map(bench, seed, &device.positions())?;
        rig.set_static_map(Some(map))?;
        let counted = score(bench, &mut rig, &generator, &defects, region)?;
        rig.set_static_map(None)?;
        let dynamic_only = score(bench, &mut rig, &generator, &defects, region)?;
        let (all_rate, isolated_rate, fp_rate) = counted.rates();
        let value = counted.summary();
        if correction_rule {
            out.add(
                "P4",
                format!("{name} corrections"),
                value.clone(),
                "≥ 95 % of all defects and ≥ 99 % of isolated ones within 3 σ_local",
                all_rate >= ALL_RATE && isolated_rate >= ISOLATED_RATE,
            );
        } else {
            out.add(
                "P4",
                format!("{name} false positives"),
                value.clone(),
                "false positives < 0.01 % of the samples",
                fp_rate < FALSE_POSITIVE_RATE,
            );
        }
        rows.push(json!({
            "scene": name,
            "seed": seed,
            "frames": P4_FRAMES,
            "static_map": calibration,
            "summary": value,
            "tables": counted.tables,
            "dynamic_only": {
                "summary": dynamic_only.summary(),
                "tables": dynamic_only.tables,
            },
        }));
    }
    let high_bits = high_bits(bench, &mut rig, region, out)?;
    Ok(json!({
        "region": region,
        "thresholds": {
            "k": DefectThresholds::DEFAULT_K,
            "t0_dn": DefectThresholds::DEFAULT_T0_DN,
        },
        "scenes": rows,
        "high_bits": high_bits,
    }))
}

/// The corruption plan's frames 0, 1 and 2 on a flat field, unpacked.
fn high_bits(
    bench: &Bench,
    rig: &mut Rig<'_>,
    region: Rect,
    out: &mut Indicators,
) -> Result<Value> {
    let scene = Scene::new("corrupt", Content::Flat { level: 120.0 })?.with_effects(Effects {
        corrupt: Some(CorruptPlan::bench()),
        ..Effects::sensor()
    })?;
    let seed = SEED + 0x48;
    let generator = Generator::new(bench.sensor.clone(), scene, seed)?;
    let mask = bench.sensor.max_code();
    let width = bench.sensor.width() as usize;
    let mut rows = Vec::new();
    for i in 0..3 {
        let (frame, sensor) =
            rig.run_generated(&generator, RawPacking::Unpacked, i, UNITY_WB, 1.0)?;
        let truth = frame.corrupt.as_ref().context("no corruption truth")?;
        let rect = sensor.plane.rect();
        let flags = sensor.plane.flags();
        let (mut injected, mut flagged, mut missed, mut false_flags) = (0u64, 0u64, 0u64, 0u64);
        for y in 0..rect.height as usize {
            for x in 0..rect.width as usize {
                let (ax, ay) = (rect.x as usize + x, rect.y as usize + y);
                let is_corrupt = frame.samples[ay * width + ax] & !mask != 0;
                let is_flagged = flags[y * rect.width as usize + x] & flag::CORRUPT != 0;
                injected += u64::from(is_corrupt);
                flagged += u64::from(is_flagged);
                missed += u64::from(is_corrupt && !is_flagged);
                false_flags += u64::from(is_flagged && !is_corrupt);
            }
        }
        let expect_corrupt = truth.heavy_fraction.is_some();
        let value = json!({
            "frame": i,
            "injected_in_region": injected,
            "truth_total": truth.total,
            "scattered": truth.scattered.len(),
            "line": truth.line,
            "heavy_fraction": truth.heavy_fraction,
            "flagged": flagged,
            "missed": missed,
            "false_flags": false_flags,
            "frame_flagged_corrupt": sensor.corrupt,
            "corrupt_counter": sensor.counter(Counter::Corrupt),
        });
        out.add(
            "P4",
            format!("high bits frame {i}"),
            value.clone(),
            "every corrupted sample flagged, 0 false flags, only the 5 % frame flagged corrupt",
            injected > 0 && missed == 0 && false_flags == 0 && sensor.corrupt == expect_corrupt,
        );
        rows.push(value);
    }
    Ok(json!({ "seed": seed, "region": region, "frames": rows }))
}

pub fn p10(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(OutputFormat::Nv12, Colorimetry::default(), false, false);
    let generator = Generator::new(
        bench.sensor.clone(),
        Scene::new(
            "texture",
            Content::Texture {
                low: 40.0,
                high: 700.0,
            },
        )?,
        SEED + 0x50,
    )?;
    let frame = generator.frame(0)?;
    let params = super::rig::frame_params(&frame, UNITY_WB, 1.0)?;
    let mut rows = Vec::new();
    for size in CONFIGS {
        let mut slots = Vec::new();
        let mut plan = None;
        for packing in RawPacking::ALL {
            let bytes = packing.pack(&bench.sensor, &frame)?;
            let mut rig = Rig::new(
                bench,
                packing,
                size,
                &bench.motif,
                std::slice::from_ref(&config),
            )?;
            let runs = if packing == RawPacking::PackedPadded {
                3
            } else {
                1
            };
            for _ in 0..runs {
                let sensor = rig.run(&bytes, &params)?;
                slots.push(sensor.stats.context("no statistics slot")?);
            }
            plan = Some(rig.plan().clone());
        }
        let Some(plan) = plan else {
            bail!("no plan for {}", size.name());
        };
        let rational = |r: hyprnux_camera_stack_isp::Ratio| -> Result<Rational> {
            Ok(Rational::new(
                i64::try_from(r.num())?,
                i64::try_from(r.den())?,
            )?)
        };
        let step = rational(plan.step)?;
        let zones = (plan.window.zones_x, plan.window.zones_y);
        // The area the plan samples: from the aligned origin, or from the
        // exact centre in the resampling demosaic modes.
        let area = ReadArea::at(
            plan.output,
            (
                rational(plan.sampling_origin.0)?,
                rational(plan.sampling_origin.1)?,
            ),
            step,
        )?;
        let model = statistics_window(area, zones)?;
        let aligned = statistics_window(
            ReadArea::new(
                plan.output,
                (i64::from(plan.read_origin.0), i64::from(plan.read_origin.1)),
                step,
            )?,
            zones,
        )?;
        let w = plan.window;
        let r = w.rect;
        let bounds_equal = i64::from(r.x) == model.x0
            && i64::from(r.y) == model.y0
            && i64::from(r.x + r.width) == model.x1
            && i64::from(r.y + r.height) == model.y1;
        let decoded = slots[0].decode();
        let quads_counted = decoded
            .counters
            .iter()
            .find(|(c, _)| *c == Counter::Quads)
            .map(|&(_, n)| i64::from(n));
        let identical = slots.windows(2).all(|p| p[0].words() == p[1].words());
        let value = json!({
            "window": r,
            "sampling_origin": [plan.sampling_origin.0.to_f64(), plan.sampling_origin.1.to_f64()],
            "model": { "x0": model.x0, "y0": model.y0, "x1": model.x1, "y1": model.y1 },
            "aligned_origin_model": {
                "origin": plan.read_origin,
                "x0": aligned.x0, "y0": aligned.y0, "x1": aligned.x1, "y1": aligned.y1,
                "quads": aligned.quads,
            },
            "quads": w.quads(),
            "model_quads": model.quads,
            "samples": w.samples(),
            "row_pairs": w.row_pairs(),
            "model_row_pairs": model.row_pairs,
            "model_blocks_4x4": model.blocks_4x4,
            "zones": [w.zones_x, w.zones_y],
            "model_zones_cover": model.zones_cover,
            "slot_quads": quads_counted,
            "slots_compared": slots.len(),
            "slots_identical": identical,
        });
        let pass = bounds_equal
            && i64::try_from(w.quads())? == model.quads
            && i64::from(w.row_pairs()) == model.row_pairs
            && model.zones_cover
            && quads_counted == Some(model.quads)
            && identical;
        out.add(
            "P10",
            size.name(),
            value.clone(),
            "window = read area rounded to quads; quads and row pairs = model; slot quads = model; slots bit-identical over 3 runs and 3 layouts",
            pass,
        );
        rows.push(json!({ "config": size.name(), "result": value }));
    }
    Ok(json!({
        "seed": SEED + 0x50,
        "measured_reference": { "1080p": 521_946, "640x480": 394_400, "note": "The measured counts on its own window (4x4 blocks over its read area); ours are quads of the read area rounded to quads" },
        "rows": rows,
    }))
}

pub fn parity(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(OutputFormat::Nv12, Colorimetry::default(), true, true);
    let generator = Generator::new(
        bench.sensor.clone(),
        defect_scene(
            "texture",
            Content::Texture {
                low: 40.0,
                high: 700.0,
            },
        )?,
        SEED + 0x58,
    )?;
    let frame = generator.frame(0)?;
    let params = super::rig::frame_params(&frame, UNITY_WB, 1.0)?;
    let mut rows = Vec::new();
    for size in CONFIGS {
        let mut results = Vec::new();
        for packing in RawPacking::ALL {
            let bytes = packing.pack(&bench.sensor, &frame)?;
            let mut rig = Rig::new(
                bench,
                packing,
                size,
                &bench.motif,
                std::slice::from_ref(&config),
            )?;
            let sensor = rig.run(&bytes, &params)?;
            let layout = rig.lane(0).output_layout();
            let (samples, padding) = split_padding(layout, rig.buffer(0))?;
            results.push((sensor, samples, padding));
        }
        let same = results.windows(2).all(|p| {
            p[0].0.plane == p[1].0.plane
                && p[0].0.stats.as_ref().map(|s| s.words().to_vec())
                    == p[1].0.stats.as_ref().map(|s| s.words().to_vec())
                && p[0].1 == p[1].1
        });
        let padding_same = results.windows(2).all(|p| p[0].2 == p[1].2);
        let value = json!({
            "layouts": RawPacking::ALL,
            "identical": same,
            "sample_bytes": results[0].1.len(),
            "padding_bytes": results[0].2.len(),
            "padding_identical": padding_same,
        });
        out.add(
            "P10",
            format!("{} packing parity", size.name()),
            value.clone(),
            "unpacked, packed 4820 and padded 4864 give identical sensor planes, slots and output \
             samples (row padding and the page tail hold no output and are not compared)",
            same,
        );
        if bench.gpu.is_some() {
            let outputs_same = results.windows(2).all(|p| p[0].1 == p[1].1);
            let pairs: Vec<Value> = results
                .windows(2)
                .zip(RawPacking::ALL.windows(2))
                .map(|(p, names)| byte_difference(names, &p[0].1, &p[1].1))
                .collect();
            out.add(
                "P1",
                format!("{} packed = unpacked on the GPU", size.name()),
                json!({
                    "layouts": RawPacking::ALL,
                    "identical": outputs_same,
                    "sample_bytes": results[0].1.len(),
                    "padding_identical": padding_same,
                    "pairs": pairs,
                }),
                "the GPU's output samples identical for unpacked, packed 4820 and padded 4864 \
                 (row padding and the page tail hold no output and are not compared)",
                outputs_same,
            );
        }
        rows.push(json!({ "config": size.name(), "result": value }));
    }
    Ok(json!({ "seed": SEED + 0x58, "rows": rows }))
}

/// An output buffer split into its samples (every plane's rows, padding
/// left out) and the rest: row padding and the page tail, which no stage
/// writes, so on the GPU they hold whatever the memory held before.
pub(crate) fn split_padding(layout: &OutputLayout, buffer: &[u8]) -> Result<(Vec<u8>, Vec<u8>)> {
    let mut samples = Vec::new();
    let mut padding = Vec::new();
    let mut at = 0usize;
    for plane in layout.planes() {
        for row in 0..plane.rows {
            let start = usize::try_from(plane.offset + u64::from(row) * u64::from(plane.stride))?;
            let samples_end = start + usize::try_from(plane.row_bytes)?;
            let end = start + usize::try_from(plane.stride)?;
            let gap = buffer.get(at..start).context("output planes overlap")?;
            padding.extend_from_slice(gap);
            samples.extend_from_slice(buffer.get(start..samples_end).context("short output")?);
            padding.extend_from_slice(buffer.get(samples_end..end).context("short output")?);
            at = end;
        }
    }
    padding.extend_from_slice(buffer.get(at..).context("short output")?);
    Ok((samples, padding))
}

/// How two output buffers' samples of one stream differ: the bytes that differ, the
/// largest byte difference and the first differing offset (a P1 failure's
/// detail, so the layout pair at fault is named).
fn byte_difference(names: &[RawPacking], a: &[u8], b: &[u8]) -> Value {
    let differing: Vec<(usize, u8)> = a
        .iter()
        .zip(b)
        .enumerate()
        .filter(|(_, (x, y))| x != y)
        .map(|(i, (x, y))| (i, x.abs_diff(*y)))
        .collect();
    json!({
        "pair": names,
        "same_length": a.len() == b.len(),
        "differing_bytes": differing.len(),
        "max_byte_difference": differing.iter().map(|&(_, d)| d).max().unwrap_or(0),
        "first_offsets": differing.iter().take(8).map(|&(i, _)| i).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use hyprnux_camera_stack_isp::RowAlign;

    use super::*;

    #[test]
    fn the_padding_split_keeps_every_sample_and_only_them() {
        let layout = OutputLayout::new(OutputFormat::Nv12, 854, 480, RowAlign::DEFAULT).unwrap();
        let mut buffer = vec![7u8; usize::try_from(layout.size()).unwrap()];
        for plane in layout.planes() {
            for row in 0..plane.rows {
                let start = (plane.offset + u64::from(row) * u64::from(plane.stride)) as usize;
                buffer[start..start + plane.row_bytes as usize].fill(1);
            }
        }
        let (samples, padding) = split_padding(&layout, &buffer).unwrap();
        assert_eq!(samples.len(), 854 * 480 * 3 / 2);
        assert!(samples.iter().all(|&b| b == 1));
        assert!(!padding.is_empty() && padding.iter().all(|&b| b == 7));
        assert_eq!(samples.len() + padding.len(), buffer.len());
        assert!(split_padding(&layout, &buffer[..100]).is_err());
    }
}
