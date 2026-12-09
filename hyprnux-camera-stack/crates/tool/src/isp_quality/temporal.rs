//! P12: the temporal filter (S6) at 1080p V1, on P010 full-range linear
//! streams (luma codes proportional to light), spatial on.
//!
//! - **Static σ.** 24 frames of a flat field at 120 DN through a temporal-on
//!   and a temporal-off stream of the same rig; the synth crate's temporal σ
//!   over frames 12-23 (the state settled) of the central half. Pass: on/off
//!   ≤ 0.6.
//! - **Ghosts.** Moving edges at 0.5, 2 and 8 sensor px per frame (bright
//!   400 DN on the left, dark 50 DN on the right, starting 200 px into the
//!   active area), 40 frames, through the temporal-on stream; the truth is
//!   the same scene without noise through a temporal-off stream (identity
//!   grid). A column's age is the frames since its truth last changed, so
//!   the band "8 frames behind the edge" is the (up to) 8 columns with the
//!   smallest age ≥ 8, central rows; the floor is the columns whose truth
//!   never changed, on the static bright side, 8 columns in from each end.
//!   The synth crate's ghost energy compares the band's mean square error
//!   with the floor's in the same frame. Pass: every frame from 16 on that
//!   has a band of at least 4 columns is under the floor. Each band's mean
//!   error (the trail itself, without the noise) is reported with its
//!   standard error, and the same ratio at younger and older ages.
//! - **AE step.** A flat field at 120 DN whose exposure doubles at frame 16
//!   (AE metadata with it), 36 frames, temporal on: the spatial σ of the
//!   central half in frames 16-20 over the mean of frames 30-35. Pass:
//!   ≤ 1.15.
//!
//! **Variants.** S6's motion test has two variants ([`TemporalVariant`]):
//! the design's (`doc`, the default) and `local3x3` (the noise read at the
//! 3x3 mean level with the 4-cell correlation, ages halved on an exposure
//! step). The bench runs the three checks once per variant asked for, on
//! the same seeds; with more than the default, each check's name starts
//! with its variant (`[local3x3] static σ`), every row counts toward P12,
//! and the section lists the headline numbers of the variants side by
//! side.

use anyhow::{bail, Result};
use gen::generate::Generator;
use gen::metrics::plane::{mean_sd, Plane};
use gen::metrics::temporal::{ghost_energy, step_sigma, temporal_sigma};
use gen::scene::{Content, Effects, ExposurePlan, Scene, EDGE_SPEEDS};
use gen::sensor::Rect;
use hyprnux_camera_stack_isp::{OutputFormat, StreamConfig, TemporalVariant, Transfer, Variant};
use hyprnux_camera_stack_synth as gen;
use serde_json::{json, Map, Value};

use super::rig::{Bench, OutputSize, RawPacking, Rig, UNITY_WB};
use super::{central, full_range, round, stream, Indicators, SEED};

const P1080_V1: OutputSize = OutputSize::with_variant(1920, 1080, Variant::V1);
const STATIC_FRAMES: u64 = 24;
const STATIC_FROM: usize = 12;
const STATIC_LIMIT: f64 = 0.6;
const EDGE_FRAMES: u64 = 40;
/// The first frame whose ghost is judged (the floor's state settled).
const EDGE_JUDGED_FROM: u64 = 16;
/// "Within 8 frames": the band's age.
const GHOST_AGE: u64 = 8;
const BAND_COLUMNS: usize = 8;
const MIN_BAND_COLUMNS: usize = 4;
const STEP_AT: u64 = 16;
const STEP_FRAMES: u64 = 36;
const STEP_LIMIT: f64 = 1.15;

/// P12 for each of `variants`, in order (see the module doc).
pub fn p12(bench: &Bench, out: &mut Indicators, variants: &[TemporalVariant]) -> Result<Value> {
    if variants.is_empty() {
        bail!("P12 needs at least one temporal variant");
    }
    let named = variants != [TemporalVariant::Doc];
    let off = stream(
        OutputFormat::P010,
        full_range(Transfer::Linear),
        false,
        true,
    );
    let mut runs = Map::new();
    let mut headlines = Vec::new();
    for &variant in variants {
        let on = StreamConfig {
            temporal_variant: variant,
            ..stream(OutputFormat::P010, full_range(Transfer::Linear), true, true)
        };
        let prefix = if named {
            format!("[{}] ", variant.name())
        } else {
            String::new()
        };
        let static_value = static_sigma(bench, out, &prefix, &on, &off)?;
        let ghosts = ghosts(bench, out, &prefix, &on, &off)?;
        let step = ae_step(bench, out, &prefix, &on)?;
        let run = json!({ "static": static_value, "ghosts": ghosts, "ae_step": step });
        headlines.push(headline(&run));
        runs.insert(variant.name().to_owned(), run);
    }
    let side_by_side: Vec<Value> = headlines[0]
        .iter()
        .enumerate()
        .map(|(i, (metric, _))| {
            let mut row = Map::new();
            row.insert("metric".to_owned(), json!(metric));
            for (variant, numbers) in variants.iter().zip(&headlines) {
                let value = numbers.get(i).map_or(Value::Null, |n| n.1.clone());
                row.insert(variant.name().to_owned(), value);
            }
            Value::Object(row)
        })
        .collect();
    Ok(json!({ "variants": runs, "side_by_side": side_by_side }))
}

/// One variant's headline numbers, each with what it is and its pass rule.
fn headline(run: &Value) -> Vec<(String, Value)> {
    let mut rows = vec![(
        "static σ on/off (pass ≤ 0.6)".to_owned(),
        run["static"]["ratio"].clone(),
    )];
    for ghost in run["ghosts"].as_array().into_iter().flatten() {
        let s = &ghost["summary"];
        let speed = &s["speed_px_per_frame"];
        rows.push((
            format!("ghost at {speed} px/frame: worst energy ratio"),
            s["worst_ratio"].clone(),
        ));
        rows.push((
            format!("ghost at {speed} px/frame: frames over the floor (pass 0)"),
            s["frames_over_floor"].clone(),
        ));
    }
    rows.push((
        "AE ×2 step: max σ ratio (pass ≤ 1.15)".to_owned(),
        run["ae_step"]["result"]["max_ratio"].clone(),
    ));
    rows
}

fn static_sigma(
    bench: &Bench,
    out: &mut Indicators,
    prefix: &str,
    on: &StreamConfig,
    off: &StreamConfig,
) -> Result<Value> {
    let seed = SEED + 0x90;
    let generator = Generator::new(
        bench.sensor.clone(),
        Scene::new("flat", Content::Flat { level: 120.0 })?,
        seed,
    )?;
    let mut rig = Rig::new(
        bench,
        RawPacking::PackedPadded,
        P1080_V1,
        &bench.motif,
        &[on.clone(), off.clone()],
    )?;
    let (mut with, mut without) = (Vec::new(), Vec::new());
    for i in 0..STATIC_FRAMES {
        rig.run_generated(&generator, RawPacking::PackedPadded, i, UNITY_WB, 1.0)?;
        with.push(rig.luma(0)?);
        without.push(rig.luma(1)?);
    }
    let region = central(with[0].width(), with[0].height(), 0.5);
    let s_on = temporal_sigma(&with[STATIC_FROM..], region)?;
    let s_off = temporal_sigma(&without[STATIC_FROM..], region)?;
    let ratio = s_on / s_off;
    let value = json!({
        "sigma_on_codes": round(s_on, 4),
        "sigma_off_codes": round(s_off, 4),
        "ratio": round(ratio, 4),
        "frames": [STATIC_FROM, STATIC_FRAMES],
        "seed": seed,
    });
    out.add(
        "P12",
        format!("{prefix}static σ"),
        value.clone(),
        "temporal σ on/off ≤ 0.6 on a static flat field",
        ratio <= STATIC_LIMIT,
    );
    Ok(value)
}

/// Per column of `rows`, whether any value differs between two planes.
fn changed_columns(a: &Plane, b: &Plane, rows: Rect) -> Vec<bool> {
    (0..a.width())
        .map(|x| (rows.y as usize..(rows.y + rows.h) as usize).any(|y| a.get(x, y) != b.get(x, y)))
        .collect()
}

/// The mean of (a − b) over `region` and its standard error.
fn mean_error(a: &Plane, b: &Plane, region: Rect) -> Result<(f64, f64)> {
    let (va, vb) = (a.values(region)?, b.values(region)?);
    let d: Vec<f64> = va.iter().zip(&vb).map(|(x, y)| x - y).collect();
    let (m, sd) = mean_sd(&d)?;
    Ok((m, sd / (d.len() as f64).sqrt()))
}

/// The columns, as a rectangle over `rows`, of up to `BAND_COLUMNS` with
/// the smallest age in `[from, to)`; `None` below `MIN_BAND_COLUMNS`.
fn band(ages: &[Option<u64>], from: u64, to: u64, rows: Rect) -> Option<Rect> {
    let mut columns: Vec<(u64, usize)> = ages
        .iter()
        .enumerate()
        .filter_map(|(x, a)| a.filter(|&a| a >= from && a < to).map(|a| (a, x)))
        .collect();
    columns.sort_unstable();
    columns.truncate(BAND_COLUMNS);
    if columns.len() < MIN_BAND_COLUMNS {
        return None;
    }
    let lo = columns.iter().map(|c| c.1).min()?;
    let hi = columns.iter().map(|c| c.1).max()?;
    // The band must be contiguous: ages fall monotonically toward the edge.
    if hi - lo + 1 != columns.len() {
        return None;
    }
    Some(Rect::new(lo as u32, rows.y, (hi - lo + 1) as u32, rows.h))
}

fn ghosts(
    bench: &Bench,
    out: &mut Indicators,
    prefix: &str,
    on: &StreamConfig,
    off: &StreamConfig,
) -> Result<Value> {
    let mut results = Vec::new();
    for (si, speed) in EDGE_SPEEDS.into_iter().enumerate() {
        let content = Content::MovingEdge {
            speed,
            start: 200.0,
            dark: 50.0,
            bright: 400.0,
        };
        let seed = SEED + 0xA0 + si as u64;
        let noisy = Generator::new(
            bench.sensor.clone(),
            Scene::new("moving edge", content.clone())?,
            seed,
        )?;
        let clean = Generator::new(
            bench.sensor.clone(),
            Scene::new("moving edge", content)?.with_effects(Effects::none())?,
            seed,
        )?;
        let mut rig = Rig::new(
            bench,
            RawPacking::PackedPadded,
            P1080_V1,
            &bench.motif,
            &[on.clone(), off.clone()],
        )?;
        let mut truth_rig = Rig::new(
            bench,
            RawPacking::PackedPadded,
            P1080_V1,
            &bench.identity,
            std::slice::from_ref(off),
        )?;
        let mut last_change: Vec<Option<u64>> = Vec::new();
        let mut ever_changed: Vec<bool> = Vec::new();
        let mut previous: Option<Plane> = None;
        let mut frames = Vec::new();
        for t in 0..EDGE_FRAMES {
            rig.run_generated(&noisy, RawPacking::PackedPadded, t, UNITY_WB, 1.0)?;
            truth_rig.run_generated(&clean, RawPacking::PackedPadded, t, UNITY_WB, 1.0)?;
            let output = rig.luma(0)?;
            let unfiltered = rig.luma(1)?;
            let truth = truth_rig.luma(0)?;
            let rows = central(truth.width(), truth.height(), 0.5);
            if let Some(prev) = &previous {
                for (x, changed) in changed_columns(prev, &truth, rows).into_iter().enumerate() {
                    if changed {
                        last_change[x] = Some(t);
                        ever_changed[x] = true;
                    }
                }
            } else {
                last_change = vec![None; truth.width()];
                ever_changed = vec![false; truth.width()];
            }
            let ages: Vec<Option<u64>> = last_change.iter().map(|c| c.map(|c| t - c)).collect();
            previous = Some(truth.clone());
            if t < EDGE_JUDGED_FROM {
                continue;
            }
            // The floor: the static columns left of the first changed one.
            let Some(first) = ever_changed.iter().position(|&c| c) else {
                continue;
            };
            if first < 24 {
                bail!("speed {speed}: no static floor left of the edge");
            }
            let floor = Rect::new(8, rows.y, (first - 16) as u32, rows.h);
            let Some(region) = band(&ages, GHOST_AGE, u64::MAX, rows) else {
                continue;
            };
            let g = ghost_energy(&output, &truth, region, floor)?;
            let g_off = ghost_energy(&unfiltered, &truth, region, floor)?;
            let (bias, bias_se) = mean_error(&output, &truth, region)?;
            let by_age: Vec<Value> = [(0, 4), (4, 8), (16, 32)]
                .into_iter()
                .filter_map(|(a, b)| {
                    band(&ages, a, b, rows).and_then(|r| {
                        ghost_energy(&output, &truth, r, floor)
                            .ok()
                            .map(|e| json!({ "ages": [a, b], "ratio": round(e.ratio, 4) }))
                    })
                })
                .collect();
            frames.push(json!({
                "frame": t,
                "band": region,
                "ratio": round(g.ratio, 4),
                "limit": round(g.limit, 4),
                "under_floor": g.under_floor,
                "ratio_temporal_off": round(g_off.ratio, 4),
                "band_mean_error_codes": round(bias, 4),
                "band_mean_error_se": round(bias_se, 4),
                "other_ages": by_age,
            }));
        }
        let judged = frames.len();
        let worst = frames
            .iter()
            .filter_map(|f| f["ratio"].as_f64())
            .fold(0.0, f64::max);
        let over = frames.iter().filter(|f| f["under_floor"] == false).count();
        let value = json!({
            "speed_px_per_frame": speed,
            "seed": seed,
            "frames_judged": judged,
            "frames_over_floor": over,
            "worst_ratio": round(worst, 4),
        });
        out.add(
            "P12",
            format!("{prefix}ghost at {speed} px/frame"),
            value.clone(),
            "ghost energy 8 frames behind the moving edge under the floor (synth ghost_energy), every judged frame",
            judged > 0 && over == 0,
        );
        results.push(json!({ "summary": value, "frames": frames }));
    }
    Ok(json!(results))
}

fn ae_step(bench: &Bench, out: &mut Indicators, prefix: &str, on: &StreamConfig) -> Result<Value> {
    let seed = SEED + 0xB0;
    let scene = Scene::new("ae step", Content::Flat { level: 120.0 })?.with_exposure(
        ExposurePlan::Step {
            at_frame: STEP_AT,
            factor: 2.0,
        },
    )?;
    let generator = Generator::new(bench.sensor.clone(), scene, seed)?;
    let mut rig = Rig::new(
        bench,
        RawPacking::PackedPadded,
        P1080_V1,
        &bench.motif,
        std::slice::from_ref(on),
    )?;
    let mut planes = Vec::new();
    for i in 0..STEP_FRAMES {
        rig.run_generated(&generator, RawPacking::PackedPadded, i, UNITY_WB, 1.0)?;
        planes.push(rig.luma(0)?);
    }
    let region = central(planes[0].width(), planes[0].height(), 0.5);
    let at = STEP_AT as usize;
    let result = step_sigma(&planes[at..at + 5], &planes[30..36], region)?;
    out.add(
        "P12",
        format!("{prefix}AE ×2 step"),
        json!({ "max_ratio": round(result.max_ratio, 4), "steady_codes": round(result.steady, 4) }),
        "spatial σ in the 5 frames after the ×2 step ≤ 1.15 × steady",
        result.max_ratio <= STEP_LIMIT,
    );
    Ok(json!({ "seed": seed, "step_at": STEP_AT, "result": result }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_headline_lists_every_check_in_order() {
        let run = json!({
            "static": { "ratio": 0.52 },
            "ghosts": [
                { "summary": { "speed_px_per_frame": 0.5, "worst_ratio": 1.3, "frames_over_floor": 2 } },
                { "summary": { "speed_px_per_frame": 8.0, "worst_ratio": 1.6, "frames_over_floor": 24 } },
            ],
            "ae_step": { "result": { "max_ratio": 1.21 } },
        });
        let rows = headline(&run);
        let names: Vec<&str> = rows.iter().map(|r| r.0.as_str()).collect();
        assert_eq!(
            names,
            [
                "static σ on/off (pass ≤ 0.6)",
                "ghost at 0.5 px/frame: worst energy ratio",
                "ghost at 0.5 px/frame: frames over the floor (pass 0)",
                "ghost at 8.0 px/frame: worst energy ratio",
                "ghost at 8.0 px/frame: frames over the floor (pass 0)",
                "AE ×2 step: max σ ratio (pass ≤ 1.15)",
            ]
        );
        assert_eq!(rows[0].1, 0.52);
        assert_eq!(rows[4].1, 24);
        assert_eq!(rows[5].1, 1.21);
    }
}
