//! Our side of P7, on statistically equivalent scenes (pm's decision: A's
//! bench cannot read our frames, so P7 is computed on scenes generated from
//! the same description, ≥ 36 frame pairs each, and is not counted).
//!
//! One 1080p V1 rig (the planner's choice at 1080p), temporal off, four
//! streams from the same sensor run:
//!
//! - domain L: P010 full range, gamma 1 (σ before any tone curve), spatial
//!   denoise on and off;
//! - domain D: NV12 full range, gamma 1/2.2, 8-bit Y′, spatial on and off;
//!
//! black 64, white balance unity (the grey-world gains of a grey scene),
//! CCM identity, contrast 1. Per scene, `pairs` pairs of consecutive frames:
//!
//! - flat fields at 55, 120 and 300 DN (motif, correlated noise, calibrated
//!   motif grid): σ, the sd of a pair's luma difference over √2 on the
//!   central 80 %, its mean and standard error over pairs; and per frame the
//!   p2 and p4 alternation of every 64x64 tile;
//! - the floor: a uniform field at 120 DN with white noise only, through
//!   the identity grid, the same measures;
//! - a 5° slanted edge (100 → 600 DN): MTF50 by the synth crate's e-SFR on
//!   a 128x256 window on the edge, per frame;
//! - the texture (40-700 DN): offset-1 gradient energy on the central 80 %,
//!   per frame.
//!
//! Each result carries its domain line. The checks (all NOT COUNTED): the
//! pair count gives our σ a 10 % margin of at least 3 SE; and P7's second
//! branch, our period-2 alternation under its floor in every frame (the
//! frame's tile median ≤ the floor frame's tile mean + 3 SE). The
//! comparison with A's numbers belongs to the session that runs A.
//!
//! The scene description written next to the report
//! ([`super::EQUIVALENCE_NAME`]) holds everything the other side needs to
//! generate equivalent frames: the sensor, the generator's noise, motif,
//! phase variance and correlation, every scene with its seed and frame
//! indices, the size and read area, the domains and the pair count.

use anyhow::{bail, Result};
use gen::generate::Generator;
use gen::metrics::alternation::{alternation, grid_tiles, AlternationSummary};
use gen::metrics::noise::plane_pair_sigma;
use gen::metrics::plane::{mean_sd, Plane};
use gen::metrics::sharpness::{gradient_energy, slanted_edge_mtf};
use gen::scene::{Content, Effects, Scene};
use gen::sensor::Rect;
use hyprnux_camera_stack_isp::{GainGrid, OutputFormat, StreamConfig, Transfer, Variant};
use hyprnux_camera_stack_synth as gen;
use serde::Serialize;
use serde_json::{json, Value};

use super::noise::within_floor;
use super::rig::{Bench, OutputSize, RawPacking, Rig, UNITY_WB};
use super::{central, full_range, round, stream, Indicators, SEED};

const SIZE: OutputSize = OutputSize::with_variant(1920, 1080, Variant::V1);
/// A's build and its 1080p alternation against its floor.
const A_BUILD: &str = "v0.7.2+3-45243b05";
const A_ALTERNATION_PCT: f64 = 0.331;
const A_FLOOR_PCT: f64 = 0.197;
const MARGIN: f64 = 0.10;

/// One measured lane: domain and spatial switch.
#[derive(Debug, Clone, Copy, Serialize)]
struct Lane {
    domain: &'static str,
    spatial: bool,
    gamma: &'static str,
    bits: u8,
}

const LANES: [Lane; 4] = [
    Lane {
        domain: "L",
        spatial: true,
        gamma: "1",
        bits: 10,
    },
    Lane {
        domain: "L",
        spatial: false,
        gamma: "1",
        bits: 10,
    },
    Lane {
        domain: "D",
        spatial: true,
        gamma: "1/2.2",
        bits: 8,
    },
    Lane {
        domain: "D",
        spatial: false,
        gamma: "1/2.2",
        bits: 8,
    },
];

fn lane_config(lane: Lane) -> StreamConfig {
    match lane.domain {
        "L" => stream(
            OutputFormat::P010,
            full_range(Transfer::Linear),
            false,
            lane.spatial,
        ),
        _ => stream(
            OutputFormat::Nv12,
            full_range(Transfer::Gamma22),
            false,
            lane.spatial,
        ),
    }
}

/// What a scene is measured for.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
enum Measure {
    /// σ from pairs and per-frame alternation.
    Noise,
    /// MTF50 per frame.
    Edge,
    /// Offset-1 gradient energy per frame.
    Texture,
}

/// One scene of the P7 set.
#[derive(Debug, Clone, Serialize)]
struct P7Scene {
    name: &'static str,
    scene: Scene,
    seed: u64,
    measure: Measure,
    /// Gain grid: the calibrated motif, or identity for the floor.
    grid: &'static str,
}

fn scenes() -> Result<Vec<P7Scene>> {
    let flat = |name, level, seed| -> Result<P7Scene> {
        Ok(P7Scene {
            name,
            scene: Scene::new(name, Content::Flat { level })?,
            seed,
            measure: Measure::Noise,
            grid: "motif",
        })
    };
    Ok(vec![
        flat("flat-55", 55.0, SEED + 0xC0)?,
        flat("flat-120", 120.0, SEED + 0xC1)?,
        flat("flat-300", 300.0, SEED + 0xC2)?,
        P7Scene {
            name: "floor-120",
            scene: Scene::new("floor-120", Content::Flat { level: 120.0 })?
                .with_effects(Effects::white_noise())?,
            seed: SEED + 0xC3,
            measure: Measure::Noise,
            grid: "identity",
        },
        P7Scene {
            name: "slanted-edge-5",
            scene: Scene::new(
                "slanted-edge-5",
                Content::SlantedEdge {
                    angle_deg: 5.0,
                    dark: 100.0,
                    bright: 600.0,
                },
            )?,
            seed: SEED + 0xC4,
            measure: Measure::Edge,
            grid: "motif",
        },
        P7Scene {
            name: "texture",
            scene: Scene::new(
                "texture",
                Content::Texture {
                    low: 40.0,
                    high: 700.0,
                },
            )?,
            seed: SEED + 0xC5,
            measure: Measure::Texture,
            grid: "motif",
        },
    ])
}

/// The domain line of one lane and scene.
fn domain_line(lane: Lane, scene: &P7Scene, frames: u64) -> String {
    format!(
        "domain={} black=64 wb=1,1,1,1 ccm=identity contrast=1 gamma={} bits={} size=1920x1080 \
         scene={} seed={:#x} frames=0..{} temporal=off spatial={} A={A_BUILD}",
        lane.domain,
        lane.gamma,
        lane.bits,
        scene.name,
        scene.seed,
        frames,
        if lane.spatial { "on" } else { "off" },
    )
}

/// Mean and standard error of a sample.
fn mean_se(values: &[f64]) -> Result<(f64, f64)> {
    let (m, sd) = mean_sd(values)?;
    Ok((m, sd / (values.len() as f64).sqrt()))
}

/// Per-lane, per-frame measures of one scene.
#[derive(Debug, Default)]
struct Series {
    sigma: Vec<f64>,
    alternation: Vec<AlternationSummary>,
    mtf50: Vec<f64>,
    gradient: Vec<f64>,
}

fn run_scene(
    rig: &mut Rig<'_>,
    item: &P7Scene,
    generator: &Generator,
    pairs: u32,
) -> Result<Vec<Series>> {
    let mut series: Vec<Series> = LANES.iter().map(|_| Series::default()).collect();
    for pair in 0..u64::from(pairs) {
        let mut frames: [Vec<Plane>; 2] = [Vec::new(), Vec::new()];
        for (k, lumas) in frames.iter_mut().enumerate() {
            rig.run_generated(
                generator,
                RawPacking::PackedPadded,
                2 * pair + k as u64,
                UNITY_WB,
                1.0,
            )?;
            for (li, s) in series.iter_mut().enumerate() {
                let luma = rig.luma(li)?;
                let (w, h) = (luma.width(), luma.height());
                match item.measure {
                    Measure::Noise => {
                        s.alternation.push(alternation(&luma, &grid_tiles(&luma))?);
                    }
                    Measure::Edge => {
                        let region = Rect::new(w as u32 / 2 - 64, h as u32 / 2 - 128, 128, 256);
                        s.mtf50.push(slanted_edge_mtf(&luma, region)?.mtf50);
                    }
                    Measure::Texture => {
                        let energy = gradient_energy(&luma, central(w, h, 0.8), &[1])?;
                        s.gradient.push(energy[0].1);
                    }
                }
                lumas.push(luma);
            }
        }
        if item.measure == Measure::Noise {
            for ((s, a), b) in series.iter_mut().zip(&frames[0]).zip(&frames[1]) {
                let region = central(a.width(), a.height(), 0.8);
                s.sigma.push(plane_pair_sigma(a, b, region)?);
            }
        }
    }
    Ok(series)
}

/// The P7 run; returns the section and the scene description.
pub fn p7(bench: &Bench, out: &mut Indicators, pairs: u32) -> Result<(Value, Value)> {
    let configs: Vec<StreamConfig> = LANES.iter().map(|&l| lane_config(l)).collect();
    let items = scenes()?;
    let mut sections = Vec::new();
    let mut floor_series: Option<Vec<Series>> = None;
    let mut noise_series: Vec<(&P7Scene, Vec<Series>)> = Vec::new();
    let mut plan_json = Value::Null;
    for item in &items {
        let grid: &GainGrid = if item.grid == "identity" {
            &bench.identity
        } else {
            &bench.motif
        };
        let mut rig = Rig::new(bench, RawPacking::PackedPadded, SIZE, grid, &configs)?;
        let plan = rig.plan();
        plan_json = json!({
            "read_origin": plan.read_origin,
            "step": plan.step.to_f64(),
            "sampling_origin": [plan.sampling_origin.0.to_f64(), plan.sampling_origin.1.to_f64()],
            "mode": format!("{:?}", plan.mode),
            "variant": "V1",
        });
        let generator = Generator::new(bench.sensor.clone(), item.scene.clone(), item.seed)?;
        let series = run_scene(&mut rig, item, &generator, pairs)?;
        let frames = 2 * u64::from(pairs);
        let mut lanes = Vec::new();
        for (lane, s) in LANES.iter().zip(&series) {
            let mut v = json!({
                "line": domain_line(*lane, item, frames),
                "domain": lane.domain,
                "spatial": lane.spatial,
            });
            match item.measure {
                Measure::Noise => {
                    let (m, se) = mean_se(&s.sigma)?;
                    let full = if lane.bits == 10 { 1023.0 } else { 255.0 };
                    let p2: Vec<f64> = s.alternation.iter().map(|a| a.p2_median).collect();
                    let p4: Vec<f64> = s.alternation.iter().map(|a| a.p4_median).collect();
                    let (p2m, p2se) = mean_se(&p2)?;
                    let (p4m, p4se) = mean_se(&p4)?;
                    v["sigma_codes"] = json!(round(m, 5));
                    v["sigma_se_codes"] = json!(round(se, 5));
                    v["sigma_pct_of_full_scale"] = json!(round(100.0 * m / full, 5));
                    v["pairs"] = json!(s.sigma.len());
                    v["p2_median_pct_mean"] = json!(round(p2m, 5));
                    v["p2_median_pct_se"] = json!(round(p2se, 5));
                    v["p4_median_pct_mean"] = json!(round(p4m, 5));
                    v["p4_median_pct_se"] = json!(round(p4se, 5));
                    if item.grid == "motif" {
                        out.add(
                            "P7",
                            format!("{} {}{} pairs resolve 10 %", item.name, lane.domain, if lane.spatial { "" } else { " spatial off" }),
                            json!({ "sigma": round(m, 5), "se": round(se, 5), "pairs": s.sigma.len() }),
                            "10 % of our σ ≥ 3 SE (statistical equivalence; NOT COUNTED)",
                            MARGIN * m >= 3.0 * se,
                        );
                    }
                }
                Measure::Edge => {
                    let (m, se) = mean_se(&s.mtf50)?;
                    v["mtf50_cycles_per_px"] = json!(round(m, 5));
                    v["mtf50_se"] = json!(round(se, 5));
                    v["frames"] = json!(s.mtf50.len());
                }
                Measure::Texture => {
                    let (m, se) = mean_se(&s.gradient)?;
                    v["gradient_energy_offset1"] = json!(round(m, 5));
                    v["gradient_energy_se"] = json!(round(se, 5));
                    v["frames"] = json!(s.gradient.len());
                }
            }
            lanes.push(v);
        }
        sections.push(json!({ "scene": item.name, "seed": item.seed, "lanes": lanes }));
        if item.measure == Measure::Noise {
            if item.grid == "identity" {
                floor_series = Some(series);
            } else {
                noise_series.push((item, series));
            }
        }
    }
    let Some(floor) = floor_series else {
        bail!("P7 ran without its floor scene");
    };
    let mut branch = Vec::new();
    for (item, series) in &noise_series {
        for ((lane, s), f) in LANES.iter().zip(series).zip(&floor) {
            if s.alternation.len() != f.alternation.len() || s.alternation.is_empty() {
                bail!(
                    "P7: {} and its floor have different frame counts",
                    item.name
                );
            }
            let under = s
                .alternation
                .iter()
                .zip(&f.alternation)
                .filter(|(a, b)| within_floor(a, b))
                .count();
            let n = s.alternation.len();
            let value = json!({
                "frames": n,
                "frames_under_floor": under,
                "a_reference": { "build": A_BUILD, "p2_pct": A_ALTERNATION_PCT, "floor_pct": A_FLOOR_PCT },
            });
            out.add(
                "P7",
                format!(
                    "{} {}{} alternation under its floor",
                    item.name,
                    lane.domain,
                    if lane.spatial { "" } else { " spatial off" }
                ),
                value.clone(),
                "every frame's p2 and p4 tile medians ≤ the floor frame's mean + 3 SE (P7 branch 2; NOT COUNTED)",
                under == n,
            );
            branch.push(json!({ "scene": item.name, "lane": lane, "result": value }));
        }
    }
    let frames = 2 * u64::from(pairs);
    let equivalence = json!({
        "purpose": "P7 on statistically equivalent scenes: generate these frames on A's side from this description, measure the same quantities in the same domain, compare numbers only",
        "generator": {
            "crate": "hyprnux-camera-stack-synth",
            "sensor": bench.sensor,
            "facts_motif_scene": Generator::new(bench.sensor.clone(), items[0].scene.clone(), items[0].seed)?.facts(),
            "facts_floor_scene": Generator::new(bench.sensor.clone(), items[3].scene.clone(), items[3].seed)?.facts(),
            "frame_rule": "frame i of a scene is Generator::new(sensor, scene, seed).frame(i); pair k is frames 2k and 2k+1",
        },
        "size": { "output": [1920, 1080], "plan": plan_json },
        "isp_side": {
            "black": 64,
            "white_balance": UNITY_WB,
            "ccm": "identity",
            "contrast": 1,
            "temporal": "off",
            "gain_grid": "16-phase motif calibrated on 4 flat frames at 300 DN (identity for the floor scene)",
            "motif_gains": bench.motif_gains,
        },
        "domains": {
            "L": "gamma 1, σ on linear luma before any tone curve (P010 full range here, codes /1023)",
            "D": "black, AWB, CCM, contrast 1, gamma 1/2.2, σ on 8-bit Y′ (full range here)",
        },
        "pairs": pairs,
        "frames_per_scene": frames,
        "scenes": items,
        "measures": {
            "sigma": "sd of (frame 2k − frame 2k+1) luma over √2 on the central 80 %, mean and SE over pairs",
            "alternation": "synth p2 and p4 per 64x64 tile, median per frame; floor = the floor scene's tile mean + 3 SE per frame",
            "mtf50": "synth slanted_edge_mtf on the 128x256 window centred on the output, per frame",
            "gradient_energy": "synth gradient_energy offset 1 on the central 80 %, per frame",
        },
        "rule": "P7: our σ ≥ 10 % below A's at MTF50 or offset-1 gradient energy ≥ 0.95 × A's, or our p2 under its floor where A's is not; the 10 % margin must be ≥ 3 SE; NOT COUNTED",
        "a_reference": { "build": A_BUILD, "p2_pct": A_ALTERNATION_PCT, "floor_pct": A_FLOOR_PCT, "size": "1920x1080" },
    });
    Ok((
        json!({ "lanes": LANES, "scenes": sections, "alternation_branch": branch, "pairs": pairs }),
        equivalence,
    ))
}
