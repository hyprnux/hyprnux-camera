//! P2 and P3: how noise goes through S5, and the alternation it leaves.
//!
//! **P2.** For each output configuration, frame pairs of a flat field (motif
//! and correlated noise on) give σ_in, the per-sample σ of the raw frames
//! over the plan's sensor region (sd of the difference ÷ √2, every channel
//! pooled), and σ_out, the same for S5's linear luma Y and half-resolution
//! chroma C1 and C2 over the central 80 % of the output. The demosaic's
//! prediction is the stream tables' own: `√K·g` with `K` the luma
//! `(K_R + 4K_G + K_B)/16`, C1 `(K_R + K_B)/16` or C2 `(4K_G + K_R + K_B)/64`
//! of the mode factors (Σw² times the block factor, times the stream's
//! fitted noise factor) and `g` the gain grid's mean. The fitted factors
//! come from [`fit_noise`], on other seeds at 200 DN, one per size and mode:
//! the design's "bench fits the factors per mode and size on the correlated
//! generator" (§8.1); P2 then checks that one fit holds at 55, 120 and
//! 300 DN. Where S5 blends that demosaic with the quad path (a full-sensor
//! demosaic on a 4-cell sensor: 3840x2160 and 3852x2176), the
//! prediction follows the level through the blend: `√Var` of
//! `α·D + (1 − α)·Q` at the test level, with the quad path's ratio and the
//! two paths' correlation from the same fit (derivation in
//! [`super::blend`]). Pass: within 3 %.
//!
//! **P3.** For each configuration, the mean output luma (8-bit Y′, full
//! range, sRGB, temporal off, spatial on) over a few frames of a flat field
//! with the motif and the correlated noise, through the calibrated motif
//! grid, scored by the synth crate's p2 and p4 alternation over every 64x64
//! tile. Two floors, both a uniform field through the identity grid with no
//! motif: the **correlated-noise floor**, with the scene's own 4-cell
//! correlated noise, and the **white-noise floor**, with white noise. The
//! correlated noise alternates more than white noise of the same σ (its
//! 2x2 blocks share a component), so only the correlated-noise floor tells
//! a systematic residue (motif, tone bias) from the noise the scene itself
//! carries; P3 is judged on it, and the white-noise floor is printed beside
//! it. Pass: medians < 0.5 % at every size, and ≤ the correlated-noise
//! floor's mean + 3 SE (its standard error over its tiles) at 480p, 720p
//! and 1080p in the mode the planner chooses (V1). Every size runs once
//! more through the identity grid (no calibration), as information; so
//! does every run through a P010 gamma-1 stream, where no tone-curve bias
//! exists.

use anyhow::{bail, Result};
use gen::generate::Generator;
use gen::metrics::alternation::{alternation, grid_tiles, AlternationSummary};
use gen::metrics::noise::plane_pair_sigma;
use gen::scene::{Content, Effects, Scene};
use hyprnux_camera_stack_isp::{EntryPoint, NoiseFit, OutputFormat, StreamConfig, Transfer};
use hyprnux_camera_stack_synth as gen;
use serde_json::{json, Value};

use super::blend::{self, BlendFit};
use super::rig::{
    linear_planes, Bench, OutputSize, PlanNoiseFit, RawPacking, Rig, CONFIGS, UNITY_WB,
};
use super::{central, full_range, round, stream, Indicators, MeanPlane, SEED};

/// P2's frame pairs per level.
const P2_PAIRS: u64 = 3;
/// P2's levels, DN above black.
const P2_LEVELS: [f64; 3] = [55.0, 120.0, 300.0];
/// P2's tolerance on measured / predicted.
const P2_TOLERANCE: f64 = 0.03;
/// The noise fit's frame pairs and level, DN above black.
const FIT_PAIRS: u64 = 3;
const FIT_LEVEL: f64 = 200.0;
/// P3's frames averaged per scene.
const P3_FRAMES: u64 = 3;
/// P3's levels.
const P3_LEVELS: [f64; 2] = [55.0, 300.0];
/// P3's streams: the judged one (8-bit Y′, sRGB) and the linear domain
/// (P010, gamma 1), reported as information.
const P3_STREAMS: usize = 2;
/// P3's bound on the medians, %.
const P3_MEDIAN_LIMIT: f64 = 0.5;
/// The quad blend's ramp above every signal the bench makes, so S5 outputs
/// the quad path alone (α = 0).
const QUAD_ONLY: (f32, f32) = (60_000.0, 60_001.0);
/// The two floors P3 reports, as the section's JSON names them.
const CORRELATED_FLOOR: &str = "correlated_floor: a uniform field with the scene's 4-cell \
                                correlated noise, no motif, identity grid (judged)";
const WHITE_FLOOR: &str = "white_floor: a uniform field with white noise, no motif, identity \
                           grid (printed beside)";

/// The raw per-sample variance from a frame pair over the plan's sensor
/// region, every channel pooled: mean of (a − b)²/2.
fn raw_pair_variance(
    width: usize,
    a: &[u16],
    b: &[u16],
    rect: hyprnux_camera_stack_isp::Rect,
) -> f64 {
    let (mut sum, mut n) = (0.0, 0u64);
    for y in rect.y as usize..(rect.y + rect.height) as usize {
        for x in rect.x as usize..(rect.x + rect.width) as usize {
            let d = f64::from(a[y * width + x]) - f64::from(b[y * width + x]);
            sum += d * d / 2.0;
            n += 1;
        }
    }
    sum / n as f64
}

/// σ_in and the σ_out of Y, C1 and C2 from `pairs` frame pairs of
/// `generator` through the rig's first stream (see the module doc).
fn pair_sigmas(
    bench: &Bench,
    rig: &mut Rig<'_>,
    generator: &Generator,
    pairs: u64,
) -> Result<(f64, [f64; 3])> {
    let rect = rig.plan().sensor_rect;
    let (mut var_in, mut var_out) = (0.0, [0.0f64; 3]);
    for pair in 0..pairs {
        let (fa, _) =
            rig.run_generated(generator, RawPacking::PackedPadded, 2 * pair, UNITY_WB, 1.0)?;
        let a = linear_planes(rig.linear(0))?;
        let (fb, _) = rig.run_generated(
            generator,
            RawPacking::PackedPadded,
            2 * pair + 1,
            UNITY_WB,
            1.0,
        )?;
        let b = linear_planes(rig.linear(0))?;
        var_in += raw_pair_variance(
            bench.sensor.width() as usize,
            &fa.samples,
            &fb.samples,
            rect,
        );
        for q in 0..3 {
            let region = central(a[q].width(), a[q].height(), 0.8);
            var_out[q] += plane_pair_sigma(&a[q], &b[q], region)?.powi(2);
        }
    }
    let n = pairs as f64;
    Ok(((var_in / n).sqrt(), var_out.map(|v| (v / n).sqrt())))
}

/// The σ_out/σ_in the rig's first stream predicts for Y, C1 and C2.
fn predicted_ratios(bench: &Bench, rig: &Rig<'_>) -> [f64; 3] {
    let f = rig.lane(0).tables().factors;
    let fit = f.fit;
    let g = f64::from(bench.motif.mean_gain());
    [
        f64::from((f.r + 4.0 * f.g + f.b) / 16.0 * fit.luma),
        f64::from((f.r + f.b) / 16.0 * fit.c1),
        f64::from((4.0 * f.g + f.r + f.b) / 64.0 * fit.c2),
    ]
    .map(|k| k.sqrt() * g)
}

/// The stream P2 and the fit measure on: S5's linear planes, temporal and
/// spatial off.
fn p2_stream() -> StreamConfig {
    stream(OutputFormat::Nv12, full_range(Transfer::Srgb), false, false)
}

/// P2's stream with the blend's ramp at [`QUAD_ONLY`]: the quad path alone.
fn quad_stream() -> StreamConfig {
    let mut config = p2_stream();
    config.demosaic.quad_blend = Some(QUAD_ONLY);
    config
}

/// The blend's ramp `(lo, hi)` of the rig's first stream where S5 blends
/// its two paths (a full-sensor demosaic on a 4-cell sensor, blend on);
/// none elsewhere.
fn blend_ramp(rig: &Rig<'_>) -> Option<(f64, f64)> {
    let full = rig.plan().entry == EntryPoint::IspFull && rig.layout().quad().is_some();
    match rig.lane(0).tables().config.demosaic.quad_blend {
        Some((lo, hi)) if full => Some((f64::from(lo), f64::from(hi))),
        _ => None,
    }
}

/// The blend's fit of one configuration (see [`super::blend`]): the quad
/// path's σ_out/σ_in on the fit's frames of `generator`, ρ from the linear
/// proxies on the stream's own taps and `v_L`, both with the noise model's
/// block factors.
fn fit_blend(
    bench: &Bench,
    size: OutputSize,
    ramp: (f64, f64),
    rig: &Rig<'_>,
    generator: &Generator,
) -> Result<BlendFit> {
    let mut quad = Rig::new(
        bench,
        RawPacking::PackedPadded,
        size,
        &bench.motif,
        &[quad_stream()],
    )?;
    let (sigma_in, sigma_out) = pair_sigmas(bench, &mut quad, generator, FIT_PAIRS)?;
    let tables = rig.lane(0).tables();
    let cfa = rig.layout().cfa();
    let factors = &bench.noise_at().factors;
    Ok(BlendFit {
        ramp,
        quad: sigma_out.map(|s| s / sigma_in),
        rho: blend::correlations(cfa, (&tables.x, &tables.y), factors)?,
        level_variance: blend::level_variance(cfa, factors)?,
    })
}

/// Fits the output-noise factors of every configuration (design §8.1): on
/// [`FIT_PAIRS`] frame pairs of a flat field at [`FIT_LEVEL`] DN (motif and
/// correlated noise on, motif grid, seeds no indicator reads), the luma, C1
/// and C2 fits are (measured σ_out/σ_in ÷ the unfitted prediction)². The
/// level sits above the quad blend's upper end (120 DN), so the full-size
/// modes are fitted on their directional demosaic; where S5 blends, the
/// same frames also give the quad path's ratio ([`fit_blend`]).
pub fn fit_noise(bench: &Bench, seed: u64) -> Result<Vec<PlanNoiseFit>> {
    let mut fits = Vec::new();
    if !bench.fits.is_empty() {
        bail!("the noise fit runs once, on a bench without fits");
    }
    for (i, size) in CONFIGS.into_iter().enumerate() {
        let mut rig = Rig::new(
            bench,
            RawPacking::PackedPadded,
            size,
            &bench.motif,
            &[p2_stream()],
        )?;
        let unfitted = predicted_ratios(bench, &rig);
        let scene = Scene::new("noise fit", Content::Flat { level: FIT_LEVEL })?;
        let generator = Generator::new(bench.sensor.clone(), scene, seed + i as u64)?;
        let (sigma_in, sigma_out) = pair_sigmas(bench, &mut rig, &generator, FIT_PAIRS)?;
        let measured = sigma_out.map(|s| s / sigma_in);
        let square = |q: usize| ((measured[q] / unfitted[q]).powi(2)) as f32;
        let blend = blend_ramp(&rig)
            .map(|ramp| fit_blend(bench, size, ramp, &rig, &generator))
            .transpose()?;
        fits.push(PlanNoiseFit {
            config: size.name(),
            output: rig.plan().output,
            mode: rig.plan().mode,
            fit: NoiseFit {
                luma: square(0),
                c1: square(1),
                c2: square(2),
            },
            measured,
            unfitted,
            blend,
        });
    }
    Ok(fits)
}

pub fn p2(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let mut rows = Vec::new();
    let names = ["Y", "C1", "C2"];
    for size in CONFIGS {
        let mut rig = Rig::new(
            bench,
            RawPacking::PackedPadded,
            size,
            &bench.motif,
            &[p2_stream()],
        )?;
        let f = rig.lane(0).tables().factors;
        let fit = f.fit;
        if fit == NoiseFit::NONE {
            bail!("{}: P2 runs after the noise fit", size.name());
        }
        let g = f64::from(bench.motif.mean_gain());
        let demosaic = predicted_ratios(bench, &rig);
        let blend = bench
            .fit_entry(rig.plan())
            .and_then(|entry| entry.blend.clone());
        for (li, level) in P2_LEVELS.into_iter().enumerate() {
            let scene = Scene::new("flat", Content::Flat { level })?;
            let generator = Generator::new(bench.sensor.clone(), scene, SEED + 0x20 + li as u64)?;
            let (sigma_in, sigma_out) = pair_sigmas(bench, &mut rig, &generator, P2_PAIRS)?;
            let moments = blend
                .as_ref()
                .map(|b| b.moments(level, sigma_in, g))
                .transpose()?;
            for q in 0..3 {
                let sigma_out = sigma_out[q];
                let measured = sigma_out / sigma_in;
                let predicted = match (&blend, moments) {
                    (Some(b), Some(m)) => b.ratio(q, demosaic[q], m),
                    _ => demosaic[q],
                };
                let error = measured / predicted - 1.0;
                let mut value = json!({
                    "sigma_in_dn": round(sigma_in, 4),
                    "sigma_out_dn": round(sigma_out, 4),
                    "measured_ratio": round(measured, 5),
                    "predicted_ratio": round(predicted, 5),
                    "error_pct": round(100.0 * error, 3),
                });
                if let (Some(b), Some((mean, square))) = (&blend, moments) {
                    value["blend"] = json!({
                        "alpha_mean": round(mean, 5),
                        "alpha_square_mean": round(square, 5),
                        "demosaic_ratio": round(demosaic[q], 5),
                        "quad_ratio": round(b.quad[q], 5),
                        "rho": round(b.rho[q], 4),
                    });
                }
                out.add(
                    "P2",
                    format!("{} flat {level} {}", size.name(), names[q]),
                    value.clone(),
                    "|σ_out/σ_in ÷ predicted − 1| ≤ 3 %",
                    error.abs() <= P2_TOLERANCE,
                );
                rows.push(json!({
                    "config": size.name(),
                    "level": level,
                    "quantity": names[q],
                    "result": value,
                }));
            }
        }
        rows.push(json!({
            "config": size.name(),
            "mode_factors": f,
            "noise_fit": fit,
            "blend": blend,
            "mean_gain": g,
            "pairs_per_level": P2_PAIRS,
            "seeds": P2_LEVELS.iter().enumerate().map(|(i, _)| SEED + 0x20 + i as u64).collect::<Vec<_>>(),
        }));
    }
    Ok(json!({ "rows": rows }))
}

/// The mean output luma of `P3_FRAMES` frames of `generator` through each
/// of the rig's streams, scored by p2 and p4 alternation over every tile.
fn scored(rig: &mut Rig<'_>, generator: &Generator) -> Result<Vec<AlternationSummary>> {
    let streams = P3_STREAMS;
    let mut means: Vec<MeanPlane> = (0..streams).map(|_| MeanPlane::default()).collect();
    for i in 0..P3_FRAMES {
        rig.run_generated(generator, RawPacking::PackedPadded, i, UNITY_WB, 1.0)?;
        for (k, mean) in means.iter_mut().enumerate() {
            mean.add(&rig.luma(k)?)?;
        }
    }
    means
        .iter()
        .map(|mean| {
            let plane = mean.mean()?;
            Ok(alternation(&plane, &grid_tiles(&plane))?)
        })
        .collect()
}

fn summary_json(s: &AlternationSummary) -> Value {
    json!({
        "tiles": s.tiles,
        "p2_median_pct": round(s.p2_median, 5),
        "p2_p95_pct": round(s.p2_p95, 5),
        "p2_se_pct": round(s.p2_se, 5),
        "p2_mean_pct": round(s.p2_mean, 5),
        "p4_median_pct": round(s.p4_median, 5),
        "p4_p95_pct": round(s.p4_p95, 5),
        "p4_mean_pct": round(s.p4_mean, 5),
        "p4_se_pct": round(s.p4_se, 5),
    })
}

/// Whether the scene's p2 and p4 medians are within the floor's mean plus
/// three of its standard errors (the synth crate's rule).
pub fn within_floor(scene: &AlternationSummary, floor: &AlternationSummary) -> bool {
    scene.p2_median <= floor.p2_mean + 3.0 * floor.p2_se
        && scene.p4_median <= floor.p4_mean + 3.0 * floor.p4_se
}

/// A floor's means and standard errors, the numbers its rule reads.
fn floor_json(s: &AlternationSummary) -> Value {
    json!({
        "p2_mean_pct": round(s.p2_mean, 5),
        "p2_se_pct": round(s.p2_se, 5),
        "p4_mean_pct": round(s.p4_mean, 5),
        "p4_se_pct": round(s.p4_se, 5),
    })
}

pub fn p3(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let mut rows = Vec::new();
    let configs = [
        stream(OutputFormat::Nv12, full_range(Transfer::Srgb), false, true),
        stream(
            OutputFormat::P010,
            full_range(Transfer::Linear),
            false,
            true,
        ),
    ];
    for size in CONFIGS {
        let floor_rule_applies = size.width <= 1920;
        for (li, level) in P3_LEVELS.into_iter().enumerate() {
            let seed = SEED + 0x30 + 2 * li as u64;
            let scene = Generator::new(
                bench.sensor.clone(),
                Scene::new("flat", Content::Flat { level })?,
                seed,
            )?;
            let correlated = Generator::new(
                bench.sensor.clone(),
                Scene::new("correlated floor", Content::Flat { level })?.with_effects(Effects {
                    motif: false,
                    ..Effects::sensor()
                })?,
                seed + 1,
            )?;
            let white = Generator::new(
                bench.sensor.clone(),
                Scene::new("white floor", Content::Flat { level })?
                    .with_effects(Effects::white_noise())?,
                seed + 1,
            )?;
            // The floors and the uncalibrated run: identity grid.
            let mut identity = Rig::new(
                bench,
                RawPacking::PackedPadded,
                size,
                &bench.identity,
                &configs,
            )?;
            let floor = scored(&mut identity, &correlated)?;
            let white_floor = scored(&mut identity, &white)?;
            let uncalibrated = scored(&mut identity, &scene)?;
            // The calibrated run.
            let mut calibrated = Rig::new(
                bench,
                RawPacking::PackedPadded,
                size,
                &bench.motif,
                &configs,
            )?;
            let main = scored(&mut calibrated, &scene)?;
            let (judged, judged_floor, beside) = (&main[0], &floor[0], &white_floor[0]);
            let name = format!("{} flat {level}", size.name());
            let medians_ok =
                judged.p2_median < P3_MEDIAN_LIMIT && judged.p4_median < P3_MEDIAN_LIMIT;
            out.add(
                "P3",
                format!("{name} medians"),
                json!({ "p2_median_pct": round(judged.p2_median, 5), "p4_median_pct": round(judged.p4_median, 5) }),
                "p2 and p4 alternation medians < 0.5 %",
                medians_ok,
            );
            let floor_ok = within_floor(judged, judged_floor);
            if floor_rule_applies {
                out.add(
                    "P3",
                    format!("{name} against the correlated-noise floor"),
                    json!({
                        "p2_median_pct": round(judged.p2_median, 5),
                        "p4_median_pct": round(judged.p4_median, 5),
                        "correlated_floor": floor_json(judged_floor),
                        "white_floor": floor_json(beside),
                        "within_white_floor": within_floor(judged, beside),
                    }),
                    "p2 and p4 medians ≤ correlated-noise floor mean + 3 SE (chosen mode, \
                     ≤ 1080p); white-noise floor printed beside",
                    floor_ok,
                );
            }
            let row = json!({
                "config": size.name(),
                "level": level,
                "seeds": { "scene": seed, "floors": seed + 1 },
                "frames_averaged": P3_FRAMES,
                "calibrated": summary_json(judged),
                "correlated_floor": summary_json(judged_floor),
                "within_correlated_floor": floor_ok,
                "white_floor": summary_json(beside),
                "within_white_floor": within_floor(judged, beside),
                "uncalibrated_identity_grid": summary_json(&uncalibrated[0]),
                "uncalibrated_within_correlated_floor": within_floor(&uncalibrated[0], judged_floor),
                "information": {
                    "linear_p010": {
                        "calibrated": summary_json(&main[1]),
                        "correlated_floor": summary_json(&floor[1]),
                        "white_floor": summary_json(&white_floor[1]),
                        "within_correlated_floor": within_floor(&main[1], &floor[1]),
                        "within_white_floor": within_floor(&main[1], &white_floor[1]),
                    },
                },
            });
            rows.push(row);
        }
    }
    Ok(json!({
        "floors": [CORRELATED_FLOOR, WHITE_FLOOR],
        "rows": rows,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A summary from its means, standard errors and medians (%).
    fn summary(p2: (f64, f64, f64), p4: (f64, f64, f64)) -> AlternationSummary {
        AlternationSummary {
            tiles: 70,
            p2_median: p2.2,
            p2_p95: 0.0,
            p2_mean: p2.0,
            p2_se: p2.1,
            p4_median: p4.2,
            p4_p95: 0.0,
            p4_mean: p4.0,
            p4_se: p4.1,
        }
    }

    #[test]
    fn the_correlated_floor_is_the_one_that_judges() {
        // 640x480 at 55 DN from step q (run-final): the calibrated scene
        // alternates as much as its own correlated noise does, and well
        // above white noise of the same σ.
        let scene = summary((0.01437, 0.00097, 0.01237), (0.05429, 0.00286, 0.05361));
        let correlated = summary((0.01162, 0.0007, 0.01068), (0.05599, 0.00265, 0.05392));
        let white = summary((0.00526, 0.00032, 0.00499), (0.01571, 0.00057, 0.01582));
        assert!(within_floor(&scene, &correlated));
        assert!(!within_floor(&scene, &white));
        // Either median over its bound fails the rule.
        let p4_high = summary((0.01437, 0.00097, 0.01237), (0.05429, 0.00286, 0.0640));
        assert!(!within_floor(&p4_high, &correlated));
        let floor = floor_json(&correlated);
        assert_eq!(floor["p2_mean_pct"], 0.01162);
        assert_eq!(floor["p4_se_pct"], 0.00265);
        assert!(CORRELATED_FLOOR.starts_with("correlated_floor:"));
        assert!(WHITE_FLOOR.starts_with("white_floor:"));
    }

    #[test]
    fn the_quad_only_ramp_is_a_valid_blend_above_every_signal() {
        let (lo, hi) = QUAD_ONLY;
        assert!(lo >= 0.0 && lo < hi);
        // Above any 10-bit signal times the largest S2 gain (Q4.12 < 16).
        assert!(lo > 1023.0 * 16.0);
        assert_eq!(quad_stream().demosaic.quad_blend, Some(QUAD_ONLY));
        assert_eq!(p2_stream().demosaic.quad_blend, Some((55.0, 120.0)));
    }
}
