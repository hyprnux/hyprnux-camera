//! P9, P11, P13 and P15: what reaches the output buffer.
//!
//! **P9.** Per configuration, the centring marks (noise-free, identity
//! grid) through a P010 full-range linear stream: each mark's centroid on
//! the decoded luma (the synth crate's estimator, run twice) against where
//! the exactly centred read area puts it, `(X − x_c)/s`. Marks whose window
//! leaves the output are out of view and not scored. Pass: no failed mark
//! in view, every offset ≤ 0.5 output px; at full size the plan's own centre
//! error must be exactly 0 and the measured offsets within the estimator's
//! 0.05 px. The offsets against the plan's actual sampling origin are
//! reported too: they isolate the resampler from the read-area choice.
//!
//! The offset judged is the geometric one, exact from the stream's own tap
//! tables: per output column and row, `x_c + (o + ½)·s` minus the weight
//! centroid of its taps (the mean of the two parities' centroids in the
//! reduce modes), in output px, the largest over each mark's window judged;
//! the measured centroid must agree within the estimator's 0.05 px with
//! those offsets' mean under the mark's profile. At 1080p V1 every 4x4 block is
//! exactly 0.5 output px from its footprint centre (the footprint centres
//! `2o + 9` are odd, the even-corner blocks' centres even), so its measured
//! offset is that 0.5 plus the estimator's bias; both are reported.
//!
//! **P11.** The chart (noise-free, identity grid) at 1080p V1 and full size,
//! white balance (1.6738, 1, 1, 1.7645) and digital gain 959/800, so 800 DN
//! of G is white, CCM identity, through the default NV12 stream (BT.709
//! limited, sRGB). Each patch's mean Y, Cb and Cr codes over its rectangle
//! shrunk by 4 px (2 chroma px) are decoded to linear sRGB. The expected
//! value starts from the raw the ISP receives: the noise-free generator
//! writes each patch's camera DN plus black rounded to a code (clipped at
//! white), so the exact linear sRGB is that code minus black, times the
//! chart's white-balance gain, over its white. It is clamped to 1, sent
//! through the exact sRGB OETF, the BT.709 Y′CbCr matrix and the 8-bit
//! limited-range codes, rounded, and decoded the same way. Pass: every patch
//! ΔE2000 ≤ 1, the saturated patch ΔC ≤ 3. The error against the chart's
//! unquantised linear sRGB (which includes the raw's own rounding, up to
//! ½ DN of a 2-3 DN dark patch) is reported per patch; so is the same chart
//! with the sensor's noise, motif and correlation through the motif grid.
//!
//! **P13.** A noise-free ramp 0 → 959 DN across the active area at 1080p
//! V1: on the 8-bit Y′ of the default NV12 stream, the worst flat run of
//! the central rows ≤ 3 code steps; on P010 linear streams, the distinct Y
//! codes of the central rows ≥ 1000 in full range and ≥ 870 of the 877 in
//! limited range. Row banding: 10 frames of a flat field at 120 DN with 5 %
//! flicker at 100 Hz and 10 without, through 1080p V1; each frame's
//! statistics row profile (ΣG per row pair over 2 × quads per row) scored by
//! the synth crate's detector at 100 Hz × 14 µs × 2 rows per pair. Pass:
//! every flickering frame detected, no clean frame.
//!
//! **P15.** Per configuration, the bytes one frame moves with every stage
//! on (raw read, defect bitmap, temporal state read and write, output
//! write), from the synth crate's traffic model on the packed 4820 layout
//! and the stream's actual output layout. Pass: ≤ 30 MB at 1080p. The
//! copy-kernel GB/s the doc prints next to it is the GPU lane's measure,
//! not this bench's.

use anyhow::{bail, Context, Result};
use gen::generate::Generator;
use gen::metrics::banding::{distinct_levels, ramp_flat_run, row_banding};
use gen::metrics::centring::mark_centroid;
use gen::metrics::color::patch_error;
use gen::metrics::decode::{
    from_code, rgb_from_ycbcr, to_code, ycbcr_from_rgb, Colorimetry as Decoding, Decoded, Matrix,
    Range, Transfer as Curve,
};
use gen::metrics::plane::Plane;
use gen::metrics::traffic::frame_traffic;
use gen::scene::{Chart, Content, Effects, Flicker, Marks, Scene};
use gen::sensor::Rect;
use hyprnux_camera_stack_isp::stats::row_gains;
use hyprnux_camera_stack_isp::{
    AxisWeights, Colorimetry, GainGrid, OutputFormat, Transfer, Variant, YcbcrRange,
};
use hyprnux_camera_stack_synth as gen;
use serde_json::{json, Value};

use super::rig::{Bench, OutputSize, RawPacking, Rig, CONFIGS, UNITY_WB};
use super::{central, exact_centre, full_range, round, sampling, stream, Indicators, SEED};

const P1080_V1: OutputSize = OutputSize::with_variant(1920, 1080, Variant::V1);
const FULL: OutputSize = OutputSize::new(3852, 2176);
/// P9's bound, output px, and the estimator's tolerance at full size.
const P9_LIMIT: f64 = 0.5;
const P9_FULL_TOLERANCE: f64 = 0.05;
/// Rounding room on an exact geometric offset (f32 tap weights).
const GEOMETRY_EPSILON: f64 = 1e-4;
/// P11's bounds.
const DELTA_E_LIMIT: f64 = 1.0;
const SATURATED_DELTA_C_LIMIT: f64 = 3.0;
/// The chart's white balance (R, Gr, Gb, B) and digital gain.
const CHART_WB: [f32; 4] = [1.6738, 1.0, 1.0, 1.7645];
const CHART_DIGITAL: f32 = 959.0 / 800.0;
/// P13's bounds.
const FLAT_RUN_LIMIT: f64 = 3.0;
const FULL_LEVELS: usize = 1000;
const LIMITED_LEVELS: usize = 870;
const BANDING_FRAMES: u64 = 10;
/// P15's bound, bytes.
const TRAFFIC_LIMIT: usize = 30_000_000;

pub fn p9(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(
        OutputFormat::P010,
        full_range(Transfer::Linear),
        false,
        true,
    );
    let marks = Marks::bench();
    let seed = SEED + 0x60;
    let generator = Generator::new(
        bench.sensor.clone(),
        Scene::new("marks", Content::Marks(marks.clone()))?.with_effects(Effects::none())?,
        seed,
    )?;
    let centres = marks.centres(bench.sensor.active());
    let mut rows = Vec::new();
    for size in CONFIGS {
        let mut rig = Rig::new(
            bench,
            RawPacking::Packed,
            size,
            &bench.identity,
            std::slice::from_ref(&config),
        )?;
        rig.run_generated(&generator, RawPacking::Packed, 0, UNITY_WB, 1.0)?;
        let luma = rig.luma(0)?;
        let plan = rig.plan().clone();
        let (ex, ey, s) = exact_centre(&plan);
        let (ax, ay, _) = sampling(&plan);
        let radius = (4.0 * marks.sigma / s).max(3.0);
        let (w, h) = (luma.width() as f64, luma.height() as f64);
        let (mut in_view, mut failed) = (0usize, 0usize);
        let (mut max_exact, mut max_actual) = (0f64, 0f64);
        let (mut max_geometric, mut max_disagreement) = (0f64, 0f64);
        let tables = rig.lane(0).tables();
        let (mut sum_dx, mut sum_dy) = (0.0, 0.0);
        for &(x, y) in &centres {
            let expected = ((x - ex) / s, (y - ey) / s);
            let margin = radius + 1.0;
            if expected.0 < margin
                || expected.1 < margin
                || expected.0 > w - margin
                || expected.1 > h - margin
            {
                continue;
            }
            in_view += 1;
            let found = mark_centroid(&luma, expected, radius)
                .and_then(|first| mark_centroid(&luma, first, radius));
            let Ok(found) = found else {
                failed += 1;
                continue;
            };
            let (dx, dy) = (found.0 - expected.0, found.1 - expected.1);
            let sigma = marks.sigma / s;
            let (gx_max, gx) = window_offsets(&tables.x, expected.0, (ex, s), sigma, radius)?;
            let (gy_max, gy) = window_offsets(&tables.y, expected.1, (ey, s), sigma, radius)?;
            max_geometric = max_geometric.max(gx_max.max(gy_max));
            max_disagreement = max_disagreement.max((dx - gx).abs().max((dy - gy).abs()));
            sum_dx += dx;
            sum_dy += dy;
            max_exact = max_exact.max(dx.abs().max(dy.abs()));
            let actual = ((x - ax) / s, (y - ay) / s);
            max_actual = max_actual.max((found.0 - actual.0).abs().max((found.1 - actual.1).abs()));
        }
        let found = (in_view - failed).max(1) as f64;
        let centre_error = (plan.centre_error.0.to_f64(), plan.centre_error.1.to_f64());
        let full = size == FULL;
        let value = json!({
            "marks_in_view": in_view,
            "failed": failed,
            "max_offset_px": round(max_exact, 4),
            "max_geometric_offset_px": round(max_geometric, 4),
            "max_measured_minus_geometric_px": round(max_disagreement, 4),
            "mean_offset_px": [round(sum_dx / found, 4), round(sum_dy / found, 4)],
            "max_offset_vs_sampling_origin_px": round(max_actual, 4),
            "plan_centre_error_sensor_px": centre_error,
            "exact_origin": [ex, ey],
            "sampling_origin": [ax, ay],
            "step": s,
            "radius_px": round(radius, 3),
        });
        let pass = in_view > 0
            && failed == 0
            && max_geometric <= P9_LIMIT + GEOMETRY_EPSILON
            && max_disagreement <= P9_FULL_TOLERANCE
            && (!full || (centre_error == (0.0, 0.0) && max_geometric <= GEOMETRY_EPSILON));
        out.add(
            "P9",
            size.name(),
            value.clone(),
            if full {
                "0 failed marks; plan centre error 0, geometric offset 0, measured within 0.05 px of it (estimator)"
            } else {
                "0 failed marks; geometric offset ≤ 0.5 output px, measured within 0.05 px of it (estimator)"
            },
            pass,
        );
        rows.push(json!({ "config": size.name(), "result": value }));
    }
    Ok(json!({ "seed": seed, "marks": marks, "rows": rows }))
}

/// The geometric offset, in output px, of output `o` along one axis:
/// `origin + (o + ½)·s` minus its taps' weight centroid (pixel `x` at
/// `x + ½`; the mean over the phases), over `s`. Taps left of the ideal
/// centre move the content right, so this is the offset a mark shows.
fn geometric_offset(axis: &AxisWeights, o: u32, origin: f64, s: f64) -> Result<f64> {
    let mut centroid = 0.0;
    for phase in 0..axis.phases() {
        let t = axis.taps(o, phase).context("no taps")?;
        centroid += t
            .weights
            .iter()
            .enumerate()
            .map(|(k, &w)| f64::from(w) * (f64::from(t.first + k as u32 * t.spacing) + 0.5))
            .sum::<f64>();
    }
    let centroid = centroid / f64::from(axis.phases());
    Ok((origin + (f64::from(o) + 0.5) * s - centroid) / s)
}

/// Over the outputs within `radius` of the output coordinate `at` (a
/// mark's estimator window): the largest geometric offset, and their mean
/// weighted by the mark's Gaussian profile (σ `sigma` output px), which is
/// what the centroid of a mark sees where the offset varies per output
/// (the 4x4 block at step 3 alternates ±1/6).
fn window_offsets(
    axis: &AxisWeights,
    at: f64,
    (origin, s): (f64, f64),
    sigma: f64,
    radius: f64,
) -> Result<(f64, f64)> {
    let last = f64::from(axis.outputs() - 1);
    let lo = (at - radius).floor().clamp(0.0, last) as u32;
    let hi = (at + radius).ceil().clamp(0.0, last) as u32;
    let (mut max, mut sum, mut weight) = (0f64, 0.0, 0.0);
    for o in lo..=hi {
        let g = geometric_offset(axis, o, origin, s)?;
        let d = f64::from(o) + 0.5 - at;
        let w = (-d * d / (2.0 * sigma * sigma)).exp();
        max = max.max(g.abs());
        sum += w * g;
        weight += w;
    }
    Ok((max, sum / weight))
}

/// The decoding of the default stream: BT.709 limited range, sRGB.
const DEFAULT_DECODING: Decoding = Decoding {
    matrix: Matrix::Bt709,
    range: Range::Limited,
    transfer: Curve::Srgb,
};

/// Linear sRGB from 8-bit codes (Y, Cb, Cr) through `d`.
fn linear_from_codes(codes: [f64; 3], d: Decoding) -> [f64; 3] {
    let ycc = [
        from_code(codes[0], 8, d.range, false),
        from_code(codes[1], 8, d.range, true),
        from_code(codes[2], 8, d.range, true),
    ];
    rgb_from_ycbcr(ycc, d.matrix).map(|v| d.transfer.to_linear(v))
}

/// The linear sRGB a perfect pipeline computes from the noise-free raw of a
/// patch: each channel's camera DN plus black, rounded to a code and
/// clipped at white (what the generator writes), minus black, times the
/// chart's white-balance gain, over its white.
fn received_linear(chart: &Chart, camera_dn: &[f64; 3], bench: &Bench) -> [f64; 3] {
    let black = f64::from(bench.sensor.black());
    let white = f64::from(bench.sensor.white());
    std::array::from_fn(|c| {
        let code = (camera_dn[c] + black).round().clamp(0.0, white);
        (code - black) * chart.wb_gains[c] / chart.white
    })
}

/// The 8-bit codes a perfect pipeline writes for linear sRGB `rgb`.
fn expected_codes(rgb: [f64; 3], d: Decoding) -> [f64; 3] {
    let nonlinear = rgb.map(|v| d.transfer.from_linear(v.clamp(0.0, 1.0)));
    let ycc = ycbcr_from_rgb(nonlinear, d.matrix);
    [
        f64::from(to_code(ycc[0], 8, d.range, false)),
        f64::from(to_code(ycc[1], 8, d.range, true)),
        f64::from(to_code(ycc[2], 8, d.range, true)),
    ]
}

/// The mean of `plane` over `[x0, x1) × [y0, y1)`.
fn region_mean(plane: &Plane, x0: i64, y0: i64, x1: i64, y1: i64) -> Result<f64> {
    if x1 <= x0 || y1 <= y0 || x0 < 0 || y0 < 0 {
        bail!("empty patch region [{x0}, {x1}) × [{y0}, {y1})");
    }
    let region = Rect::new(x0 as u32, y0 as u32, (x1 - x0) as u32, (y1 - y0) as u32);
    let values = plane.values(region)?;
    Ok(values.iter().sum::<f64>() / values.len() as f64)
}

/// Every patch's error on the rig's last frame (stream 0).
fn chart_errors(rig: &Rig<'_>, chart: &Chart, bench: &Bench) -> Result<Vec<Value>> {
    let Decoded::Yuv {
        bits, y, cb, cr, ..
    } = rig.decode(0)?
    else {
        bail!("the chart stream is not Y′CbCr");
    };
    if bits != 8 {
        bail!("the chart stream has {bits}-bit codes");
    }
    let (ox, oy, s) = sampling(rig.plan());
    let mut patches = Vec::new();
    for patch in chart.patches(bench.sensor.active()) {
        let r = patch.rect;
        let to_out = |v: u32, o: f64| (f64::from(v) - o) / s;
        let x0 = to_out(r.x, ox).ceil() as i64 + 4;
        let y0 = to_out(r.y, oy).ceil() as i64 + 4;
        let x1 = to_out(r.x + r.w, ox).floor() as i64 - 4;
        let y1 = to_out(r.y + r.h, oy).floor() as i64 - 4;
        if x0 < 0 || y0 < 0 || x1 > y.width() as i64 || y1 > y.height() as i64 {
            continue;
        }
        let codes = [
            region_mean(&y, x0, y0, x1, y1)?,
            region_mean(&cb, (x0 + 1) / 2, (y0 + 1) / 2, x1 / 2, y1 / 2)?,
            region_mean(&cr, (x0 + 1) / 2, (y0 + 1) / 2, x1 / 2, y1 / 2)?,
        ];
        let measured = linear_from_codes(codes, DEFAULT_DECODING);
        let exact = received_linear(chart, &patch.camera_dn, bench);
        let expected = expected_codes(exact, DEFAULT_DECODING);
        let error = patch_error(measured, linear_from_codes(expected, DEFAULT_DECODING));
        let scene_expected = expected_codes(patch.linear_srgb, DEFAULT_DECODING);
        let scene_error = patch_error(
            measured,
            linear_from_codes(scene_expected, DEFAULT_DECODING),
        );
        patches.push(json!({
            "index": patch.index,
            "name": patch.name,
            "kind": patch.kind,
            "codes": codes.map(|c| round(c, 3)),
            "expected_codes": expected,
            "delta_e2000": round(error.delta_e2000, 4),
            "delta_c": round(error.delta_c, 4),
            "against_unquantised_scene": {
                "expected_codes": scene_expected,
                "delta_e2000": round(scene_error.delta_e2000, 4),
                "delta_c": round(scene_error.delta_c, 4),
            },
        }));
    }
    Ok(patches)
}

pub fn p11(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(OutputFormat::Nv12, Colorimetry::default(), false, true);
    let chart = Chart::bench();
    let clean_seed = SEED + 0x70;
    let noisy_seed = SEED + 0x71;
    let clean = Generator::new(
        bench.sensor.clone(),
        Scene::new("chart", Content::Chart(chart.clone()))?.with_effects(Effects::none())?,
        clean_seed,
    )?;
    let noisy = Generator::new(
        bench.sensor.clone(),
        Scene::new("chart", Content::Chart(chart.clone()))?,
        noisy_seed,
    )?;
    let mut rows = Vec::new();
    for size in [P1080_V1, FULL] {
        let mut rig = Rig::new(
            bench,
            RawPacking::PackedPadded,
            size,
            &bench.identity,
            std::slice::from_ref(&config),
        )?;
        rig.run_generated(&clean, RawPacking::PackedPadded, 0, CHART_WB, CHART_DIGITAL)?;
        let patches = chart_errors(&rig, &chart, bench)?;
        let worst = |kind: &str, key: &str| {
            patches
                .iter()
                .filter(|p| p["kind"] == kind)
                .filter_map(|p| p[key].as_f64())
                .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| m.max(v))))
        };
        let colour = worst("color", "delta_e2000");
        let gray = worst("gray", "delta_e2000");
        let saturated_e = worst("saturated", "delta_e2000");
        let saturated_c = worst("saturated", "delta_c");
        let (Some(colour), Some(gray), Some(saturated_e), Some(saturated_c)) =
            (colour, gray, saturated_e, saturated_c)
        else {
            bail!("{}: the chart lost a patch kind", size.name());
        };
        let value = json!({
            "patches_scored": patches.len(),
            "max_delta_e2000_colour": colour,
            "max_delta_e2000_gray": gray,
            "saturated_delta_e2000": saturated_e,
            "saturated_delta_c": saturated_c,
        });
        out.add(
            "P11",
            size.name(),
            value.clone(),
            "every patch ΔE2000 ≤ 1 against the exact expected codes; saturated ΔC ≤ 3",
            patches.len() == 37
                && colour.max(gray) <= DELTA_E_LIMIT
                && saturated_c <= SATURATED_DELTA_C_LIMIT,
        );
        let mut noisy_rig = Rig::new(
            bench,
            RawPacking::PackedPadded,
            size,
            &bench.motif,
            std::slice::from_ref(&config),
        )?;
        noisy_rig.run_generated(&noisy, RawPacking::PackedPadded, 0, CHART_WB, CHART_DIGITAL)?;
        let noisy_patches = chart_errors(&noisy_rig, &chart, bench)?;
        rows.push(json!({
            "config": size.name(),
            "summary": value,
            "patches": patches,
            "with_sensor_noise_information": noisy_patches,
        }));
    }
    Ok(json!({
        "seeds": { "clean": clean_seed, "noisy": noisy_seed },
        "white_balance": CHART_WB,
        "digital_gain": CHART_DIGITAL,
        "ccm": "identity",
        "chart": chart,
        "rows": rows,
    }))
}

pub fn p13(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let ramp_seed = SEED + 0x80;
    let ramp = Generator::new(
        bench.sensor.clone(),
        Scene::new(
            "ramp",
            Content::Ramp {
                from: 0.0,
                to: 959.0,
            },
        )?
        .with_effects(Effects::none())?,
        ramp_seed,
    )?;
    let limited_linear = Colorimetry {
        range: YcbcrRange::Limited,
        transfer: Transfer::Linear,
        ..Colorimetry::default()
    };
    let configs = [
        stream(OutputFormat::Nv12, Colorimetry::default(), false, true),
        stream(
            OutputFormat::P010,
            full_range(Transfer::Linear),
            false,
            true,
        ),
        stream(OutputFormat::P010, limited_linear, false, true),
    ];
    let mut rig = Rig::new(
        bench,
        RawPacking::Unpacked,
        P1080_V1,
        &bench.identity,
        &configs,
    )?;
    rig.run_generated(&ramp, RawPacking::Unpacked, 0, UNITY_WB, 1.0)?;
    let nv12 = rig.luma(0)?;
    let rows = central(nv12.width(), nv12.height(), 0.5);
    let region = Rect::new(0, rows.y, nv12.width() as u32, rows.h);
    let run = ramp_flat_run(&nv12, region)?;
    out.add(
        "P13",
        "8-bit ramp flat run".to_owned(),
        json!({ "worst": run }),
        "no flat run wider than 3 code steps on the 8-bit Y′ ramp",
        run.steps <= FLAT_RUN_LIMIT,
    );
    let full_levels = distinct_levels(&rig.luma(1)?, region)?;
    out.add(
        "P13",
        "P010 linear full-range levels".to_owned(),
        json!({ "distinct_levels": full_levels }),
        "≥ 1000 distinct Y codes",
        full_levels >= FULL_LEVELS,
    );
    let limited_levels = distinct_levels(&rig.luma(2)?, region)?;
    out.add(
        "P13",
        "P010 linear limited-range levels".to_owned(),
        json!({ "distinct_levels": limited_levels }),
        "≥ 870 of the 877 limited-range Y codes",
        limited_levels >= LIMITED_LEVELS,
    );
    let banding = banding(bench, out)?;
    Ok(json!({
        "ramp_seed": ramp_seed,
        "ramp_region": region,
        "flat_run": run,
        "p010_full_levels": full_levels,
        "p010_limited_levels": limited_levels,
        "banding": banding,
    }))
}

/// The LSC case's corner shading: the vignetted scene's corners get
/// `1 / LSC_CORNER` of the centre's light, and the grid gives it back.
const LSC_CORNER: f64 = 3.6;

/// The motif with a radial lens shading `1 + (c − 1)·r²` (`r` to the active
/// area's centre over its half-diagonal, at each node's place on the mode
/// frame): the gain grid that flattens a scene vignetted by `c`.
fn lsc_grid(bench: &Bench, corner: f64) -> Result<GainGrid> {
    let grid = &bench.motif;
    let (nx, ny) = (grid.nodes_x(), grid.nodes_y());
    let (w, h) = (f64::from(grid.width()), f64::from(grid.height()));
    let a = bench.sensor.active();
    let (hw, hh) = (f64::from(a.w) / 2.0, f64::from(a.h) / 2.0);
    let mut plane = Vec::with_capacity((nx * ny) as usize);
    for j in 0..ny {
        for i in 0..nx {
            let dx = f64::from(i) * w / f64::from(nx - 1) - f64::from(a.x) - hw;
            let dy = f64::from(j) * h / f64::from(ny - 1) - f64::from(a.y) - hh;
            let r2 = (dx * dx + dy * dy) / (hw * hw + hh * hh);
            plane.push((4096.0 * (1.0 + (corner - 1.0) * r2)).round() as u16);
        }
    }
    let motif = bench.motif_gains.map(|g| (g * 4096.0).round() as u16);
    Ok(GainGrid::combine(
        3,
        (grid.width(), grid.height()),
        &motif,
        (0, 0),
        [&plane, &plane, &plane, &plane],
        (nx, ny),
    )?)
}

/// P13's row-banding detection on the statistics row profile, on the motif
/// grid and on a lens-shading grid under a vignetted scene. The profile is
/// summed before the gain (`crate::stats`): each row pair's mean is brought
/// after the gain by its `k_r` (`stats::row_gains`), which a flat field
/// makes exact whatever the shading and the motif do along the rows. The
/// detection on the raw pre-gain means is kept as information.
fn banding(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(OutputFormat::Nv12, Colorimetry::default(), false, true);
    let flicker = Flicker::bench();
    let cycles = flicker.frequency_hz * flicker.line_time_s * 2.0;
    let lsc = lsc_grid(bench, LSC_CORNER)?;
    let mut cases = Vec::new();
    for (grid_name, grid, vignetting) in [
        ("motif", &bench.motif, None),
        ("lsc", &lsc, Some(LSC_CORNER)),
    ] {
        let mut rig = Rig::new(
            bench,
            RawPacking::Packed,
            P1080_V1,
            grid,
            std::slice::from_ref(&config),
        )?;
        let k = row_gains(grid, &rig.plan().window, rig.layout().cfa());
        let quads_x = f64::from(rig.plan().window.quads_x);
        for (name, with_flicker, seed) in [
            ("flicker", true, SEED + 0x88),
            ("clean", false, SEED + 0x89),
        ] {
            let mut scene = Scene::new(name, Content::Flat { level: 120.0 })?;
            if with_flicker {
                scene = scene.with_flicker(flicker)?;
            }
            if let Some(c) = vignetting {
                scene = scene.with_vignetting(c)?;
            }
            let generator = Generator::new(bench.sensor.clone(), scene, seed)?;
            let (mut detected, mut detected_raw) = (0, 0);
            let mut frames = Vec::new();
            for i in 0..BANDING_FRAMES {
                let (_, sensor) =
                    rig.run_generated(&generator, RawPacking::Packed, i, UNITY_WB, 1.0)?;
                let slot = sensor.stats.context("no statistics slot")?.decode();
                let raw: Vec<f64> = slot
                    .rows
                    .iter()
                    .map(|&r| f64::from(r) / (2.0 * quads_x))
                    .collect();
                let means: Vec<f64> = raw.iter().zip(&k).map(|(m, k)| m * k).collect();
                let d = row_banding(&means, cycles)?;
                detected += usize::from(d.detected);
                detected_raw += usize::from(row_banding(&raw, cycles)?.detected);
                frames.push(d);
            }
            let n = BANDING_FRAMES as usize;
            let pass = if with_flicker {
                detected == n
            } else {
                detected == 0
            };
            let label = match vignetting {
                None => format!("100 Hz banding, {name} frames"),
                Some(c) => format!("100 Hz banding, {name} frames, {c}x lens shading"),
            };
            out.add(
                "P13",
                label,
                json!({ "frames": n, "detected": detected, "detected_before_k_r": detected_raw }),
                if with_flicker {
                    "5 % 100 Hz banding detected in every frame"
                } else {
                    "no detection on frames without flicker"
                },
                pass,
            );
            cases.push(json!({
                "grid": grid_name,
                "vignetting": vignetting,
                "scene": name,
                "seed": seed,
                "detected": detected,
                "detected_before_k_r": detected_raw,
                "k_r_range": [
                    k.iter().copied().fold(f64::INFINITY, f64::min),
                    k.iter().copied().fold(0.0, f64::max),
                ],
                "frames": frames,
            }));
        }
    }
    Ok(json!({
        "flicker": flicker,
        "cycles_per_row_pair": cycles,
        "lsc_corner": LSC_CORNER,
        "cases": cases,
    }))
}

pub fn p15(bench: &Bench, out: &mut Indicators) -> Result<Value> {
    let config = stream(OutputFormat::Nv12, Colorimetry::default(), true, true);
    let raw = RawPacking::Packed.synth_layout(&bench.sensor)?;
    let mut rows = Vec::new();
    for size in CONFIGS {
        let rig = Rig::new(
            bench,
            RawPacking::Packed,
            size,
            &bench.identity,
            std::slice::from_ref(&config),
        )?;
        let traffic = frame_traffic(&raw, &rig.image_layout(0)?, true);
        if size.width == 1920 {
            out.add(
                "P15",
                size.name(),
                json!({ "traffic": traffic }),
                "≤ 30 MB per frame at 1080p with every stage on",
                traffic.total <= TRAFFIC_LIMIT,
            );
        }
        rows.push(json!({ "config": size.name(), "traffic": traffic }));
    }
    Ok(json!({ "raw": "CSI-2 RAW10, stride 4820", "output": "NV12", "rows": rows }))
}
