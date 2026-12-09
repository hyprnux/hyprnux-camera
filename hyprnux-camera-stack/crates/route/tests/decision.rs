//! The path choice on the shipped sensors, on the CPU alone:
//! the OV08X40 (the light path under `light`, the full pipeline with the
//! 4x4 block and the sense front under `balanced`), the ov02e10 and the
//! hi556 (the economy profile under `light`, the full pipeline under
//! `balanced`), and `light` above 1080p. Each case fixes the path, the
//! light path's reason for refusing and the journal's processing line,
//! word for word.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::Path;

use hyprnux_camera_stack_isp::{FrameControls, Front, Packing, RawLayout, ReductionMode};
use hyprnux_camera_stack_proto::{Layout, PixelFormat, Size, StrideAlign};
use hyprnux_camera_stack_route::{
    controls_of, economy_controls, route, stream_layout, Choice, Route, Runs, Stream, Structure,
};
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, Treatment};

const OV08X40: &str = include_str!("../../../data/sensors/ov08x40.yaml");
const OV02E10: &str = include_str!("../../../data/sensors/ov02e10.yaml");
const HI556: &str = include_str!("../../../data/sensors/hi556.yaml");

/// The frame period the cases plan with (the choice does not read it).
const PERIOD_NS: u64 = 35_000_000;

fn sensor(name: &str, text: &str) -> SensorDescription {
    SensorDescription::from_yaml(Path::new(name), text.as_bytes()).unwrap()
}

/// The capture's packed raw layout of the sensor's largest mode, as the
/// daemon's `Served::of` makes it: lines of `stride` bytes, or the
/// shortest line rounded up to the ISP's 4 bytes.
fn packed(sensor: &SensorDescription, stride: Option<u32>) -> RawLayout {
    let mode = sensor
        .modes()
        .iter()
        .max_by_key(|m| u64::from(m.size().w()) * u64::from(m.size().h()))
        .unwrap();
    let stride = stride.unwrap_or_else(|| {
        u32::try_from(
            Packing::Csi2Raw10
                .line_bytes(mode.size().w())
                .next_multiple_of(4),
        )
        .unwrap()
    });
    stream_layout(sensor, mode, Packing::Csi2Raw10, stride).unwrap()
}

/// The shipped settings under `treatment`.
fn settings(treatment: Treatment) -> CameraSettings {
    CameraSettings {
        treatment,
        ..CameraSettings::default()
    }
}

/// The choice for an NV12 stream of `size` on `sensor` (its own shipped
/// file) read as `raw`.
fn choose(
    sensor: &SensorDescription,
    raw: &RawLayout,
    size: (u16, u16),
    treatment: Treatment,
) -> Route {
    let size = Size::new(size.0, size.1).unwrap();
    let layout = Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap();
    let structure = Structure::of(&settings(treatment), sensor);
    let stream = Stream {
        raw,
        layout,
        period_ns: PERIOD_NS,
        shipped: sensor,
    };
    route(&structure, &stream).unwrap()
}

/// The OV08X40 under `light`: the light path at both sizes, from the IPU6's
/// padded lines of 4864 bytes, with the plan's own words. At 1920x1080 the
/// sensor's site pattern (its `quad_field`) puts the 4x4 block in the plan.
#[test]
fn ov08x40_light_runs_the_light_path() {
    let ov08x40 = sensor("ov08x40.yaml", OV08X40);
    assert!(ov08x40.quad_field().is_some());
    let raw = packed(&ov08x40, Some(4864));
    let light = settings(Treatment::Light);
    let cases = [
        (
            (1920, 1080),
            "block4",
            [
                "floor_block4_w8x8_sd",
                "floor_block4_w8x8_d",
                "floor_block4_w8x8_sdt",
                "floor_block4_w8x8_dt",
            ],
            "processing: treatment light, detail natural, temporal on: the light path \
             (block4 reduction, kernels floor_block4_w8x8_sd, floor_block4_w8x8_d, \
             floor_block4_w8x8_sdt, floor_block4_w8x8_dt); a change of the structure rebuilds \
             the pass while the stream runs",
        ),
        (
            (1280, 720),
            "mean3",
            [
                "floor_mean3_w64x1_sd",
                "floor_mean3_w64x1_d",
                "floor_mean3_w64x1_sdt",
                "floor_mean3_w64x1_dt",
            ],
            "processing: treatment light, detail natural, temporal on: the light path \
             (mean3 reduction, kernels floor_mean3_w64x1_sd, floor_mean3_w64x1_d, \
             floor_mean3_w64x1_sdt, floor_mean3_w64x1_dt); a change of the structure \
             rebuilds the pass while the stream runs",
        ),
    ];
    for (size, reduce, kernels, line) in cases {
        let route = choose(&ov08x40, &raw, size, Treatment::Light);
        assert_eq!(route.choice(), Choice::Light, "{size:?}");
        assert_eq!(route.refusal, None, "{size:?}");
        assert_eq!(route.notes, [line], "{size:?}");
        let plan = route.light.as_ref().unwrap();
        assert_eq!(plan.reduce.label(), reduce, "{size:?}");
        assert_eq!(plan.kernels(), kernels, "{size:?}");
        assert_eq!(
            route.runs,
            Runs::Light {
                kernels: kernels.map(str::to_owned).to_vec(),
                noise: *ov08x40.noise(),
            },
            "{size:?}"
        );
        assert!(!route.runs.economy(), "{size:?}");
        // The kernels of the light path read no frame control: the
        // settings' own are what a full pipeline would carry.
        assert_eq!(route.controls(&light), controls_of(&light), "{size:?}");
    }
}

/// The same sensor file without its site pattern: the light path keeps the
/// centred 2x2 cell at 1920x1080 (the 4x4 block is for a sensor with a
/// pattern), and 1280x720 is the same either way.
#[test]
fn a_sensor_without_a_site_pattern_keeps_the_centred_cell_at_1080p() {
    let pattern = "quad_field: {min_level_dn: 8, warm_up: 4, ema: 0.25, cap: 0.01, bound: 0.75}";
    assert!(OV08X40.contains(pattern));
    let plain = OV08X40.replace(pattern, "");
    let ov08x40 = sensor("ov08x40.yaml", &plain);
    assert!(ov08x40.quad_field().is_none());
    let raw = packed(&ov08x40, Some(4864));
    let route = choose(&ov08x40, &raw, (1920, 1080), Treatment::Light);
    assert_eq!(route.choice(), Choice::Light);
    let plan = route.light.as_ref().unwrap();
    assert_eq!(plan.reduce.label(), "bin2c");
    assert_eq!(
        plan.kernels(),
        [
            "floor_bin2c_w8x8_sd",
            "floor_bin2c_w8x8_d",
            "floor_bin2c_w8x8_sdt",
            "floor_bin2c_w8x8_dt",
        ]
    );
    assert!(route.notes[0].contains("(bin2c reduction, kernels floor_bin2c_w8x8_sd,"));
    let route = choose(&ov08x40, &raw, (1280, 720), Treatment::Light);
    assert_eq!(route.light.as_ref().unwrap().reduce.label(), "mean3");
}

/// The OV08X40 under `balanced`: the full pipeline with all the settings,
/// the 4x4 block at both sizes and the sense front.
#[test]
fn ov08x40_balanced_runs_the_full_pipeline_with_the_block_and_the_sense_front() {
    let ov08x40 = sensor("ov08x40.yaml", OV08X40);
    let raw = packed(&ov08x40, Some(4864));
    let balanced = settings(Treatment::Balanced);
    let line = "processing: treatment balanced, detail smooth, temporal on: the full pipeline \
                (detail is the light path's); a change of the structure rebuilds the pass \
                while the stream runs";
    for size in [(1920, 1080), (1280, 720)] {
        let route = choose(&ov08x40, &raw, size, Treatment::Balanced);
        assert_eq!(route.choice(), Choice::Full, "{size:?}");
        assert_eq!(route.refusal, None, "{size:?}");
        assert!(route.light.is_none(), "{size:?}");
        assert_eq!(route.notes, [line], "{size:?}");
        assert_eq!(route.mode(), ReductionMode::Block4, "{size:?}");
        assert_eq!(route.front(), Front::Sense, "{size:?}");
        assert_eq!(route.shape.front_name(), "Sense", "{size:?}");
        assert!(!route.runs.economy(), "{size:?}");
        assert_eq!(route.controls(&balanced), controls_of(&balanced));
        assert_eq!(route.controls(&balanced), FrameControls::default());
    }
}

/// A sensor the light path does not serve (not the OV08X40's packed lines of
/// 3856 samples), under `light`: the economy profile, with the light path's
/// reason; the daemon's journal test reads the same two phrases (the
/// profile's name and "the light path").
fn economy_and_full(name: &str, text: &str, refusal: &str, light_line: &str, balanced_line: &str) {
    let sensor = sensor(&format!("{name}.yaml"), text);
    let raw = packed(&sensor, None);
    let size = (1280, 720);
    let light = settings(Treatment::Light);
    let economy = choose(&sensor, &raw, size, Treatment::Light);
    assert_eq!(economy.choice(), Choice::Economy, "{name}");
    assert_eq!(economy.refusal.as_deref(), Some(refusal), "{name}");
    assert!(economy.light.is_none(), "{name}");
    assert_eq!(economy.notes, [light_line], "{name}");
    assert!(economy.runs.economy(), "{name}");
    assert_eq!(economy.controls(&light), economy_controls(&light), "{name}");
    let balanced = settings(Treatment::Balanced);
    let full = choose(&sensor, &raw, size, Treatment::Balanced);
    assert_eq!(full.choice(), Choice::Full, "{name}");
    assert_eq!(full.refusal, None, "{name}");
    assert!(full.light.is_none(), "{name}");
    assert_eq!(full.notes, [balanced_line], "{name}");
    assert!(!full.runs.economy(), "{name}");
    assert_eq!(full.controls(&balanced), controls_of(&balanced), "{name}");
}

#[test]
fn ov02e10_light_runs_the_economy_profile_and_balanced_the_full_pipeline() {
    economy_and_full(
        "ov02e10",
        OV02E10,
        "the light path reads packed lines of 4820 bytes only, not packed lines of 2412 bytes",
        "processing: treatment light, detail natural, temporal on: the full pipeline as the \
         economy profile: the light path reads packed lines of 4820 bytes only, not packed \
         lines of 2412 bytes; a change of the structure rebuilds the pass while the stream runs",
        "processing: treatment balanced, detail smooth, temporal on: the full pipeline (detail \
         is the light path's); a change of the structure rebuilds the pass while the stream runs",
    );
}

#[test]
fn hi556_light_runs_the_economy_profile_and_balanced_the_full_pipeline() {
    economy_and_full(
        "hi556",
        HI556,
        "the light path reads packed lines of 4820 bytes only, not packed lines of 3240 bytes",
        "processing: treatment light, detail natural, temporal on: the full pipeline as the \
         economy profile: the light path reads packed lines of 4820 bytes only, not packed \
         lines of 3240 bytes; a change of the structure rebuilds the pass while the stream runs",
        "processing: treatment balanced, detail smooth, temporal on: the full pipeline (detail \
         is the light path's); a change of the structure rebuilds the pass while the stream runs",
    );
}

/// `light` above 1080p: the light path refuses, and neither is it the
/// economy profile: the full pipeline with all the settings.
#[test]
fn light_above_1080p_runs_the_full_pipeline() {
    let ov08x40 = sensor("ov08x40.yaml", OV08X40);
    let raw = packed(&ov08x40, Some(4864));
    let light = settings(Treatment::Light);
    let route = choose(&ov08x40, &raw, (3840, 2160), Treatment::Light);
    assert_eq!(route.choice(), Choice::Full);
    assert_eq!(
        route.refusal.as_deref(),
        Some("above 1080p the full treatment runs (3840x2160)")
    );
    assert!(route.light.is_none());
    assert_eq!(
        route.notes,
        [
            "processing: treatment light, detail natural, temporal on: the full pipeline: \
             above 1080p the full treatment runs (3840x2160); a change of the structure \
             rebuilds the pass while the stream runs"
        ]
    );
    assert!(!route.runs.economy());
    // All the settings act: the full pipeline's controls, not the profile's.
    assert_eq!(route.controls(&light), controls_of(&light));
}
