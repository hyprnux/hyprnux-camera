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
    controls_of, economy_controls, economy_controls_at, follow_settings, route, stream_layout,
    Choice, Floor, Route, Runs, Stream, Structure,
};
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, Detail, Treatment};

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
    choose_as(
        sensor,
        raw,
        (PixelFormat::Nv12, size),
        &settings(treatment),
        Floor::None,
    )
}

/// The choice for a stream of `format` and size on `sensor` read as `raw`,
/// under `settings` and the gain's `floor`.
fn choose_as(
    sensor: &SensorDescription,
    raw: &RawLayout,
    (format, size): (PixelFormat, (u16, u16)),
    settings: &CameraSettings,
    floor: Floor,
) -> Route {
    let size = Size::new(size.0, size.1).unwrap();
    let layout = Layout::linear(format, size, StrideAlign::DEFAULT).unwrap();
    let structure = Structure::of(settings, sensor).at_floor(floor);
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
            "processing: treatment light, detail natural, temporal on: the full pipeline with \
             all the settings (detail is the light path's): above 1080p the full treatment \
             runs (3840x2160); a change of the structure rebuilds the pass while the stream \
             runs"
        ]
    );
    assert!(!route.runs.economy());
    // All the settings act: the full pipeline's controls, not the profile's.
    assert_eq!(route.controls(&light), controls_of(&light));
}

/// `light` on a stream that is not NV12 (the light path and its economy
/// profile are NV12's): the full pipeline with all the settings, as before
/// the economy profile: the person's `denoise`, `sharpness`, `reduction` and
/// `site-pattern`, whatever the size and the sensor, and the line says so.
#[test]
fn light_on_a_stream_that_is_not_nv12_runs_the_full_pipeline_with_the_settings() {
    let big = vec![(640, 480), (1280, 720), (1920, 1080), (3840, 2160)];
    for (name, text, stride, sizes) in [
        ("ov08x40", OV08X40, Some(4864), big),
        ("ov02e10", OV02E10, None, vec![(1280, 720)]),
        ("hi556", HI556, None, vec![(1280, 720)]),
    ] {
        let sensor = sensor(&format!("{name}.yaml"), text);
        let raw = packed(&sensor, stride);
        let light = settings(Treatment::Light);
        for format in [PixelFormat::Bgra, PixelFormat::P010, PixelFormat::Yuy2] {
            for &size in &sizes {
                let why = format!("{name} {format:?} {size:?}");
                let route = choose_as(&sensor, &raw, (format, size), &light, Floor::None);
                assert_eq!(route.choice(), Choice::Full, "{why}");
                assert!(route.light.is_none() && !route.runs.economy(), "{why}");
                assert!(route.refusal.is_some(), "{why}");
                assert_eq!(route.controls(&light), controls_of(&light), "{why}");
                assert!(
                    route.notes[0].contains(
                        "the full pipeline with all the settings (detail is the light path's): "
                    ),
                    "{why}: {}",
                    route.notes[0]
                );
                assert!(!route.notes[0].contains("economy"), "{why}");
                // The gain's floor is for the light path and the economy
                // profile: nothing changes here.
                let floored = choose_as(&sensor, &raw, (format, size), &light, Floor::Smooth);
                assert_eq!(floored.runs, route.runs, "{why}");
                assert_eq!(floored.notes, route.notes, "{why}");
            }
        }
    }
}

/// The gain's floor raises the light path's detail: the plan is the one of
/// the detail in force, so a step is a different pass; smooth never moves
/// and the line says what the gain imposed.
#[test]
fn the_gain_floor_raises_the_detail_of_the_light_path() {
    let ov08x40 = sensor("ov08x40.yaml", OV08X40);
    let raw = packed(&ov08x40, Some(4864));
    let nv12 = (PixelFormat::Nv12, (1920, 1080));
    let kernels = |detail: Detail, floor: Floor| {
        let settings = CameraSettings {
            treatment: Treatment::Light,
            detail,
            ..CameraSettings::default()
        };
        let route = choose_as(&ov08x40, &raw, nv12, &settings, floor);
        assert_eq!(route.choice(), Choice::Light);
        (
            route.light.as_ref().unwrap().kernels(),
            route.notes[0].clone(),
        )
    };
    let (natural, natural_line) = kernels(Detail::Natural, Floor::None);
    let (smooth, smooth_line) = kernels(Detail::Smooth, Floor::None);
    let (sharp, sharp_line) = kernels(Detail::Sharp, Floor::None);
    assert!(natural != smooth && natural != sharp && smooth != sharp);
    // No floor: the person's detail, the line as before.
    assert!(!natural_line.contains("the gain"), "{natural_line}");
    assert!(
        smooth_line.contains("detail smooth, temporal on"),
        "{smooth_line}"
    );
    assert!(
        sharp_line.contains("detail sharp, temporal on"),
        "{sharp_line}"
    );
    for detail in [Detail::Auto, Detail::Natural, Detail::Sharp] {
        // Smooth from a gain of 8: the smooth plan, whatever was asked.
        let (up, line) = kernels(detail, Floor::Smooth);
        assert_eq!(up, smooth, "{detail:?}");
        assert!(line.starts_with("processing: treatment light, detail smooth, temporal on: "));
        assert!(
            line.contains("detail smooth because of the gain (asked: "),
            "{line}"
        );
    }
    // Natural from a gain of 4: sharp is raised, natural and auto stay.
    let (raised, line) = kernels(Detail::Sharp, Floor::Natural);
    assert_eq!(raised, natural);
    assert!(
        line.contains("detail natural because of the gain (asked: sharp)"),
        "{line}"
    );
    for detail in [Detail::Auto, Detail::Natural] {
        let (held, line) = kernels(detail, Floor::Natural);
        assert_eq!(held, natural, "{detail:?}");
        assert!(!line.contains("the gain"), "{line}");
    }
    // Smooth never moves.
    for floor in [Floor::None, Floor::Natural, Floor::Smooth] {
        let (held, line) = kernels(Detail::Smooth, floor);
        assert_eq!(held, smooth, "{floor:?}");
        assert!(!line.contains("the gain"), "{line}");
    }
    // The same floor, the same pass: the structure change that does not
    // change the kernels is no rebuild (`Runs` is equal).
    let settings = settings(Treatment::Light);
    let at = |floor| choose_as(&ov08x40, &raw, nv12, &settings, floor).runs;
    assert_eq!(at(Floor::None), at(Floor::None));
    assert_ne!(at(Floor::None), at(Floor::Smooth));
    assert_eq!(at(Floor::None), at(Floor::Natural));
}

/// The economy profile (an NV12 stream the light path refuses) follows the
/// floor through its frame controls, not its pass: the pass is the same,
/// and the line says what the gain imposed.
#[test]
fn the_gain_floor_raises_the_detail_of_the_economy_profile() {
    let ov02e10 = sensor("ov02e10.yaml", OV02E10);
    let raw = packed(&ov02e10, None);
    let size = (PixelFormat::Nv12, (1280, 720));
    let sharp = CameraSettings {
        treatment: Treatment::Light,
        detail: Detail::Sharp,
        ..CameraSettings::default()
    };
    let flat = choose_as(&ov02e10, &raw, size, &sharp, Floor::None);
    let smooth = choose_as(&ov02e10, &raw, size, &sharp, Floor::Smooth);
    assert_eq!(flat.choice(), Choice::Economy);
    assert_eq!(smooth.choice(), Choice::Economy);
    assert_eq!(flat.runs, smooth.runs);
    assert!(
        flat.notes[0].contains("detail sharp, temporal on"),
        "{}",
        flat.notes[0]
    );
    assert!(
        smooth.notes[0].contains("detail smooth because of the gain (asked: sharp)"),
        "{}",
        smooth.notes[0]
    );
    // The frame carries the detail in force.
    let frame = smooth.frame_at(&sharp, 9.0, Floor::Smooth);
    assert_eq!(frame.controls, economy_controls_at(&sharp, Floor::Smooth));
    assert_eq!(frame.controls.denoise, 1.0);
    assert_eq!(
        flat.frame_at(&sharp, 1.0, Floor::None).controls,
        economy_controls(&sharp)
    );
    // The economy profile's σ is the ISP's default, whatever the gain.
    assert_eq!((frame.luma_sigma, frame.chroma_sigma), (1.2, 1.2));
}

/// The full pipeline's frame follows the gain (`Route::frame_at`): the
/// shipped settings are today's frame at a low gain, wider σ and a harder
/// blend at the sensor's highest.
#[test]
fn the_full_pipeline_frame_follows_the_gain() {
    let ov08x40 = sensor("ov08x40.yaml", OV08X40);
    let raw = packed(&ov08x40, Some(4864));
    let balanced = settings(Treatment::Balanced);
    let route = choose(&ov08x40, &raw, (1920, 1080), Treatment::Balanced);
    let low = route.frame_at(&balanced, 1.0, Floor::None);
    assert_eq!(low.controls, FrameControls::default());
    assert_eq!((low.luma_sigma, low.chroma_sigma), (1.2, 1.2));
    assert_eq!(route.frame_at(&balanced, 2.0, Floor::Smooth), low);
    let high = route.frame_at(&balanced, 15.5, Floor::None);
    assert_eq!(high, follow_settings(&balanced, 15.5));
    assert_eq!((high.luma_sigma, high.chroma_sigma), (1.6, 2.0));
    assert_eq!(high.controls.temporal_strength, 1.5);
}
