//! The path choice of the camera stack: which of the three
//! paths runs a stream, decided on the CPU alone, so that the daemon and
//! the offline tool (`isp-render`) make the same choice and write the same
//! words.
//!
//! The three paths ([`Choice`]):
//! - the **light path** ([`Runs::Light`]): `treatment = "light"` and
//!   [`LightPlan::new`] accepts the stream (the floor's one pass, NV12 at
//!   1280x720 or 1920x1080 from the OV08X40's packed lines);
//! - the **economy profile** ([`Runs::Full`] with `economy`):
//!   `treatment = "light"`, the light path refuses the stream, and the
//!   stream is NV12 up to 1080p ([`runs_economy`]): the full pipeline with
//!   the light path's stages ([`economy_controls`]) and the automatic
//!   reduction;
//! - the **full pipeline** ([`Runs::Full`]): `treatment = "balanced"`, or
//!   `light` on a stream that is not NV12 (the light path and its economy
//!   profile are NV12's) or is above 1080p ([`above_ceiling`]), with all
//!   the settings ([`controls_of`]; the gain widens its smoothing,
//!   [`follow_gain`]).
//!
//! Under the light path and the economy profile the gain raises `detail`
//! ([`Floor`]): the structure carries the floor ([`Structure::floor`]), so
//! the plan is the one of the detail in force.
//!
//! [`route`] is the one entry: it takes the structure a stream is built on
//! ([`Structure`]) and what the stream gives ([`Stream`]), and returns the
//! [`Route`]: the path, the light path's refusal, the journal's notes, the
//! reduction mode and the front. It runs nothing on the GPU: the daemon
//! builds the pass from the [`Route`], the tool renders from it.
//!
//! - [`light`]: the light path's plan and the journal's processing line;
//! - [`shape`]: the full pipeline's plan, tables and front, and the
//!   reduction asked for;
//! - [`layout`]: the stream's raw layout, with the sensor file's levels;
//! - [`noise`]: the noise model at the sensor file's noise point;
//! - [`controls`]: the frame's controls of the full pipeline and of the
//!   economy profile.

#![forbid(unsafe_code)]

pub mod controls;
pub mod layout;
pub mod light;
pub mod noise;
pub mod shape;

use hyprnux_camera_stack_isp::{DefectThresholds, FrameControls, Front, RawLayout, ReductionMode};
use hyprnux_camera_stack_proto::{Layout, PixelFormat};
use hyprnux_camera_stack_sensor::description::{Noise, QuadField, SensorDescription};
use hyprnux_camera_stack_sensor::settings::{CameraSettings, Processing, Reduction, Treatment};

pub use controls::{
    controls_of, economy_controls, economy_controls_at, effective_detail, floor_for, follow_gain,
    follow_settings, Floor, FloorTrack, Followed,
};
pub use layout::{raw_layout, stream_layout};
pub use light::{above_ceiling, processing_line, LightPlan};
pub use noise::FrameNoise;
pub use shape::{mode_word, reduction_mode, IspShape};

/// What a stream's pass is built on.
#[derive(Debug, Clone)]
pub struct Structure {
    /// The processing: the preset, its detail resolved, `temporal`.
    pub processing: Processing,
    /// The reduction the full pipeline is asked for.
    pub reduction: Reduction,
    /// The sensor file with the per-sensor levels' values: the black
    /// level, the noise point, the quad field.
    pub sensor: SensorDescription,
    /// What the gain imposes on `detail` under `treatment = "light"`: the
    /// detail the pass runs is the processing's raised to it
    /// ([`effective_detail`]). The stream's loop holds it
    /// ([`FloorTrack`]); a structure from the settings has none.
    pub floor: Floor,
}

impl Structure {
    /// The structure `settings` ask for on `sensor`, with no floor.
    pub fn of(settings: &CameraSettings, sensor: &SensorDescription) -> Structure {
        Structure {
            processing: settings.processing(),
            reduction: settings.reduction,
            sensor: sensor.clone(),
            floor: Floor::None,
        }
    }

    /// The same structure under `floor`.
    pub fn at_floor(mut self, floor: Floor) -> Structure {
        self.floor = floor;
        self
    }
}

/// What a pass runs: two structures that run the same are one pass, and a
/// change between them rebuilds nothing.
#[derive(Debug, Clone, PartialEq)]
pub enum Runs {
    /// The light path.
    Light {
        /// The variants' kernels ([`LightPlan::kernels`]): the reduction,
        /// the detail stage and T.
        kernels: Vec<String>,
        /// The sensor file's noise point the stream runs.
        noise: Noise,
    },
    /// The full pipeline, with all the settings or as the economy profile.
    Full {
        /// The planner's reduction mode.
        mode: ReductionMode,
        /// S6 on (`temporal`) or off.
        temporal: bool,
        /// The raw layout's black level per position.
        black: [u16; 4],
        /// The sensor file's noise point the stream runs.
        noise: Noise,
        /// The sensor file's quad field.
        quad: Option<QuadField>,
        /// The economy profile: `treatment = "light"` on an NV12 stream
        /// the light path does not serve, up to 1080p ([`runs_economy`]).
        /// The frames carry its controls ([`economy_controls_at`]) and the
        /// pattern of the sensor is on.
        economy: bool,
    },
}

impl Runs {
    /// Whether the pass runs the economy profile.
    pub const fn economy(&self) -> bool {
        matches!(self, Runs::Full { economy: true, .. })
    }
}

/// Whether the full pipeline runs a stream as the economy profile: the
/// processing is `light`, the light path does not serve the stream
/// (`light_serves`), the stream is NV12 (the light path and its profile
/// are NV12's: any other format runs the full pipeline with all the
/// settings) and the stream (`w` x `h`) is not above 1080p, where the full
/// treatment runs with all the settings too.
pub fn runs_economy(
    treatment: Treatment,
    light_serves: bool,
    format: PixelFormat,
    (w, h): (u16, u16),
) -> bool {
    treatment == Treatment::Light
        && !light_serves
        && format == PixelFormat::Nv12
        && !above_ceiling(w, h)
}

/// What a stream gives the choice: the capture's raw layout, the relay's
/// layout, the frame period, and the shipped sensor file.
#[derive(Clone, Copy)]
pub struct Stream<'a> {
    /// The capture's raw layout with the shipped file's levels
    /// ([`stream_layout`]).
    pub raw: &'a RawLayout,
    /// The relay's layout (format, size, planes).
    pub layout: Layout,
    /// The capture's frame period, ns.
    pub period_ns: u64,
    /// The shipped sensor file: levels equal to its keep today's tables.
    pub shipped: &'a SensorDescription,
}

/// The three paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    /// The light path.
    Light,
    /// The full pipeline as the economy profile.
    Economy,
    /// The full pipeline with all the settings.
    Full,
}

impl Choice {
    /// The path's name: `light`, `economy` or `full`.
    pub const fn word(self) -> &'static str {
        match self {
            Choice::Light => "light",
            Choice::Economy => "economy",
            Choice::Full => "full",
        }
    }
}

/// A structure planned for a stream: the choice of the path and what the
/// GPU step needs of it, with no GPU work.
pub struct Route {
    /// What the pass runs ([`Route::choice`] says which path).
    pub runs: Runs,
    /// The stream's raw layout, with the sensor file's black level.
    pub raw: RawLayout,
    /// The full pipeline's shape (its plan, tables and front), made for
    /// every path: the light path's transfer and output size too. Its
    /// reduction mode is the planner's, `reduction` ignored under the
    /// economy profile.
    pub shape: IspShape,
    /// The light path's plan, when it runs the stream.
    pub light: Option<LightPlan>,
    /// Why the light path refused the stream: `Some` only when
    /// `treatment = "light"` asked for it and [`LightPlan::new`] refused.
    pub refusal: Option<String>,
    /// The noise model at the sensor file's noise point (the shipped
    /// file's when the point does not fit).
    pub noise: FrameNoise,
    /// The dynamic defect test's thresholds, at the model's highest gain.
    pub thresholds: DefectThresholds,
    /// The journal's words in the order the daemon writes them: the
    /// processing line ([`processing_line`]) first, then the black
    /// level's note, the noise point's note and, on the full pipeline, the
    /// reduction's note, when there are some.
    pub notes: Vec<String>,
}

impl Route {
    /// The path the stream runs.
    pub fn choice(&self) -> Choice {
        match &self.runs {
            Runs::Light { .. } => Choice::Light,
            Runs::Full { economy: true, .. } => Choice::Economy,
            Runs::Full { economy: false, .. } => Choice::Full,
        }
    }

    /// The planner's reduction mode of the full pipeline's shape. Under the
    /// light path it is the mode the full pipeline would take; the light
    /// path's own reduction is [`LightPlan::reduce`].
    pub fn mode(&self) -> ReductionMode {
        self.shape.plan.mode
    }

    /// The full pipeline's front (`Sense` or `Passes`).
    pub fn front(&self) -> Front {
        self.shape.front()
    }

    /// The frame's controls of the path under `settings`: the economy
    /// profile's own ([`economy_controls`]) while the path is that
    /// profile, the settings' ([`controls_of`]) else; the gain does not
    /// move them (see [`Route::frame_at`]). The light path's kernels read
    /// `temporal` and `detail` only, through its plan.
    pub fn controls(&self, settings: &CameraSettings) -> FrameControls {
        if self.runs.economy() {
            economy_controls(settings)
        } else {
            controls_of(settings)
        }
    }

    /// The frame's controls and S7's spatial σ of the path at `gain` (the
    /// daemon's `Tuning::analogue_gain`: the analogue gain over unity times
    /// the digital gain over the driver's default) under `settings`: the
    /// economy profile's own at the detail `floor` leaves
    /// ([`economy_controls_at`], the default σ), the full pipeline's with
    /// the smoothing that follows the gain ([`follow_settings`]). The one
    /// function the daemon and the offline tool evaluate per frame.
    pub fn frame_at(&self, settings: &CameraSettings, gain: f64, floor: Floor) -> Followed {
        if self.runs.economy() {
            let sigma = follow_gain(&FrameControls::default(), 0.0);
            Followed {
                controls: economy_controls_at(settings, floor),
                ..sigma
            }
        } else {
            follow_settings(settings, gain)
        }
    }
}

/// The path `structure` asks for on `stream`, planned on the CPU.
///
/// The light path when the processing asks for it and serves the stream;
/// else the full pipeline, with one note (never a refusal). Under `light`,
/// on an NV12 stream up to 1080p, that pipeline is the economy profile: the
/// light path's stages by the full pipeline's kernels, the reduction
/// automatic (the user's `reduction` is ignored). On any other stream under
/// `light` it is the full pipeline with all the settings. The detail of the
/// light path and of the economy profile is the processing's raised to the
/// structure's floor ([`effective_detail`]). An error is a stream the ISP
/// cannot plan.
pub fn route(structure: &Structure, stream: &Stream<'_>) -> Result<Route, String> {
    // A level the ISP refuses keeps the shipped file's, with a note: a
    // sensor file never stops the camera.
    let (raw, black_note) = raw_layout(stream.raw, &structure.sensor, stream.shipped);
    let asked = structure.processing;
    let processing = match asked.treatment {
        Treatment::Light => Processing {
            detail: effective_detail(asked.detail, structure.floor),
            ..asked
        },
        Treatment::Balanced => asked,
    };
    let (light, why) = match processing.treatment {
        Treatment::Light => match LightPlan::new(
            processing,
            &raw,
            stream.layout,
            structure.sensor.quad_field().is_some(),
        ) {
            Ok(plan) => (Some(plan), None),
            Err(why) => (None, Some(why)),
        },
        Treatment::Balanced => (None, None),
    };
    let size = stream.layout.size();
    let economy = runs_economy(
        processing.treatment,
        light.is_some(),
        stream.layout.format(),
        (size.width(), size.height()),
    );
    let reduction = if economy {
        Reduction::Auto
    } else {
        structure.reduction
    };
    let (shape, reduction_note) = IspShape::new(
        &raw,
        stream.layout,
        stream.period_ns,
        (reduction, processing.temporal),
    )?;
    let (noise, point, noise_note) =
        match FrameNoise::of_point(structure.sensor.noise(), stream.shipped.noise()) {
            Ok(noise) => (noise, *structure.sensor.noise(), None),
            Err(why) => (
                FrameNoise::ov08x40(),
                *stream.shipped.noise(),
                Some(format!("{why}; the shipped file's noise point runs")),
            ),
        };
    let thresholds = DefectThresholds::new(
        &noise.highest(),
        DefectThresholds::DEFAULT_K,
        DefectThresholds::DEFAULT_T0_DN,
    )
    .map_err(|e| e.to_string())?;
    // The detail the gain imposes only reads on the paths that have a detail
    // stage: the full pipeline keeps the settings' own.
    let chosen = asked.detail.resolve(Treatment::Light);
    let imposed = (light.is_some() || economy) && processing.detail != chosen;
    let shown = if light.is_some() || economy {
        processing
    } else {
        asked
    };
    let mut notes = vec![processing_line(
        shown,
        light.as_ref(),
        why.as_deref(),
        economy,
        imposed.then_some(chosen),
    )];
    notes.extend(black_note);
    notes.extend(noise_note);
    let runs = match &light {
        Some(plan) => Runs::Light {
            kernels: plan.kernels(),
            noise: point,
        },
        None => {
            notes.extend(reduction_note);
            Runs::Full {
                mode: shape.plan.mode,
                temporal: shape.config.temporal,
                black: raw.black(),
                noise: point,
                quad: structure.sensor.quad_field().copied(),
                economy,
            }
        }
    };
    Ok(Route {
        runs,
        raw,
        shape,
        light,
        refusal: why,
        noise,
        thresholds,
        notes,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    //! The structure's CPU part: the per-sensor levels' layout and noise,
    //! and what two light-path plans run. No GPU.

    use std::path::Path;

    use hyprnux_camera_stack_floor::setup::RAW_STRIDE;
    use hyprnux_camera_stack_isp::{ov08x40, Packing};
    use hyprnux_camera_stack_proto::{PixelFormat, Size, StrideAlign};
    use hyprnux_camera_stack_sensor::settings::Detail;
    use hyprnux_camera_stack_sensor::tuning::{read_user, Levels};

    use super::*;
    use crate::layout::black_at;

    const YAML: &[u8] = include_bytes!("../../../data/sensors/ov08x40.yaml");

    /// The shipped sensor file with the levels of `text` (a sensor file's
    /// keys) over it.
    fn sensor(text: &str) -> SensorDescription {
        let user = read_user(Path::new("user"), text);
        assert!(user.notes.is_empty(), "{:?}", user.notes);
        Levels {
            user: Some(&user),
            ..Levels::default()
        }
        .description(Path::new("ov08x40.yaml"), YAML)
        .unwrap()
    }

    fn layout(size: (u16, u16)) -> Layout {
        let size = Size::new(size.0, size.1).unwrap();
        Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap()
    }

    #[test]
    fn the_sensor_file_s_levels_change_the_layout_and_the_noise() {
        let shipped = sensor("");
        let base = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        let layout_note = |s: &SensorDescription| raw_layout(&base, s, &shipped);
        let raw = |s: &SensorDescription| {
            let (raw, note) = layout_note(s);
            assert_eq!(note, None);
            raw
        };
        // The shipped levels: today's layout and noise model, bit for bit.
        let today = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        assert_eq!(raw(&shipped), today);
        let bench = FrameNoise::ov08x40();
        let same = FrameNoise::of_point(shipped.noise(), shipped.noise()).unwrap();
        for gain in [1.0, 2.0, 4.0, 15.5] {
            assert_eq!(same.at(gain), bench.at(gain));
        }
        // Another black level: the full pipeline's layout takes it, the
        // light path leaves the stream to it.
        // R 66, Gr 67, Gb 68, B 69 at the SGRBG positions Gr R B Gb.
        let other = sensor("black-level = [66, 67, 68, 69]\n");
        let darker = raw(&other);
        assert_eq!(darker.black(), [67, 66, 69, 68]);
        // One under the 12.4 plane's headroom: the shipped level, a note.
        let (kept, note) = layout_note(&sensor("black-level = [60, 61, 62, 63]\n"));
        assert_eq!(kept, today);
        let note = note.unwrap();
        assert!(
            note.contains("[60, 61, 62, 63] (R, Gr, Gb, B in 10-bit DN) does not fit")
                && note.contains("the shipped file's [64, 64, 64, 64] runs"),
            "{note}"
        );
        let processing = Processing {
            treatment: Treatment::Light,
            detail: Detail::Auto,
            temporal: true,
        };
        let small = layout((1280, 720));
        assert!(LightPlan::new(processing, &today, small, true).is_ok());
        let refused = LightPlan::new(processing, &darker, small, true).unwrap_err();
        assert!(refused.contains("black 64 DN only"), "{refused}");
        // Another noise point: the model's entry scaled by its ratios.
        let noisier = sensor("noise-k = 4.0\nnoise-read = 20.0\n");
        let scaled = FrameNoise::of_point(noisier.noise(), shipped.noise()).unwrap();
        let (high, base) = (scaled.highest(), bench.highest());
        let k = 4.0 / shipped.noise().k_dn_per_e();
        let read = 20.0 / shipped.noise().read_dn2();
        assert_eq!(high.gain, base.gain);
        assert!((f64::from(high.a / base.a) - k).abs() < 1e-4, "{high:?}");
        assert!((f64::from(high.b / base.b) - read).abs() < 1e-4, "{high:?}");
    }

    /// The OV08X40's full mode gives today's layout, either packing; a
    /// mode of another order and depth takes its own.
    #[test]
    fn the_stream_layout_is_the_bench_s_for_the_ov08x40() {
        let shipped = sensor("");
        let full = shipped
            .modes()
            .iter()
            .find(|m| (m.size().w(), m.size().h()) == (3856, 2176))
            .unwrap();
        for (packing, stride) in [
            (Packing::Csi2Raw10, RAW_STRIDE),
            (Packing::Unpacked16, 7744),
        ] {
            assert_eq!(
                stream_layout(&shipped, full, packing, stride).unwrap(),
                ov08x40(packing, stride).unwrap()
            );
        }
        // R 66, Gr 67, Gb 68, B 69 at 10 bits; the same at 12 bits ×4.
        assert_eq!(black_at([66, 67, 68, 69], 10, 12), [264, 268, 272, 276]);
        assert_eq!(black_at([64, 64, 64, 64], 10, 8), [16; 4]);
    }

    #[test]
    fn economy_rule_covers_every_refusal_below_the_ceiling() {
        let shipped = sensor("");
        let packed = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        let unpacked = ov08x40(Packing::Unpacked16, 3856 * 2).unwrap();
        let (darker, _) = raw_layout(
            &packed,
            &sensor("black-level = [66, 67, 68, 69]\n"),
            &shipped,
        );
        let layout_of = |format, (w, h): (u16, u16)| {
            let size = Size::new(w, h).unwrap();
            Layout::linear(format, size, StrideAlign::DEFAULT).unwrap()
        };
        let processing = |treatment| Processing {
            treatment,
            detail: Detail::Auto,
            temporal: true,
        };
        let rule = |raw: &RawLayout, format, size: (u16, u16), treatment| {
            let refused = LightPlan::new(processing(treatment), raw, layout_of(format, size), true);
            let served = refused.is_ok();
            (served, runs_economy(treatment, served, format, size))
        };
        let nv12 = PixelFormat::Nv12;
        // Every way the light path refuses an NV12 stream up to 1080p (the
        // size, the raw lines' packing, the black level): the economy
        // profile.
        let refusals = [
            (&packed, nv12, (640, 480)),
            (&packed, nv12, (1920, 1088)),
            (&unpacked, nv12, (1280, 720)),
            (&unpacked, nv12, (1920, 1080)),
            (&darker, nv12, (1280, 720)),
            (&darker, nv12, (1920, 1080)),
        ];
        for (raw, format, size) in refusals {
            let want = !super::above_ceiling(size.0, size.1);
            assert_eq!(
                rule(raw, format, size, Treatment::Light),
                (false, want),
                "{format:?} {size:?}"
            );
            // Balanced never: the full pipeline with every setting.
            assert!(
                !rule(raw, format, size, Treatment::Balanced).1,
                "{format:?} {size:?}"
            );
        }
        // Any other format is the full pipeline with all the settings,
        // whatever the size and the raw lines: no economy.
        let others = [
            PixelFormat::I420,
            PixelFormat::Yuy2,
            PixelFormat::Bgra,
            PixelFormat::P010,
        ];
        for format in others {
            for raw in [&packed, &unpacked, &darker] {
                for size in [(640, 480), (1280, 720), (1920, 1080), (3840, 2160)] {
                    assert_eq!(
                        rule(raw, format, size, Treatment::Light),
                        (false, false),
                        "{format:?} {size:?}"
                    );
                }
            }
        }
        // Above 1080p: the full treatment with all the settings.
        for size in [(3840, 2160), (3852, 2176), (1928, 1088)] {
            for raw in [&packed, &unpacked] {
                assert_eq!(
                    rule(raw, nv12, size, Treatment::Light),
                    (false, false),
                    "{size:?}"
                );
            }
        }
        // The light path serves the stream: no economy.
        for size in [(1280, 720), (1920, 1080)] {
            assert_eq!(rule(&packed, nv12, size, Treatment::Light), (true, false));
        }
        // The pass in force says it: the economy rides in `Runs`, so two
        // passes that differ by it are two passes.
        let full = |economy| Runs::Full {
            mode: ReductionMode::Block4,
            temporal: true,
            black: [64; 4],
            noise: *shipped.noise(),
            quad: None,
            economy,
        };
        assert!(full(true).economy() && !full(false).economy());
        assert_ne!(full(true), full(false));
        let light = Runs::Light {
            kernels: Vec::new(),
            noise: *shipped.noise(),
        };
        assert!(!light.economy());
    }

    #[test]
    fn detail_auto_and_natural_run_the_same_light_path() {
        let raw = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        let kernels = |detail, temporal| {
            let processing = Processing {
                treatment: Treatment::Light,
                detail,
                temporal,
            };
            LightPlan::new(processing, &raw, layout((1920, 1080)), true)
                .unwrap()
                .kernels()
        };
        assert_eq!(kernels(Detail::Auto, true), kernels(Detail::Natural, true));
        assert_ne!(kernels(Detail::Natural, true), kernels(Detail::Sharp, true));
        assert_ne!(
            kernels(Detail::Natural, true),
            kernels(Detail::Natural, false)
        );
        assert_eq!(kernels(Detail::Smooth, false).len(), 2);
        assert_eq!(kernels(Detail::Smooth, true).len(), 4);
    }
}
