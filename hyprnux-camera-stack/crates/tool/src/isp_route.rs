//! `isp-render --daemon-path`: the render takes the path the
//! daemon would take.
//!
//! The daemon runs a stream by one of three paths: the light path, the full
//! pipeline as the economy profile, or the full pipeline with all the
//! settings. Their choice is made on the CPU by the route crate
//! ([`hyprnux_camera_stack_route::route`]), which the daemon and this tool
//! both call, from the settings (`treatment`, `detail`, `temporal`,
//! `reduction`...), the capture's raw layout, the relay's layout and the
//! sensor file. With `--daemon-path`:
//!
//! - the settings come from `--settings FILE` or `--preset NAME` (else the
//!   shipped file), read as the daemon reads them ([`resolve_settings`]),
//!   and every key that picks the path or a stage is applied;
//! - the path is the route's: the light path renders the plan's kernels and
//!   reduction with no quad gain correction (the daemon applies none there);
//!   the economy profile and the full pipeline render by the full pipeline
//!   with the route's plan (its reduction mode and front), configuration,
//!   noise, thresholds and frame controls ([`hyprnux_camera_stack_route::Route::controls`]),
//!   the quad field following `site-pattern` (always on under the economy
//!   profile);
//! - the options that would choose a path or a setting against the daemon
//!   are refused ([`check_options`]): the key goes in the settings file;
//! - `render.json` gains an object `route` ([`RouteFacts`]): the path, the
//!   light path's refusal, the journal's processing line, the reduction, the
//!   front, the notes and the frame controls.
//!
//! `--plan-only` plans without a GPU and without an image: it writes
//! `render.json` with the route and what is known without rendering
//! ([`PlanReport`]), and `--sensor NAME` then plans another sensor file of
//! the data folder (its raw layout is made from the file, as the daemon's
//! `stream_layout` makes it). A render is always of the OV08X40's frames.

use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context as _, Result};
use hyprnux_camera_stack_isp::{Packing, RawLayout, StreamConfig};
use hyprnux_camera_stack_proto::{Layout, PixelFormat, Size, StrideAlign};
use hyprnux_camera_stack_route::{
    floor_for, mode_word, route, stream_layout, Floor, Followed, Route, Runs, Stream, Structure,
};
use hyprnux_camera_stack_sensor::config::SHIPPED_DIR;
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, Treatment as Preset};
use serde::Serialize;

use crate::isp_look::{resolve_daemon, Resolved, SettingsFacts, SettingsPick};
use crate::isp_quad::PatternMode;
use crate::isp_render::{RenderConfig, RenderSize, Treatment};

/// The frame period the route is planned with: the bench's, as the frames'
/// timestamps (the choice of the path does not read it).
const PERIOD_NS: u64 = 35_000_000;

/// The sensor a render is of, and `--plan-only` plans by default.
pub const RENDERED_SENSOR: &str = "ov08x40";

/// The line pitch of the OV08X40's capture on the IPU6 (bytes), what a
/// planned OV08X40 stream is made of.
const OV08X40_PITCH: u32 = 4864;

/// What `--daemon-path` was given.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DaemonOptions {
    /// `--plan-only`: no GPU opened, no image read or written.
    pub plan_only: bool,
    /// `--sensor NAME` (with `--plan-only`): another sensor file of the data
    /// folder.
    pub sensor: Option<String>,
}

/// The options `--daemon-path` refuses, each with what to do instead: they
/// would choose a path or a setting the daemon reads in its settings.
const REFUSED: [(&str, &str); 15] = [
    (
        "--treatment",
        "the daemon's path follows the key `treatment`: put it in the settings file",
    ),
    (
        "--variants",
        "the light path's kernels are the plan's: put `treatment`, `detail` and `temporal` in the settings file",
    ),
    ("--detail", "put `detail` in the settings file"),
    ("--temporal", "put `temporal` in the settings file"),
    (
        "--pattern",
        "the correction follows the key `site-pattern` (always on under the economy profile): put it in the settings file",
    ),
    ("--noise", "the noise point is the sensor file's"),
    ("--p8-tables", "P8's bench tables are not the daemon's"),
    ("--brightness", "put `brightness` in the settings file"),
    ("--contrast", "put `contrast` in the settings file"),
    ("--gamma", "put `gamma` in the settings file"),
    ("--saturation", "put `saturation` in the settings file"),
    (
        "--lift",
        "the lift follows the key `brightness`: put it in the settings file",
    ),
    ("--shoulder", "the shoulder is the daemon's"),
    ("--ccm", "put `matrix` in the settings file"),
    (
        "--daemon-look",
        "the settings are the daemon's already: take them from --settings, --preset or the shipped file",
    ),
];

/// The options `--plan-only` allows: it reads and writes no image.
const PLAN_ONLY: [&str; 8] = [
    "--daemon-path",
    "--plan-only",
    "--size",
    "--out",
    "--sensor",
    "--settings",
    "--preset",
    "--data-dir",
];

/// Refuses the options that contradict `--daemon-path` (`given`: the
/// options named on the command line, in order), with an error that says
/// where the key goes.
pub fn check_options(given: &[String], daemon_path: bool, plan_only: bool) -> Result<()> {
    let has = |name: &str| given.iter().any(|g| g == name);
    ensure!(
        daemon_path || !plan_only,
        "--plan-only: with --daemon-path (it plans what the daemon would run)"
    );
    ensure!(
        plan_only || !has("--sensor"),
        "--sensor NAME: with --daemon-path --plan-only (isp-render renders the OV08X40's frames only)"
    );
    if !daemon_path {
        return Ok(());
    }
    for (option, why) in REFUSED {
        ensure!(
            !has(option),
            "{option} is refused with --daemon-path: {why}"
        );
    }
    if plan_only {
        for option in given {
            ensure!(
                PLAN_ONLY.contains(&option.as_str()),
                "{option} is refused with --plan-only: it reads and writes no image"
            );
        }
    }
    Ok(())
}

/// The settings `--daemon-path` runs with: the pick, or the shipped file of
/// `data_dir` (the install's by default), merged as the daemon merges them
/// ([`resolve_daemon`]).
pub fn resolve_settings(data_dir: Option<PathBuf>, pick: Option<SettingsPick>) -> Result<Resolved> {
    let data_dir = data_dir.unwrap_or_else(|| PathBuf::from(SHIPPED_DIR));
    resolve_daemon(&data_dir, pick.as_ref())
}

/// The tool's own name of the settings' `treatment`.
pub fn tool_treatment(treatment: Preset) -> Treatment {
    match treatment {
        Preset::Light => Treatment::Light,
        Preset::Balanced => Treatment::Balanced,
    }
}

/// The sensors of the data folder, by name.
const SENSORS: [&str; 6] = [
    "hi556", "ov01a10", "ov02c10", "ov02e10", "ov08x40", "ov2740",
];

/// The data folder's sensor file `name`, as the package ships it.
fn sensor_bytes(name: &str) -> Option<&'static [u8]> {
    Some(match name {
        "hi556" => &include_bytes!("../../../data/sensors/hi556.yaml")[..],
        "ov01a10" => &include_bytes!("../../../data/sensors/ov01a10.yaml")[..],
        "ov02c10" => &include_bytes!("../../../data/sensors/ov02c10.yaml")[..],
        "ov02e10" => &include_bytes!("../../../data/sensors/ov02e10.yaml")[..],
        "ov08x40" => &include_bytes!("../../../data/sensors/ov08x40.yaml")[..],
        "ov2740" => &include_bytes!("../../../data/sensors/ov2740.yaml")[..],
        _ => return None,
    })
}

/// The data folder's description of the sensor `name`.
pub fn sensor_file(name: &str) -> Result<SensorDescription> {
    let Some(bytes) = sensor_bytes(name) else {
        bail!("--sensor {name}: one of {}", SENSORS.join(", "));
    };
    let file = format!("{name}.yaml");
    SensorDescription::from_yaml(Path::new(&file), bytes)
        .map_err(|e| anyhow!("the sensor file {file}: {e}"))
}

/// The capture's raw layout of `sensor`'s largest mode, packed RAW10 on
/// lines of the IPU6's pitch for the OV08X40 and of the shortest line (on a
/// 4-byte step) for the others, made as the daemon makes it
/// ([`stream_layout`]). What `--plan-only` plans on.
pub fn capture_layout(sensor: &SensorDescription) -> Result<RawLayout> {
    let mode = sensor
        .modes()
        .iter()
        .max_by_key(|m| u64::from(m.size().w()) * u64::from(m.size().h()))
        .context("the sensor file has no mode")?;
    let stride = if sensor.name().as_str() == RENDERED_SENSOR {
        OV08X40_PITCH
    } else {
        u32::try_from(
            Packing::Csi2Raw10
                .line_bytes(mode.size().w())
                .next_multiple_of(4),
        )
        .context("the line pitch")?
    };
    stream_layout(sensor, mode, Packing::Csi2Raw10, stride).map_err(anyhow::Error::msg)
}

/// The relay's stream a render of `size` is asked for.
fn stream_size(size: RenderSize) -> (u16, u16) {
    match size {
        RenderSize::Full => (3852, 2176),
        RenderSize::P1080 => (1920, 1080),
        RenderSize::P720 => (1280, 720),
    }
}

/// The route `settings` take on `sensor`, for an NV12 stream of `size` read
/// from `raw`: the daemon's own choice, with no floor from the gain.
pub fn plan(
    settings: &CameraSettings,
    sensor: &SensorDescription,
    raw: &RawLayout,
    size: RenderSize,
) -> Result<Route> {
    plan_at(settings, sensor, raw, size, Floor::None)
}

/// [`plan`] under the detail `floor` the gain imposes.
pub fn plan_at(
    settings: &CameraSettings,
    sensor: &SensorDescription,
    raw: &RawLayout,
    size: RenderSize,
    floor: Floor,
) -> Result<Route> {
    let (w, h) = stream_size(size);
    let size = Size::new(w, h).map_err(|e| anyhow!("the stream size {w}x{h}: {e}"))?;
    let layout = Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT)
        .map_err(|e| anyhow!("the stream layout: {e}"))?;
    let structure = Structure::of(settings, sensor).at_floor(floor);
    let stream = Stream {
        raw,
        layout,
        period_ns: PERIOD_NS,
        shipped: sensor,
    };
    route(&structure, &stream).map_err(anyhow::Error::msg)
}

/// The frame controls a route applies, for `render.json`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ControlsFacts {
    pub temporal: bool,
    pub temporal_strength: f32,
    pub denoise: f32,
    pub sharpness: f32,
    pub vibrance: f32,
}

/// The `route` object of `render.json` (only with `--daemon-path`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteFacts {
    /// The path: `light`, `economy` (the full pipeline as the economy
    /// profile) or `full`.
    pub choice: &'static str,
    /// Why the light path refused the stream (`treatment = "light"` only).
    pub refusal: Option<String>,
    /// The line the daemon writes in its journal for the processing.
    pub processing: String,
    /// The reduction: the planner's mode on the full pipeline (`block4`,
    /// `footprint`...), the floor's on the light path (`block4`, `bin2c`,
    /// `mean3`).
    pub reduction: String,
    /// The full pipeline's front (`Sense`, `Passes`); `none` on the light
    /// path.
    pub front: String,
    /// The daemon's journal words for the stream's structure, in order.
    pub notes: Vec<String>,
    /// The frame controls applied; `null` on the light path, whose kernels
    /// read `temporal` and `detail` only, through the plan.
    pub controls: Option<ControlsFacts>,
}

impl RouteFacts {
    /// The facts of `route`, its frames' controls the `followed` ones
    /// ([`Daemon::followed`]).
    pub fn of(route: &Route, followed: &Followed) -> RouteFacts {
        let (reduction, front, controls) = match &route.light {
            Some(plan) => (plan.reduce.label().to_owned(), "none".to_owned(), None),
            None => {
                let c = followed.controls;
                (
                    mode_word(route.mode()).to_owned(),
                    route.shape.front_name(),
                    Some(ControlsFacts {
                        temporal: c.temporal,
                        temporal_strength: c.temporal_strength,
                        denoise: c.denoise,
                        sharpness: c.sharpness,
                        vibrance: c.vibrance,
                    }),
                )
            }
        };
        RouteFacts {
            choice: route.choice().word(),
            refusal: route.refusal.clone(),
            processing: route.notes.first().cloned().unwrap_or_default(),
            reduction,
            front,
            notes: route.notes.clone(),
            controls,
        }
    }

    /// One line for the printout.
    pub fn line(&self) -> String {
        format!(
            "route: {} path, {} reduction, front {}",
            self.choice, self.reduction, self.front
        )
    }
}

/// A route planned for a render, with the settings it was planned from.
pub struct Daemon {
    pub route: Route,
    pub settings: CameraSettings,
    pub facts: RouteFacts,
    /// The gain of the frames (1.0 = the unity analogue code, times the
    /// digital gain over the driver's default): the daemon's
    /// `Tuning::analogue_gain`, which the smoothing follows.
    pub gain: f64,
    /// The detail floor the gain imposes in steady state ([`floor_for`]).
    pub floor: Floor,
    /// What a frame of the path carries at that gain: the daemon's own
    /// function ([`Route::frame_at`]).
    pub followed: Followed,
    /// The route's stream configuration, with the spatial σ the gain gives
    /// (the daemon writes them in the pass's tables by `set_spatial`).
    pub config: StreamConfig,
}

impl Daemon {
    /// The daemon's route for `settings` on `sensor`, for a stream of `size`
    /// read from `raw`, at the lowest gain: nothing follows it.
    pub fn new(
        settings: &CameraSettings,
        sensor: &SensorDescription,
        raw: &RawLayout,
        size: RenderSize,
    ) -> Result<Daemon> {
        Daemon::new_at(settings, sensor, raw, size, 1.0)
    }

    /// [`Daemon::new`] for frames of `gain` (see [`Daemon::gain`]): the
    /// floor a stream that stays at that gain settles at, and the frame
    /// the daemon would carry, so a render does not look cleaner than the
    /// stream.
    pub fn new_at(
        settings: &CameraSettings,
        sensor: &SensorDescription,
        raw: &RawLayout,
        size: RenderSize,
        gain: f64,
    ) -> Result<Daemon> {
        let floor = floor_for(gain, Floor::None);
        let route = plan_at(settings, sensor, raw, size, floor)?;
        let followed = route.frame_at(settings, gain, floor);
        let facts = RouteFacts::of(&route, &followed);
        let mut config = route.shape.config.clone();
        config.spatial.luma_sigma = followed.luma_sigma;
        config.spatial.chroma_sigma = followed.chroma_sigma;
        Ok(Daemon {
            route,
            settings: *settings,
            facts,
            gain,
            floor,
            followed,
            config,
        })
    }

    /// The route of a render: the OV08X40's description, `raw` the layout
    /// of the frames fed, `gain` their analogue gain over unity.
    pub fn for_render(
        config: &RenderConfig,
        raw: &RawLayout,
        size: RenderSize,
        gain: f64,
    ) -> Result<Daemon> {
        let resolved = config
            .settings
            .as_ref()
            .context("--daemon-path has no settings")?;
        Daemon::new_at(
            &resolved.settings,
            &sensor_file(RENDERED_SENSOR)?,
            raw,
            size,
            gain,
        )
    }

    /// The quad field's correction the full pipeline runs: the sensor file's
    /// field, with `site-pattern` (always under the economy profile, where
    /// no hidden setting acts).
    pub fn pattern(&self) -> PatternMode {
        let field = matches!(&self.route.runs, Runs::Full { quad: Some(_), .. });
        if field && (self.route.runs.economy() || self.settings.site_pattern) {
            PatternMode::On
        } else {
            PatternMode::Off
        }
    }
}

/// What `--plan-only` writes as `render.json`: the route and what is known
/// without rendering.
#[derive(Debug, Clone, Serialize)]
pub struct PlanReport {
    pub plan_only: bool,
    /// The sensor file planned.
    pub sensor: String,
    pub size: RenderSize,
    /// The relay's stream.
    pub stream: String,
    /// The capture's raw layout.
    pub raw: String,
    /// The settings the route was planned from.
    pub settings: SettingsFacts,
    pub route: RouteFacts,
}

/// `raw` in words.
fn raw_words(raw: &RawLayout) -> String {
    format!(
        "{} {}x{}, lines of {} bytes",
        if raw.packing() == Packing::Csi2Raw10 {
            "packed RAW10"
        } else {
            "16-bit"
        },
        raw.width(),
        raw.height(),
        raw.stride()
    )
}

/// `--plan-only`: the route of `config`'s settings on the sensor it names
/// (the OV08X40 by default), with no GPU and no image.
pub fn plan_only(config: &RenderConfig) -> Result<PlanReport> {
    let options = config
        .daemon
        .as_ref()
        .context("--plan-only: with --daemon-path")?;
    let resolved = config
        .settings
        .as_ref()
        .context("--daemon-path has no settings")?;
    let size = config
        .size
        .context("isp-render needs --size full|1080p|720p")?;
    let name = options.sensor.as_deref().unwrap_or(RENDERED_SENSOR);
    let sensor = sensor_file(name)?;
    let raw = capture_layout(&sensor)?;
    let daemon = Daemon::new(&resolved.settings, &sensor, &raw, size)?;
    let (w, h) = stream_size(size);
    Ok(PlanReport {
        plan_only: true,
        sensor: name.to_owned(),
        size,
        stream: format!("NV12 {w}x{h}"),
        raw: raw_words(&raw),
        settings: resolved.facts.clone(),
        route: daemon.facts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isp_render::{command, parse, REPORT_NAME};

    /// The package's data folder.
    const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

    /// A fresh folder (the run's own folder when it names one).
    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        static COUNT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("route-{name}-{}-{stamp}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn strings(args: &[&str]) -> Vec<String> {
        args.iter().map(|a| (*a).to_owned()).collect()
    }

    /// `isp-render --daemon-path --plan-only` as the command runs it, with a
    /// settings file of `treatment`: the `render.json` it wrote.
    fn planned(sensor: Option<&str>, treatment: &str, size: &str) -> serde_json::Value {
        let dir = fresh("plan");
        let settings = dir.join("settings.toml");
        std::fs::write(&settings, format!("treatment = \"{treatment}\"\n")).unwrap();
        let out = dir.join("out");
        let mut args = strings(&[
            "--daemon-path",
            "--plan-only",
            "--size",
            size,
            "--data-dir",
            DATA,
            "--settings",
            settings.to_str().unwrap(),
            "--out",
            out.to_str().unwrap(),
        ]);
        if let Some(sensor) = sensor {
            args.extend(strings(&["--sensor", sensor]));
        }
        assert!(command(args.into_iter()).unwrap());
        // No image is written: the report only.
        let names: Vec<_> = std::fs::read_dir(&out)
            .unwrap()
            .map(|e| e.unwrap().file_name())
            .collect();
        assert_eq!(names, [std::ffi::OsString::from(REPORT_NAME)]);
        let text = std::fs::read_to_string(out.join(REPORT_NAME)).unwrap();
        serde_json::from_str(&text).unwrap()
    }

    /// What the route crate itself answers for the same stream: the path,
    /// the refusal and the processing line.
    fn from_the_route(
        sensor: &str,
        treatment: Preset,
        size: (u16, u16),
    ) -> (String, Option<String>, String) {
        let sensor = sensor_file(sensor).unwrap();
        let raw = capture_layout(&sensor).unwrap();
        let settings = CameraSettings {
            treatment,
            ..CameraSettings::default()
        };
        let size = Size::new(size.0, size.1).unwrap();
        let layout = Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap();
        let routed = route(
            &Structure::of(&settings, &sensor),
            &Stream {
                raw: &raw,
                layout,
                period_ns: PERIOD_NS,
                shipped: &sensor,
            },
        )
        .unwrap();
        (
            routed.choice().word().to_owned(),
            routed.refusal.clone(),
            routed.notes[0].clone(),
        )
    }

    /// One case: the tool's `route` object is the route crate's answer and
    /// the words fixed in the route crate's tests.
    fn case(
        (sensor, treatment, size, flag): (&str, Preset, (u16, u16), &str),
        (choice, refusal, processing): (&str, Option<&str>, &str),
    ) -> serde_json::Value {
        let word = match treatment {
            Preset::Light => "light",
            Preset::Balanced => "balanced",
        };
        let written = planned(Some(sensor), word, flag);
        let route = &written["route"];
        let (want_choice, want_refusal, want_line) = from_the_route(sensor, treatment, size);
        assert_eq!(route["choice"], want_choice, "{sensor} {word}");
        assert_eq!(route["choice"], choice, "{sensor} {word}");
        assert_eq!(
            route["refusal"],
            serde_json::json!(want_refusal),
            "{sensor} {word}"
        );
        assert_eq!(
            route["refusal"],
            serde_json::json!(refusal),
            "{sensor} {word}"
        );
        assert_eq!(route["processing"], want_line, "{sensor} {word}");
        assert_eq!(route["processing"], processing, "{sensor} {word}");
        assert_eq!(route["notes"][0], processing, "{sensor} {word}");
        assert_eq!(written["sensor"], sensor);
        written
    }

    /// The OV08X40 under `light` at 1080p: the light path, the 4x4 block
    /// (the sensor file declares a site pattern).
    #[test]
    fn ov08x40_light_plans_the_light_path() {
        let written = case(
            ("ov08x40", Preset::Light, (1920, 1080), "1080p"),
            (
                "light",
                None,
                "processing: treatment light, detail natural, temporal on: the light path \
                 (block4 reduction, kernels floor_block4_w8x8_sd, floor_block4_w8x8_d, \
                 floor_block4_w8x8_sdt, floor_block4_w8x8_dt); a change of the structure \
                 rebuilds the pass while the stream runs",
            ),
        );
        assert_eq!(written["route"]["reduction"], "block4");
        assert!(written["route"]["controls"].is_null());
        // The keys that pick the path and its stages are applied.
        let not_applied = written["settings"]["not_applied"].as_array().unwrap();
        assert!(not_applied.is_empty(), "{not_applied:?}");
    }

    /// The OV08X40 under `balanced` at 1080p: the full pipeline, the 4x4
    /// block and the sense front.
    #[test]
    fn ov08x40_balanced_plans_the_full_pipeline_with_the_block_and_the_sense_front() {
        let written = case(
            ("ov08x40", Preset::Balanced, (1920, 1080), "1080p"),
            (
                "full",
                None,
                "processing: treatment balanced, detail smooth, temporal on: the full pipeline \
                 (detail is the light path's); a change of the structure rebuilds the pass \
                 while the stream runs",
            ),
        );
        assert_eq!(written["route"]["reduction"], "block4");
        assert_eq!(written["route"]["front"], "Sense");
        assert!(written["route"]["controls"].is_object());
    }

    /// The ov02e10 under `light` at 720p: the economy profile, with the
    /// light path's reason; under `balanced`, the full pipeline.
    #[test]
    fn ov02e10_plans_the_economy_profile_under_light_and_the_full_pipeline_under_balanced() {
        let balanced = "processing: treatment balanced, detail smooth, temporal on: the full \
                        pipeline (detail is the light path's); a change of the structure rebuilds \
                        the pass while the stream runs";
        case(
            ("ov02e10", Preset::Light, (1280, 720), "720p"),
            (
                "economy",
                Some(
                    "the light path reads packed lines of 4820 bytes only, not packed lines of \
                     2412 bytes",
                ),
                "processing: treatment light, detail natural, temporal on: the full pipeline as \
                 the economy profile: the light path reads packed lines of 4820 bytes only, not \
                 packed lines of 2412 bytes; a change of the structure rebuilds the pass while \
                 the stream runs",
            ),
        );
        case(
            ("ov02e10", Preset::Balanced, (1280, 720), "720p"),
            ("full", None, balanced),
        );
    }

    /// The hi556, the same two cases (its lines are 3240 bytes).
    #[test]
    fn hi556_plans_the_economy_profile_under_light_and_the_full_pipeline_under_balanced() {
        let balanced = "processing: treatment balanced, detail smooth, temporal on: the full \
                        pipeline (detail is the light path's); a change of the structure rebuilds \
                        the pass while the stream runs";
        case(
            ("hi556", Preset::Light, (1280, 720), "720p"),
            (
                "economy",
                Some(
                    "the light path reads packed lines of 4820 bytes only, not packed lines of \
                     3240 bytes",
                ),
                "processing: treatment light, detail natural, temporal on: the full pipeline as \
                 the economy profile: the light path reads packed lines of 4820 bytes only, not \
                 packed lines of 3240 bytes; a change of the structure rebuilds the pass while \
                 the stream runs",
            ),
        );
        case(
            ("hi556", Preset::Balanced, (1280, 720), "720p"),
            ("full", None, balanced),
        );
    }

    /// Without `--settings`, the shipped file: its `treatment` and the keys
    /// the daemon reads.
    #[test]
    fn the_shipped_settings_plan_the_default_path() {
        let dir = fresh("shipped");
        let out = dir.join("out");
        let args = strings(&[
            "--daemon-path",
            "--plan-only",
            "--size",
            "720p",
            "--data-dir",
            DATA,
            "--out",
            out.to_str().unwrap(),
        ]);
        assert!(command(args.into_iter()).unwrap());
        let text = std::fs::read_to_string(out.join(REPORT_NAME)).unwrap();
        let written: serde_json::Value = serde_json::from_str(&text).unwrap();
        // The shipped file's treatment is the default's: the full pipeline.
        let shipped = CameraSettings::default();
        let (choice, _, _) = from_the_route(RENDERED_SENSOR, shipped.treatment, (1280, 720));
        assert_eq!(written["route"]["choice"], choice);
        let line = written["route"]["processing"].as_str().unwrap();
        assert!(line.starts_with("processing: treatment balanced"), "{line}");
        assert_eq!(written["plan_only"], true);
    }

    /// The error of a command line `parse` refuses.
    fn refused(args: &[&str]) -> String {
        match parse(strings(args).into_iter()) {
            Ok(_) => panic!("{args:?} was not refused"),
            Err(e) => e.to_string(),
        }
    }

    #[test]
    fn the_options_that_contradict_the_daemon_are_refused() {
        // A render under the daemon's path, with `extra` options on top.
        fn with<'a>(extra: &[&'a str]) -> Vec<&'a str> {
            let mut args = vec![
                "--daemon-path",
                "--synthetic",
                "1",
                "--size",
                "720p",
                "--out",
                "o",
            ];
            args.extend_from_slice(extra);
            args
        }
        let kernel = hyprnux_camera_stack_floor::abi::variants()[0].name();
        let treatment = refused(&with(&["--treatment", "light"]));
        assert!(
            treatment.contains("--treatment") && treatment.contains("settings file"),
            "{treatment}"
        );
        let pattern = refused(&with(&["--pattern", "on"]));
        assert!(
            pattern.contains("--pattern") && pattern.contains("settings file"),
            "{pattern}"
        );
        for (option, value) in [
            ("--detail", "smooth"),
            ("--temporal", "on"),
            ("--variants", kernel.as_str()),
            ("--noise", "1,1"),
            ("--brightness", "0.5"),
            ("--lift", "off"),
            ("--ccm", "1,0,0,0,1,0,0,0,1"),
        ] {
            let error = refused(&with(&[option, value]));
            assert!(error.contains(option), "{error}");
        }
        // `--daemon-look` takes no value.
        let error = refused(&with(&["--daemon-look"]));
        assert!(error.contains("--daemon-look"), "{error}");
    }

    #[test]
    fn a_sensor_is_planned_only_with_plan_only() {
        let error = refused(&[
            "--daemon-path",
            "--sensor",
            "hi556",
            "--synthetic",
            "1",
            "--size",
            "720p",
            "--out",
            "o",
        ]);
        assert!(
            error.contains("--sensor") && error.contains("--plan-only"),
            "{error}"
        );
        let error = refused(&[
            "--sensor",
            "hi556",
            "--synthetic",
            "1",
            "--size",
            "720p",
            "--out",
            "o",
        ]);
        assert!(error.contains("--sensor"), "{error}");
    }

    #[test]
    fn plan_only_needs_the_daemon_path_and_reads_no_image() {
        let error = refused(&["--plan-only", "--size", "720p", "--out", "o"]);
        assert!(
            error.contains("--plan-only") && error.contains("--daemon-path"),
            "{error}"
        );
        let error = refused(&[
            "--daemon-path",
            "--plan-only",
            "--synthetic",
            "1",
            "--size",
            "720p",
            "--out",
            "o",
        ]);
        assert!(
            error.contains("--synthetic") && error.contains("--plan-only"),
            "{error}"
        );
    }

    #[test]
    fn an_unknown_sensor_names_the_known_ones() {
        let error = sensor_file("ov0000").unwrap_err().to_string();
        assert!(
            error.contains("ov0000") && error.contains("hi556"),
            "{error}"
        );
        for name in SENSORS {
            sensor_file(name).unwrap();
        }
    }
}
