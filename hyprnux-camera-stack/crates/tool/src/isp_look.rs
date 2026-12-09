//! `isp-render`'s look options (design §1.6): brightness, the
//! look keys and the mid-tone lift, for both paths.
//!
//! - **Brightness** `b` (EV): a gain of 2^b before the tone, in the
//!   frame's digital gain (what the daemon does under a locked or manual
//!   exposure; with automatic exposure the daemon moves the exposure
//!   instead, which an offline render cannot).
//! - **Contrast, gamma, saturation**: [`Look`]. Contrast and gamma go in
//!   the tone table ([`ToneCurve::of_look`], the builder the daemon uses),
//!   saturation in the CCM ([`Look::saturate`]).
//! - **The lift**: `off` (none), a gain of 1 to [`MAX_LIFT`], or `auto`:
//!   the frame's own statistics (the CPU S1-S4 of the last frame, as the
//!   GPU writes them) metered and split by the exposure loop's own
//!   function ([`hyprnux_camera_stack_aaa::ae::split`]), the frame taken
//!   as already exposed (its exposure is the unit), at brightness 0. The
//!   lift brings mid-grey back to mid-grey whatever the brightness; its
//!   shoulder is the look's (`Shoulder::DEFAULT` unless `--shoulder`).
//! - **The daemon's look** ([`LookOptions::daemon`]): the settings as the
//!   daemon applies them when the highlights hold the exposure, on a frame
//!   already exposed: the brightness, up to [`MAX_LIFT`], in the lift, the
//!   rest in the gain; contrast, gamma and saturation from the settings;
//!   the default shoulder.

use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _, Result};
use hyprnux_camera_stack_aaa::ae::{split, stats_white, target, Split, MID_GREY};
use hyprnux_camera_stack_aaa::colour::{Colour, ColourTuning, MatrixStrength};
use hyprnux_camera_stack_aaa::meter::{Metering, Reading};
use hyprnux_camera_stack_isp::cpu::{run_sensor_domain, SensorInput};
use hyprnux_camera_stack_isp::tone::MAX_LIFT;
use hyprnux_camera_stack_isp::{
    Counter, DefectMap, DefectThresholds, FrameParams, GainGrid, HistogramBins, Lift, Look,
    NoiseModel, Plan, RawLayout, SensorConfig, StatsSlot,
};
use hyprnux_camera_stack_sensor::config::preset::{self, PresetName};
use hyprnux_camera_stack_sensor::config::{self, Key, Layer, Note, Source as ConfigSource};
use hyprnux_camera_stack_sensor::settings::CameraSettings;
use hyprnux_camera_stack_sensor::stats::{FrameStats, Zone};
use hyprnux_camera_stack_sensor::tuning::{self, Levels};
use hyprnux_camera_stack_sensor::units::Rect;
use hyprnux_camera_stack_sensor::SensorDescription;
use serde::Serialize;

/// The shipped OV08X40 file: the sensor's white, as the exposure loop
/// reads it.
const SENSOR_FILE: &[u8] = include_bytes!("../../../data/sensors/ov08x40.yaml");

/// The most brightness, EV either way (the settings' `ev_comp` range).
pub const MAX_BRIGHTNESS_EV: f64 = 2.0;

/// How the render takes the mid-tone lift.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LiftChoice {
    /// No lift.
    Off,
    /// From the last frame's statistics.
    Auto,
    /// This gain (1 to [`MAX_LIFT`]).
    Gain(f64),
}

impl LiftChoice {
    pub fn parse(text: &str) -> Result<LiftChoice> {
        match text {
            "off" => Ok(LiftChoice::Off),
            "auto" => Ok(LiftChoice::Auto),
            other => {
                let gain: f64 = other.parse().with_context(|| {
                    format!("--lift {other}: auto, off or a gain of 1 to {MAX_LIFT}")
                })?;
                Lift::new(gain).with_context(|| format!("--lift {other}"))?;
                Ok(LiftChoice::Gain(gain))
            }
        }
    }
}

/// The look a render runs with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LookOptions {
    /// EV, −2 to 2.
    pub brightness: f64,
    pub look: Look,
    pub lift: LiftChoice,
}

impl LookOptions {
    /// Neutral, no lift: the plain picture.
    pub const NEUTRAL: LookOptions = LookOptions {
        brightness: 0.0,
        look: Look::NEUTRAL,
        lift: LiftChoice::Off,
    };

    /// The daemon's look with `settings`, on a frame already exposed: the
    /// brightness, up to [`MAX_LIFT`], in the lift (what the exposure loop
    /// asks when the highlights hold the exposure), the rest in the gain;
    /// contrast, gamma and saturation from `settings`; the default
    /// shoulder. With the shipped settings: a lift of 2^0.75, the owner's
    /// pick.
    pub fn daemon(settings: &CameraSettings) -> Result<LookOptions> {
        let b = settings.ev_comp.get();
        let lift_ev = b.clamp(0.0, MAX_LIFT.log2());
        let look = Look::new(
            settings.contrast.get(),
            settings.gamma.get(),
            settings.saturation.get(),
        )?;
        Ok(LookOptions {
            brightness: b - lift_ev,
            look,
            lift: LiftChoice::Gain(lift_ev.exp2()),
        })
    }

    /// Brightness from its option text.
    pub fn brightness_of(text: &str) -> Result<f64> {
        let b: f64 = text.parse().context("--brightness")?;
        ensure!(
            b.is_finite() && (-MAX_BRIGHTNESS_EV..=MAX_BRIGHTNESS_EV).contains(&b),
            "--brightness {b}: -2 to 2 EV"
        );
        Ok(b)
    }

    /// The share of white the exposure target asks at this brightness,
    /// `0.18 · 2^b`.
    pub fn lift_mid(&self) -> f64 {
        MID_GREY * self.brightness.exp2()
    }

    /// The frame's colour with the look in: the digital gain × 2^b, the
    /// CCM with the saturation folded in.
    pub fn frame_params(&self, frame: FrameParams) -> FrameParams {
        if self.brightness == 0.0 && self.look.saturation() == 1.0 {
            return frame;
        }
        FrameParams {
            digital_gain: (f64::from(frame.digital_gain) * self.brightness.exp2()) as f32,
            ccm: self.look.saturate(frame.ccm),
            ..frame
        }
    }
}

/// What the render's tone was built from, for `render.json`.
#[derive(Debug, Clone, Serialize)]
pub struct ToneFacts {
    pub lift_option: LiftChoice,
    /// The lift applied (on its 1/64 EV grid), and in EV.
    pub lift_gain: f64,
    pub lift_ev: f64,
    /// The share of white the exposure target asks at this brightness
    /// ([`LookOptions::lift_mid`]); the lift itself keeps mid-grey.
    pub lift_mid: f64,
    /// `auto`: the exposure loop's split of the last frame.
    pub auto: Option<AutoFacts>,
    pub brightness_ev: f64,
    pub contrast: f64,
    pub gamma: f64,
    pub saturation: f64,
    /// The lift's shoulder (`--shoulder`).
    pub shoulder: hyprnux_camera_stack_isp::Shoulder,
}

/// The exposure loop's reading and split of a frame (`--lift auto`).
#[derive(Debug, Clone, Copy, Serialize)]
pub struct AutoFacts {
    /// The metered mid-tones, the highlights' p99 (DN above black) and the
    /// clipped share.
    pub mean_dn: f64,
    pub p99_dn: f64,
    pub clipped: f64,
    /// The sensor's white, DN above black.
    pub white_dn: f64,
    /// The exposure the mid-tones want and the one asked for, as factors
    /// of the frame's (1: this frame); `mid / wanted` is the guard.
    pub mid: f64,
    pub wanted: f64,
    pub guard_ev: f64,
    /// The loop's lift for this frame.
    pub lift: f64,
}

impl ToneFacts {
    pub fn new(options: &LookOptions, lift: Lift, auto: Option<AutoFacts>) -> ToneFacts {
        ToneFacts {
            lift_option: options.lift,
            lift_gain: lift.gain(),
            lift_ev: lift.ev(),
            lift_mid: options.lift_mid(),
            auto,
            brightness_ev: options.brightness,
            contrast: options.look.contrast(),
            gamma: options.look.gamma(),
            saturation: options.look.saturation(),
            shoulder: options.look.shoulder(),
        }
    }
}

/// The frame's statistics as the CPU S1-S4 writes them (the GPU's are
/// equal word for word, the P-gates' S4 proof), in the loops' form.
pub struct StatsInput<'a> {
    pub layout: &'a RawLayout,
    pub plan: &'a Plan,
    pub frame: &'a [u8],
    pub map: &'a DefectMap,
    pub params: &'a FrameParams,
    /// The sensor gain the noise model is taken at.
    pub gain: f32,
}

/// The slot of `input` as [`FrameStats`] (the daemon's copy, from the
/// decoded slot).
pub fn frame_stats(input: &StatsInput) -> Result<FrameStats> {
    let noise = NoiseModel::ov08x40().for_gain(input.gain);
    let thresholds = DefectThresholds::new(
        &noise,
        DefectThresholds::DEFAULT_K,
        DefectThresholds::DEFAULT_T0_DN,
    )?;
    let grid = GainGrid::identity(1, input.layout.width(), input.layout.height())?;
    let threads = std::thread::available_parallelism().context("counting CPUs")?;
    let sensor = run_sensor_domain(
        &SensorInput {
            layout: input.layout,
            frame: input.frame,
            plan: input.plan,
            grid: &grid,
            thresholds: &thresholds,
            bins: &HistogramBins::default(),
            static_map: Some(input.map),
            config: &SensorConfig::default(),
            frame_params: input.params,
            slot_bands: 1,
        },
        threads,
    )?;
    let slot = sensor.stats.context("the frame has no statistics")?;
    to_frame_stats(&slot)
}

pub(crate) fn to_frame_stats(slot: &StatsSlot) -> Result<FrameStats> {
    let d = slot.decode();
    ensure!(
        !(d.corrupt || d.skipped || d.empty),
        "the frame's statistics are not usable (corrupt, skipped or empty)"
    );
    let w = d.window;
    let window = Rect::new(w.x, w.y, w.width, w.height)
        .map_err(|e| anyhow::anyhow!("the statistics window {w:?}: {e}"))?;
    let mut stats = FrameStats::new(window, d.shape.zones_x, d.shape.zones_y)?;
    ensure!(
        d.zones.len() <= stats.zones.len(),
        "{} zones",
        d.zones.len()
    );
    for (to, z) in stats.zones.iter_mut().zip(&d.zones) {
        *to = Zone {
            sums: z.sums,
            valid: z.valid,
            clipped: z.clipped,
            max: z.max,
        };
    }
    for (to, &n) in stats.histogram.iter_mut().zip(&d.histogram) {
        *to = n;
    }
    for (to, &r) in stats.rows.iter_mut().zip(&d.rows) {
        *to = r;
    }
    let counter = |c: Counter| {
        d.counters
            .iter()
            .find(|(k, _)| *k == c)
            .map_or(0, |&(_, v)| v)
    };
    stats.quads = counter(Counter::Quads);
    stats.valid_quads = counter(Counter::ValidQuads);
    stats.clipped = [
        counter(Counter::ClippedR),
        counter(Counter::ClippedGr),
        counter(Counter::ClippedGb),
        counter(Counter::ClippedB),
    ];
    Ok(stats)
}

/// The sensor's white as the exposure loop takes it, DN above black.
pub fn sensor_white() -> Result<f64> {
    let sensor = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), SENSOR_FILE)
        .map_err(|e| anyhow::anyhow!("the shipped sensor file: {e}"))?;
    Ok(stats_white(&sensor))
}

/// The exposure loop's split of `stats`, the frame's exposure the unit,
/// at brightness 0.
pub fn auto_split(stats: &FrameStats) -> Result<AutoFacts> {
    let Some(reading) = Metering::new(None).read(stats) else {
        bail!("the statistics have no valid zone to meter");
    };
    let white = sensor_white()?;
    let Reading { mean, p99, clipped } = reading;
    let Split { mid, wanted, lift } = split(1.0, target(white, 0.0), white, &reading);
    Ok(AutoFacts {
        mean_dn: mean,
        p99_dn: p99,
        clipped,
        white_dn: white,
        mid,
        wanted,
        guard_ev: (mid / wanted).log2(),
        lift,
    })
}

/// The lift of `options` (`auto` from `auto`'s split).
pub fn lift_of(options: &LookOptions, auto: Option<&AutoFacts>) -> Result<Lift> {
    let gain = match options.lift {
        LiftChoice::Off => return Ok(Lift::NONE),
        LiftChoice::Gain(g) => g,
        LiftChoice::Auto => auto.context("--lift auto without the frame's split")?.lift,
    };
    Ok(Lift::new(gain)?)
}

/// The shipped OV08X40 colour data (the general level of the sensor's
/// `.toml`): the matrices `matrix` takes to the picture.
const SENSOR_COLOUR: &[u8] = include_bytes!("../../../data/sensors/ov08x40.toml");

/// The keys of the resolved settings that a render takes to the picture:
/// the look, and the colour matrices.
const APPLIED_KEYS: [Key; 5] = [
    Key::Brightness,
    Key::Contrast,
    Key::Gamma,
    Key::Saturation,
    Key::Matrix,
];

/// The keys a render with `--daemon-path` takes: the look and the matrices
/// above, and the keys that choose the daemon's path and its stages (the
/// route crate reads them as the daemon does).
const DAEMON_KEYS: [Key; 14] = [
    Key::Brightness,
    Key::Contrast,
    Key::Gamma,
    Key::Saturation,
    Key::Matrix,
    Key::Treatment,
    Key::Detail,
    Key::Temporal,
    Key::TemporalStrength,
    Key::Denoise,
    Key::Sharpness,
    Key::Vibrance,
    Key::Reduction,
    Key::SitePattern,
];

/// Where `--preset` and `--settings` take the settings from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SettingsPick {
    /// A preset by name, picked at the user's level over the shipped file;
    /// found in the data folder's `presets/`.
    Preset(String),
    /// A settings file read as the user's level over the shipped file (its
    /// own `preset` line picks a preset, from the data folder's `presets/`
    /// or its own folder's).
    File(PathBuf),
}

/// What the render keeps of the resolved settings, for `render.json` and
/// the plates' index.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SettingsFacts {
    /// The data folder the shipped file and presets were read from.
    pub data_dir: String,
    /// `preset NAME` or `file PATH`.
    pub pick: String,
    /// The preset that took part in the merge, if any.
    pub preset: Option<String>,
    /// Every key as `key = value (level)`, in the daemon's order.
    pub resolved: Vec<String>,
    /// The keys the render takes to the picture.
    pub applied: Vec<&'static str>,
    /// The keys whose value the pick changes from the shipped file's that
    /// the render does not take (it has no such stage or loop).
    pub not_applied: Vec<&'static str>,
    /// The strength of the sensor's colour matrices.
    pub matrix: f64,
}

/// The settings a pick resolves to, as the camera's reader merges them.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub options: LookOptions,
    /// The merged settings, as the daemon's structure and its frame
    /// controls read them (`--daemon-path`).
    pub settings: CameraSettings,
    /// The colour tuning the matrices come from (taken at the frame's gain,
    /// as the daemon does).
    pub tuning: ColourTuning,
    pub facts: SettingsFacts,
}

impl Resolved {
    /// The colour matrix at total gain `gain` (× unity), or `None` when the
    /// settings apply no matrix.
    pub fn ccm(&self, gain: f64) -> Option<[[f64; 4]; 3]> {
        if self.tuning.strength.get() == 0.0 {
            return None;
        }
        let mut colour = Colour::new();
        colour.update(&self.tuning, None, gain);
        Some(colour.ccm().map(|row| [row[0], row[1], row[2], 0.0]))
    }
}

/// The `presets/` folder next to the settings file `path`, at the user's
/// level. A bare file name (`config.toml`) has the folder of the current
/// directory, as `./config.toml` does: its parent is the empty path, and
/// the empty path joined to `presets` is `presets`.
fn settings_shelf(path: &Path) -> Option<(ConfigSource, PathBuf)> {
    let dir = path.parent()?;
    Some((ConfigSource::User, dir.join(preset::DIR_NAME)))
}

/// Says what the reader noted of one file. The reader tells a typo (an
/// unknown key, a value that is not good, ...: a warning) from a key only
/// the other camera stack reads. A warning fails the render, which would
/// otherwise come out with the default for the key and exit 0; the other
/// notes are only printed.
fn judge_notes(layer: &Layer) -> Result<()> {
    let warnings: Vec<String> = layer.warnings().map(ToString::to_string).collect();
    ensure!(warnings.is_empty(), "settings: {}", warnings.join("\n  "));
    for note in &layer.notes {
        eprintln!("isp-render: settings: {note}");
    }
    Ok(())
}

/// Resolves `pick` over the shipped file of `data_dir`, with the camera's
/// own readers: [`config::read_file`] for each level, [`preset::wanted`]
/// and [`preset::layer`] for the preset, then [`config::merge`]. A file
/// ignored whole, a warning of the reader in any file (a typo, a value
/// that is not good), or a preset that is missing or does not apply, is an
/// error here (the daemon only logs it and carries on).
pub fn resolve(data_dir: &Path, pick: &SettingsPick) -> Result<Resolved> {
    resolve_keys(data_dir, Some(pick), &APPLIED_KEYS)
}

/// [`resolve`] for `--daemon-path`: the keys the daemon's path and stages
/// read are taken too ([`DAEMON_KEYS`]), so `settings.not_applied` no longer
/// names them. With no `pick`, the shipped file alone, as the daemon runs
/// with no user file.
pub fn resolve_daemon(data_dir: &Path, pick: Option<&SettingsPick>) -> Result<Resolved> {
    resolve_keys(data_dir, pick, &DAEMON_KEYS)
}

/// [`resolve`], with `applied` the keys the render takes.
fn resolve_keys(data_dir: &Path, pick: Option<&SettingsPick>, applied: &[Key]) -> Result<Resolved> {
    let shipped = data_dir.join(config::FILE_NAME);
    ensure!(
        shipped.is_file(),
        "--data-dir {}: no {} there",
        data_dir.display(),
        config::FILE_NAME
    );
    let mut layers = vec![config::read_file(ConfigSource::Shipped, &shipped)];
    let mut folders = vec![(ConfigSource::Shipped, data_dir.join(preset::DIR_NAME))];
    let (user, label) = match pick {
        None => (
            config::read_layer(ConfigSource::User, Path::new(config::FILE_NAME), b""),
            "the shipped file".to_owned(),
        ),
        Some(SettingsPick::Preset(name)) => {
            ensure!(
                PresetName::new(name).is_some(),
                "--preset {name}: not a preset name"
            );
            let line = format!("preset = \"{name}\"\n");
            let layer = config::read_layer(
                ConfigSource::User,
                Path::new(config::FILE_NAME),
                line.as_bytes(),
            );
            (layer, format!("preset {name}"))
        }
        Some(SettingsPick::File(path)) => {
            ensure!(path.is_file(), "--settings {}: not a file", path.display());
            folders.extend(settings_shelf(path));
            (
                config::read_file(ConfigSource::User, path),
                format!("file {}", path.display()),
            )
        }
    };
    layers.push(user);
    for layer in &layers {
        ensure!(
            !layer.ignored_whole(),
            "{}: ignored whole by the camera's reader",
            layer.path.display()
        );
        judge_notes(layer)?;
    }
    let sensor = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), SENSOR_FILE)
        .map_err(|e| anyhow::anyhow!("the shipped sensor file: {e}"))?;
    let shelves = preset::Shelves { folders };
    let found = preset::wanted(&layers).and_then(|wanted| shelves.read(wanted.name));
    if let Some(layer) = preset::layer(&layers, found.as_ref(), Some(sensor.name().as_str())) {
        let missing = layer.notes.iter().find_map(|note| match note {
            Note::PresetMissing { name, .. } => Some(name),
            _ => None,
        });
        if let Some(name) = missing {
            let looked: Vec<String> = shelves
                .folders
                .iter()
                .map(|(_, dir)| dir.display().to_string())
                .collect();
            let more: Vec<String> = layer
                .warnings()
                .filter(|note| !matches!(note, Note::PresetMissing { .. }))
                .map(|note| format!("\n  {note}"))
                .collect();
            bail!(
                "preset {name:?} has no good file in {}{}",
                looked.join(", "),
                more.concat()
            );
        }
        judge_notes(&layer)?;
        layers.push(layer);
    }
    let effective = config::merge(&layers);
    let shipped_only = config::merge(&layers[..1]);
    let strength = MatrixStrength::new(effective.matrix().get())?;
    let general = tuning::read_layer(Path::new("ov08x40.toml"), SENSOR_COLOUR);
    let (data, notes) = Levels {
        general: Some(&general),
        ..Levels::default()
    }
    .colour(sensor.name());
    ensure!(notes.is_empty(), "the shipped colour data: {notes:?}");
    let resolved = Key::ALL
        .into_iter()
        .map(|key| {
            let level = if effective.from_preset(key) {
                format!("{}, preset", effective.source(key).name())
            } else {
                effective.source(key).name().to_owned()
            };
            format!("{} = {} ({level})", key.name(), effective.value(key))
        })
        .collect();
    let not_applied = Key::ALL
        .into_iter()
        .filter(|key| *key != Key::Preset && !applied.contains(key))
        .filter(|key| effective.value(*key) != shipped_only.value(*key))
        .map(Key::name)
        .collect();
    Ok(Resolved {
        options: LookOptions::daemon(&effective.settings)?,
        settings: effective.settings,
        tuning: ColourTuning::new(data, strength),
        facts: SettingsFacts {
            data_dir: data_dir.display().to_string(),
            pick: label,
            preset: effective.preset().map(|name| name.to_string()),
            resolved,
            applied: applied.iter().copied().map(Key::name).collect(),
            not_applied,
            matrix: strength.get(),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_sensor::settings::EvComp;

    const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

    #[test]
    fn a_preset_resolves_through_the_cameras_reader() {
        let plain = resolve(
            Path::new(DATA),
            &SettingsPick::File(PathBuf::from(DATA).join(config::FILE_NAME)),
        )
        .unwrap();
        assert_eq!(
            plain.options,
            LookOptions::daemon(&CameraSettings::default()).unwrap()
        );
        assert!(plain.ccm(1.0).is_none());
        assert_eq!(plain.facts.preset, None);
        assert!(plain.facts.not_applied.is_empty());
        let vivid = resolve(Path::new(DATA), &SettingsPick::Preset("vivid".into())).unwrap();
        assert_eq!(vivid.facts.preset.as_deref(), Some("vivid"));
        assert_eq!(vivid.options.look.saturation(), 1.3);
        assert_eq!(vivid.facts.matrix, 1.0);
        let ccm = vivid.ccm(1.0).unwrap();
        assert_ne!(ccm[0], [1.0, 0.0, 0.0, 0.0]);
        assert!(vivid
            .facts
            .resolved
            .iter()
            .any(|line| line.starts_with("saturation = 1.3 (") && line.contains("preset")));
        // `relief` sets keys the render has no stage for: they are named.
        let relief = resolve(Path::new(DATA), &SettingsPick::Preset("relief".into())).unwrap();
        assert!(relief.facts.not_applied.contains(&"sharpness"));
    }

    #[test]
    fn a_settings_file_has_the_presets_folder_next_to_it() {
        let user = |dir: &str| Some((ConfigSource::User, PathBuf::from(dir)));
        // A bare name has no parent in the path: its folder is `presets`
        // of the current directory, as with `./config.toml`.
        assert_eq!(settings_shelf(Path::new("config.toml")), user("presets"));
        assert_eq!(
            settings_shelf(Path::new("./config.toml")),
            user("./presets")
        );
        assert_eq!(
            settings_shelf(Path::new("/home/a/camera/config.toml")),
            user("/home/a/camera/presets")
        );
    }

    #[test]
    fn a_missing_preset_or_folder_is_an_error() {
        let missing = resolve(
            Path::new(DATA),
            &SettingsPick::Preset("nothing-here".into()),
        );
        assert!(missing.is_err());
        let folder = resolve(
            Path::new("no-such-folder"),
            &SettingsPick::Preset("vivid".into()),
        );
        assert!(folder.is_err());
        let bad = resolve(Path::new(DATA), &SettingsPick::Preset("Not A Name".into()));
        assert!(bad.is_err());
    }

    /// A fresh folder with a `presets/` folder in it (the run's own folder
    /// when it names one, never /tmp).
    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("look-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(dir.join(preset::DIR_NAME)).unwrap();
        dir
    }

    fn write(path: PathBuf, text: &str) -> PathBuf {
        std::fs::write(&path, text).unwrap();
        path
    }

    fn error_of(dir: &Path, pick: SettingsPick) -> String {
        resolve(dir, &pick).unwrap_err().to_string()
    }

    #[test]
    fn an_unknown_preset_names_the_folders_it_searched() {
        let data = Path::new(DATA);
        let error = error_of(data, SettingsPick::Preset("nothing-here".into()));
        assert!(error.contains(&format!("{DATA}/presets")), "{error}");
        assert!(!error.contains("config.toml:1"), "{error}");
        assert!(!error.contains("apply without it"), "{error}");
        // A settings file's own folder is named too.
        let dir = fresh("unknown");
        let file = write(dir.join("config.toml"), "preset = \"mine\"\n");
        let error = error_of(data, SettingsPick::File(file));
        assert!(error.contains(&format!("{DATA}/presets")), "{error}");
        assert!(
            error.contains(&format!("{}/presets", dir.display())),
            "{error}"
        );
        assert!(!error.contains("apply without it"), "{error}");
    }

    #[test]
    fn a_typo_in_a_settings_or_a_preset_file_is_refused() {
        let data = Path::new(DATA);
        let dir = fresh("typo");
        let config = dir.join("config.toml");
        let settings = |text: &str| SettingsPick::File(write(config.clone(), text));
        // A typo in the settings file, and a value that is not good.
        assert!(error_of(data, settings("contrst = 1.3\n")).contains("contrst"));
        assert!(error_of(data, settings("contrast = \"high\"\n")).contains("contrast"));
        // A key of the other stack is not a typo: it renders.
        assert!(resolve(data, &settings("look = \"x\"\n")).is_ok());
        // The same rule for a preset file found next to the settings file.
        let mine = dir.join(preset::DIR_NAME).join("mine.toml");
        write(mine.clone(), "contrst = 1.3\n");
        let error = error_of(data, settings("preset = \"mine\"\n"));
        assert!(
            error.contains("contrst") && error.contains("mine.toml"),
            "{error}"
        );
        write(mine, "look = \"x\"\ncontrast = 1.2\n");
        let good = resolve(data, &settings("preset = \"mine\"\n")).unwrap();
        assert_eq!(good.facts.preset.as_deref(), Some("mine"));
        assert!(good
            .facts
            .resolved
            .iter()
            .any(|line| line.starts_with("contrast = 1.2 (")));
    }

    #[test]
    fn the_options_parse_and_refuse() {
        assert_eq!(LiftChoice::parse("off").ok(), Some(LiftChoice::Off));
        assert_eq!(LiftChoice::parse("auto").ok(), Some(LiftChoice::Auto));
        assert_eq!(LiftChoice::parse("1.5").ok(), Some(LiftChoice::Gain(1.5)));
        assert_eq!(LiftChoice::parse("8").ok(), Some(LiftChoice::Gain(8.0)));
        for bad in ["0.5", "8.5", "x", "nan"] {
            assert!(LiftChoice::parse(bad).is_err(), "{bad}");
        }
        assert_eq!(LookOptions::brightness_of("-1").ok(), Some(-1.0));
        assert!(LookOptions::brightness_of("2.5").is_err());
        let white = sensor_white().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(white, 959.0);
    }

    #[test]
    fn the_neutral_look_leaves_the_frame() {
        let frame = FrameParams::default();
        assert_eq!(LookOptions::NEUTRAL.frame_params(frame), frame);
        let brighter = LookOptions {
            brightness: 1.0,
            ..LookOptions::NEUTRAL
        };
        assert_eq!(brighter.frame_params(frame).digital_gain, 2.0);
        assert!((brighter.lift_mid() - 0.36).abs() < 1e-12);
        assert_eq!(lift_of(&LookOptions::NEUTRAL, None).ok(), Some(Lift::NONE));
    }

    #[test]
    fn the_daemon_look_is_the_owners_pick() {
        let shipped = LookOptions::daemon(&CameraSettings::default()).unwrap();
        assert_eq!(shipped.brightness, 0.0);
        assert_eq!(shipped.look, Look::NEUTRAL);
        assert_eq!(shipped.lift, LiftChoice::Gain(0.75f64.exp2()));
        let lift = lift_of(&shipped, None).unwrap();
        assert_eq!(Some(lift), Lift::new(1.681793).ok());
        // The frame is left as it is: the brightness is all in the lift.
        let frame = FrameParams::default();
        assert_eq!(shipped.frame_params(frame), frame);
        // Brightness 0: no lift. Below 0: a gain, no lift.
        let at = |ev| CameraSettings {
            ev_comp: EvComp::new(ev).unwrap(),
            ..CameraSettings::default()
        };
        let plain = LookOptions::daemon(&at(0.0)).unwrap();
        assert_eq!(lift_of(&plain, None).ok(), Some(Lift::NONE));
        assert_eq!(plain.frame_params(frame), frame);
        let darker = LookOptions::daemon(&at(-1.0)).unwrap();
        assert_eq!(lift_of(&darker, None).ok(), Some(Lift::NONE));
        assert_eq!(darker.frame_params(frame).digital_gain, 0.5);
    }
}
