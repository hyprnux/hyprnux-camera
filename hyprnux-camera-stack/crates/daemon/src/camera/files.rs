//! The tuning files (SPEC 2.8, PARITY B, C and G.2): the settings with
//! their preset, and the calibration, read at each stream start and again
//! while the stream runs when one of their folders changes (PARITY C).
//!
//! - Settings (TREATMENT.md 4.3 to 4.6): `config.toml` in `<data>` (the
//!   shipped level) and in `<config>` (the machine level), plus the user's
//!   good keys the relay sends ([`Relayed`]), merged key by key by the
//!   sensor crate's reader ([`config`]). The preset they pick comes from
//!   `presets/` in `<config>`, else in `<data>`, or is the user's own the
//!   relay sends; it ranks under the file that picks it
//!   ([`preset::layer`]). A mistake never stops the camera: each note is
//!   one journal line, and a file that is not TOML keeps its last good
//!   content ([`Settings`]). `settings.yaml` is no longer read. Between the
//!   shipped and the machine levels sits the sensor level:
//!   `<data>/sensor-defaults/<sensor>.toml` for the sensor served, read
//!   with the shipped level (no watch of its own) and the same notes. A
//!   sensor with no such file that the stack has not been measured on reads
//!   `<data>/sensor-defaults/unmeasured.toml` there instead (the compiled-in
//!   copy when there is no data folder), and the journal says so once
//!   ([`config::sensor_level_path`]).
//! - Calibration: `<sensor>.<module>.calib.yaml` in `<config>/calibration/`,
//!   else in `<data>/calibration/` (the override directory replaces the
//!   package's whole); none, or more than one for the sensor in the
//!   directory taken, gives the neutral tuning. A wrong file is refused
//!   whole with one journal line (the field's path and line) and the
//!   neutral value is used.
//! - Live reload (PARITY C.2, C.3): the folders of [`watched_folders`] are
//!   watched by inotify; a change reads again the `config.toml` levels
//!   touched ([`Reread`]), the presets, the sensor files and the
//!   calibration, and [`InForce::changes`] sorts what differs by class.
//!   Nothing differs (a comment edited): nothing is applied.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_aaa::colour::{ColourTuning, MatrixStrength};
use hyprnux_camera_stack_proto::StreamOptions;
use hyprnux_camera_stack_sensor::calib::Calibration;
use hyprnux_camera_stack_sensor::config::{
    self, preset, Class, Effective, Key, Layer, NoEffect, Preset, Source, Value,
};
use hyprnux_camera_stack_sensor::description::{Mode, SensorDescription};
use hyprnux_camera_stack_sensor::settings::CameraSettings;
use hyprnux_camera_stack_sensor::tuning;

/// What a stream starts with, and where it came from (for the log).
pub struct TuningFiles {
    pub settings: CameraSettings,
    pub calibration: Option<Calibration>,
    /// Files refused or ignored whole at this start.
    pub refused: u32,
    /// Every key in effect, with its level: what a reload compares.
    pub effective: Effective,
}

/// What the relay's options stand for in the notes.
const RELAY_OPTIONS: &str = "the relay's options";

/// The kinds of file a watched folder change counts for.
pub const WATCHED_KINDS: &[&str] = &["toml", "yaml"];

/// What the relay sent with the stream, or later in SetOptions (protocol
/// 1.1): the user's good keys, the user's preset when the levels pick one
/// of the user's own, and the user's `sensors/<sensor>.toml` text.
#[derive(Debug, Clone)]
pub struct Relayed {
    pub keys: Layer,
    pub preset: Option<Preset>,
    pub sensor: Option<String>,
}

/// The user's level as the relay sent it. The relay sends good keys only,
/// so a note here is a relay bug: logged as such, and the stream opens all
/// the same.
pub fn from_relay(options: &StreamOptions) -> Relayed {
    let keys = config::read_layer(
        Source::User,
        Path::new(RELAY_OPTIONS),
        options.as_str().as_bytes(),
    );
    relay_notes(&keys);
    let preset = options.preset().map(|sent| {
        // Its name gives the path, so that the preset's own name check
        // holds: `<name>.toml`, as in the user's folder.
        let path = PathBuf::from(format!("{}.{}", sent.name(), preset::EXTENSION));
        let preset = preset::read(Source::User, &path, sent.text().as_bytes());
        relay_notes(&preset.layer);
        preset
    });
    Relayed {
        keys,
        preset,
        sensor: options.sensor().map(|text| text.as_str().to_owned()),
    }
}

fn relay_notes(layer: &Layer) {
    for note in &layer.notes {
        note!("settings: {note} (a relay bug: it sends good keys only)");
    }
}

/// The `config.toml` levels a read takes from their file (PARITY C.2: only
/// the levels touched); the others keep their last read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Reread {
    pub shipped: bool,
    pub machine: bool,
}

impl Reread {
    /// Both, as at a stream start.
    pub const ALL: Reread = Reread {
        shipped: true,
        machine: true,
    };
}

/// What a watched folder holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Holds {
    /// A level's `config.toml`.
    Config(Source),
    Presets,
    Sensors,
    Calibration,
}

/// The folders the daemon watches (PARITY C.1): `<data>` and `<config>`,
/// each with `presets/`, `sensors/` and `calibration/`, and what each one
/// holds.
pub fn watched_folders(data: Option<&Path>, config_dir: &Path) -> Vec<(PathBuf, Holds)> {
    let levels = [(Source::Shipped, data), (Source::Machine, Some(config_dir))];
    let mut folders = Vec::with_capacity(8);
    for (source, dir) in levels {
        let Some(dir) = dir else {
            continue;
        };
        folders.push((dir.to_path_buf(), Holds::Config(source)));
        folders.push((dir.join(preset::DIR_NAME), Holds::Presets));
        folders.push((dir.join(tuning::DIR), Holds::Sensors));
        folders.push((dir.join("calibration"), Holds::Calibration));
    }
    folders
}

/// The daemon's two settings files and the presets read, each with its
/// last good read: a file that is not TOML, or cannot be read, keeps the
/// content it had.
#[derive(Default)]
pub struct Settings {
    shipped: Option<Layer>,
    /// The last read of `<data>/sensor-defaults/<sensor>.toml` for the
    /// sensor last read (the layer's path says which): the generic file's
    /// when the sensor has none and is not measured.
    sensor_defaults: Option<Layer>,
    /// The sensor the journal said the generic defaults are in force for.
    generic_said: Option<String>,
    machine: Option<Layer>,
    /// The last good read of each preset file, by path.
    presets: HashMap<PathBuf, Preset>,
}

impl Settings {
    /// Reads the `reread` levels now (the others as last read), merges them
    /// with the relay's `user` level and the preset they pick; a manual
    /// exposure `sensor` does not allow gives the next level down
    /// ([`config::settle`]). Logs every note, and returns the files ignored
    /// whole.
    pub fn read(
        &mut self,
        (data, config_dir): (Option<&Path>, &Path),
        (sensor, mode): (&SensorDescription, &Mode),
        user: Option<&Relayed>,
        reread: Reread,
    ) -> (Effective, u32) {
        let levels = [(reread.shipped, data), (reread.machine, Some(config_dir))];
        for dir in levels
            .iter()
            .filter(|(read, _)| *read)
            .filter_map(|(_, d)| *d)
        {
            let old = dir.join(config::OLD_FILE_NAME);
            if old.is_file() {
                note!(
                    "{}: settings.yaml is not read; put its keys in {}",
                    old.display(),
                    config::FILE_NAME
                );
            }
        }
        let mut ignored = 0;
        let mut read = |last: &mut Option<Layer>, source: Source, path: PathBuf, again: bool| {
            if !again {
                return last.clone().unwrap_or_else(|| Layer::empty(source, path));
            }
            let layer = config::read_file(source, &path).or_last_good(last.as_ref());
            for note in &layer.notes {
                note!("settings: {note}");
            }
            if layer.ignored_whole() {
                ignored += 1;
            } else {
                *last = Some(layer.clone());
            }
            layer
        };
        let mut layers = Vec::with_capacity(5);
        if let Some(dir) = data {
            layers.push(read(
                &mut self.shipped,
                Source::Shipped,
                dir.join(config::FILE_NAME),
                reread.shipped,
            ));
        }
        // The sensor's defaults sit in the shipped folder, just above the
        // shipped file. They are read again with the shipped level (no
        // watch of their own), and at once for a sensor other than the one
        // last read: the camera served may change between two rereads. A
        // sensor with no file that is not measured reads the generic file.
        let sensor_name = sensor.name().as_str();
        let sensor_path = data.and_then(|dir| config::sensor_level_path(dir, sensor_name));
        match sensor_path {
            Some(path) => {
                if self
                    .sensor_defaults
                    .as_ref()
                    .is_some_and(|last| last.path != path)
                {
                    self.sensor_defaults = None;
                }
                let again = reread.shipped || self.sensor_defaults.is_none();
                layers.push(read(&mut self.sensor_defaults, Source::Sensor, path, again));
            }
            None => {
                self.sensor_defaults = None;
                // No shipped folder: the compiled-in copy of the generic file.
                if data.is_none() {
                    layers.extend(config::built_in_sensor_level(sensor_name));
                }
            }
        }
        self.say_generic(&layers, sensor_name);
        layers.push(read(
            &mut self.machine,
            Source::Machine,
            config_dir.join(config::FILE_NAME),
            reread.machine,
        ));
        layers.extend(user.map(|user| user.keys.clone()));
        let found = self.preset(&layers, (data, config_dir), user);
        if let Some(layer) = preset::layer(&layers, found.as_ref(), Some(sensor.name().as_str())) {
            for note in &layer.notes {
                note!("settings: {note}");
            }
            ignored += u32::from(layer.ignored_whole());
            layers.push(layer);
        }
        let effective = config::settle(&layers, sensor, mode);
        for note in &effective.notes {
            note!("settings: {note}");
        }
        note!("settings: {}", summary(&effective));
        (effective, ignored)
    }

    /// Says once, for `sensor`, that the generic starting values are in
    /// force when the sensor level in `layers` is the generic file's; says
    /// it again after a read where they were not.
    fn say_generic(&mut self, layers: &[Layer], sensor: &str) {
        let generic = layers
            .iter()
            .find(|layer| config::is_unmeasured_level(layer))
            .filter(|layer| !layer.is_empty());
        let Some(layer) = generic else {
            self.generic_said = None;
            return;
        };
        if self.generic_said.as_deref() != Some(sensor) {
            note!(
                "{sensor}: not measured, generic starting values in force ({})",
                keys_of(layer)
            );
            self.generic_said = Some(sensor.to_owned());
        }
    }

    /// The preset `layers` pick, as read: the user's own when the relay
    /// sent that one (the user's folder is the highest), else from the
    /// `presets/` of `<config>`, then of `<data>`, with its last good read.
    fn preset(
        &mut self,
        layers: &[Layer],
        (data, config_dir): (Option<&Path>, &Path),
        user: Option<&Relayed>,
    ) -> Option<Preset> {
        let wanted = preset::wanted(layers)?;
        if let Some(sent) = user
            .and_then(|user| user.preset.as_ref())
            .filter(|sent| sent.name == Some(wanted.name))
        {
            return Some(sent.clone());
        }
        let shelves = preset::Shelves {
            folders: [(Source::Shipped, data), (Source::Machine, Some(config_dir))]
                .into_iter()
                .filter_map(|(source, dir)| Some((source, dir?.join(preset::DIR_NAME))))
                .collect(),
        };
        let (source, path) = shelves.find(wanted.name)?;
        let read = preset::read_file(source, &path).or_last_good(self.presets.get(&path));
        if !read.layer.ignored_whole() {
            self.presets.insert(path, read.clone());
        }
        Some(read)
    }
}

/// The strength of the colour matrices `effective` gives: `matrix`, 0
/// (none) by default. The key's range (0 to 2) is inside the strength's.
pub fn matrix_strength(effective: &Effective) -> MatrixStrength {
    match effective.value(Key::Matrix) {
        Value::Matrix(matrix) => MatrixStrength::new(matrix.get()).unwrap_or(MatrixStrength::NONE),
        _ => MatrixStrength::NONE,
    }
}

/// The keys `layer` sets, each as `key = value`, in the order of
/// [`Key::ALL`]: what a journal line says of a level.
fn keys_of(layer: &Layer) -> String {
    let set: Vec<String> = Key::ALL
        .into_iter()
        .filter_map(|key| Some(format!("{} = {}", key.name(), layer.get(key)?)))
        .collect();
    set.join(", ")
}

/// The keys that are not built in, with their level: one journal line.
fn summary(effective: &Effective) -> String {
    let set: Vec<String> = Key::ALL
        .into_iter()
        .filter(|key| effective.source(*key) != Source::BuiltIn)
        .map(|key| {
            let preset = match effective.preset() {
                Some(name) if effective.from_preset(key) => format!(", preset {name}"),
                _ => String::new(),
            };
            format!(
                "{} = {} ({}{preset})",
                key.name(),
                effective.value(key),
                effective.source(key).name()
            )
        })
        .collect();
    if set.is_empty() {
        "every key built in".into()
    } else {
        format!("{}; the other keys built in", set.join(", "))
    }
}

/// The keys read that no lot applies yet: none. Every key read is applied
/// since lots L6 to L10 (`hue`, `highlights`, `even-light`, `site-pattern`,
/// `digital-gain`, `temperature`, `tint`, `awb-clip`, the frame's controls,
/// `reduction`). A key a setting makes useless is not in this list: it is
/// the sensor crate's rules ([`Key::no_effect`]), which [`not_applied_yet`]
/// goes through; this list stays for a key read before the lot that applies
/// it, and the line names it.
pub const NOT_APPLIED_YET: [Key; 0] = [];

/// The value of a key as the line says it: [`Value`]'s text, without the
/// quotes of a word.
fn plain(value: Value) -> String {
    value.to_string().trim_matches('"').to_owned()
}

/// The line that says what the stream reads but does not apply. For each key in the order of [`Key::ALL`], one part
/// `<key> <value> (<reason>)` when [`Key::no_effect`] gives a reason under
/// these `settings` (`quad_field`: the sensor has a pattern correction
/// field) and the value is not the default's: a `detail` under `balanced`
/// (the light path's, TREATMENT.md step 7); under `light`, a `reduction`
/// or one of `temporal-strength`, `denoise`, `sharpness` and `vibrance`
/// (the light path and the economy profile run their own; the full
/// treatment, which runs with all the settings above 1080p and on a stream
/// that is not NV12, applies them, a fact the line does not know: it is
/// made from the settings, not from the stream); a `site-pattern` on a
/// sensor with no field, or under `light`; `highlights` and `even-light`
/// where the exposure loop is not `auto` or the other one is off; `flicker` and `slow-in-dark` with a manual
/// exposure; `temporal-strength` with `temporal` off. One exception to the
/// default rule: `even-light` is named when `highlights` is off, since the
/// choice was made on `highlights`. Then [`NOT_APPLIED_YET`] with their
/// values ("none" when nothing is left out). The others apply, the
/// structure keys by a live rebuild (TREATMENT.md step 12).
pub fn not_applied_yet(settings: &CameraSettings, quad_field: bool) -> String {
    let defaults = CameraSettings::default();
    let mut parts: Vec<String> = Key::ALL
        .into_iter()
        .filter_map(|key| {
            let reason = key.no_effect(settings, quad_field)?;
            let value = key.in_settings(settings)?;
            let chosen = key.in_settings(&defaults) != Some(value);
            let on_highlights = key == Key::EvenLight && reason == NoEffect::HighlightsOff;
            (chosen || on_highlights)
                .then(|| format!("{} {} ({})", key.name(), plain(value), reason.words()))
        })
        .collect();
    let later: Vec<String> = NOT_APPLIED_YET
        .into_iter()
        .filter_map(|key| {
            let value = key.in_settings(settings)?;
            Some(format!("{} {value}", key.name()))
        })
        .collect();
    if !later.is_empty() {
        parts.push(format!("{} (applied by later lots)", later.join(", ")));
    }
    if parts.is_empty() {
        parts.push("none".to_owned());
    }
    format!("settings read but not applied yet: {}", parts.join("; "))
}

/// The settings and the calibration for `sensor`, read now (the
/// `config.toml` levels of `reread` from their file).
pub fn read(
    settings: &mut Settings,
    dirs: (Option<&Path>, &Path),
    (sensor, mode): (&SensorDescription, &Mode),
    user: Option<&Relayed>,
    reread: Reread,
) -> TuningFiles {
    let (data, config_dir) = dirs;
    let (effective, mut refused) = settings.read(dirs, (sensor, mode), user, reread);
    let name = sensor.name().as_str();
    let calibration = match calibration_file(data, config_dir, name) {
        Ok(None) => {
            note!("calibration: no {name}.*.calib.yaml; the neutral tuning");
            None
        }
        Ok(Some(path)) => match read_with(&path, Calibration::from_yaml) {
            Ok(calibration) => {
                note!("calibration read from {}", path.display());
                Some(calibration)
            }
            Err(why) => {
                refused += 1;
                note!("calibration refused ({why}); the neutral tuning");
                None
            }
        },
        Err(why) => {
            refused += 1;
            note!("calibration refused ({why}); the neutral tuning");
            None
        }
    };
    TuningFiles {
        settings: effective.settings,
        calibration,
        refused,
        effective,
    }
}

/// Whether `key` is the stream's structure (PARITY C.3, the rebuild
/// class): the pass is built on it, and a change rebuilds it live
/// ([`super::rebuild`]).
fn rebuilds(key: &Key) -> bool {
    key.class() == Some(Class::Rebuild)
}

/// What the files gave a stream, at its start or at its last reload: what
/// the next read is compared with.
#[derive(Debug, Clone)]
pub struct InForce {
    pub effective: Effective,
    /// The colour data and the strength of `matrix`.
    pub colour: ColourTuning,
    /// The sensor file with the per-sensor levels' values.
    pub sensor: SensorDescription,
}

/// What a read changes in a running stream, by class (PARITY C.3).
#[derive(Debug, Default, PartialEq)]
pub struct Changes {
    /// The per-frame and table keys: the settings to stage.
    pub settings: Option<CameraSettings>,
    /// The calibration class: the colour data and the matrix strength.
    pub colour: Option<ColourTuning>,
    /// The rebuild class: the structure keys and the sensor file's levels
    /// that changed; the pass is rebuilt live on them.
    pub rebuild: Vec<&'static str>,
}

impl Changes {
    pub fn is_empty(&self) -> bool {
        self.settings.is_none() && self.colour.is_none() && self.rebuild.is_empty()
    }
}

impl InForce {
    /// What `next` changes over this.
    pub fn changes(&self, next: &InForce) -> Changes {
        let changed = |key: &Key| self.effective.value(*key) != next.effective.value(*key);
        let mut rebuild: Vec<&'static str> = Key::ALL
            .iter()
            .filter(|key| rebuilds(key) && changed(key))
            .map(|key| key.name())
            .collect();
        let (old, new) = (&self.sensor, &next.sensor);
        if old.black_level() != new.black_level() {
            rebuild.push("black-level");
        }
        if old.noise() != new.noise() {
            rebuild.push("noise-*");
        }
        if old.quad_field() != new.quad_field() {
            rebuild.push("quad-*");
        }
        // `preset` has no value of its own: its keys show in the others.
        let staged = Key::ALL
            .iter()
            .filter(|key| !rebuilds(key) && !matches!(key, Key::Matrix | Key::Preset))
            .any(changed);
        Changes {
            settings: staged.then_some(next.effective.settings),
            colour: (self.colour != next.colour).then(|| next.colour.clone()),
            rebuild,
        }
    }
}

fn read_with<T, E: std::fmt::Display>(
    path: &Path,
    parse: impl FnOnce(&Path, &[u8]) -> Result<T, E>,
) -> Result<T, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(path, &bytes).map_err(|e| e.to_string())
}

/// The one calibration file for `sensor`: the override directory when it
/// holds one, else the package's. (`pub(super)`: the served state says
/// whether one exists.)
pub(super) fn calibration_file(
    data: Option<&Path>,
    config: &Path,
    sensor: &str,
) -> Result<Option<PathBuf>, String> {
    let dirs = [
        Some(config.join("calibration")),
        data.map(|d| d.join("calibration")),
    ];
    let prefix = format!("{sensor}.");
    for dir in dirs.into_iter().flatten() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|entry| entry.path())
            .filter(|path| {
                path.is_file()
                    && path
                        .file_name()
                        .and_then(|name| name.to_str())
                        .is_some_and(|name| {
                            name.starts_with(&prefix) && name.ends_with(".calib.yaml")
                        })
            })
            .collect();
        found.sort();
        match found.len() {
            0 => continue,
            1 => return Ok(found.pop()),
            n => {
                return Err(format!(
                    "{}: {n} calibration files for {sensor}, one expected",
                    dir.display()
                ))
            }
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_proto::UserPreset;
    use hyprnux_camera_stack_sensor::settings::{
        ClipShare, Denoise, Detail, EvenLight, ExposureMode, ExposureUs, FlickerMode, GainX,
        Highlights, Reduction, Sharpness, TemporalStrength, Treatment, Vibrance,
    };
    use hyprnux_camera_stack_sensor::tuning::ColourData;

    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sensor() -> SensorDescription {
        SensorDescription::from_yaml(
            Path::new("ov08x40.yaml"),
            include_bytes!("../../../../data/sensors/ov08x40.yaml"),
        )
        .unwrap()
    }

    fn relayed(text: &str) -> Relayed {
        from_relay(&StreamOptions::new(text.into()).unwrap())
    }

    #[test]
    fn the_levels_merge_key_by_key_and_a_broken_file_keeps_its_last_good() {
        let (data, config) = (fresh("files-data"), fresh("files-config"));
        let sensor = sensor();
        let mode = &sensor.modes()[0];
        let mut settings = Settings::default();
        let start = |settings: &mut Settings, user: Option<&Relayed>| {
            read(
                settings,
                (Some(&data), &config),
                (&sensor, mode),
                user,
                Reread::ALL,
            )
        };
        assert_eq!(
            start(&mut settings, None).settings,
            CameraSettings::default()
        );
        std::fs::write(
            data.join("config.toml"),
            include_str!("../../../../data/config.toml"),
        )
        .unwrap();
        std::fs::write(
            config.join("config.toml"),
            "# The machine.\nbrightness = 1\nflicker = \"60\"\n",
        )
        .unwrap();
        std::fs::write(config.join("settings.yaml"), "ev_comp: 2.0\n").unwrap();
        let user = relayed("brightness = -0.5\n");
        let both = start(&mut settings, Some(&user));
        assert_eq!(both.settings.ev_comp.get(), -0.5);
        assert_eq!(both.settings.flicker, FlickerMode::Hz60);
        assert_eq!(both.refused, 0);

        // A broken machine file: its last good content stays.
        std::fs::write(
            config.join("config.toml"),
            "brightness = 1\nflicker = 60hz\n",
        )
        .unwrap();
        let broken = start(&mut settings, None);
        assert_eq!(broken.settings.ev_comp.get(), 1.0);
        assert_eq!(broken.settings.flicker, FlickerMode::Hz60);
        assert_eq!(broken.refused, 1);
        // On a daemon that never read it good: as if absent.
        let fresh_start = read(
            &mut Settings::default(),
            (Some(&data), &config),
            (&sensor, mode),
            None,
            Reread::ALL,
        );
        assert_eq!(fresh_start.settings, CameraSettings::default());

        // A manual exposure the sensor does not allow: auto.
        let user = relayed("exposure = \"manual\"\nexposure-us = 66600\n");
        let misfit = start(&mut settings, Some(&user));
        assert_eq!(misfit.settings.exposure, ExposureMode::Auto);
        // Every key read applies: the line says none.
        assert_eq!(
            not_applied_yet(&CameraSettings::default(), true),
            "settings read but not applied yet: none"
        );
        // The light path's detail under the full pipeline: not applied;
        // temporal applies on both paths.
        let full = CameraSettings {
            detail: Detail::Sharp,
            temporal: false,
            ..CameraSettings::default()
        };
        assert_eq!(
            not_applied_yet(&full, true),
            "settings read but not applied yet: detail sharp (the light path's; treatment \
             balanced runs the full pipeline)"
        );
        // Under the light path they apply.
        let light = CameraSettings {
            treatment: Treatment::Light,
            ..full
        };
        assert_eq!(
            not_applied_yet(&light, true),
            "settings read but not applied yet: none"
        );
        // The reduction under `light` (the light path or the economy
        // profile): ignored, the automatic one runs.
        let light = CameraSettings {
            reduction: Reduction::Footprint,
            ..light
        };
        assert_eq!(
            not_applied_yet(&light, true),
            "settings read but not applied yet: reduction footprint (ignored under treatment \
             light: the light path and the economy profile run the automatic one; the full \
             treatment (above 1080p, or a stream that is not NV12) applies it)"
        );
        // Under the full pipeline it applies.
        assert_eq!(
            not_applied_yet(
                &CameraSettings {
                    treatment: Treatment::Balanced,
                    ..light
                },
                true
            ),
            "settings read but not applied yet: detail sharp (the light path's; treatment \
             balanced runs the full pipeline)"
        );
    }

    #[test]
    fn not_applied_says_reduction_is_ignored() {
        for reduction in [
            Reduction::Block4,
            Reduction::Footprint,
            Reduction::DemosaicArea,
            Reduction::DemosaicCubic,
        ] {
            let light = CameraSettings {
                treatment: Treatment::Light,
                reduction,
                ..CameraSettings::default()
            };
            let line = not_applied_yet(&light, true);
            assert!(
                line.contains(&format!(
                    "reduction {} (ignored under treatment light",
                    reduction.word()
                )) && line.contains("economy profile")
                    && !line.contains("the full pipeline's"),
                "{line}"
            );
            // Balanced applies it: nothing to say.
            let balanced = CameraSettings {
                treatment: Treatment::Balanced,
                ..light
            };
            assert_eq!(
                not_applied_yet(&balanced, true),
                "settings read but not applied yet: none"
            );
        }
        // The automatic reduction under `light` is not left out.
        let auto = CameraSettings {
            treatment: Treatment::Light,
            ..CameraSettings::default()
        };
        assert_eq!(
            not_applied_yet(&auto, true),
            "settings read but not applied yet: none"
        );
    }

    const LIGHT_IGNORES: &str =
        "ignored under treatment light; the full treatment (above 1080p, or a stream that is not \
         NV12) applies it";

    fn manual() -> ExposureMode {
        ExposureMode::Manual {
            exposure_us: ExposureUs::new(20_000).unwrap(),
            gain: GainX::new(2.0).unwrap(),
        }
    }

    #[test]
    fn the_shipped_settings_say_none() {
        let text = include_str!("../../../../data/config.toml");
        let layer = config::read_layer(Source::Shipped, Path::new("config.toml"), text.as_bytes());
        let shipped = config::merge(&[layer]).settings;
        for quad_field in [false, true] {
            assert_eq!(
                not_applied_yet(&shipped, quad_field),
                "settings read but not applied yet: none"
            );
        }
    }

    #[test]
    fn not_applied_names_the_balanced_only_keys_under_light() {
        let light = CameraSettings {
            treatment: Treatment::Light,
            temporal_strength: TemporalStrength::new(1.7).unwrap(),
            denoise: Denoise::new(0.5).unwrap(),
            sharpness: Sharpness::new(1.5).unwrap(),
            vibrance: Vibrance::new(0.55).unwrap(),
            ..CameraSettings::default()
        };
        assert_eq!(
            not_applied_yet(&light, true),
            format!(
                "settings read but not applied yet: temporal-strength 1.7 ({LIGHT_IGNORES}); \
                 denoise 0.5 ({LIGHT_IGNORES}); sharpness 1.5 ({LIGHT_IGNORES}); \
                 vibrance 0.55 ({LIGHT_IGNORES})"
            )
        );
        // One of them alone, and the same values under the full pipeline,
        // where they apply: nothing to say.
        let one = CameraSettings {
            treatment: Treatment::Light,
            vibrance: Vibrance::new(0.55).unwrap(),
            ..CameraSettings::default()
        };
        assert_eq!(
            not_applied_yet(&one, true),
            format!("settings read but not applied yet: vibrance 0.55 ({LIGHT_IGNORES})")
        );
        let balanced = CameraSettings {
            treatment: Treatment::Balanced,
            ..light
        };
        assert_eq!(
            not_applied_yet(&balanced, true),
            "settings read but not applied yet: none"
        );
    }

    #[test]
    fn not_applied_says_highlights_and_even_light_pairs() {
        let line = |settings: &CameraSettings| not_applied_yet(settings, true);
        let said = |parts: &str| format!("settings read but not applied yet: {parts}");
        // Highlights off: `even-light` (mild, the default) is named, the
        // choice was made on `highlights`.
        let off = CameraSettings {
            highlights: Highlights::Off,
            ..CameraSettings::default()
        };
        assert_eq!(
            line(&off),
            said("even-light mild (no effect with highlights off)")
        );
        // `even-light` off: a `highlights` of its own is named.
        let guard = CameraSettings {
            even_light: EvenLight::Off,
            highlights: Highlights::Clip(ClipShare::new(2.0).unwrap()),
            ..CameraSettings::default()
        };
        assert_eq!(
            line(&guard),
            said("highlights 2 (no effect with even-light off)")
        );
        // The default `highlights` is not named, nor is `even-light` off.
        let quiet = CameraSettings {
            even_light: EvenLight::Off,
            ..CameraSettings::default()
        };
        assert_eq!(line(&quiet), said("none"));
        // Under a lock or a manual exposure, `highlights` is named when it
        // is not the default; `even-light` mild is not (its default).
        for exposure in [ExposureMode::Lock, manual()] {
            let locked = CameraSettings {
                exposure,
                highlights: Highlights::Clip(ClipShare::new(2.0).unwrap()),
                ..CameraSettings::default()
            };
            assert_eq!(
                line(&locked),
                said("highlights 2 (no effect unless exposure is auto)")
            );
            let both = CameraSettings {
                highlights: Highlights::Off,
                ..locked
            };
            assert_eq!(
                line(&both),
                said("highlights off (no effect unless exposure is auto)")
            );
        }
        // `strong` acts through its shoulder, whatever the rest.
        let strong = CameraSettings {
            even_light: EvenLight::Strong,
            highlights: Highlights::Off,
            exposure: manual(),
            ..CameraSettings::default()
        };
        assert_eq!(
            line(&strong),
            said("highlights off (no effect unless exposure is auto)")
        );
    }

    #[test]
    fn not_applied_says_flicker_and_slow_in_manual() {
        let asked = CameraSettings {
            flicker: FlickerMode::Hz60,
            slow_in_dark: false,
            ..CameraSettings::default()
        };
        // Applied under the exposure loop, and kept to the lock.
        for exposure in [ExposureMode::Auto, ExposureMode::Lock] {
            assert_eq!(
                not_applied_yet(&CameraSettings { exposure, ..asked }, true),
                "settings read but not applied yet: none"
            );
        }
        assert_eq!(
            not_applied_yet(
                &CameraSettings {
                    exposure: manual(),
                    ..asked
                },
                true
            ),
            "settings read but not applied yet: flicker 60 (no effect with exposure manual); \
             slow-in-dark false (no effect with exposure manual)"
        );
    }

    #[test]
    fn not_applied_says_site_pattern_without_a_quad_field() {
        let off = CameraSettings {
            site_pattern: false,
            ..CameraSettings::default()
        };
        let said = |parts: &str| format!("settings read but not applied yet: {parts}");
        assert_eq!(
            not_applied_yet(&off, false),
            said("site-pattern false (this sensor has no pattern to correct)")
        );
        assert_eq!(not_applied_yet(&off, true), said("none"));
        // The default (on) is not named, with a field or without.
        for quad_field in [false, true] {
            assert_eq!(
                not_applied_yet(&CameraSettings::default(), quad_field),
                said("none")
            );
        }
        // Under `light` the field is not used: the sensor's own absence
        // is told first.
        let light = CameraSettings {
            treatment: Treatment::Light,
            ..off
        };
        assert_eq!(
            not_applied_yet(&light, true),
            said(&format!("site-pattern false ({LIGHT_IGNORES})"))
        );
        assert_eq!(
            not_applied_yet(&light, false),
            said("site-pattern false (this sensor has no pattern to correct)")
        );
    }

    #[test]
    fn not_applied_says_temporal_strength_with_temporal_off() {
        let still = CameraSettings {
            temporal: false,
            temporal_strength: TemporalStrength::new(1.7).unwrap(),
            ..CameraSettings::default()
        };
        assert_eq!(
            not_applied_yet(&still, true),
            "settings read but not applied yet: temporal-strength 1.7 (no effect with \
             temporal off)"
        );
        let on = CameraSettings {
            temporal: true,
            ..still
        };
        assert_eq!(
            not_applied_yet(&on, true),
            "settings read but not applied yet: none"
        );
    }

    #[test]
    fn the_relays_options_are_read_with_the_same_rules() {
        let user = relayed("{\"x\":1}");
        assert!(user.keys.is_empty() && user.keys.ignored_whole());
        let user = relayed("temporal = false\nx = 1\n");
        assert_eq!(user.keys.notes.len(), 1);
        assert!(!config::merge(&[user.keys]).settings.processing().temporal);
        let none = from_relay(&StreamOptions::default());
        assert!(none.keys.notes.is_empty() && none.preset.is_none() && none.sensor.is_none());
    }

    /// The preset the levels pick: from `<config>/presets` over `<data>`'s,
    /// the user's own when the relay sent it; `matrix` gives the strength;
    /// a preset made for another sensor is not applied.
    #[test]
    fn presets_come_from_the_highest_folder_or_the_relay() {
        let (data, config) = (fresh("files-pdata"), fresh("files-pconfig"));
        let sensor = sensor();
        let mode = &sensor.modes()[0];
        std::fs::create_dir_all(data.join("presets")).unwrap();
        std::fs::create_dir_all(config.join("presets")).unwrap();
        std::fs::write(data.join("config.toml"), "preset = \"night\"\n").unwrap();
        std::fs::write(data.join("presets/night.toml"), "contrast = 1.2\n").unwrap();
        let mut settings = Settings::default();
        let mut start = |user: Option<&Relayed>| {
            read(
                &mut settings,
                (Some(&data), &config),
                (&sensor, mode),
                user,
                Reread::ALL,
            )
        };
        assert_eq!(start(None).settings.contrast.get(), 1.2);
        std::fs::write(
            config.join("presets/night.toml"),
            "contrast = 1.3\nmatrix = 2\n",
        )
        .unwrap();
        let machine = start(None);
        assert_eq!(machine.settings.contrast.get(), 1.3);
        assert_eq!(matrix_strength(&machine.effective).get(), 2.0);

        // The user's own preset of the same name, as the relay sends it.
        let options = StreamOptions::new(String::new()).unwrap().with_preset(Some(
            UserPreset::new("night", "contrast = 1.4\n".into()).unwrap(),
        ));
        let user = from_relay(&options);
        let own = start(Some(&user));
        assert_eq!(own.settings.contrast.get(), 1.4);
        assert_eq!(matrix_strength(&own.effective), MatrixStrength::NONE);

        // Broken: the last good read holds.
        std::fs::write(config.join("presets/night.toml"), "contrast = [\n").unwrap();
        assert_eq!(start(None).settings.contrast.get(), 1.3);

        // Made for another sensor: not applied.
        std::fs::write(
            config.join("presets/night.toml"),
            "sensor = \"imx000\"\ncontrast = 1.3\n",
        )
        .unwrap();
        assert_eq!(start(None).settings.contrast.get(), 1.0);
    }

    fn in_force(effective: Effective) -> InForce {
        InForce {
            colour: ColourTuning::new(ColourData::none(), matrix_strength(&effective)),
            effective,
            sensor: sensor(),
        }
    }

    /// A reload sorts its changes by class; a comment edited changes
    /// nothing, so nothing is applied.
    #[test]
    fn a_reload_sorts_its_changes_and_a_comment_applies_nothing() {
        let config = fresh("files-reload");
        let sensor = sensor();
        let mode = &sensor.modes()[0];
        let mut settings = Settings::default();
        let mut start = |reread: Reread, user: Option<&Relayed>| {
            read(
                &mut settings,
                (None, &config),
                (&sensor, mode),
                user,
                reread,
            )
        };
        std::fs::write(config.join("config.toml"), "contrast = 1.1\n").unwrap();
        let first = in_force(start(Reread::ALL, None).effective);

        std::fs::write(
            config.join("config.toml"),
            "# A comment.\ncontrast = 1.1 # the same\n",
        )
        .unwrap();
        let same = in_force(start(Reread::ALL, None).effective);
        assert!(first.changes(&same).is_empty());

        // Untouched levels keep their last read.
        std::fs::write(config.join("config.toml"), "contrast = 1.2\n").unwrap();
        let untouched = in_force(start(Reread::default(), None).effective);
        assert!(first.changes(&untouched).is_empty());

        std::fs::write(
            config.join("config.toml"),
            "contrast = 1.2\nmatrix = 1\ntemporal = false\nreduction = \"footprint\"\n",
        )
        .unwrap();
        let next = in_force(start(Reread::ALL, None).effective);
        let changes = first.changes(&next);
        let staged = changes.settings.unwrap();
        assert_eq!(staged.contrast.get(), 1.2);
        // The structure is staged with the rest; the pass is rebuilt on it.
        assert!(!staged.temporal);
        assert_eq!(changes.colour.unwrap().strength.get(), 1.0);
        assert_eq!(changes.rebuild, ["temporal", "reduction"]);

        // The relay's keys alone.
        let user = relayed("brightness = 0.25\n");
        let relayed = in_force(start(Reread::default(), Some(&user)).effective);
        let changes = next.changes(&relayed);
        assert_eq!(changes.settings.unwrap().ev_comp.get(), 0.25);
        assert!(changes.colour.is_none() && changes.rebuild.is_empty());

        // A structure key alone stages nothing per frame.
        std::fs::write(config.join("config.toml"), "contrast = 1.2\nmatrix = 1\n").unwrap();
        let back = in_force(start(Reread::ALL, None).effective);
        let changes = next.changes(&back);
        assert!(changes.settings.is_none() && changes.colour.is_none());
        assert_eq!(changes.rebuild, ["temporal", "reduction"]);
    }

    #[test]
    fn the_daemon_watches_both_levels_and_their_folders() {
        let folders = watched_folders(Some(Path::new("/d")), Path::new("/c"));
        let paths: Vec<_> = folders.iter().map(|(p, _)| p.to_str().unwrap()).collect();
        assert_eq!(
            paths,
            [
                "/d",
                "/d/presets",
                "/d/sensors",
                "/d/calibration",
                "/c",
                "/c/presets",
                "/c/sensors",
                "/c/calibration"
            ]
        );
        assert_eq!(folders[4].1, Holds::Config(Source::Machine));
        assert_eq!(watched_folders(None, Path::new("/c")).len(), 4);
    }

    fn other_sensor() -> SensorDescription {
        SensorDescription::from_yaml(
            Path::new("ov02e10.yaml"),
            include_bytes!("../../../../data/sensors/ov02e10.yaml"),
        )
        .unwrap()
    }

    fn put(dir: &Path, name: &str, text: &str) {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, text).unwrap();
    }

    #[test]
    fn the_sensors_defaults_sit_between_the_shipped_file_and_the_machines() {
        let (data, config) = (fresh("files-sensor-data"), fresh("files-sensor-config"));
        let sensor = sensor();
        let mode = &sensor.modes()[0];
        put(&data, "config.toml", "brightness = 0.1\nflicker = \"50\"\n");
        put(
            &data,
            "sensor-defaults/ov08x40.toml",
            "brightness = 0.5\nflicker = \"60\"\ntemporal = false\n",
        );
        put(&config, "config.toml", "brightness = 1\n");
        let started = read(
            &mut Settings::default(),
            (Some(&data), &config),
            (&sensor, mode),
            None,
            Reread::ALL,
        );
        // The machine's file wins over the sensor's, the sensor's over the
        // shipped file, which the sensor's keys leave alone where silent.
        assert_eq!(started.settings.ev_comp.get(), 1.0);
        assert_eq!(started.settings.flicker, FlickerMode::Hz60);
        assert!(!started.settings.temporal);
        assert_eq!(started.refused, 0);
        assert_eq!(started.effective.source(Key::Brightness), Source::Machine);
        assert_eq!(started.effective.source(Key::Flicker), Source::Sensor);
        assert_eq!(started.effective.source(Key::Temporal), Source::Sensor);
        // The journal line says which level a value comes from.
        let line = summary(&started.effective);
        assert!(line.contains("temporal = false (sensor)"), "{line}");
        assert!(line.contains("brightness = 1 (machine)"), "{line}");

        // Another sensor, or no file for it: the common levels alone.
        let other = other_sensor();
        let alone = read(
            &mut Settings::default(),
            (Some(&data), &config),
            (&other, &other.modes()[0]),
            None,
            Reread::ALL,
        );
        assert!(alone.settings.temporal);
        assert_eq!(alone.settings.flicker, FlickerMode::Hz50);
        assert_eq!(alone.effective.source(Key::Flicker), Source::Shipped);
        // No data folder: no sensor level.
        let none = read(
            &mut Settings::default(),
            (None, &config),
            (&sensor, mode),
            None,
            Reread::ALL,
        );
        assert!(none.settings.temporal);
    }

    #[test]
    fn an_unmeasured_sensor_reads_the_unmeasured_defaults_a_measured_one_does_not() {
        let (data, config) = (fresh("files-unm-data"), fresh("files-unm-config"));
        // The OV08X40 is in the measured list the daemon carries, the
        // OV02E10 is not.
        let (measured, unmeasured) = (sensor(), other_sensor());
        put(&data, "sensor-defaults/unmeasured.toml", "matrix = 1\n");
        let start = |settings: &mut Settings, sensor: &SensorDescription, folder: Option<&Path>| {
            read(
                settings,
                (folder, &config),
                (sensor, &sensor.modes()[0]),
                None,
                Reread::ALL,
            )
        };
        let mut settings = Settings::default();
        let generic = start(&mut settings, &unmeasured, Some(&data));
        assert_eq!(generic.effective.source(Key::Matrix), Source::Sensor);
        assert_eq!(matrix_strength(&generic.effective), MatrixStrength::FULL);
        let line = summary(&generic.effective);
        assert!(line.contains("matrix = 1 (sensor)"), "{line}");
        assert_eq!(generic.refused, 0);
        // The journal said so for this sensor, and does not say it again.
        assert_eq!(settings.generic_said.as_deref(), Some("ov02e10"));
        start(&mut settings, &unmeasured, Some(&data));
        assert_eq!(settings.generic_said.as_deref(), Some("ov02e10"));
        // A measured sensor keeps the common levels, and the journal's
        // memory is cleared.
        let alone = start(&mut settings, &measured, Some(&data));
        assert_eq!(alone.effective.source(Key::Matrix), Source::BuiltIn);
        assert_eq!(matrix_strength(&alone.effective), MatrixStrength::NONE);
        assert_eq!(settings.generic_said, None);
        // The computer's file wins over the generic one.
        let machine_dir = fresh("files-unm-machine");
        put(&machine_dir, "config.toml", "matrix = 0.5\n");
        let machine = read(
            &mut Settings::default(),
            (Some(&data), &machine_dir),
            (&unmeasured, &unmeasured.modes()[0]),
            None,
            Reread::ALL,
        );
        assert_eq!(machine.effective.source(Key::Matrix), Source::Machine);
        // A file of the sensor's own replaces it.
        put(&data, "sensor-defaults/ov02e10.toml", "brightness = -0.5\n");
        let own = start(&mut Settings::default(), &unmeasured, Some(&data));
        assert_eq!(own.effective.source(Key::Brightness), Source::Sensor);
        assert_eq!(own.effective.source(Key::Matrix), Source::BuiltIn);
        // A folder whose list of measured sensors names the sensor: no
        // generic level for it.
        let listed = fresh("files-unm-listed");
        put(&listed, "sensor-defaults/unmeasured.toml", "matrix = 1\n");
        put(
            &listed,
            "measured-sensors.toml",
            "[ov02e10]\nlibcamera-product = \"ov02e10\"\ndate = \"2026-01-01\"\n\
             evidence = \"a test\"\n",
        );
        let kept = start(&mut Settings::default(), &unmeasured, Some(&listed));
        assert_eq!(kept.effective.source(Key::Matrix), Source::BuiltIn);
        // A folder with no generic file: no level, whatever the sensor.
        let bare = fresh("files-unm-bare");
        let none = start(&mut Settings::default(), &unmeasured, Some(&bare));
        assert_eq!(none.effective.source(Key::Matrix), Source::BuiltIn);
        // No data folder: the compiled-in copy of the generic file.
        let built_in = start(&mut Settings::default(), &unmeasured, None);
        assert_eq!(built_in.effective.source(Key::Matrix), Source::Sensor);
        let kept = start(&mut Settings::default(), &measured, None);
        assert_eq!(kept.effective.source(Key::Matrix), Source::BuiltIn);
    }

    #[test]
    fn the_sensors_file_is_read_again_with_the_shipped_level_or_for_another_sensor() {
        let (data, config) = (fresh("files-reread-data"), fresh("files-reread-config"));
        let (first, second) = (sensor(), other_sensor());
        put(&data, "sensor-defaults/ov08x40.toml", "brightness = 0.5\n");
        put(&data, "sensor-defaults/ov02e10.toml", "brightness = -0.5\n");
        let mut settings = Settings::default();
        let mut start = |sensor: &SensorDescription, reread: Reread| {
            read(
                &mut settings,
                (Some(&data), &config),
                (sensor, &sensor.modes()[0]),
                None,
                reread,
            )
            .settings
            .ev_comp
            .get()
        };
        assert_eq!(start(&first, Reread::ALL), 0.5);
        // Neither level touched: the last read stays, whatever the file says.
        put(&data, "sensor-defaults/ov08x40.toml", "brightness = 0.9\n");
        assert_eq!(start(&first, Reread::default()), 0.5);
        // The machine level alone is no reason to read it again.
        let machine = Reread {
            shipped: false,
            machine: true,
        };
        assert_eq!(start(&first, machine), 0.5);
        // The shipped level touched: read again.
        let shipped = Reread {
            shipped: true,
            machine: false,
        };
        assert_eq!(start(&first, shipped), 0.9);
        // Another sensor served: its own file, at once.
        assert_eq!(start(&second, Reread::default()), -0.5);
        assert_eq!(start(&first, Reread::default()), 0.9);
    }

    #[test]
    fn the_sensors_file_keeps_its_last_good_read_and_refuses_what_is_not_a_default() {
        let (data, config) = (fresh("files-refuse-data"), fresh("files-refuse-config"));
        let sensor = sensor();
        let mode = &sensor.modes()[0];
        put(&data, "sensor-defaults/ov08x40.toml", "brightness = 0.5\n");
        let mut settings = Settings::default();
        let mut start = |reread: Reread| {
            read(
                &mut settings,
                (Some(&data), &config),
                (&sensor, mode),
                None,
                reread,
            )
        };
        assert_eq!(start(Reread::ALL).settings.ev_comp.get(), 0.5);
        // Not TOML: the file is ignored whole and its last good keys stay.
        put(
            &data,
            "sensor-defaults/ov08x40.toml",
            "brightness = 0.7\ngamma = [\n",
        );
        let broken = start(Reread::ALL);
        assert_eq!(broken.settings.ev_comp.get(), 0.5);
        assert_eq!(broken.refused, 1);
        // A manual pose, the relay's key and a named preset are not defaults:
        // refused one by one, the good keys of the file stay.
        put(
            &data,
            "sensor-defaults/ov08x40.toml",
            "exposure = \"manual\"\nexposure-us = 5000\ngain = 4\nmin-size = \"640x480\"\n\
             preset = \"bright\"\nbrightness = 0.6\n",
        );
        let refusing = start(Reread::ALL);
        assert_eq!(refusing.settings.ev_comp.get(), 0.6);
        assert_eq!(refusing.settings.exposure, ExposureMode::Auto);
        assert_eq!(refusing.refused, 0);
        let line = summary(&refusing.effective);
        assert!(line.contains("brightness = 0.6 (sensor)"), "{line}");
        assert!(!line.contains("exposure"), "{line}");
        assert!(!line.contains("preset"), "{line}");
        assert!(refusing.effective.preset().is_none());
    }

    #[test]
    fn the_override_calibration_replaces_the_package() {
        let config = fresh("files-calib");
        let sensor = sensor();
        let mode = &sensor.modes()[0];
        std::fs::create_dir_all(config.join("calibration")).unwrap();
        for module in ["a", "b"] {
            std::fs::write(
                config
                    .join("calibration")
                    .join(format!("ov08x40.{module}.calib.yaml")),
                "x",
            )
            .unwrap();
        }
        let two = read(
            &mut Settings::default(),
            (None, &config),
            (&sensor, mode),
            None,
            Reread::ALL,
        );
        assert!(two.calibration.is_none());
        assert_eq!(two.refused, 1);
        assert!(calibration_file(None, &config, "other").unwrap().is_none());
    }
}
