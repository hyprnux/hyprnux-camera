//! `settings`: prints the camera settings in effect and where each value
//! comes from, or checks one file (TREATMENT.md 4.8).
//!
//! ```text
//! hyprnux-camera-stack-tool settings [--json] [--data-dir DIR] [--config-dir DIR]
//! hyprnux-camera-stack-tool settings --check FILE
//! ```
//!
//! It reads the settings files and nothing else: it opens no device, no
//! GPU and no socket. The reader and the merge are the sensor crate's
//! (`hyprnux_camera_stack_sensor::config`), the ones the daemon and the
//! relay call, so this tool has no parser of its own and cannot disagree
//! with them.
//!
//! `settings` reads the three levels as the person who runs it:
//! `/usr/share/hyprnux/camera`, `/etc/hyprnux/camera` and the user's folder
//! (`--data-dir` and `--config-dir` name the first two, as the daemon's
//! flags do), then the preset they pick from the `presets/` folders of the
//! same three levels. `--check FILE` reads one file by the same rules,
//! whatever its level; a file in a folder named `presets` is read as a
//! preset (its `label`, `label-fr` and `sensor` are good keys there, and a
//! `preset` line is not), and a `.toml` file in a folder named `sensors` is
//! read as a per-sensor file (`sensors/<sensor>.toml`), by the daemon's
//! reader of those files. Its exit status is 0 when every key is good, 1 when a key, a
//! table or a name was ignored, 65 when the file is not valid TOML, 66 when
//! it cannot be read. `settings` itself exits 0: it reports, it does not
//! judge.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use hyprnux_camera_stack_sensor::config::{
    self, Effective, Folders, Key, Layer, Note, Source, Value,
};
use hyprnux_camera_stack_sensor::served_state;
use hyprnux_camera_stack_sensor::settings::Who;
use hyprnux_camera_stack_sensor::tuning;
use hyprnux_camera_stack_sensor::units::Name;
use serde::ser::{Serialize, Serializer};

/// The exit status of a file that is not valid TOML (sysexits `EX_DATAERR`).
pub const EXIT_NOT_TOML: u8 = 65;
/// The exit status of a file that cannot be read (sysexits `EX_NOINPUT`).
pub const EXIT_UNREADABLE: u8 = 66;
/// The exit status of a command line the tool does not take.
pub const EXIT_USAGE: u8 = 2;

/// The usage text.
pub const USAGE: &str = "usage: hyprnux-camera-stack-tool settings [--json] [--sensor NAME] [--data-dir DIR] [--config-dir DIR]\n       hyprnux-camera-stack-tool settings --check FILE";

/// The width of the key column.
const KEY_WIDTH: usize = 15;
/// The least width of the value column.
const VALUE_WIDTH: usize = 12;
/// The line printed under the table: when a change applies.
const START_LINE: &str = "A change reaches a running camera within a few images; min-size waits until no application uses the camera.";

/// The sensor whose defaults the table shows (the sensor level).
#[derive(Debug, PartialEq, Eq)]
enum SensorPick {
    /// `--sensor NAME`: that sensor.
    Named(String),
    /// No flag and no folder named: the camera the daemon serves now, as
    /// its `served` file says (none: no sensor level).
    Served,
    /// A folder was named and no sensor: the common levels alone, whatever
    /// this session's daemon serves.
    None,
}

/// What the command line asks for.
#[derive(Debug, PartialEq, Eq)]
enum Request {
    Show {
        json: bool,
        folders: Folders,
        sensor: SensorPick,
    },
    Check {
        file: PathBuf,
    },
}

/// The sensor the daemon serves now, from its `served` file: believed only
/// while the daemon it names runs, and only when it serves a camera it read.
fn served_sensor() -> Option<String> {
    let path = served_state::default_path()?;
    let state = served_state::read_file(&path, Path::new(served_state::PROC_ROOT))?;
    state
        .sensor
        .filter(|_| state.serves)
        .map(|name| name.as_str().to_owned())
}

/// The command: parses, reads, prints to stdout (a usage mistake to
/// stderr) and gives the exit status.
pub fn main(args: impl Iterator<Item = String>) -> ExitCode {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .filter(|home| home.is_absolute());
    match parse(args, Folders::installed()) {
        Ok(Request::Show {
            json,
            folders,
            sensor,
        }) => {
            let sensor = match sensor {
                SensorPick::Named(name) => Some(name),
                SensorPick::Served => served_sensor(),
                SensorPick::None => None,
            };
            print!(
                "{}",
                show_for(&folders, sensor.as_deref(), home.as_deref(), json)
            );
            ExitCode::SUCCESS
        }
        Ok(Request::Check { file }) => {
            let (text, status) = check(&file, home.as_deref());
            print!("{text}");
            ExitCode::from(status)
        }
        Err(message) => {
            eprintln!("error: {message}\n{USAGE}");
            ExitCode::from(EXIT_USAGE)
        }
    }
}

/// Reads the command line; `installed` holds the folders when no flag
/// names them.
fn parse(args: impl Iterator<Item = String>, installed: Folders) -> Result<Request, String> {
    let mut args = args;
    let (mut json, mut check_file) = (false, None);
    let (mut data_dir, mut config_dir, mut sensor) = (None, None, None);
    while let Some(arg) = args.next() {
        let mut value = |name: &str| args.next().ok_or_else(|| format!("{name} needs a value"));
        match arg.as_str() {
            "--json" => json = true,
            "--check" => check_file = Some(PathBuf::from(value("--check")?)),
            "--data-dir" => data_dir = Some(PathBuf::from(value("--data-dir")?)),
            "--config-dir" => config_dir = Some(PathBuf::from(value("--config-dir")?)),
            "--sensor" => {
                let name = value("--sensor")?;
                // A path is never made from a name that was not checked.
                if Name::new(&name).is_err() {
                    return Err(format!(
                        "--sensor {name:?}: not a sensor name (a-z, 0-9, - and _, up to 32)"
                    ));
                }
                sensor = Some(name);
            }
            other => return Err(format!("settings takes no argument {other:?}")),
        }
    }
    if let Some(file) = check_file {
        if json || data_dir.is_some() || config_dir.is_some() || sensor.is_some() {
            return Err("--check takes a file and no other option".into());
        }
        return Ok(Request::Check { file });
    }
    // The daemon's `served` file is this session's: read it only when the
    // folders are the installed ones, never beside folders of a test.
    let sensor = match sensor {
        Some(name) => SensorPick::Named(name),
        None if data_dir.is_none() && config_dir.is_none() => SensorPick::Served,
        None => SensorPick::None,
    };
    let folders = Folders {
        shipped: data_dir.or(installed.shipped),
        machine: config_dir.unwrap_or(installed.machine),
        user: installed.user,
    };
    Ok(Request::Show {
        json,
        folders,
        sensor,
    })
}

/// The settings in effect: reads the three levels, merges them, prints.
pub fn show(folders: &Folders, home: Option<&Path>, json: bool) -> String {
    show_for(folders, None, home, json)
}

/// [`show`] for a camera whose sensor is `sensor`: the sensor's defaults
/// file in the shipped folder is a level of its own, between the shipped
/// and the machine's (the generic `unmeasured.toml` for a sensor with no
/// file that the stack has not been measured on).
pub fn show_for(
    folders: &Folders,
    sensor: Option<&str>,
    home: Option<&Path>,
    json: bool,
) -> String {
    let layers = folders.read_for(sensor);
    let effective = config::merge(&layers);
    if json {
        show_json(&layers, &effective, home)
    } else {
        show_text(&layers, &effective, home)
    }
}

/// A path as the person writes it: the home folder is `~`.
fn tilde(text: &str, home: Option<&Path>) -> String {
    if let Some(home) = home.and_then(Path::to_str) {
        let home = home.trim_end_matches('/');
        if let Some(rest) = text.strip_prefix(home) {
            if rest.is_empty() || rest.starts_with(['/', ':']) {
                return format!("~{rest}");
            }
        }
    }
    text.to_owned()
}

/// The file `key`'s value comes from (a preset's file for a preset's key),
/// or `built in`.
fn origin(layers: &[Layer], effective: &Effective, key: Key, home: Option<&Path>) -> String {
    let (source, preset) = (effective.source(key), effective.from_preset(key));
    match layers
        .iter()
        .find(|layer| layer.source == source && layer.is_preset() == preset)
    {
        Some(layer) if source != Source::BuiltIn => tilde(&layer.path.display().to_string(), home),
        _ => "built in".into(),
    }
}

/// What to add after the origin of `key`, if anything: why a value is
/// read, or what `auto` stands for.
fn remark(effective: &Effective, key: Key) -> Option<String> {
    let settings = &effective.settings;
    let manual = |who: Key| matches!(effective.value(who), Value::Who(Who::Manual));
    match key {
        Key::Detail => {
            let resolved = settings.detail.resolve(settings.treatment);
            (resolved != settings.detail).then(|| {
                format!(
                    "{}, from treatment {}",
                    resolved.word(),
                    settings.treatment.word()
                )
            })
        }
        Key::ExposureUs | Key::Gain => {
            (!manual(Key::Exposure)).then(|| "read with manual only".into())
        }
        Key::Kelvin => (!manual(Key::WhiteBalance)).then(|| "read with manual only".into()),
        Key::Preset => match effective.value(key) {
            Value::Preset(Some(name)) if effective.preset() != Some(name) => {
                Some("not applied".into())
            }
            _ => None,
        },
        _ => None,
    }
}

fn show_text(layers: &[Layer], effective: &Effective, home: Option<&Path>) -> String {
    let values: Vec<String> = Key::ALL
        .iter()
        .map(|&key| effective.value(key).to_string())
        .collect();
    let value_width = values
        .iter()
        .map(|value| value.len() + 2)
        .max()
        .unwrap_or(0)
        .max(VALUE_WIDTH);
    // The longest name (`temporal-strength`) sets the key column.
    let key_width = Key::ALL
        .iter()
        .map(|key| key.name().len() + 2)
        .max()
        .unwrap_or(0)
        .max(KEY_WIDTH);
    let mut text = format!("{:<key_width$}{:<value_width$}from\n", "key", "value");
    for (key, value) in Key::ALL.into_iter().zip(&values) {
        let _ = write!(
            text,
            "{:<key_width$}{value:<value_width$}{}",
            key.name(),
            origin(layers, effective, key, home)
        );
        if let Some(remark) = remark(effective, key) {
            let _ = write!(text, " ({remark})");
        }
        text.push('\n');
    }
    let notes = || layers.iter().flat_map(|layer| layer.notes.iter());
    let ignored: Vec<&Note> = notes().filter(|note| note.is_warning()).collect();
    if !ignored.is_empty() {
        text.push_str("\nignored:\n");
        for note in ignored {
            let _ = writeln!(text, "  {}", tilde(&note.to_string(), home));
        }
    }
    let other: Vec<&Note> = notes().filter(|note| !note.is_warning()).collect();
    if !other.is_empty() {
        text.push_str("used by the libcamera stack only:\n");
        for note in other {
            if let Note::OtherStack { path, line, key } = note {
                let place = tilde(&path.display().to_string(), home);
                let _ = writeln!(text, "  {place}:{line}: {key:?}");
            }
        }
    }
    let _ = write!(text, "\n{START_LINE}\n");
    text
}

/// Keys in the order of the table, each with its value and its origin,
/// then the two lists of notes.
struct Report {
    keys: Vec<(&'static str, serde_json::Value, String)>,
    ignored: Vec<String>,
    other_stack: Vec<String>,
}

impl Serialize for Report {
    /// One JSON object: every key in table order, then the two lists.
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct Entry<'a>(&'a serde_json::Value, &'a str);
        impl Serialize for Entry<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeMap as _;
                let mut map = serializer.serialize_map(Some(2))?;
                map.serialize_entry("value", self.0)?;
                map.serialize_entry("from", self.1)?;
                map.end()
            }
        }
        use serde::ser::SerializeMap as _;
        let mut map = serializer.serialize_map(Some(self.keys.len() + 2))?;
        for (name, value, from) in &self.keys {
            map.serialize_entry(name, &Entry(value, from))?;
        }
        map.serialize_entry("ignored", &self.ignored)?;
        map.serialize_entry("other-stack", &self.other_stack)?;
        map.end()
    }
}

fn show_json(layers: &[Layer], effective: &Effective, home: Option<&Path>) -> String {
    let keys = Key::ALL
        .into_iter()
        .map(|key| {
            // A value is written as TOML writes it, which is also valid
            // JSON: quoted text, a bare number, true or false.
            let value = serde_json::from_str(&effective.value(key).to_string())
                .unwrap_or(serde_json::Value::Null);
            (key.name(), value, origin(layers, effective, key, home))
        })
        .collect();
    let notes = || layers.iter().flat_map(|layer| layer.notes.iter());
    let lines = |warning: bool| -> Vec<String> {
        notes()
            .filter(|note| note.is_warning() == warning)
            .map(|note| tilde(&note.to_string(), home))
            .collect()
    };
    let report = Report {
        keys,
        ignored: lines(true),
        other_stack: lines(false),
    };
    let mut text = serde_json::to_string_pretty(&report).unwrap_or_default();
    text.push('\n');
    text
}

/// The exit status a file's notes give.
fn status_of(notes: &[Note]) -> u8 {
    if notes.iter().any(|note| matches!(note, Note::Syntax { .. })) {
        EXIT_NOT_TOML
    } else if notes
        .iter()
        .any(|note| matches!(note, Note::Unreadable { .. }))
    {
        EXIT_UNREADABLE
    } else {
        u8::from(notes.iter().any(Note::is_warning))
    }
}

/// What a value is, in a note's words, to tell a type mistake from a range
/// one: `found` is the text of the value, `allowed` the key's own words.
fn type_hint(found: &str, allowed: &str) -> Option<String> {
    let found_kind = if found.starts_with(['"', '\'']) {
        "text in quotes"
    } else if found == "true" || found == "false" {
        "true or false"
    } else if found.parse::<f64>().is_ok() {
        "a number"
    } else {
        return None;
    };
    let expected = if allowed.starts_with('"') {
        "text in quotes"
    } else if allowed.starts_with("true") {
        "true or false"
    } else {
        "a number"
    };
    (found_kind != expected).then(|| format!(" ({found_kind}, where {expected} is expected)"))
}

/// One row of `--check`: the line, the name, what became of it.
fn row(note: &Note) -> Option<(usize, String, String)> {
    let line = note.line();
    Some(match note {
        Note::Unknown { key, .. } => (line, key.clone(), "ignored: unknown key".into()),
        Note::OtherStack { key, .. } => {
            (line, key.clone(), "used by the libcamera stack only".into())
        }
        Note::Table { header, .. } => (
            line,
            header.clone(),
            "ignored: a table; this file holds flat keys".into(),
        ),
        Note::Dotted { key, .. } => (
            line,
            key.clone(),
            "ignored: a dotted name; this file holds flat keys".into(),
        ),
        Note::Value { key, found, .. } => {
            let hint = type_hint(found, key.allowed()).unwrap_or_default();
            (
                line,
                key.name().to_owned(),
                format!("ignored: {found} is not {}{hint}", key.allowed()),
            )
        }
        Note::PresetChained { .. } => (
            line,
            "preset".into(),
            "ignored: a preset cannot name another preset".into(),
        ),
        Note::PresetText {
            key,
            found,
            allowed,
            ..
        } => (
            line,
            (*key).to_owned(),
            format!("ignored: {found} is not {allowed}"),
        ),
        Note::Alias {
            alias,
            key,
            found: Some(found),
            ..
        } => (
            line,
            (*alias).to_owned(),
            format!(
                "ignored: {found} is not {} (another name of {})",
                key.allowed(),
                key.name()
            ),
        ),
        Note::Alias {
            alias,
            key,
            found: None,
            ..
        } => (
            line,
            (*alias).to_owned(),
            format!("ignored: this file sets {}, which wins", key.name()),
        ),
        Note::Migrated {
            key,
            found,
            read_as,
            ..
        } => (
            line,
            key.name().to_owned(),
            format!("read as {read_as}: {found} is the old on/off form"),
        ),
        Note::NotInPreset { key, .. } => (
            line,
            key.name().to_owned(),
            "ignored: a preset cannot set it".into(),
        ),
        Note::SensorLevel { key, why, .. } => (
            line,
            key.name().to_owned(),
            format!("ignored: {}", why.why()),
        ),
        Note::Syntax { .. }
        | Note::Unreadable { .. }
        | Note::Sensor { .. }
        | Note::PresetName { .. }
        | Note::PresetMissing { .. }
        | Note::PresetOtherSensor { .. } => return None,
    })
}

/// Checks one file: the text to print and the exit status.
pub fn check(file: &Path, home: Option<&Path>) -> (String, u8) {
    // `read_file` takes a missing file for an empty level; to the person
    // who names it, it is a file that cannot be read.
    if !file.exists() {
        let place = tilde(&file.display().to_string(), home);
        return (
            format!("{place}: not read (no such file)\n"),
            EXIT_UNREADABLE,
        );
    }
    let in_sensors = file
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|dir| dir == tuning::DIR)
        && file.extension().is_some_and(|ext| ext == "toml");
    if in_sensors {
        return check_sensor_file(file, home);
    }
    let in_presets = file
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|dir| dir == config::preset::DIR_NAME);
    // A file in a folder named `sensor-defaults` is read as the sensor
    // level, so a key that level refuses is told here as the camera tells it.
    let in_sensor_defaults = file
        .parent()
        .and_then(Path::file_name)
        .is_some_and(|dir| dir == config::SENSOR_DEFAULTS_DIR);
    let preset = in_presets.then(|| config::preset::read_file(Source::User, file));
    let layer = match &preset {
        Some(preset) => preset.layer.clone(),
        None if in_sensor_defaults => config::read_file(Source::Sensor, file),
        None => config::read_file(Source::User, file),
    };
    let status = status_of(&layer.notes);
    if let Some(whole) = layer.notes.iter().find(|note| note.is_whole_file()) {
        return (format!("{}\n", tilde(&whole.to_string(), home)), status);
    }
    // A note about the whole file but no line (a preset file's name) comes
    // first, as it is.
    let mut text = String::new();
    for note in layer.notes.iter().filter(|note| note.line() == 0) {
        let _ = writeln!(text, "{}", tilde(&note.to_string(), home));
    }
    let mut rows: Vec<(usize, String, String)> = layer.notes.iter().filter_map(row).collect();
    for key in Key::ALL {
        // A line read in an old form has its row already.
        let migrated = |line: usize| {
            rows.iter()
                .any(|(at, name, _)| *at == line && name == key.name())
        };
        if let Some(line) = layer.line_of(key).filter(|line| !migrated(*line)) {
            rows.push((line, key.name().to_owned(), "ok".into()));
        }
    }
    for name in config::preset::INFO_KEYS {
        if let Some(own) = preset.as_ref().and_then(|preset| preset.info.get(name)) {
            rows.push((own.line, name.to_owned(), "ok".into()));
        }
    }
    rows.sort_by_key(|(line, ..)| *line);
    if rows.is_empty() {
        let place = tilde(&file.display().to_string(), home);
        let _ = writeln!(text, "{place}: no setting in this file");
        return (text, status);
    }
    let line_width = rows
        .iter()
        .map(|(line, ..)| line.to_string().len())
        .max()
        .unwrap_or(1);
    let name_width = rows
        .iter()
        .map(|(_, name, _)| name.chars().count() + 2)
        .max()
        .unwrap_or(0)
        .max(KEY_WIDTH);
    for (line, name, what) in rows {
        let _ = writeln!(text, "{line:<line_width$}  {name:<name_width$}{what}");
    }
    (text, status)
}

/// Checks a per-sensor file by the daemon's reader of those files: each
/// note by line, with the statuses of [`check`]. That reader keeps no line
/// for a good key, so a clean file gets one line.
fn check_sensor_file(file: &Path, home: Option<&Path>) -> (String, u8) {
    let layer = tuning::read_file(file);
    let place = tilde(&file.display().to_string(), home);
    let mut text = String::new();
    if layer.ignored_whole() {
        // Read but not UTF-8 or not TOML; else not read at all (too large,
        // or refused).
        let read = std::fs::metadata(file).is_ok_and(|meta| meta.len() <= tuning::MAX_BYTES)
            && std::fs::File::open(file).is_ok();
        for note in layer.notes.iter().filter(|note| note.is_whole_file()) {
            let _ = writeln!(text, "{}", tilde(&note.to_string(), home));
        }
        let status = if read { EXIT_NOT_TOML } else { EXIT_UNREADABLE };
        return (text, status);
    }
    if layer.notes.is_empty() {
        if layer.is_empty() {
            let _ = writeln!(text, "{place}: no setting in this file");
        } else {
            let _ = writeln!(text, "{place}: every key is good (a per-sensor file)");
        }
        return (text, 0);
    }
    let width = layer
        .notes
        .iter()
        .map(|note| note.line.to_string().len())
        .max()
        .unwrap_or(1);
    for note in &layer.notes {
        let _ = writeln!(text, "{:<width$}  {}", note.line, note.message);
    }
    (text, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_type_mistake_is_told_from_a_range_one() {
        let text = "\"auto\", \"50\", \"60\" or \"off\"";
        assert_eq!(
            type_hint("50", text).as_deref(),
            Some(" (a number, where text in quotes is expected)")
        );
        assert_eq!(
            type_hint("\"yes\"", "true or false").as_deref(),
            Some(" (text in quotes, where true or false is expected)")
        );
        assert_eq!(type_hint("3", "a number from -2 to 2"), None);
        assert_eq!(type_hint("\"full\"", text), None);
        assert_eq!(type_hint("light", text), None);
    }

    #[test]
    fn the_home_folder_is_a_tilde() {
        let home = Some(Path::new("/home/ann"));
        assert_eq!(tilde("/home/ann/.config/x:3: y", home), "~/.config/x:3: y");
        assert_eq!(tilde("/home/anna/x", home), "/home/anna/x");
        assert_eq!(tilde("/etc/x", home), "/etc/x");
        assert_eq!(tilde("/home/ann/x", None), "/home/ann/x");
    }

    #[test]
    fn the_command_line_names_one_thing() {
        let installed = || Folders {
            shipped: Some("/s".into()),
            machine: "/m".into(),
            user: None,
        };
        let args = |list: &[&str]| list.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>();
        let parsed = |list: &[&str]| parse(args(list).into_iter(), installed());
        assert_eq!(
            parsed(&["--check", "/f"]),
            Ok(Request::Check { file: "/f".into() })
        );
        assert!(matches!(
            parsed(&["--json", "--config-dir", "/c"]),
            Ok(Request::Show { json: true, folders, .. }) if folders.machine == Path::new("/c")
        ));
        assert!(parsed(&["--check"]).is_err());
        assert!(parsed(&["--check", "/f", "--json"]).is_err());
        assert!(parsed(&["--check", "/f", "--sensor", "ov02e10"]).is_err());
        assert!(parsed(&["--bogus"]).is_err());
    }

    #[test]
    fn the_sensor_comes_from_the_flag_or_the_served_file_only_with_the_installed_folders() {
        let installed = || Folders {
            shipped: Some("/s".into()),
            machine: "/m".into(),
            user: None,
        };
        let args = |list: &[&str]| list.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>();
        let sensor_of = |list: &[&str]| match parse(args(list).into_iter(), installed()) {
            Ok(Request::Show { sensor, .. }) => sensor,
            other => panic!("{other:?}"),
        };
        // The installed folders and no flag: the camera the daemon serves.
        assert_eq!(sensor_of(&[]), SensorPick::Served);
        assert_eq!(sensor_of(&["--json"]), SensorPick::Served);
        // A folder named, no sensor: the common levels alone.
        assert_eq!(sensor_of(&["--data-dir", "/d"]), SensorPick::None);
        assert_eq!(sensor_of(&["--config-dir", "/c"]), SensorPick::None);
        assert_eq!(
            sensor_of(&["--data-dir", "/d", "--config-dir", "/c"]),
            SensorPick::None
        );
        // The flag wins over everything, with or without folders.
        let named = || SensorPick::Named("ov02e10".into());
        assert_eq!(sensor_of(&["--sensor", "ov02e10"]), named());
        assert_eq!(
            sensor_of(&["--data-dir", "/d", "--sensor", "ov02e10"]),
            named()
        );
        assert_eq!(
            sensor_of(&["--sensor", "ov02e10", "--config-dir", "/c", "--json"]),
            named()
        );
        // No Folders field holds it: the folders are the same ones.
        assert!(matches!(
            parse(args(&["--sensor", "ov02e10"]).into_iter(), installed()),
            Ok(Request::Show { folders, .. }) if folders == installed()
        ));
        // A value that is no sensor name is refused, never made a path.
        for bad in ["", "../x", "OV02E10", "a/b", "-x"] {
            assert!(
                parse(args(&["--sensor", bad]).into_iter(), installed()).is_err(),
                "{bad:?}"
            );
        }
        assert!(parse(args(&["--sensor"]).into_iter(), installed()).is_err());
    }

    #[test]
    fn a_sensor_level_row_of_check_says_why_it_is_ignored() {
        let note = Note::SensorLevel {
            path: "ov02e10.toml".into(),
            line: 4,
            key: Key::Gain,
            why: config::SensorRefusal::ManualPose,
        };
        assert_eq!(
            row(&note),
            Some((
                4,
                "gain".to_owned(),
                "ignored: a manual pose is not a default".to_owned()
            ))
        );
        assert_eq!(status_of(&[note]), 1);
    }
}
