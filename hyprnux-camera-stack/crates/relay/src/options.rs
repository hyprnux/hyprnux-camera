//! The user's settings level (TREATMENT.md 4.3, PARITY B.6 and G.2), in
//! ~/.config/hyprnux/camera/: `config.toml`, the user's presets in
//! `presets/` and the per-sensor file `sensors/<sensor>.toml`, read with the
//! sensor crate's readers at each stream open and again when the folder
//! changes (the relay watches it by inotify, PARITY C.1). What goes to the
//! daemon, in OpenStream and in SetOptions (protocol 1.1):
//!
//! - the good keys of `config.toml`, which the daemon reads again with the
//!   same reader;
//! - the preset the three levels' `config.toml` pick, when the user's
//!   `presets/` holds it (the daemon reads the shipped and machine ones
//!   itself): its good keys and its `sensor` line, at most 1024 bytes;
//! - the text of `sensors/<sensor>.toml` for the camera's sensor, checked
//!   with the daemon's reader first, at most 4096 bytes.
//!
//! The preset and the sensor text go on a 1.1 connection only (the flow
//! drops them for a 1.0 daemon).
//!
//! Each note is one journal line here. A file that is not TOML, or cannot
//! be read, keeps its last good content.

use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_proto::{SensorName, SensorText, StreamOptions, UserPreset};
use hyprnux_camera_stack_sensor::config::{self, preset, Folders, Layer, Preset, Source};
use hyprnux_camera_stack_sensor::tuning;

/// What the relay's journal lines start with.
const LOG: &str = "hyprnux-camera-stack-relay";

/// The kinds of file a change of the watched folders counts for.
pub const WATCHED_KINDS: &[&str] = &["toml"];

/// The user's files and the last good read of each.
#[derive(Debug, Default)]
pub struct UserSettings {
    /// The three levels' folders; `None`, or no user folder: no user level
    /// (no home, or a test).
    folders: Option<Folders>,
    last: Option<Layer>,
    /// The user's presets and sensor files, by path.
    presets: HashMap<PathBuf, Preset>,
    sensors: HashMap<PathBuf, String>,
}

impl UserSettings {
    /// The installed places: `/usr/share` and `/etc` for the levels that
    /// pick a preset, the user's folder under `$XDG_CONFIG_HOME` or
    /// `~/.config`.
    pub fn installed() -> Self {
        Self::at(Some(Folders::installed()))
    }

    /// The levels in `folders`, if any.
    pub fn at(folders: Option<Folders>) -> Self {
        Self {
            folders,
            ..Self::default()
        }
    }

    /// The user's folders the relay watches (PARITY C.1): the folder, its
    /// `presets/` and its `sensors/`.
    pub fn watched(&self) -> Vec<PathBuf> {
        let Some(dir) = self.user_dir() else {
            return Vec::new();
        };
        vec![
            dir.to_path_buf(),
            dir.join(preset::DIR_NAME),
            dir.join(tuning::DIR),
        ]
    }

    fn user_dir(&self) -> Option<&Path> {
        self.folders.as_ref()?.user.as_deref()
    }

    /// Reads the user's files now: the stream's options for a camera whose
    /// sensor is `sensor` (none: no sensor file is sent).
    pub fn options(&mut self, sensor: Option<&SensorName>) -> StreamOptions {
        let Some(folders) = self.folders.clone() else {
            return StreamOptions::default();
        };
        let Some(dir) = folders.user.as_deref() else {
            return StreamOptions::default();
        };
        let path = dir.join(config::FILE_NAME);
        let layer = read(&path, self.last.as_ref());
        if !layer.ignored_whole() {
            self.last = Some(layer.clone());
        }
        // At most 37 lines (every key but min-size), none near 50 bytes
        // even with a long number: far below the 2048-byte bound.
        let keys = StreamOptions::new(layer.to_toml()).unwrap_or_else(|_| {
            eprintln!("{LOG}: settings: {}: too many keys to send", path.display());
            StreamOptions::default()
        });
        let preset = self.preset(&folders, layer);
        let sensor = sensor.and_then(|sensor| self.sensor_text(dir, sensor));
        keys.with_preset(preset).with_sensor(sensor)
    }

    /// The preset the three levels pick, when the user's folder holds it.
    fn preset(&mut self, folders: &Folders, user: Layer) -> Option<UserPreset> {
        // The other levels' notes are the daemon's to log.
        let mut layers = Vec::with_capacity(3);
        if let Some(dir) = &folders.shipped {
            layers.push(config::read_file(
                Source::Shipped,
                &dir.join(config::FILE_NAME),
            ));
        }
        layers.push(config::read_file(
            Source::Machine,
            &folders.machine.join(config::FILE_NAME),
        ));
        layers.push(user);
        let wanted = preset::wanted(&layers)?;
        let (source, path) = folders.presets().find(wanted.name)?;
        if source != Source::User {
            return None;
        }
        let read = preset::read_file(source, &path).or_last_good(self.presets.get(&path));
        for note in &read.layer.notes {
            eprintln!("{LOG}: settings: {note}");
        }
        if !read.layer.ignored_whole() {
            self.presets.insert(path.clone(), read.clone());
        }
        let mut text = read.layer.to_toml();
        if let Some(sensor) = &read.info.sensor {
            text.push_str("sensor = ");
            text.push_str(&toml_string(&sensor.text));
            text.push('\n');
        }
        UserPreset::new(&wanted.name.to_string(), text)
            .inspect_err(|_| {
                eprintln!(
                    "{LOG}: settings: {}: over {} bytes of keys, not sent",
                    path.display(),
                    UserPreset::MAX_BYTES
                );
            })
            .ok()
    }

    /// The text of `<dir>/sensors/<sensor>.toml` when the daemon's reader
    /// takes it; a file it ignores whole, or over 4096 bytes, keeps its
    /// last good text. A file that is gone sends nothing.
    fn sensor_text(&mut self, dir: &Path, sensor: &SensorName) -> Option<SensorText> {
        let path = dir
            .join(tuning::DIR)
            .join(tuning::file_name(sensor.as_str()));
        let last = |sensors: &HashMap<PathBuf, String>| {
            sensors
                .get(&path)
                .and_then(|text| SensorText::new(text.clone()).ok())
        };
        let mut bytes = Vec::new();
        let read = std::fs::File::open(&path).and_then(|file| {
            file.take(SensorText::MAX_BYTES as u64 + 1)
                .read_to_end(&mut bytes)
        });
        match read {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                self.sensors.remove(&path);
                return None;
            }
            Err(error) => {
                eprintln!(
                    "{LOG}: sensor files: {}: not read ({error}); its last good version stays",
                    path.display()
                );
                return last(&self.sensors);
            }
        }
        if bytes.len() > SensorText::MAX_BYTES {
            eprintln!(
                "{LOG}: sensor files: {}: over the {} bytes the daemon takes; its last good \
                 version stays",
                path.display(),
                SensorText::MAX_BYTES
            );
            return last(&self.sensors);
        }
        let layer = tuning::read_layer(&path, &bytes);
        for note in &layer.notes {
            eprintln!("{LOG}: sensor files: {note}");
        }
        if layer.ignored_whole() {
            return last(&self.sensors);
        }
        // Read as TOML: UTF-8.
        let text = String::from_utf8(bytes).ok()?;
        self.sensors.insert(path, text.clone());
        SensorText::new(text).ok()
    }
}

fn read(path: &Path, last: Option<&Layer>) -> Layer {
    let layer = config::read_file(Source::User, path).or_last_good(last);
    for note in &layer.notes {
        eprintln!("{LOG}: settings: {note}");
    }
    layer
}

/// `text` as a TOML basic string.
fn toml_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for c in text.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => out.push_str(&format!("\\u{:04X}", u32::from(c))),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// The three levels under one fresh folder: `shipped/`, `machine/`,
    /// `user/`.
    fn levels(name: &str) -> (PathBuf, Folders) {
        let root = fresh(name);
        let folders = Folders {
            shipped: Some(root.join("shipped")),
            machine: root.join("machine"),
            user: Some(root.join("user")),
        };
        for dir in [&root.join("shipped"), &folders.machine, &root.join("user")] {
            std::fs::create_dir_all(dir).unwrap();
        }
        (root.join("user"), folders)
    }

    #[test]
    fn the_good_keys_go_and_a_broken_file_keeps_its_last_good() {
        let (dir, folders) = levels("relay-options");
        let path = dir.join(config::FILE_NAME);
        let mut user = UserSettings::at(Some(folders.clone()));
        assert_eq!(user.options(None), StreamOptions::default());
        std::fs::write(
            &path,
            "# Mine.\nbrightness = 0.5\ncontrst = 1\nflicker = \"60\"\n[camera]\n",
        )
        .unwrap();
        let sent = user.options(None);
        assert_eq!(sent.as_str(), "brightness = 0.5\nflicker = \"60\"\n");
        // The daemon reads it again with the same reader: no note.
        let again =
            config::read_layer(Source::User, Path::new("options"), sent.as_str().as_bytes());
        assert!(again.notes.is_empty());
        std::fs::write(&path, "brightness = 0.5\nflicker = 60hz\n").unwrap();
        assert_eq!(user.options(None), sent);
        assert_eq!(
            UserSettings::at(Some(folders)).options(None),
            StreamOptions::default()
        );
        assert_eq!(
            UserSettings::at(None).options(None),
            StreamOptions::default()
        );
        assert_eq!(UserSettings::at(None).watched(), Vec::<PathBuf>::new());
    }

    /// The preset goes when the levels pick one of the user's own, with its
    /// `sensor` line; one of the machine's is the daemon's to read.
    #[test]
    fn the_users_own_preset_goes_with_its_sensor() {
        let (dir, folders) = levels("relay-presets");
        let mut user = UserSettings::at(Some(folders.clone()));
        std::fs::create_dir_all(folders.machine.join("presets")).unwrap();
        std::fs::write(folders.machine.join("config.toml"), "preset = \"night\"\n").unwrap();
        std::fs::write(
            folders.machine.join("presets/night.toml"),
            "contrast = 1.2\n",
        )
        .unwrap();
        assert!(user.options(None).preset().is_none());

        std::fs::create_dir_all(dir.join("presets")).unwrap();
        std::fs::write(
            dir.join("presets/night.toml"),
            "label = \"Night\"\nsensor = \"ov08x40\"\ncontrast = 1.4\nx = 1\n",
        )
        .unwrap();
        let sent = user.options(None);
        let preset = sent.preset().unwrap();
        assert_eq!(preset.name(), "night");
        assert_eq!(preset.text(), "contrast = 1.4\nsensor = \"ov08x40\"\n");
        // The daemon's reader takes it whole, its sensor with it.
        let again = preset::read(
            Source::User,
            Path::new("night.toml"),
            preset.text().as_bytes(),
        );
        assert!(again.layer.notes.is_empty());
        assert_eq!(again.info.sensor.unwrap().text, "ov08x40");

        // Broken: its last good read goes.
        std::fs::write(dir.join("presets/night.toml"), "contrast = [\n").unwrap();
        assert_eq!(user.options(None).preset(), Some(preset));
        // The user's level picks another, of the machine's: none goes.
        std::fs::write(dir.join("config.toml"), "preset = \"none\"\n").unwrap();
        assert!(user.options(None).preset().is_none());
    }

    /// The sensor file goes as its text when the daemon's reader takes it.
    #[test]
    fn the_sensor_file_goes_as_text_with_its_last_good() {
        let (dir, folders) = levels("relay-sensors");
        let mut user = UserSettings::at(Some(folders));
        let sensor = SensorName::new("ov08x40").unwrap();
        assert!(user.options(Some(&sensor)).sensor().is_none());
        assert_eq!(
            user.watched(),
            [dir.clone(), dir.join("presets"), dir.join("sensors")]
        );
        std::fs::create_dir_all(dir.join("sensors")).unwrap();
        let path = dir.join("sensors/ov08x40.toml");
        let good = "ccm-fallback-kelvin = 4500\n";
        std::fs::write(&path, good).unwrap();
        let sent = user.options(Some(&sensor));
        assert_eq!(sent.sensor().unwrap().as_str(), good);
        assert!(user.options(None).sensor().is_none());
        // Not TOML, then over 4096 bytes: the last good text.
        std::fs::write(&path, "ccm-fallback-kelvin = [\n").unwrap();
        assert_eq!(user.options(Some(&sensor)).sensor().unwrap().as_str(), good);
        std::fs::write(&path, "#\n".repeat(SensorText::MAX_BYTES / 2 + 1)).unwrap();
        assert_eq!(user.options(Some(&sensor)).sensor().unwrap().as_str(), good);
        // Exactly 4096 bytes of comments is sent, as the page may write.
        let full = "#\n".repeat(SensorText::MAX_BYTES / 2);
        std::fs::write(&path, &full).unwrap();
        assert_eq!(user.options(Some(&sensor)).sensor().unwrap().as_str(), full);
        // Gone: nothing.
        std::fs::remove_file(&path).unwrap();
        assert!(user.options(Some(&sensor)).sensor().is_none());
    }

    /// The sensor crate and the protocol each hold the size limit of the
    /// user's sensor text (they do not depend on each other): this crate
    /// depends on both, so it is where a drift is caught.
    #[test]
    fn the_sensor_text_limit_is_the_same_in_the_protocol_and_the_readers() {
        assert_eq!(tuning::USER_MAX_BYTES, SensorText::MAX_BYTES);
    }

    #[test]
    fn strings_are_quoted_for_toml() {
        assert_eq!(toml_string("ov08x40"), "\"ov08x40\"");
        assert_eq!(toml_string("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000A\"");
    }
}
