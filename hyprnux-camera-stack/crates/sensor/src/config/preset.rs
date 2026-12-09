//! Presets: named sets of settings in `presets/<name>.toml`, picked with
//! the key `preset = "<name>"` of a `config.toml` (PARITY.md B).
//!
//! | Level, lowest first | Folder | Written by |
//! |---|---|---|
//! | shipped | `/usr/share/hyprnux/camera/presets/` | packages |
//! | machine | `/etc/hyprnux/camera/presets/` | the administrator |
//! | user | `$XDG_CONFIG_HOME/hyprnux/camera/presets/` | the person |
//!
//! A preset file has the form of `config.toml` and is read by the same
//! reader. It may set any key of `config.toml` but `preset` (a preset
//! names no other preset: [`Note::PresetChained`]), and three keys only a
//! preset has: `label` (the English name), `label-fr` (the French name)
//! and `sensor` (the preset then applies on that sensor only).
//!
//! A file of the same name in a higher folder replaces the lower one whole:
//! the two never merge key by key, so a preset stays one look.
//!
//! **Precedence** (PARITY.md B.5), key by key, lowest first: built in; each
//! level below L; the preset's keys; the lines of L's own file; each level
//! above L. L is the level whose `preset` line wins the ordinary merge of
//! that key; `preset = "none"` there means no preset. The preset's
//! [`Layer`] takes the rank (L, 0) and L's file the rank (L, 1)
//! ([`super::merge`]).
//!
//! A preset never stops the camera either:
//!
//! - missing, or broken with no last good content: one
//!   [`Note::PresetMissing`], and the settings apply without it;
//! - broken with a last good content: that content ([`Preset::or_last_good`]);
//! - made for another sensor: one [`Note::PresetOtherSensor`], not applied.

use std::fmt;
use std::path::{Path, PathBuf};

use super::{load, read_into, Key, Layer, Note, Source, Value};
use crate::units::Name;

/// The presets' folder, in each level's folder.
pub const DIR_NAME: &str = "presets";

/// A preset file's extension: other files of the folder are not read.
pub const EXTENSION: &str = "toml";

/// The value of `preset` that names no preset (the default).
pub const NONE: &str = "none";

/// The longest preset name, in bytes.
pub const NAME_MAX: usize = 48;

/// The longest `label` or `label-fr`, in characters.
pub const LABEL_MAX: usize = 64;

/// A preset's name: `[a-z0-9][a-z0-9.-]{0,47}`, never `none`. It is `Copy`
/// (a [`Value`] is), so it keeps its bytes inline.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PresetName {
    len: u8,
    bytes: [u8; NAME_MAX],
}

impl PresetName {
    /// The name, if `text` is one.
    pub fn new(text: &str) -> Option<PresetName> {
        let bytes = text.as_bytes();
        let first = bytes.first()?;
        let good = |b: &u8| b.is_ascii_lowercase() || b.is_ascii_digit();
        let fits = bytes.len() <= NAME_MAX
            && good(first)
            && bytes[1..]
                .iter()
                .all(|b| good(b) || *b == b'.' || *b == b'-');
        if !fits || text == NONE {
            return None;
        }
        let mut name = PresetName {
            len: bytes.len() as u8,
            bytes: [0; NAME_MAX],
        };
        name.bytes[..bytes.len()].copy_from_slice(bytes);
        Some(name)
    }

    pub fn as_str(&self) -> &str {
        // Only ASCII bytes are ever stored (`new`).
        std::str::from_utf8(&self.bytes[..usize::from(self.len)]).unwrap_or("")
    }

    /// Its file's name, `<name>.toml`.
    pub fn file_name(&self) -> String {
        format!("{}.{EXTENSION}", self.as_str())
    }

    /// The name a preset file's path gives: its stem, when the file ends in
    /// `.toml` and the stem is a name.
    pub fn of_path(path: &Path) -> Option<PresetName> {
        if path.extension()? != EXTENSION {
            return None;
        }
        PresetName::new(path.file_stem()?.to_str()?)
    }
}

impl fmt::Debug for PresetName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "PresetName({:?})", self.as_str())
    }
}

impl fmt::Display for PresetName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The `preset` key's words: a name, or `none`.
pub(super) fn from_word(word: &str) -> Option<Option<PresetName>> {
    if word == NONE {
        Some(None)
    } else {
        PresetName::new(word).map(Some)
    }
}

/// One text key of a preset, with its line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Text {
    pub text: String,
    pub line: usize,
}

/// The keys only a preset file has. Each is optional.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Info {
    /// `label`: the English name.
    pub label: Option<Text>,
    /// `label-fr`: the French name.
    pub label_fr: Option<Text>,
    /// `sensor`: the only sensor the preset applies on.
    pub sensor: Option<Text>,
}

/// The names of the keys only a preset has, in the order of [`Info`].
pub const INFO_KEYS: [&str; 3] = ["label", "label-fr", "sensor"];

impl Info {
    /// Checks and keeps the preset-only key `name` (`value` is its text,
    /// `None` for a value that is not text): `Ok(true)` when kept,
    /// `Ok(false)` when `name` is not one, and for a bad value, the key's
    /// name and what a good value is.
    pub(super) fn take(
        &mut self,
        name: &str,
        value: Option<&str>,
        line: usize,
    ) -> Result<bool, (&'static str, &'static str)> {
        const LABEL: &str = "text in quotes, 1 to 64 characters";
        const SENSOR: &str = "a sensor name in quotes, such as \"ov08x40\"";
        let (slot, key, allowed) = match name {
            "label" => (&mut self.label, INFO_KEYS[0], LABEL),
            "label-fr" => (&mut self.label_fr, INFO_KEYS[1], LABEL),
            "sensor" => (&mut self.sensor, INFO_KEYS[2], SENSOR),
            _ => return Ok(false),
        };
        let good = value.filter(|text| match key {
            "sensor" => Name::new(text).is_ok(),
            _ => {
                let chars = text.chars().count();
                (1..=LABEL_MAX).contains(&chars) && !text.chars().any(char::is_control)
            }
        });
        let text = good.ok_or((key, allowed))?;
        *slot = Some(Text {
            text: text.to_owned(),
            line,
        });
        Ok(true)
    }

    /// The text of the preset-only key `name`, with its line.
    pub fn get(&self, name: &str) -> Option<&Text> {
        match name {
            "label" => self.label.as_ref(),
            "label-fr" => self.label_fr.as_ref(),
            "sensor" => self.sensor.as_ref(),
            _ => None,
        }
    }
}

/// One preset file read: its keys as a [`Layer`] of the folder's level,
/// and its own keys.
#[derive(Debug, Clone, PartialEq)]
pub struct Preset {
    /// The name its path gives, `None` for a path that is not a preset
    /// file's (a [`Note::PresetName`] then says so).
    pub name: Option<PresetName>,
    pub layer: Layer,
    pub info: Info,
}

impl Preset {
    /// This read, or when the whole file was ignored, `last`'s keys and
    /// text (the last good read of the same file) with this read's notes,
    /// by the rule of [`Layer::or_last_good`].
    pub fn or_last_good(mut self, last: Option<&Preset>) -> Preset {
        if let Some(last) = last.filter(|_| self.layer.ignored_whole()) {
            self.info = last.info.clone();
        }
        self.layer = self.layer.or_last_good(last.map(|last| &last.layer));
        self
    }

    /// The name to show in `language` (`"fr"`, …): its label there, else
    /// the English label, else the file's name.
    pub fn label(&self, language: &str) -> String {
        let local = (language == "fr").then_some(&self.info.label_fr).cloned();
        local
            .flatten()
            .or_else(|| self.info.label.clone())
            .map(|text| text.text)
            .or_else(|| self.name.map(|name| name.to_string()))
            .unwrap_or_default()
    }
}

/// Reads one preset from its bytes, never refusing it; `source` is the
/// level of its folder and `path` names it.
pub fn read(source: Source, path: &Path, bytes: &[u8]) -> Preset {
    let mut layer = Layer::empty(source, path);
    let mut info = Info::default();
    read_into(&mut layer, bytes, Some(&mut info));
    let name = PresetName::of_path(path);
    if name.is_none() {
        layer.notes.insert(
            0,
            Note::PresetName {
                path: path.to_owned(),
            },
        );
    }
    layer.preset = name;
    Preset { name, layer, info }
}

/// Reads one preset file, by the rules of [`super::read_file`].
pub fn read_file(source: Source, path: &Path) -> Preset {
    match load(path) {
        Ok(Some(bytes)) => read(source, path, &bytes),
        Ok(None) => read(source, path, b""),
        Err(note) => {
            let mut preset = read(source, path, b"");
            preset.layer.notes.push(note);
            preset
        }
    }
}

/// The `presets/` folders, lowest level first.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shelves {
    pub folders: Vec<(Source, PathBuf)>,
}

impl Shelves {
    /// The file of preset `name`: the one in the highest folder that holds
    /// one, with that folder's level.
    pub fn find(&self, name: PresetName) -> Option<(Source, PathBuf)> {
        self.folders
            .iter()
            .rev()
            .map(|(source, dir)| (*source, dir.join(name.file_name())))
            .find(|(_, path)| path.exists())
    }

    /// Reads preset `name` from its folder ([`Shelves::find`]); `None` when
    /// no folder holds it.
    pub fn read(&self, name: PresetName) -> Option<Preset> {
        let (source, path) = self.find(name)?;
        Some(read_file(source, &path))
    }

    /// Every preset of the folders, by name, each from the highest folder
    /// that holds it. Only `<name>.toml` files with a good name count.
    pub fn list(&self) -> Vec<(PresetName, Source, PathBuf)> {
        let mut found: Vec<(PresetName, Source, PathBuf)> = Vec::new();
        for (source, dir) in &self.folders {
            let Ok(entries) = std::fs::read_dir(dir) else {
                continue;
            };
            for path in entries.flatten().map(|entry| entry.path()) {
                let Some(name) = PresetName::of_path(&path) else {
                    continue;
                };
                found.retain(|(other, ..)| *other != name);
                found.push((name, *source, path));
            }
        }
        found.sort_by_key(|(name, ..)| *name);
        found
    }
}

/// The preset a set of levels picks: the `preset` key that wins their
/// ordinary merge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Wanted {
    pub name: PresetName,
    /// L: the level whose file holds the winning `preset` line.
    pub level: Source,
    /// That file, and the line.
    pub path: PathBuf,
    pub line: usize,
}

/// The preset `layers` pick (their preset layers left out), if any: `None`
/// when no level names one, or when the winning line is `"none"`.
pub fn wanted(layers: &[Layer]) -> Option<Wanted> {
    let mut best: Option<&Layer> = None;
    for layer in layers.iter().filter(|layer| !layer.is_preset()) {
        if layer.get(Key::Preset).is_some() && best.is_none_or(|best| layer.source >= best.source) {
            best = Some(layer);
        }
    }
    let layer = best?;
    let Some(Value::Preset(Some(name))) = layer.get(Key::Preset) else {
        return None;
    };
    Some(Wanted {
        name,
        level: layer.source,
        path: layer.path.clone(),
        line: layer.line_of(Key::Preset).unwrap_or(0),
    })
}

/// The layer the preset that `layers` pick adds to their merge, or `None`
/// when they pick none. `preset` is that preset's file as read (`None`
/// when no folder holds it); `sensor` is the camera's sensor, `None` when
/// the caller does not know it (a preset for one sensor then applies).
///
/// The layer has the level L of [`Wanted`] and ranks under L's file. It
/// holds the preset's keys and the preset file's notes; when the preset
/// does not apply, no key and the note that says why.
pub fn layer(layers: &[Layer], preset: Option<&Preset>, sensor: Option<&str>) -> Option<Layer> {
    let wanted = wanted(layers)?;
    let mut out = Layer::empty(wanted.level, &wanted.path);
    out.preset = Some(wanted.name);
    let missing = Note::PresetMissing {
        path: wanted.path.clone(),
        line: wanted.line,
        name: wanted.name.to_string(),
    };
    let Some(preset) = preset.filter(|preset| preset.name == Some(wanted.name)) else {
        out.notes.push(missing);
        return Some(out);
    };
    out.path = preset.layer.path.clone();
    out.notes = preset.layer.notes.clone();
    if preset.layer.is_empty() && preset.layer.ignored_whole() {
        out.notes.push(missing);
        return Some(out);
    }
    if let (Some(made_for), Some(sensor)) = (&preset.info.sensor, sensor) {
        if made_for.text != sensor {
            out.notes.push(Note::PresetOtherSensor {
                path: preset.layer.path.clone(),
                name: wanted.name.to_string(),
                sensor: made_for.text.clone(),
                camera: sensor.to_owned(),
            });
            return Some(out);
        }
    }
    out.values = preset.layer.values;
    out.lines = preset.layer.lines;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::super::{merge, read_layer, Contrast, Saturation};
    use super::*;

    fn file(source: Source, text: &str) -> Layer {
        read_layer(source, Path::new("config.toml"), text.as_bytes())
    }

    fn preset(source: Source, name: &str, text: &str) -> Preset {
        read(
            source,
            &PathBuf::from(format!("{name}.toml")),
            text.as_bytes(),
        )
    }

    fn contrast(value: f64) -> Value {
        Value::Contrast(Contrast::new(value).unwrap_or(Contrast::NEUTRAL))
    }

    /// A fresh test folder (never /tmp when the run names its own).
    fn folder(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("preset-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn names_follow_the_pattern_and_none_is_reserved() {
        for good in [
            "a",
            "0",
            "contrast-1.15",
            "faithful",
            "v1-2",
            &"x".repeat(48),
        ] {
            assert_eq!(
                PresetName::new(good).map(|n| n.to_string()),
                Some(good.to_owned())
            );
        }
        for bad in [
            "",
            "none",
            "-a",
            ".a",
            "A",
            "a b",
            "a_b",
            "é",
            &"x".repeat(49),
        ] {
            assert_eq!(PresetName::new(bad), None, "{bad:?}");
        }
        assert_eq!(
            PresetName::of_path(Path::new("/x/presets/bureau.toml")).map(|n| n.to_string()),
            Some("bureau".into())
        );
        assert_eq!(PresetName::of_path(Path::new("/x/bureau.yaml")), None);
        assert_eq!(PresetName::of_path(Path::new("/x/none.toml")), None);
    }

    #[test]
    fn a_preset_reads_its_own_keys_and_ignores_a_preset_line() {
        let text =
            "# Mine.\nlabel = \"Bureau\"\nlabel-fr = \"Bureau (fr)\"\nsensor = \"ov08x40\"\n\
                    contrast = 1.1\npreset = \"other\"\nlabel-de = \"x\"\n";
        let p = preset(Source::User, "bureau", text);
        assert_eq!(p.name.map(|n| n.to_string()), Some("bureau".into()));
        assert_eq!(p.layer.get(Key::Contrast), Some(contrast(1.1)));
        assert_eq!(p.layer.get(Key::Preset), None);
        assert_eq!(
            p.info.label,
            Some(Text {
                text: "Bureau".into(),
                line: 2
            })
        );
        assert_eq!(p.info.label_fr.as_ref().map(|t| t.line), Some(3));
        assert_eq!(
            p.info.sensor.as_ref().map(|t| t.text.as_str()),
            Some("ov08x40")
        );
        assert_eq!(
            p.layer.notes,
            vec![
                Note::PresetChained {
                    path: "bureau.toml".into(),
                    line: 6
                },
                Note::Unknown {
                    path: "bureau.toml".into(),
                    line: 7,
                    key: "label-de".into()
                },
            ]
        );
        assert_eq!(p.label("fr"), "Bureau (fr)");
        assert_eq!(p.label("de"), "Bureau");
        // A bad text is ignored with a note naming what is allowed.
        let bad = preset(
            Source::User,
            "b",
            "label = 3\nsensor = \"OV 8\"\nlabel-fr = \"\"\n",
        );
        assert_eq!(bad.info, Info::default());
        let lines: Vec<(usize, String)> = bad
            .layer
            .notes
            .iter()
            .map(|n| (n.line(), n.to_string()))
            .collect();
        assert_eq!(lines.len(), 3);
        assert_eq!(
            lines[0].1,
            "b.toml:1: label = 3 is not text in quotes, 1 to 64 characters, ignored"
        );
        assert!(lines[1].1.contains("sensor name"), "{}", lines[1].1);
        assert_eq!(bad.label("en"), "b");
        // In a config.toml, the three keys are unknown keys.
        let config = file(Source::User, "label = \"x\"\nsensor = \"ov08x40\"\n");
        assert!(config
            .notes
            .iter()
            .all(|note| matches!(note, Note::Unknown { .. })));
        assert_eq!(config.notes.len(), 2);
    }

    #[test]
    fn a_path_that_is_not_a_presets_name_is_said() {
        let p = read(Source::User, Path::new("My look.toml"), b"contrast = 1.2\n");
        assert_eq!(p.name, None);
        assert!(matches!(
            p.layer.notes.as_slice(),
            [Note::PresetName { .. }]
        ));
        assert!(p.layer.notes[0].is_warning());
    }

    /// The precedence table of PARITY.md B.5, for one key: every level
    /// gives nothing, a `contrast` line, a `preset` line or both, and the
    /// preset sets `contrast` too. The model ranks (level, 0) for the
    /// preset of L and (level, 1) for each level's own line.
    #[test]
    fn the_precedence_table() {
        let levels = [Source::Shipped, Source::Machine, Source::User];
        let line_value = [1.2, 1.4, 1.6];
        let preset_value = 0.5;
        let shipped_preset = preset(Source::Shipped, "p", "contrast = 0.5\n");
        let mut cases = 0;
        for choice in 0..64u32 {
            let pick = |i: usize| (choice >> (2 * i)) & 3;
            let layers: Vec<Layer> = (0..3)
                .map(|i| {
                    let mut text = String::new();
                    if pick(i) & 1 != 0 {
                        text.push_str(&format!("contrast = {}\n", line_value[i]));
                    }
                    if pick(i) & 2 != 0 {
                        text.push_str("preset = \"p\"\n");
                    }
                    file(levels[i], &text)
                })
                .collect();
            // The model.
            let top_preset = (0..3).rev().find(|&i| pick(i) & 2 != 0);
            let mut ranked: Vec<((Source, u8), f64, bool)> = (0..3)
                .filter(|&i| pick(i) & 1 != 0)
                .map(|i| ((levels[i], 1), line_value[i], false))
                .collect();
            if let Some(l) = top_preset {
                ranked.push(((levels[l], 0), preset_value, true));
            }
            let want = ranked
                .iter()
                .max_by_key(|(rank, ..)| *rank)
                .map_or((1.0, Source::BuiltIn, false), |(rank, value, from)| {
                    (*value, rank.0, *from)
                });
            // The code.
            let mut all = layers.clone();
            all.extend(layer(&layers, Some(&shipped_preset), None));
            for order in 0..2 {
                if order == 1 {
                    all.reverse();
                }
                let effective = merge(&all);
                assert_eq!(
                    (
                        effective.value(Key::Contrast),
                        effective.source(Key::Contrast),
                        effective.from_preset(Key::Contrast)
                    ),
                    (contrast(want.0), want.1, want.2),
                    "levels {:06b}",
                    choice
                );
                assert_eq!(
                    effective.preset().map(|n| n.to_string()),
                    top_preset.map(|_| "p".to_owned())
                );
                cases += 1;
            }
        }
        assert_eq!(cases, 128);
    }

    #[test]
    fn the_examples_of_the_plan() {
        let bureau = preset(
            Source::User,
            "bureau",
            "label = \"Bureau\"\ncontrast = 1.1\nsaturation = 1.15\ngamma = 2.4\nbrightness = 0.5\n",
        );
        // /etc names bureau and sets contrast = 1.05: the 1.05 wins.
        let layers = vec![
            file(Source::Shipped, "contrast = 1\nsaturation = 1\n"),
            file(Source::Machine, "preset = \"bureau\"\ncontrast = 1.05\n"),
        ];
        let mut all = layers.clone();
        all.extend(layer(&layers, Some(&bureau), None));
        let effective = merge(&all);
        assert_eq!(effective.value(Key::Contrast), contrast(1.05));
        assert_eq!(effective.source(Key::Contrast), Source::Machine);
        assert!(!effective.from_preset(Key::Contrast));
        // The preset beats the shipped saturation, at the machine's level.
        assert_eq!(
            effective.value(Key::Saturation),
            Value::Saturation(Saturation::new(1.15).unwrap())
        );
        assert_eq!(effective.source(Key::Saturation), Source::Machine);
        assert!(effective.from_preset(Key::Saturation));
        // The user writes preset = "none": no preset, even if /etc names one.
        let mut layers = layers;
        layers.push(file(Source::User, "preset = \"none\"\n"));
        assert_eq!(wanted(&layers), None);
        assert_eq!(layer(&layers, Some(&bureau), None), None);
        let effective = merge(&layers);
        assert_eq!(
            effective.value(Key::Saturation),
            Value::Saturation(Saturation::NEUTRAL)
        );
        assert_eq!(effective.value(Key::Preset), Value::Preset(None));
        assert_eq!(effective.source(Key::Preset), Source::User);
        assert_eq!(effective.preset(), None);
        // B.4: the user picks contrast-1.15 and overrides two keys.
        let c115 = preset(Source::Shipped, "contrast-1.15", "contrast = 1.15\n");
        let layers = vec![
            file(Source::Shipped, "brightness = 0.75\ncontrast = 1\n"),
            file(
                Source::User,
                "preset = \"contrast-1.15\"\nsaturation = 1.1\nbrightness = 0.5\n",
            ),
        ];
        let mut all = layers.clone();
        all.extend(layer(&layers, Some(&c115), None));
        let effective = merge(&all);
        assert_eq!(effective.value(Key::Contrast), contrast(1.15));
        assert!(effective.from_preset(Key::Contrast));
        assert_eq!(effective.value(Key::Brightness).to_string(), "0.5");
        assert_eq!(effective.value(Key::Saturation).to_string(), "1.1");
        assert_eq!(effective.settings.contrast.get(), 1.15);
        assert_eq!(effective.source(Key::Gamma), Source::BuiltIn);
    }

    #[test]
    fn a_missing_broken_or_other_sensor_preset_does_not_apply() {
        let layers = vec![file(Source::User, "preset = \"gone\"\nsaturation = 2\n")];
        let plain = merge(&layers);
        // Missing: one note, and the keys apply alone.
        let added = layer(&layers, None, Some("ov08x40")).unwrap();
        assert!(added.is_empty());
        assert_eq!(
            added.notes,
            vec![Note::PresetMissing {
                path: "config.toml".into(),
                line: 1,
                name: "gone".into()
            }]
        );
        assert!(added.notes[0].to_string().contains("\"gone\""));
        let effective = merge(&[layers[0].clone(), added]);
        assert_eq!(effective.settings, plain.settings);
        assert_eq!(effective.preset(), None);
        // A file of another name is not this preset.
        let other = preset(Source::User, "other", "contrast = 2\n");
        let added = layer(&layers, Some(&other), None).unwrap();
        assert!(added.is_empty());
        assert!(matches!(
            added.notes.as_slice(),
            [Note::PresetMissing { .. }]
        ));
        // Broken, with no last good content: missing, with the parser's note.
        let broken = preset(Source::User, "gone", "contrast = high\n");
        let first = broken.clone().or_last_good(None);
        let added = layer(&layers, Some(&first), None).unwrap();
        assert!(added.is_empty());
        assert!(matches!(
            added.notes.as_slice(),
            [Note::Syntax { .. }, Note::PresetMissing { .. }]
        ));
        // Broken, with a last good content: that content.
        let good = preset(Source::User, "gone", "label = \"G\"\ncontrast = 1.5\n");
        let kept = broken.or_last_good(Some(&good));
        assert_eq!(kept.info, good.info);
        let added = layer(&layers, Some(&kept), None).unwrap();
        assert_eq!(added.get(Key::Contrast), Some(contrast(1.5)));
        assert!(matches!(added.notes.as_slice(), [Note::Syntax { .. }]));
        assert_eq!(
            merge(&[layers[0].clone(), added])
                .preset()
                .map(|n| n.to_string()),
            Some("gone".into())
        );
        // Made for another sensor: a note, not applied; on its sensor, or
        // where the sensor is not known, it applies.
        let made = preset(
            Source::Shipped,
            "gone",
            "sensor = \"ov08x40\"\ncontrast = 1.5\n",
        );
        let added = layer(&layers, Some(&made), Some("imx258")).unwrap();
        assert!(added.is_empty());
        let [note @ Note::PresetOtherSensor { .. }] = added.notes.as_slice() else {
            panic!("{:?}", added.notes)
        };
        assert!(note.to_string().contains("ov08x40") && note.to_string().contains("imx258"));
        for sensor in [Some("ov08x40"), None] {
            let added = layer(&layers, Some(&made), sensor).unwrap();
            assert_eq!(added.get(Key::Contrast), Some(contrast(1.5)));
            assert!(added.notes.is_empty());
        }
    }

    #[test]
    fn a_user_preset_beats_a_shipped_one_of_the_same_name_whole() {
        let base = folder("shelves");
        let dirs: Vec<(Source, PathBuf)> = ["usr", "etc", "home"]
            .iter()
            .zip([Source::Shipped, Source::Machine, Source::User])
            .map(|(dir, source)| (source, base.join(dir).join(DIR_NAME)))
            .collect();
        for (_, dir) in &dirs {
            std::fs::create_dir_all(dir).unwrap();
        }
        let write = |i: usize, name: &str, text: &str| {
            std::fs::write(dirs[i].1.join(name), text).unwrap();
        };
        write(
            0,
            "look.toml",
            "label = \"Shipped\"\ncontrast = 1.3\ngamma = 2.6\n",
        );
        write(2, "look.toml", "label = \"Mine\"\ncontrast = 1.1\n");
        write(0, "other.toml", "contrast = 0.9\n");
        write(1, "other.toml", "contrast = 0.8\n");
        write(0, "Bad Name.toml", "contrast = 0.9\n");
        write(0, "notes.txt", "contrast = 0.9\n");
        write(1, "none.toml", "contrast = 0.9\n");
        let shelves = Shelves {
            folders: dirs.clone(),
        };
        let name = |text: &str| PresetName::new(text).unwrap();
        let found = shelves.read(name("look")).unwrap();
        assert_eq!(found.layer.source, Source::User);
        assert_eq!(found.label("en"), "Mine");
        // Whole: the shipped gamma does not leak in.
        assert_eq!(found.layer.get(Key::Gamma), None);
        assert_eq!(found.layer.get(Key::Contrast), Some(contrast(1.1)));
        assert_eq!(
            shelves.find(name("other")).map(|f| f.0),
            Some(Source::Machine)
        );
        assert_eq!(shelves.read(name("absent")), None);
        let listed: Vec<(String, Source)> = shelves
            .list()
            .into_iter()
            .map(|(name, source, _)| (name.to_string(), source))
            .collect();
        assert_eq!(
            listed,
            vec![
                ("look".to_owned(), Source::User),
                ("other".to_owned(), Source::Machine)
            ]
        );
        // Through the folders of config.toml: the user's file picks it.
        let folders = super::super::Folders {
            shipped: Some(base.join("usr")),
            machine: base.join("etc"),
            user: Some(base.join("home")),
        };
        assert_eq!(folders.presets(), shelves);
        std::fs::write(
            base.join("etc").join(super::super::FILE_NAME),
            "preset = \"look\"\ncontrast = 1.2\n",
        )
        .unwrap();
        let effective = merge(&folders.read());
        assert_eq!(effective.value(Key::Contrast), contrast(1.2));
        assert_eq!(
            effective.preset().map(|n| n.to_string()),
            Some("look".into())
        );
        std::fs::write(
            base.join("etc").join(super::super::FILE_NAME),
            "preset = \"look\"\n",
        )
        .unwrap();
        let read = folders.read();
        let effective = merge(&read);
        assert_eq!(effective.value(Key::Contrast), contrast(1.1));
        assert_eq!(effective.source(Key::Contrast), Source::Machine);
        assert!(effective.from_preset(Key::Contrast));
        let from = read.iter().find(|l| l.is_preset()).unwrap();
        assert_eq!(from.path, dirs[2].1.join("look.toml"));
    }

    /// The package's presets: each read with no note, its name good, both
    /// labels given.
    #[test]
    fn the_shipped_presets_read_clean() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/presets");
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let p = read_file(Source::Shipped, &path);
            assert_eq!(p.layer.notes, Vec::new(), "{}", path.display());
            assert!(!p.layer.is_empty(), "{}", path.display());
            assert!(p.info.label.is_some() && p.info.label_fr.is_some());
            names.push(p.name.unwrap().to_string());
        }
        names.sort();
        assert_eq!(
            names,
            [
                "contrast-1.15",
                "contrasted",
                "faithful",
                "natural",
                "relief",
                "vivid"
            ]
        );
        // Each style's keys (PARITY.md B.2), its labels, and no sensor: the
        // matrix strength applies on any sensor's matrices.
        let styles: [(&str, &str, &str, &str); 5] = [
            (
                "natural",
                "Natural",
                "Naturel",
                "contrast = 1\nsaturation = 1\nmatrix = 1\n",
            ),
            (
                "vivid",
                "Vivid",
                "Vif",
                "contrast = 1\nsaturation = 1.3\nmatrix = 1\n",
            ),
            (
                "faithful",
                "Faithful",
                "Fidèle",
                "contrast = 1\nsaturation = 1\nmatrix = 2\n",
            ),
            (
                "contrasted",
                "Contrasted",
                "Contrasté",
                "contrast = 1.15\nsaturation = 1\nmatrix = 2\n",
            ),
            (
                "relief",
                "Relief",
                "Relief",
                "temporal = true\ntemporal-strength = 0.57\ndenoise = 0\nsharpness = 1\n\
                 reduction = \"block4\"\ncontrast = 1.3\ngamma = 2.6\nsaturation = 1.2\n\
                 matrix = 1\nhighlights = 1\neven-light = \"mild\"\nawb-clip = true\n\
                 flicker = \"50\"\n",
            ),
        ];
        for (name, label, label_fr, keys) in styles {
            let p = read_file(Source::Shipped, &dir.join(format!("{name}.toml")));
            assert_eq!(p.layer.to_toml(), keys, "{name}");
            assert_eq!(p.info.label.map(|t| t.text).as_deref(), Some(label));
            assert_eq!(p.info.label_fr.map(|t| t.text).as_deref(), Some(label_fr));
            assert!(p.info.sensor.is_none(), "{name}");
            assert!(p.layer.get(Key::MinSize).is_none(), "{name}");
        }
        let c = read_file(Source::Shipped, &dir.join("contrast-1.15.toml"));
        assert_eq!(c.layer.get(Key::Contrast), Some(contrast(1.15)));
    }

    /// `min-size` is the relay's: a preset that sets it gets a note, and
    /// the key is not read.
    #[test]
    fn a_preset_never_sets_min_size() {
        let p = read(
            Source::User,
            Path::new("big.toml"),
            b"label = \"Big\"\nmin-size = \"1280x720\"\ncontrast = 1.2\n",
        );
        assert_eq!(
            p.layer.notes,
            vec![Note::NotInPreset {
                path: PathBuf::from("big.toml"),
                line: 2,
                key: Key::MinSize
            }]
        );
        assert!(p.layer.notes[0].is_warning());
        assert_eq!(p.layer.get(Key::MinSize), None);
        assert_eq!(p.layer.get(Key::Contrast), Some(contrast(1.2)));
        // The same line in a config.toml is good.
        let plain = file(Source::User, "min-size = \"1280x720\"\n");
        assert!(plain.notes.is_empty());
        assert!(plain.get(Key::MinSize).is_some());
    }
}
