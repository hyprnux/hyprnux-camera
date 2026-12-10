//! The per-sensor files, read at each stream start:
//! `sensors/<sensor>.toml` in `<data>` (the general level) and in
//! `<config>` (the computer level), with the module's calibration between
//! them and the user's text the relay sends above them, over the sensor
//! file. The sensor crate's reader merges them ([`tuning`]).
//!
//! - The colour keys (`ccm-*`, `locus-*`, `ccm-fallback-kelvin`,
//!   `shading-*`) give the stream's [`ColourData`]; with the strength of
//!   `matrix` they go to the loops through `Loops::stage_calibration`,
//!   the plan's calibration class (the next frame).
//! - `black-level`, `noise-*` and `quad-*` replace the sensor file's
//!   values in the [`SensorDescription`] the stream is built on: the
//!   rebuild class, taken at a stream start and, while it runs, by a live
//!   rebuild of its pass (`super::rebuild`, TREATMENT.md step 12).
//! - A mistake never stops the camera: each note is one journal line; a
//!   file that is not TOML keeps its last good content ([`SensorFiles`]);
//!   values the sensor file refuses leave it as it is.
//!
//! The compiled-in sensor files have no TOML: a daemon without a data
//! directory reads the computer and user levels only.

use std::path::{Path, PathBuf};

use hyprnux_camera_stack_sensor::calib::Calibration;
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::tuning::{self, ColourData, Levels, TuningLayer};

/// What stands for the user's text in the notes.
const RELAY_TEXT: &str = "the relay's sensor text";

/// The compiled-in sensor files (as `pipeline::SHIPPED`), whose text the
/// levels' values are put into when the data directory has none.
const BUILT_IN: [(&str, &str); 6] = [
    (
        "ov08x40",
        include_str!("../../../../data/sensors/ov08x40.yaml"),
    ),
    (
        "ov02e10",
        include_str!("../../../../data/sensors/ov02e10.yaml"),
    ),
    (
        "ov02c10",
        include_str!("../../../../data/sensors/ov02c10.yaml"),
    ),
    (
        "ov01a10",
        include_str!("../../../../data/sensors/ov01a10.yaml"),
    ),
    (
        "ov2740",
        include_str!("../../../../data/sensors/ov2740.yaml"),
    ),
    ("hi556", include_str!("../../../../data/sensors/hi556.yaml")),
];

/// The stream's sensor and colour data, every level merged.
pub struct Layered {
    pub sensor: SensorDescription,
    pub colour: ColourData,
    /// Files ignored whole, and value sets refused, at this read.
    pub refused: u32,
}

/// The daemon's two levels, each with its last good read.
#[derive(Default)]
pub struct SensorFiles {
    general: Option<TuningLayer>,
    computer: Option<TuningLayer>,
    /// The texts of sensor files no directory holds, by sensor name: the
    /// descriptions a sensor's driver gave.
    texts: Vec<(String, String)>,
}

impl SensorFiles {
    /// The text of `name`'s sensor file when no directory holds one (a
    /// sensor described from its driver): a tester's `black-level`,
    /// `gain-unity-code` and `delay-*` go into it as into a shipped file.
    pub fn know_text(&mut self, name: &str, text: &str) {
        self.texts.retain(|(known, _)| known != name);
        self.texts.push((name.to_owned(), text.to_owned()));
    }

    /// Reads the levels of `base`'s sensor now, with the module's
    /// `calibration` and the relay's `user` text, and logs every note.
    pub fn read(
        &mut self,
        data: Option<&Path>,
        config_dir: &Path,
        base: &SensorDescription,
        calibration: Option<&Calibration>,
        user: Option<&str>,
    ) -> Layered {
        let name = base.name();
        let file = tuning::file_name(name.as_str());
        let mut refused = 0;
        let mut read = |last: &mut Option<TuningLayer>, dir: &Path| {
            let layer =
                tuning::read_file(&dir.join(tuning::DIR).join(&file)).or_last_good(last.as_ref());
            for note in &layer.notes {
                note!("sensor files: {note}");
            }
            if layer.ignored_whole() {
                refused += 1;
            } else {
                *last = Some(layer.clone());
            }
            layer
        };
        let general = data.map(|dir| read(&mut self.general, dir));
        let computer = read(&mut self.computer, config_dir);
        let user = user.map(|text| tuning::read_user(Path::new(RELAY_TEXT), text));
        for note in user.iter().flat_map(|layer| &layer.notes) {
            note!("sensor files: {note}");
        }
        refused += u32::from(user.as_ref().is_some_and(TuningLayer::ignored_whole));
        let levels = Levels {
            general: general.as_ref(),
            module: calibration,
            computer: Some(&computer),
            user: user.as_ref(),
        };
        let (colour, notes) = levels.colour(name);
        for note in &notes {
            note!("sensor files: {note}");
        }
        refused += u32::try_from(notes.len()).unwrap_or(u32::MAX);
        let sensor = if levels.has_image_keys() {
            match described(&levels, data, base, &self.texts) {
                Ok(sensor) => {
                    note!(
                        "sensor files: the black level, noise and quad values of {file} in \
                         force (a running stream rebuilds with them)"
                    );
                    sensor
                }
                Err(why) => {
                    refused += 1;
                    note!("sensor files: the sensor file's values hold ({why})");
                    base.clone()
                }
            }
        } else {
            base.clone()
        };
        note!("sensor files: {}", summary(&colour));
        Layered {
            sensor,
            colour,
            refused,
        }
    }
}

/// The sensor file's text (the data directory's, else the compiled-in
/// copy, else the one its driver gave) with the levels' values: refused
/// when that text is not the stream's sensor file any more.
fn described(
    levels: &Levels<'_>,
    data: Option<&Path>,
    base: &SensorDescription,
    texts: &[(String, String)],
) -> Result<SensorDescription, String> {
    let name = base.name().as_str();
    let installed = data
        .map(|dir| dir.join("sensors").join(format!("{name}.yaml")))
        .filter(|path| path.is_file());
    let (path, bytes) = match installed {
        Some(path) => {
            let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            (path, bytes)
        }
        None => {
            let text = BUILT_IN
                .iter()
                .find(|(sensor, _)| *sensor == name)
                .map(|(_, text)| *text)
                .or_else(|| {
                    texts
                        .iter()
                        .find(|(sensor, _)| sensor == name)
                        .map(|(_, text)| text.as_str())
                })
                .ok_or_else(|| format!("no text of the {name} sensor file"))?;
            (
                PathBuf::from(format!("{name}.yaml")),
                text.as_bytes().to_vec(),
            )
        }
    };
    let file = PathBuf::from(format!("{name}.yaml"));
    match SensorDescription::from_yaml(&file, &bytes) {
        Ok(alone) if &alone == base => levels.description(&file, &bytes),
        _ => Err(format!(
            "{} changed since the stream's catalog was read",
            path.display()
        )),
    }
}

/// The colour data in one journal line.
fn summary(colour: &ColourData) -> String {
    format!(
        "{} colour matrices (fallback {} K), white locus {}, shading {}",
        colour.ccm().len(),
        colour.fallback_kelvin(),
        colour.locus().map_or("none".to_owned(), |l| format!(
            "{} points",
            l.points().len()
        )),
        if colour.lsc().is_empty() {
            "flat"
        } else {
            "grids"
        }
    )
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
        std::fs::create_dir_all(dir.join("sensors")).unwrap();
        dir
    }

    const YAML: &str = include_str!("../../../../data/sensors/ov08x40.yaml");
    const SHIPPED: &str = include_str!("../../../../data/sensors/ov08x40.toml");

    fn sensor() -> SensorDescription {
        SensorDescription::from_yaml(Path::new("ov08x40.yaml"), YAML.as_bytes()).unwrap()
    }

    #[test]
    fn the_shipped_levels_change_nothing_but_the_matrices_on_offer() {
        let (data, config) = (fresh("sensor-files-data"), fresh("sensor-files-config"));
        std::fs::write(data.join("sensors/ov08x40.yaml"), YAML).unwrap();
        std::fs::write(data.join("sensors/ov08x40.toml"), SHIPPED).unwrap();
        let base = sensor();
        let mut files = SensorFiles::default();
        let layered = files.read(Some(&data), &config, &base, None, None);
        assert_eq!(layered.refused, 0);
        assert_eq!(layered.sensor, base);
        assert_eq!(layered.colour.ccm().len(), 10);
        assert!(layered.colour.locus().is_none() && layered.colour.lsc().is_empty());
        // No data directory: the compiled-in copies have no TOML.
        let built_in = files.read(None, &config, &base, None, None);
        assert_eq!(built_in.refused, 0);
        assert_eq!(built_in.sensor, base);
        assert!(built_in.colour.ccm().is_empty() && built_in.colour.lsc().is_empty());
    }

    #[test]
    fn the_computer_and_user_levels_override_and_a_broken_file_keeps_its_last_good() {
        let (data, config) = (fresh("sensor-files-data2"), fresh("sensor-files-config2"));
        std::fs::write(data.join("sensors/ov08x40.toml"), SHIPPED).unwrap();
        std::fs::write(
            config.join("sensors/ov08x40.toml"),
            "ccm-2700 = []\nnoise-k = 3.5\n",
        )
        .unwrap();
        let base = sensor();
        let mut files = SensorFiles::default();
        let user = "black-level = [60, 60, 60, 60]\nlocus-2850 = [0.8, 0.4]\n\
                    locus-6500 = [0.5, 0.7]\n";
        let layered = files.read(Some(&data), &config, &base, None, Some(user));
        assert_eq!(layered.refused, 0);
        assert_eq!(layered.colour.ccm().len(), 9);
        assert_eq!(layered.colour.locus().map(|l| l.points().len()), Some(2));
        // The sensor file's text comes from the compiled-in copy here.
        assert_eq!(layered.sensor.noise().k_dn_per_e(), 3.5);
        assert_eq!(layered.sensor.black_level().levels(), [60; 4]);
        assert_eq!(layered.sensor.modes(), base.modes());

        // A broken computer file: its last good content stays.
        std::fs::write(config.join("sensors/ov08x40.toml"), "noise-k = \n").unwrap();
        let broken = files.read(Some(&data), &config, &base, None, None);
        assert_eq!(broken.refused, 1);
        assert_eq!(broken.sensor.noise().k_dn_per_e(), 3.5);
        assert_eq!(broken.colour.ccm().len(), 9);

        // Too long a user text, and values the sensor file refuses.
        let long = "# x\n".repeat(tuning::USER_MAX_BYTES / 4 + 1);
        let refused = files.read(Some(&data), &config, &base, None, Some(&long));
        assert_eq!(refused.refused, 2);
        std::fs::write(
            config.join("sensors/ov08x40.toml"),
            "noise-at-digital = 1024\n",
        )
        .unwrap();
        let refused = files.read(Some(&data), &config, &base, None, None);
        assert_eq!(refused.refused, 1);
        assert_eq!(refused.sensor, base);
    }
}
