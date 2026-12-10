//! The camera's settings files (TREATMENT.md 4.3 to 4.6): one TOML file,
//! `config.toml`, at three levels, read key by key and merged, with a fourth
//! level between the first two for the sensor in use.
//!
//! | Level, lowest first | File | Read by |
//! |---|---|---|
//! | built in | none: [`Key::default_value`] | everyone |
//! | shipped | `/usr/share/hyprnux/camera/config.toml` | daemon, tool |
//! | sensor | `/usr/share/hyprnux/camera/sensor-defaults/<sensor>.toml` | daemon, tool |
//! | machine | `/etc/hyprnux/camera/config.toml` | daemon, tool |
//! | user | `$XDG_CONFIG_HOME/hyprnux/camera/config.toml` | relay, tool |
//!
//! The sensor level holds the defaults of one sensor, read with the same
//! reader as the others ([`read_file`]) by [`read_sensor_defaults`]; a sensor
//! with no file has no such level, unless the stack has not been measured on
//! it: then it reads the generic file `sensor-defaults/unmeasured.toml` as its
//! sensor level ([`sensor_level`]). It refuses what is not a default
//! ([`Note::SensorLevel`]): `min-size`, which only the relay reads, the manual
//! exposure and white balance keys, which are a pose and not a look, and a
//! `preset` other than `"none"`, which the relay could not see. The relay
//! never reads this level.
//!
//! For each key, the highest level that holds a good value wins. The
//! daemon cannot read a home folder: the relay reads the user's file and
//! sends its good keys with the stream ([`Layer::to_toml`]), and the daemon
//! reads them again with [`read_layer`]. The daemon, the relay and the tool
//! call the same functions, so they never disagree.
//!
//! The key `preset = "<name>"` picks a named set of keys in
//! `presets/<name>.toml`, at the same three levels ([`preset`]). Its keys
//! rank just under the lines of the file whose `preset` line wins, and
//! over every level below that file.
//!
//! A mistake never stops the camera. Each one gives a [`Note`]:
//!
//! - A file is strict TOML, parsed whole by the `toml` crate. A file that
//!   does not parse gives no key and one [`Note::Syntax`] with the parser's
//!   message, line and column; the caller keeps that level's last good
//!   content ([`Layer::or_last_good`]). Text goes between double quotes:
//!   `treatment = balanced` is not TOML, and the parser says so.
//! - A table header, a dotted key, an unknown key: ignored, one note each.
//!   A key only the other camera stack reads: ignored, with a note that is
//!   not a warning ([`Note::is_warning`]).
//! - A wrong type or a value out of range: that key is ignored at that
//!   level, and the level below holds.
//! - Another name of a key ([`ALIASES`], `exposure-bias`): read as the key
//!   when the same file has no good line of the key; else the key wins,
//!   with a [`Note::Alias`].
//! - An old form of a value: `sharpness = true` or `false` is read as 1 or
//!   0 with a [`Note::Migrated`]; `denoise = true` or `false` is read as 1
//!   or 0 without one.
//! - `min-size` in a preset file: ignored, with a [`Note::NotInPreset`].
//! - `min-size`, a manual exposure or white balance key, or a `preset` other
//!   than `"none"` in a sensor's defaults: ignored, with a
//!   [`Note::SensorLevel`].
//! - A manual exposure the sensor does not allow ([`settle`]): the exposure
//!   of the next level down that fits, finally `auto`.

use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

use toml::de::{DeTable, DeValue};
use toml::Spanned;

use crate::description::{Mode, SensorDescription};
use crate::measured;
use crate::settings::{
    BlueGain, CameraSettings, ClipShare, Contrast, Denoise, Detail, DigitalGain, EvComp, EvenLight,
    ExposureMode, ExposureUs, FlickerMode, GainX, Gamma, Highlights, Hue, Kelvin, MinSize, MixBg,
    MixBr, MixGb, MixGr, MixRb, MixRg, RedGain, Reduction, Saturation, Sharpness, Temperature,
    TemporalStrength, Tint, Treatment, Vibrance, WhiteBalance, Who,
};
use crate::units::{Name, RangeError};

pub mod preset;

pub use preset::{Preset, PresetName};

/// The settings file's name, in each level's folder.
pub const FILE_NAME: &str = "config.toml";

/// The settings file of the code before `config.toml`: no longer read.
pub const OLD_FILE_NAME: &str = "settings.yaml";

/// The shipped level's folder.
pub const SHIPPED_DIR: &str = "/usr/share/hyprnux/camera";

/// The machine level's folder.
pub const MACHINE_DIR: &str = "/etc/hyprnux/camera";

/// A larger file is not read.
pub const MAX_BYTES: u64 = 64 * 1024;

/// The folder of the sensors' own defaults, under the shipped level's:
/// `sensor-defaults/<sensor>.toml`.
pub const SENSOR_DEFAULTS_DIR: &str = "sensor-defaults";

/// The extension of a sensor's defaults file.
pub const SENSOR_DEFAULTS_EXTENSION: &str = "toml";

/// The name of the generic defaults file, `sensor-defaults/unmeasured.toml`:
/// the sensor level of a sensor that has no file of its own and that the
/// stack has not been measured on ([`sensor_level`]).
pub const UNMEASURED_DEFAULTS: &str = "unmeasured";

/// The list of the sensors the stack has been measured on, in the shipped
/// folder.
const MEASURED_FILE: &str = "measured-sensors.toml";

/// The compiled-in copy of that list, for a folder that holds no such file.
const MEASURED_BUILT_IN: &str = include_str!("../../../data/measured-sensors.toml");

/// The compiled-in copy of the generic defaults, for a run with no shipped
/// folder ([`built_in_sensor_level`]).
const UNMEASURED_BUILT_IN: &str = include_str!("../../../data/sensor-defaults/unmeasured.toml");

/// What stands for the compiled-in copy's path in notes.
const UNMEASURED_BUILT_IN_PATH: &str = "(built in) sensor-defaults/unmeasured.toml";

/// The keys only the other camera stack (libcamera's) reads
/// (TREATMENT.md 4.11): ignored here without a warning, so that one file
/// can serve both stacks while a real typo still warns.
pub const OTHER_STACK: [&str; 8] = [
    "look",
    "shading",
    "shading-blue",
    "shading-centre",
    "shading-green",
    "shading-red",
    "shading-size",
    "shading-strength",
];

/// Other names of a key (PARITY.md A.6, decision 9): `exposure-bias` is
/// read as `brightness` when the same file has no good `brightness` line;
/// with one, `brightness` wins and the other name gets a [`Note::Alias`].
pub const ALIASES: [(&str, Key); 1] = [("exposure-bias", Key::Brightness)];

/// When a change of a key reaches the picture (PARITY.md C.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Class {
    /// A per-frame value: the next frame (`stage_settings`).
    PerFrame,
    /// The tone table: written between two frames.
    Table,
    /// The colour calibration (`stage_calibration`): the next frame.
    Calibration,
    /// The stream's structure: the next start, or a live rebuild of the
    /// pass.
    Rebuild,
    /// The relay's node: its next publication; an open stream keeps its
    /// size.
    Node,
}

/// Where a value comes from: the levels, lowest first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Source {
    /// The code defaults.
    BuiltIn,
    /// The package's file.
    Shipped,
    /// The package's defaults for the sensor in use
    /// (`sensor-defaults/<sensor>.toml`): above the shipped file, under the
    /// machine's. Declared here because the derived order is the rank.
    Sensor,
    /// The machine's file, written by the admin.
    Machine,
    /// The person's file, sent by the relay.
    User,
}

impl Source {
    /// Every level, lowest first.
    pub const ALL: [Source; 5] = [
        Source::BuiltIn,
        Source::Shipped,
        Source::Sensor,
        Source::Machine,
        Source::User,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Source::BuiltIn => "built in",
            Source::Shipped => "shipped",
            Source::Sensor => "sensor",
            Source::Machine => "machine",
            Source::User => "user",
        }
    }
}

/// Why a key that is read has no effect under the settings in force
/// ([`Key::no_effect`]): each reason has its words
/// ([`NoEffect::words`]), which the journal's line says as they are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoEffect {
    /// `detail` under `balanced`: the full pipeline does not read it.
    DetailFullPipeline,
    /// `reduction` under `light`: the automatic reduction runs.
    ReductionLight,
    /// A key only the full treatment reads, under `light`.
    LightIgnores,
    /// `site-pattern` on a sensor with no pattern correction field.
    NoPattern,
    /// A key of the exposure loop, with an exposure that is not `auto`.
    ExposureNotAuto,
    /// `highlights`, with `even-light` off.
    EvenLightOff,
    /// `even-light` (mild), with `highlights` off.
    HighlightsOff,
    /// `flicker` and `slow-in-dark` with a manual exposure.
    ExposureManual,
    /// `temporal-strength` with `temporal` off.
    TemporalOff,
}

impl NoEffect {
    /// The reason, in the words of the journal's line.
    pub const fn words(self) -> &'static str {
        match self {
            NoEffect::DetailFullPipeline => {
                "the light path's; treatment balanced runs the full pipeline"
            }
            NoEffect::ReductionLight => {
                "ignored under treatment light: the light path and the economy profile run \
                 the automatic one; the full treatment (above 1080p, or a stream that is not \
                 NV12) applies it"
            }
            NoEffect::LightIgnores => {
                "ignored under treatment light; the full treatment (above 1080p, or a stream \
                 that is not NV12) applies it"
            }
            NoEffect::NoPattern => "this sensor has no pattern to correct",
            NoEffect::ExposureNotAuto => "no effect unless exposure is auto",
            NoEffect::EvenLightOff => "no effect with even-light off",
            NoEffect::HighlightsOff => "no effect with highlights off",
            NoEffect::ExposureManual => "no effect with exposure manual",
            NoEffect::TemporalOff => "no effect with temporal off",
        }
    }
}

/// The keys of a settings file (TREATMENT.md 4.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    /// The preset that applies under this file's lines ([`preset`]).
    Preset,
    Treatment,
    Detail,
    Temporal,
    /// The strength of the noise reduction over time.
    TemporalStrength,
    /// The strength of the spatial denoise.
    Denoise,
    Sharpness,
    /// How a smaller output averages the sensor's pixels.
    Reduction,
    Brightness,
    Contrast,
    Gamma,
    Saturation,
    Vibrance,
    /// The strength of the sensor's colour matrices ([`Matrix`]).
    Matrix,
    Hue,
    Highlights,
    EvenLight,
    SitePattern,
    Exposure,
    ExposureUs,
    Gain,
    DigitalGain,
    WhiteBalance,
    Kelvin,
    Temperature,
    Tint,
    /// A gain on the red white-balance gain.
    RedGain,
    /// A gain on the blue white-balance gain.
    BlueGain,
    /// The free colour matrix: the share of green in the red output.
    MixRg,
    /// The share of blue in the red output.
    MixRb,
    /// The share of red in the green output.
    MixGr,
    /// The share of blue in the green output.
    MixGb,
    /// The share of red in the blue output.
    MixBr,
    /// The share of green in the blue output.
    MixBg,
    AwbClip,
    Flicker,
    SlowInDark,
    /// The smallest size the relay offers; the relay's alone.
    MinSize,
}

/// The number of keys.
pub const KEYS: usize = 38;

impl Key {
    /// Every key, in the order of the shipped file (where `preset` and
    /// `matrix` are comments).
    pub const ALL: [Key; KEYS] = [
        Key::Preset,
        Key::Treatment,
        Key::Detail,
        Key::Temporal,
        Key::TemporalStrength,
        Key::Denoise,
        Key::Sharpness,
        Key::Reduction,
        Key::Brightness,
        Key::Contrast,
        Key::Gamma,
        Key::Saturation,
        Key::Vibrance,
        Key::Matrix,
        Key::Hue,
        Key::Highlights,
        Key::EvenLight,
        Key::SitePattern,
        Key::Exposure,
        Key::ExposureUs,
        Key::Gain,
        Key::DigitalGain,
        Key::WhiteBalance,
        Key::Kelvin,
        Key::Temperature,
        Key::Tint,
        Key::RedGain,
        Key::BlueGain,
        Key::MixRg,
        Key::MixRb,
        Key::MixGr,
        Key::MixGb,
        Key::MixBr,
        Key::MixBg,
        Key::AwbClip,
        Key::Flicker,
        Key::SlowInDark,
        Key::MinSize,
    ];

    /// Its name in the files.
    pub const fn name(self) -> &'static str {
        match self {
            Key::Preset => "preset",
            Key::Matrix => "matrix",
            Key::Treatment => "treatment",
            Key::Detail => "detail",
            Key::Temporal => "temporal",
            Key::TemporalStrength => "temporal-strength",
            Key::Denoise => "denoise",
            Key::Sharpness => "sharpness",
            Key::Reduction => "reduction",
            Key::Brightness => "brightness",
            Key::Contrast => "contrast",
            Key::Gamma => "gamma",
            Key::Saturation => "saturation",
            Key::Vibrance => "vibrance",
            Key::Hue => "hue",
            Key::Highlights => "highlights",
            Key::EvenLight => "even-light",
            Key::SitePattern => "site-pattern",
            Key::Exposure => "exposure",
            Key::ExposureUs => "exposure-us",
            Key::Gain => "gain",
            Key::DigitalGain => "digital-gain",
            Key::WhiteBalance => "white-balance",
            Key::Kelvin => "kelvin",
            Key::Temperature => "temperature",
            Key::Tint => "tint",
            Key::RedGain => "red-gain",
            Key::BlueGain => "blue-gain",
            Key::MixRg => "mix-rg",
            Key::MixRb => "mix-rb",
            Key::MixGr => "mix-gr",
            Key::MixGb => "mix-gb",
            Key::MixBr => "mix-br",
            Key::MixBg => "mix-bg",
            Key::AwbClip => "awb-clip",
            Key::Flicker => "flicker",
            Key::SlowInDark => "slow-in-dark",
            Key::MinSize => "min-size",
        }
    }

    pub fn from_name(name: &str) -> Option<Key> {
        Key::ALL.into_iter().find(|key| key.name() == name)
    }

    /// What a good value is, in the words of a note.
    pub const fn allowed(self) -> &'static str {
        match self {
            Key::Preset => "\"none\" or a preset's name in quotes (a-z, 0-9, '.', '-')",
            Key::Matrix => "a number from 0 to 2",
            Key::Treatment => "\"light\" or \"balanced\"",
            Key::Detail => "\"auto\", \"smooth\", \"natural\" or \"sharp\"",
            Key::Temporal | Key::SlowInDark | Key::AwbClip | Key::SitePattern => "true or false",
            Key::TemporalStrength => "a number from 0.25 to 2",
            Key::Denoise => "a number from 0 to 2",
            Key::Sharpness => "a number from 0 to 4",
            Key::Reduction => {
                "\"auto\", \"block4\", \"footprint\", \"demosaic-area\" or \"demosaic-cubic\""
            }
            Key::Brightness => "a number from -2 to 2",
            Key::Contrast => "a number from 0 to 2",
            Key::Gamma => "a number from 0.1 to 10",
            Key::Saturation => "a number from 0 to 4",
            Key::Vibrance => "a number from -1 to 2",
            Key::Hue => "a number from -180 to 180",
            Key::Highlights => "a number from 0.1 to 10, or \"off\"",
            Key::EvenLight => "\"off\", \"mild\" or \"strong\"",
            Key::Exposure | Key::WhiteBalance => "\"auto\", \"lock\" or \"manual\"",
            Key::ExposureUs => "a whole number from 1 to 1000000",
            Key::Gain => "a number from 1 to 64",
            Key::DigitalGain => "\"sensor\", \"unity\", \"2x\" or \"4x\"",
            Key::Kelvin => "a whole number from 2800 to 6500",
            Key::Temperature | Key::Tint => "a number from -1 to 1",
            Key::RedGain | Key::BlueGain => "a number from 0.5 to 2",
            Key::MixRg | Key::MixRb | Key::MixGr | Key::MixGb | Key::MixBr | Key::MixBg => {
                "a number from -0.5 to 0.5"
            }
            Key::Flicker => "\"auto\", \"50\", \"60\" or \"off\"",
            Key::MinSize => "\"off\" or a size in quotes from \"320x240\" to \"1920x1080\"",
        }
    }

    /// Its value when no level names it: the code default, also the value
    /// of the shipped file (a test keeps them equal).
    pub const fn default_value(self) -> Value {
        match self {
            Key::Preset => Value::Preset(None),
            Key::Matrix => Value::Matrix(Matrix::NONE),
            Key::Treatment => Value::Treatment(Treatment::Balanced),
            Key::Detail => Value::Detail(Detail::Auto),
            Key::Temporal | Key::SlowInDark | Key::AwbClip | Key::SitePattern => Value::Flag(true),
            Key::TemporalStrength => Value::TemporalStrength(TemporalStrength::NEUTRAL),
            Key::Denoise => Value::Denoise(Denoise::DEFAULT),
            Key::Sharpness => Value::Sharpness(Sharpness::NEUTRAL),
            Key::Reduction => Value::Reduction(Reduction::Auto),
            Key::Brightness => Value::Brightness(EvComp::DEFAULT),
            Key::Contrast => Value::Contrast(Contrast::NEUTRAL),
            Key::Gamma => Value::Gamma(Gamma::NEUTRAL),
            Key::Saturation => Value::Saturation(Saturation::NEUTRAL),
            Key::Vibrance => Value::Vibrance(Vibrance::NEUTRAL),
            Key::Hue => Value::Hue(Hue::NEUTRAL),
            Key::Highlights => Value::Highlights(Highlights::Clip(ClipShare::DEFAULT)),
            Key::EvenLight => Value::EvenLight(EvenLight::Mild),
            Key::Exposure | Key::WhiteBalance => Value::Who(Who::Auto),
            Key::ExposureUs => Value::ExposureUs(ExposureUs::DEFAULT),
            Key::Gain => Value::Gain(GainX::DEFAULT),
            Key::DigitalGain => Value::DigitalGain(DigitalGain::Sensor),
            Key::Kelvin => Value::Kelvin(Kelvin::DEFAULT),
            Key::Temperature => Value::Temperature(Temperature::NEUTRAL),
            Key::Tint => Value::Tint(Tint::NEUTRAL),
            Key::RedGain => Value::RedGain(RedGain::NEUTRAL),
            Key::BlueGain => Value::BlueGain(BlueGain::NEUTRAL),
            Key::MixRg => Value::MixRg(MixRg::NEUTRAL),
            Key::MixRb => Value::MixRb(MixRb::NEUTRAL),
            Key::MixGr => Value::MixGr(MixGr::NEUTRAL),
            Key::MixGb => Value::MixGb(MixGb::NEUTRAL),
            Key::MixBr => Value::MixBr(MixBr::NEUTRAL),
            Key::MixBg => Value::MixBg(MixBg::NEUTRAL),
            Key::Flicker => Value::Flicker(FlickerMode::Auto),
            Key::MinSize => Value::MinSize(MinSize::DEFAULT),
        }
    }

    /// When a change of this key reaches the picture (PARITY.md C.3);
    /// `None` for `preset`, whose keys each follow their own class.
    pub const fn class(self) -> Option<Class> {
        Some(match self {
            Key::Preset => return None,
            Key::Treatment | Key::Detail | Key::Temporal | Key::Reduction => Class::Rebuild,
            Key::Contrast | Key::Gamma | Key::EvenLight => Class::Table,
            Key::Matrix => Class::Calibration,
            Key::MinSize => Class::Node,
            Key::TemporalStrength
            | Key::Denoise
            | Key::Sharpness
            | Key::Brightness
            | Key::Saturation
            | Key::Vibrance
            | Key::Hue
            | Key::Highlights
            | Key::SitePattern
            | Key::Exposure
            | Key::ExposureUs
            | Key::Gain
            | Key::DigitalGain
            | Key::WhiteBalance
            | Key::Kelvin
            | Key::Temperature
            | Key::Tint
            | Key::RedGain
            | Key::BlueGain
            | Key::MixRg
            | Key::MixRb
            | Key::MixGr
            | Key::MixGb
            | Key::MixBr
            | Key::MixBg
            | Key::AwbClip
            | Key::Flicker
            | Key::SlowInDark => Class::PerFrame,
        })
    }

    /// The key's value in `settings`, for the keys [`CameraSettings`] holds
    /// one to one: `None` for `preset`, `matrix` and `min-size` (not in
    /// it), and for `exposure-us`, `gain` and `kelvin` but under `manual`.
    pub fn in_settings(self, settings: &CameraSettings) -> Option<Value> {
        let s = settings;
        Some(match self {
            Key::Preset | Key::Matrix | Key::MinSize => return None,
            Key::Treatment => Value::Treatment(s.treatment),
            Key::Detail => Value::Detail(s.detail),
            Key::Temporal => Value::Flag(s.temporal),
            Key::TemporalStrength => Value::TemporalStrength(s.temporal_strength),
            Key::Denoise => Value::Denoise(s.denoise),
            Key::Sharpness => Value::Sharpness(s.sharpness),
            Key::Reduction => Value::Reduction(s.reduction),
            Key::Brightness => Value::Brightness(s.ev_comp),
            Key::Contrast => Value::Contrast(s.contrast),
            Key::Gamma => Value::Gamma(s.gamma),
            Key::Saturation => Value::Saturation(s.saturation),
            Key::Vibrance => Value::Vibrance(s.vibrance),
            Key::Hue => Value::Hue(s.hue),
            Key::Highlights => Value::Highlights(s.highlights),
            Key::EvenLight => Value::EvenLight(s.even_light),
            Key::SitePattern => Value::Flag(s.site_pattern),
            Key::Exposure => Value::Who(match s.exposure {
                ExposureMode::Auto => Who::Auto,
                ExposureMode::Lock => Who::Lock,
                ExposureMode::Manual { .. } => Who::Manual,
            }),
            Key::ExposureUs => match s.exposure {
                ExposureMode::Manual { exposure_us, .. } => Value::ExposureUs(exposure_us),
                _ => return None,
            },
            Key::Gain => match s.exposure {
                ExposureMode::Manual { gain, .. } => Value::Gain(gain),
                _ => return None,
            },
            Key::DigitalGain => Value::DigitalGain(s.digital_gain),
            Key::WhiteBalance => Value::Who(match s.white_balance {
                WhiteBalance::Auto => Who::Auto,
                WhiteBalance::Lock => Who::Lock,
                WhiteBalance::Manual { .. } => Who::Manual,
            }),
            Key::Kelvin => match s.white_balance {
                WhiteBalance::Manual { kelvin } => Value::Kelvin(kelvin),
                _ => return None,
            },
            Key::Temperature => Value::Temperature(s.temperature),
            Key::Tint => Value::Tint(s.tint),
            Key::RedGain => Value::RedGain(s.red_gain),
            Key::BlueGain => Value::BlueGain(s.blue_gain),
            Key::MixRg => Value::MixRg(s.mix_rg),
            Key::MixRb => Value::MixRb(s.mix_rb),
            Key::MixGr => Value::MixGr(s.mix_gr),
            Key::MixGb => Value::MixGb(s.mix_gb),
            Key::MixBr => Value::MixBr(s.mix_br),
            Key::MixBg => Value::MixBg(s.mix_bg),
            Key::AwbClip => Value::Flag(s.awb_clip),
            Key::Flicker => Value::Flicker(s.flicker),
            Key::SlowInDark => Value::Flag(s.slow_in_dark),
        })
    }

    /// Why this key, read in `settings`, has no effect on the picture, when
    /// that is so: the one table the journal's "read but not
    /// applied" line and the page's tests both go by. `quad_field` is
    /// whether the sensor has a pattern correction field. `None` when the
    /// key acts, and when no rule says otherwise.
    ///
    /// The rules hold for the light path and the economy profile. Under
    /// `treatment = "light"`, the full treatment (above 1080p, or a stream
    /// that is not NV12) runs with all the settings: the keys the rules call
    /// ignored under `light` (`reduction`, `temporal-strength`, `denoise`,
    /// `sharpness`, `vibrance`, `site-pattern`) act there, while `detail`,
    /// which the full treatment never reads, is ignored there too
    pub fn no_effect(self, settings: &CameraSettings, quad_field: bool) -> Option<NoEffect> {
        let light = settings.treatment == Treatment::Light;
        let auto = matches!(settings.exposure, ExposureMode::Auto);
        let manual = matches!(settings.exposure, ExposureMode::Manual { .. });
        match self {
            Key::Detail if !light => Some(NoEffect::DetailFullPipeline),
            Key::Reduction if light => Some(NoEffect::ReductionLight),
            Key::TemporalStrength | Key::Denoise | Key::Sharpness | Key::Vibrance if light => {
                Some(NoEffect::LightIgnores)
            }
            Key::TemporalStrength if !settings.temporal => Some(NoEffect::TemporalOff),
            Key::SitePattern if !quad_field => Some(NoEffect::NoPattern),
            Key::SitePattern if light => Some(NoEffect::LightIgnores),
            Key::Highlights if !auto => Some(NoEffect::ExposureNotAuto),
            Key::Highlights if settings.even_light == EvenLight::Off => {
                Some(NoEffect::EvenLightOff)
            }
            Key::EvenLight if settings.even_light == EvenLight::Mild && !auto => {
                Some(NoEffect::ExposureNotAuto)
            }
            Key::EvenLight
                if settings.even_light == EvenLight::Mild
                    && settings.highlights == Highlights::Off =>
            {
                Some(NoEffect::HighlightsOff)
            }
            Key::Flicker | Key::SlowInDark if manual => Some(NoEffect::ExposureManual),
            _ => None,
        }
    }

    const fn index(self) -> usize {
        self as usize
    }

    /// The checked value of `value` for this key, if it is a good one.
    fn check(self, value: &DeValue<'_>) -> Option<Value> {
        let word = match value {
            DeValue::String(text) => Some(text.as_ref()),
            _ => None,
        };
        match self {
            Key::Preset => preset::from_word(word?).map(Value::Preset),
            Key::Matrix => Matrix::new(number(value)?).ok().map(Value::Matrix),
            Key::Treatment => Treatment::from_word(word?).map(Value::Treatment),
            Key::Detail => Detail::from_word(word?).map(Value::Detail),
            Key::Temporal | Key::SlowInDark | Key::AwbClip | Key::SitePattern => match value {
                DeValue::Boolean(on) => Some(Value::Flag(*on)),
                _ => None,
            },
            Key::TemporalStrength => TemporalStrength::new(number(value)?)
                .ok()
                .map(Value::TemporalStrength),
            // The old on/off form: true is today's strength, false off.
            Key::Denoise => match value {
                DeValue::Boolean(on) => Some(Value::Denoise(if *on {
                    Denoise::DEFAULT
                } else {
                    Denoise::NEUTRAL
                })),
                _ => Denoise::new(number(value)?).ok().map(Value::Denoise),
            },
            Key::Sharpness => Sharpness::new(number(value)?).ok().map(Value::Sharpness),
            Key::Reduction => Reduction::from_word(word?).map(Value::Reduction),
            Key::Brightness => EvComp::new(number(value)?).ok().map(Value::Brightness),
            Key::Contrast => Contrast::new(number(value)?).ok().map(Value::Contrast),
            Key::Gamma => Gamma::new(number(value)?).ok().map(Value::Gamma),
            Key::Saturation => Saturation::new(number(value)?).ok().map(Value::Saturation),
            Key::Vibrance => Vibrance::new(number(value)?).ok().map(Value::Vibrance),
            Key::Hue => Hue::new(number(value)?).ok().map(Value::Hue),
            Key::Highlights => match word {
                Some("off") => Some(Value::Highlights(Highlights::Off)),
                Some(_) => None,
                None => ClipShare::new(number(value)?)
                    .ok()
                    .map(|share| Value::Highlights(Highlights::Clip(share))),
            },
            Key::EvenLight => EvenLight::from_word(word?).map(Value::EvenLight),
            Key::Exposure | Key::WhiteBalance => Who::from_word(word?).map(Value::Who),
            Key::ExposureUs => ExposureUs::new(whole(value)?).ok().map(Value::ExposureUs),
            Key::Gain => GainX::new(number(value)?).ok().map(Value::Gain),
            Key::DigitalGain => DigitalGain::from_word(word?).map(Value::DigitalGain),
            Key::Kelvin => Kelvin::new(whole(value)?).ok().map(Value::Kelvin),
            Key::Temperature => Temperature::new(number(value)?)
                .ok()
                .map(Value::Temperature),
            Key::Tint => Tint::new(number(value)?).ok().map(Value::Tint),
            Key::RedGain => RedGain::new(number(value)?).ok().map(Value::RedGain),
            Key::BlueGain => BlueGain::new(number(value)?).ok().map(Value::BlueGain),
            Key::MixRg => MixRg::new(number(value)?).ok().map(Value::MixRg),
            Key::MixRb => MixRb::new(number(value)?).ok().map(Value::MixRb),
            Key::MixGr => MixGr::new(number(value)?).ok().map(Value::MixGr),
            Key::MixGb => MixGb::new(number(value)?).ok().map(Value::MixGb),
            Key::MixBr => MixBr::new(number(value)?).ok().map(Value::MixBr),
            Key::MixBg => MixBg::new(number(value)?).ok().map(Value::MixBg),
            Key::Flicker => FlickerMode::from_word(word?).map(Value::Flicker),
            Key::MinSize => MinSize::from_word(word?).map(Value::MinSize),
        }
    }
}

/// A TOML float or integer as a number (an integer is good where a number
/// is expected).
fn number(value: &DeValue<'_>) -> Option<f64> {
    match value {
        DeValue::Float(float) => float.as_str().parse().ok(),
        DeValue::Integer(int) => i64::from_str_radix(int.as_str(), int.radix())
            .ok()
            .map(|int| int as f64),
        _ => None,
    }
}

/// A TOML integer that fits a `u32`.
fn whole(value: &DeValue<'_>) -> Option<u32> {
    match value {
        DeValue::Integer(int) => u32::from_str_radix(int.as_str(), int.radix()).ok(),
        _ => None,
    }
}

/// The key `matrix`, 0..=2: the strength of the sensor's colour matrices.
/// 0 is none (the identity), 1 the shipped matrices, 2 the published ones;
/// the colour path takes M = I + s·(M_sensor − I). The colour path applies
/// it in a later lot; the key is read now so that a preset may set it.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Matrix(f64);

impl Matrix {
    pub const MIN: f64 = 0.0;
    pub const MAX: f64 = 2.0;
    /// No matrix: the default, the picture of today.
    pub const NONE: Matrix = Matrix(0.0);

    pub fn new(value: f64) -> Result<Matrix, RangeError> {
        // NaN fails both comparisons.
        if (Self::MIN..=Self::MAX).contains(&value) {
            Ok(Matrix(value))
        } else {
            Err(RangeError {
                what: "matrix",
                value,
                min: Self::MIN,
                max: Self::MAX,
            })
        }
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

/// One key's checked value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Value {
    /// `preset`: a name, or `None` for `"none"`.
    Preset(Option<PresetName>),
    Matrix(Matrix),
    Treatment(Treatment),
    Detail(Detail),
    /// `temporal`, `slow-in-dark`, `awb-clip`, `site-pattern`.
    Flag(bool),
    Brightness(EvComp),
    Contrast(Contrast),
    Gamma(Gamma),
    Saturation(Saturation),
    /// `exposure`, `white-balance`.
    Who(Who),
    ExposureUs(ExposureUs),
    Gain(GainX),
    Kelvin(Kelvin),
    Flicker(FlickerMode),
    TemporalStrength(TemporalStrength),
    Denoise(Denoise),
    Sharpness(Sharpness),
    Reduction(Reduction),
    Vibrance(Vibrance),
    Hue(Hue),
    Highlights(Highlights),
    EvenLight(EvenLight),
    DigitalGain(DigitalGain),
    Temperature(Temperature),
    Tint(Tint),
    RedGain(RedGain),
    BlueGain(BlueGain),
    MixRg(MixRg),
    MixRb(MixRb),
    MixGr(MixGr),
    MixGb(MixGb),
    MixBr(MixBr),
    MixBg(MixBg),
    MinSize(MinSize),
}

impl fmt::Display for Value {
    /// The value as a TOML file writes it: text quoted, numbers bare.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Value::Preset(None) => write!(f, "\"{}\"", preset::NONE),
            Value::Preset(Some(name)) => write!(f, "\"{name}\""),
            Value::Matrix(v) => write!(f, "{}", v.get()),
            Value::Treatment(t) => write!(f, "\"{}\"", t.word()),
            Value::Detail(d) => write!(f, "\"{}\"", d.word()),
            Value::Flag(on) => write!(f, "{on}"),
            Value::Brightness(v) => write!(f, "{}", v.get()),
            Value::Contrast(v) => write!(f, "{}", v.get()),
            Value::Gamma(v) => write!(f, "{}", v.get()),
            Value::Saturation(v) => write!(f, "{}", v.get()),
            Value::Who(w) => write!(f, "\"{}\"", w.word()),
            Value::ExposureUs(v) => write!(f, "{}", v.get()),
            Value::Gain(v) => write!(f, "{}", v.get()),
            Value::Kelvin(v) => write!(f, "{}", v.get()),
            Value::Flicker(m) => write!(f, "\"{}\"", m.word()),
            Value::TemporalStrength(v) => write!(f, "{}", v.get()),
            Value::Denoise(v) => write!(f, "{}", v.get()),
            Value::Sharpness(v) => write!(f, "{}", v.get()),
            Value::Reduction(r) => write!(f, "\"{}\"", r.word()),
            Value::Vibrance(v) => write!(f, "{}", v.get()),
            Value::Hue(v) => write!(f, "{}", v.get()),
            Value::Highlights(Highlights::Off) => f.write_str("\"off\""),
            Value::Highlights(Highlights::Clip(share)) => write!(f, "{}", share.get()),
            Value::EvenLight(e) => write!(f, "\"{}\"", e.word()),
            Value::DigitalGain(d) => write!(f, "\"{}\"", d.word()),
            Value::Temperature(v) => write!(f, "{}", v.get()),
            Value::Tint(v) => write!(f, "{}", v.get()),
            Value::RedGain(v) => write!(f, "{}", v.get()),
            Value::BlueGain(v) => write!(f, "{}", v.get()),
            Value::MixRg(v) => write!(f, "{}", v.get()),
            Value::MixRb(v) => write!(f, "{}", v.get()),
            Value::MixGr(v) => write!(f, "{}", v.get()),
            Value::MixGb(v) => write!(f, "{}", v.get()),
            Value::MixBr(v) => write!(f, "{}", v.get()),
            Value::MixBg(v) => write!(f, "{}", v.get()),
            Value::MinSize(m) => write!(f, "\"{}\"", m.word()),
        }
    }
}

/// Something a read ignored or changed, and why. It is never a refusal:
/// the camera starts with the rest. The daemon and the relay log each one
/// once per read, never per frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Note {
    /// A key no camera stack reads (a typo).
    Unknown {
        path: PathBuf,
        line: usize,
        key: String,
    },
    /// A key only the other camera stack reads ([`OTHER_STACK`]).
    OtherStack {
        path: PathBuf,
        line: usize,
        key: String,
    },
    /// A table header (`[name]` or `[[name]]`), ignored with every key
    /// under it.
    Table {
        path: PathBuf,
        line: usize,
        header: String,
    },
    /// A dotted key (`a.b = 1`).
    Dotted {
        path: PathBuf,
        line: usize,
        key: String,
    },
    /// A known key with a value of the wrong type or out of range.
    Value {
        path: PathBuf,
        line: usize,
        key: Key,
        found: String,
    },
    /// The file is not valid TOML: the parser's message, where it stopped.
    /// No key of the file is read.
    Syntax {
        path: PathBuf,
        line: usize,
        column: usize,
        message: String,
    },
    /// A file that cannot be read, or is too large. No key is read.
    Unreadable { path: PathBuf, why: String },
    /// A manual exposure the sensor does not allow ([`settle`]). `gain` is
    /// true when the fault is the manual gain, beyond the sensor's bound
    /// (the `clamp` line of the `served` file).
    Sensor {
        why: String,
        instead: String,
        gain: bool,
    },
    /// A `preset` line in a preset file: a preset names no other preset.
    PresetChained { path: PathBuf, line: usize },
    /// A `label`, `label-fr` or `sensor` of a preset that is not good.
    PresetText {
        path: PathBuf,
        line: usize,
        key: &'static str,
        found: String,
        allowed: &'static str,
    },
    /// A preset file whose path gives no preset name
    /// ([`PresetName::of_path`]): the camera never reads it.
    PresetName { path: PathBuf },
    /// The preset `path` names at `line` has no good file in the presets
    /// folders: the settings apply without it.
    PresetMissing {
        path: PathBuf,
        line: usize,
        name: String,
    },
    /// The preset is made for another sensor: not applied.
    PresetOtherSensor {
        path: PathBuf,
        name: String,
        sensor: String,
        camera: String,
    },
    /// Another name of a key ([`ALIASES`]), ignored: its value is not good
    /// (`found`), or, with `found` `None`, the same file has a good line of
    /// the key itself, which wins.
    Alias {
        path: PathBuf,
        line: usize,
        alias: &'static str,
        key: Key,
        found: Option<String>,
    },
    /// The old form of a key's value, read as the new one: `sharpness =
    /// true` (the old switch) is `sharpness = 1`.
    Migrated {
        path: PathBuf,
        line: usize,
        key: Key,
        found: String,
        read_as: String,
    },
    /// A key a preset may not set (`min-size`): ignored in a preset file.
    NotInPreset {
        path: PathBuf,
        line: usize,
        key: Key,
    },
    /// A key a sensor's defaults may not set ([`SensorRefusal`]): ignored in
    /// a file of the sensor level.
    SensorLevel {
        path: PathBuf,
        line: usize,
        key: Key,
        why: SensorRefusal,
    },
}

/// Why a sensor's defaults may not set a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SensorRefusal {
    /// `min-size`: only the relay reads it, and the relay does not read
    /// this level.
    OnlyTheRelay,
    /// A manual exposure or white balance key: a pose, not a default.
    ManualPose,
    /// A `preset` other than `"none"`: the relay would not see it.
    NamedPreset,
}

impl SensorRefusal {
    /// The words of a note and of `--check`.
    pub const fn why(self) -> &'static str {
        match self {
            SensorRefusal::OnlyTheRelay => "only the relay reads it",
            SensorRefusal::ManualPose => "a manual pose is not a default",
            SensorRefusal::NamedPreset => "only \"none\" is read here",
        }
    }

    /// The refusal that holds for `key` whatever its value: `None` for a key
    /// the sensor level takes (`preset` is judged by its value, in the
    /// reader).
    pub const fn of_key(key: Key) -> Option<SensorRefusal> {
        match key {
            Key::MinSize => Some(SensorRefusal::OnlyTheRelay),
            Key::Exposure | Key::ExposureUs | Key::Gain | Key::WhiteBalance | Key::Kelvin => {
                Some(SensorRefusal::ManualPose)
            }
            _ => None,
        }
    }
}

impl Note {
    /// False for the other stack's keys: they are expected in a shared file.
    pub const fn is_warning(&self) -> bool {
        !matches!(self, Note::OtherStack { .. })
    }

    /// The whole file was ignored: not TOML, or not read.
    pub const fn is_whole_file(&self) -> bool {
        matches!(self, Note::Syntax { .. } | Note::Unreadable { .. })
    }

    /// The file's line, 0 for a note about no line.
    pub const fn line(&self) -> usize {
        match self {
            Note::Unknown { line, .. }
            | Note::OtherStack { line, .. }
            | Note::Table { line, .. }
            | Note::Dotted { line, .. }
            | Note::Value { line, .. }
            | Note::Syntax { line, .. }
            | Note::PresetChained { line, .. }
            | Note::PresetText { line, .. }
            | Note::PresetMissing { line, .. }
            | Note::Alias { line, .. }
            | Note::Migrated { line, .. }
            | Note::NotInPreset { line, .. }
            | Note::SensorLevel { line, .. } => *line,
            Note::Unreadable { .. }
            | Note::Sensor { .. }
            | Note::PresetName { .. }
            | Note::PresetOtherSensor { .. } => 0,
        }
    }
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Note::Unknown { path, line, key } => {
                write!(f, "{}:{line}: unknown key {key:?}, ignored", path.display())
            }
            Note::OtherStack { path, line, key } => write!(
                f,
                "{}:{line}: {key:?} is read by the libcamera stack only",
                path.display()
            ),
            Note::Table { path, line, header } => write!(
                f,
                "{}:{line}: table {header} ignored, with the keys under it: this file holds flat keys",
                path.display()
            ),
            Note::Dotted { path, line, key } => write!(
                f,
                "{}:{line}: dotted key {key} ignored: this file holds flat keys",
                path.display()
            ),
            Note::Value {
                path,
                line,
                key,
                found,
            } => write!(
                f,
                "{}:{line}: {} = {found} is not {}, ignored",
                path.display(),
                key.name(),
                key.allowed()
            ),
            Note::Syntax {
                path,
                line,
                column,
                message,
            } => write!(
                f,
                "{}: not valid TOML at line {line}, column {column}: {message}; the file is ignored, its last good version stays",
                path.display()
            ),
            Note::Unreadable { path, why } => write!(
                f,
                "{}: not read ({why}); the file is ignored, its last good version stays",
                path.display()
            ),
            Note::Sensor { why, instead, .. } => write!(
                f,
                "the sensor does not allow this manual exposure ({why}); exposure {instead} instead"
            ),
            Note::PresetChained { path, line } => write!(
                f,
                "{}:{line}: preset ignored: a preset cannot name another preset",
                path.display()
            ),
            Note::PresetText {
                path,
                line,
                key,
                found,
                allowed,
            } => write!(
                f,
                "{}:{line}: {key} = {found} is not {allowed}, ignored",
                path.display()
            ),
            Note::PresetName { path } => write!(
                f,
                "{}: not a preset's file name (a-z, 0-9, '.' and '-', up to {} before .{}, not \"{}\"); the camera never reads it",
                path.display(),
                preset::NAME_MAX,
                preset::EXTENSION,
                preset::NONE
            ),
            Note::PresetMissing { path, line, name } => write!(
                f,
                "{}:{line}: preset {name:?} has no good file in the presets folders; the settings apply without it",
                path.display()
            ),
            Note::PresetOtherSensor {
                path,
                name,
                sensor,
                camera,
            } => write!(
                f,
                "{}: preset {name:?} is made for the {sensor} sensor, and this camera has a {camera}; not applied",
                path.display()
            ),
            Note::Alias {
                path,
                line,
                alias,
                key,
                found: Some(found),
            } => write!(
                f,
                "{}:{line}: {alias} = {found} is not {}, ignored ({alias} is another name of {})",
                path.display(),
                key.allowed(),
                key.name()
            ),
            Note::Alias {
                path,
                line,
                alias,
                key,
                found: None,
            } => write!(
                f,
                "{}:{line}: {alias} ignored: {alias} is another name of {key}, and this file sets {key}, which wins",
                path.display(),
                key = key.name()
            ),
            Note::Migrated {
                path,
                line,
                key,
                found,
                read_as,
            } => write!(
                f,
                "{}:{line}: {} = {found} is the old on/off form, read as {read_as}; write {}",
                path.display(),
                key.name(),
                key.allowed()
            ),
            Note::NotInPreset { path, line, key } => write!(
                f,
                "{}:{line}: {} ignored: a preset cannot set it; set it in config.toml",
                path.display(),
                key.name()
            ),
            Note::SensorLevel {
                path,
                line,
                key,
                why,
            } => write!(
                f,
                "{}:{line}: {} ignored: {}; set it in config.toml",
                path.display(),
                key.name(),
                why.why()
            ),
        }
    }
}

/// The longest value text a note quotes.
const FOUND_CHARS: usize = 40;

/// One level read leniently: its good keys, and what it ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct Layer {
    pub source: Source,
    /// The file, or what stands for it in notes (the relay's options).
    pub path: PathBuf,
    values: [Option<Value>; KEYS],
    /// The line of each good key in the file, 0 for a key set by code.
    lines: [usize; KEYS],
    pub notes: Vec<Note>,
    /// The preset's name, for a preset's keys ([`preset::read`],
    /// [`preset::layer`]); `None` for a `config.toml`.
    preset: Option<PresetName>,
}

impl Layer {
    /// A level with no key and no note (a missing file).
    pub fn empty(source: Source, path: impl Into<PathBuf>) -> Layer {
        Layer {
            source,
            path: path.into(),
            values: [None; KEYS],
            lines: [0; KEYS],
            notes: Vec::new(),
            preset: None,
        }
    }

    /// A preset's keys, not a `config.toml`'s.
    pub const fn is_preset(&self) -> bool {
        self.preset.is_some()
    }

    /// The preset's name, for a preset's keys.
    pub const fn preset_name(&self) -> Option<PresetName> {
        self.preset
    }

    /// Its place in a merge (PARITY.md B.5): its level, then a preset under
    /// the file of the same level.
    const fn rank(&self) -> (Source, bool) {
        (self.source, self.preset.is_none())
    }

    /// The level's good value of `key`, if it names one.
    pub const fn get(&self, key: Key) -> Option<Value> {
        self.values[key.index()]
    }

    /// The line of `key`'s good value in the file, when the key came from
    /// a file (the tool's `--check` prints it).
    pub fn line_of(&self, key: Key) -> Option<usize> {
        self.get(key)?;
        Some(self.lines[key.index()]).filter(|&line| line > 0)
    }

    /// Sets `key` to `value`, if `value` is of `key`'s kind; false (and
    /// nothing set) otherwise.
    pub fn set(&mut self, key: Key, value: Value) -> bool {
        let fits = std::mem::discriminant(&key.default_value()) == std::mem::discriminant(&value);
        if fits {
            self.values[key.index()] = Some(value);
        }
        fits
    }

    /// No good key.
    pub fn is_empty(&self) -> bool {
        self.values.iter().all(Option::is_none)
    }

    /// The warnings among the notes.
    pub fn warnings(&self) -> impl Iterator<Item = &Note> {
        self.notes.iter().filter(|note| note.is_warning())
    }

    /// The whole file was ignored ([`Note::is_whole_file`]).
    pub fn ignored_whole(&self) -> bool {
        self.notes.iter().any(Note::is_whole_file)
    }

    /// This read, or when the whole file was ignored, `last`'s keys (the
    /// last good read of the same file) with this read's notes. A missing
    /// file is not a failed read: it empties its level.
    pub fn or_last_good(mut self, last: Option<&Layer>) -> Layer {
        if let Some(last) = last.filter(|_| self.ignored_whole()) {
            self.values = last.values;
            self.lines = last.lines;
        }
        self
    }

    /// The good keys as TOML, one `key = value` line each, in the order of
    /// [`Key::ALL`]: what the relay sends (about 950 bytes with every key,
    /// under the protocol's 2048). The relay's own keys ([`Class::Node`],
    /// `min-size`) stay with the relay: the daemon never needs them.
    pub fn to_toml(&self) -> String {
        let mut text = String::new();
        for key in Key::ALL
            .into_iter()
            .filter(|key| key.class() != Some(Class::Node))
        {
            if let Some(value) = self.get(key) {
                text.push_str(key.name());
                text.push_str(" = ");
                text.push_str(&value.to_string());
                text.push('\n');
            }
        }
        text
    }
}

/// Reads one level from its bytes, never refusing it (the rules in this
/// module's head); `path` names it in the notes.
pub fn read_layer(source: Source, path: &Path, bytes: &[u8]) -> Layer {
    let mut layer = Layer::empty(source, path);
    read_into(&mut layer, bytes, None);
    layer
}

/// Reads `bytes` into the empty `layer`; `preset` takes the keys only a
/// preset has, when the file is a preset ([`preset::read`]).
fn read_into(layer: &mut Layer, bytes: &[u8], preset: Option<&mut preset::Info>) {
    let path = layer.path.clone();
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            let (line, column) = position(bytes, error.valid_up_to());
            layer.notes.push(Note::Syntax {
                path,
                line,
                column,
                message: "not UTF-8 text".into(),
            });
            return;
        }
    };
    match DeTable::parse(text) {
        Ok(table) => {
            let mut reader = Reader {
                layer: &mut *layer,
                text,
                preset,
                aliased: Vec::new(),
            };
            reader.table(table.get_ref());
            reader.aliases();
            layer.notes.sort_by_key(Note::line);
        }
        Err(error) => {
            let (line, column) = position(bytes, error.span().map_or(0, |span| span.start));
            layer.notes.push(Note::Syntax {
                path,
                line,
                column,
                message: error.message().to_owned(),
            });
        }
    }
}

/// The bytes of a settings or preset file: `None` when it is missing; a
/// [`Note::Unreadable`] when it is over [`MAX_BYTES`] or cannot be read.
fn load(path: &Path) -> Result<Option<Vec<u8>>, Note> {
    let unreadable = |why: String| Note::Unreadable {
        path: path.to_owned(),
        why,
    };
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(unreadable(error.to_string())),
    };
    let mut bytes = Vec::new();
    match file.take(MAX_BYTES + 1).read_to_end(&mut bytes) {
        Ok(_) if bytes.len() as u64 > MAX_BYTES => {
            Err(unreadable(format!("over {} KiB", MAX_BYTES / 1024)))
        }
        Ok(_) => Ok(Some(bytes)),
        Err(error) => Err(unreadable(error.to_string())),
    }
}

/// Reads one level's file: missing, an empty level with no note; over
/// [`MAX_BYTES`] or unreadable, an empty level with [`Note::Unreadable`].
pub fn read_file(source: Source, path: &Path) -> Layer {
    match load(path) {
        Ok(Some(bytes)) => read_layer(source, path, &bytes),
        Ok(None) => Layer::empty(source, path),
        Err(note) => {
            let mut layer = Layer::empty(source, path);
            layer.notes.push(note);
            layer
        }
    }
}

/// The file of `sensor`'s defaults under the shipped folder `data`:
/// `<data>/sensor-defaults/<sensor>.toml`. `None` unless `sensor` is a valid
/// [`Name`]: a path is never formed from a name that was not checked.
pub fn sensor_defaults_path(data: &Path, sensor: &str) -> Option<PathBuf> {
    let name = Name::new(sensor).ok()?;
    Some(
        data.join(SENSOR_DEFAULTS_DIR)
            .join(format!("{name}.{SENSOR_DEFAULTS_EXTENSION}")),
    )
}

/// The sensor level for `sensor`: its defaults file under the shipped
/// folder `data`, read by [`read_file`] as [`Source::Sensor`] (so bounded by
/// [`MAX_BYTES`], with the same notes). `None`, no level and no note, when
/// the name is not a valid [`Name`], when the file is missing, and when it
/// holds no key and no note (an empty file or comments only).
pub fn read_sensor_defaults(data: &Path, sensor: &str) -> Option<Layer> {
    let path = sensor_defaults_path(data, sensor)?;
    let layer = read_file(Source::Sensor, &path);
    (!layer.is_empty() || !layer.notes.is_empty()).then_some(layer)
}

/// The file of the generic defaults under the shipped folder `data`:
/// `<data>/sensor-defaults/unmeasured.toml`.
pub fn unmeasured_defaults_path(data: &Path) -> PathBuf {
    data.join(SENSOR_DEFAULTS_DIR)
        .join(format!("{UNMEASURED_DEFAULTS}.{SENSOR_DEFAULTS_EXTENSION}"))
}

/// Whether the stack has not been measured on `sensor`: it is not in
/// `<data>/measured-sensors.toml`, or in the compiled-in copy of that list
/// when the folder holds no such file or there is no folder (`data` is
/// `None`). A list that cannot be read, is over its bound or holds a fault
/// says false: with no list to trust, no sensor is taken for one the
/// generic defaults are for. The name is not checked here.
pub fn is_unmeasured(data: Option<&Path>, sensor: &str) -> bool {
    let built_in = || Some(MEASURED_BUILT_IN.as_bytes().to_vec());
    let bytes = match data {
        Some(dir) => match load(&dir.join(MEASURED_FILE)) {
            Ok(Some(bytes)) => Some(bytes),
            Ok(None) => built_in(),
            Err(_) => None,
        },
        None => built_in(),
    };
    bytes
        .and_then(|bytes| measured::parse(&bytes).ok())
        .is_some_and(|list| !measured::is_measured(&list, sensor))
}

/// The file the sensor level of `sensor` is read from under the shipped
/// folder `data`: the sensor's own file ([`sensor_defaults_path`]) when it
/// exists or when the sensor has been measured, else the generic file
/// ([`unmeasured_defaults_path`]). `None` unless `sensor` is a valid
/// [`Name`]. The daemon and the tool both choose the file here, so that they
/// never disagree.
pub fn sensor_level_path(data: &Path, sensor: &str) -> Option<PathBuf> {
    let own = sensor_defaults_path(data, sensor)?;
    if own.exists() || !is_unmeasured(Some(data), sensor) {
        return Some(own);
    }
    Some(unmeasured_defaults_path(data))
}

/// The sensor level for `sensor`: the file [`sensor_level_path`] names, read
/// by [`read_file`] as [`Source::Sensor`]. `None`, no level and no note,
/// when the name is not a valid [`Name`], when the file is missing, and when
/// it holds no key and no note (an empty file or comments only).
pub fn sensor_level(data: &Path, sensor: &str) -> Option<Layer> {
    let path = sensor_level_path(data, sensor)?;
    let layer = read_file(Source::Sensor, &path);
    (!layer.is_empty() || !layer.notes.is_empty()).then_some(layer)
}

/// The generic defaults of the compiled-in copy, for `sensor` when it is not
/// one the stack has been measured on and a run has no shipped folder at all
/// (the daemon started from the build tree). `None` for a name that is not
/// a valid [`Name`] and for a measured sensor.
pub fn built_in_sensor_level(sensor: &str) -> Option<Layer> {
    Name::new(sensor).ok()?;
    is_unmeasured(None, sensor).then(|| {
        read_layer(
            Source::Sensor,
            Path::new(UNMEASURED_BUILT_IN_PATH),
            UNMEASURED_BUILT_IN.as_bytes(),
        )
    })
}

/// Whether `layer` is the generic defaults read as a sensor level, from the
/// shipped folder or from the compiled-in copy.
pub fn is_unmeasured_level(layer: &Layer) -> bool {
    let file = layer.path.file_name().and_then(|name| name.to_str());
    layer.source == Source::Sensor && file == Some("unmeasured.toml")
}

/// The folders of the three levels, each holding [`FILE_NAME`] and the
/// presets' folder [`preset::DIR_NAME`]; the sensor level lives in the
/// shipped level's folder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Folders {
    pub shipped: Option<PathBuf>,
    pub machine: PathBuf,
    pub user: Option<PathBuf>,
}

impl Folders {
    /// The installed folders, the user's from the environment
    /// ([`user_folder`]).
    pub fn installed() -> Folders {
        Folders {
            shipped: Some(PathBuf::from(SHIPPED_DIR)),
            machine: PathBuf::from(MACHINE_DIR),
            user: user_folder(),
        }
    }

    /// The three levels' files, read now, lowest first, then the layer of
    /// the preset they pick, if they pick one ([`preset::layer`]; the
    /// sensor is not known here, so a preset made for one sensor applies).
    pub fn read(&self) -> Vec<Layer> {
        self.read_for(None)
    }

    /// [`Folders::read`] for a camera whose sensor is `sensor`: the sensor
    /// level, the sensor's defaults file under the shipped folder (the
    /// generic file for a sensor the stack has not been measured on and that
    /// has none, [`sensor_level`]), comes between the shipped and the
    /// machine levels (none without a shipped folder, for a name that is not
    /// a [`Name`], or without the file), and a preset made for another
    /// sensor is not applied. `read_for(None)` is [`Folders::read`].
    pub fn read_for(&self, sensor: Option<&str>) -> Vec<Layer> {
        let mut layers = Vec::with_capacity(5);
        if let Some(dir) = &self.shipped {
            layers.push(read_file(Source::Shipped, &dir.join(FILE_NAME)));
            layers.extend(sensor.and_then(|sensor| sensor_level(dir, sensor)));
        }
        layers.push(read_file(Source::Machine, &self.machine.join(FILE_NAME)));
        if let Some(dir) = &self.user {
            layers.push(read_file(Source::User, &dir.join(FILE_NAME)));
        }
        let found = preset::wanted(&layers).and_then(|wanted| self.presets().read(wanted.name));
        layers.extend(preset::layer(&layers, found.as_ref(), sensor));
        layers
    }

    /// The three levels' presets folders, lowest first.
    pub fn presets(&self) -> preset::Shelves {
        let levels = [
            (Source::Shipped, self.shipped.as_ref()),
            (Source::Machine, Some(&self.machine)),
            (Source::User, self.user.as_ref()),
        ];
        preset::Shelves {
            folders: levels
                .into_iter()
                .filter_map(|(source, dir)| Some((source, dir?.join(preset::DIR_NAME))))
                .collect(),
        }
    }
}

/// `$XDG_CONFIG_HOME/hyprnux/camera`, else `$HOME/.config/hyprnux/camera`
/// (a relative `XDG_CONFIG_HOME` is ignored, as the XDG rules say); `None`
/// without either.
pub fn user_folder() -> Option<PathBuf> {
    let absolute = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|path| path.is_absolute())
    };
    let config =
        absolute("XDG_CONFIG_HOME").or_else(|| absolute("HOME").map(|h| h.join(".config")));
    config.map(|dir| dir.join("hyprnux").join("camera"))
}

/// The line and column (both from 1, the column in characters) of byte
/// `at` in `bytes`.
fn position(bytes: &[u8], at: usize) -> (usize, usize) {
    let at = at.min(bytes.len());
    let start = bytes[..at]
        .iter()
        .rposition(|&b| b == b'\n')
        .map_or(0, |i| i + 1);
    let line = bytes[..start].iter().filter(|&&b| b == b'\n').count() + 1;
    let column = String::from_utf8_lossy(&bytes[start..at]).chars().count() + 1;
    (line, column)
}

/// The source line holding byte `at` of `text`, trimmed.
fn row_at(text: &str, at: usize) -> &str {
    let at = at.min(text.len());
    let start = text[..at].rfind('\n').map_or(0, |i| i + 1);
    let end = text[at..].find('\n').map_or(text.len(), |i| at + i);
    text.get(start..end).unwrap_or("").trim()
}

/// One parsed file being read into its level.
struct Reader<'l, 't> {
    layer: &'l mut Layer,
    text: &'t str,
    /// The keys only a preset has, when the file is a preset.
    preset: Option<&'l mut preset::Info>,
    /// The good values met under another name ([`ALIASES`]), with that
    /// name and its line: they apply once the whole file is read.
    aliased: Vec<(&'static str, Key, Value, usize)>,
}

impl Reader<'_, '_> {
    fn line(&self, at: usize) -> usize {
        position(self.text.as_bytes(), at).0
    }

    /// The top of the file: flat keys, headers, dotted keys.
    fn table(&mut self, table: &DeTable<'_>) {
        for (key, value) in table {
            let name: &str = key.get_ref();
            let at = key.span().start;
            if row_at(self.text, at).starts_with('[') {
                self.header(value, at);
            } else if self.is_dotted(key.span().end) {
                self.dotted(name, value, at);
            } else {
                self.key(name, value, at);
            }
        }
    }

    /// The key whose name ends at `end` is followed by a dot.
    fn is_dotted(&self, end: usize) -> bool {
        self.text
            .get(end..)
            .unwrap_or("")
            .trim_start_matches(['"', '\'', ' ', '\t'])
            .starts_with('.')
    }

    /// One note per header line of the table that starts at `at`, and of
    /// every table under it (`[a]`, `[a.b]`, `[[a]]` given twice).
    fn header(&mut self, value: &Spanned<DeValue<'_>>, at: usize) {
        let mut lines = vec![self.line(at)];
        Self::header_lines(self.text, value, &mut lines);
        lines.sort_unstable();
        lines.dedup();
        for line in lines {
            let row = self.text.lines().nth(line - 1).unwrap_or("");
            let header = row.split_once('#').map_or(row, |(h, _)| h).trim();
            self.layer.notes.push(Note::Table {
                path: self.layer.path.clone(),
                line,
                header: header.to_owned(),
            });
        }
    }

    /// The header lines met in the tables under `value`.
    fn header_lines(text: &str, value: &Spanned<DeValue<'_>>, lines: &mut Vec<usize>) {
        let visit = |table: &DeTable<'_>, lines: &mut Vec<usize>| {
            for (key, inner) in table {
                let at = key.span().start;
                if row_at(text, at).starts_with('[') {
                    lines.push(position(text.as_bytes(), at).0);
                }
                Self::header_lines(text, inner, lines);
            }
        };
        match value.get_ref() {
            DeValue::Table(table) => visit(table, lines),
            DeValue::Array(items) => {
                for item in items {
                    let at = item.span().start;
                    if row_at(text, at).starts_with('[') {
                        lines.push(position(text.as_bytes(), at).0);
                    }
                    if let DeValue::Table(table) = item.get_ref() {
                        visit(table, lines);
                    }
                }
            }
            _ => {}
        }
    }

    /// One note per leaf of a dotted key.
    fn dotted(&mut self, prefix: &str, value: &Spanned<DeValue<'_>>, at: usize) {
        match value.get_ref() {
            DeValue::Table(table) => {
                for (key, inner) in table {
                    let name = format!("{prefix}.{}", key.get_ref());
                    if self.is_dotted(key.span().end) {
                        self.dotted(&name, inner, key.span().start);
                    } else {
                        self.layer.notes.push(Note::Dotted {
                            path: self.layer.path.clone(),
                            line: self.line(key.span().start),
                            key: name,
                        });
                    }
                }
            }
            _ => self.layer.notes.push(Note::Dotted {
                path: self.layer.path.clone(),
                line: self.line(at),
                key: prefix.to_owned(),
            }),
        }
    }

    /// The text of `value` as the file writes it, cut for a note.
    fn found(&self, value: &Spanned<DeValue<'_>>) -> String {
        let found = self.text.get(value.span()).unwrap_or("").trim();
        match found.char_indices().nth(FOUND_CHARS) {
            Some((cut, _)) => format!("{}…", &found[..cut]),
            None => found.to_owned(),
        }
    }

    /// A key a preset file treats apart: `preset` (ignored) and the keys
    /// only a preset has. False for any other key, or in a `config.toml`.
    fn preset_key(&mut self, name: &str, value: &Spanned<DeValue<'_>>, line: usize) -> bool {
        if self.preset.is_none() {
            return false;
        }
        let path = self.layer.path.clone();
        if name == Key::Preset.name() {
            self.layer.notes.push(Note::PresetChained { path, line });
            return true;
        }
        let text = match value.get_ref() {
            DeValue::String(text) => Some(text.as_ref()),
            _ => None,
        };
        let found = self.found(value);
        let Some(info) = self.preset.as_deref_mut() else {
            return false;
        };
        match info.take(name, text, line) {
            Ok(taken) => taken,
            Err((key, allowed)) => {
                self.layer.notes.push(Note::PresetText {
                    path,
                    line,
                    key,
                    found,
                    allowed,
                });
                true
            }
        }
    }

    /// A key under another name ([`ALIASES`]): its good value waits for
    /// the end of the file ([`Reader::aliases`]); a bad one is noted. False
    /// for a name that is no alias.
    fn alias(&mut self, name: &str, value: &Spanned<DeValue<'_>>, line: usize) -> bool {
        let Some(&(alias, key)) = ALIASES.iter().find(|(alias, _)| *alias == name) else {
            return false;
        };
        match key.check(value.get_ref()) {
            Some(good) => self.aliased.push((alias, key, good, line)),
            None => {
                let found = Some(self.found(value));
                self.layer.notes.push(Note::Alias {
                    path: self.layer.path.clone(),
                    line,
                    alias,
                    key,
                    found,
                });
            }
        }
        true
    }

    /// Once the file is read: each alias's value goes to its key when the
    /// file has no good line of the key itself; otherwise the key wins, and
    /// the alias gets a note.
    fn aliases(&mut self) {
        for (alias, key, value, line) in std::mem::take(&mut self.aliased) {
            if self.layer.get(key).is_some() {
                self.layer.notes.push(Note::Alias {
                    path: self.layer.path.clone(),
                    line,
                    alias,
                    key,
                    found: None,
                });
            } else if self.layer.set(key, value) {
                self.layer.lines[key.index()] = line;
            }
        }
    }

    /// The old on/off form of `sharpness` (the libcamera stack's switch):
    /// `true` is read as 1, `false` as 0, with a note. False for any other
    /// key or value.
    fn migrate(&mut self, key: Key, value: &Spanned<DeValue<'_>>, line: usize) -> bool {
        let (Key::Sharpness, DeValue::Boolean(on)) = (key, value.get_ref()) else {
            return false;
        };
        let read_as = Value::Sharpness(if *on {
            Sharpness::new(1.0).unwrap_or(Sharpness::NEUTRAL)
        } else {
            Sharpness::NEUTRAL
        });
        if self.layer.set(key, read_as) {
            self.layer.lines[key.index()] = line;
        }
        let found = self.found(value);
        self.layer.notes.push(Note::Migrated {
            path: self.layer.path.clone(),
            line,
            key,
            found,
            read_as: read_as.to_string(),
        });
        true
    }

    /// One flat key and its value.
    fn key(&mut self, name: &str, value: &Spanned<DeValue<'_>>, at: usize) {
        let (path, line) = (self.layer.path.clone(), self.line(at));
        if self.preset_key(name, value, line) || self.alias(name, value, line) {
            return;
        }
        let Some(key) = Key::from_name(name) else {
            let key = name.to_owned();
            self.layer.notes.push(if OTHER_STACK.contains(&name) {
                Note::OtherStack { path, line, key }
            } else {
                Note::Unknown { path, line, key }
            });
            return;
        };
        if self.preset.is_some() && key.class() == Some(Class::Node) {
            self.layer.notes.push(Note::NotInPreset { path, line, key });
            return;
        }
        let sensor_level = self.layer.source == Source::Sensor;
        if let Some(why) = SensorRefusal::of_key(key).filter(|_| sensor_level) {
            self.layer.notes.push(Note::SensorLevel {
                path,
                line,
                key,
                why,
            });
            return;
        }
        if self.migrate(key, value, line) {
            return;
        }
        match key.check(value.get_ref()) {
            // A preset other than "none" is not read at the sensor level.
            Some(Value::Preset(Some(_))) if sensor_level => {
                self.layer.notes.push(Note::SensorLevel {
                    path,
                    line,
                    key,
                    why: SensorRefusal::NamedPreset,
                });
            }
            Some(good) => {
                if self.layer.set(key, good) {
                    self.layer.lines[key.index()] = line;
                }
            }
            None => {
                let found = self.found(value);
                self.layer.notes.push(Note::Value {
                    path,
                    line,
                    key,
                    found,
                });
            }
        }
    }
}

/// Every key's value in effect, with its level.
#[derive(Debug, Clone, PartialEq)]
pub struct Effective {
    pub settings: CameraSettings,
    values: [Value; KEYS],
    from: [Source; KEYS],
    /// The keys whose value is the preset's.
    by_preset: [bool; KEYS],
    /// The preset whose keys took part in the merge.
    preset: Option<PresetName>,
    /// What the merge changed ([`Note::Sensor`]).
    pub notes: Vec<Note>,
}

impl Effective {
    /// The manual gain asked for was beyond the sensor's bound, so [`settle`]
    /// gave the exposure of the level below (the note it poses): the `clamp`
    /// line of the `served` file says it.
    pub fn gain_beyond_sensor(&self) -> bool {
        self.notes
            .iter()
            .any(|note| matches!(note, Note::Sensor { gain: true, .. }))
    }

    pub const fn value(&self, key: Key) -> Value {
        self.values[key.index()]
    }

    /// The level `key`'s value comes from. For a preset's key, the level of
    /// the file that picks the preset ([`Effective::from_preset`]).
    pub const fn source(&self, key: Key) -> Source {
        self.from[key.index()]
    }

    /// `key`'s value is the preset's.
    pub const fn from_preset(&self, key: Key) -> bool {
        self.by_preset[key.index()]
    }

    /// The preset that applies: its keys took part in the merge (none when
    /// the preset picked is missing or made for another sensor).
    pub const fn preset(&self) -> Option<PresetName> {
        self.preset
    }

    /// The key `min-size`: the smallest size the relay offers (not in
    /// [`CameraSettings`], as only the relay reads it).
    pub const fn min_size(&self) -> MinSize {
        match self.value(Key::MinSize) {
            Value::MinSize(min) => min,
            _ => MinSize::DEFAULT,
        }
    }

    /// The key `matrix`: the strength of the sensor's colour matrices.
    pub const fn matrix(&self) -> Matrix {
        match self.value(Key::Matrix) {
            Value::Matrix(matrix) => matrix,
            _ => Matrix::NONE,
        }
    }
}

/// Every key from the highest level that holds a good value, in any order
/// of `layers` (of one source, the later wins); the code default when none
/// does. A preset's layer ([`preset::layer`]) ranks under the file of its
/// level and over the levels below.
pub fn merge(layers: &[Layer]) -> Effective {
    let mut values = Key::ALL.map(Key::default_value);
    let mut rank = [(Source::BuiltIn, false); KEYS];
    let mut by_preset = [false; KEYS];
    for key in Key::ALL {
        let i = key.index();
        for layer in layers {
            if let Some(value) = layer.get(key) {
                if layer.rank() >= rank[i] {
                    values[i] = value;
                    rank[i] = layer.rank();
                    by_preset[i] = layer.is_preset();
                }
            }
        }
    }
    let preset = layers
        .iter()
        .filter(|layer| !layer.is_empty())
        .find_map(Layer::preset_name);
    Effective {
        settings: settings_of(&values),
        values,
        from: rank.map(|(source, _)| source),
        by_preset,
        preset,
        notes: Vec::new(),
    }
}

/// [`merge`], then the sensor's bounds (TREATMENT.md 4.6): a manual
/// exposure the sensor does not allow ([`CameraSettings::fits`]) is
/// replaced by the exposure keys of the next level down whose merge fits,
/// finally the built-in `auto`, with one [`Note::Sensor`].
pub fn settle(layers: &[Layer], sensor: &SensorDescription, mode: &Mode) -> Effective {
    let mut effective = merge(layers);
    let Err(error) = effective.settings.fits(sensor, mode) else {
        return effective;
    };
    const GROUP: [Key; 3] = [Key::Exposure, Key::ExposureUs, Key::Gain];
    let top = GROUP.map(|key| effective.source(key)).into_iter().max();
    // The levels below the exposure's, highest first; the built-in level
    // is `auto`, which always fits.
    let candidate = Source::ALL
        .into_iter()
        .rev()
        .filter(|source| top.is_some_and(|top| *source < top))
        .map(|ceiling| {
            let kept: Vec<Layer> = layers
                .iter()
                .filter(|layer| layer.source <= ceiling)
                .cloned()
                .collect();
            merge(&kept)
        })
        .find(|candidate| candidate.settings.fits(sensor, mode).is_ok())
        .unwrap_or_else(|| merge(&[]));
    for key in GROUP {
        effective.values[key.index()] = candidate.value(key);
        effective.from[key.index()] = candidate.source(key);
        effective.by_preset[key.index()] = candidate.from_preset(key);
    }
    effective.settings = settings_of(&effective.values);
    let instead = match candidate.value(Key::Exposure) {
        Value::Who(who) => who.word(),
        _ => "auto",
    };
    let source = candidate.source(Key::Exposure);
    effective.notes.push(Note::Sensor {
        gain: matches!(error, crate::settings::SettingsError::Gain { .. }),
        why: error.to_string(),
        instead: if source == Source::BuiltIn {
            instead.to_owned()
        } else {
            format!("{instead} (the {} level)", source.name())
        },
    });
    effective
}

/// The settings of a full set of values (each of its key's kind, as
/// [`Layer::set`] and [`Key::check`] keep them).
fn settings_of(values: &[Value; KEYS]) -> CameraSettings {
    let mut settings = CameraSettings::default();
    let (mut exposure, mut exposure_us, mut gain) =
        (Who::Auto, ExposureUs::DEFAULT, GainX::DEFAULT);
    let (mut white, mut kelvin) = (Who::Auto, Kelvin::DEFAULT);
    for key in Key::ALL {
        match (key, values[key.index()]) {
            (Key::Treatment, Value::Treatment(t)) => settings.treatment = t,
            (Key::Detail, Value::Detail(d)) => settings.detail = d,
            (Key::Temporal, Value::Flag(on)) => settings.temporal = on,
            (Key::Brightness, Value::Brightness(v)) => settings.ev_comp = v,
            (Key::Contrast, Value::Contrast(v)) => settings.contrast = v,
            (Key::Gamma, Value::Gamma(v)) => settings.gamma = v,
            (Key::Saturation, Value::Saturation(v)) => settings.saturation = v,
            (Key::Exposure, Value::Who(w)) => exposure = w,
            (Key::ExposureUs, Value::ExposureUs(v)) => exposure_us = v,
            (Key::Gain, Value::Gain(v)) => gain = v,
            (Key::WhiteBalance, Value::Who(w)) => white = w,
            (Key::Kelvin, Value::Kelvin(v)) => kelvin = v,
            (Key::Flicker, Value::Flicker(m)) => settings.flicker = m,
            (Key::SlowInDark, Value::Flag(on)) => settings.slow_in_dark = on,
            (Key::TemporalStrength, Value::TemporalStrength(v)) => settings.temporal_strength = v,
            (Key::Denoise, Value::Denoise(v)) => settings.denoise = v,
            (Key::Sharpness, Value::Sharpness(v)) => settings.sharpness = v,
            (Key::Reduction, Value::Reduction(r)) => settings.reduction = r,
            (Key::Vibrance, Value::Vibrance(v)) => settings.vibrance = v,
            (Key::Hue, Value::Hue(v)) => settings.hue = v,
            (Key::Highlights, Value::Highlights(h)) => settings.highlights = h,
            (Key::EvenLight, Value::EvenLight(e)) => settings.even_light = e,
            (Key::SitePattern, Value::Flag(on)) => settings.site_pattern = on,
            (Key::DigitalGain, Value::DigitalGain(d)) => settings.digital_gain = d,
            (Key::Temperature, Value::Temperature(v)) => settings.temperature = v,
            (Key::Tint, Value::Tint(v)) => settings.tint = v,
            (Key::RedGain, Value::RedGain(v)) => settings.red_gain = v,
            (Key::BlueGain, Value::BlueGain(v)) => settings.blue_gain = v,
            (Key::MixRg, Value::MixRg(v)) => settings.mix_rg = v,
            (Key::MixRb, Value::MixRb(v)) => settings.mix_rb = v,
            (Key::MixGr, Value::MixGr(v)) => settings.mix_gr = v,
            (Key::MixGb, Value::MixGb(v)) => settings.mix_gb = v,
            (Key::MixBr, Value::MixBr(v)) => settings.mix_br = v,
            (Key::MixBg, Value::MixBg(v)) => settings.mix_bg = v,
            (Key::AwbClip, Value::Flag(on)) => settings.awb_clip = on,
            _ => {}
        }
    }
    settings.exposure = match exposure {
        Who::Auto => ExposureMode::Auto,
        Who::Lock => ExposureMode::Lock,
        Who::Manual => ExposureMode::Manual { exposure_us, gain },
    };
    settings.white_balance = match white {
        Who::Auto => WhiteBalance::Auto,
        Who::Lock => WhiteBalance::Lock,
        Who::Manual => WhiteBalance::Manual { kelvin },
    };
    settings
}

#[cfg(test)]
mod tests;
