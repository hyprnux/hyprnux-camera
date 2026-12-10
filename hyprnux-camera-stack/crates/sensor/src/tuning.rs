//! A sensor's image data that can differ from one camera to another:
//! `sensors/<sensor>.toml`, flat keys in levels over the
//! sensor file's measured values and a module's calibration.
//!
//! | Level, lowest first | File | Read by |
//! |---|---|---|
//! | base | `sensors/<sensor>.yaml` ([`SensorDescription`]) | daemon |
//! | general | `/usr/share/hyprnux/camera/sensors/<sensor>.toml` | daemon |
//! | module | `<sensor>.<module>.calib.yaml` ([`Calibration`]): its colour groups `ccm`, `locus` and `lsc`, each replaced whole | daemon |
//! | computer | `/etc/hyprnux/camera/sensors/<sensor>.toml` | daemon |
//! | user | `~/.config/hyprnux/camera/sensors/<sensor>.toml` | relay, which sends its text (at most [`USER_MAX_BYTES`]) |
//!
//! Each key wins alone, highest level first ([`Levels`]). The keys:
//!
//! - `ccm-<kelvin> = [9 numbers]`: a colour matrix, white-balanced camera
//!   RGB to linear BT.709, row-major, rows summing to 1; `ccm-<kelvin> =
//!   []` removes the matrix a lower level gives at that temperature. The
//!   strength they apply at is `matrix` in `config.toml` (the aaa crate's
//!   colour path): 0, the default, applies none.
//! - `ccm-fallback-kelvin`: where the matrices are taken while no white
//!   locus gives a temperature ([`FALLBACK_KELVIN`] when no level names
//!   it).
//! - `locus-<kelvin> = [R/G, B/G]`: the camera's white under one light;
//!   with two or more, the white balance is calibrated. `[]` removes one.
//! - `shading-red`, `shading-green`, `shading-blue` = `[k1, k2, k3]`,
//!   `shading-centre = [x, y]`, `shading-strength`: a radial lens-shading
//!   gain 1 + strength·(k1 r² + k2 r⁴ + k3 r⁶), sampled once into the
//!   33 × 19 grid ([`LSC_NODES_X`] × [`LSC_NODES_Y`]). r is 1 at a corner
//!   of the frame; the centre moves by half-widths and half-heights
//!   (−1..1). Green serves Gr and Gb. A module's `lsc` holds unless a
//!   level above it names a shading key.
//! - `black-level = [R, Gr, Gb, B]`, `noise-k`, `noise-read`,
//!   `noise-at-analogue`, `noise-at-digital`, `quad-min-level`,
//!   `quad-warm-up`, `quad-ema`, `quad-cap`, `quad-bound`: the sensor
//!   file's measured values, replaced in the [`SensorDescription`]
//!   ([`Levels::description`]); they apply when a stream starts.
//! - `gain-unity-code`, `delay-exposure`, `delay-analogue-gain`: the
//!   analogue gain code of 1x and the control delays in frames, which the
//!   fallback for a sensor without a file assumes ([`crate::probe`]); a
//!   tester who measured them names them here, for any sensor.
//!
//! The ranges are [`crate::calib`]'s: coefficients −8..8, rows summing to
//! 1 within [`crate::calib::ROW_SUM_TOLERANCE`], ratios 0.05..20, shading
//! gains 1..4, temperatures 1429..10000 K (100..700 mired); a black level
//! is at most a quarter of the code range; `noise-k` is 1e-7..1e10 and
//! `noise-read` 0.01..1e10 (a probed sensor's guess can be anywhere in them,
//! `probe::NOISE_K_MIN`), the quad ranges the sensor file's.
//!
//! The rules are `config.toml`'s ([`crate::config`]): a mistake never stops
//! the camera, each gives a [`Note`]. A file that is not TOML gives no key
//! (the caller keeps its last good read, [`TuningLayer::or_last_good`]); a
//! table, a dotted key or an unknown key is ignored; a wrong value is
//! ignored at its level and the level below holds. A check that needs
//! several keys (the shading gains, the black level against the bit
//! depth) refuses its whole group, with one note, and the levels below the
//! group's hold.

use std::collections::BTreeMap;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};

use serde::de::value::Error as ValueError;
use serde::de::IntoDeserializer;
use serde::Deserialize;
use toml::de::{DeTable, DeValue};

use crate::calib::{
    Calibration, Ccm, CcmEntry, ChromaRatio, Locus, LocusPoint, LscEntry, LscPlane, Mired,
    LSC_NODES, LSC_NODES_X, LSC_NODES_Y,
};
use crate::description::SensorDescription;
use crate::probe::{NOISE_K_MAX, NOISE_K_MIN, NOISE_READ_MAX};
use crate::units::Name;

/// The levels' folder for these files, under each level's camera folder.
pub const DIR: &str = "sensors";

/// A larger file is not read.
pub const MAX_BYTES: u64 = 64 * 1024;

/// The most the relay sends of the user's file.
pub const USER_MAX_BYTES: usize = 1024;

/// The matrices' temperature while no white locus gives one, when no level
/// names `ccm-fallback-kelvin`.
pub const FALLBACK_KELVIN: u32 = 5000;

/// The temperatures a key may name: 100..700 mired.
pub const KELVIN_MIN: u32 = 1429;
pub const KELVIN_MAX: u32 = 10_000;

/// The range of `noise-k`, DN per electron: a decade beyond each end of what
/// the noise a probed sensor is given can be ([`NOISE_K_MIN`] and
/// [`NOISE_K_MAX`]), because a sensor's gain range makes its K anything from
/// well under 1 to hundreds of thousands (the OV08X40's own, 2.93, is one
/// point of it). Not the OV08X40's 2.1..6.4.
const NOISE_K_RANGE: (f64, f64) = (NOISE_K_MIN / 10.0, NOISE_K_MAX * 10.0);
/// The range of `noise-read`, DN²: the floor of a measured read noise, and a
/// decade over [`NOISE_READ_MAX`] (its own floor is 1, the part of the read
/// noise after the gain).
const NOISE_READ_RANGE: (f64, f64) = (0.01, NOISE_READ_MAX * 10.0);

/// `<sensor>.toml`.
pub fn file_name(sensor: &str) -> String {
    format!("{sensor}.toml")
}

/// The mired of `kelvin`.
fn mired_of(kelvin: u32) -> f64 {
    1e6 / f64::from(kelvin)
}

/// Something a read ignored, and why. It is never a refusal.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Note {
    pub path: PathBuf,
    /// The file's line, 0 for a note about no line.
    pub line: usize,
    pub message: String,
    whole: bool,
}

impl Note {
    /// The whole file was ignored: not TOML, or not read.
    pub const fn is_whole_file(&self) -> bool {
        self.whole
    }
}

impl fmt::Display for Note {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line > 0 {
            write!(f, "{}:{}: {}", self.path.display(), self.line, self.message)
        } else {
            write!(f, "{}: {}", self.path.display(), self.message)
        }
    }
}

/// The radial shading keys of one level.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Shading {
    red: Option<[f64; 3]>,
    green: Option<[f64; 3]>,
    blue: Option<[f64; 3]>,
    centre: Option<[f64; 2]>,
    strength: Option<f64>,
}

impl Shading {
    fn any(&self) -> bool {
        *self != Shading::default()
    }

    /// Each key of `self`, else `lower`'s.
    fn over(self, lower: Shading) -> Shading {
        Shading {
            red: self.red.or(lower.red),
            green: self.green.or(lower.green),
            blue: self.blue.or(lower.blue),
            centre: self.centre.or(lower.centre),
            strength: self.strength.or(lower.strength),
        }
    }
}

/// The sensor file's values one level replaces.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
struct Image {
    black: Option<[u32; 4]>,
    noise_k: Option<f64>,
    noise_read: Option<f64>,
    noise_analogue: Option<u32>,
    noise_digital: Option<u32>,
    quad_min_level: Option<f64>,
    quad_warm_up: Option<u32>,
    quad_ema: Option<f64>,
    quad_cap: Option<f64>,
    quad_bound: Option<f64>,
    gain_unity: Option<u32>,
    delay_exposure: Option<u32>,
    delay_analogue: Option<u32>,
}

impl Image {
    fn any(&self) -> bool {
        *self != Image::default()
    }

    /// Each key of `self`, else `lower`'s.
    fn over(self, lower: Image) -> Image {
        Image {
            black: self.black.or(lower.black),
            noise_k: self.noise_k.or(lower.noise_k),
            noise_read: self.noise_read.or(lower.noise_read),
            noise_analogue: self.noise_analogue.or(lower.noise_analogue),
            noise_digital: self.noise_digital.or(lower.noise_digital),
            quad_min_level: self.quad_min_level.or(lower.quad_min_level),
            quad_warm_up: self.quad_warm_up.or(lower.quad_warm_up),
            quad_ema: self.quad_ema.or(lower.quad_ema),
            quad_cap: self.quad_cap.or(lower.quad_cap),
            quad_bound: self.quad_bound.or(lower.quad_bound),
            gain_unity: self.gain_unity.or(lower.gain_unity),
            delay_exposure: self.delay_exposure.or(lower.delay_exposure),
            delay_analogue: self.delay_analogue.or(lower.delay_analogue),
        }
    }
}

/// One level's file read leniently: its good keys, and what it ignored.
#[derive(Debug, Clone, PartialEq)]
pub struct TuningLayer {
    /// The file, or what stands for it in notes (the relay's text).
    pub path: PathBuf,
    /// By kelvin; `None`: removed (`[]`).
    ccm: BTreeMap<u32, Option<Ccm>>,
    fallback: Option<u32>,
    locus: BTreeMap<u32, Option<[ChromaRatio; 2]>>,
    shading: Shading,
    image: Image,
    pub notes: Vec<Note>,
}

impl TuningLayer {
    /// A level with no key and no note (a missing file).
    pub fn empty(path: impl Into<PathBuf>) -> TuningLayer {
        TuningLayer {
            path: path.into(),
            ccm: BTreeMap::new(),
            fallback: None,
            locus: BTreeMap::new(),
            shading: Shading::default(),
            image: Image::default(),
            notes: Vec::new(),
        }
    }

    /// No good key.
    pub fn is_empty(&self) -> bool {
        self.ccm.is_empty()
            && self.fallback.is_none()
            && self.locus.is_empty()
            && !self.shading.any()
            && !self.image.any()
    }

    /// The whole file was ignored ([`Note::is_whole_file`]).
    pub fn ignored_whole(&self) -> bool {
        self.notes.iter().any(Note::is_whole_file)
    }

    /// This read, or when the whole file was ignored, `last`'s keys (the
    /// last good read of the same file) with this read's notes.
    pub fn or_last_good(self, last: Option<&TuningLayer>) -> TuningLayer {
        match last.filter(|_| self.ignored_whole()) {
            Some(last) => TuningLayer {
                notes: self.notes,
                ..last.clone()
            },
            None => self,
        }
    }

    fn note(&mut self, line: usize, message: String) {
        self.notes.push(Note {
            path: self.path.clone(),
            line,
            message,
            whole: false,
        });
    }

    fn whole(&mut self, line: usize, message: String) {
        self.notes.push(Note {
            path: self.path.clone(),
            line,
            message,
            whole: true,
        });
    }
}

/// Reads one level from its bytes, never refusing it; `path` names it in
/// the notes.
pub fn read_layer(path: &Path, bytes: &[u8]) -> TuningLayer {
    let mut layer = TuningLayer::empty(path);
    let text = match std::str::from_utf8(bytes) {
        Ok(text) => text,
        Err(error) => {
            let line = line_at(bytes, error.valid_up_to());
            layer.whole(
                line,
                "not UTF-8 text; the file is ignored, its last good version stays".into(),
            );
            return layer;
        }
    };
    match DeTable::parse(text) {
        Ok(table) => {
            for (key, value) in table.get_ref() {
                let line = line_at(bytes, key.span().start);
                let found = text.get(value.span()).unwrap_or("").trim();
                read_key(&mut layer, key.get_ref(), value.get_ref(), line, found);
            }
            layer.notes.sort_by_key(|note| note.line);
        }
        Err(error) => {
            let line = line_at(bytes, error.span().map_or(0, |span| span.start));
            layer.whole(
                line,
                format!(
                    "not valid TOML: {}; the file is ignored, its last good version stays",
                    error.message()
                ),
            );
        }
    }
    layer
}

/// Reads one level's file: missing, an empty level with no note; over
/// [`MAX_BYTES`] or unreadable, an empty level ignored whole.
pub fn read_file(path: &Path) -> TuningLayer {
    let mut layer = TuningLayer::empty(path);
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return layer,
        Err(error) => {
            layer.whole(
                0,
                format!("not read ({error}); its last good version stays"),
            );
            return layer;
        }
    };
    let mut bytes = Vec::new();
    match file.take(MAX_BYTES + 1).read_to_end(&mut bytes) {
        Ok(_) if bytes.len() as u64 > MAX_BYTES => {
            layer.whole(
                0,
                format!(
                    "over {} KiB, not read; its last good version stays",
                    MAX_BYTES / 1024
                ),
            );
            layer
        }
        Ok(_) => read_layer(path, &bytes),
        Err(error) => {
            layer.whole(
                0,
                format!("not read ({error}); its last good version stays"),
            );
            layer
        }
    }
}

/// The user's text as the relay sends it: at most [`USER_MAX_BYTES`],
/// else ignored whole.
pub fn read_user(path: &Path, text: &str) -> TuningLayer {
    if text.len() > USER_MAX_BYTES {
        let mut layer = TuningLayer::empty(path);
        layer.whole(
            0,
            format!(
                "{} bytes, over the {USER_MAX_BYTES} the relay sends; ignored",
                text.len()
            ),
        );
        return layer;
    }
    read_layer(path, text.as_bytes())
}

/// The line (from 1) of byte `at`.
fn line_at(bytes: &[u8], at: usize) -> usize {
    bytes[..at.min(bytes.len())]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

/// The longest value text a note quotes.
const FOUND_CHARS: usize = 40;

fn read_key(layer: &mut TuningLayer, name: &str, value: &DeValue<'_>, line: usize, found: &str) {
    if matches!(value, DeValue::Table(_)) {
        layer.note(
            line,
            format!("{name}: a table or a dotted key, ignored: this file holds flat keys"),
        );
        return;
    }
    let read = match name {
        "ccm-fallback-kelvin" => kelvin_value(value).map(|k| layer.fallback = Some(k)),
        "shading-red" => numbers::<3>(value, -8.0, 8.0).map(|v| layer.shading.red = Some(v)),
        "shading-green" => numbers::<3>(value, -8.0, 8.0).map(|v| layer.shading.green = Some(v)),
        "shading-blue" => numbers::<3>(value, -8.0, 8.0).map(|v| layer.shading.blue = Some(v)),
        "shading-centre" => numbers::<2>(value, -1.0, 1.0).map(|v| layer.shading.centre = Some(v)),
        "shading-strength" => ranged(value, 0.0, 1.0).map(|v| layer.shading.strength = Some(v)),
        "black-level" => wholes::<4>(value, 0, 16_383).map(|v| layer.image.black = Some(v)),
        "noise-k" => {
            ranged(value, NOISE_K_RANGE.0, NOISE_K_RANGE.1).map(|v| layer.image.noise_k = Some(v))
        }
        "noise-read" => ranged(value, NOISE_READ_RANGE.0, NOISE_READ_RANGE.1)
            .map(|v| layer.image.noise_read = Some(v)),
        "noise-at-analogue" => {
            whole_in(value, 1, 65_535).map(|v| layer.image.noise_analogue = Some(v))
        }
        "noise-at-digital" => {
            whole_in(value, 1, 65_535).map(|v| layer.image.noise_digital = Some(v))
        }
        "quad-min-level" => ranged(value, 1.0, 255.0).map(|v| layer.image.quad_min_level = Some(v)),
        "quad-warm-up" => whole_in(value, 1, 64).map(|v| layer.image.quad_warm_up = Some(v)),
        "quad-ema" => ranged(value, 1.0 / 64.0, 1.0).map(|v| layer.image.quad_ema = Some(v)),
        "quad-cap" => ranged(value, 0.001, 0.25).map(|v| layer.image.quad_cap = Some(v)),
        "quad-bound" => ranged(value, 0.5, 0.95).map(|v| layer.image.quad_bound = Some(v)),
        "gain-unity-code" => whole_in(value, 1, 16_383).map(|v| layer.image.gain_unity = Some(v)),
        "delay-exposure" => whole_in(value, 0, 4).map(|v| layer.image.delay_exposure = Some(v)),
        "delay-analogue-gain" => {
            whole_in(value, 0, 4).map(|v| layer.image.delay_analogue = Some(v))
        }
        _ => {
            if let Some(kelvin) = suffix_kelvin(name, "ccm-") {
                kelvin
                    .and_then(|k| matrix(value).map(|m| (k, m)))
                    .map(|(k, m)| {
                        layer.ccm.insert(k, m);
                    })
            } else if let Some(kelvin) = suffix_kelvin(name, "locus-") {
                kelvin
                    .and_then(|k| white(value).map(|w| (k, w)))
                    .map(|(k, w)| {
                        layer.locus.insert(k, w);
                    })
            } else {
                layer.note(line, format!("unknown key {name:?}, ignored"));
                return;
            }
        }
    };
    if let Err(why) = read {
        let found = match found.char_indices().nth(FOUND_CHARS) {
            Some((cut, _)) => format!("{}…", &found[..cut]),
            None => found.to_owned(),
        };
        layer.note(line, format!("{name} = {found} ignored: {why}"));
    }
}

/// `<prefix><digits>`: the kelvin, checked; `None` for another name.
fn suffix_kelvin(name: &str, prefix: &str) -> Option<Result<u32, String>> {
    let digits = name.strip_prefix(prefix)?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(
        digits
            .parse()
            .ok()
            .filter(|k| (KELVIN_MIN..=KELVIN_MAX).contains(k))
            .ok_or_else(|| format!("the temperature is {KELVIN_MIN} to {KELVIN_MAX} K")),
    )
}

/// A TOML float or integer as a number.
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

fn ranged(value: &DeValue<'_>, min: f64, max: f64) -> Result<f64, String> {
    // NaN fails both comparisons.
    number(value)
        .filter(|v| *v >= min && *v <= max)
        .ok_or_else(|| format!("a number from {min} to {max} is expected"))
}

fn whole_in(value: &DeValue<'_>, min: u32, max: u32) -> Result<u32, String> {
    whole(value)
        .filter(|v| (min..=max).contains(v))
        .ok_or_else(|| format!("a whole number from {min} to {max} is expected"))
}

fn kelvin_value(value: &DeValue<'_>) -> Result<u32, String> {
    whole_in(value, KELVIN_MIN, KELVIN_MAX)
}

/// The array's numbers (any count).
fn array(value: &DeValue<'_>) -> Result<Vec<f64>, String> {
    let DeValue::Array(items) = value else {
        return Err("an array of numbers is expected".into());
    };
    items
        .iter()
        .map(|item| number(item.get_ref()).ok_or_else(|| "an array of numbers is expected".into()))
        .collect()
}

fn numbers<const N: usize>(value: &DeValue<'_>, min: f64, max: f64) -> Result<[f64; N], String> {
    let v = array(value)?;
    let v: [f64; N] = v
        .try_into()
        .map_err(|_| format!("{N} numbers are expected"))?;
    if v.iter().all(|x| *x >= min && *x <= max) {
        Ok(v)
    } else {
        Err(format!("each number is {min} to {max}"))
    }
}

fn wholes<const N: usize>(value: &DeValue<'_>, min: u32, max: u32) -> Result<[u32; N], String> {
    let message = || format!("{N} whole numbers from {min} to {max} are expected");
    let DeValue::Array(items) = value else {
        return Err(message());
    };
    let v: Vec<u32> = items
        .iter()
        .map(|item| whole(item.get_ref()).filter(|v| (min..=max).contains(v)))
        .collect::<Option<_>>()
        .ok_or_else(message)?;
    v.try_into().map_err(|_| message())
}

/// A matrix of 9 numbers, or `[]` (`None`: removed).
fn matrix(value: &DeValue<'_>) -> Result<Option<Ccm>, String> {
    let v = array(value)?;
    match v.len() {
        0 => Ok(None),
        9 => ccm_of(&v).map(Some),
        n => Err(format!("9 numbers (3 rows) or [] are expected, not {n}")),
    }
}

/// A white `[R/G, B/G]`, or `[]` (`None`: removed).
fn white(value: &DeValue<'_>) -> Result<Option<[ChromaRatio; 2]>, String> {
    let v = array(value)?;
    match v.as_slice() {
        [] => Ok(None),
        [r, b] => {
            let r = ChromaRatio::new(*r).map_err(|e| e.to_string())?;
            let b = ChromaRatio::new(*b).map_err(|e| e.to_string())?;
            Ok(Some([r, b]))
        }
        _ => Err("[R/G, B/G] or [] is expected".into()),
    }
}

// The calibration's matrix and grid keep their constructors private, so
// that every value passes the file's checks: these go through the same
// deserializers, fed from memory.

/// A matrix from 9 row-major numbers, with [`Ccm`]'s checks.
fn ccm_of(v: &[f64]) -> Result<Ccm, String> {
    let rows: Vec<Vec<f64>> = v.chunks(3).map(<[f64]>::to_vec).collect();
    Ccm::deserialize(IntoDeserializer::<ValueError>::into_deserializer(rows))
        .map_err(|e| e.to_string())
}

/// A shading plane from its node gains, with [`LscPlane`]'s checks.
fn plane_of(gains: Vec<f64>) -> Result<LscPlane, String> {
    LscPlane::deserialize(IntoDeserializer::<ValueError>::into_deserializer(gains))
        .map_err(|e| e.to_string())
}

/// The radial shading of `s`, sampled at the grid's nodes.
fn sample(s: &Shading, mired: Mired) -> Result<LscEntry, String> {
    let [cx, cy] = s.centre.unwrap_or([0.0; 2]);
    let strength = s.strength.unwrap_or(1.0);
    let half = [
        (LSC_NODES_X - 1) as f64 / 2.0,
        (LSC_NODES_Y - 1) as f64 / 2.0,
    ];
    let corner = half[0] * half[0] + half[1] * half[1];
    let plane = |k: Option<[f64; 3]>| {
        let [k1, k2, k3] = k.unwrap_or([0.0; 3]);
        let mut gains = Vec::with_capacity(LSC_NODES);
        for y in 0..LSC_NODES_Y {
            for x in 0..LSC_NODES_X {
                let dx = x as f64 - half[0] - cx * half[0];
                let dy = y as f64 - half[1] - cy * half[1];
                let r2 = (dx * dx + dy * dy) / corner;
                gains.push(1.0 + strength * r2 * (k1 + r2 * (k2 + r2 * k3)));
            }
        }
        plane_of(gains)
    };
    let green = plane(s.green)?;
    Ok(LscEntry {
        mired,
        r: plane(s.red)?,
        gr: green.clone(),
        gb: green,
        b: plane(s.blue)?,
    })
}

/// The colour data of one sensor, every level merged: what the colour
/// path (the aaa crate's `colour` module) and the white balance read.
#[derive(Debug, Clone, PartialEq)]
pub struct ColourData {
    sensor: Option<Name>,
    ccm: Vec<CcmEntry>,
    fallback_kelvin: u32,
    locus: Option<Locus>,
    lsc: Vec<LscEntry>,
}

impl Default for ColourData {
    fn default() -> ColourData {
        ColourData::none()
    }
}

impl ColourData {
    /// No matrix, no locus, no shading: the neutral colour path.
    pub const fn none() -> ColourData {
        ColourData {
            sensor: None,
            ccm: Vec::new(),
            fallback_kelvin: FALLBACK_KELVIN,
            locus: None,
            lsc: Vec::new(),
        }
    }

    /// A module's calibration alone.
    pub fn from_calibration(c: &Calibration) -> ColourData {
        ColourData {
            sensor: Some(c.sensor().clone()),
            ccm: c.ccm().to_vec(),
            fallback_kelvin: FALLBACK_KELVIN,
            locus: Some(c.locus().clone()),
            lsc: c.lsc().to_vec(),
        }
    }

    /// The sensor the data is for, when it says.
    pub fn sensor(&self) -> Option<&Name> {
        self.sensor.as_ref()
    }

    /// The matrices, mireds ascending (maybe none).
    pub fn ccm(&self) -> &[CcmEntry] {
        &self.ccm
    }

    /// The matrices' temperature while no locus gives one.
    pub const fn fallback_kelvin(&self) -> u32 {
        self.fallback_kelvin
    }

    pub fn fallback_mired(&self) -> f64 {
        mired_of(self.fallback_kelvin)
    }

    /// The white locus: calibrated white balance.
    pub fn locus(&self) -> Option<&Locus> {
        self.locus.as_ref()
    }

    /// The shading grids, mireds ascending (maybe none).
    pub fn lsc(&self) -> &[LscEntry] {
        &self.lsc
    }
}

/// A table by temperature: (mired, value), edited by a level's keys.
fn edit<T: Copy>(table: &mut Vec<(f64, T)>, keys: &BTreeMap<u32, Option<T>>) {
    for (&kelvin, value) in keys {
        let m = mired_of(kelvin);
        table.retain(|(at, _)| (at - m).abs() > 1e-9);
        if let Some(value) = value {
            table.push((m, *value));
        }
    }
}

/// The levels of one sensor, each optional, lowest first.
#[derive(Debug, Clone, Copy, Default)]
pub struct Levels<'a> {
    pub general: Option<&'a TuningLayer>,
    pub module: Option<&'a Calibration>,
    pub computer: Option<&'a TuningLayer>,
    pub user: Option<&'a TuningLayer>,
}

impl Levels<'_> {
    /// The TOML levels, lowest first.
    fn files(&self) -> impl Iterator<Item = &TuningLayer> {
        [self.general, self.computer, self.user]
            .into_iter()
            .flatten()
    }

    /// The TOML levels above the module's.
    fn above_module(&self) -> impl Iterator<Item = &TuningLayer> {
        [self.computer, self.user].into_iter().flatten()
    }

    /// The colour data of `sensor`, and what the merge refused (one line
    /// each).
    pub fn colour(&self, sensor: &Name) -> (ColourData, Vec<String>) {
        let mut notes = Vec::new();
        let mut ccm: Vec<(f64, Ccm)> = Vec::new();
        let mut locus: Vec<(f64, [ChromaRatio; 2])> = Vec::new();
        if let Some(general) = self.general {
            edit(&mut ccm, &general.ccm);
            edit(&mut locus, &general.locus);
        }
        if let Some(module) = self.module {
            ccm = module.ccm().iter().map(|e| (e.mired.get(), e.m)).collect();
            locus = module
                .locus()
                .points()
                .iter()
                .map(|p| (p.mired.get(), [p.r, p.b]))
                .collect();
        }
        for level in self.above_module() {
            edit(&mut ccm, &level.ccm);
            edit(&mut locus, &level.locus);
        }
        ccm.sort_by(|a, b| a.0.total_cmp(&b.0));
        locus.sort_by(|a, b| a.0.total_cmp(&b.0));
        let ccm: Vec<CcmEntry> = ccm
            .into_iter()
            .filter_map(|(m, c)| Mired::new(m).ok().map(|mired| CcmEntry { mired, m: c }))
            .collect();
        let points: Vec<LocusPoint> = locus
            .into_iter()
            .filter_map(|(m, [r, b])| Mired::new(m).ok().map(|mired| LocusPoint { mired, r, b }))
            .collect();
        let locus = match points.len() {
            0 => None,
            1 => {
                notes.push(
                    "one white locus point: two or more are needed, the white balance stays \
                     uncalibrated"
                        .to_owned(),
                );
                None
            }
            _ => match Locus::try_from(points) {
                Ok(locus) => Some(locus),
                Err(why) => {
                    notes.push(format!("the white locus is refused ({why})"));
                    None
                }
            },
        };
        let fallback_kelvin = self
            .files()
            .filter_map(|level| level.fallback)
            .last()
            .unwrap_or(FALLBACK_KELVIN);
        let radial = self
            .files()
            .fold(Shading::default(), |lower, level| level.shading.over(lower));
        let module_lsc = self.module.map(|m| m.lsc().to_vec());
        let named_above = self.above_module().any(|level| level.shading.any());
        let lsc = match module_lsc {
            Some(grids) if !named_above => grids,
            below => {
                if radial.any() {
                    let at = Mired::new(mired_of(fallback_kelvin));
                    match at
                        .map_err(|e| e.to_string())
                        .and_then(|m| sample(&radial, m))
                    {
                        Ok(entry) => vec![entry],
                        Err(why) => {
                            notes.push(format!("the shading keys are refused ({why})"));
                            below.unwrap_or_default()
                        }
                    }
                } else {
                    below.unwrap_or_default()
                }
            }
        };
        let data = ColourData {
            sensor: Some(sensor.clone()),
            ccm,
            fallback_kelvin,
            locus,
            lsc,
        };
        (data, notes)
    }

    /// A level names one of the sensor file's values.
    pub fn has_image_keys(&self) -> bool {
        self.files().any(|level| level.image.any())
    }

    /// The sensor file `file` (its `bytes`) with the levels' values in
    /// place of its own: the same file, read again, when no level names
    /// one. Refused whole when the values do not fit the file (a black
    /// level above a quarter of the code range, a quad key for a sensor
    /// without a quad field, a noise gain the file refuses).
    pub fn description(&self, file: &Path, bytes: &[u8]) -> Result<SensorDescription, String> {
        let image = self
            .files()
            .fold(Image::default(), |lower, level| level.image.over(lower));
        if !image.any() {
            return SensorDescription::from_yaml(file, bytes).map_err(|e| e.to_string());
        }
        let mut doc: serde_yaml::Value =
            serde_yaml::from_slice(bytes).map_err(|e| format!("{}: {e}", file.display()))?;
        if let Some(levels) = image.black {
            let bits = field(&mut doc, &["black_level", "bits"])?
                .as_u64()
                .filter(|b| (8..=14).contains(b))
                .ok_or("the sensor file's black_level.bits is not 8 to 14")?;
            let quarter = ((1u64 << bits) - 1) / 4;
            if levels.iter().any(|&l| u64::from(l) > quarter) {
                return Err(format!(
                    "black-level: each level is at most {quarter} at {bits} bits"
                ));
            }
            for (name, level) in ["r", "gr", "gb", "b"].into_iter().zip(levels) {
                *field(&mut doc, &["black_level", name])? = level.into();
            }
        }
        let mut set = |path: &[&str], value: Option<serde_yaml::Value>| match value {
            Some(value) => field(&mut doc, path).map(|slot| *slot = value),
            None => Ok(()),
        };
        set(&["noise", "k_dn_per_e"], image.noise_k.map(Into::into))?;
        set(&["noise", "read_dn2"], image.noise_read.map(Into::into))?;
        set(
            &["noise", "at", "analogue"],
            image.noise_analogue.map(Into::into),
        )?;
        set(
            &["noise", "at", "digital"],
            image.noise_digital.map(Into::into),
        )?;
        set(
            &["quad_field", "min_level_dn"],
            image.quad_min_level.map(Into::into),
        )?;
        set(
            &["quad_field", "warm_up"],
            image.quad_warm_up.map(Into::into),
        )?;
        set(&["quad_field", "ema"], image.quad_ema.map(Into::into))?;
        set(&["quad_field", "cap"], image.quad_cap.map(Into::into))?;
        set(&["quad_field", "bound"], image.quad_bound.map(Into::into))?;
        set(
            &["analogue_gain", "unity_code"],
            image.gain_unity.map(Into::into),
        )?;
        set(
            &["delays", "exposure"],
            image.delay_exposure.map(Into::into),
        )?;
        set(
            &["delays", "analogue_gain"],
            image.delay_analogue.map(Into::into),
        )?;
        let text = serde_yaml::to_string(&doc).map_err(|e| e.to_string())?;
        SensorDescription::from_yaml(file, text.as_bytes())
            .map_err(|e| format!("the sensor file with these values: {e}"))
    }
}

/// The value at `path` of the sensor file's mapping.
fn field<'v>(
    doc: &'v mut serde_yaml::Value,
    path: &[&str],
) -> Result<&'v mut serde_yaml::Value, String> {
    let mut at = doc;
    for key in path {
        at = at
            .get_mut(*key)
            .ok_or_else(|| format!("the sensor file has no {}", path.join(".")))?;
    }
    Ok(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHIPPED: &str = include_str!("../../../data/sensors/ov08x40.toml");
    const YAML: &[u8] = include_bytes!("../../../data/sensors/ov08x40.yaml");

    fn yaml_path() -> &'static Path {
        Path::new("ov08x40.yaml")
    }

    fn name() -> Name {
        Name::new("ov08x40").unwrap()
    }

    fn layer(text: &str) -> TuningLayer {
        read_layer(Path::new("test.toml"), text.as_bytes())
    }

    /// The old package's V1 matrices (O:presets/ov08x40-v1.yaml), CC0-1.0.
    const V1: [(u32, [f64; 9]); 10] = [
        (
            2700,
            [
                1.7072, -0.5134, -0.1938, -0.3948, 1.6204, -0.2256, -0.2410, -1.3826, 2.6234,
            ],
        ),
        (
            2900,
            [
                1.7260, -0.5496, -0.1764, -0.3584, 1.6376, -0.2792, -0.1658, -1.2536, 2.4192,
            ],
        ),
        (
            3700,
            [
                1.7168, -0.6048, -0.1122, -0.3050, 1.7036, -0.3986, -0.0732, -1.0260, 2.0990,
            ],
        ),
        (
            4600,
            [
                1.7316, -0.6340, -0.0976, -0.2628, 1.7934, -0.5304, -0.0376, -0.8920, 1.9296,
            ],
        ),
        (
            4800,
            [
                1.9756, -0.7782, -0.1974, -0.2314, 1.8720, -0.6408, -0.0008, -0.7784, 1.7794,
            ],
        ),
        (
            5900,
            [
                1.9718, -0.7662, -0.2056, -0.3292, 1.9092, -0.5800, -0.1102, -0.6928, 1.8030,
            ],
        ),
        (
            6500,
            [
                2.0802, -0.8608, -0.2194, -0.2210, 1.8596, -0.6388, -0.0186, -0.7058, 1.7244,
            ],
        ),
        (
            6900,
            [
                1.8598, -0.7718, -0.0880, -0.2444, 1.6964, -0.4520, -0.0438, -0.6180, 1.6616,
            ],
        ),
        (
            7100,
            [
                1.9438, -0.8024, -0.1414, -0.2460, 1.7954, -0.5494, -0.0228, -0.6850, 1.7076,
            ],
        ),
        (
            7200,
            [
                1.9522, -0.7944, -0.1578, -0.2952, 1.8362, -0.5410, -0.1150, -0.5942, 1.7094,
            ],
        ),
    ];

    #[test]
    fn the_shipped_file_reads_without_a_note() {
        let shipped = layer(SHIPPED);
        assert!(shipped.notes.is_empty(), "{:?}", shipped.notes);
        assert_eq!(shipped.ccm.len(), 10);
        assert_eq!(shipped.fallback, Some(5000));
        assert!(shipped.locus.is_empty() && !shipped.shading.any() && !shipped.image.any());
        // Its matrices are V3 = (V1 + identity) / 2, to the old files' 4
        // decimals.
        for (kelvin, v1) in V1 {
            let Some(Some(m)) = shipped.ccm.get(&kelvin) else {
                panic!("no ccm-{kelvin}");
            };
            for (i, row) in m.rows().iter().enumerate() {
                for (j, v3) in row.iter().enumerate() {
                    let identity = if i == j { 1.0 } else { 0.0 };
                    assert!((2.0 * v3 - identity - v1[3 * i + j]).abs() < 2e-4);
                }
            }
        }
    }

    /// Proof 1 of the plan's §G.4: the shipped levels leave the sensor
    /// file's values as they are.
    #[test]
    fn the_shipped_levels_leave_the_sensor_file_unchanged() {
        let alone = SensorDescription::from_yaml(yaml_path(), YAML).unwrap();
        let shipped = layer(SHIPPED);
        let levels = Levels {
            general: Some(&shipped),
            ..Levels::default()
        };
        assert!(!levels.has_image_keys());
        assert_eq!(levels.description(yaml_path(), YAML).unwrap(), alone);
        // The same values named explicitly go through the edit and give the
        // same description.
        let same = layer(
            "black-level = [64, 64, 64, 64]\nnoise-k = 2.93\nnoise-read = 13.81\n\
             noise-at-analogue = 1984\nnoise-at-digital = 2560\nquad-min-level = 8\n\
             quad-warm-up = 4\nquad-ema = 0.25\nquad-cap = 0.01\nquad-bound = 0.75\n",
        );
        assert!(same.notes.is_empty(), "{:?}", same.notes);
        let levels = Levels {
            general: Some(&shipped),
            computer: Some(&same),
            ..Levels::default()
        };
        assert!(levels.has_image_keys());
        assert_eq!(levels.description(yaml_path(), YAML).unwrap(), alone);
        // And the shipped colour data has the matrices, no locus, no
        // shading.
        let (colour, notes) = levels.colour(&name());
        assert!(notes.is_empty());
        assert_eq!(colour.ccm().len(), 10);
        assert!(colour.locus().is_none() && colour.lsc().is_empty());
        assert_eq!(colour.fallback_kelvin(), 5000);
        let mireds: Vec<f64> = colour.ccm().iter().map(|e| e.mired.get()).collect();
        assert!(mireds.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn a_higher_level_replaces_one_value_and_a_wrong_one_holds_the_level_below() {
        let general = layer("noise-k = 3.0\nquad-ema = 0.5\n");
        let computer = layer("noise-k = 4.0\nblack-level = [60, 61, 62, 63]\n");
        let user = read_user(Path::new("user"), "quad-ema = 7\n");
        assert_eq!(user.notes.len(), 1, "{:?}", user.notes);
        let levels = Levels {
            general: Some(&general),
            computer: Some(&computer),
            user: Some(&user),
            ..Levels::default()
        };
        let d = levels.description(yaml_path(), YAML).unwrap();
        assert_eq!(d.noise().k_dn_per_e(), 4.0);
        assert_eq!(d.noise().read_dn2(), 13.81);
        assert_eq!(d.black_level().levels(), [60, 61, 62, 63]);
        assert_eq!(d.quad_field().map(|q| q.ema()), Some(0.5));
        // A quarter of 1023 is 255.
        let high = layer("black-level = [256, 64, 64, 64]\n");
        let refused = Levels {
            computer: Some(&high),
            ..Levels::default()
        };
        assert!(refused.description(yaml_path(), YAML).is_err());
        // A noise gain outside the file's analogue range.
        let outside = layer("noise-at-analogue = 4000\n");
        let refused = Levels {
            user: Some(&outside),
            ..Levels::default()
        };
        assert!(refused.description(yaml_path(), YAML).is_err());
    }

    #[test]
    fn the_reader_keeps_good_keys_and_notes_the_rest() {
        let l = layer(
            "ccm-5000 = [1, 0, 0, 0, 1, 0, 0, 0, 1]\nccm-4000 = [2, 0, 0, 0, 1, 0, 0, 0, 1]\n\
             ccm-90 = []\nccm-abc = 1\nlocus-3000 = [0.5, 0.6]\nlocus-4000 = [0.01, 0.6]\n\
             shading-centre = [2, 0]\n[table]\nx = 1\na.b = 2\nshading-strength = 0.5\n",
        );
        assert_eq!(l.ccm.len(), 1);
        assert_eq!(l.locus.len(), 1);
        assert_eq!(l.shading.strength, None, "under the table header");
        // ccm-4000 (row sum), ccm-90 (kelvin), ccm-abc (unknown),
        // locus-4000 (ratio), shading-centre (range), [table].
        assert_eq!(l.notes.len(), 6, "{:#?}", l.notes);
        assert!(l.notes.iter().all(|n| !n.is_whole_file()));
        let broken = layer("ccm-5000 = [1, 0\n");
        assert!(broken.ignored_whole() && broken.is_empty());
        let kept = broken.clone().or_last_good(Some(&l));
        assert_eq!(kept.ccm, l.ccm);
        assert_eq!(kept.notes, broken.notes);
        let long = "# x\n".repeat(300);
        assert!(read_user(Path::new("user"), &long).ignored_whole());
    }

    #[test]
    fn the_module_replaces_the_groups_and_the_levels_above_edit_them() {
        let calib = Calibration::from_yaml(
            Path::new("ov08x40.test.calib.yaml"),
            calibration_yaml().as_bytes(),
        )
        .unwrap();
        let general = layer(
            "ccm-2700 = [1.2, -0.1, -0.1, 0, 1, 0, 0, 0, 1]\nlocus-2850 = [0.7, 0.4]\n\
             shading-red = [0.5, 0, 0]\nccm-fallback-kelvin = 4000\n",
        );
        let computer = layer("ccm-6500 = []\nlocus-6500 = [0.45, 0.75]\n");
        let levels = Levels {
            general: Some(&general),
            module: Some(&calib),
            computer: Some(&computer),
            ..Levels::default()
        };
        let (colour, notes) = levels.colour(&name());
        assert!(notes.is_empty(), "{notes:?}");
        // The module's two matrices, 6500 K removed above: 2850 K left.
        assert_eq!(colour.ccm().len(), 1);
        assert!((colour.ccm()[0].mired.get() - mired_of(2850)).abs() < 1e-9);
        // The module's locus (2850, 6500) with 6500 replaced.
        let points = colour.locus().unwrap().points();
        assert_eq!(points.len(), 2);
        assert_eq!(points[0].r.get(), 0.45);
        // The module's grid: the general level's shading is below it.
        assert_eq!(colour.lsc(), calib.lsc());
        assert_eq!(colour.fallback_kelvin(), 4000);
        // A shading key above the module: the radial grid.
        let user = layer("shading-red = [0.5, 0.1, 0]\nshading-strength = 0.5\n");
        let levels = Levels {
            user: Some(&user),
            ..levels
        };
        let (colour, _) = levels.colour(&name());
        let grid = &colour.lsc()[0];
        let r = grid.r.gains();
        // The centre is flat, a corner gets 1 + 0.5·(0.5 + 0.1).
        assert_eq!(r[9 * LSC_NODES_X + 16], 1.0);
        assert!((r[0] - 1.3).abs() < 1e-12);
        assert!(grid.gr.gains().iter().all(|&g| g == 1.0));
        // Gains under 1: refused, the module's grid holds.
        let dark = layer("shading-blue = [-0.5, 0, 0]\n");
        let levels = Levels {
            user: Some(&dark),
            ..levels
        };
        let (colour, notes) = levels.colour(&name());
        assert_eq!(notes.len(), 1);
        assert_eq!(colour.lsc(), calib.lsc());
        // One locus point alone: uncalibrated, with a note.
        let one = layer("locus-2850 = [0.7, 0.4]\n");
        let (colour, notes) = Levels {
            general: Some(&one),
            ..Levels::default()
        }
        .colour(&name());
        assert!(colour.locus().is_none() && notes.len() == 1);
    }

    /// A calibration file with two illuminants and flat grids.
    fn calibration_yaml() -> String {
        let flat = format!("[{}]", vec!["1.0"; LSC_NODES].join(", "));
        let grid = |mired: f64| {
            format!("  - {{mired: {mired}, r: {flat}, gr: {flat}, gb: {flat}, b: {flat}}}\n")
        };
        format!(
            "schema: hyprnux-camera-calib/1\ncalibration: {{sensor: ov08x40, module: test}}\n\
             provenance: made up for a test\nlocus:\n  - {{mired: {a}, r: 0.7, b: 0.4}}\n  \
             - {{mired: {b}, r: 0.5, b: 0.7}}\nccm:\n  - {{mired: {a}, m: [[1.5, -0.3, -0.2], \
             [-0.2, 1.4, -0.2], [0, -0.5, 1.5]]}}\n  - {{mired: {b}, m: [[1, 0, 0], [0, 1, 0], \
             [0, 0, 1]]}}\nlsc:\n{}{}",
            grid(mired_of(6500)),
            grid(mired_of(2850)),
            a = mired_of(6500),
            b = mired_of(2850),
        )
    }
}
