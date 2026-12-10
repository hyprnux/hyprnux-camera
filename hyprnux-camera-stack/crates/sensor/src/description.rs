//! What a sensor is, from its YAML file, and what a bridge chip lets
//! through.
//!
//! A file is validated whole: every value through its newtype, every
//! structure through its cross-checks, during deserialization, so a refusal
//! carries the field's path and the file's line. [`SensorDescription`] has no
//! other constructor than [`SensorDescription::from_yaml`]: a sensor without
//! a file has no description, and nothing in this crate opens or drives a
//! sensor without one.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Deserializer};
use thiserror::Error;

use crate::de::{checked_seq, deserialize_checked};
use crate::units::{
    DelayFrames, EntityName, Fraction, GainCode, LineTime, Lines, Name, Positive, Rect, Size,
};

/// A data file refused whole, with where and why.
#[derive(Debug, Error)]
pub enum DataError {
    /// A value or a structure failed while the file was read; the message
    /// holds the field's path and the line and column.
    #[error("{file}: {source}")]
    Yaml {
        file: PathBuf,
        source: serde_yaml::Error,
    },
    /// A check across top-level sections failed.
    #[error("{file}: {field} at line {line}: {reason}")]
    Check {
        file: PathBuf,
        field: &'static str,
        line: usize,
        reason: String,
    },
}

impl DataError {
    /// The refused field's line in the file (1-based), when the parser knows
    /// it.
    pub fn line(&self) -> Option<usize> {
        match self {
            DataError::Yaml { source, .. } => source.location().map(|l| l.line()),
            DataError::Check { line, .. } => Some(*line),
        }
    }

    pub(crate) fn check(file: &Path, bytes: &[u8], key: &'static str, reason: String) -> DataError {
        DataError::Check {
            file: file.to_owned(),
            field: key,
            line: top_level_line(bytes, key),
            reason,
        }
    }
}

/// The line of a top-level `key:` in block YAML, or 1.
fn top_level_line(bytes: &[u8], key: &str) -> usize {
    bytes
        .split(|&b| b == b'\n')
        .position(|line| {
            line.strip_prefix(key.as_bytes())
                .is_some_and(|rest| rest.first() == Some(&b':'))
        })
        .map_or(1, |i| i + 1)
}

/// Who drives a sensor: the camera daemon (`color`) or gazed (`infrared`,
/// never opened by the daemon).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SensorKind {
    Color,
    Infrared,
}

/// The media-bus code of a mode; it fixes the colour pattern and the bit
/// depth. The values are the kernel's `MEDIA_BUS_FMT_*` codes
/// (`linux/media-bus-format.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum BusCode {
    #[serde(rename = "SBGGR8_1X8")]
    Sbggr8,
    #[serde(rename = "SGBRG8_1X8")]
    Sgbrg8,
    #[serde(rename = "SGRBG8_1X8")]
    Sgrbg8,
    #[serde(rename = "SRGGB8_1X8")]
    Srggb8,
    #[serde(rename = "SBGGR10_1X10")]
    Sbggr10,
    #[serde(rename = "SGBRG10_1X10")]
    Sgbrg10,
    /// 10-bit Bayer, G R / B G (the OV08X40's mode [measured]).
    #[serde(rename = "SGRBG10_1X10")]
    Sgrbg10,
    #[serde(rename = "SRGGB10_1X10")]
    Srggb10,
    #[serde(rename = "SBGGR12_1X12")]
    Sbggr12,
    #[serde(rename = "SGBRG12_1X12")]
    Sgbrg12,
    #[serde(rename = "SGRBG12_1X12")]
    Sgrbg12,
    #[serde(rename = "SRGGB12_1X12")]
    Srggb12,
    #[serde(rename = "Y8_1X8")]
    Y8,
    /// 10-bit monochrome (the HM1092's mode [said]).
    #[serde(rename = "Y10_1X10")]
    Y10,
    #[serde(rename = "Y12_1X12")]
    Y12,
}

/// The colour pattern of the first 2x2 quad, in reading order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cfa {
    Rggb,
    Grbg,
    Gbrg,
    Bggr,
    Mono,
}

impl Cfa {
    /// The pattern seen after a horizontal and/or vertical flip of the
    /// readout (a flip swaps the columns and/or the rows of each quad).
    pub const fn flipped(self, h: bool, v: bool) -> Cfa {
        let c = if h {
            match self {
                Cfa::Rggb => Cfa::Grbg,
                Cfa::Grbg => Cfa::Rggb,
                Cfa::Gbrg => Cfa::Bggr,
                Cfa::Bggr => Cfa::Gbrg,
                Cfa::Mono => Cfa::Mono,
            }
        } else {
            self
        };
        if v {
            match c {
                Cfa::Rggb => Cfa::Gbrg,
                Cfa::Gbrg => Cfa::Rggb,
                Cfa::Grbg => Cfa::Bggr,
                Cfa::Bggr => Cfa::Grbg,
                Cfa::Mono => Cfa::Mono,
            }
        } else {
            c
        }
    }
}

/// Every bus code, in the order of [`BusCode`].
pub const BUS_CODES: [BusCode; 15] = [
    BusCode::Sbggr8,
    BusCode::Sgbrg8,
    BusCode::Sgrbg8,
    BusCode::Srggb8,
    BusCode::Sbggr10,
    BusCode::Sgbrg10,
    BusCode::Sgrbg10,
    BusCode::Srggb10,
    BusCode::Sbggr12,
    BusCode::Sgbrg12,
    BusCode::Sgrbg12,
    BusCode::Srggb12,
    BusCode::Y8,
    BusCode::Y10,
    BusCode::Y12,
];

impl BusCode {
    pub const fn cfa(self) -> Cfa {
        match self {
            BusCode::Sbggr8 | BusCode::Sbggr10 | BusCode::Sbggr12 => Cfa::Bggr,
            BusCode::Sgbrg8 | BusCode::Sgbrg10 | BusCode::Sgbrg12 => Cfa::Gbrg,
            BusCode::Sgrbg8 | BusCode::Sgrbg10 | BusCode::Sgrbg12 => Cfa::Grbg,
            BusCode::Srggb8 | BusCode::Srggb10 | BusCode::Srggb12 => Cfa::Rggb,
            BusCode::Y8 | BusCode::Y10 | BusCode::Y12 => Cfa::Mono,
        }
    }

    /// Bits per sample on the bus.
    pub const fn bits(self) -> u8 {
        match self {
            BusCode::Sbggr8 | BusCode::Sgbrg8 | BusCode::Sgrbg8 | BusCode::Srggb8 | BusCode::Y8 => {
                8
            }
            BusCode::Sbggr10
            | BusCode::Sgbrg10
            | BusCode::Sgrbg10
            | BusCode::Srggb10
            | BusCode::Y10 => 10,
            BusCode::Sbggr12
            | BusCode::Sgbrg12
            | BusCode::Sgrbg12
            | BusCode::Srggb12
            | BusCode::Y12 => 12,
        }
    }

    /// The kernel's `MEDIA_BUS_FMT_*` value.
    pub const fn mbus(self) -> u32 {
        match self {
            BusCode::Sbggr8 => 0x3001,
            BusCode::Sgbrg8 => 0x3013,
            BusCode::Sgrbg8 => 0x3002,
            BusCode::Srggb8 => 0x3014,
            BusCode::Sbggr10 => 0x3007,
            BusCode::Sgbrg10 => 0x300e,
            BusCode::Sgrbg10 => 0x300a,
            BusCode::Srggb10 => 0x300f,
            BusCode::Sbggr12 => 0x3008,
            BusCode::Sgbrg12 => 0x3010,
            BusCode::Sgrbg12 => 0x3011,
            BusCode::Srggb12 => 0x3012,
            BusCode::Y8 => 0x2001,
            BusCode::Y10 => 0x200a,
            BusCode::Y12 => 0x2013,
        }
    }

    /// The code for a `MEDIA_BUS_FMT_*` value, when it is one of ours.
    pub fn from_mbus(code: u32) -> Option<BusCode> {
        BUS_CODES.into_iter().find(|b| b.mbus() == code)
    }

    /// The code with the same depth and the given pattern.
    pub fn with_cfa(self, cfa: Cfa) -> BusCode {
        BUS_CODES
            .into_iter()
            .find(|b| b.bits() == self.bits() && b.cfa() == cfa)
            .unwrap_or(self)
    }

    /// The name in a sensor file (`SGRBG10_1X10`).
    pub const fn file_name(self) -> &'static str {
        match self {
            BusCode::Sbggr8 => "SBGGR8_1X8",
            BusCode::Sgbrg8 => "SGBRG8_1X8",
            BusCode::Sgrbg8 => "SGRBG8_1X8",
            BusCode::Srggb8 => "SRGGB8_1X8",
            BusCode::Sbggr10 => "SBGGR10_1X10",
            BusCode::Sgbrg10 => "SGBRG10_1X10",
            BusCode::Sgrbg10 => "SGRBG10_1X10",
            BusCode::Srggb10 => "SRGGB10_1X10",
            BusCode::Sbggr12 => "SBGGR12_1X12",
            BusCode::Sgbrg12 => "SGBRG12_1X12",
            BusCode::Sgrbg12 => "SGRBG12_1X12",
            BusCode::Srggb12 => "SRGGB12_1X12",
            BusCode::Y8 => "Y8_1X8",
            BusCode::Y10 => "Y10_1X10",
            BusCode::Y12 => "Y12_1X12",
        }
    }
}

/// Frame lengths the sensor accepts: `min + n·step`, at most `max`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLengthRange {
    min: Lines,
    max: Lines,
    step: Lines,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawFrameLength {
    min_lines: Lines,
    max_lines: Lines,
    step_lines: Lines,
}

impl TryFrom<RawFrameLength> for FrameLengthRange {
    type Error = String;
    fn try_from(raw: RawFrameLength) -> Result<Self, String> {
        if raw.step_lines.get() == 0 {
            return Err("step_lines must be at least 1".into());
        }
        if raw.min_lines >= raw.max_lines {
            return Err("min_lines must be below max_lines".into());
        }
        Ok(FrameLengthRange {
            min: raw.min_lines,
            max: raw.max_lines,
            step: raw.step_lines,
        })
    }
}

deserialize_checked!(FrameLengthRange, RawFrameLength);

impl FrameLengthRange {
    pub const fn min(self) -> Lines {
        self.min
    }

    /// The largest valid length: `min + n·step` at most `max`.
    pub const fn max(self) -> Lines {
        let span = self.max.get() - self.min.get();
        Lines::saturating(self.min.get() + span / self.step.get() * self.step.get())
    }

    pub const fn step(self) -> Lines {
        self.step
    }

    /// The nearest valid length at or above `lines`, within the range.
    pub fn round_up(self, lines: u32) -> Lines {
        let (min, step) = (self.min.get(), self.step.get());
        let above = lines.saturating_sub(min).div_ceil(step) * step;
        Lines::saturating((min + above).min(self.max().get()))
    }
}

/// Exposures the sensor accepts: `min + n·step`, and at most the frame
/// length landing on the same frame minus `margin`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExposureRange {
    min: Lines,
    step: Lines,
    margin: Lines,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawExposure {
    min_lines: Lines,
    step_lines: Lines,
    margin_lines: Lines,
}

impl TryFrom<RawExposure> for ExposureRange {
    type Error = String;
    fn try_from(raw: RawExposure) -> Result<Self, String> {
        if raw.min_lines.get() == 0 || raw.step_lines.get() == 0 {
            return Err("min_lines and step_lines must be at least 1".into());
        }
        Ok(ExposureRange {
            min: raw.min_lines,
            step: raw.step_lines,
            margin: raw.margin_lines,
        })
    }
}

deserialize_checked!(ExposureRange, RawExposure);

impl ExposureRange {
    pub const fn min(self) -> Lines {
        self.min
    }

    pub const fn step(self) -> Lines {
        self.step
    }

    pub const fn margin(self) -> Lines {
        self.margin
    }

    /// The largest valid exposure on a frame of `frame_length` lines.
    pub const fn max_for(self, frame_length: Lines) -> Lines {
        let top = frame_length.get().saturating_sub(self.margin.get());
        let steps = top.saturating_sub(self.min.get()) / self.step.get();
        Lines::saturating(self.min.get() + steps * self.step.get())
    }

    /// The nearest valid exposure at or below `lines`, on a frame of
    /// `frame_length` lines.
    pub fn round_down(self, lines: u32, frame_length: Lines) -> Lines {
        let top = self.max_for(frame_length).get();
        let clamped = lines.clamp(self.min.get(), top);
        let steps = (clamped - self.min.get()) / self.step.get();
        Lines::saturating(self.min.get() + steps * self.step.get())
    }
}

/// One sensor mode: what the sensor sends and how its frame is timed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mode {
    id: Name,
    bus_code: BusCode,
    size: Size,
    active_area: Rect,
    line_time: LineTime,
    frame_length: FrameLengthRange,
    exposure: ExposureRange,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawMode {
    id: Name,
    bus_code: BusCode,
    size: Size,
    active_area: Rect,
    line_time_ns: LineTime,
    frame_length: FrameLengthRange,
    exposure: ExposureRange,
}

impl TryFrom<RawMode> for Mode {
    type Error = String;
    fn try_from(raw: RawMode) -> Result<Self, String> {
        let frame = Rect::new(0, 0, raw.size.w(), raw.size.h()).map_err(|e| e.to_string())?;
        if !frame.contains(raw.active_area) {
            return Err("active_area must lie inside size".into());
        }
        // VBLANK = frame length - height must exist.
        if raw.frame_length.min().get() < raw.size.h() {
            return Err("frame_length.min_lines is below the mode's height".into());
        }
        // The shortest frame must hold the shortest exposure.
        if raw.exposure.min().get() + raw.exposure.margin().get() > raw.frame_length.min().get() {
            return Err("exposure.min_lines + margin_lines is above frame_length.min_lines".into());
        }
        Ok(Mode {
            id: raw.id,
            bus_code: raw.bus_code,
            size: raw.size,
            active_area: raw.active_area,
            line_time: raw.line_time_ns,
            frame_length: raw.frame_length,
            exposure: raw.exposure,
        })
    }
}

deserialize_checked!(Mode, RawMode);

impl Mode {
    pub fn id(&self) -> &Name {
        &self.id
    }

    pub const fn bus_code(&self) -> BusCode {
        self.bus_code
    }

    pub const fn cfa(&self) -> Cfa {
        self.bus_code.cfa()
    }

    pub const fn size(&self) -> Size {
        self.size
    }

    /// The pixels that carry image, in mode pixels.
    pub const fn active_area(&self) -> Rect {
        self.active_area
    }

    pub const fn line_time(&self) -> LineTime {
        self.line_time
    }

    pub const fn frame_length(&self) -> FrameLengthRange {
        self.frame_length
    }

    pub const fn exposure(&self) -> ExposureRange {
        self.exposure
    }
}

/// The modes of a file: at least one, ids unique.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Modes(Vec<Mode>);

impl<'de> Deserialize<'de> for Modes {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Modes, D::Error> {
        checked_seq::<D, Mode, Modes>(d)
    }
}

impl TryFrom<Vec<Mode>> for Modes {
    type Error = String;
    fn try_from(modes: Vec<Mode>) -> Result<Self, String> {
        if modes.is_empty() {
            return Err("a sensor needs at least one mode".into());
        }
        for (i, mode) in modes.iter().enumerate() {
            if modes[..i].iter().any(|m| m.id == mode.id) {
                return Err(format!("mode id {} appears twice", mode.id));
            }
        }
        Ok(Modes(modes))
    }
}

/// Black level per channel at the bus's bit depth.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlackLevel {
    bits: u32,
    /// R, Gr, Gb, B.
    levels: [u32; 4],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBlack {
    bits: u32,
    r: u32,
    gr: u32,
    gb: u32,
    b: u32,
}

impl TryFrom<RawBlack> for BlackLevel {
    type Error = String;
    fn try_from(raw: RawBlack) -> Result<Self, String> {
        if !(8..=14).contains(&raw.bits) {
            return Err(format!("bits {} is outside 8..=14", raw.bits));
        }
        let levels = [raw.r, raw.gr, raw.gb, raw.b];
        let full = (1u32 << raw.bits) - 1;
        if levels.iter().any(|&l| l >= full / 2) {
            return Err(format!("a level is at or above half of {full}"));
        }
        Ok(BlackLevel {
            bits: raw.bits,
            levels,
        })
    }
}

deserialize_checked!(BlackLevel, RawBlack);

impl BlackLevel {
    pub const fn bits(&self) -> u32 {
        self.bits
    }

    /// R, Gr, Gb, B in DN at [`Self::bits`].
    pub const fn levels(&self) -> [u32; 4] {
        self.levels
    }

    /// The largest level above black per channel, in the statistics' unit
    /// (1/16 of a 10-bit DN, [`crate::stats`]).
    pub fn white_stats(&self) -> [u32; 4] {
        let full = (1u32 << self.bits) - 1;
        self.levels.map(|l| ((full - l) << 14) >> self.bits)
    }
}

/// Analogue gain codes: `min + n·step` up to `max`; `unity` is 1x.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GainRange {
    min: GainCode,
    max: GainCode,
    unity: GainCode,
    step: GainCode,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawGain {
    min_code: GainCode,
    max_code: GainCode,
    unity_code: GainCode,
    step_code: GainCode,
}

impl TryFrom<RawGain> for GainRange {
    type Error = String;
    fn try_from(raw: RawGain) -> Result<Self, String> {
        let (min, max, unity, step) = (
            raw.min_code.get(),
            raw.max_code.get(),
            raw.unity_code.get(),
            raw.step_code.get(),
        );
        if min >= max || !(min..=max).contains(&unity) {
            return Err("codes must satisfy min_code <= unity_code <= max_code, min < max".into());
        }
        if !(max - min).is_multiple_of(step) || !(unity - min).is_multiple_of(step) {
            return Err(
                "step_code must divide max_code - min_code and unity_code - min_code".into(),
            );
        }
        Ok(GainRange {
            min: raw.min_code,
            max: raw.max_code,
            unity: raw.unity_code,
            step: raw.step_code,
        })
    }
}

deserialize_checked!(GainRange, RawGain);

impl GainRange {
    pub const fn min(&self) -> GainCode {
        self.min
    }

    pub const fn max(&self) -> GainCode {
        self.max
    }

    pub const fn unity(&self) -> GainCode {
        self.unity
    }

    pub const fn step(&self) -> GainCode {
        self.step
    }

    /// The nearest valid code to `code`, within the range.
    pub fn round(&self, code: u32) -> GainCode {
        let (min, max, step) = (self.min.get(), self.max.get(), self.step.get());
        let steps = (code.clamp(min, max) - min + step / 2) / step;
        GainCode::new((min + steps * step).min(max)).unwrap_or(self.min)
    }
}

/// Digital gain codes. The stack holds the driver's default
/// unless the settings ask for unity
/// (`digital-gain = "unity"`): the smallest code, 1× (1024 on the
/// OV08X40, whose codes count 1/1024ths).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DigitalGain {
    min: GainCode,
    max: GainCode,
    driver_default: GainCode,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDigital {
    min_code: GainCode,
    max_code: GainCode,
    driver_default: GainCode,
}

impl TryFrom<RawDigital> for DigitalGain {
    type Error = String;
    fn try_from(raw: RawDigital) -> Result<Self, String> {
        if raw.min_code >= raw.max_code
            || !(raw.min_code..=raw.max_code).contains(&raw.driver_default)
        {
            return Err(
                "codes must satisfy min_code <= driver_default <= max_code, min < max".into(),
            );
        }
        Ok(DigitalGain {
            min: raw.min_code,
            max: raw.max_code,
            driver_default: raw.driver_default,
        })
    }
}

deserialize_checked!(DigitalGain, RawDigital);

impl DigitalGain {
    pub const fn min(&self) -> GainCode {
        self.min
    }

    pub const fn max(&self) -> GainCode {
        self.max
    }

    pub const fn driver_default(&self) -> GainCode {
        self.driver_default
    }

    /// The code of a gain of 1: the smallest.
    pub const fn unity(&self) -> GainCode {
        self.min
    }

    /// The code of `times` x the unity code, brought into
    /// `min_code..=max_code` (`digital-gain = "2x"` is 2, `"4x"` is 4):
    /// 512 and 1020 on the OV02E10, whose unity is 256 and whose last code
    /// is 1020. One time is the unity code itself.
    pub fn times_unity(&self, times: u32) -> GainCode {
        let (min, max) = (self.min.get(), self.max.get());
        let code = u64::from(min) * u64::from(times);
        let code = code.clamp(u64::from(min), u64::from(max));
        // Inside min..=max, so a valid code; the minimum is the fallback.
        GainCode::new(code as u32).unwrap_or(self.min)
    }

    /// `code` over the driver's default: the signal's scale against the
    /// held code (1 at the default, exactly).
    pub fn ratio(&self, code: GainCode) -> f64 {
        f64::from(code.get()) / f64::from(self.driver_default.get())
    }
}

/// Per-control delays in frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Delays {
    exposure: DelayFrames,
    analogue_gain: DelayFrames,
    vertical_blanking: DelayFrames,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawDelays {
    exposure: DelayFrames,
    analogue_gain: DelayFrames,
    vertical_blanking: DelayFrames,
}

impl TryFrom<RawDelays> for Delays {
    type Error = String;
    fn try_from(raw: RawDelays) -> Result<Self, String> {
        // The scheduler sends a longer frame length before the exposure in
        // the same call; that keeps the exposure inside the frame only if
        // the frame length lands no later than the exposure.
        if raw.vertical_blanking > raw.exposure {
            return Err("vertical_blanking must not exceed exposure".into());
        }
        Ok(Delays {
            exposure: raw.exposure,
            analogue_gain: raw.analogue_gain,
            vertical_blanking: raw.vertical_blanking,
        })
    }
}

deserialize_checked!(Delays, RawDelays);

impl Delays {
    pub const fn exposure(&self) -> DelayFrames {
        self.exposure
    }

    pub const fn analogue_gain(&self) -> DelayFrames {
        self.analogue_gain
    }

    /// The frame length's delay (it is written as VBLANK).
    pub const fn vertical_blanking(&self) -> DelayFrames {
        self.vertical_blanking
    }
}

/// When a control write must have ended to land as planned.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Latch {
    deadline_fraction: Fraction,
}

impl Latch {
    /// D as a fraction of the frame period.
    pub const fn deadline_fraction(&self) -> Fraction {
        self.deadline_fraction
    }
}

/// The noise model at one gain: variance = K·signal + read, in DN at the
/// bus's depth.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Noise {
    k_dn_per_e: Positive,
    read_dn2: Positive,
    at: NoiseGains,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct NoiseGains {
    analogue: GainCode,
    digital: GainCode,
}

impl Noise {
    /// DN per electron at [`Self::analogue_code`].
    pub const fn k_dn_per_e(&self) -> f64 {
        self.k_dn_per_e.get()
    }

    /// Read-noise variance in DN² at [`Self::analogue_code`].
    pub const fn read_dn2(&self) -> f64 {
        self.read_dn2.get()
    }

    /// The analogue gain the model was measured at.
    pub const fn analogue_code(&self) -> GainCode {
        self.at.analogue
    }

    /// The digital gain the model was measured at.
    pub const fn digital_code(&self) -> GainCode {
        self.at.digital
    }
}

/// The sensor's test-pattern menu (`V4L2_CID_TEST_PATTERN`): the index of
/// its colour bars, which a bring-up stream checks the path with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TestPattern {
    colour_bars: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawTestPattern {
    colour_bars: u32,
}

impl TryFrom<RawTestPattern> for TestPattern {
    type Error = String;
    fn try_from(raw: RawTestPattern) -> Result<Self, String> {
        // Index 0 of a V4L2 test-pattern menu is "disabled" by convention.
        if !(1..=63).contains(&raw.colour_bars) {
            return Err(format!(
                "colour_bars {} is outside 1..=63 (0 is the disabled entry)",
                raw.colour_bars
            ));
        }
        Ok(TestPattern {
            colour_bars: raw.colour_bars,
        })
    }
}

deserialize_checked!(TestPattern, RawTestPattern);

impl TestPattern {
    /// The menu index of the colour bars.
    pub const fn colour_bars(&self) -> u32 {
        self.colour_bars
    }
}

/// The tuning of the live quad gain field: a 4-cell sensor whose
/// 16 positions of the cell differ in gain, slowly over the frame. The ISP
/// measures the field per zone from its statistics and bounds it with
/// these values.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QuadField {
    min_level_dn: f64,
    warm_up: u32,
    ema: f64,
    cap: f64,
    bound: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawQuadField {
    min_level_dn: f64,
    warm_up: u32,
    ema: f64,
    cap: f64,
    bound: f64,
}

impl TryFrom<RawQuadField> for QuadField {
    type Error = String;
    fn try_from(raw: RawQuadField) -> Result<Self, String> {
        let check = |what: &str, v: f64, min: f64, max: f64| {
            // NaN fails both comparisons.
            if v >= min && v <= max {
                Ok(v)
            } else {
                Err(format!("{what} {v} is outside {min}..={max}"))
            }
        };
        Ok(QuadField {
            min_level_dn: check("min_level_dn", raw.min_level_dn, 1.0, 255.0)?,
            warm_up: check("warm_up", f64::from(raw.warm_up), 1.0, 64.0)? as u32,
            ema: check("ema", raw.ema, 1.0 / 64.0, 1.0)?,
            cap: check("cap", raw.cap, 0.001, 0.25)?,
            bound: check("bound", raw.bound, 0.5, 0.95)?,
        })
    }
}

deserialize_checked!(QuadField, RawQuadField);

impl QuadField {
    /// A zone with a colour under this level (DN above black) is filled
    /// from its neighbours.
    pub const fn min_level_dn(&self) -> f64 {
        self.min_level_dn
    }

    /// The first estimates, averaged.
    pub const fn warm_up(&self) -> u32 {
        self.warm_up
    }

    /// The weight of a new estimate after the warm-up.
    pub const fn ema(&self) -> f64 {
        self.ema
    }

    /// The largest change of a ratio per update after the warm-up.
    pub const fn cap(&self) -> f64 {
        self.cap
    }

    /// The ratios stay in `[bound, 1 / bound]`.
    pub const fn bound(&self) -> f64 {
        self.bound
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
enum SensorSchema {
    #[serde(rename = "hyprnux-camera-sensor/1")]
    V1,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawHeader {
    name: Name,
    kind: SensorKind,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSensorFile {
    // Checked by its type, then dropped.
    #[serde(rename = "schema")]
    _schema: SensorSchema,
    sensor: RawHeader,
    modes: Modes,
    black_level: BlackLevel,
    analogue_gain: GainRange,
    digital_gain: DigitalGain,
    delays: Delays,
    latch: Latch,
    group_hold: bool,
    noise: Noise,
    // Optional: an infrared sensor's file, or one whose menu nobody has
    // read yet, has none.
    #[serde(default)]
    test_pattern: Option<TestPattern>,
    // Optional: a sensor without a 4-cell gain field has none.
    #[serde(default)]
    quad_field: Option<QuadField>,
}

/// A sensor, as its validated file describes it.
#[derive(Debug, Clone, PartialEq)]
pub struct SensorDescription {
    name: Name,
    kind: SensorKind,
    modes: Vec<Mode>,
    black_level: BlackLevel,
    analogue_gain: GainRange,
    digital_gain: DigitalGain,
    delays: Delays,
    latch: Latch,
    group_hold: bool,
    noise: Noise,
    test_pattern: Option<TestPattern>,
    quad_field: Option<QuadField>,
}

impl SensorDescription {
    /// Reads and validates a sensor file whole. `file` names it in errors
    /// and must be `<sensor name>.yaml`.
    pub fn from_yaml(file: &Path, bytes: &[u8]) -> Result<SensorDescription, DataError> {
        let raw: RawSensorFile =
            serde_yaml::from_slice(bytes).map_err(|source| DataError::Yaml {
                file: file.to_owned(),
                source,
            })?;
        let stem = file.file_stem().and_then(|s| s.to_str());
        if stem != Some(raw.sensor.name.as_str()) {
            return Err(DataError::check(
                file,
                bytes,
                "sensor",
                format!("the file must be named {}.yaml", raw.sensor.name),
            ));
        }
        let mono = raw.modes.0.iter().any(|m| m.cfa() == Cfa::Mono);
        let bayer = raw.modes.0.iter().any(|m| m.cfa() != Cfa::Mono);
        let kind_ok = match raw.sensor.kind {
            SensorKind::Color => !mono,
            SensorKind::Infrared => !bayer,
        };
        if !kind_ok {
            return Err(DataError::check(
                file,
                bytes,
                "sensor",
                "kind color needs Bayer modes, kind infrared monochrome ones".into(),
            ));
        }
        let at = raw.noise.analogue_code();
        if !(raw.analogue_gain.min()..=raw.analogue_gain.max()).contains(&at) {
            return Err(DataError::check(
                file,
                bytes,
                "noise",
                "at.analogue is outside analogue_gain".into(),
            ));
        }
        if raw.noise.digital_code() != raw.digital_gain.driver_default() {
            return Err(DataError::check(
                file,
                bytes,
                "noise",
                "at.digital must be digital_gain.driver_default, the code the stack holds".into(),
            ));
        }
        Ok(SensorDescription {
            name: raw.sensor.name,
            kind: raw.sensor.kind,
            modes: raw.modes.0,
            black_level: raw.black_level,
            analogue_gain: raw.analogue_gain,
            digital_gain: raw.digital_gain,
            delays: raw.delays,
            latch: raw.latch,
            group_hold: raw.group_hold,
            noise: raw.noise,
            test_pattern: raw.test_pattern,
            quad_field: raw.quad_field,
        })
    }

    pub fn name(&self) -> &Name {
        &self.name
    }

    pub const fn kind(&self) -> SensorKind {
        self.kind
    }

    pub fn modes(&self) -> &[Mode] {
        &self.modes
    }

    pub fn mode(&self, id: &str) -> Option<&Mode> {
        self.modes.iter().find(|m| m.id.as_str() == id)
    }

    pub const fn black_level(&self) -> &BlackLevel {
        &self.black_level
    }

    pub const fn analogue_gain(&self) -> &GainRange {
        &self.analogue_gain
    }

    pub const fn digital_gain(&self) -> &DigitalGain {
        &self.digital_gain
    }

    pub const fn delays(&self) -> &Delays {
        &self.delays
    }

    pub const fn latch(&self) -> &Latch {
        &self.latch
    }

    /// Whether the driver wraps a call's register writes in a group hold.
    pub const fn group_hold(&self) -> bool {
        self.group_hold
    }

    pub const fn noise(&self) -> &Noise {
        &self.noise
    }

    /// The test-pattern menu, when the file names it.
    pub const fn test_pattern(&self) -> Option<&TestPattern> {
        self.test_pattern.as_ref()
    }

    /// The quad gain field's tuning, when the sensor has one.
    pub const fn quad_field(&self) -> Option<&QuadField> {
        self.quad_field.as_ref()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
enum BridgeSchema {
    #[serde(rename = "hyprnux-camera-bridge/1")]
    V1,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBridgeHeader {
    name: Name,
    driver: Name,
    entity: EntityName,
}

/// The sizes a bridge lets through for one sensor: at least one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Allow {
    sensor: Name,
    sizes: Vec<Size>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawAllow {
    sensor: Name,
    sizes: Vec<Size>,
}

impl TryFrom<RawAllow> for Allow {
    type Error = String;
    fn try_from(raw: RawAllow) -> Result<Self, String> {
        if raw.sizes.is_empty() {
            return Err("sizes must list at least one size".into());
        }
        Ok(Allow {
            sensor: raw.sensor,
            sizes: raw.sizes,
        })
    }
}

deserialize_checked!(Allow, RawAllow);

/// The most modules a bridge file may name as DKMS builds.
pub const MAX_DKMS_MODULES: usize = 8;

/// The kernel modules a bridge file says must be the DKMS build: at most
/// [`MAX_DKMS_MODULES`], each a [`Name`], none twice (`-` and `_` name the
/// same module).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct DkmsModules(Vec<Name>);

impl<'de> Deserialize<'de> for DkmsModules {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<DkmsModules, D::Error> {
        checked_seq::<D, Name, DkmsModules>(d)
    }
}

impl TryFrom<Vec<Name>> for DkmsModules {
    type Error = String;
    fn try_from(modules: Vec<Name>) -> Result<Self, String> {
        if modules.len() > MAX_DKMS_MODULES {
            return Err(format!(
                "at most {MAX_DKMS_MODULES} modules, {} given",
                modules.len()
            ));
        }
        for (i, module) in modules.iter().enumerate() {
            if modules[..i]
                .iter()
                .any(|m| same_module(m.as_str(), module.as_str()))
            {
                return Err(format!("module {module} appears twice"));
            }
        }
        Ok(DkmsModules(modules))
    }
}

/// Whether two names are one kernel module: the kernel treats `-` and `_`
/// alike in a module's name.
pub fn same_module(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .all(|(x, y)| x == y || (matches!(x, b'-' | b'_') && matches!(y, b'-' | b'_')))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawBridgeFile {
    // Checked by its type, then dropped.
    #[serde(rename = "schema")]
    _schema: BridgeSchema,
    bridge: RawBridgeHeader,
    #[serde(default)]
    dkms: DkmsModules,
    allow: Vec<Allow>,
}

/// A chip between the sensor and the receiver that passes only some sizes
/// (the Intel CVS: 3856x2176 for the OV08X40 [said]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BridgeDescription {
    name: Name,
    driver: Name,
    entity: EntityName,
    dkms: DkmsModules,
    allow: Vec<Allow>,
}

impl BridgeDescription {
    /// Reads and validates a bridge file whole; `file` must be
    /// `<bridge name>.yaml`.
    pub fn from_yaml(file: &Path, bytes: &[u8]) -> Result<BridgeDescription, DataError> {
        let raw: RawBridgeFile =
            serde_yaml::from_slice(bytes).map_err(|source| DataError::Yaml {
                file: file.to_owned(),
                source,
            })?;
        if raw.allow.is_empty() {
            return Err(DataError::check(
                file,
                bytes,
                "allow",
                "a bridge must allow at least one sensor".into(),
            ));
        }
        if file.file_stem().and_then(|s| s.to_str()) != Some(raw.bridge.name.as_str()) {
            return Err(DataError::check(
                file,
                bytes,
                "bridge",
                format!("the file must be named {}.yaml", raw.bridge.name),
            ));
        }
        Ok(BridgeDescription {
            name: raw.bridge.name,
            driver: raw.bridge.driver,
            entity: raw.bridge.entity,
            dkms: raw.dkms,
            allow: raw.allow,
        })
    }

    /// The kernel modules the file says must be the DKMS build (`dkms`):
    /// empty when it names none.
    pub fn dkms(&self) -> &[Name] {
        &self.dkms.0
    }

    /// The modules that must be the DKMS build for `sensor` to be served
    /// through this bridge: those of [`Self::dkms`] that are the bridge's own
    /// driver or the sensor's. A bridge that names none requires none.
    pub fn dkms_required(&self, sensor: &str) -> Vec<&Name> {
        self.dkms
            .0
            .iter()
            .filter(|module| {
                same_module(module.as_str(), self.driver.as_str())
                    || same_module(module.as_str(), sensor)
            })
            .collect()
    }

    /// Whether `sensor` is one of the modules [`Self::dkms`] names.
    pub fn dkms_names(&self, sensor: &str) -> bool {
        self.dkms
            .0
            .iter()
            .any(|module| same_module(module.as_str(), sensor))
    }

    pub fn name(&self) -> &Name {
        &self.name
    }

    /// The kernel driver that binds the bridge.
    pub fn driver(&self) -> &Name {
        &self.driver
    }

    /// The bridge's entity name in the media graph.
    pub fn entity(&self) -> &EntityName {
        &self.entity
    }

    /// Whether the file lists `sensor` among those the bridge passes, at
    /// any size.
    pub fn lists(&self, sensor: &str) -> bool {
        self.allow.iter().any(|a| a.sensor.as_str() == sensor)
    }

    /// Whether the bridge passes `size` from `sensor`.
    pub fn allows(&self, sensor: &Name, size: Size) -> bool {
        self.allow
            .iter()
            .any(|a| &a.sensor == sensor && a.sizes.contains(&size))
    }
}
