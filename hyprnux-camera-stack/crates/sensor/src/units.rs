//! Validated quantities and identifiers. Each one checks its range when it
//! is built and when it is deserialized, so a value out of range never
//! exists.

use std::fmt;

use serde::{Deserialize, Deserializer};

use crate::de::{deserialize_checked, ViaF64, ViaStr, ViaU32};
use thiserror::Error;

/// A value outside the range its type allows.
#[derive(Debug, Clone, PartialEq, Error)]
#[error("{what} {value} is outside {min}..={max}")]
pub struct RangeError {
    pub what: &'static str,
    pub value: f64,
    pub min: f64,
    pub max: f64,
}

fn check(what: &'static str, value: f64, min: f64, max: f64) -> Result<(), RangeError> {
    // NaN fails both comparisons.
    if value >= min && value <= max {
        Ok(())
    } else {
        Err(RangeError {
            what,
            value,
            min,
            max,
        })
    }
}

/// A count of sensor lines (exposure, frame length, margin): 0..=65 535,
/// the width of the sensor's timing registers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Lines(u32);

impl Lines {
    pub const MAX: u32 = 0xFFFF;

    pub fn new(lines: u32) -> Result<Lines, RangeError> {
        check("lines", f64::from(lines), 0.0, f64::from(Self::MAX))?;
        Ok(Lines(lines))
    }

    /// `lines`, or the largest count when it is above.
    pub const fn saturating(lines: u32) -> Lines {
        if lines > Self::MAX {
            Lines(Self::MAX)
        } else {
            Lines(lines)
        }
    }

    pub const fn get(self) -> u32 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Lines {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Lines, D::Error> {
        d.deserialize_u32(ViaU32(Lines::new))
    }
}

/// A gain register code (analogue or digital): 1..=16 383. What a code
/// means (its unity) is the sensor description's.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GainCode(u16);

impl GainCode {
    pub const MAX: u16 = 0x3FFF;

    pub fn new(code: u32) -> Result<GainCode, RangeError> {
        check("gain code", f64::from(code), 1.0, f64::from(Self::MAX))?;
        Ok(GainCode(code as u16))
    }

    pub const fn get(self) -> u32 {
        self.0 as u32
    }
}

impl<'de> Deserialize<'de> for GainCode {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<GainCode, D::Error> {
        d.deserialize_u32(ViaU32(GainCode::new))
    }
}

/// Frames between a control's write and the first frame it shapes: 0..=4
/// (design §4, `DelayFrames`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DelayFrames(u8);

impl DelayFrames {
    pub fn new(frames: u32) -> Result<DelayFrames, RangeError> {
        check("delay", f64::from(frames), 0.0, 4.0)?;
        Ok(DelayFrames(frames as u8))
    }

    pub const fn get(self) -> u64 {
        self.0 as u64
    }
}

impl<'de> Deserialize<'de> for DelayFrames {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<DelayFrames, D::Error> {
        d.deserialize_u32(ViaU32(DelayFrames::new))
    }
}

/// The index of a frame since the stream started, counting the frames the
/// capture lost.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct FrameIndex(u64);

impl FrameIndex {
    pub const ZERO: FrameIndex = FrameIndex(0);

    pub const fn new(index: u64) -> FrameIndex {
        FrameIndex(index)
    }

    pub const fn get(self) -> u64 {
        self.0
    }

    /// `n` frames later.
    pub const fn plus(self, n: u64) -> FrameIndex {
        FrameIndex(self.0.saturating_add(n))
    }

    /// `n` frames earlier, or frame 0.
    pub const fn minus(self, n: u64) -> FrameIndex {
        FrameIndex(self.0.saturating_sub(n))
    }
}

impl fmt::Display for FrameIndex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "frame {}", self.0)
    }
}

/// An instant on CLOCK_MONOTONIC, in nanoseconds: V4L2 buffer and event
/// timestamps, and the ends of a control call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Timestamp(u64);

impl Timestamp {
    pub const fn from_ns(ns: u64) -> Timestamp {
        Timestamp(ns)
    }

    pub const fn ns(self) -> u64 {
        self.0
    }

    /// `ns` later.
    pub const fn plus_ns(self, ns: u64) -> Timestamp {
        Timestamp(self.0.saturating_add(ns))
    }

    /// Nanoseconds from `earlier` to `self`, 0 when `earlier` is later.
    pub const fn ns_since(self, earlier: Timestamp) -> u64 {
        self.0.saturating_sub(earlier.0)
    }
}

/// The time one sensor line takes, in picoseconds: 1..=100 µs. The sensor
/// file gives it in nanoseconds (`line_time_ns`); the frame clock may refine
/// it from measured periods, hence the finer unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineTime(u64);

impl LineTime {
    const MIN_PS: u64 = 1_000_000;
    const MAX_PS: u64 = 100_000_000;

    /// From the file's nanoseconds: 1 000..=100 000.
    pub fn from_ns(ns: u32) -> Result<LineTime, RangeError> {
        check("line time (ns)", f64::from(ns), 1_000.0, 100_000.0)?;
        LineTime::from_ps(u64::from(ns) * 1000)
    }

    pub fn from_ps(ps: u64) -> Result<LineTime, RangeError> {
        check(
            "line time (ps)",
            ps as f64,
            Self::MIN_PS as f64,
            Self::MAX_PS as f64,
        )?;
        Ok(LineTime(ps))
    }

    pub const fn ps(self) -> u64 {
        self.0
    }

    /// The duration of `lines` lines, in picoseconds.
    pub const fn lines_ps(self, lines: Lines) -> u64 {
        self.0 * lines.0 as u64
    }

    /// The duration of `lines` lines, in nanoseconds (rounded down).
    pub const fn lines_ns(self, lines: Lines) -> u64 {
        self.lines_ps(lines) / 1000
    }
}

impl<'de> Deserialize<'de> for LineTime {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<LineTime, D::Error> {
        d.deserialize_u32(ViaU32(LineTime::from_ns))
    }
}

/// A fraction of a frame period strictly between 0 and 1, held as a Q16
/// numerator (1..=65 535) so deadlines are integer nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fraction(u32);

impl Fraction {
    pub fn new(fraction: f64) -> Result<Fraction, RangeError> {
        let q16 = (fraction * 65_536.0).round();
        check("fraction", fraction, 0.0, 1.0)?;
        check("fraction (Q16)", q16, 1.0, 65_535.0)?;
        Ok(Fraction(q16 as u32))
    }

    /// `ns` times the fraction, rounded down.
    pub const fn of_ns(self, ns: u64) -> u64 {
        ((ns as u128 * self.0 as u128) >> 16) as u64
    }

    pub fn get(self) -> f64 {
        f64::from(self.0) / 65_536.0
    }
}

impl<'de> Deserialize<'de> for Fraction {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Fraction, D::Error> {
        d.deserialize_f64(ViaF64(Fraction::new))
    }
}

/// A finite measured quantity above 0 and at most 10⁹ (noise terms).
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Positive(f64);

impl Positive {
    pub fn new(value: f64) -> Result<Positive, RangeError> {
        check("value", value, f64::MIN_POSITIVE, 1e9)?;
        Ok(Positive(value))
    }

    pub const fn get(self) -> f64 {
        self.0
    }
}

impl<'de> Deserialize<'de> for Positive {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Positive, D::Error> {
        d.deserialize_f64(ViaF64(Positive::new))
    }
}

/// An identifier from a data file (sensor, mode, bridge, driver): 1 to 32
/// characters of `a-z`, `0-9`, `_` and `-`, starting with a letter or a
/// digit.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Name(String);

/// A string that is not a valid [`Name`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0:?} is not a name: 1 to 32 of a-z, 0-9, '_', '-', starting with a letter or a digit")]
pub struct NameError(pub String);

impl Name {
    pub fn new(name: &str) -> Result<Name, NameError> {
        let first_ok = name
            .bytes()
            .next()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit());
        let all_ok = name
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-');
        if first_ok && all_ok && name.len() <= 32 {
            Ok(Name(name.to_owned()))
        } else {
            Err(NameError(name.to_owned()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for Name {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Name, D::Error> {
        d.deserialize_str(ViaStr(Name::new))
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A media-graph entity name as the kernel spells it ("Intel IPU6 CSI2 4"):
/// 1 to 63 printable ASCII characters (the room of `media_v2_entity.name`),
/// with no leading or trailing space.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct EntityName(String);

/// A string that is not a valid [`EntityName`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error(
    "{0:?} is not an entity name: 1 to 63 printable ASCII characters, no leading or trailing space"
)]
pub struct EntityNameError(pub String);

impl EntityName {
    pub fn new(name: &str) -> Result<EntityName, EntityNameError> {
        let printable = name.bytes().all(|b| (0x20..0x7f).contains(&b));
        let trimmed = name.trim() == name;
        if printable && trimmed && !name.is_empty() && name.len() <= 63 {
            Ok(EntityName(name.to_owned()))
        } else {
            Err(EntityNameError(name.to_owned()))
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl<'de> Deserialize<'de> for EntityName {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<EntityName, D::Error> {
        d.deserialize_str(ViaStr(EntityName::new))
    }
}

impl fmt::Display for EntityName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// An entity name with one number in it, written `{n}`: "Intel IPU6 CSI2
/// {n}" matches "Intel IPU6 CSI2 4" with n = 4.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityPattern {
    prefix: String,
    suffix: String,
}

/// A string that is not a valid [`EntityPattern`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0:?} is not an entity pattern: an entity name holding exactly one {{n}}")]
pub struct EntityPatternError(pub String);

impl EntityPattern {
    pub fn new(pattern: &str) -> Result<EntityPattern, EntityPatternError> {
        let refused = || EntityPatternError(pattern.to_owned());
        EntityName::new(pattern).map_err(|_| refused())?;
        let (prefix, suffix) = pattern.split_once("{n}").ok_or_else(refused)?;
        if suffix.contains("{n}") {
            return Err(refused());
        }
        Ok(EntityPattern {
            prefix: prefix.to_owned(),
            suffix: suffix.to_owned(),
        })
    }

    /// The number `name` carries in place of `{n}` (decimal digits, no
    /// leading zero but for 0 itself), or `None` when it does not match.
    pub fn number(&self, name: &str) -> Option<u32> {
        let digits = name
            .strip_prefix(self.prefix.as_str())?
            .strip_suffix(self.suffix.as_str())?;
        let canonical = !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && (digits == "0" || !digits.starts_with('0'));
        if canonical {
            digits.parse().ok()
        } else {
            None
        }
    }
}

impl<'de> Deserialize<'de> for EntityPattern {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<EntityPattern, D::Error> {
        d.deserialize_str(ViaStr(EntityPattern::new))
    }
}

impl fmt::Display for EntityPattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{{n}}{}", self.prefix, self.suffix)
    }
}

/// A PCI vendor or device id, written as four lowercase hex digits ("8086").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PciId(u16);

/// A string that is not a valid [`PciId`].
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0:?} is not a PCI id: four lowercase hex digits")]
pub struct PciIdError(pub String);

impl PciId {
    pub fn new(text: &str) -> Result<PciId, PciIdError> {
        let ok = text.len() == 4
            && text
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
        match u16::from_str_radix(text, 16) {
            Ok(id) if ok => Ok(PciId(id)),
            _ => Err(PciIdError(text.to_owned())),
        }
    }

    pub const fn get(self) -> u16 {
        self.0
    }
}

impl<'de> Deserialize<'de> for PciId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<PciId, D::Error> {
        d.deserialize_str(ViaStr(PciId::new))
    }
}

/// The largest frame side any geometry here accepts, in pixels.
pub const MAX_SIDE: u32 = 16_384;

/// A frame size in pixels: even and nonzero on both sides (whole 2x2 quads),
/// at most [`MAX_SIDE`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Size {
    w: u32,
    h: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawSize {
    w: u32,
    h: u32,
}

/// A size or rectangle off the even grid, empty, or too large.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct GeometryError(pub &'static str);

impl Size {
    pub fn new(w: u32, h: u32) -> Result<Size, GeometryError> {
        if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
            return Err(GeometryError("sides must be even and nonzero"));
        }
        if w > MAX_SIDE || h > MAX_SIDE {
            return Err(GeometryError("a side is above 16384"));
        }
        Ok(Size { w, h })
    }

    pub const fn w(self) -> u32 {
        self.w
    }

    pub const fn h(self) -> u32 {
        self.h
    }
}

impl TryFrom<RawSize> for Size {
    type Error = GeometryError;
    fn try_from(raw: RawSize) -> Result<Size, GeometryError> {
        Size::new(raw.w, raw.h)
    }
}

deserialize_checked!(Size, RawSize);

/// A rectangle in absolute mode pixels: even origin and even nonzero size,
/// so it holds whole 2x2 quads of the colour pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rect {
    x: u32,
    y: u32,
    size: Size,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawRect {
    x: u32,
    y: u32,
    w: u32,
    h: u32,
}

impl Rect {
    pub fn new(x: u32, y: u32, w: u32, h: u32) -> Result<Rect, GeometryError> {
        let size = Size::new(w, h)?;
        if !x.is_multiple_of(2) || !y.is_multiple_of(2) {
            return Err(GeometryError("the origin must be even"));
        }
        if x + w > MAX_SIDE || y + h > MAX_SIDE {
            return Err(GeometryError("the rectangle ends above 16384"));
        }
        Ok(Rect { x, y, size })
    }

    pub const fn x(self) -> u32 {
        self.x
    }

    pub const fn y(self) -> u32 {
        self.y
    }

    pub const fn w(self) -> u32 {
        self.size.w
    }

    pub const fn h(self) -> u32 {
        self.size.h
    }

    /// Whether `inner` lies inside `self`.
    pub const fn contains(self, inner: Rect) -> bool {
        inner.x >= self.x
            && inner.y >= self.y
            && inner.x + inner.size.w <= self.x + self.size.w
            && inner.y + inner.size.h <= self.y + self.size.h
    }
}

impl TryFrom<RawRect> for Rect {
    type Error = GeometryError;
    fn try_from(raw: RawRect) -> Result<Rect, GeometryError> {
        Rect::new(raw.x, raw.y, raw.w, raw.h)
    }
}

deserialize_checked!(Rect, RawRect);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_hold_at_build() {
        assert!(Lines::new(65_535).is_ok());
        assert!(Lines::new(65_536).is_err());
        assert!(GainCode::new(0).is_err());
        assert!(DelayFrames::new(5).is_err());
        assert!(Fraction::new(0.0).is_err());
        assert!(Fraction::new(1.0).is_err());
        assert!(Fraction::new(f64::NAN).is_err());
        assert_eq!(
            Fraction::new(0.5).map(|f| f.of_ns(35_000_000)),
            Ok(17_500_000)
        );
        assert!(Positive::new(0.0).is_err());
        assert!(Name::new("ov08x40").is_ok());
        assert!(Name::new("-x").is_err());
        assert!(Name::new("OV08X40").is_err());
        assert!(Rect::new(1, 0, 4, 4).is_err());
        assert!(Size::new(3856, 2176).is_ok());
        assert_eq!(
            LineTime::from_ns(14_000).map(|t| t.lines_ns(Lines::saturating(2500))),
            Ok(35_000_000)
        );
    }
}
