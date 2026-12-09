//! The sensors the stack has been measured on, `data/measured-sensors.toml`,
//! and the WirePlumber fragment that follows from that list.
//!
//! The file is edited by hand, one table per sensor (see its header). A
//! sensor is listed only after the stack has been measured on it; listing it
//! disables its libcamera device in WirePlumber, so the sensor has one node
//! in PipeWire, the stack's. A sensor that is not listed keeps libcamera as
//! its fallback.
//!
//! - [`parse`] reads the file whole: a file with one fault gives no list, so
//!   a typo never turns into a quiet change of rules;
//! - [`fragment`] is pure: it renders the complete text of
//!   `packaging/wireplumber/52-hyprnux-camera-stack.conf`, comments
//!   included, from a list. The fragment stays a committed file (nothing is
//!   generated at build time); `tests/wireplumber.rs` compares it with this
//!   rendering.

use thiserror::Error;
use toml::de::{DeTable, DeValue};

use crate::units::Name;

/// The most bytes the file may hold.
pub const MAX_BYTES: usize = 16 * 1024;

/// The longest `evidence` text.
const EVIDENCE_MAX: usize = 400;

/// One sensor the stack has been measured on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MeasuredSensor {
    name: Name,
    libcamera_product: Name,
    date: String,
    evidence: String,
}

impl MeasuredSensor {
    /// The sensor's name, as its file `data/sensors/<name>.yaml` spells it.
    pub fn name(&self) -> &Name {
        &self.name
    }

    /// The value compared with `device.product.name` and with
    /// `device.description` of the sensor's libcamera device.
    pub fn libcamera_product(&self) -> &Name {
        &self.libcamera_product
    }

    /// The day of the measurement, `YYYY-MM-DD`.
    pub fn date(&self) -> &str {
        &self.date
    }

    /// The short trace of the proof.
    pub fn evidence(&self) -> &str {
        &self.evidence
    }
}

/// Whether `name` is in `list`.
pub fn is_measured(list: &[MeasuredSensor], name: &str) -> bool {
    list.iter().any(|sensor| sensor.name.as_str() == name)
}

/// Why the file was refused, with the line of the fault (1-based, 0 when the
/// file as a whole).
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("measured-sensors.toml:{line}: {reason}")]
pub struct MeasuredError {
    pub line: usize,
    pub reason: String,
}

impl MeasuredError {
    fn at(line: usize, reason: impl Into<String>) -> MeasuredError {
        MeasuredError {
            line,
            reason: reason.into(),
        }
    }
}

/// Reads the file's bytes: the list, sorted by sensor name, or the first
/// fault. A sensor table holds exactly `libcamera-product`, `date` and
/// `evidence`, each a string.
pub fn parse(bytes: &[u8]) -> Result<Vec<MeasuredSensor>, MeasuredError> {
    if bytes.len() > MAX_BYTES {
        return Err(MeasuredError::at(
            0,
            format!("over {} KiB", MAX_BYTES / 1024),
        ));
    }
    let text = std::str::from_utf8(bytes).map_err(|error| {
        MeasuredError::at(line_at(bytes, error.valid_up_to()), "not UTF-8 text")
    })?;
    let table = DeTable::parse(text).map_err(|error| {
        MeasuredError::at(
            line_at(bytes, error.span().map_or(0, |span| span.start)),
            format!("not valid TOML: {}", error.message()),
        )
    })?;
    let mut list = Vec::new();
    for (key, value) in table.get_ref() {
        let line = line_at(bytes, key.span().start);
        let name =
            Name::new(key.get_ref()).map_err(|error| MeasuredError::at(line, error.to_string()))?;
        let DeValue::Table(fields) = value.get_ref() else {
            return Err(MeasuredError::at(
                line,
                format!("{name}: a table with libcamera-product, date and evidence is expected"),
            ));
        };
        list.push(sensor(bytes, name, fields, line)?);
    }
    list.sort_by(|a, b| a.name.as_str().cmp(b.name.as_str()));
    Ok(list)
}

/// One sensor's table.
fn sensor(
    bytes: &[u8],
    name: Name,
    fields: &DeTable<'_>,
    table_line: usize,
) -> Result<MeasuredSensor, MeasuredError> {
    let mut product = None;
    let mut date = None;
    let mut evidence = None;
    for (key, value) in fields {
        let line = line_at(bytes, key.span().start);
        let DeValue::String(text) = value.get_ref() else {
            return Err(MeasuredError::at(
                line,
                format!("{name}: {:?} is not a string", key.get_ref()),
            ));
        };
        let key_name: &str = key.get_ref();
        match key_name {
            "libcamera-product" => {
                let product_name = Name::new(text)
                    .map_err(|error| MeasuredError::at(line, format!("{name}: {error}")))?;
                product = Some(product_name);
            }
            "date" => {
                if !is_date(text) {
                    return Err(MeasuredError::at(
                        line,
                        format!("{name}: date {text:?} is not YYYY-MM-DD"),
                    ));
                }
                date = Some(text.to_string());
            }
            "evidence" => {
                if text.trim().is_empty()
                    || text.chars().count() > EVIDENCE_MAX
                    || text.contains('\n')
                {
                    return Err(MeasuredError::at(
                        line,
                        format!("{name}: evidence is one line of 1 to {EVIDENCE_MAX} characters"),
                    ));
                }
                evidence = Some(text.to_string());
            }
            other => {
                return Err(MeasuredError::at(
                    line,
                    format!("{name}: {other:?} is not a key of a measured sensor"),
                ));
            }
        }
    }
    let missing = |key: &str| MeasuredError::at(table_line, format!("{name}: {key} is missing"));
    Ok(MeasuredSensor {
        libcamera_product: product.ok_or_else(|| missing("libcamera-product"))?,
        date: date.ok_or_else(|| missing("date"))?,
        evidence: evidence.ok_or_else(|| missing("evidence"))?,
        name,
    })
}

/// `YYYY-MM-DD`, month 01 to 12, day 01 to 31.
fn is_date(text: &str) -> bool {
    let bytes = text.as_bytes();
    if bytes.len() != 10 || bytes[4] != b'-' || bytes[7] != b'-' {
        return false;
    }
    let digits = |range: std::ops::Range<usize>| -> Option<u32> {
        let part = &bytes[range];
        if part.iter().all(u8::is_ascii_digit) {
            std::str::from_utf8(part).ok()?.parse().ok()
        } else {
            None
        }
    };
    matches!(
        (digits(0..4), digits(5..7), digits(8..10)),
        (Some(_), Some(1..=12), Some(1..=31))
    )
}

/// The line (from 1) of byte `at`.
fn line_at(bytes: &[u8], at: usize) -> usize {
    bytes[..at.min(bytes.len())]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

/// The comments that open the fragment: what it is, the cause, the effect,
/// the limit, how to undo it and when it takes effect. Nothing here names a
/// sensor, and nothing promises more than what has been measured.
const HEADER: &str = "\
# Hyprnux (hyprnux-camera-stack package): WirePlumber keeps libcamera away
# from the sensors the Hyprnux camera stack has been measured on, and from
# no other sensor.
# Installed as /usr/share/wireplumber/wireplumber.conf.d/52-hyprnux-camera-stack.conf
# Written for WirePlumber 0.5, next to 50-hyprnux-camera.conf
# (hyprnux-camera-tuning) and 51-hyprnux-camera-relay.conf
# (hyprnux-camera-relay). Those files define arrays of the same name; the
# drop-in rule of PipeWire's configuration, which WirePlumber 0.5 loads
# through, is that arrays are appended (read in its manual, not yet
# observed on a running WirePlumber).
#
# This text is made from data/measured-sensors.toml of the package source,
# and a test compares the two: change that file, not this one.
#
# Cause: the Hyprnux camera daemon (hyprnux-camera-stack.service) holds the
# camera of a measured sensor itself, and its relay publishes the picture in
# PipeWire as \"Hyprnux Camera\". If WirePlumber's libcamera monitor made a
# device of the same sensor (when the pipewire-libcamera plugin is
# installed), applications would list the camera twice, and the two could
# compete for the sensor (not measured).
#
# Effect: the libcamera device of each measured sensor is disabled
# (device.disabled, the way 50-hyprnux-camera.conf disables the device of
# the infrared sensor), so no libcamera node exists for it. A rule has two
# matches, and one is enough: device.api \"libcamera\" with
# device.product.name, or device.api \"libcamera\" with device.description.
# Both are compared with the sensor model as libcamera names it (its kernel
# driver name). WirePlumber 0.5 gives a libcamera device that has no
# description its product name as description, before it reads the rules
# for that device (read in its scripts monitors/libcamera/name-device.lua
# and create-device.lua, version 0.5.19), so a device that has only one of
# the two properties is still matched. Every other sensor keeps libcamera
# as its fallback: with pipewire-libcamera installed it has two nodes, the
# stack's at priority.session 2000 and libcamera's at 1100 at most
# (50-hyprnux-camera.conf).
#
# Limit: WirePlumber's libcamera monitor is not turned off any more. It
# loads whenever pipewire-libcamera is installed, and libcamera lists the
# cameras before this rule applies (device.disabled acts after
# enumeration, docs/design/camera-rust-stack.md in the source). What that
# listing does to a running stream of the stack is not measured. Nor is the
# name each sensor's libcamera device carries in these two properties on a
# running WirePlumber: a wrong name disables nothing, and the sensor then
# has two nodes.
#
# To undo: a file with the same name in /etc/wireplumber/wireplumber.conf.d/
# (every user) or ~/.config/wireplumber/wireplumber.conf.d/ (one user)
# replaces this one. Put \"monitor.libcamera.rules = [ ]\" in it to keep the
# libcamera device of every sensor. To turn the libcamera monitor off for
# everyone, as earlier versions of this file did, set the monitor.libcamera
# feature of the main profile to disabled in wireplumber.profiles.
# Takes effect at WirePlumber's next start.
";

/// The complete text of `52-hyprnux-camera-stack.conf` for `list`: the
/// header, then `monitor.libcamera.rules` with one rule per sensor, in the
/// order of `list` (the order of [`parse`] is by name). The rule disables the
/// device the way 50-hyprnux-camera.conf does for the infrared sensor, and
/// it looks for the name on `device.product.name` or on `device.description`.
/// An empty list gives an empty array: no rule, and no change to the
/// monitor.
pub fn fragment(list: &[MeasuredSensor]) -> String {
    let mut text = String::from(HEADER);
    if list.is_empty() {
        text.push_str("# No sensor is measured yet: no rule.\n");
        text.push_str("monitor.libcamera.rules = [ ]\n");
        return text;
    }
    text.push_str("monitor.libcamera.rules = [\n");
    for sensor in list {
        text.push_str(&format!(
            "  # {}\n  {{\n    matches = [\n      {{\n        device.api = \"libcamera\"\n        device.product.name = \"{product}\"\n      }}\n      {{\n        device.api = \"libcamera\"\n        device.description = \"{product}\"\n      }}\n    ]\n    actions = {{\n      update-props = {{\n        device.disabled = true\n      }}\n    }}\n  }}\n",
            sensor.name, product = sensor.libcamera_product,
        ));
    }
    text.push_str("]\n");
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    const GOOD: &str = "\
[ov08x40]
libcamera-product = \"ov08x40\"
date = \"2026-11-19\"
evidence = \"real takes\"
";

    #[test]
    fn a_good_file_gives_its_sensor() {
        let list = parse(GOOD.as_bytes()).unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0].name().as_str(), "ov08x40");
        assert_eq!(list[0].libcamera_product().as_str(), "ov08x40");
        assert_eq!(list[0].date(), "2026-11-19");
        assert_eq!(list[0].evidence(), "real takes");
        assert!(is_measured(&list, "ov08x40"));
        assert!(!is_measured(&list, "ov02e10"));
    }

    #[test]
    fn an_empty_file_is_an_empty_list() {
        assert_eq!(parse(b"# nothing yet\n").unwrap(), Vec::new());
    }

    #[test]
    fn the_list_is_sorted_by_name() {
        let two = format!(
            "[zz9]\nlibcamera-product = \"zz9\"\ndate = \"2026-12-01\"\nevidence = \"e\"\n{GOOD}"
        );
        let names: Vec<_> = parse(two.as_bytes())
            .unwrap()
            .iter()
            .map(|s| s.name().as_str().to_owned())
            .collect();
        assert_eq!(names, ["ov08x40", "zz9"]);
    }

    #[test]
    fn each_fault_is_refused_with_its_line() {
        let unknown_key = format!("{GOOD}unknown = \"x\"\n");
        let twice = format!("{GOOD}{GOOD}");
        // The whole file, what its fault says, and the line of the fault
        // (0: not checked).
        let cases: [(&str, &str, usize); 8] = [
            (twice.as_str(), "not valid TOML", 0),
            (unknown_key.as_str(), "not a key", 5),
            ("ov02e10 = 3\n", "a table with", 1),
            ("[bad name]\n", "not valid TOML", 1),
            ("[Ov08x40]\nlibcamera-product = \"a\"\n", "not a name", 1),
            (
                "[a]\nlibcamera-product = \"a\"\ndate = \"2026-13-01\"\nevidence = \"e\"\n",
                "YYYY-MM-DD",
                3,
            ),
            (
                "[a]\nlibcamera-product = \"a\"\ndate = \"2026-01-01\"\n",
                "evidence is missing",
                1,
            ),
            (
                "[a]\nlibcamera-product = 7\ndate = \"2026-01-01\"\nevidence = \"e\"\n",
                "not a string",
                2,
            ),
        ];
        for (text, reason, line) in cases {
            let error = parse(text.as_bytes()).unwrap_err();
            assert!(
                error.reason.contains(reason),
                "{text:?}: {} lacks {reason:?}",
                error.reason
            );
            if line != 0 {
                assert_eq!(error.line, line, "{text:?}: {error}");
            }
        }
    }

    #[test]
    fn a_file_over_the_limit_is_refused() {
        let big = vec![b'#'; MAX_BYTES + 1];
        assert!(parse(&big).is_err());
    }

    #[test]
    fn the_rule_of_a_sensor_matches_the_product_name_or_the_description() {
        let list = parse(GOOD.as_bytes()).unwrap();
        let text = fragment(&list);
        let rule = "  {\n    matches = [\n      {\n        device.api = \"libcamera\"\n        device.product.name = \"ov08x40\"\n      }\n      {\n        device.api = \"libcamera\"\n        device.description = \"ov08x40\"\n      }\n    ]\n    actions = {\n      update-props = {\n        device.disabled = true\n      }\n    }\n  }\n";
        assert!(text.contains(rule), "{text}");
        assert!(text.ends_with("]\n"));
    }

    #[test]
    fn an_empty_list_gives_no_rule() {
        let text = fragment(&[]);
        assert!(text.ends_with("monitor.libcamera.rules = [ ]\n"));
        let code: Vec<&str> = text.lines().filter(|l| !l.starts_with('#')).collect();
        assert_eq!(code, ["monitor.libcamera.rules = [ ]"]);
    }
}
