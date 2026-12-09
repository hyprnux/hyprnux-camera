//! The WirePlumber fragment of the package against the list of the sensors
//! the stack has been measured on: the fragment is a committed
//! file, and it says what the list says, no more. Files of the package only:
//! no device is opened.

use std::path::Path;

use hyprnux_camera_stack_sensor::measured::{fragment, is_measured, parse, MeasuredSensor};
use hyprnux_camera_stack_sensor::SensorDescription;

const MEASURED: &str = include_str!("../../../data/measured-sensors.toml");
const COMMITTED: &str = include_str!("../../../packaging/wireplumber/52-hyprnux-camera-stack.conf");
const FRAGMENT: &str = "packaging/wireplumber/52-hyprnux-camera-stack.conf";

fn measured() -> Vec<MeasuredSensor> {
    match parse(MEASURED.as_bytes()) {
        Ok(list) => list,
        Err(error) => panic!("data/measured-sensors.toml: {error}"),
    }
}

/// The lines of a fragment that are not comments, as WirePlumber reads them.
fn code(text: &str) -> Vec<&str> {
    text.lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .collect()
}

/// The `device.product.name` values a fragment's rules match.
fn products(text: &str) -> Vec<&str> {
    code(text)
        .into_iter()
        .filter_map(|line| line.strip_prefix("device.product.name = \""))
        .filter_map(|rest| rest.strip_suffix('"'))
        .collect()
}

/// The `device.description` values a fragment's rules match.
fn descriptions(text: &str) -> Vec<&str> {
    code(text)
        .into_iter()
        .filter_map(|line| line.strip_prefix("device.description = \""))
        .filter_map(|rest| rest.strip_suffix('"'))
        .collect()
}

#[test]
fn the_committed_fragment_is_the_render_of_the_measured_list() {
    let want = fragment(&measured());
    if COMMITTED == want {
        return;
    }
    let line = COMMITTED
        .lines()
        .zip(want.lines())
        .position(|(have, want)| have != want)
        .map_or_else(
            || COMMITTED.lines().count().min(want.lines().count()) + 1,
            |at| at + 1,
        );
    let expected = Path::new(env!("CARGO_TARGET_TMPDIR")).join("52-hyprnux-camera-stack.conf");
    std::fs::write(&expected, &want).unwrap();
    panic!(
        "{FRAGMENT} is not what the render gives for data/measured-sensors.toml \
         (first difference at line {line}). The fragment is a committed file made from \
         that list, with the function `measured::fragment`. If you changed the list or \
         the function, the right text is now in {path}: read it, then copy it over with \
         `cp {path} packages/hyprnux-camera-stack/{FRAGMENT}` and commit both. If you \
         edited the fragment by hand, put the change in the list or in the function \
         instead.",
        path = expected.display(),
    );
}

#[test]
fn the_render_has_a_rule_for_the_ov08x40() {
    let list = measured();
    assert!(is_measured(&list, "ov08x40"));
    let wanted: Vec<&str> = list
        .iter()
        .map(|sensor| sensor.libcamera_product().as_str())
        .collect();
    for text in [fragment(&list), COMMITTED.to_owned()] {
        let found = products(&text);
        assert!(found.contains(&"ov08x40"), "{text}");
        assert_eq!(found, wanted, "{text}");
        assert_eq!(descriptions(&text), wanted, "{text}");
        let rules = code(&text);
        assert!(rules.contains(&"device.api = \"libcamera\""));
        assert!(rules.contains(&"device.disabled = true"));
        // Two match objects, one enough: the product name, or the description.
        for product in &wanted {
            let by_name = format!("device.product.name = \"{product}\"");
            let by_description = format!("device.description = \"{product}\"");
            let both = [
                "{",
                "device.api = \"libcamera\"",
                by_name.as_str(),
                "}",
                "{",
                "device.api = \"libcamera\"",
                by_description.as_str(),
                "}",
            ];
            assert!(
                rules.windows(both.len()).any(|lines| lines == both),
                "{text}"
            );
        }
    }
}

#[test]
fn the_render_has_no_rule_for_a_sensor_that_is_not_measured() {
    let list = measured();
    for sensor in ["ov02e10", "hi556", "xx2000"] {
        assert!(!is_measured(&list, sensor), "{sensor} is in the list");
        for text in [fragment(&list), COMMITTED.to_owned()] {
            assert!(!text.contains(sensor), "{sensor} is in the fragment");
        }
    }
}

#[test]
fn an_empty_list_gives_no_rule_and_leaves_the_monitor_alone() {
    let text = fragment(&[]);
    assert_eq!(code(&text), ["monitor.libcamera.rules = [ ]"], "{text}");
    assert!(products(&text).is_empty());
    assert!(descriptions(&text).is_empty());
}

#[test]
fn the_monitor_is_not_turned_off_any_more() {
    let list = measured();
    for text in [fragment(&list), fragment(&[]), COMMITTED.to_owned()] {
        assert!(!text.contains("monitor.libcamera = disabled"), "{text}");
        assert!(
            !code(&text)
                .iter()
                .any(|line| line.starts_with("wireplumber.profiles")),
            "a profile is set: {text}"
        );
    }
}

#[test]
fn every_measured_sensor_has_its_sensor_file() {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/sensors");
    for sensor in measured() {
        let name = sensor.name().as_str();
        let path = folder.join(format!("{name}.yaml"));
        let bytes = std::fs::read(&path).unwrap_or_else(|error| {
            panic!(
                "{name} is in data/measured-sensors.toml but data/sensors/{name}.yaml is \
                 not readable: {error}"
            )
        });
        let description = SensorDescription::from_yaml(&path, &bytes).unwrap();
        assert_eq!(description.name().as_str(), name, "{}", path.display());
    }
}

/// The daemon keeps a listed sensor's camera when the media graph cannot be
/// read, on the strength of the entry alone: each entry has to
/// say when the sensor was measured and on what evidence, so that a sensor
/// is never listed on a bare name.
#[test]
fn measured_entries_carry_a_trace() {
    for sensor in measured() {
        let name = sensor.name().as_str();
        assert_eq!(sensor.date().len(), 10, "{name}: no date");
        assert!(!sensor.evidence().trim().is_empty(), "{name}: no evidence");
    }
}
