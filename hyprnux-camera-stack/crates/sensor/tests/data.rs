//! The shipped data files, and the "YAML" row of the stage-4 table as far as
//! a library proves it: each invalid field refused with path and line; the
//! last good set stays active; an invalid edit changes 0 fields.

use std::path::Path;

use hyprnux_camera_stack_sensor::config::{self, merge, read_layer, Key, Source};
use hyprnux_camera_stack_sensor::description::{BridgeDescription, Cfa, SensorKind};
use hyprnux_camera_stack_sensor::settings::MinSize;
use hyprnux_camera_stack_sensor::units::Lines;
use hyprnux_camera_stack_sensor::{Catalog, SensorDescription};

const CONFIG: &str = include_str!("../../../data/config.toml");
const CONFIG_FILE: &str = "/usr/share/hyprnux/camera/config.toml";
const SENSOR: &str = include_str!("../../../data/sensors/ov08x40.yaml");
const BRIDGE: &str = include_str!("../../../data/bridges/intel-cvs.yaml");
const SENSOR_FILE: &str = "/usr/share/hyprnux/camera/sensors/ov08x40.yaml";
const BRIDGE_FILE: &str = "/usr/share/hyprnux/camera/bridges/intel-cvs.yaml";

#[test]
fn shipped_sensor_file_holds_the_documented_values() {
    let d = SensorDescription::from_yaml(Path::new(SENSOR_FILE), SENSOR.as_bytes()).unwrap();
    assert_eq!(d.name().as_str(), "ov08x40");
    assert_eq!(d.kind(), SensorKind::Color);
    assert_eq!(d.modes().len(), 1);
    let m = d.mode("full").unwrap();
    assert_eq!((m.size().w(), m.size().h()), (3856, 2176));
    assert_eq!(m.cfa(), Cfa::Grbg);
    let a = m.active_area();
    assert_eq!((a.x(), a.y(), a.w(), a.h()), (2, 0, 3852, 2176));
    assert_eq!(
        m.line_time().lines_ns(Lines::new(2500).unwrap()),
        35_000_000
    );
    assert_eq!(m.frame_length().min().get(), 2500);
    assert_eq!(m.frame_length().max().get(), 32_764);
    assert_eq!(m.exposure().max_for(Lines::new(2500).unwrap()).get(), 2496);
    assert_eq!(m.exposure().max_for(Lines::new(4760).unwrap()).get(), 4756);
    let g = d.analogue_gain();
    assert_eq!(
        (g.min().get(), g.max().get(), g.unity().get()),
        (128, 1984, 128)
    );
    assert_eq!(d.digital_gain().driver_default().get(), 2560);
    let delays = d.delays();
    assert_eq!(
        (
            delays.exposure().get(),
            delays.analogue_gain().get(),
            delays.vertical_blanking().get()
        ),
        (2, 2, 1)
    );
    assert_eq!(d.latch().deadline_fraction().get(), 0.5);
    assert!(!d.group_hold());
    assert_eq!(d.noise().k_dn_per_e(), 2.93);
    assert_eq!(d.black_level().white_stats(), [15_344; 4]);
}

#[test]
fn shipped_bridge_passes_the_one_mode() {
    let mut catalog = Catalog::new();
    catalog
        .load_sensor(Path::new(SENSOR_FILE), SENSOR.as_bytes())
        .unwrap();
    catalog
        .load_bridge(Path::new(BRIDGE_FILE), BRIDGE.as_bytes())
        .unwrap();
    let ids: Vec<_> = catalog
        .modes_through("ov08x40", "intel-cvs")
        .map(|m| m.id().as_str())
        .collect();
    assert_eq!(ids, ["full"]);
    assert_eq!(catalog.modes_through("ov08x40", "other").count(), 0);
    // A sensor without a file has no description: never opened.
    assert!(catalog.sensor("hm1092").is_none());
    catalog.remove_sensor("ov08x40");
    assert!(catalog.sensor("ov08x40").is_none());
    assert_eq!(catalog.modes_through("ov08x40", "intel-cvs").count(), 0);
}

/// The shipped bridge names the two modules whose DKMS build it needs, and
/// asks for the bridge's own driver and the sensor served, no more.
#[test]
fn shipped_bridge_names_the_modules_that_must_be_the_dkms_build() {
    let b = BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), BRIDGE.as_bytes()).unwrap();
    let words = |names: Vec<&hyprnux_camera_stack_sensor::units::Name>| {
        names
            .iter()
            .map(|n| n.as_str().to_owned())
            .collect::<Vec<_>>()
    };
    let listed: Vec<&str> = b.dkms().iter().map(|n| n.as_str()).collect();
    assert_eq!(listed, ["intel_cvs", "ov08x40"]);
    assert_eq!(words(b.dkms_required("ov08x40")), ["intel_cvs", "ov08x40"]);
    // Another sensor behind the bridge: the bridge's driver alone.
    assert_eq!(words(b.dkms_required("ov02e10")), ["intel_cvs"]);
    assert!(b.lists("ov08x40"));
    assert!(!b.lists("ov02e10"));
}

/// `dkms` is optional (empty, so nothing is required), takes the kernel's
/// own spelling of a name either way, and refuses what is not a short list
/// of module names.
#[test]
fn the_dkms_key_is_optional_and_a_bad_one_is_refused_with_its_path() {
    let plain = BRIDGE.replacen("dkms: [intel_cvs, ov08x40]\n", "", 1);
    assert!(!plain.contains("\ndkms:"));
    let b = BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), plain.as_bytes()).unwrap();
    assert!(b.dkms().is_empty());
    assert!(b.dkms_required("ov08x40").is_empty());
    let empty = BRIDGE.replacen("dkms: [intel_cvs, ov08x40]", "dkms: []", 1);
    let b = BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), empty.as_bytes()).unwrap();
    assert!(b.dkms().is_empty());
    // `-` and `_` name one module: the bridge's driver is found either way.
    let dashed = BRIDGE.replacen("dkms: [intel_cvs, ov08x40]", "dkms: [intel-cvs]", 1);
    let b = BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), dashed.as_bytes()).unwrap();
    assert_eq!(b.dkms_required("ov02e10").len(), 1);
    let nine = format!(
        "dkms: [{}]",
        ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9"].join(", ")
    );
    let eight = nine.replace(", m9", "");
    let ok = BRIDGE.replacen("dkms: [intel_cvs, ov08x40]", &eight, 1);
    assert_eq!(
        BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), ok.as_bytes())
            .unwrap()
            .dkms()
            .len(),
        8
    );
    let bad: &[&str] = &[
        &nine,
        "dkms: [Intel_cvs]",
        "dkms: [\"intel cvs\"]",
        "dkms: [\"../intel_cvs\"]",
        "dkms: [\"\"]",
        "dkms: [-intel]",
        "dkms: [intel_cvs, intel-cvs]",
        "dkms: [intel_cvs, intel_cvs]",
        "dkms: intel_cvs",
        "dkms: [[intel_cvs]]",
    ];
    let mut misses = Vec::new();
    for to in bad {
        let text = BRIDGE.replacen("dkms: [intel_cvs, ov08x40]", to, 1);
        match BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), text.as_bytes()) {
            Ok(_) => misses.push(format!("{to}: accepted")),
            Err(err) if !err.to_string().contains("dkms") => {
                misses.push(format!("{to}: no path: {err}"));
            }
            Err(err) if err.line().is_none() => {
                misses.push(format!("{to}: no line: {err}"));
            }
            Err(_) => {}
        }
    }
    assert!(misses.is_empty(), "{misses:#?}");
    // The key twice is refused.
    let twice = BRIDGE.replacen("allow:", "dkms: [intel_cvs]\nallow:", 1);
    assert!(BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), twice.as_bytes()).is_err());
}

#[test]
fn a_dash_and_an_underscore_are_one_module_name() {
    use hyprnux_camera_stack_sensor::description::same_module;
    assert!(same_module("intel_cvs", "intel-cvs"));
    assert!(same_module("intel_cvs", "intel_cvs"));
    assert!(!same_module("intel_cvs", "intel_cv"));
    assert!(!same_module("intel_cvs", "intelxcvs"));
    assert!(!same_module("ab", "ba"));
}

/// One invalid edit: the text replaced, the field path the error must name
/// (empty: none checked), and the text whose line the error must give.
struct Edit {
    from: &'static str,
    to: &'static str,
    path: &'static str,
    line_of: &'static str,
}

const EDITS: &[Edit] = &[
    Edit {
        from: "name: ov08x40",
        to: "name: OV08X40",
        path: "sensor.name",
        line_of: "sensor:",
    },
    Edit {
        from: "kind: color",
        to: "kind: purple",
        path: "sensor.kind",
        line_of: "sensor:",
    },
    Edit {
        from: "kind: color",
        to: "kind: infrared",
        path: "sensor",
        line_of: "sensor:",
    },
    Edit {
        from: "sensor/1",
        to: "sensor/2",
        path: "schema",
        line_of: "schema:",
    },
    Edit {
        // A code the stack does not take (12 bits is one now).
        from: "SGRBG10_1X10",
        to: "SRGGB14_1X14",
        path: "modes[0].bus_code",
        line_of: "bus_code:",
    },
    Edit {
        from: "{w: 3856, h: 2176}",
        to: "{w: 3855, h: 2176}",
        path: "modes[0].size",
        line_of: "size:",
    },
    Edit {
        from: "w: 3852,",
        to: "w: 3856,",
        path: "modes[0]",
        line_of: "- id: full",
    },
    Edit {
        from: "line_time_ns: 14000",
        to: "line_time_ns: 0",
        path: "modes[0].line_time_ns",
        line_of: "line_time_ns:",
    },
    Edit {
        from: "min_lines: 2500",
        to: "min_lines: 40000",
        path: "modes[0].frame_length",
        line_of: "frame_length:",
    },
    Edit {
        from: "max_lines: 32767",
        to: "max_lines: 70000",
        path: "modes[0].frame_length.max_lines",
        line_of: "frame_length:",
    },
    Edit {
        from: "step_lines: 4}",
        to: "step_lines: 0}",
        path: "modes[0].frame_length",
        line_of: "frame_length:",
    },
    Edit {
        from: "min_lines: 2500",
        to: "min_lines: 2000",
        path: "modes[0]",
        line_of: "- id: full",
    },
    Edit {
        from: "{min_lines: 4,",
        to: "{min_lines: 0,",
        path: "modes[0].exposure",
        line_of: "exposure: {",
    },
    Edit {
        from: "margin_lines: 4}",
        to: "margin_lines: 2600}",
        path: "modes[0]",
        line_of: "- id: full",
    },
    Edit {
        from: "{bits: 10,",
        to: "{bits: 20,",
        path: "black_level",
        line_of: "black_level:",
    },
    Edit {
        from: "r: 64,",
        to: "r: 900,",
        path: "black_level",
        line_of: "black_level:",
    },
    Edit {
        from: "max_code: 1984",
        to: "max_code: 100",
        path: "analogue_gain",
        line_of: "analogue_gain:",
    },
    Edit {
        from: "unity_code: 128",
        to: "unity_code: 2000",
        path: "analogue_gain",
        line_of: "analogue_gain:",
    },
    Edit {
        from: "min_code: 128",
        to: "min_code: 0",
        path: "analogue_gain.min_code",
        line_of: "analogue_gain:",
    },
    Edit {
        from: "driver_default: 2560",
        to: "driver_default: 5000",
        path: "digital_gain",
        line_of: "digital_gain:",
    },
    Edit {
        from: "{exposure: 2,",
        to: "{exposure: 5,",
        path: "delays.exposure",
        line_of: "delays:",
    },
    Edit {
        from: "vertical_blanking: 1",
        to: "vertical_blanking: 3",
        path: "delays",
        line_of: "delays:",
    },
    Edit {
        from: "deadline_fraction: 0.5",
        to: "deadline_fraction: 1.5",
        path: "latch.deadline_fraction",
        line_of: "latch:",
    },
    Edit {
        from: "group_hold: false",
        to: "group_hold: maybe",
        path: "group_hold",
        line_of: "group_hold:",
    },
    Edit {
        from: "group_hold: false",
        to: "group_hold: false\ngroup_hlod: true",
        path: "group_hlod",
        line_of: "group_hlod:",
    },
    Edit {
        from: "k_dn_per_e: 2.93",
        to: "k_dn_per_e: -2.93",
        path: "noise.k_dn_per_e",
        line_of: "noise:",
    },
    Edit {
        from: "analogue: 1984",
        to: "analogue: 2000",
        path: "noise",
        line_of: "noise:",
    },
    Edit {
        from: "digital: 2560",
        to: "digital: 2048",
        path: "noise",
        line_of: "noise:",
    },
];

fn line_of(text: &str, needle: &str) -> Option<usize> {
    text.lines().position(|l| l.contains(needle)).map(|i| i + 1)
}

#[test]
fn each_invalid_field_is_refused_with_path_and_line_and_changes_nothing() {
    let mut catalog = Catalog::new();
    catalog
        .load_sensor(Path::new(SENSOR_FILE), SENSOR.as_bytes())
        .unwrap();
    let good = catalog.clone();
    let mut misses = Vec::new();
    for edit in EDITS {
        assert!(SENSOR.contains(edit.from), "{}", edit.from);
        let text = SENSOR.replacen(edit.from, edit.to, 1);
        let Err(err) = catalog.load_sensor(Path::new(SENSOR_FILE), text.as_bytes()) else {
            misses.push(format!("{}: accepted", edit.to));
            continue;
        };
        let message = err.to_string();
        let line = line_of(&text, edit.line_of);
        if !message.starts_with(SENSOR_FILE) || !message.contains(edit.path) || err.line() != line {
            misses.push(format!(
                "{} (want {}, line {line:?}): {message}",
                edit.to, edit.path
            ));
        }
        // The last good set stays active: 0 fields changed.
        assert_eq!(catalog, good, "{message}");
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));
}

#[test]
fn structural_refusals_name_their_place() {
    // A missing section, a repeated mode, a file named for another sensor.
    let missing = SENSOR.replacen("latch: {deadline_fraction: 0.5}\n", "", 1);
    let err = SensorDescription::from_yaml(Path::new(SENSOR_FILE), missing.as_bytes()).unwrap_err();
    assert!(err.to_string().contains("latch"), "{err}");
    assert!(err.line().is_some(), "{err}");

    let start = SENSOR.find("  - id: full").unwrap();
    let end = SENSOR.find("# 64 at 10 bits").unwrap();
    let twice = format!("{}{}", &SENSOR[..end], &SENSOR[start..]);
    let err = SensorDescription::from_yaml(Path::new(SENSOR_FILE), twice.as_bytes()).unwrap_err();
    assert!(
        err.to_string().contains("modes") && err.to_string().contains("twice"),
        "{err}"
    );
    assert_eq!(err.line(), line_of(&twice, "  - id: full"), "{err}");

    let err =
        SensorDescription::from_yaml(Path::new("ov08x41.yaml"), SENSOR.as_bytes()).unwrap_err();
    assert!(err.to_string().contains("sensor"), "{err}");
    assert_eq!(err.line(), line_of(SENSOR, "sensor:"), "{err}");

    let bad = BRIDGE.replacen("{w: 3856, h: 2176}", "{w: 3856, h: 0}", 1);
    let err = BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), bad.as_bytes()).unwrap_err();
    assert!(err.to_string().contains("allow[0].sizes[0]"), "{err}");
    assert_eq!(err.line(), line_of(&bad, "- {sensor"), "{err}");
}

const PLATFORM: &str = include_str!("../../../data/platforms/ipu6.yaml");
const PLATFORM_FILE: &str = "/usr/share/hyprnux/camera/platforms/ipu6.yaml";

/// P37: the platform file, the bridge's entity and the sensor's test
/// pattern hold the documented values.
#[test]
fn shipped_platform_and_new_fields_hold_the_documented_values() {
    let mut catalog = Catalog::new();
    let p = catalog
        .load_platform(Path::new(PLATFORM_FILE), PLATFORM.as_bytes())
        .unwrap()
        .clone();
    assert_eq!(p.name().as_str(), "ipu6");
    assert_eq!(p.pci(), (0x8086, 0x7d19));
    assert_eq!(p.csi2().number("Intel IPU6 CSI2 4"), Some(4));
    assert_eq!(p.csi2().number("Intel IPU6 CSI2 04"), None);
    assert_eq!(p.csi2().number("Intel IPU6 CSI2 "), None);
    assert_eq!(p.csi2().number("Intel IPU6 ISYS Capture 4"), None);
    assert_eq!(
        p.capture().pattern().number("Intel IPU6 ISYS Capture 33"),
        Some(33)
    );
    assert_eq!(p.capture().csi2_source_pad(), 1);
    assert_eq!(p.raw_buffers(), 4);
    assert_eq!(catalog.platform_for_pci(0x8086, 0x7d19), Some(&p));
    // Every IPU6 that mainline intel-ipu6 binds (`modinfo
    // intel-ipu6`), and no IPU7 (intel-ipu7 binds 645d and b05d).
    for device in [0xa75d, 0x462e, 0x465d, 0x4e19, 0x9a19] {
        assert_eq!(catalog.platform_for_pci(0x8086, device), Some(&p));
    }
    for device in [0x645d, 0xb05d] {
        assert!(catalog.platform_for_pci(0x8086, device).is_none());
    }
    catalog.remove_platform("ipu6");
    assert!(catalog.platform_for_pci(0x8086, 0x7d19).is_none());

    let b = BridgeDescription::from_yaml(Path::new(BRIDGE_FILE), BRIDGE.as_bytes()).unwrap();
    assert_eq!(b.entity().as_str(), "Intel CVS");
    let s = SensorDescription::from_yaml(Path::new(SENSOR_FILE), SENSOR.as_bytes()).unwrap();
    assert_eq!(s.test_pattern().map(|t| t.colour_bars()), Some(2));
    let q = s.quad_field().unwrap();
    assert_eq!(
        (q.min_level_dn(), q.warm_up(), q.ema(), q.cap(), q.bound()),
        (8.0, 4, 0.25, 0.01, 0.75)
    );
}

/// The quad gain field's tuning is refused outside its ranges, with its
/// path and line.
#[test]
fn an_out_of_range_quad_field_is_refused() {
    let mut catalog = Catalog::new();
    for (from, to) in [
        ("min_level_dn: 8", "min_level_dn: 0"),
        ("warm_up: 4", "warm_up: 0"),
        ("ema: 0.25", "ema: 1.5"),
        ("cap: 0.01", "cap: 0.5"),
        ("bound: 0.75", "bound: 1.0"),
        ("bound: 0.75", "bound: 0.75, offset: 1"),
    ] {
        assert!(SENSOR.contains(from), "{from}");
        let text = SENSOR.replacen(from, to, 1);
        let err = catalog
            .load_sensor(Path::new(SENSOR_FILE), text.as_bytes())
            .unwrap_err();
        assert!(err.to_string().contains("quad_field"), "{to}: {err}");
        assert_eq!(err.line(), line_of(&text, "quad_field:"), "{to}: {err}");
    }
}

/// P37: each invalid or unknown field of the platform file, the bridge's
/// entity and the sensor's test pattern is refused with its path and line,
/// and the last good set stays active.
#[test]
fn each_invalid_platform_or_new_field_is_refused_with_path_and_line() {
    let mut catalog = Catalog::new();
    catalog
        .load_platform(Path::new(PLATFORM_FILE), PLATFORM.as_bytes())
        .unwrap();
    catalog
        .load_bridge(Path::new(BRIDGE_FILE), BRIDGE.as_bytes())
        .unwrap();
    catalog
        .load_sensor(Path::new(SENSOR_FILE), SENSOR.as_bytes())
        .unwrap();
    let good = catalog.clone();
    // (from, to, the path the error names, the text whose line it gives)
    let platform_edits: &[(&str, &str, &str, &str)] = &[
        ("platform/1", "platform/2", "schema", "schema:"),
        ("name: ipu6", "name: IPU6", "platform.name", "platform:"),
        ("\"8086\"", "\"808G\"", "platform.pci.vendor", "platform:"),
        ("\"7d19\"", "\"7D19\"", "platform.pci.device", "platform:"),
        ("\"7d19\"", "\"7d1\"", "platform.pci.device", "platform:"),
        (
            "device: \"7d19\"}",
            "device: \"7d19\", bus: 0}",
            "platform.pci",
            "platform:",
        ),
        ("CSI2 {n}\"", "CSI2\"", "csi2.pattern", "csi2:"),
        ("CSI2 {n}\"", "CSI2 {n} {n}\"", "csi2.pattern", "csi2:"),
        ("CSI2 {n}\"", "CSI2 {n} \"", "csi2.pattern", "csi2:"),
        ("csi2: {pattern", "csi2: {port: 4, pattern", "csi2", "csi2:"),
        ("Capture {n}\"", "Capture\"", "capture.pattern", "capture:"),
        (
            "csi2_source_pad: 1",
            "csi2_source_pad: 256",
            "capture",
            "capture:",
        ),
        (
            "csi2_source_pad: 1",
            "csi2_source_pad: -1",
            "capture.csi2_source_pad",
            "capture:",
        ),
        (
            "raw_buffers: 4",
            "raw_buffers: 2",
            "raw_buffers",
            "raw_buffers:",
        ),
        (
            "raw_buffers: 4",
            "raw_buffers: 7",
            "raw_buffers",
            "raw_buffers:",
        ),
        (
            "raw_buffers: 4",
            "raw_buffers: 4\nframe_sync: csi2",
            "frame_sync",
            "frame_sync:",
        ),
    ];
    let mut misses = Vec::new();
    for (from, to, path, line_of_text) in platform_edits {
        assert!(PLATFORM.contains(from), "{from}");
        let text = PLATFORM.replacen(from, to, 1);
        let Err(err) = catalog.load_platform(Path::new(PLATFORM_FILE), text.as_bytes()) else {
            misses.push(format!("{to}: accepted"));
            continue;
        };
        let message = err.to_string();
        let line = line_of(&text, line_of_text);
        if !message.starts_with(PLATFORM_FILE) || !message.contains(path) || err.line() != line {
            misses.push(format!("{to} (want {path}, line {line:?}): {message}"));
        }
        assert_eq!(catalog, good, "{message}");
    }
    let bridge_edits: &[(&str, &str, &str)] = &[
        ("entity: \"Intel CVS\"", "entity: \"\"", "bridge.entity"),
        (
            "entity: \"Intel CVS\"",
            "entity: \" Intel CVS\"",
            "bridge.entity",
        ),
        (
            "entity: \"Intel CVS\"",
            "entity: \"Intel\\tCVS\"",
            "bridge.entity",
        ),
        (", entity: \"Intel CVS\"", "", "bridge"),
    ];
    for (from, to, path) in bridge_edits {
        assert!(BRIDGE.contains(from), "{from}");
        let text = BRIDGE.replacen(from, to, 1);
        let Err(err) = catalog.load_bridge(Path::new(BRIDGE_FILE), text.as_bytes()) else {
            misses.push(format!("{to}: accepted"));
            continue;
        };
        let message = err.to_string();
        let line = line_of(&text, "bridge:");
        if !message.contains(path) || err.line() != line {
            misses.push(format!("{to} (want {path}, line {line:?}): {message}"));
        }
        assert_eq!(catalog, good, "{message}");
    }
    let sensor_edits: &[(&str, &str, &str)] = &[
        ("colour_bars: 2", "colour_bars: 0", "test_pattern"),
        ("colour_bars: 2", "colour_bars: 64", "test_pattern"),
        ("colour_bars: 2", "colour_bars: 2, solid: 1", "test_pattern"),
    ];
    for (from, to, path) in sensor_edits {
        let text = SENSOR.replacen(from, to, 1);
        let Err(err) = catalog.load_sensor(Path::new(SENSOR_FILE), text.as_bytes()) else {
            misses.push(format!("{to}: accepted"));
            continue;
        };
        let message = err.to_string();
        let line = line_of(&text, "test_pattern:");
        if !message.contains(path) || err.line() != line {
            misses.push(format!("{to} (want {path}, line {line:?}): {message}"));
        }
        assert_eq!(catalog, good, "{message}");
    }
    assert!(misses.is_empty(), "{}", misses.join("\n"));

    // A file named for another platform.
    let err = catalog
        .load_platform(Path::new("ipu7.yaml"), PLATFORM.as_bytes())
        .unwrap_err();
    assert!(err.to_string().contains("platform"), "{err}");
    assert_eq!(err.line(), line_of(PLATFORM, "platform:"), "{err}");
    assert_eq!(catalog, good);
}

/// The sensors shipped with a file (five of them described from their
/// kernel drivers), by name.
const SHIPPED_SENSORS: [&str; 6] = [
    "hi556", "ov01a10", "ov02c10", "ov02e10", "ov08x40", "ov2740",
];

/// The package's PKGBUILD: the one in the package's own folder, else the one
/// in the recipes repository beside it. When neither is there, says so on
/// stderr and gives `None`, and the checks that read it are skipped.
fn recipe() -> Option<String> {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for path in [
        root.join("PKGBUILD"),
        root.join("../../hyprnux-packages/hyprnux-camera-stack/PKGBUILD"),
    ] {
        if let Ok(text) = std::fs::read_to_string(&path) {
            return Some(text);
        }
    }
    eprintln!("skipped: hyprnux-camera-stack/PKGBUILD is not in this repository");
    None
}

/// Every file of `data/sensor-defaults/` is installed by the PKGBUILD (its
/// `_data` names each one, and names no file that is not there), is a
/// sensor's defaults for a sensor shipped with a description (or the
/// generic `unmeasured.toml`, which sets `matrix` alone), is read as
/// the sensor level with no note and at least one key, and is under the
/// reader's bound (so that the camera reads it whole).
#[test]
fn every_shipped_sensor_defaults_file_is_installed_and_reads_clean() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let dir = root.join("data").join(config::SENSOR_DEFAULTS_DIR);
    let pkgbuild = recipe();
    let installed: Vec<&str> = pkgbuild
        .as_deref()
        .unwrap_or_default()
        .lines()
        .map(str::trim)
        .filter_map(|line| line.strip_prefix("sensor-defaults/"))
        .collect();
    let mut files: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no sensor-defaults file shipped");
    for file in &files {
        assert!(
            pkgbuild.is_none() || installed.contains(&file.as_str()),
            "the PKGBUILD's _data does not install sensor-defaults/{file}"
        );
        let name = file
            .strip_suffix(".toml")
            .unwrap_or_else(|| panic!("{file}: a sensor-defaults file ends in .toml"));
        let generic = name == config::UNMEASURED_DEFAULTS;
        assert!(
            generic || SHIPPED_SENSORS.contains(&name),
            "{file}: no sensor {name} ships"
        );
        let path = dir.join(file);
        assert!(
            std::fs::metadata(&path).unwrap().len() <= config::MAX_BYTES,
            "{file}: over the reader's bound"
        );
        let layer = config::read_file(Source::Sensor, &path);
        assert_eq!(layer.notes, Vec::new(), "{file}");
        assert!(!layer.is_empty(), "{file}: no key");
        if generic {
            let set: Vec<Key> = Key::ALL
                .into_iter()
                .filter(|key| layer.get(*key).is_some())
                .collect();
            assert_eq!(set, [Key::Matrix], "{file}");
        }
        // The camera finds it by the sensor's name.
        let by_name = config::read_sensor_defaults(&root.join("data"), name).unwrap();
        assert_eq!(by_name, layer, "{file}");
    }
    // The other way: every line of `_data` that names one is a file here.
    for line in &installed {
        assert!(
            files.iter().any(|file| file == line),
            "the PKGBUILD installs sensor-defaults/{line}, which is not in data/"
        );
    }
    // No default for the sensors the shipped file already suits.
    assert_eq!(files, ["ov02e10.toml", "unmeasured.toml"]);
}

/// The top-level keys of a sensor file that hold values a source must
/// back.
const VALUE_KEYS: [&str; 8] = [
    "black_level:",
    "analogue_gain:",
    "digital_gain:",
    "delays:",
    "latch:",
    "group_hold:",
    "noise:",
    "test_pattern:",
];

/// Every sensor file of `data/sensors/` loads and validates whole, as the
/// daemon reads it (one catalog), describes a colour sensor with Bayer
/// modes only, and is installed by the PKGBUILD; the five drawn from their
/// kernel drivers label each value with a driver line or an assumption.
#[test]
fn every_shipped_sensor_file_loads_and_validates() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../data/sensors");
    let mut names: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .filter_map(|name| name.strip_suffix(".yaml").map(str::to_owned))
        .collect();
    names.sort();
    assert_eq!(names, SHIPPED_SENSORS);
    let pkgbuild = recipe();
    let mut catalog = Catalog::new();
    for name in &names {
        let text = std::fs::read_to_string(dir.join(format!("{name}.yaml"))).unwrap();
        let file = format!("/usr/share/hyprnux/camera/sensors/{name}.yaml");
        let d = catalog
            .load_sensor(Path::new(&file), text.as_bytes())
            .unwrap_or_else(|e| panic!("{e}"))
            .clone();
        assert_eq!(d.name().as_str(), name);
        assert_eq!(d.kind(), SensorKind::Color, "{name}");
        assert!(!d.modes().is_empty(), "{name}");
        for m in d.modes() {
            assert_ne!(m.cfa(), Cfa::Mono, "{name} {}", m.id().as_str());
            assert_eq!(m.bus_code().bits(), 10, "{name} {}", m.id().as_str());
        }
        assert!(
            pkgbuild.as_deref().is_none_or(|p| p
                .lines()
                .any(|l| l.trim() == format!("sensors/{name}.yaml"))),
            "the PKGBUILD's _data does not install sensors/{name}.yaml"
        );
        if *name == "ov08x40" {
            continue;
        }
        // A driver-drawn file: each value's comment block names its driver
        // line or says it is an assumption.
        let lines: Vec<&str> = text.lines().collect();
        let label = format!("[{name}.c v7.3.4 l.");
        assert!(text.contains(&label), "{name}: no {label}");
        for (i, line) in lines.iter().enumerate() {
            if !VALUE_KEYS.iter().any(|k| line.starts_with(k)) {
                continue;
            }
            let block: Vec<&str> = lines[..i]
                .iter()
                .rev()
                .take_while(|l| l.starts_with('#'))
                .copied()
                .collect();
            let labelled = block
                .iter()
                .any(|l| l.contains(&label) || l.contains("[assumption"));
            assert!(labelled, "{name} line {}: {line} has no source", i + 1);
        }
    }
    // The five driver-drawn sensors, as their files give them.
    for (name, size, cfa, line_ns, unity) in [
        ("ov02e10", (1928, 1088), Cfa::Grbg, 14_833, 16),
        ("ov02c10", (1928, 1092), Cfa::Grbg, 14_250, 16),
        ("ov01a10", (1280, 800), Cfa::Bggr, 18_600, 256),
        ("ov2740", (1932, 1092), Cfa::Grbg, 15_000, 128),
        ("hi556", (2592, 1944), Cfa::Grbg, 16_110, 1),
    ] {
        let d = catalog.sensor(name).unwrap();
        let m = &d.modes()[0];
        assert_eq!((m.size().w(), m.size().h()), size, "{name}");
        assert_eq!(m.cfa(), cfa, "{name}");
        assert_eq!(
            m.line_time().lines_ns(Lines::new(1).unwrap()),
            line_ns,
            "{name}"
        );
        assert_eq!(d.analogue_gain().unity().get(), unity, "{name}");
        assert_eq!(d.black_level().levels(), [64; 4], "{name}");
        assert_eq!(
            d.digital_gain().driver_default(),
            d.digital_gain().unity(),
            "{name}: the held digital code is the smallest"
        );
        assert!(d.quad_field().is_none(), "{name}");
    }
    assert_eq!(catalog.sensor("hi556").unwrap().modes().len(), 4);
}

/// `min-size` ships at 1280x720, in the code and in the shipped
/// file; "off" stays the user's choice and wins from the user's file.
#[test]
fn min_size_ships_at_720p() {
    let hd = MinSize::At {
        width: 1280,
        height: 720,
    };
    assert_eq!(MinSize::default(), hd, "the code's default");
    assert_eq!(merge(&[]).min_size(), hd, "built in");
    let shipped = read_layer(Source::Shipped, Path::new(CONFIG_FILE), CONFIG.as_bytes());
    assert_eq!(
        merge(std::slice::from_ref(&shipped)).min_size(),
        hd,
        "the shipped file"
    );
    assert_eq!(MinSize::from_word("off"), Some(MinSize::Off));
    let user = read_layer(
        Source::User,
        Path::new("config.toml"),
        b"min-size = \"off\"\n",
    );
    assert_eq!(
        merge(&[shipped, user]).min_size(),
        MinSize::Off,
        "the user's off"
    );
}
