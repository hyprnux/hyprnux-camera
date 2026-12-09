//! The crate's pass lines, against the fake kernel (capture design,
//! section 4).

#![allow(clippy::unwrap_used)]

mod controls;
mod graph;
mod lanes;
mod paced;
mod stream;

use std::path::Path;

use hyprnux_camera_stack_sensor::platform::PlatformDescription;
use hyprnux_camera_stack_sensor::units::Size;
use hyprnux_camera_stack_sensor::Catalog;

const SENSOR: &str = include_str!("../../../../data/sensors/ov08x40.yaml");
const BRIDGE: &str = include_str!("../../../../data/bridges/intel-cvs.yaml");
const PLATFORM: &str = include_str!("../../../../data/platforms/ipu6.yaml");

/// The shipped files, as the daemon loads them.
pub(crate) fn catalog() -> Catalog {
    let mut catalog = Catalog::new();
    catalog
        .load_sensor(Path::new("ov08x40.yaml"), SENSOR.as_bytes())
        .unwrap();
    catalog
        .load_bridge(Path::new("intel-cvs.yaml"), BRIDGE.as_bytes())
        .unwrap();
    catalog
        .load_platform(Path::new("ipu6.yaml"), PLATFORM.as_bytes())
        .unwrap();
    catalog
}

pub(crate) fn platform(catalog: &Catalog) -> PlatformDescription {
    catalog.platform_for_pci(0x8086, 0x7d19).unwrap().clone()
}

/// The shipped sensor file renamed and set to infrared.
pub(crate) fn infrared_file(name: &str) -> String {
    let from = "sensor: {name: ov08x40, kind: color}";
    assert!(SENSOR.contains(from));
    SENSOR
        .replace(from, &format!("sensor: {{name: {name}, kind: infrared}}"))
        .replace("bus_code: SGRBG10_1X10", "bus_code: Y10_1X10")
}

/// The shipped bridge file allowing another sensor than the OV08X40.
pub(crate) fn bridge_without_sensor() -> String {
    let from = "{sensor: ov08x40,";
    assert!(BRIDGE.contains(from));
    BRIDGE.replace(from, "{sensor: ov13b10,")
}

pub(crate) fn full() -> Size {
    Size::new(3856, 2176).unwrap()
}
