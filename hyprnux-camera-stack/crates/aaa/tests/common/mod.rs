//! Shared by the integration tests: the shipped sensor file and a made-up
//! calibration file. The calibration's numbers are invented but valid; the
//! real ones come from the owner's calibration session.

// Each test binary uses part of it.
#![allow(dead_code, clippy::unwrap_used)]

use std::fmt::Write;
use std::path::Path;

use hyprnux_camera_stack_sensor::calib::{Calibration, ChromaRatio, Locus, LocusPoint, Mired};
use hyprnux_camera_stack_sensor::SensorDescription;

pub const SENSOR: &[u8] = include_bytes!("../../../../data/sensors/ov08x40.yaml");

pub fn sensor() -> SensorDescription {
    SensorDescription::from_yaml(Path::new("ov08x40.yaml"), SENSOR).unwrap()
}

/// The camera's white (mired, R/G, B/G) of the made-up module: the
/// simulator's light and the calibration file share it.
pub const LOCUS: [(f64, f64, f64); 3] = [
    (154.0, 0.48, 0.72),
    (222.0, 0.58, 0.57),
    (351.0, 0.78, 0.38),
];

pub fn locus() -> Locus {
    Locus::try_from(
        LOCUS
            .iter()
            .map(|&(m, r, b)| LocusPoint {
                mired: Mired::new(m).unwrap(),
                r: ChromaRatio::new(r).unwrap(),
                b: ChromaRatio::new(b).unwrap(),
            })
            .collect::<Vec<_>>(),
    )
    .unwrap()
}

pub fn mired(m: f64) -> Mired {
    Mired::new(m).unwrap()
}

/// A colour matrix with saturation `a`, rows summing to 1.
pub fn ccm(a: f64) -> [[f64; 3]; 3] {
    [
        [1.0 + 2.0 * a, -a, -a],
        [-0.5 * a, 1.0 + a, -0.5 * a],
        [-0.5 * a, -a, 1.0 + 1.5 * a],
    ]
}

/// Shading `1 + c·ρ²` (ρ: 0 at the centre, 1 at the corners) per channel
/// R, Gr, Gb, B at each illuminant.
pub const LSC: [(f64, [f64; 4]); 2] =
    [(154.0, [0.9, 0.7, 0.7, 0.8]), (351.0, [1.1, 0.7, 0.7, 0.6])];

pub fn lsc_gain(c: f64, node: usize) -> f64 {
    let (x, y) = ((node % 33) as f64, (node / 33) as f64);
    let rho2 = (((x - 16.0) / 16.0).powi(2) + ((y - 9.0) / 9.0).powi(2)) / 2.0;
    1.0 + c * rho2
}

/// The made-up calibration file of module `module`, its matrices'
/// saturation `a` at 154 mired and `1.4·a` at 351. Line by line: 1
/// schema, 2 calibration, 3 provenance, 4-7 locus, 8-12 ccm, 13-23 lsc.
pub fn calibration_yaml(module: &str, a: f64) -> String {
    let mut y = String::new();
    writeln!(y, "schema: hyprnux-camera-calib/1").unwrap();
    writeln!(y, "calibration: {{sensor: ov08x40, module: {module}}}").unwrap();
    writeln!(y, "provenance: made-up test tables, not a measurement").unwrap();
    writeln!(y, "locus:").unwrap();
    for (m, r, b) in LOCUS {
        writeln!(y, "  - {{mired: {m}, r: {r}, b: {b}}}").unwrap();
    }
    writeln!(y, "ccm:").unwrap();
    for (m, s) in [(154.0, a), (351.0, 1.4 * a)] {
        let rows: Vec<String> = ccm(s)
            .iter()
            .map(|r| format!("[{}, {}, {}]", r[0], r[1], r[2]))
            .collect();
        writeln!(y, "  - mired: {m}\n    m: [{}]", rows.join(", ")).unwrap();
    }
    writeln!(y, "lsc:").unwrap();
    for (m, c) in LSC {
        writeln!(y, "  - mired: {m}").unwrap();
        for (name, c) in ["r", "gr", "gb", "b"].iter().zip(c) {
            let gains: Vec<String> = (0..627).map(|n| format!("{:.4}", lsc_gain(c, n))).collect();
            writeln!(y, "    {name}: [{}]", gains.join(", ")).unwrap();
        }
    }
    y
}

pub fn calibration(module: &str, a: f64) -> Calibration {
    let name = format!("ov08x40.{module}.calib.yaml");
    Calibration::from_yaml(Path::new(&name), calibration_yaml(module, a).as_bytes()).unwrap()
}

/// A made-up infrared sensor: Y10 at 648 × 368 like the HM1092 [said],
/// about 30 fps, the OV08X40's gain range and the delays 2/2/1 of the
/// pass line (the HM1092's stay unknown until hm1092 is loaded).
pub const IR_SENSOR: &str = "schema: hyprnux-camera-sensor/1
sensor: {name: irtest, kind: infrared}
modes:
  - id: full
    bus_code: Y10_1X10
    size: {w: 648, h: 368}
    active_area: {x: 0, y: 0, w: 648, h: 368}
    line_time_ns: 40000
    frame_length: {min_lines: 836, max_lines: 32767, step_lines: 4}
    exposure: {min_lines: 4, step_lines: 1, margin_lines: 4}
black_level: {bits: 10, r: 64, gr: 64, gb: 64, b: 64}
analogue_gain: {min_code: 128, max_code: 1984, unity_code: 128, step_code: 1}
digital_gain: {min_code: 1024, max_code: 4095, driver_default: 2560}
delays: {exposure: 2, analogue_gain: 2, vertical_blanking: 1}
latch: {deadline_fraction: 0.5}
group_hold: false
noise: {k_dn_per_e: 2.93, read_dn2: 13.81, at: {analogue: 1984, digital: 2560}}
";

pub fn ir_sensor() -> SensorDescription {
    SensorDescription::from_yaml(Path::new("irtest.yaml"), IR_SENSOR.as_bytes()).unwrap()
}
