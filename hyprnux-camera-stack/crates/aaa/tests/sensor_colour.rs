//! The shipped per-sensor colour data in the loops (parity plan §G.4,
//! proof 2 and its opposite): with the shipped `sensors/ov08x40.toml`
//! loaded, `matrix = 0` gives the identity bit for bit on every frame of a
//! closed-loop stream whose gain sweeps past the knee and whose light
//! changes colour, and the white balance stays uncalibrated; `matrix = 2`
//! gives the old V1 matrix at the fallback temperature under the knee.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use hyprnux_camera_stack_aaa::colour::{strength, ColourTuning, MatrixStrength};
use hyprnux_camera_stack_aaa::Loops;
use hyprnux_camera_stack_sensor::calib::LSC_NODES;
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::settings::CameraSettings;
use hyprnux_camera_stack_sensor::sim::{Scene, SimConfig, SimSensor};
use hyprnux_camera_stack_sensor::tuning::{read_layer, ColourData, Levels};
use hyprnux_camera_stack_sensor::units::{Fraction, Name, Positive};
use hyprnux_camera_stack_sensor::{drive, SensorControl};

mod common;

const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The old package's V1 matrices at 4800 and 5900 K
/// (O:presets/ov08x40-v1.yaml), CC0-1.0.
const V1_4800: [f64; 9] = [
    1.9756, -0.7782, -0.1974, -0.2314, 1.8720, -0.6408, -0.0008, -0.7784, 1.7794,
];
const V1_5900: [f64; 9] = [
    1.9718, -0.7662, -0.2056, -0.3292, 1.9092, -0.5800, -0.1102, -0.6928, 1.8030,
];

fn shipped() -> ColourData {
    let layer = read_layer(
        Path::new("ov08x40.toml"),
        include_bytes!("../../../data/sensors/ov08x40.toml"),
    );
    assert!(layer.notes.is_empty(), "{:?}", layer.notes);
    let (data, notes) = Levels {
        general: Some(&layer),
        ..Levels::default()
    }
    .colour(&Name::new("ov08x40").unwrap());
    assert!(notes.is_empty());
    assert_eq!(data.ccm().len(), 10);
    data
}

/// One frame's colour state.
struct Seen {
    ccm: [[f64; 3]; 3],
    flat: bool,
    uncalibrated: bool,
    mired: Option<f64>,
    /// Total gain × unity.
    gain: f64,
}

/// A closed loop of `frames` frames: the light steps from bright to dark
/// (the gain sweeps from 1 past the knee) while its colour steps and
/// ramps, with the shipped colour data at `s`.
fn run(s: MatrixStrength, frames: u64) -> Vec<Seen> {
    let sensor = common::sensor();
    let mode = sensor.modes()[0].clone();
    let config = SimConfig::new(&mode, 11).unwrap();
    let x = |f: f64| Positive::new(f).unwrap();
    let scene = Scene::new(x(4.0))
        .step(150, x(0.25))
        .step(300, x(1.0 / 64.0))
        .step(450, x(1.0 / 512.0))
        .step(600, x(1.0))
        .lit(common::locus(), common::mired(351.0))
        .white_step(200, common::mired(154.0))
        .unwrap()
        .white_ramp(400, 200, common::mired(300.0))
        .unwrap()
        .colourful(Fraction::new(0.3).unwrap());
    let tuning = ColourTuning::new(shipped(), s);
    let mut loops = Loops::new(
        &sensor,
        &mode,
        None,
        None,
        CameraSettings::default(),
        tuning,
    )
    .unwrap();
    let mut control = SensorControl::new(&sensor, &mode, loops.ae().initial_request());
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let unity = f64::from(sensor.analogue_gain().unity().get());
    let mut seen = Vec::new();
    while (seen.len() as u64) < frames {
        match drive(&mut sim, &mut control, &mut loops, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(view)) => {
                let analogue = f64::from(view.controls.state.analogue_gain.get()) / unity;
                let out = loops.output();
                seen.push(Seen {
                    ccm: loops.ccm(),
                    flat: loops.lsc().iter().all(|p| p == &[1.0f32; LSC_NODES]),
                    uncalibrated: out.uncalibrated,
                    mired: out.mired,
                    gain: analogue * loops.ae().digital_gain(),
                });
            }
            _ => {}
        }
    }
    seen
}

#[test]
fn matrix_0_is_the_identity_bit_for_bit_on_every_frame() {
    let seen = run(MatrixStrength::NONE, 750);
    assert_eq!(seen.len(), 750);
    let bits = |m: [[f64; 3]; 3]| m.map(|row| row.map(f64::to_bits));
    for (n, s) in seen.iter().enumerate() {
        assert_eq!(bits(s.ccm), bits(IDENTITY), "frame {n}");
        assert!(s.flat && s.uncalibrated && s.mired.is_none(), "frame {n}");
    }
    // The sweep reached both sides of the knee.
    let low = seen.iter().map(|s| s.gain).fold(f64::INFINITY, f64::min);
    let high = seen.iter().map(|s| s.gain).fold(0.0, f64::max);
    println!("gain swept {low:.2}..{high:.2}");
    assert!(low < 4.0 && high > 8.0, "{low}..{high}");
}

#[test]
fn matrix_2_gives_v1_at_the_fallback_temperature() {
    let seen = run(MatrixStrength::new(2.0).unwrap(), 750);
    let (m48, m59, m50) = (1e6 / 4800.0, 1e6 / 5900.0, 1e6 / 5000.0);
    let t = (m50 - m48) / (m59 - m48);
    let v1: [f64; 9] = std::array::from_fn(|i| V1_4800[i] + t * (V1_5900[i] - V1_4800[i]));
    let (mut under, mut over) = (0, 0);
    for s in &seen {
        let k = strength(s.gain);
        for i in 0..3 {
            for j in 0..3 {
                let identity = if i == j { 1.0 } else { 0.0 };
                let want = k * v1[3 * i + j] + (1.0 - k) * identity;
                // The loops' table follows the gain of the frame they
                // last saw, so it is compared with the fade of that gain.
                assert!(
                    (s.ccm[i][j] - want).abs() < 2e-4,
                    "gain {}: [{i}][{j}] {} vs {want}",
                    s.gain,
                    s.ccm[i][j]
                );
            }
        }
        if k == 1.0 {
            under += 1;
        } else {
            over += 1;
        }
    }
    assert!(
        under > 0 && over > 0,
        "{under} frames under the knee, {over} over"
    );
}
