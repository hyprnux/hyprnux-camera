//! The 3A and sensor keys of lots L6 and L10 (parity plan §A rows 9-11,
//! 13, 15, 16, 20, 22) on closed-loop streams of the simulated sensor:
//! several loops take the same frames, each with its own settings, so a
//! key's effect is the difference between them frame by frame.
//!
//! - `hue` turns the matrix about the grey axis: greys stay exact, every
//!   colour's angle in linear BT.709 Cb/Cr moves by the setting, its luma
//!   stays.
//! - `temperature` and `tint` scale the white-balance gains by 2^(±0.5·t)
//!   (a factor 2 in all at ±1) and keep a grey's luminance.
//! - A manual temperature without a measured locus sits on the approximate
//!   one, flagged, its R/B moving with the temperature; a measured locus
//!   wins.
//! - `digital-gain = "unity"` writes the sensor's code 1024 with the
//!   analogue gain that keeps the exposure product, on the same frame.
//! - A staged set takes over on the frame after `from`.

#![allow(clippy::unwrap_used)]

use std::path::Path;

use hyprnux_camera_stack_aaa::awb::ApproxLocus;
use hyprnux_camera_stack_aaa::colour::{hue_matrix, mul3, ColourTuning, MatrixStrength, LUMA};
use hyprnux_camera_stack_aaa::{Loops, Output};
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::settings::{
    CameraSettings, DigitalGain, Hue, Kelvin, Temperature, Tint, WhiteBalance,
};
use hyprnux_camera_stack_sensor::sim::{Scene, SimConfig, SimSensor};
use hyprnux_camera_stack_sensor::stats::FrameStats;
use hyprnux_camera_stack_sensor::tuning::{read_layer, ColourData, Levels};
use hyprnux_camera_stack_sensor::units::{Fraction, FrameIndex, GainCode, Name, Positive};
use hyprnux_camera_stack_sensor::{drive, Controller, FrameView, Request, SensorControl};

mod common;

/// The shipped per-sensor colour data: ten matrices, no locus.
fn shipped() -> ColourData {
    let layer = read_layer(
        Path::new("ov08x40.toml"),
        include_bytes!("../../../data/sensors/ov08x40.toml"),
    );
    let (data, notes) = Levels {
        general: Some(&layer),
        ..Levels::default()
    }
    .colour(&Name::new("ov08x40").unwrap());
    assert!(notes.is_empty());
    assert_eq!(data.ccm().len(), 10);
    assert!(data.locus().is_none());
    data
}

/// Several loops on the same frames; the first one drives the sensor.
struct Twins(Vec<Loops>);

impl Controller for Twins {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        let mut first = None;
        for (i, loops) in self.0.iter_mut().enumerate() {
            let request = loops.on_frame(view, stats);
            if i == 0 {
                first = request;
            }
        }
        first
    }

    fn digital_gain(&self) -> Option<GainCode> {
        self.0[0].digital_gain()
    }
}

/// One delivered frame: the controls the sensor really had, and each
/// loop's output and matrix after it.
struct Frame {
    truth: ControlState,
    seen: Vec<(Output, [[f64; 3]; 3])>,
}

/// `frames` frames of a steady scene lit at 222 mired with coloured zones,
/// one loop per `settings`; `stage` is called after each frame with its
/// index and the loops, to stage sets for the next frame.
fn run(
    colour: &dyn Fn() -> ColourTuning,
    settings: &[CameraSettings],
    frames: usize,
    mut stage: impl FnMut(u64, &mut [Loops]),
) -> Vec<Frame> {
    let sensor = common::sensor();
    let mode = sensor.modes()[0].clone();
    let x = |f: f64| Positive::new(f).unwrap();
    let scene = Scene::new(x(0.08))
        .lit(common::locus(), common::mired(222.0))
        .colourful(Fraction::new(0.3).unwrap());
    let mut config = SimConfig::new(&mode, 5).unwrap();
    config.frames = frames as u64 + 40;
    let loops: Vec<Loops> = settings
        .iter()
        .map(|s| Loops::new(&sensor, &mode, None, None, *s, colour()).unwrap())
        .collect();
    let mut twins = Twins(loops);
    let first = &twins.0[0];
    let mut control = SensorControl::with_digital_gain(
        &sensor,
        &mode,
        first.ae().initial_request(),
        first.sensor_digital_gain(),
    );
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let mut out = Vec::new();
    while out.len() < frames {
        match drive(&mut sim, &mut control, &mut twins, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(view)) => {
                let (_, truth) = sim.truth().last_frame.unwrap();
                out.push(Frame {
                    truth,
                    seen: twins.0.iter().map(|l| (*l.output(), l.ccm())).collect(),
                });
                stage(view.landing.frame.get(), &mut twins.0);
            }
            _ => {}
        }
    }
    assert_eq!(out.len(), frames, "the simulator ended early");
    out
}

/// The made-up module's calibration: a matrix and a measured locus.
fn calibrated() -> ColourTuning {
    Some(common::calibration("test", 0.3)).into()
}

/// (Y, Cb, Cr) of linear BT.709 RGB.
fn ycc(v: [f64; 3]) -> [f64; 3] {
    let y = LUMA[0] * v[0] + LUMA[1] * v[1] + LUMA[2] * v[2];
    let cb = (v[2] - y) / (2.0 * (1.0 - LUMA[2]));
    let cr = (v[0] - y) / (2.0 * (1.0 - LUMA[0]));
    [y, cb, cr]
}

fn apply(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    m.map(|row| row[0] * v[0] + row[1] * v[1] + row[2] * v[2])
}

/// `a − b` in degrees, in (−180, 180].
fn turn(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(360.0);
    if d > 180.0 {
        d - 360.0
    } else {
        d
    }
}

fn with_hue(degrees: f64) -> CameraSettings {
    CameraSettings {
        hue: Hue::new(degrees).unwrap(),
        ..CameraSettings::default()
    }
}

#[test]
fn hue_turns_the_matrix_about_the_grey_axis() {
    let hues = [30.0, -90.0, 180.0, -180.0, 5.0];
    let mut settings = vec![CameraSettings::default()];
    settings.extend(hues.iter().map(|&h| with_hue(h)));
    let frames = run(&calibrated, &settings, 120, |_, _| {});
    let colours = [
        [0.8, 0.2, 0.1],
        [0.2, 0.6, 0.3],
        [0.1, 0.3, 0.9],
        [0.7, 0.7, 0.1],
        [0.5, 0.2, 0.6],
        [1.0, 0.0, 0.0],
    ];
    let (mut grey_worst, mut angle_worst) = (0.0f64, 0.0f64);
    for f in &frames {
        let base = f.seen[0].1;
        for (i, &h) in hues.iter().enumerate() {
            let m = f.seen[i + 1].1;
            assert_eq!(m, mul3(&hue_matrix(h).unwrap(), &base), "hue {h}");
            for g in [0.02, 0.18, 0.5, 1.0] {
                for c in apply(&m, [g; 3]) {
                    grey_worst = grey_worst.max((c - g).abs());
                }
            }
            for c in colours {
                let (a, b) = (ycc(apply(&base, c)), ycc(apply(&m, c)));
                assert!((a[0] - b[0]).abs() < 1e-12, "the luma moved");
                let angle = |v: [f64; 3]| v[2].atan2(v[1]).to_degrees();
                let moved = turn(angle(b), angle(a));
                angle_worst = angle_worst.max(turn(moved, h).abs());
            }
        }
    }
    println!("hue: greys off by {grey_worst:e} at most, angles by {angle_worst:e}°");
    // Within one 8-bit code (and in fact exact), and 2°.
    assert!(
        grey_worst * 255.0 < 1.0 && grey_worst < 1e-12,
        "{grey_worst}"
    );
    assert!(angle_worst < 2.0, "{angle_worst}");
    // +30° turns red toward yellow.
    let angle = |v: [f64; 3]| {
        let y = ycc(v);
        y[2].atan2(y[1]).to_degrees()
    };
    let (red, yellow) = (angle([1.0, 0.0, 0.0]), angle([1.0, 1.0, 0.0]));
    let turned = angle(apply(&hue_matrix(30.0).unwrap(), [1.0, 0.0, 0.0]));
    assert!(turn(yellow, turned).abs() < turn(yellow, red).abs());
}

#[test]
fn temperature_and_tint_scale_the_gains_and_keep_a_grey_s_luminance() {
    let pairs = [(0.5, 0.0), (-1.0, 0.0), (1.0, 0.0), (0.0, 0.5), (1.0, -1.0)];
    let mut settings = vec![CameraSettings::default()];
    settings.extend(pairs.iter().map(|&(t, tint)| CameraSettings {
        temperature: Temperature::new(t).unwrap(),
        tint: Tint::new(tint).unwrap(),
        ..CameraSettings::default()
    }));
    let frames = run(&calibrated, &settings, 120, |_, _| {});
    for (n, f) in frames.iter().enumerate() {
        let (base, ccm) = (f.seen[0].0.wb_gains, f.seen[0].1);
        let luminance = |r: [f64; 3]| {
            let out = apply(&ccm, r);
            LUMA[0] * out[0] + LUMA[1] * out[1] + LUMA[2] * out[2]
        };
        for (i, &(t, tint)) in pairs.iter().enumerate() {
            let g = f.seen[i + 1].0.wb_gains;
            let r: [f64; 3] = std::array::from_fn(|c| g[c] / base[c]);
            assert!(((r[0] / r[2]).log2() - t).abs() < 1e-9, "frame {n}: {r:?}");
            let green = (r[1] / (r[0] * r[2]).sqrt()).log2();
            assert!((green + tint).abs() < 1e-9, "frame {n}: {r:?}");
            // A grey the gains in force make (1, 1, 1) keeps its
            // luminance through the matrix.
            assert!((luminance(r) - luminance([1.0; 3])).abs() < 1e-9);
        }
    }
    // ±1: a factor 2 in all on R/B.
    let f = &frames[100];
    let rb = |g: [f64; 3]| g[0] / g[2];
    let base = rb(f.seen[0].0.wb_gains);
    assert!((rb(f.seen[3].0.wb_gains) / base - 2.0).abs() < 1e-9);
    assert!((rb(f.seen[2].0.wb_gains) / base - 0.5).abs() < 1e-9);
}

fn manual(kelvin: u32) -> CameraSettings {
    CameraSettings {
        white_balance: WhiteBalance::Manual {
            kelvin: Kelvin::new(kelvin).unwrap(),
        },
        ..CameraSettings::default()
    }
}

#[test]
fn a_manual_temperature_without_a_measured_locus_is_approximate() {
    // The locus from the shipped matrices: R/B of the white falls as the
    // temperature rises, over the whole range.
    let approx = ApproxLocus::new(&shipped());
    assert!(approx.from_matrices());
    let rb = |k: u32| {
        let c = approx.at(1e6 / f64::from(k));
        (c[0] - c[1]) / std::f64::consts::LN_2
    };
    let mut last = f64::INFINITY;
    for k in (2800..=6500).step_by(50) {
        let now = rb(k);
        assert!(now < last, "{k} K: log2 R/B {now} after {last}");
        last = now;
    }
    println!(
        "approximate locus: log2 R/B of the white {:.3} at 2800 K, {:.3} at 6500 K",
        rb(2800),
        rb(6500)
    );

    let kelvins = [2800, 3500, 5000, 6500];
    let mut settings = vec![CameraSettings::default()];
    settings.extend(kelvins.iter().map(|&k| manual(k)));
    let colour = || ColourTuning::new(shipped(), MatrixStrength::NONE);
    let frames = run(&colour, &settings, 60, |_, _| {});
    let last = frames.last().unwrap();
    let auto = last.seen[0].0;
    assert!(!auto.approximate && auto.uncalibrated && auto.mired.is_none());
    let mut previous = 0.0;
    for (i, &k) in kelvins.iter().enumerate() {
        let out = last.seen[i + 1].0;
        assert!(out.approximate && out.uncalibrated, "{k}: {out:?}");
        assert_eq!(out.mired, Some(1e6 / f64::from(k)));
        let gains_rb = (out.wb_gains[0] / out.wb_gains[2]).log2();
        assert!(gains_rb > previous || i == 0, "{k} K: {gains_rb}");
        previous = gains_rb;
        // Placed once, from the loop's first white: every frame after
        // the same gains.
        for f in &frames[frames.len() - 20..] {
            assert_eq!(f.seen[i + 1].0.wb_gains, out.wb_gains, "{k} K");
        }
    }
    // The sensor's fallback temperature, 5000 K, keeps the camera's own
    // white: the gains of the auto loop on the frame that placed it.
    let five = frames
        .iter()
        .find(|f| f.seen[3].0.approximate)
        .map(|f| f.seen[3].0.wb_gains)
        .unwrap();
    let auto_then = frames
        .iter()
        .find(|f| f.seen[3].0.approximate)
        .map(|f| f.seen[0].0.wb_gains)
        .unwrap();
    for c in 0..3 {
        assert!(
            (five[c] / auto_then[c] - 1.0).abs() < 1e-9,
            "{five:?} {auto_then:?}"
        );
    }
}

#[test]
fn a_measured_locus_always_wins() {
    let kelvins = [2800, 5000, 6500];
    let settings: Vec<CameraSettings> = kelvins.iter().map(|&k| manual(k)).collect();
    let frames = run(&calibrated, &settings, 30, |_, _| {});
    let locus = common::locus();
    for f in &frames[5..] {
        for (i, &k) in kelvins.iter().enumerate() {
            let out = f.seen[i].0;
            let m = 1e6 / f64::from(k);
            assert!(!out.approximate && !out.uncalibrated, "{k}: {out:?}");
            assert_eq!(out.mired, Some(m));
            let w = locus.log_white(m, 0.0);
            assert_eq!(out.wb_gains, [(-w[0]).exp(), 1.0, (-w[1]).exp()], "{k}");
        }
    }
}

/// The exposure product of a frame: lines × analogue code × digital code.
fn product(c: &ControlState) -> f64 {
    f64::from(c.exposure.get()) * f64::from(c.analogue_gain.get()) * f64::from(c.digital_gain.get())
}

#[test]
fn digital_gain_unity_keeps_the_exposure_product_and_writes_the_register() {
    let unity = CameraSettings {
        digital_gain: DigitalGain::Unity,
        ..CameraSettings::default()
    };
    // Switched mid-stream: staged after frame 150 for frame 151.
    let frames = run(
        &calibrated,
        &[CameraSettings::default()],
        300,
        |k, loops| {
            if k == 150 {
                loops[0]
                    .stage_settings(unity, FrameIndex::new(151))
                    .unwrap();
            }
        },
    );
    assert!(frames[..152]
        .iter()
        .all(|f| f.truth.digital_gain.get() == 2560));
    let landed = frames
        .iter()
        .position(|f| f.truth.digital_gain.get() == 1024)
        .unwrap();
    assert!(landed <= 156, "the code landed on frame {landed}");
    assert!(frames[landed..]
        .iter()
        .all(|f| f.truth.digital_gain.get() == 1024));
    let before = &frames[landed - 1].truth;
    let after = &frames[landed].truth;
    println!(
        "digital gain unity: frame {landed}, exposure {} -> {}, analogue {} -> {}, \
         product ratio {:.5}",
        before.exposure.get(),
        after.exposure.get(),
        before.analogue_gain.get(),
        after.analogue_gain.get(),
        product(after) / product(before)
    );
    // The analogue gain took the digital gain's place on the same frame:
    // no frame of the stream's steady part moves its product by more
    // than the analogue code's step.
    let reference = product(&frames[140].truth);
    let worst = frames[100..]
        .iter()
        .map(|f| (product(&f.truth) / reference).log2().abs())
        .fold(0.0, f64::max);
    assert!(worst < 0.02, "the product moved {worst} EV");

    // From the start: the first frame's product is the default's.
    let start = |s: CameraSettings| run(&calibrated, &[s], 3, |_, _| {});
    let (default, at_unity) = (start(CameraSettings::default()), start(unity));
    assert_eq!(at_unity[0].truth.digital_gain.get(), 1024);
    let ratio = product(&at_unity[0].truth) / product(&default[0].truth);
    assert!((ratio - 1.0).abs() < 0.01, "{ratio}");
}

#[test]
fn a_staged_hue_takes_over_on_the_frame_after_from() {
    let frames = run(
        &calibrated,
        &[CameraSettings::default(), CameraSettings::default()],
        60,
        |k, loops| {
            if k == 30 {
                loops[1]
                    .stage_settings(with_hue(45.0), FrameIndex::new(31))
                    .unwrap();
            }
        },
    );
    let h = hue_matrix(45.0).unwrap();
    for (n, f) in frames.iter().enumerate() {
        let (base, staged) = (f.seen[0].1, f.seen[1].1);
        if n <= 30 {
            assert_eq!(staged, base, "frame {n}");
        } else {
            assert_eq!(staged, mul3(&h, &base), "frame {n}");
        }
    }
}
