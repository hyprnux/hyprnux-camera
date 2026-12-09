//! The IR exposure loop's rows (M), pass lines written in the color
//! step's notes before the code.
//!
//! A made-up IR sensor (`common::IR_SENSOR`: Y10 648 × 368, delays 2/2/1)
//! and a small renderer: each frame a whole Y10 frame, black 64, a textured
//! face of reflectance about 1 in the face area, a background of about
//! 0.5, uniform noise; the optional highlight is a 96 × 76 patch (912 of
//! the 29 808 samples, 3.06 %) at 8 × the face. The loop decides after
//! each frame; its writes land 1 + 2 frames later. Measure: q =
//! log2(face's true mean / target), from the light and the exposure and
//! gain the frame really had.

use hyprnux_camera_stack_aaa::ae::DEAD_BAND_EV;
use hyprnux_camera_stack_aaa::mono::{STEP_X, STEP_Y};
use hyprnux_camera_stack_aaa::{MonoAe, MonoStats};
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::sim::SplitMix64;
use hyprnux_camera_stack_sensor::units::Rect;
use hyprnux_camera_stack_sensor::SensorControl;

use super::{common, Line};

const W: usize = 648;
const H: usize = 368;
const FACE: [usize; 4] = [224, 104, 200, 160];
const SPOT: [usize; 2] = [96, 76];
const BLACK: f64 = 64.0;
/// Frames from a write to the frame it lands on, after the deciding frame.
const DELAY: u64 = 2;
const STEP_AT: u64 = 100;

fn texture(x: usize, y: usize) -> f64 {
    0.85 + 0.03 * ((x * 7 + y * 13) % 11) as f64
}

fn in_face(x: usize, y: usize) -> bool {
    (FACE[0]..FACE[0] + FACE[2]).contains(&x) && (FACE[1]..FACE[1] + FACE[3]).contains(&y)
}

/// The face texture's mean over the sampled pixels.
fn face_texture() -> f64 {
    let (mut sum, mut n) = (0.0, 0.0);
    for y in (0..H).step_by(STEP_Y) {
        for x in (0..W).step_by(STEP_X) {
            if in_face(x, y) {
                sum += texture(x, y);
                n += 1.0;
            }
        }
    }
    sum / n
}

/// q per frame, and the loop's start E.
fn run_mono(
    seed: u64,
    frames: u64,
    light: impl Fn(u64) -> f64,
    spot_from: Option<u64>,
) -> Vec<f64> {
    let sensor = common::ir_sensor();
    let mode = sensor.modes()[0].clone();
    let mut ae = MonoAe::new(&sensor, &mode).unwrap();
    let control = SensorControl::new(&sensor, &mode, ae.initial_request());
    let mut stats = MonoStats::new(&sensor, &mode).unwrap();
    let face = Rect::new(
        FACE[0] as u32,
        FACE[1] as u32,
        FACE[2] as u32,
        FACE[3] as u32,
    )
    .unwrap();
    let t_face = face_texture();
    let mut had = control.wanted();
    let mut commanded = had;
    let mut pending: Vec<(u64, ControlState)> = Vec::new();
    let mut frame = vec![0u16; W * H];
    let mut rng = SplitMix64::new(seed);
    let mut q = Vec::new();
    for k in 0..frames {
        pending.retain(|&(at, c)| {
            if at <= k {
                had = c;
                false
            } else {
                true
            }
        });
        let e = f64::from(had.exposure.get()) * f64::from(had.analogue_gain.get()) / 128.0;
        let level = light(k) * e;
        let spot = spot_from.is_some_and(|f| k >= f);
        for y in 0..H {
            for x in 0..W {
                let r = if in_face(x, y) {
                    texture(x, y)
                } else if spot && x < SPOT[0] && y < SPOT[1] {
                    8.0
                } else {
                    0.5 * texture(x, y)
                };
                let v = level * r;
                let noise = (rng.unit() - 0.5) * 3.46 * (4.0 + v / 3.0).sqrt();
                frame[y * W + x] = (BLACK + v + noise).round().clamp(0.0, 1023.0) as u16;
            }
        }
        stats.compute(&frame, W, Some(face)).unwrap();
        q.push((level * t_face / ae.target()).log2());
        if let Some(r) = ae.on_frame(had, commanded, &stats) {
            let c = control.clamp(r);
            pending.push((k + 1 + DELAY, c));
            commanded = c;
        }
    }
    q
}

/// The light that puts the face on its target at the start E (the short
/// frame's longest exposure, 832 lines, at unity gain).
fn start_light() -> f64 {
    let sensor = common::ir_sensor();
    let mode = sensor.modes()[0].clone();
    let ae = MonoAe::new(&sensor, &mode).unwrap();
    ae.target() / (ae.goal() * face_texture())
}

fn within(q: f64) -> bool {
    (q.exp2() - 1.0).abs() <= 0.05
}

/// From `at`: frames to 10 in a row within ±5 %, overshoot, reversals
/// (changes of direction while |q| > the dead-band).
fn measure(q: &[f64], at: usize) -> (Option<usize>, f64, u64) {
    let sign = q[at].signum();
    let overshoot = q[at..]
        .iter()
        .map(|&v| sign * (1.0 - v.exp2()))
        .fold(0.0, f64::max);
    let frames = (at..q.len() - 9)
        .find(|&i| q[i..i + 10].iter().all(|&v| within(v)))
        .map(|i| i - at);
    let (mut reversals, mut direction) = (0, 0.0);
    for i in at..q.len() - 1 {
        let d = q[i + 1] - q[i];
        if d.abs() > 1e-9 {
            if direction != 0.0 && d.signum() != direction && q[i].abs() > DEAD_BAND_EV {
                reversals += 1;
            }
            direction = d.signum();
        }
    }
    (frames, overshoot, reversals)
}

pub fn rows() -> Vec<Line> {
    let l0 = start_light();
    let mut lines = Vec::new();
    for (name, factor) in [("×4 up", 4.0), ("×4 down", 0.25)] {
        let (mut parts, mut ok) = (Vec::new(), true);
        for seed in [1, 2, 3] {
            let q = run_mono(
                seed,
                300,
                |k| if k < STEP_AT { l0 } else { l0 * factor },
                None,
            );
            let (frames, overshoot, reversals) = measure(&q, STEP_AT as usize);
            ok &= frames.is_some_and(|f| f <= 10) && overshoot <= 0.05 && reversals == 0;
            parts.push(format!(
                "seed {seed}: within ±5 % after {} frames (the doc's stage-5 item asks ≤ 6 on \
                 the HM1092); overshoot {:.2} %; {reversals} reversals",
                frames.map_or("never".to_string(), |f| f.to_string()),
                100.0 * overshoot
            ));
        }
        lines.push(Line {
            scenario: format!(
                "M mono AE, IR light step {name} at frame {STEP_AT}, face area metering, delays \
                 2/2/1"
            ),
            pass: "face within ±5 % in ≤ 10 frames; overshoot ≤ 5 %; 0 reversals",
            measured: parts.join("; "),
            verdict: Some(ok),
        });
    }
    let (mut parts, mut ok) = (Vec::new(), true);
    for seed in [1, 2, 3] {
        let q = run_mono(seed, 400, |_| l0, Some(STEP_AT));
        let darkest = q[STEP_AT as usize..]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let before = q[STEP_AT as usize - 1];
        let last = q[q.len() - 1];
        ok &= darkest >= -1.0 && within(before);
        parts.push(format!(
            "seed {seed}: face {before:+.3} EV before the highlight, darkest {darkest:+.3} EV, \
             settled at {last:+.3} EV"
        ));
    }
    lines.push(Line {
        scenario: format!(
            "M mono AE, a highlight of 3 % of the samples at ×8 the face appears at frame \
             {STEP_AT}"
        ),
        pass: "the face never darker than its target − 1 EV (p99.5 protection bounded)",
        measured: parts.join("; "),
        verdict: Some(ok),
    });
    lines
}
