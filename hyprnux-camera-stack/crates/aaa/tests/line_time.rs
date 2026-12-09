//! Once the frame clock has measured the line time, that
//! value, not the sensor file's, turns microseconds into lines: a manual
//! exposure, the anti-flicker steps and the long frame (the 15 fps floor).
//!
//! The simulator's true line time is 5 % under the file's (13.3 µs against
//! 14.0 µs, as a 320 MHz pixel rate would give). The referee is the
//! simulator's truth: the controls the sensor really had, times the true
//! line time. Before the clock has calibrated (8 frames) the file's value is
//! the reference. Every number comes from the truth, no wall clock.

// A test unwraps freely (clippy.toml), its helpers included.
#![allow(clippy::unwrap_used)]

mod common;

use hyprnux_camera_stack_aaa::ae::MID_GREY;
use hyprnux_camera_stack_aaa::{Flicker, LightHz, Loops};
use hyprnux_camera_stack_sensor::clock::CALIBRATION_FRAMES;
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::settings::{
    CameraSettings, EvComp, ExposureMode, ExposureUs, GainX,
};
use hyprnux_camera_stack_sensor::sim::{FlickerHz, Scene, SimConfig, SimSensor};
use hyprnux_camera_stack_sensor::units::{Fraction, FrameIndex, LineTime, Positive};
use hyprnux_camera_stack_sensor::{
    drive, Controller, FrameStats, FrameView, Request, SensorControl,
};

/// The sensor file's line time, ps.
const FILE_LINE_PS: u64 = 14_000_000;
/// The simulator's true line time, ps: 5 % under the file's.
const TRUE_LINE_PS: u64 = 13_300_000;

/// The loops, remembering each request they made and the frame it came on.
struct Spy {
    loops: Loops,
    requests: Vec<(u64, Request)>,
    /// The flicker detector's verdict after each frame.
    verdicts: Vec<(u64, Flicker)>,
    /// The first frame that carried a line time other than the file's.
    replaced_at: Option<u64>,
}

impl Controller for Spy {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        let request = self.loops.on_frame(view, stats);
        let frame = view.landing.frame.get();
        if let Some(r) = request {
            self.requests.push((frame, r));
        }
        self.verdicts.push((frame, self.loops.ae().flicker()));
        if view.line_time.ps() != FILE_LINE_PS {
            self.replaced_at.get_or_insert(frame);
        }
        request
    }
}

struct Outcome {
    /// Every request the loops made: the frame it came on, the request.
    requests: Vec<(u64, Request)>,
    /// The controls of the last frame, as the simulator had them.
    last: ControlState,
    /// The line time the frame clock ended with, ps.
    measured_ps: u64,
    recalibrated: bool,
    /// The detector's verdict after each frame, and the first frame the
    /// clock's line time was in use ([`Spy`]).
    verdicts: Vec<(u64, Flicker)>,
    replaced_at: Option<u64>,
}

fn x(f: f64) -> Positive {
    Positive::new(f).unwrap()
}

/// The AE's target, DN.
fn target() -> f64 {
    let white = f64::from(common::sensor().black_level().white_stats()[1]) / 16.0;
    MID_GREY * white
}

fn auto() -> CameraSettings {
    CameraSettings {
        ev_comp: EvComp::NEUTRAL,
        ..CameraSettings::default()
    }
}

fn manual(us: u32) -> CameraSettings {
    CameraSettings {
        exposure: ExposureMode::Manual {
            exposure_us: ExposureUs::new(us).unwrap(),
            gain: GainX::new(1.0).unwrap(),
        },
        ..auto()
    }
}

/// The loops on `scene` for `frames` frames, the sensor's true line time
/// `true_line_ps`, the sensor file's 14.0 µs.
fn run(settings: CameraSettings, scene: Scene, true_line_ps: u64, frames: u64) -> Outcome {
    let sensor = common::sensor();
    let mode = sensor.modes()[0].clone();
    assert_eq!(mode.line_time().ps(), FILE_LINE_PS);
    let calibration = common::calibration("test", 0.3);
    let loops = Loops::new(&sensor, &mode, None, None, settings, Some(calibration)).unwrap();
    let mut spy = Spy {
        loops,
        requests: Vec::new(),
        verdicts: Vec::new(),
        replaced_at: None,
    };
    let mut control = SensorControl::new(&sensor, &mode, spy.loops.ae().initial_request());
    let mut config = SimConfig::new(&mode, 7).unwrap();
    config.frames = frames;
    config.line_time_ps = true_line_ps;
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let mut last = control.wanted();
    loop {
        match drive(&mut sim, &mut control, &mut spy, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(_)) => last = sim.truth().last_frame.unwrap().1,
            _ => {}
        }
    }
    Outcome {
        requests: spy.requests,
        last,
        measured_ps: control.clock().line_time().ps(),
        recalibrated: control.clock().recalibrated(),
        verdicts: spy.verdicts,
        replaced_at: spy.replaced_at,
    }
}

/// Whether `a` and `b` are within `permille` thousandths.
fn within_permille(a: u64, b: u64, permille: u64) -> bool {
    a.abs_diff(b) * 1000 <= b * permille
}

/// (c) before the clock has calibrated the file's line time is the
/// reference: the first manual request asks 10 000 µs / 14.0 µs = 714 lines.
/// (a) after, a manual 10 000 µs lasts 10 000 µs of the true line time, 0.5 %.
#[test]
fn a_manual_exposure_is_real_microseconds_once_the_line_time_is_measured() {
    let out = run(manual(10_000), Scene::new(x(0.08)), TRUE_LINE_PS, 120);
    println!(
        "manual 10000 us: clock {} ps ({}), first request {:?}, last exposure {} lines",
        out.measured_ps,
        out.recalibrated,
        out.requests.first(),
        out.last.exposure.get()
    );
    assert!(out.recalibrated, "the clock must replace the file's value");
    assert!(
        within_permille(out.measured_ps, TRUE_LINE_PS, 2),
        "the clock measured {} ps, the truth is {TRUE_LINE_PS}",
        out.measured_ps
    );
    // (c)
    let (frame, first) = out.requests[0];
    assert!(
        frame < u64::from(CALIBRATION_FRAMES),
        "the first request came on frame {frame}, after the calibration"
    );
    assert_eq!(first.exposure, 714, "before the calibration: the file's");
    // (a)
    let true_us = f64::from(out.last.exposure.get()) * TRUE_LINE_PS as f64 / 1e6;
    assert!(
        (true_us - 10_000.0).abs() <= 50.0,
        "{} lines last {true_us:.1} us of the true line time, not 10000 us +-0.5 %",
        out.last.exposure.get()
    );
}

/// (b) The 100 Hz step the exposure sits on lasts 10 ms of the true line
/// time within one line: a scene that wants about 1000 lines at unity gain
/// is between the first and the second step, so the exposure takes the first.
#[test]
fn the_100_hz_step_lasts_ten_milliseconds_of_the_true_line_time() {
    let out = run(auto(), Scene::new(x(target() / 1000.0)), TRUE_LINE_PS, 500);
    let exposure_ns = f64::from(out.last.exposure.get()) * TRUE_LINE_PS as f64 / 1000.0;
    let line_ns = TRUE_LINE_PS as f64 / 1000.0;
    println!(
        "100 Hz step: {} lines = {exposure_ns:.0} ns (gain code {})",
        out.last.exposure.get(),
        out.last.analogue_gain.get()
    );
    assert!(out.recalibrated);
    assert!(
        (exposure_ns - 10_000_000.0).abs() <= line_ns,
        "{} lines last {exposure_ns:.0} ns of the true line time, not 10 ms within one line",
        out.last.exposure.get()
    );
}

/// The flicker detector counts rows and exposures with the line time too
/// (`FlickerDetector::set_line_time`): in a 100 Hz light, with the driver's
/// line wrong for the first frames, it says `Present(Hz100)` once the clock
/// has replaced the line, and the 100 Hz step the exposure then sits on
/// lasts 10 ms of the true line time within one line.
#[test]
fn a_100_hz_flicker_is_found_once_the_line_time_is_measured() {
    let depth = Fraction::new(0.05).unwrap();
    // About 300 lines at unity gain: below the first step, where the
    // exposure is free (and the flicker visible) until the detector speaks.
    let scene = Scene::new(x(target() / 300.0)).flicker(FlickerHz::Hz100, depth);
    let out = run(auto(), scene, TRUE_LINE_PS, 500);
    let at = out.replaced_at.expect("the clock replaced the line time");
    let mut changes = Vec::new();
    for pair in out.verdicts.windows(2) {
        if pair[0].1 != pair[1].1 {
            changes.push(pair[1]);
        }
    }
    let first_present = out
        .verdicts
        .iter()
        .find(|&&(frame, verdict)| frame >= at && verdict == Flicker::Present(LightHz::Hz100));
    let exposure_ns = f64::from(out.last.exposure.get()) * TRUE_LINE_PS as f64 / 1000.0;
    println!(
        "flicker 100 Hz: line replaced on frame {at}, first verdict {:?}, changes {changes:?}, \
         first Present(Hz100) from the replacement {first_present:?}, last verdict {:?}, \
         last exposure {} lines = {exposure_ns:.0} ns",
        out.verdicts.first(),
        out.verdicts.last(),
        out.last.exposure.get()
    );
    assert!(out.recalibrated);
    let (found, _) = *first_present.expect("never Present(Hz100) after the replacement");
    assert!(
        found - at <= 8,
        "Present(Hz100) came {} frames after the line was replaced",
        found - at
    );
    assert_eq!(
        out.verdicts.last().map(|&(_, v)| v),
        Some(Flicker::Present(LightHz::Hz100))
    );
    let line_ns = TRUE_LINE_PS as f64 / 1000.0;
    assert!(
        (exposure_ns - 10_000_000.0).abs() <= line_ns,
        "{} lines last {exposure_ns:.0} ns of the true line time, not 10 ms within one line",
        out.last.exposure.get()
    );
}

/// The long frame is the 15 fps floor of the true line time, within one
/// step of the frame length (4 lines): a scene darker than the short frame
/// reaches (about 30 000 lines at unity gain) runs on it.
#[test]
fn the_long_frame_is_fifteen_frames_a_second_of_the_true_line_time() {
    let out = run(
        auto(),
        Scene::new(x(target() / 30_000.0)),
        TRUE_LINE_PS,
        700,
    );
    let frame_ns = f64::from(out.last.frame_length.get()) * TRUE_LINE_PS as f64 / 1000.0;
    let step_ns = 4.0 * TRUE_LINE_PS as f64 / 1000.0;
    println!(
        "long frame: {} lines = {frame_ns:.0} ns",
        out.last.frame_length.get()
    );
    assert!(
        out.last.frame_length.get() > 2500,
        "the scene must run on the long frame"
    );
    assert!(
        (frame_ns - 1e9 / 15.0).abs() <= step_ns,
        "{} lines last {frame_ns:.0} ns of the true line time, not 1/15 s within one step",
        out.last.frame_length.get()
    );
}

/// With a file that is right nothing moves: no recalibration, the manual
/// exposure stays 714 lines, the ladder keeps its 4760-line long frame.
#[test]
fn a_file_that_is_right_changes_nothing() {
    let out = run(manual(10_000), Scene::new(x(0.08)), FILE_LINE_PS, 120);
    assert!(!out.recalibrated);
    assert_eq!(out.measured_ps, FILE_LINE_PS);
    assert!(out.requests.iter().all(|(_, r)| r.exposure == 714));
    assert_eq!(out.last.exposure.get(), 714);
    let dark = run(
        auto(),
        Scene::new(x(target() / 30_000.0)),
        FILE_LINE_PS,
        700,
    );
    assert_eq!(dark.last.frame_length.get(), 4760);
}

/// A line time of `ps` picoseconds.
fn line(ps: u64) -> LineTime {
    LineTime::from_ps(ps).unwrap()
}

/// The loops on the test sensor with `settings` in force.
fn new_loops(settings: CameraSettings) -> Loops {
    let sensor = common::sensor();
    let mode = sensor.modes()[0].clone();
    let calibration = common::calibration("test", 0.3);
    Loops::new(&sensor, &mode, None, None, settings, Some(calibration)).unwrap()
}

/// The manual exposure in force, µs (0 when it is not manual).
fn us(loops: &Loops) -> u32 {
    match loops.settings().exposure {
        ExposureMode::Manual { exposure_us, .. } => exposure_us.get(),
        ExposureMode::Auto | ExposureMode::Lock => 0,
    }
}

/// The manual exposure is checked again once the frame clock has
/// measured the line. 66 584 µs is the file's maximum; at 15.8 µs the 15
/// fps frame holds 4212 lines at most, so the exposure in force is cut to
/// 66 557 µs (one cut, and the second call with the same line says
/// nothing), a reload is cut the same way, and a line that still fits
/// (15.4 µs, 10 % over the file's) changes nothing.
#[test]
fn a_manual_exposure_is_cut_once_the_measured_line_shortens_the_frame() {
    let mut fits = new_loops(manual(66_584));
    assert_eq!(fits.line_time_in_use(line(15_400_000)), None);
    assert_eq!(us(&fits), 66_584);

    let mut loops = new_loops(manual(66_584));
    // Judged with the file's line before the clock measured one.
    let from = FrameIndex::ZERO;
    assert_eq!(loops.stage_settings(manual(66_584), from), Ok(None));
    let cut = loops.line_time_in_use(line(15_800_000)).unwrap();
    assert_eq!((cut.from.get(), cut.to.get()), (66_584, 66_557));
    assert_eq!(us(&loops), 66_557);
    assert_eq!(loops.line_time_in_use(line(15_800_000)), None);
    assert_eq!(us(&loops), 66_557);
    // From now on a reload is cut the same way, and what fits is not.
    let reload = loops.stage_settings(manual(66_584), from).unwrap().unwrap();
    assert_eq!((reload.from.get(), reload.to.get()), (66_584, 66_557));
    assert_eq!(loops.stage_settings(manual(66_557), from), Ok(None));
    // A value the sensor file itself refuses stays refused whole.
    assert!(loops.stage_settings(manual(66_600), from).is_err());
}

/// The settings in force need no cut (10 ms fits any line) but the
/// staged ones, judged with the file's line, ask 66 584 µs: the measured
/// line cuts the staged copy, once, and leaves the one in force alone.
#[test]
fn a_staged_exposure_is_cut_when_the_one_in_force_needs_no_cut() {
    let mut loops = new_loops(manual(10_000));
    let from = FrameIndex::ZERO;
    assert_eq!(loops.stage_settings(manual(66_584), from), Ok(None));
    let cut = loops.line_time_in_use(line(15_800_000)).unwrap();
    assert_eq!((cut.from.get(), cut.to.get()), (66_584, 66_557));
    assert_eq!(us(&loops), 10_000);
    // The staged copy itself was cut: a second look finds nothing to cut.
    assert_eq!(loops.line_time_in_use(line(15_800_000)), None);
}

/// The daemon's hook and a settings reload: the first frame that
/// carries a line time other than the file's gives it to
/// `Loops::line_time_in_use`, and `reload` is staged for the next frame, as
/// the daemon does when the settings file is read again.
struct Reloading {
    loops: Loops,
    reload: CameraSettings,
    /// The staging's answer: the exposure cut (from, to, µs), or why the
    /// reload was refused.
    staged: Option<Result<Option<(u32, u32)>, String>>,
}

impl Controller for Reloading {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        if self.staged.is_none() && view.line_time.ps() != FILE_LINE_PS {
            self.loops.line_time_in_use(view.line_time);
            let next = view.landing.frame.plus(1);
            self.staged = Some(
                self.loops
                    .stage_settings(self.reload, next)
                    .map(|cut| cut.map(|c| (c.from.get(), c.to.get())))
                    .map_err(|e| e.to_string()),
            );
        }
        self.loops.on_frame(view, stats)
    }
}

/// The clock measured 15.8 µs under a file that says 14.0 µs, the
/// settings file keeps `exposure-us = 66584` (the file's maximum) and the
/// user changes the brightness. The reload is staged, not refused whole:
/// the brightness changes and the exposure is cut to the largest that fits
/// the line the clock measured (66 557 µs at exactly 15.8 µs).
#[test]
fn a_reload_that_keeps_the_long_exposure_still_changes_the_brightness() {
    let sensor = common::sensor();
    let mode = sensor.modes()[0].clone();
    let reload = CameraSettings {
        ev_comp: EvComp::DEFAULT,
        ..manual(66_584)
    };
    assert_ne!(reload.ev_comp, manual(66_584).ev_comp);
    let mut spy = Reloading {
        loops: new_loops(manual(66_584)),
        reload,
        staged: None,
    };
    let mut control = SensorControl::new(&sensor, &mode, spy.loops.ae().initial_request());
    let mut config = SimConfig::new(&mode, 7).unwrap();
    config.frames = 120;
    config.line_time_ps = 15_800_000;
    let scene = Scene::new(x(0.08));
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    while drive(&mut sim, &mut control, &mut spy, &mut stats).unwrap() != Step::End {}
    // The clock's line is the truth within 0.2 %, not exactly 15.8 µs.
    let measured = control.clock().line_time();
    let mut expected = manual(66_584);
    let to = expected
        .clamp_exposure_at(&mode, measured)
        .unwrap()
        .to
        .get();
    assert!(to < 66_584, "the measured line cuts nothing: {to}");
    assert_eq!(spy.staged, Some(Ok(Some((66_584, to)))));
    assert_eq!(spy.loops.settings().ev_comp, EvComp::DEFAULT);
    assert_eq!(us(&spy.loops), to);
}
