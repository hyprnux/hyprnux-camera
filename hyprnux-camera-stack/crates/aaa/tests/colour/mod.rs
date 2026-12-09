//! The white-balance, colour-table, control and tuning rows (design §4,
//! plan parts 3-4, Stage 4's YAML row), with the pass lines written in the
//! color step's notes before the code.
//!
//! - A frame's white-balance gains, matrix and shading are the ones the
//!   loops gave after the frame before; the truth is the simulated grey's
//!   R/G and B/G on the frame.
//! - A change the daemon makes during a stream is made right after a frame
//!   is delivered and staged for the next start of frame: after frame 200,
//!   from frame 201, so frame 201's decisions are the first with it and
//!   frame 202 the first processed with it.

use std::ops::RangeInclusive;
use std::path::Path;

use hyprnux_camera_stack_aaa::Loops;
use hyprnux_camera_stack_sensor::calib::Calibration;
use hyprnux_camera_stack_sensor::config::{self as settings_file, Key, Source};
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::settings::{
    CameraSettings, EvComp, ExposureMode, ExposureUs, FlickerMode, GainX, Kelvin, Treatment,
    WhiteBalance,
};
use hyprnux_camera_stack_sensor::sim::{Scene, SimConfig, SimCounters, SimSensor};
use hyprnux_camera_stack_sensor::units::{Fraction, FrameIndex};
use hyprnux_camera_stack_sensor::{drive, DataError, SensorControl, SensorDescription};

use super::{common, config, sensor, stress, x, Line};

/// The code defaults at 0 EV: the loops' targets here are mid-grey (the
/// shipped look's +0.75 EV is the daemon's).
fn plain() -> CameraSettings {
    CameraSettings {
        ev_comp: EvComp::NEUTRAL,
        ..CameraSettings::default()
    }
}

pub const M2850: f64 = 1e6 / 2850.0;
pub const M4000: f64 = 1e6 / 4000.0;
pub const M6500: f64 = 1e6 / 6500.0;
/// Between two 5-mired candidates (270.3 mired): no bin to snap to.
const M3700: f64 = 1e6 / 3700.0;
const CALIB: &str = "ov08x40.test.calib.yaml";
const EDIT_AFTER: u64 = 200;
const IDENTITY: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A lit, colourful scene: the made-up module's white at `mired`, 30 % of
/// the zones coloured.
fn lit(level: f64, mired: f64) -> Scene {
    Scene::new(x(level))
        .lit(common::locus(), common::mired(mired))
        .colourful(Fraction::new(0.3).unwrap())
}

fn calibration() -> Option<Calibration> {
    Some(common::calibration("test", 0.3))
}

/// A change the daemon makes during a stream.
enum Edit {
    Settings(CameraSettings),
    SettingsFile(String),
    CalibrationFile(String),
}

/// One delivered frame.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Shot {
    k: u64,
    light: f64,
    truth: ControlState,
    digital: f64,
    /// The grey's R, Gr, Gb, B relative to green on the frame.
    white: [f64; 4],
    /// What the frame is processed with (given after the frame before).
    gains: [f64; 3],
    mired: Option<f64>,
    uncalibrated: bool,
    ccm: [[f64; 3]; 3],
    /// The R shading gain at the top-left node.
    corner: f32,
    /// The settings of this frame's decisions.
    settings: CameraSettings,
    /// Control calls issued so far.
    calls: u64,
}

impl Shot {
    /// L: the light × the exposure and gain the sensor had × the digital
    /// gain.
    fn output(&self) -> f64 {
        let e = f64::from(self.truth.exposure.get()) * f64::from(self.truth.analogue_gain.get());
        self.light * e / 128.0 * self.digital
    }

    /// The worse of the R and B gains' error against the truth.
    fn wb_error(&self) -> f64 {
        let r = (self.gains[0] * self.white[0] - 1.0).abs();
        r.max((self.gains[2] * self.white[3] - 1.0).abs())
    }
}

struct LoopsRun {
    shots: Vec<Shot>,
    truth: SimCounters,
    /// Each edit's fate, in order.
    fates: Vec<Result<(), String>>,
}

/// The loops alone drive the simulated sensor; `edits` are made right after
/// the frame of their true index is delivered.
fn run_loops(
    sensor: &SensorDescription,
    config: SimConfig,
    scene: Scene,
    settings: CameraSettings,
    calibration: Option<Calibration>,
    edits: Vec<(u64, Edit)>,
) -> LoopsRun {
    let mode = sensor.modes()[0].clone();
    let mut loops = Loops::new(sensor, &mode, None, None, settings, calibration).unwrap();
    let mut control = SensorControl::new(sensor, &mode, loops.ae().initial_request());
    let light = scene.clone();
    let mut sim = SimSensor::new(sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let mut pending = edits.into_iter().peekable();
    let (mut shots, mut fates) = (Vec::new(), Vec::new());
    let mut given = (*loops.output(), loops.ccm(), loops.lsc()[0][0]);
    loop {
        match drive(&mut sim, &mut control, &mut loops, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(view)) => {
                let (k, truth) = sim.truth().last_frame.unwrap();
                let (out, ccm, corner) = given;
                shots.push(Shot {
                    k,
                    light: light.level_at(k),
                    truth,
                    digital: loops.ae().digital_gain(),
                    white: light.white_at(k),
                    gains: out.wb_gains,
                    mired: out.mired,
                    uncalibrated: out.uncalibrated,
                    ccm,
                    corner,
                    settings: *loops.settings(),
                    calls: sim.truth().counters.calls,
                });
                given = (*loops.output(), loops.ccm(), loops.lsc()[0][0]);
                let from = FrameIndex::new(view.landing.frame.get() + 1);
                while let Some((_, edit)) = pending.next_if(|(after, _)| *after == k) {
                    fates.push(apply(&mut loops, edit, from));
                }
            }
            _ => {}
        }
    }
    LoopsRun {
        shots,
        truth: sim.truth().counters,
        fates,
    }
}

fn apply(loops: &mut Loops, edit: Edit, from: FrameIndex) -> Result<(), String> {
    match edit {
        Edit::Settings(s) => loops
            .stage_settings(s, from)
            .map(|_| ())
            .map_err(|e| e.to_string()),
        Edit::SettingsFile(text) => {
            // A file that is not TOML stages nothing: the last good stays.
            let layer = read_settings(&text);
            if let Some(note) = layer.notes.iter().find(|note| note.is_whole_file()) {
                return Err(note.to_string());
            }
            let s = settings_file::merge(&[layer]).settings;
            loops
                .stage_settings(s, from)
                .map(|_| ())
                .map_err(|e| e.to_string())
        }
        Edit::CalibrationFile(text) => {
            let c = Calibration::from_yaml(Path::new(CALIB), text.as_bytes())
                .map_err(|e| e.to_string())?;
            loops
                .stage_calibration(Some(c), from)
                .map_err(|e| e.to_string())
        }
    }
}

/// Changes of direction of the white point over `shots`.
fn wb_reversals(shots: &[Shot]) -> u64 {
    let (mut n, mut direction) = (0, 0.0);
    for w in shots.windows(2) {
        let (Some(a), Some(b)) = (w[0].mired, w[1].mired) else {
            continue;
        };
        let d = b - a;
        if d.abs() > 1e-9 {
            if direction != 0.0 && d.signum() != direction {
                n += 1;
            }
            direction = d.signum();
        }
    }
    n
}

/// Frames from `at` until every later frame is within 2 % of the truth.
fn wb_settled(shots: &[Shot], at: u64) -> Option<u64> {
    let after: Vec<&Shot> = shots.iter().filter(|s| s.k >= at).collect();
    match after.iter().rposition(|s| s.wb_error() > 0.02) {
        None => Some(0),
        Some(i) if i + 1 < after.len() => Some(after[i + 1].k - at),
        Some(_) => None,
    }
}

/// The first frame from which 10 in a row are within 2 % of the truth.
fn wb_converged(shots: &[Shot]) -> Option<u64> {
    shots
        .windows(10)
        .find(|w| w.iter().all(|s| s.wb_error() <= 0.02))
        .map(|w| w[0].k)
}

/// Frames whose gains differ from the frame before's, among `shots`.
fn gain_changes(shots: &[Shot]) -> usize {
    shots
        .windows(2)
        .filter(|w| w[0].gains != w[1].gains)
        .count()
}

fn shot(run: &LoopsRun, k: u64) -> &Shot {
    run.shots.iter().find(|s| s.k == k).unwrap()
}

/// The first frame whose decisions used `settings`.
fn took(run: &LoopsRun, settings: CameraSettings) -> Option<u64> {
    run.shots
        .iter()
        .find(|s| s.settings == settings)
        .map(|s| s.k)
}

fn never(f: Option<u64>) -> String {
    f.map_or("never".to_string(), |k| k.to_string())
}

pub fn wb_steps() -> Line {
    let sensor = sensor();
    let (mut parts, mut ok) = (Vec::new(), true);
    for (name, a, b) in [("2850→6500", M2850, M6500), ("6500→2850", M6500, M2850)] {
        for seed in [1, 2, 3] {
            let scene = lit(0.08, a).white_step(100, common::mired(b)).unwrap();
            let run = run_loops(
                &sensor,
                config(seed, 400),
                scene,
                plain(),
                calibration(),
                Vec::new(),
            );
            let before = shot(&run, 99).wb_error();
            let after: Vec<Shot> = run.shots.iter().filter(|s| s.k >= 100).copied().collect();
            let settled = wb_settled(&run.shots, 100);
            let reversals = wb_reversals(&after);
            ok &= settled.is_some_and(|f| f <= 30) && reversals == 0 && before <= 0.02;
            parts.push(format!(
                "{name} seed {seed}: within 2 % from {} frames on, {reversals} reversals \
                 (error before the step {:.2} %)",
                never(settled),
                100.0 * before
            ));
        }
    }
    Line {
        scenario: "W1 illuminant step 2850 K ↔ 6500 K at frame 100, light constant".into(),
        pass: "both gains within 2 % of the truth in ≤ 30 frames (23 computed from α 0.15); \
               0 reversals of the white point",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

pub fn wb_static() -> Line {
    let sensor = sensor();
    let (mut parts, mut ok) = (Vec::new(), true);
    for (kelvin, mired, seed) in [
        (4000, M4000, 1),
        (4000, M4000, 2),
        (4000, M4000, 3),
        (3700, M3700, 1),
        (3700, M3700, 2),
        (3700, M3700, 3),
    ] {
        let run = run_loops(
            &sensor,
            config(seed, 700),
            lit(0.08, mired),
            plain(),
            calibration(),
            Vec::new(),
        );
        let Some(c) = wb_converged(&run.shots) else {
            ok = false;
            parts.push(format!("{kelvin} K seed {seed}: never converged"));
            continue;
        };
        let window: Vec<Shot> = run
            .shots
            .iter()
            .filter(|s| (c..=c + 300).contains(&s.k))
            .copied()
            .collect();
        let changes = gain_changes(&window);
        ok &= changes == 0 && window.len() == 301;
        let worst = window.iter().map(Shot::wb_error).fold(0.0, f64::max);
        parts.push(format!(
            "{kelvin} K seed {seed}: converged at frame {c}, {changes} gain changes in frames \
             {c}..={} (worst error {:.2} %)",
            c + 300,
            100.0 * worst
        ));
    }
    Line {
        scenario: "W2 static scene at 4000 K (and 3700 K, between candidates, added)".into(),
        pass: "0 gain changes over 300 frames after convergence",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

pub fn wb_ramps() -> Line {
    let sensor = sensor();
    let (mut parts, mut ok) = (Vec::new(), true);
    for seed in [1, 2, 3] {
        let scene = lit(0.08, M2850)
            .white_ramp(100, 300, common::mired(M6500))
            .unwrap()
            .white_ramp(500, 300, common::mired(M2850))
            .unwrap();
        let run = run_loops(
            &sensor,
            config(seed, 900),
            scene,
            plain(),
            calibration(),
            Vec::new(),
        );
        for (lo, hi) in [(100, 500), (500, 900)] {
            let seg: Vec<Shot> = run
                .shots
                .iter()
                .filter(|s| (lo..hi).contains(&s.k))
                .copied()
                .collect();
            let reversals = wb_reversals(&seg);
            let worst = seg
                .iter()
                .filter(|s| s.k >= lo + 30)
                .map(Shot::wb_error)
                .fold(0.0, f64::max);
            ok &= reversals == 0 && worst <= 0.02;
            parts.push(format!(
                "seed {seed} ramp at {lo}: {reversals} reversals, worst error from frame {} \
                 {:.2} %",
                lo + 30,
                100.0 * worst
            ));
        }
    }
    Line {
        scenario: "W3 slow ramp 2850 K → 6500 K over 300 frames (linear in mired), held 100, \
                   back over 300"
            .into(),
        pass: "0 reversals of the white point; every frame within 2 % of the truth from 30 \
               frames after each ramp's start",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

pub fn wb_ae_stress() -> Line {
    let sensor = sensor();
    let (mut parts, mut ok) = (Vec::new(), true);
    for (kelvin, mired, seed) in [
        (4000, M4000, 1),
        (4000, M4000, 2),
        (4000, M4000, 3),
        (3700, M3700, 1),
        (3700, M3700, 2),
        (3700, M3700, 3),
    ] {
        let scene = stress()
            .lit(common::locus(), common::mired(mired))
            .colourful(Fraction::new(0.3).unwrap());
        let run = run_loops(
            &sensor,
            config(seed, 3000),
            scene,
            plain(),
            calibration(),
            Vec::new(),
        );
        let Some(c) = wb_converged(&run.shots) else {
            ok = false;
            parts.push(format!("{kelvin} K seed {seed}: never converged"));
            continue;
        };
        let after: Vec<Shot> = run.shots.iter().filter(|s| s.k >= c).copied().collect();
        let changes = gain_changes(&after);
        let worst = after.iter().map(Shot::wb_error).fold(0.0, f64::max);
        ok &= changes == 0;
        parts.push(format!(
            "{kelvin} K seed {seed}: converged at frame {c}, {changes} gain changes over the {} \
             frames after (worst error {:.2} %)",
            after.len(),
            100.0 * worst
        ));
    }
    Line {
        scenario: "W4 AE stress (×2, ×4, ×16 light steps both ways every 60 frames, 3000 \
                   frames) at a fixed 4000 K (and 3700 K, between candidates, added)"
            .into(),
        pass: "0 gain changes after convergence (no hue pumping)",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

pub fn wb_uncalibrated() -> Line {
    let run = run_loops(
        &sensor(),
        config(1, 300),
        Scene::new(x(0.08)),
        plain(),
        None,
        Vec::new(),
    );
    let last = run.shots.last().unwrap();
    let r = (last.gains[0] / 1.6738 - 1.0).abs();
    let b = (last.gains[2] / 1.7645 - 1.0).abs();
    let identity = run.shots.iter().all(|s| s.ccm == IDENTITY);
    let flat = run.shots.iter().all(|s| s.corner == 1.0);
    let flagged = run
        .shots
        .iter()
        .all(|s| s.uncalibrated && s.mired.is_none());
    Line {
        scenario: "W5 no calibration file, default simulator scene".into(),
        pass: "shades-of-grey gains within 1 % of R 1.6738, B 1.7645; CCM identity; LSC flat; \
               `uncalibrated` flagged",
        measured: format!(
            "R {:.4} ({:.3} %), B {:.4} ({:.3} %) on frame {}; CCM identity on every frame: \
             {identity}; LSC flat: {flat}; flagged: {flagged}",
            last.gains[0],
            100.0 * r,
            last.gains[2],
            100.0 * b,
            last.k
        ),
        verdict: Some(r <= 0.01 && b <= 0.01 && identity && flat && flagged),
    }
}

/// One control set after frame 200: the run and when it took.
fn control_run(
    scene: Scene,
    frames: u64,
    start: CameraSettings,
    set: CameraSettings,
) -> (LoopsRun, Option<u64>) {
    let run = run_loops(
        &sensor(),
        config(1, frames),
        scene,
        start,
        calibration(),
        vec![(EDIT_AFTER, Edit::Settings(set))],
    );
    let at = took(&run, set);
    (run, at)
}

/// `round(n·period)` for some n ≥ 1.
fn on_step(exposure: u32, period: f64) -> bool {
    let n = (f64::from(exposure) / period).round();
    n >= 1.0 && (n * period).round() as u32 == exposure
}

pub fn controls() -> Vec<Line> {
    let base = plain();
    let mut lines = Vec::new();
    let mut line = |scenario: &str, pass: &'static str, measured: String, ok: bool| {
        lines.push(Line {
            scenario: format!("C1 {scenario}, set after frame {EDIT_AFTER}"),
            pass,
            measured,
            verdict: Some(ok),
        });
    };

    // EV +1.
    let set = CameraSettings {
        ev_comp: EvComp::new(1.0).unwrap(),
        ..base
    };
    let (run, at) = control_run(lit(0.08, M4000), 400, base, set);
    let mut l0: Vec<f64> = run
        .shots
        .iter()
        .filter(|s| (180..=200).contains(&s.k))
        .map(Shot::output)
        .collect();
    l0.sort_by(f64::total_cmp);
    let l0 = l0[l0.len() / 2];
    let from: Vec<&Shot> = run.shots.iter().filter(|s| s.k >= 201).collect();
    let reached = from
        .windows(10)
        .find(|w| {
            w.iter()
                .all(|s| (s.output() / (2.0 * l0) - 1.0).abs() <= 0.05)
        })
        .map(|w| w[0].k - 201);
    line(
        "EV +1",
        "applied from the frame after the next SOF; output ×2 within ±5 % in ≤ 10 frames",
        format!(
            "first used by frame {}'s decisions; ×2 within ±5 % (10 frames in a row) {} frames \
             after frame 201",
            never(at),
            never(reached)
        ),
        at == Some(201) && reached.is_some_and(|f| f <= 10),
    );

    // Exposure lock under a ×4 light step at 250.
    let set = CameraSettings {
        exposure: ExposureMode::Lock,
        ..base
    };
    let (run, at) = control_run(lit(0.08, M4000).step(250, x(4.0)), 400, base, set);
    let writes = run.shots.last().unwrap().calls - shot(&run, 201).calls;
    line(
        "exposure lock, ×4 light step at frame 250",
        "applied from the frame after the next SOF; 0 control writes under the step",
        format!(
            "first used by frame {}'s decisions; {writes} writes from frame 201 to {}",
            never(at),
            run.shots.last().unwrap().k
        ),
        at == Some(201) && writes == 0,
    );

    // Manual exposure 20 ms and gain 2×: 1429 lines (20 000 / 14 µs), code 256.
    let set = CameraSettings {
        exposure: ExposureMode::Manual {
            exposure_us: ExposureUs::new(20_000).unwrap(),
            gain: GainX::new(2.0).unwrap(),
        },
        ..base
    };
    let (run, at) = control_run(lit(0.08, M4000), 400, base, set);
    let has = |s: &Shot| {
        s.truth.exposure.get() == 1429 && s.truth.analogue_gain.get() == 256 && s.digital == 1.0
    };
    let since = run
        .shots
        .iter()
        .rposition(|s| !has(s))
        .map_or(Some(0), |i| run.shots.get(i + 1).map(|s| s.k));
    line(
        "manual exposure 20 ms and gain 2×",
        "applied from the frame after the next SOF; the sensor really has them (1429 lines, \
         code 256, digital 1)",
        format!(
            "first used by frame {}'s decisions; the sensor has 1429 lines, code 256, digital 1 \
             from frame {} to the end",
            never(at),
            never(since)
        ),
        at == Some(201) && since.is_some_and(|k| k < 300),
    );

    // White-balance lock under a 2850 K → 6500 K step at 250.
    let set = CameraSettings {
        white_balance: WhiteBalance::Lock,
        ..base
    };
    let scene = lit(0.08, M2850)
        .white_step(250, common::mired(M6500))
        .unwrap();
    let (run, at) = control_run(scene, 400, base, set);
    let after: Vec<Shot> = run.shots.iter().filter(|s| s.k >= 202).copied().collect();
    let changes = gain_changes(&after);
    line(
        "white-balance lock, 2850 K → 6500 K step at frame 250",
        "applied from the frame after the next SOF; 0 gain changes under the step",
        format!(
            "first used by frame {}'s decisions; {changes} gain changes from frame 202 to the \
             end",
            never(at)
        ),
        at == Some(201) && changes == 0,
    );

    // Manual 5000 K (200 mired), scene at 4000 K.
    let set = CameraSettings {
        white_balance: WhiteBalance::Manual {
            kelvin: Kelvin::new(5000).unwrap(),
        },
        ..base
    };
    let (run, at) = control_run(lit(0.08, M4000), 300, base, set);
    let w = common::locus().log_white(200.0, 0.0);
    let want = [(-w[0]).exp(), 1.0, (-w[1]).exp()];
    let first = shot(&run, 202);
    let gap = (0..3)
        .map(|i| (first.gains[i] - want[i]).abs())
        .fold(0.0, f64::max);
    let before = shot(&run, 201);
    line(
        "manual white balance 5000 K",
        "applied from the frame after the next SOF; gains = locus(200 mired) on the first \
         applied frame",
        format!(
            "first used by frame {}'s decisions; frame 202 gains R {:.5} B {:.5} at {:?} mired \
             (locus: R {:.5} B {:.5}, largest gap {gap:.1e}); frame 201 still R {:.5} B {:.5}",
            never(at),
            first.gains[0],
            first.gains[2],
            first.mired,
            want[0],
            want[2],
            before.gains[0],
            before.gains[2]
        ),
        at == Some(201) && gap < 1e-12 && first.mired == Some(200.0),
    );

    // Flicker modes; light so the free exposure is about 1000 lines.
    let line_ns = 14_000.0;
    let p100 = 1e9 / (100.0 * line_ns);
    let p120 = 1e9 / (120.0 * line_ns);
    for (name, mode) in [
        ("50hz", FlickerMode::Hz50),
        ("60hz", FlickerMode::Hz60),
        ("off", FlickerMode::Off),
    ] {
        let set = CameraSettings {
            flicker: mode,
            ..base
        };
        let (run, at) = control_run(lit(0.1714, M4000), 400, base, set);
        let mut seen: Vec<u32> = run
            .shots
            .iter()
            .filter(|s| s.k >= 260)
            .map(|s| s.truth.exposure.get())
            .collect();
        seen.sort_unstable();
        seen.dedup();
        let ok = match mode {
            FlickerMode::Hz50 => seen.iter().all(|&e| on_step(e, p100)),
            FlickerMode::Hz60 => seen.iter().all(|&e| on_step(e, p120)),
            _ => seen.iter().all(|&e| !on_step(e, p100) && !on_step(e, p120)),
        };
        line(
            &format!("flicker {name}, light for a free exposure of about 1000 lines"),
            "applied from the frame after the next SOF; exposure on 714.29-line steps (50 Hz), \
             595.24-line steps (60 Hz), free (off)",
            format!(
                "first used by frame {}'s decisions; exposures from frame 260: {seen:?}",
                never(at)
            ),
            at == Some(201) && ok,
        );
    }

    // Slow in the dark: on from the start (4760-line frames), off after 200.
    let set = CameraSettings {
        slow_in_dark: false,
        ..base
    };
    let (run, at) = control_run(lit(0.002, M4000), 400, base, set);
    let slow = run
        .shots
        .iter()
        .filter(|s| (100..=200).contains(&s.k))
        .filter(|s| s.truth.frame_length.get() == 4760)
        .count();
    let long_after = run
        .shots
        .iter()
        .filter(|s| s.k >= 206 && s.truth.frame_length.get() > 2500)
        .count();
    let off_run = run_loops(
        &sensor(),
        config(1, 400),
        lit(0.002, M4000),
        set,
        calibration(),
        Vec::new(),
    );
    let long_off = off_run
        .shots
        .iter()
        .filter(|s| s.truth.frame_length.get() > 2500)
        .count();
    line(
        "slow in the dark on → off, light 0.002 (5.3 EV under the start)",
        "applied from the frame after the next SOF; on: 4760-line frames in the dark; off: 0 \
         frames longer than 2500 lines",
        format!(
            "first used by frame {}'s decisions; on: {slow} of 101 frames 100..=200 at 4760 \
             lines; off: {long_after} frames longer than 2500 from frame 206, {long_off} over a \
             whole stream started with it off",
            never(at)
        ),
        at == Some(201) && slow == 101 && long_after == 0 && long_off == 0,
    );

    // The processing keys passed through (the GPU path reads them at the
    // stream's start).
    let set = CameraSettings {
        treatment: Treatment::Light,
        temporal: false,
        ..base
    };
    let (run, at) = control_run(lit(0.08, M4000), 300, base, set);
    let old = run
        .shots
        .iter()
        .filter(|s| s.k <= 200)
        .all(|s| s.settings.treatment == Treatment::Balanced && s.settings.temporal);
    let new = run
        .shots
        .iter()
        .filter(|s| s.k >= 201)
        .all(|s| s.settings.treatment == Treatment::Light && !s.settings.temporal);
    line(
        "treatment balanced → light, temporal on → off",
        "applied from the frame after the next SOF; passed through",
        format!(
            "first used by frame {}'s decisions; balanced and on for every frame to 200: {old}; \
             light and off for every frame from 201: {new}",
            never(at)
        ),
        at == Some(201) && old && new,
    );

    // Values outside the sensor file.
    let manual = |us: u32, gain: f64| CameraSettings {
        exposure: ExposureMode::Manual {
            exposure_us: ExposureUs::new(us).unwrap(),
            gain: GainX::new(gain).unwrap(),
        },
        ..base
    };
    let run = run_loops(
        &sensor(),
        config(1, 300),
        lit(0.08, M4000),
        base,
        calibration(),
        vec![
            (EDIT_AFTER, Edit::Settings(manual(66_600, 1.0))),
            (EDIT_AFTER, Edit::Settings(manual(20_000, 16.0))),
        ],
    );
    let unchanged = run.shots.iter().all(|s| s.settings == base);
    let refused = run.fates.iter().all(Result::is_err);
    line(
        "manual 66.6 ms (4757 lines), then gain 16× (code 2048)",
        "a value outside the sensor file refused whole",
        format!(
            "{}; settings unchanged on every frame: {unchanged}",
            run.fates
                .iter()
                .map(|f| match f {
                    Ok(()) => "accepted".to_string(),
                    Err(e) => format!("refused: {e}"),
                })
                .collect::<Vec<_>>()
                .join("; ")
        ),
        refused && unchanged && run.fates.len() == 2,
    );
    lines
}

/// `text` with line `n` (1-based) replaced by `with`, appended when `n` is
/// past the end, removed when `with` is `None`.
fn mutate(text: &str, n: usize, with: Option<&str>) -> String {
    let mut lines: Vec<&str> = text.lines().collect();
    match with {
        Some(w) if n <= lines.len() => lines[n - 1] = w,
        Some(w) => lines.push(w),
        None => {
            lines.remove(n - 1);
        }
    }
    lines.join("\n") + "\n"
}

/// An invalid edit of a file, and where its refusal must point.
struct Mutation {
    what: &'static str,
    line: usize,
    with: Option<String>,
    lines: RangeInclusive<usize>,
    path: &'static str,
}

fn m(
    what: &'static str,
    line: usize,
    with: Option<String>,
    lines: RangeInclusive<usize>,
    path: &'static str,
) -> Mutation {
    Mutation {
        what,
        line,
        with,
        lines,
        path,
    }
}

/// Each mutation refused with its path and a line inside the field.
fn refusals(
    file: &str,
    text: &str,
    cases: &[Mutation],
    parse: impl Fn(&str) -> Result<(), DataError>,
) -> (bool, String) {
    let (mut ok, mut parts) = (parse(text).is_ok(), Vec::new());
    parts.push(format!("the valid {file} read: {ok}"));
    for c in cases {
        let bad = mutate(text, c.line, c.with.as_deref());
        match parse(&bad) {
            Ok(()) => {
                ok = false;
                parts.push(format!("{}: ACCEPTED", c.what));
            }
            Err(e) => {
                let line = e.line();
                let msg = e.to_string();
                let right = line.is_some_and(|l| c.lines.contains(&l)) && msg.contains(c.path);
                ok &= right;
                parts.push(format!(
                    "{}: line {} (want {}..={}), «{msg}»{}",
                    c.what,
                    line.map_or("none".to_string(), |l| l.to_string()),
                    c.lines.start(),
                    c.lines.end(),
                    if right { "" } else { " WRONG" }
                ));
            }
        }
    }
    (ok, parts.join("; "))
}

const SETTINGS: &str = "brightness = 0.5\nexposure = \"auto\"\nwhite-balance = \"manual\"\n\
                        kelvin = 5000\nflicker = \"50\"\ntreatment = \"light\"\n\
                        slow-in-dark = false\n";

/// A person's settings file (`config.toml`), read as the daemon reads one.
fn read_settings(text: &str) -> settings_file::Layer {
    settings_file::read_layer(Source::User, Path::new("config.toml"), text.as_bytes())
}

/// Each mistake ignored with one warning on its line naming its key, the
/// other keys held; or, for a file that is not TOML, the whole file.
fn settings_notes(text: &str, cases: &[Mutation]) -> (bool, String) {
    let good = read_settings(text);
    let (mut ok, mut parts) = (good.notes.is_empty(), Vec::new());
    parts.push(format!("the valid settings file read with no note: {ok}"));
    for c in cases {
        let layer = read_settings(&mutate(text, c.line, c.with.as_deref()));
        let warnings: Vec<_> = layer.warnings().collect();
        let held = if layer.ignored_whole() {
            layer.is_empty()
        } else {
            Key::ALL
                .into_iter()
                .filter(|key| key.name() != c.path)
                .all(|key| layer.get(key) == good.get(key))
        };
        let right = match warnings.as_slice() {
            [note] => c.lines.contains(&note.line()) && note.to_string().contains(c.path) && held,
            _ => false,
        };
        ok &= right;
        parts.push(format!(
            "{}: {} (want line {}..={}){}",
            c.what,
            warnings
                .iter()
                .map(|note| format!("«{note}»"))
                .collect::<Vec<_>>()
                .join(", "),
            c.lines.start(),
            c.lines.end(),
            if right { "" } else { " WRONG" }
        ));
    }
    (ok, parts.join("; "))
}

pub fn tuning() -> Vec<Line> {
    let mut lines = Vec::new();
    let text = common::calibration_yaml("test", 0.3);
    let line_of = |n: usize| text.lines().nth(n - 1).unwrap().to_string();
    let r15 = line_of(15).replacen("[1.9000,", "[0.5000,", 1);
    let gr16 = {
        let l = line_of(16);
        let cut = l.rfind(", ").unwrap();
        format!("{}]", &l[..cut])
    };
    let s = |v: &str| Some(v.to_string());
    let calib_cases = [
        m(
            "schema 2",
            1,
            s("schema: hyprnux-camera-calib/2"),
            1..=1,
            "schema",
        ),
        m(
            "module renamed (file name)",
            2,
            s("calibration: {sensor: ov08x40, module: other}"),
            2..=2,
            "calibration",
        ),
        m(
            "provenance empty",
            3,
            s("provenance: ''"),
            3..=3,
            "provenance",
        ),
        m(
            "locus mired 99",
            5,
            s("  - {mired: 99, r: 0.48, b: 0.72}"),
            5..=5,
            "locus[0].mired",
        ),
        m(
            "locus R/G 0",
            6,
            s("  - {mired: 222, r: 0, b: 0.57}"),
            6..=6,
            "locus[1].r",
        ),
        m(
            "locus not ascending",
            7,
            s("  - {mired: 200, r: 0.78, b: 0.38}"),
            4..=7,
            "locus",
        ),
        m(
            "CCM row sum 1.5",
            10,
            s("    m: [[1.5, 0, 0], [0, 1, 0], [0, 0, 1]]"),
            10..=10,
            "ccm[0].m",
        ),
        m(
            "CCM coefficient 9",
            12,
            s("    m: [[9, -8, 0], [0, 1, 0], [0, 0, 1]]"),
            12..=12,
            "ccm[1].m",
        ),
        m("CCM not ascending", 11, s("  - mired: 100"), 8..=12, "ccm"),
        m("LSC gain 0.5", 15, Some(r15), 15..=15, "lsc[0].r"),
        m("LSC 626 nodes", 16, Some(gr16), 16..=16, "lsc[0].gr"),
        m("unknown field", 24, s("extra: 1"), 24..=24, "extra"),
    ];
    let (ok, measured) = refusals("calibration file", &text, &calib_cases, |t| {
        Calibration::from_yaml(Path::new(CALIB), t.as_bytes()).map(|_| ())
    });
    lines.push(Line {
        scenario: "Y calibration file, 12 invalid edits".into(),
        pass: "each invalid field refused with path and line",
        measured,
        verdict: Some(ok),
    });

    let settings_cases = [
        m(
            "brightness 2.5",
            1,
            s("brightness = 2.5"),
            1..=1,
            "brightness",
        ),
        m("2000 K", 4, s("kelvin = 2000"), 4..=4, "kelvin"),
        m("flicker 70", 5, s("flicker = \"70\""), 5..=5, "flicker"),
        m(
            "treatment full",
            6,
            s("treatment = \"full\""),
            6..=6,
            "treatment",
        ),
        m(
            "slow-in-dark maybe",
            7,
            s("slow-in-dark = \"maybe\""),
            7..=7,
            "slow-in-dark",
        ),
        m("unknown key", 8, s("contrst = 1"), 8..=8, "contrst"),
        m("table header", 8, s("[camera]"), 8..=8, "[camera]"),
        m(
            "text without quotes: not TOML",
            6,
            s("treatment = light"),
            6..=6,
            "string values must be quoted",
        ),
    ];
    let want = CameraSettings {
        ev_comp: EvComp::new(0.5).unwrap(),
        exposure: ExposureMode::Auto,
        white_balance: WhiteBalance::Manual {
            kelvin: Kelvin::new(5000).unwrap(),
        },
        flicker: FlickerMode::Hz50,
        treatment: Treatment::Light,
        slow_in_dark: false,
        ..CameraSettings::default()
    };
    let read = settings_file::merge(&[read_settings(SETTINGS)]).settings;
    // `manual` with no value of its own takes the defaults: not a mistake.
    let manual = settings_file::merge(&[read_settings("exposure = \"manual\"\n")])
        .settings
        .exposure;
    let manual_ok = manual
        == ExposureMode::Manual {
            exposure_us: ExposureUs::DEFAULT,
            gain: GainX::DEFAULT,
        };
    let (ok, measured) = settings_notes(SETTINGS, &settings_cases);
    lines.push(Line {
        scenario: "Y settings file (config.toml), 8 mistakes".into(),
        pass: "each mistake ignored with one note naming its line and key, the other keys \
               held; a file that is not TOML ignored whole",
        measured: format!(
            "{measured}; the valid file reads as written: {}; manual alone takes 10000 µs and \
             gain 1: {manual_ok}",
            read == want
        ),
        verdict: Some(ok && read == want && manual_ok),
    });

    // During a stream: invalid edits change nothing, valid ones take over at
    // the next SOF with no frame dropped.
    let sensor = sensor();
    let scene = || {
        lit(0.08, M4000)
            .white_step(300, common::mired(M2850))
            .unwrap()
    };
    let reference = run_loops(
        &sensor,
        config(1, 400),
        scene(),
        plain(),
        calibration(),
        Vec::new(),
    );
    let bad_calib = mutate(&text, 5, Some("  - {mired: 99, r: 0.48, b: 0.72}"));
    let bad_settings = mutate(SETTINGS, 4, Some("kelvin = 2000 K"));
    let too_long = CameraSettings {
        exposure: ExposureMode::Manual {
            exposure_us: ExposureUs::new(66_600).unwrap(),
            gain: GainX::new(1.0).unwrap(),
        },
        ..plain()
    };
    let invalid = run_loops(
        &sensor,
        config(1, 400),
        scene(),
        plain(),
        calibration(),
        vec![
            (EDIT_AFTER, Edit::CalibrationFile(bad_calib)),
            (EDIT_AFTER, Edit::SettingsFile(bad_settings)),
            (EDIT_AFTER, Edit::Settings(too_long)),
        ],
    );
    let differ = reference
        .shots
        .iter()
        .zip(&invalid.shots)
        .filter(|(a, b)| a != b)
        .count();
    let refused = invalid.fates.iter().filter(|f| f.is_err()).count();
    let same_len = reference.shots.len() == invalid.shots.len();
    lines.push(Line {
        scenario: format!(
            "Y invalid edits during a stream (calibration, settings file, settings out of the \
             sensor file) after frame {EDIT_AFTER}"
        ),
        pass: "last good set active; an invalid edit changes 0 fields",
        measured: format!(
            "{refused} of {} refused; {differ} of {} frames differ in any field (gains, white \
             point, CCM, shading, controls, settings) from the run without the edits",
            invalid.fates.len(),
            reference.shots.len()
        ),
        verdict: Some(refused == 3 && differ == 0 && same_len),
    });

    let valid_settings = "treatment = \"light\"\nbrightness = 0.5\n".to_string();
    let valid = run_loops(
        &sensor,
        config(1, 400),
        scene(),
        plain(),
        calibration(),
        vec![
            (
                EDIT_AFTER,
                Edit::CalibrationFile(common::calibration_yaml("test", 0.5)),
            ),
            (EDIT_AFTER, Edit::SettingsFile(valid_settings)),
        ],
    );
    let first_ccm = reference
        .shots
        .iter()
        .zip(&valid.shots)
        .find(|(a, b)| a.ccm != b.ccm)
        .map(|(_, b)| b.k);
    let first_any = reference
        .shots
        .iter()
        .zip(&valid.shots)
        .find(|(a, b)| a != b)
        .map(|(_, b)| b.k);
    let new_settings = CameraSettings {
        treatment: Treatment::Light,
        ev_comp: EvComp::new(0.5).unwrap(),
        ..CameraSettings::default()
    };
    let at = took(&valid, new_settings);
    let gapless = valid
        .shots
        .iter()
        .enumerate()
        .all(|(i, s)| s.k == valid.shots[0].k + i as u64);
    let accepted = valid.fates.iter().all(Result::is_ok);
    lines.push(Line {
        scenario: format!(
            "Y valid tuning edits during a stream (calibration with other matrices, settings \
             file) after frame {EDIT_AFTER}"
        ),
        pass: "tuning at the next SOF: applies from the frame after the next SOF with 0 \
               dropped frames",
        measured: format!(
            "accepted: {accepted}; settings first used by frame {}'s decisions; first frame \
             differing from the run without the edits {}, first with the new CCM {}; {} frames \
             delivered of {} without a gap: {gapless}, {} dropped",
            never(at),
            never(first_any),
            never(first_ccm),
            valid.shots.len(),
            reference.shots.len(),
            valid.truth.dropped
        ),
        verdict: Some(
            accepted
                && at == Some(201)
                && first_any.is_some_and(|k| k >= 201)
                && first_ccm == Some(202)
                && gapless
                && valid.shots.len() == reference.shots.len()
                && valid.truth.dropped == 0,
        ),
    });

    // Structure: a sensor file changed during a stream is the next stream's.
    let old = sensor;
    let changed = String::from_utf8(common::SENSOR.to_vec())
        .unwrap()
        .replace("max_code: 1984", "max_code: 1024")
        .replace("analogue: 1984", "analogue: 1024");
    let new = SensorDescription::from_yaml(Path::new("ov08x40.yaml"), changed.as_bytes());
    let twelve = CameraSettings {
        exposure: ExposureMode::Manual {
            exposure_us: ExposureUs::new(20_000).unwrap(),
            gain: GainX::new(12.0).unwrap(),
        },
        ..plain()
    };
    let running = run_loops(
        &old,
        config(1, 300),
        lit(0.08, M4000),
        plain(),
        calibration(),
        vec![(EDIT_AFTER, Edit::Settings(twelve))],
    );
    let kept = running.fates.first().is_some_and(Result::is_ok)
        && running.shots.last().unwrap().truth.analogue_gain.get() == 1536;
    let next = new.as_ref().map(|new| {
        let mode = new.modes()[0].clone();
        Loops::new(new, &mode, None, None, twelve, calibration()).map(|_| ())
    });
    let refused_next = matches!(next, Ok(Err(_)));
    lines.push(Line {
        scenario: "Y sensor file edited during a stream (analogue gain up to code 1024)".into(),
        pass: "structure at the next stream start",
        measured: format!(
            "the running stream keeps its file: 12× (code 1536) staged {}, sensor at code {} \
             at the end; the next stream with the edited file: {}",
            if running.fates.first().is_some_and(Result::is_ok) {
                "and applied"
            } else {
                "REFUSED"
            },
            running.shots.last().unwrap().truth.analogue_gain.get(),
            match &next {
                Ok(Ok(())) => "12× ACCEPTED".to_string(),
                Ok(Err(e)) => format!("12× refused at start: {e}"),
                Err(e) => format!("edited file refused: {e}"),
            }
        ),
        verdict: Some(kept && refused_next),
    });
    lines
}
