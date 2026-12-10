//! The closed-loop AE scenario suite: this crate's AE drives the simulated sensor
//! through each scenario; the suite prints one table line per scenario with
//! the doc's pass line next to the measure, and fails when a line fails.
//!
//! Run (the timing line needs a release build; a debug build skips it):
//!
//! ```text
//! cargo test --release --offline --locked -p hyprnux-camera-stack-aaa --test suite
//! ```
//!
//! Measures come from the simulator's truth:
//! - L, a frame's output in the linear domain: the light × the exposure and
//!   gain the sensor really had × the digital gain the frame got;
//! - q = log2(L / L*), the output's error in EV, L* the output whose
//!   metered mid-tones hit the AE's target (0.18 white). The metering's
//!   scene factor c (mid-tones per unit of light × exposure) is the median
//!   over the run of M / (light × E);
//! - a step: converged at the first frame from which 10 frames in a row
//!   are within ±5 %; overshoot, the largest share past the target;
//!   reversals, changes of the correction's direction while |q| > 0.08 EV
//!   (the dead-band); largest step, the largest |Δq| between consecutive
//!   frames from the AE's first correction on (float guard 1e-9 EV);
//! - flash frames: [`FlashCounter`] on the true L (the jerk metric), and as
//!   the daemon runs it, on the metered mid-tones × the digital gain.
//!
//! The white-balance, colour-table and control rows (W, C1, Y, in
//! `colour/`) run the loops on a lit scene: the made-up module's white
//! follows the made-up calibration's locus, 30 % of the zones coloured.
//! Their pass lines were written before the code (color step), as
//! were the IR loop's rows (M, in `mono/`).

// A test unwraps freely (clippy.toml), its helpers included.
#![allow(clippy::unwrap_used)]

use std::process::ExitCode;

use hyprnux_camera_stack_aaa::ae::{DEAD_BAND_EV, MID_GREY};
use hyprnux_camera_stack_aaa::meter::Metering;
use hyprnux_camera_stack_aaa::{FlashCounter, Flicker, FlickerDetector, LightHz, Loops};
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::settings::{CameraSettings, EvComp};
use hyprnux_camera_stack_sensor::sim::{
    Driver, FlickerHz, Scene, SimConfig, SimCounters, SimSensor, SplitMix64,
};
use hyprnux_camera_stack_sensor::units::{Fraction, FrameIndex, Lines, Positive};
use hyprnux_camera_stack_sensor::{
    drive, Controller, FrameStats, FrameView, Request, SensorControl,
};

mod colour;
mod common;
mod mono;

use common::sensor;

fn x(f: f64) -> Positive {
    Positive::new(f).unwrap()
}

fn config(seed: u64, frames: u64) -> SimConfig {
    let mut c = SimConfig::new(&sensor().modes()[0], seed).unwrap();
    c.frames = frames;
    c
}

/// `n` distinct frames in [20, 2990), ascending.
fn drops(seed: u64, n: usize) -> Vec<u64> {
    let mut rng = SplitMix64::new(seed);
    let mut d = Vec::new();
    while d.len() < n {
        let k = rng.range(20, 2989);
        if !d.contains(&k) {
            d.push(k);
        }
    }
    d.sort_unstable();
    d
}

/// ×2, ×4 and ×16 light steps both ways every 60 frames, from 0.08 DN per
/// line (mid-grey at the start exposure); the light stays in 0.005..=1.28.
fn stress() -> Scene {
    let cycle = [
        2.0,
        0.5,
        4.0,
        0.25,
        16.0,
        1.0 / 16.0,
        0.5,
        2.0,
        0.25,
        4.0,
        1.0 / 16.0,
        16.0,
    ];
    (1..50).fold(Scene::new(x(0.08)), |scene, i| {
        scene.step(60 * i, x(cycle[(i as usize - 1) % cycle.len()]))
    })
}

#[repr(C)]
struct Timespec {
    sec: i64,
    nsec: i64,
}

extern "C" {
    fn clock_gettime(clock: i32, tp: *mut Timespec) -> i32;
}

const CLOCK_THREAD_CPUTIME_ID: i32 = 3;

/// This thread's CPU time, ns.
fn thread_cpu_ns() -> u64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    // SAFETY: `t` is a valid, writable timespec for the call's duration.
    let rc = unsafe { clock_gettime(CLOCK_THREAD_CPUTIME_ID, &mut t) };
    assert_eq!(rc, 0);
    t.sec as u64 * 1_000_000_000 + t.nsec as u64
}

/// The loops as the daemon runs them (AE, white balance and colour tables
/// on the made-up calibration), then the flash counter fed with the
/// metered mid-tones × the frame's digital gain. Counts the commands,
/// times the work when asked.
struct Probe {
    loops: Loops,
    meter: Metering,
    flash: FlashCounter,
    /// The frame the counter flagged on the last frame.
    flagged: Option<FrameIndex>,
    /// The last frame's metered mid-tones.
    mean: Option<f64>,
    commands: u64,
    dead_zone_commands: u64,
    cpu_ns: Option<Vec<u64>>,
}

impl Controller for Probe {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        let start = self.cpu_ns.is_some().then(thread_cpu_ns);
        let request = self.loops.on_frame(view, stats);
        let reading = self.meter.read(stats);
        let digital = self.loops.ae().digital_gain();
        self.flagged = reading.and_then(|r| self.flash.push(view.landing.frame, r.mean * digital));
        if let (Some(start), Some(times)) = (start, self.cpu_ns.as_mut()) {
            times.push(thread_cpu_ns() - start);
        }
        self.mean = reading.map(|r| r.mean);
        if let Some(r) = request {
            self.commands += 1;
            self.dead_zone_commands += u64::from(r.exposure + 4 > r.frame_length);
        }
        request
    }
}

/// One delivered frame.
#[derive(Debug, Clone, Copy)]
struct Rec {
    /// The true index, and the one the frame clock gave.
    k: u64,
    frame: u64,
    light: f64,
    truth: ControlState,
    digital: f64,
    misattributed: bool,
    skipped: bool,
    mean: Option<f64>,
    /// Control calls issued so far.
    calls: u64,
    flicker: Flicker,
    truth_flash: bool,
    stats_flash: bool,
}

impl Rec {
    /// E the sensor really had, lines at unity gain.
    fn sensor_e(&self) -> f64 {
        f64::from(self.truth.exposure.get()) * f64::from(self.truth.analogue_gain.get()) / 128.0
    }

    /// log2 L.
    fn output(&self) -> f64 {
        (self.light * self.sensor_e() * self.digital).log2()
    }
}

struct Run {
    recs: Vec<Rec>,
    probe: Probe,
    truth: SimCounters,
    slipped: u64,
    flagged: u64,
}

fn run_ae(config: SimConfig, scene: Scene, timed: bool) -> Run {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let calibration = common::calibration("test", 0.3);
    // At 0 EV: the targets here are mid-grey.
    let settings = CameraSettings {
        ev_comp: EvComp::NEUTRAL,
        ..CameraSettings::default()
    };
    let loops = Loops::new(&sensor, &mode, None, None, settings, Some(calibration)).unwrap();
    let mut probe = Probe {
        loops,
        meter: Metering::new(None),
        flash: FlashCounter::new(),
        flagged: None,
        mean: None,
        commands: 0,
        dead_zone_commands: 0,
        cpu_ns: timed.then(|| Vec::with_capacity(config.frames as usize)),
    };
    let light = scene.clone();
    let mut control = SensorControl::new(&sensor, &mode, probe.loops.ae().initial_request());
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let mut truth_flash = FlashCounter::new();
    let mut recs: Vec<Rec> = Vec::new();
    let (mut slipped, mut flagged) = (0, 0);
    loop {
        match drive(&mut sim, &mut control, &mut probe, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(view)) => {
                let (k, truth) = sim.truth().last_frame.unwrap();
                let frame = view.landing.frame.get();
                let rec = Rec {
                    k,
                    frame,
                    light: light.level_at(k),
                    truth,
                    digital: probe.loops.ae().digital_gain(),
                    misattributed: view.usable && (frame != k || view.controls.state != truth),
                    skipped: !view.landing.stats_usable,
                    mean: probe.mean,
                    calls: sim.truth().counters.calls,
                    flicker: probe.loops.ae().flicker(),
                    truth_flash: false,
                    stats_flash: false,
                };
                if let Some(f) = truth_flash.push(FrameIndex::new(k), rec.output().exp2()) {
                    if let Some(r) = recs.iter_mut().rev().find(|r| r.k == f.get()) {
                        r.truth_flash = true;
                    }
                }
                if let Some(f) = probe.flagged {
                    if let Some(r) = recs.iter_mut().rev().find(|r| r.frame == f.get()) {
                        r.stats_flash = true;
                    }
                }
                recs.push(rec);
            }
            Step::CallDone(_) => {
                if sim.truth().last_call.unwrap().slipped {
                    let record = control
                        .ledger()
                        .records()
                        .find(|r| r.span.is_some())
                        .copied()
                        .unwrap();
                    slipped += 1;
                    flagged += u64::from(!record.certain());
                }
            }
            Step::Frame(None) | Step::StartOfFrame(_) => {}
        }
    }
    Run {
        recs,
        probe,
        truth: sim.truth().counters,
        slipped,
        flagged,
    }
}

/// The AE's target, DN.
fn target() -> f64 {
    let white = f64::from(sensor().black_level().white_stats()[1]) / 16.0;
    MID_GREY * white
}

/// q per frame: log2(L / L*), EV.
fn errors(recs: &[Rec]) -> Vec<f64> {
    let mut c: Vec<f64> = recs
        .iter()
        .filter_map(|r| r.mean.map(|m| m / (r.light * r.sensor_e())))
        .collect();
    c.sort_by(f64::total_cmp);
    let c = c[c.len() / 2];
    let offset = (c / target()).log2();
    recs.iter().map(|r| r.output() + offset).collect()
}

fn within(q: f64) -> bool {
    (q.exp2() - 1.0).abs() <= 0.05
}

/// The first frame (true index) from which 10 delivered frames in a row,
/// among `idx`, are within ±5 %.
fn converged(recs: &[Rec], q: &[f64], idx: &[usize]) -> Option<u64> {
    idx.windows(10)
        .find(|w| w.iter().all(|&i| within(q[i])))
        .map(|w| recs[w[0]].k)
}

struct StepMeasure {
    frames: Option<u64>,
    overshoot: f64,
    reversals: u64,
    largest: f64,
}

/// The light step at frame `at`, measured up to frame `end`.
fn step_measure(recs: &[Rec], q: &[f64], at: u64, end: u64) -> StepMeasure {
    let idx: Vec<usize> = (0..recs.len())
        .filter(|&i| (at..end).contains(&recs[i].k))
        .collect();
    let sign = q[idx[0]].signum();
    let overshoot = idx
        .iter()
        .map(|&i| sign * (1.0 - q[i].exp2()))
        .fold(0.0, f64::max);
    let pairs: Vec<(usize, usize)> = idx
        .windows(2)
        .map(|w| (w[0], w[1]))
        .filter(|&(a, b)| recs[b].k == recs[a].k + 1)
        .collect();
    let first = pairs
        .iter()
        .position(|&(a, b)| sign * (q[b] - q[a]) < -1e-9)
        .unwrap_or(pairs.len());
    let (mut reversals, mut largest, mut direction) = (0, 0.0f64, 0.0);
    for &(a, b) in &pairs[first..] {
        let d = q[b] - q[a];
        largest = largest.max(d.abs());
        if d.abs() > 1e-9 {
            if direction != 0.0 && d.signum() != direction && q[a].abs() > DEAD_BAND_EV {
                reversals += 1;
            }
            direction = d.signum();
        }
    }
    StepMeasure {
        frames: converged(recs, q, &idx).map(|k| k - at),
        overshoot,
        reversals,
        largest,
    }
}

/// One table line.
struct Line {
    scenario: String,
    pass: &'static str,
    measured: String,
    verdict: Option<bool>,
}

const STEPS: &str = "×4 within ±5 % in ≤ 10 frames (8 expected); overshoot ≤ 5 %; \
                     0 reversals outside the dead-band; largest step ≤ 1 EV";

fn light_steps() -> Vec<Line> {
    let mut lines = Vec::new();
    for (name, factor, judged) in [
        ("×4 up", 4.0, true),
        ("×4 down", 0.25, true),
        ("×16 up", 16.0, false),
        ("×16 down", 1.0 / 16.0, false),
    ] {
        let run = run_ae(
            config(1, 400),
            Scene::new(x(0.08)).step(100, x(factor)),
            false,
        );
        let q = errors(&run.recs);
        let m = step_measure(&run.recs, &q, 100, 400);
        let fast = m.frames.is_some_and(|f| f <= 10) || !judged;
        let ok = fast && m.overshoot <= 0.05 && m.reversals == 0 && m.largest <= 1.0 + 1e-9;
        let frames = m
            .frames
            .map_or("never".to_string(), |f| format!("{f} frames"));
        lines.push(Line {
            scenario: format!("light step {name}, delays 2/2/1"),
            pass: STEPS,
            measured: format!(
                "within ±5 % after {frames}{}; overshoot {:.2} %; {} reversals; largest step {:.3} EV",
                if judged { "" } else { " (not judged)" },
                100.0 * m.overshoot,
                m.reversals,
                m.largest
            ),
            verdict: Some(ok),
        });
    }
    lines
}

fn static_scene() -> Line {
    let mut parts = Vec::new();
    let mut ok = true;
    for seed in [1, 2, 3] {
        // 1 EV darker than the start exposure.
        let run = run_ae(config(seed, 400), Scene::new(x(0.04)), false);
        let q = errors(&run.recs);
        let all: Vec<usize> = (0..run.recs.len()).collect();
        let Some(c) = converged(&run.recs, &q, &all) else {
            parts.push(format!("seed {seed}: never converged"));
            ok = false;
            continue;
        };
        let at = |k: u64| run.recs.iter().find(|r| r.k >= k).map(|r| r.calls);
        let writes = at(c + 300).zip(at(c)).map(|(b, a)| b - a);
        ok &= writes == Some(0);
        parts.push(format!(
            "seed {seed}: converged at frame {c}, {} writes in frames {c}..{}",
            writes.map_or("?".to_string(), |w| w.to_string()),
            c + 300
        ));
    }
    Line {
        scenario: "static scene".into(),
        pass: "0 control writes in 300 frames after convergence",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

fn silent_drops() -> Line {
    let mut parts = Vec::new();
    let mut ok = true;
    for seed in [1, 2, 3] {
        let mut c = config(seed, 3000);
        let dropped = drops(seed + 100, 30);
        c.drops = dropped.clone();
        let run = run_ae(c, stress(), false);
        let misattributed = run.recs.iter().filter(|r| r.misattributed).count();
        let mut per_drop = vec![0u64; dropped.len()];
        let mut before_any = 0;
        for r in run.recs.iter().filter(|r| r.skipped) {
            match dropped.iter().rposition(|&d| d < r.k) {
                Some(i) => per_drop[i] += 1,
                None => before_any += 1,
            }
        }
        let skipped: u64 = per_drop.iter().sum::<u64>() + before_any;
        let worst = per_drop.iter().copied().max().unwrap_or(0);
        ok &= misattributed == 0 && worst <= 2 && before_any == 0 && run.truth.dropped == 30;
        parts.push(format!(
            "seed {seed}: {} dropped, {misattributed} misattributed confident, \
             {skipped} skipped stats frames (at most {worst} after one drop, {before_any} before any)",
            run.truth.dropped
        ));
    }
    Line {
        scenario: "30 silent drops in 3000 frames (AE closed loop, stress light)".into(),
        pass: "0 misattributed confident frames; ≤ 2 skipped statistics frames per drop",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

fn flashes(run: &Run) -> (usize, usize, usize) {
    let truth = run.recs.iter().filter(|r| r.truth_flash).count();
    let seen = run
        .recs
        .iter()
        .filter(|r| r.truth_flash && r.stats_flash)
        .count();
    let false_alarms = run
        .recs
        .iter()
        .filter(|r| r.stats_flash && !r.truth_flash)
        .count();
    (truth, seen, false_alarms)
}

fn ae_stress() -> Line {
    let mut parts = Vec::new();
    let mut ok = true;
    for seed in [1, 2, 3] {
        let run = run_ae(config(seed, 3000), stress(), false);
        let (truth, _, false_alarms) = flashes(&run);
        ok &= truth == 0;
        parts.push(format!(
            "seed {seed}: {truth} flash frames over {} frames ({} commands; stats-fed counter: {false_alarms})",
            run.recs.len(),
            run.probe.commands
        ));
    }
    Line {
        scenario: "AE stress: ×2, ×4 and ×16 light steps both ways every 60 frames, 3000 frames"
            .into(),
        pass: "0 flash frames (a frame whose output level departs from its neighbours' mean by more than 0.04 EV while they agree within 0.015 EV)",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

fn late_and_split() -> Line {
    let mut parts = Vec::new();
    let mut ok = true;
    for seed in [11, 12, 13] {
        let mut c = config(seed, 3000);
        c.late_calls = Some(Fraction::new(0.3).unwrap());
        c.late_dispatch = Some(Fraction::new(0.1).unwrap());
        let run = run_ae(c, stress(), false);
        let (truth, seen, false_alarms) = flashes(&run);
        let misattributed = run.recs.iter().filter(|r| r.misattributed).count();
        ok &= run.flagged == run.slipped && seen == truth && misattributed == 0;
        parts.push(format!(
            "seed {seed}: {} of {} calls split, {} flagged; {truth} flash frames, {seen} detected \
             ({false_alarms} detections without one); {misattributed} misattributed",
            run.slipped, run.truth.calls, run.flagged
        ));
    }
    Line {
        scenario: "late and split writes (+25 to +34 ms, no group hold), 30 % of calls, AE stress"
            .into(),
        pass: "every split avoided or flagged; the flash counter detects 100 % of the rest",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

fn slow_ramp() -> Line {
    let scene = Scene::new(x(0.32))
        .ramp(60, 120, -0.05)
        .unwrap()
        .ramp(300, 120, 0.05)
        .unwrap();
    let run = run_ae(config(1, 540), scene, false);
    let recs: Vec<&Rec> = run.recs.iter().filter(|r| r.k >= 60).collect();
    let mut largest = 0.0f64;
    // The frames where the frame length changed, per crossing.
    let mut changes: [Vec<String>; 2] = Default::default();
    for w in recs.windows(2) {
        if w[1].k != w[0].k + 1 {
            continue;
        }
        largest = largest.max((w[1].output() - w[0].output()).abs());
        let (a, b) = (w[0].truth.frame_length.get(), w[1].truth.frame_length.get());
        if a != b {
            changes[usize::from(w[1].k >= 300)].push(format!("{a}→{b} at {}", w[1].k));
        }
    }
    let list = |c: &[String]| format!("{} ({})", c.len(), c.join(", "));
    Line {
        scenario: "slow ramp, 0.05 EV per frame over 6 EV, down (frames 60-180) then up (300-420)"
            .into(),
        pass: "largest consecutive |Δlog2 L| ≤ 0.07 EV; ≤ 1 frame-length change per crossing",
        measured: format!(
            "largest |Δlog2 L| {largest:.4} EV; frame-length changes down {}, up {}",
            list(&changes[0]),
            list(&changes[1])
        ),
        verdict: Some(largest <= 0.07 && changes.iter().all(|c| c.len() <= 1)),
    }
}

fn dead_zone() -> Line {
    let mut parts = Vec::new();
    let mut ok = true;
    let unpatched = Driver::Fixed(Lines::new(4992).unwrap());
    for (name, driver) in [("2496", Driver::FollowsFrameLength), ("4992", unpatched)] {
        for seed in [21, 22] {
            let mut c = config(seed, 3000);
            c.driver = driver;
            c.late_calls = Some(Fraction::new(0.2).unwrap());
            c.drops = drops(seed + 100, 30);
            let run = run_ae(c, stress(), false);
            let p = &run.probe;
            ok &= p.dead_zone_commands == 0
                && run.truth.dead_zone_frames == 0
                && run.truth.driver_clamps == 0;
            parts.push(format!(
                "{name} seed {seed}: {} of {} commands, {} frames in the dead zone, {} clamps",
                p.dead_zone_commands,
                p.commands,
                run.truth.dead_zone_frames,
                run.truth.driver_clamps
            ));
        }
    }
    Line {
        scenario:
            "dead zone, driver maximum mocked at 2496 and 4992 (AE stress, drops, late calls)"
                .into(),
        pass: "0 commands with exposure > frame length − 4",
        measured: parts.join("; "),
        verdict: Some(ok),
    }
}

/// The exposure margin of the sensor file (lines): an exposure above the
/// frame length minus this is the dead zone.
const MARGIN: u32 = 4;

/// One 100 Hz period, in lines of the sensor file's line time.
fn period100() -> f64 {
    1e12 / (100.0 * sensor().modes()[0].line_time().ps() as f64)
}

/// The n-th 100 Hz flicker step, lines: round(n × period).
fn step(n: u32) -> u32 {
    (f64::from(n) * period100()).round() as u32
}

/// How many flicker steps fit a frame of `frame_length` lines under its
/// exposure cap (frame length − margin).
fn steps_in(frame_length: u32) -> u32 {
    ((f64::from(frame_length - MARGIN) + 0.5) / period100()).floor() as u32
}

/// The light level of the sweep, as the exposure E (lines at unity gain)
/// the AE needs to put it on mid-grey: below the first step (714), between
/// steps, on the short frame's top step (2143) with gain, past its 4× knee
/// (8572), where the long frame begins.
const NEEDED: [f64; 9] = [
    300.0, 600.0, 1000.0, 1700.0, 2143.0, 3500.0, 6000.0, 12_000.0, 30_000.0,
];

/// What a settled frame breaks of the ladder's order, if anything. `seen`
/// notes which parts of the ladder the sweep reached: below the first step,
/// between steps, the top step with gain, the long frame.
fn ladder_break(r: &Rec, seen: &mut [bool; 4]) -> Option<String> {
    let t = r.truth;
    let (fl, x, code) = (
        t.frame_length.get(),
        t.exposure.get(),
        t.analogue_gain.get(),
    );
    let short = sensor().modes()[0].frame_length().min().get();
    let gain = f64::from(code) / 128.0;
    let e = f64::from(x) * gain;
    let top = step(steps_in(fl));
    let at = format!("E {e:.0} = {x} lines x {gain:.3} on {fl}");
    if x + MARGIN >= fl {
        return Some(format!("{at}: exposure at the frame length cap"));
    }
    if e < 0.98 * f64::from(step(1)) {
        seen[0] = true;
        if code != 128 {
            return Some(format!("{at}: gain before the first flicker step"));
        }
    }
    if x < top {
        // The next step up: the gain may not fill what it would absorb.
        let n = ((f64::from(x) + 1.0) / period100()).floor() as u32;
        let next = step(n + 1);
        if e > 1.01 * f64::from(next) {
            return Some(format!("{at}: the step {next} fits and is not used"));
        }
        seen[1] |= code > 128;
    } else {
        seen[2] |= fl == short && gain > 1.05;
    }
    if fl == short && gain > 4.0 * 1.01 {
        return Some(format!("{at}: gain above the knee on the short frame"));
    }
    // The long frame begins past 4× the short frame's top step.
    let knee = 4.0 * f64::from(step(steps_in(short)));
    if fl > short {
        seen[3] = true;
        if e < 0.85 * knee {
            return Some(format!("{at}: long frame below the knee {knee:.0}"));
        }
    } else if e > 1.15 * knee {
        return Some(format!("{at}: short frame past the knee {knee:.0}"));
    }
    None
}

/// The sweep's verdict.
struct Sweep {
    ok: bool,
    parts: Vec<String>,
    commands: u64,
    dead_zone_commands: u64,
    dead_zone_frames: u64,
    clamps: u64,
}

/// The AE on one static scene per level of [`NEEDED`], `configure`d: every
/// settled frame (the last 200 of 900) is within the dead-band (plus the gain
/// code's rounding) of mid-grey and keeps [`ladder_break`]'s order.
fn exposure_sweep(configure: impl Fn(&mut SimConfig)) -> Sweep {
    const FRAMES: u64 = 900;
    const TAIL: u64 = 200;
    let mut sweep = Sweep {
        ok: true,
        parts: Vec::new(),
        commands: 0,
        dead_zone_commands: 0,
        dead_zone_frames: 0,
        clamps: 0,
    };
    let mut seen = [false; 4];
    for (i, needed) in NEEDED.into_iter().enumerate() {
        let mut c = config(100 + i as u64, FRAMES);
        configure(&mut c);
        let run = run_ae(c, Scene::new(x(target() / needed)), false);
        let q = errors(&run.recs);
        let tail: Vec<usize> = (0..run.recs.len())
            .filter(|&j| run.recs[j].k >= FRAMES - TAIL)
            .collect();
        let worst = tail.iter().map(|&j| q[j].abs()).fold(0.0, f64::max);
        let mut broken = tail
            .iter()
            .find_map(|&j| ladder_break(&run.recs[j], &mut seen));
        if tail.is_empty() || worst > DEAD_BAND_EV + 0.02 {
            broken.get_or_insert(format!("not settled, off by {worst:.3} EV"));
        }
        let last = tail.last().map(|&j| run.recs[j].truth);
        sweep.ok &= broken.is_none();
        sweep.parts.push(format!(
            "E {needed:.0}: {} (off {worst:.3} EV){}",
            last.map_or("no frame".to_string(), |t| format!(
                "{} lines, exposure {}, gain code {}",
                t.frame_length.get(),
                t.exposure.get(),
                t.analogue_gain.get()
            )),
            broken.map_or(String::new(), |b| format!(" BREAKS {b}"))
        ));
        sweep.commands += run.probe.commands;
        sweep.dead_zone_commands += run.probe.dead_zone_commands;
        sweep.dead_zone_frames += run.truth.dead_zone_frames;
        sweep.clamps += run.truth.driver_clamps;
    }
    if seen.contains(&false) {
        sweep.ok = false;
        sweep.parts.push(format!(
            "the sweep missed a part of the ladder (below the first step, between steps, top \
             step with gain, long frame): {seen:?}"
        ));
    }
    sweep
}

/// Exposure is used before gain, read on what the sensor
/// really had.
fn exposure_before_gain() -> Line {
    let s = exposure_sweep(|_| {});
    Line {
        scenario: "exposure before gain, one static scene per level, E 300 to 30,000 lines \
                   (settled frames, simulator truth)"
            .into(),
        pass: "gain code 128 below the first flicker step; between steps the largest step that \
               fits E is used; gain ≤ 4× on the short frame; long frame only past 4× the top \
               step (±15 %); settled within the dead-band",
        measured: s.parts.join("; "),
        verdict: Some(s.ok),
    }
}

/// The same sweep on the unpatched driver (maximum 4992 at
/// any frame length) with a sensor that stops integrating at the frame
/// length minus the margin.
fn saturating_fixed_driver() -> Line {
    let s = exposure_sweep(|c| {
        c.driver = Driver::Fixed(Lines::new(4992).unwrap());
        c.saturating = true;
    });
    let ok = s.ok && s.dead_zone_commands == 0 && s.dead_zone_frames == 0 && s.clamps == 0;
    Line {
        scenario: "driver maximum fixed at 4992, saturating sensor, same sweep as the exposure \
                   order"
            .into(),
        pass: "converges at every level; 0 commands with exposure > frame length − 4; 0 frames in \
               the dead zone; 0 driver clamps; exposure never at the cap",
        measured: format!(
            "{}; {} of {} commands in the dead zone, {} frames in it, {} clamps",
            s.parts.join("; "),
            s.dead_zone_commands,
            s.commands,
            s.dead_zone_frames,
            s.clamps
        ),
        verdict: Some(ok),
    }
}

/// A scene darker than the loop's reach: 0.0005 DN per line
/// needs about 346,000 lines at unity gain, past the sensor's 4286 lines ×
/// 15.5 and the 2× digital gain (132,866). Then the light comes back.
fn range_limit() -> Line {
    const DARK_UNTIL: u64 = 900;
    const FRAMES: u64 = 1500;
    let scene = Scene::new(x(0.0005)).step(DARK_UNTIL, x(160.0));
    let run = run_ae(config(111, FRAMES), scene, false);
    let settled: Vec<&Rec> = run
        .recs
        .iter()
        .filter(|r| (DARK_UNTIL - 300..DARK_UNTIL).contains(&r.k))
        .collect();
    let (Some(first), Some(last)) = (settled.first(), settled.last()) else {
        return Line {
            scenario: "range limit".into(),
            pass: "frames in the dark scene",
            measured: "no frame".into(),
            verdict: Some(false),
        };
    };
    let long = sensor().modes()[0].frame_length().min().get() < last.truth.frame_length.get();
    let same = settled.iter().all(|r| r.truth == last.truth);
    let writes = last.calls - first.calls;
    let boosted = settled.iter().all(|r| r.digital > 1.0 + 1.0 / 128.0);
    let t = last.truth;
    let ok = long
        && t.exposure.get() == step(steps_in(t.frame_length.get()))
        && t.analogue_gain.get() == sensor().analogue_gain().max().get()
        && last.digital > 1.99
        && boosted
        && same
        && writes == 0
        && run.probe.dead_zone_commands == 0
        && run.truth.dead_zone_frames == 0;
    // The way back is printed, not judged: the loop may have wound up.
    let q = errors(&run.recs);
    let back = step_measure(&run.recs, &q, DARK_UNTIL, FRAMES)
        .frames
        .map_or("never".to_string(), |f| format!("{f} frames"));
    Line {
        scenario: "range limit, scene darker than exposure, gain and digital gain reach".into(),
        pass: "exposure at the long frame's top step, gain code at its maximum, digital gain ×2 \
               (boosted), controls unchanged and 0 writes over the last 300 dark frames, 0 \
               commands in the dead zone",
        measured: format!(
            "frame length {}, exposure {}, gain code {}, digital ×{:.3}; {} distinct control \
             states over the last 300 dark frames, {writes} writes; {} commands in the dead zone; \
             back at mid-grey within ±5 % after {back} (not judged)",
            t.frame_length.get(),
            t.exposure.get(),
            t.analogue_gain.get(),
            last.digital,
            if same { 1 } else { 2 },
            run.probe.dead_zone_commands
        ),
        verdict: Some(ok),
    }
}

/// Fixed controls; the flicker detector on every frame.
struct Watch {
    detector: FlickerDetector,
    verdicts: Vec<Flicker>,
}

impl Controller for Watch {
    fn on_frame(&mut self, view: &FrameView, stats: &FrameStats) -> Option<Request> {
        if view.usable {
            self.detector
                .update(view.landing.frame, view.controls.state, stats);
        } else {
            self.detector.reset();
        }
        self.verdicts.push(self.detector.verdict());
        None
    }
}

fn watch(seed: u64, scene: Scene, frame_length: u32, exposure: u32) -> Vec<Flicker> {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let start = Request {
        frame_length,
        exposure,
        analogue_gain: 128,
    };
    let mut control = SensorControl::new(&sensor, &mode, start);
    let mut sim =
        SimSensor::new(&sensor, &mode, config(seed, 200), scene, control.wanted()).unwrap();
    let mut stats = Box::new(sim.new_stats().unwrap());
    let mut w = Watch {
        detector: FlickerDetector::new(mode.line_time()),
        verdicts: Vec::new(),
    };
    while !matches!(
        drive(&mut sim, &mut control, &mut w, &mut stats).unwrap(),
        Step::End
    ) {}
    w.verdicts
}

fn flicker() -> Line {
    let depth = Fraction::new(0.05).unwrap();
    // Exposure 3 ms (214 lines), period 35.0 ms (2500 lines); green at
    // about the target.
    let mut worst = 0;
    let mut ok = true;
    for (hz, light) in [
        (FlickerHz::Hz100, LightHz::Hz100),
        (FlickerHz::Hz120, LightHz::Hz120),
    ] {
        for moving in [false, true] {
            for seed in [41, 42, 43] {
                let mut scene = Scene::new(x(0.8)).flicker(hz, depth);
                if moving {
                    scene = scene.moving();
                }
                let v = watch(seed, scene, 2500, 214);
                let right = Flicker::Present(light);
                let from = v.iter().rposition(|&f| f != right).map_or(0, |i| i + 1);
                ok &= from < v.len();
                worst = worst.max(from);
            }
        }
    }
    ok &= worst <= 12;
    // 10 000 moving-scene frames, no flicker, under the AE.
    let run = run_ae(config(51, 10_000), stress().moving(), false);
    let false_positives = run
        .recs
        .iter()
        .filter(|r| matches!(r.flicker, Flicker::Present(_)))
        .count();
    let absent = run
        .recs
        .iter()
        .filter(|r| r.flicker == Flicker::Absent)
        .count();
    ok &= false_positives == 0;
    // Blind: 120 Hz with a frame of 66.64 ms (8.0 periods), 100 Hz with an
    // exposure of 10.0 ms (1 period).
    let blind120 = watch(
        61,
        Scene::new(x(0.8)).flicker(FlickerHz::Hz120, depth),
        4760,
        214,
    );
    let blind100 = watch(
        62,
        Scene::new(x(0.24)).flicker(FlickerHz::Hz100, depth),
        2500,
        714,
    );
    let known = |v: &[Flicker]| v.iter().filter(|&&f| f != Flicker::Unknown).count();
    ok &= known(&blind120) == 0 && known(&blind100) == 0;
    Line {
        scenario: "flicker, 5 % at 100 and 120 Hz, exposure 3 ms, period 35.0 ms".into(),
        pass: "right frequency within 12 frames; 0 false positives over 10,000 moving-scene \
               frames; \"unknown\" in blind cases",
        measured: format!(
            "right from frame {worst} at worst (12 runs: 2 frequencies, static and moving, 3 \
             seeds); {false_positives} false positives over {} moving AE frames ({absent} \
             \"none\"); blind 120 Hz at 4760 lines: {} of {} frames not unknown; blind 100 Hz at \
             714 lines: {} of {}",
            run.recs.len(),
            known(&blind120),
            blind120.len(),
            known(&blind100),
            blind100.len()
        ),
        verdict: Some(ok),
    }
}

fn timing() -> Line {
    let pass = "3A CPU ≤ 0.2 ms p99 per frame";
    if cfg!(debug_assertions) {
        return Line {
            scenario: "timing".into(),
            pass,
            measured: "skipped: debug build".into(),
            verdict: None,
        };
    }
    let load = std::fs::read_to_string("/proc/loadavg").unwrap();
    let mut c = config(71, 3100);
    c.late_calls = Some(Fraction::new(0.2).unwrap());
    c.drops = drops(171, 30);
    // The white point steps and ramps so the vote, the smoothing and the
    // table interpolation all work.
    let scene = stress()
        .moving()
        .lit(common::locus(), common::mired(colour::M2850))
        .white_step(700, common::mired(colour::M6500))
        .unwrap()
        .white_ramp(1500, 1000, common::mired(colour::M4000))
        .unwrap()
        .colourful(Fraction::new(0.3).unwrap());
    let run = run_ae(c, scene, true);
    let mut t = run.probe.cpu_ns.unwrap();
    t.sort_unstable();
    let p99 = t[(t.len() * 99).div_ceil(100) - 1];
    let mean = t.iter().sum::<u64>() as f64 / t.len() as f64;
    Line {
        scenario: "timing (AE + AWB + CCM/LSC interpolation + metering + flash counter, \
                   lit scene with white step and ramp, release)"
            .into(),
        pass,
        measured: format!(
            "p99 {:.4} ms, max {:.4} ms, mean {:.4} ms over {} frames (thread CPU time); \
             load average at start {}",
            p99 as f64 / 1e6,
            t[t.len() - 1] as f64 / 1e6,
            mean / 1e6,
            t.len(),
            load.split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join(" ")
        ),
        verdict: Some(p99 <= 200_000 && t.len() >= 3000),
    }
}

fn main() -> ExitCode {
    let mut lines = light_steps();
    for line in [
        static_scene(),
        silent_drops(),
        ae_stress(),
        late_and_split(),
        slow_ramp(),
        dead_zone(),
        exposure_before_gain(),
        saturating_fixed_driver(),
        range_limit(),
        flicker(),
        colour::wb_steps(),
        colour::wb_static(),
        colour::wb_ramps(),
        colour::wb_ae_stress(),
        colour::wb_uncalibrated(),
    ] {
        lines.push(line);
    }
    lines.extend(colour::controls());
    lines.extend(colour::tuning());
    lines.extend(mono::rows());
    lines.push(timing());
    println!("| scenario | pass line | measured | PASS or FAIL |");
    println!("|---|---|---|---|");
    for l in &lines {
        let verdict = match l.verdict {
            Some(true) => "PASS",
            Some(false) => "FAIL",
            None => "SKIP",
        };
        // A Markdown table: a cell's own bars escaped, as in the doc.
        let cell = |s: &str| s.replace('|', "\\|");
        println!(
            "| {} | {} | {} | {verdict} |",
            cell(&l.scenario),
            cell(l.pass),
            cell(&l.measured)
        );
    }
    if lines.iter().any(|l| l.verdict == Some(false)) {
        ExitCode::FAILURE
    } else {
        ExitCode::SUCCESS
    }
}
