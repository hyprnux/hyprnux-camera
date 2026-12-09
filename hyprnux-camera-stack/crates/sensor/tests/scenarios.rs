//! The stage-4 simulator rows that need no exposure loop (design, Stage 4,
//! "First: the closed-loop AE simulator"), with a scripted controller in
//! place of the AE:
//!
//! - 30 silent drops in 3000 frames: 0 misattributed confident frames, at
//!   most 2 skipped statistics frames per drop;
//! - late and split writes (+25 to +34 ms, no group hold): every split
//!   avoided or flagged;
//! - dead zone, driver maximum mocked at 2496 and 4992: 0 commands with
//!   exposure > frame length − 4;
//! - the simulator is deterministic: one seed, one trace, byte for byte;
//! - the signal follows the exposure at full window, and a saturating sensor
//!   stops at frame length − margin.
//!
//! Each test prints its numbers (`cargo test -- --nocapture`).

// A test unwraps freely (clippy.toml), its helpers included.
#![allow(clippy::unwrap_used)]

use std::path::Path;

use hyprnux_camera_stack_sensor::calib::{ChromaRatio, Locus, LocusPoint, Mired};
use hyprnux_camera_stack_sensor::io::Step;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::sim::{
    Driver, FlickerHz, Scene, SimConfig, SimSensor, SplitMix64,
};
use hyprnux_camera_stack_sensor::units::{Fraction, GainCode, Lines, Positive, Timestamp};
use hyprnux_camera_stack_sensor::{
    drive, Controller, FrameStats, FrameView, Request, SensorControl, SensorDescription,
    SensorEvent, SensorIo,
};

const SENSOR: &[u8] = include_bytes!("../../../data/sensors/ov08x40.yaml");

fn sensor() -> SensorDescription {
    SensorDescription::from_yaml(Path::new("ov08x40.yaml"), SENSOR).unwrap()
}

const START: Request = Request {
    frame_length: 2500,
    exposure: 1200,
    analogue_gain: 256,
};

/// Asks for random controls every 1 to `every` frames: frame lengths in
/// 2500..=`max_fl` (4760 = the AE's L_max at 15 fps), exposures up to the
/// frame length (the scheduler clamps them), gains over the whole range.
struct Scripted {
    rng: SplitMix64,
    every: u64,
    max_fl: u64,
    wait: u64,
}

impl Scripted {
    fn new(seed: u64, every: u64) -> Scripted {
        Scripted {
            rng: SplitMix64::new(seed),
            every,
            max_fl: 4760,
            wait: 0,
        }
    }
}

impl Controller for Scripted {
    fn on_frame(&mut self, _: &FrameView, _: &FrameStats) -> Option<Request> {
        if self.wait > 0 {
            self.wait -= 1;
            return None;
        }
        self.wait = self.rng.range(0, self.every - 1);
        let fl = self.rng.range(2500, self.max_fl);
        Some(Request {
            frame_length: fl as u32,
            exposure: self.rng.range(4, fl) as u32,
            analogue_gain: self.rng.range(128, 1984) as u32,
        })
    }
}

#[derive(Debug, Default)]
struct Outcome {
    frames: u64,
    landed: u64,
    usable: u64,
    misattributed: u64,
    skipped: u64,
    lost: u64,
    calls: u64,
    slipped: u64,
    slipped_flagged: u64,
    uncertain: u64,
    deferred: u64,
    started_after_d: u64,
    issue_mismatch: u64,
    dead_zone_frames: u64,
    driver_clamps: u64,
    dropped: u64,
}

fn run(config: SimConfig, scene: Scene, controller: &mut impl Controller) -> Outcome {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let mut control = SensorControl::new(&sensor, &mode, START);
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = sim.new_stats().unwrap();
    let mut o = Outcome::default();
    loop {
        match drive(&mut sim, &mut control, controller, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(view) => {
                let Some(view) = view else { continue };
                let (k, truth) = sim.truth().last_frame.unwrap();
                o.landed += 1;
                let wrong = view.landing.frame.get() != k || view.controls.state != truth;
                if view.usable {
                    o.usable += 1;
                    o.misattributed += u64::from(wrong);
                }
                o.skipped += u64::from(!view.landing.stats_usable);
            }
            Step::CallDone(_) => {
                let call = sim.truth().last_call.unwrap();
                let record = control
                    .ledger()
                    .records()
                    .find(|r| r.span.is_some())
                    .copied()
                    .unwrap();
                o.issue_mismatch += u64::from(record.issue.get() != call.issue);
                if call.slipped {
                    o.slipped += 1;
                    o.slipped_flagged += u64::from(!record.certain());
                }
                // D = half the period of the issue frame.
                let fl = control.ledger().state_at(record.issue).state.frame_length;
                let d_ns = 14_000 * u64::from(fl.get()) / 2;
                let start = record.span.unwrap().start;
                o.started_after_d += u64::from(start > record.sof.plus_ns(d_ns));
            }
            Step::StartOfFrame(_) => {}
        }
    }
    let t = sim.truth().counters;
    let c = control.counters();
    o.frames = t.frames;
    o.calls = c.calls;
    o.uncertain = c.uncertain;
    o.deferred = c.deferred;
    o.lost = control.clock().counters().lost;
    o.dead_zone_frames = t.dead_zone_frames;
    o.driver_clamps = t.driver_clamps;
    o.dropped = t.dropped;
    o
}

fn scene() -> Scene {
    Scene::new(Positive::new(0.08).unwrap())
}

fn mode_config(seed: u64) -> SimConfig {
    SimConfig::new(&sensor().modes()[0], seed).unwrap()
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

#[test]
fn thirty_silent_drops_in_3000_frames() {
    for seed in [1, 2, 3] {
        let mut config = mode_config(seed);
        config.drops = drops(seed + 100, 30);
        let o = run(config, scene(), &mut Scripted::new(seed, 10));
        println!("drops seed {seed}: {o:?}");
        assert_eq!(o.frames, 3000);
        assert_eq!(o.dropped, 30);
        assert_eq!(o.lost, 30);
        assert_eq!(o.landed, 2970);
        assert_eq!(o.misattributed, 0, "misattributed confident frames");
        assert!(o.skipped <= 2 * 30, "skipped {} > 2 per drop", o.skipped);
        assert_eq!(o.issue_mismatch, 0);
    }
}

#[test]
fn late_and_split_writes_are_avoided_or_flagged() {
    for seed in [11, 12, 13] {
        let mut config = mode_config(seed);
        config.late_calls = Some(Fraction::new(0.3).unwrap());
        config.late_dispatch = Some(Fraction::new(0.1).unwrap());
        let o = run(config, scene(), &mut Scripted::new(seed, 2));
        println!("late seed {seed}: {o:?}");
        assert!(o.slipped > 0, "the run must split some calls");
        assert_eq!(o.slipped_flagged, o.slipped, "an unflagged split");
        assert_eq!(o.started_after_d, 0, "a call started after D");
        assert!(o.deferred > 0, "the run must defer some batches");
        assert_eq!(o.misattributed, 0, "misattributed confident frames");
        assert_eq!(o.issue_mismatch, 0);
    }
}

#[test]
fn the_dead_zone_is_never_entered() {
    let fix_b = Driver::FollowsFrameLength;
    let unpatched = Driver::Fixed(Lines::new(4992).unwrap());
    for (name, driver) in [("2496 (fix B)", fix_b), ("4992 (unpatched)", unpatched)] {
        for seed in [21, 22] {
            let mut config = mode_config(seed);
            config.driver = driver;
            config.late_calls = Some(Fraction::new(0.2).unwrap());
            config.drops = drops(seed + 100, 30);
            let o = run(config, scene(), &mut Scripted::new(seed, 3));
            println!("dead zone {name} seed {seed}: {o:?}");
            assert!(o.calls > 1000, "the run must move the controls");
            assert_eq!(
                o.dead_zone_frames, 0,
                "frames with exposure > frame length - 4"
            );
            assert_eq!(o.driver_clamps, 0, "exposure writes the driver clamped");
            assert_eq!(o.misattributed, 0);
        }
    }
}

/// A trace of every event and every statistic, as bytes.
fn trace(seed: u64) -> Vec<u8> {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let mut config = SimConfig::new(&mode, seed).unwrap();
    config.frames = 600;
    config.late_calls = Some(Fraction::new(0.2).unwrap());
    config.drops = vec![50, 51, 300];
    let scene = scene()
        .step(60, Positive::new(4.0).unwrap())
        .step(120, Positive::new(0.25).unwrap())
        .step(180, Positive::new(16.0).unwrap())
        .step(240, Positive::new(1.0 / 16.0).unwrap())
        .ramp(300, 120, 0.05)
        .unwrap()
        .flicker(FlickerHz::Hz100, Fraction::new(0.05).unwrap())
        .moving();
    let mut control = SensorControl::new(&sensor, &mode, START);
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = sim.new_stats().unwrap();
    let mut ctl = Scripted::new(seed, 5);
    let mut out = Vec::new();
    let ts = |out: &mut Vec<u8>, t: Timestamp| out.extend_from_slice(&t.ns().to_le_bytes());
    loop {
        let event = sim.next_event(&mut stats).unwrap();
        match event {
            SensorEvent::End => break,
            SensorEvent::StartOfFrame(t) => {
                out.push(0);
                ts(&mut out, t);
                if let Some(b) = control.on_start_of_frame(t, sim.now()) {
                    sim.submit(b).unwrap();
                }
            }
            SensorEvent::Frame(t) => {
                out.push(1);
                ts(&mut out, t);
                for z in stats.zones() {
                    for s in z.sums {
                        out.extend_from_slice(&s.to_le_bytes());
                    }
                    out.extend_from_slice(&z.clipped.to_le_bytes());
                    out.extend_from_slice(&z.max.to_le_bytes());
                }
                for h in stats.histogram {
                    out.extend_from_slice(&h.to_le_bytes());
                }
                for r in stats.rows() {
                    out.extend_from_slice(&r.to_le_bytes());
                }
                if let Some(view) = control.on_frame(t) {
                    if let Some(r) = ctl.on_frame(&view, &stats) {
                        control.request(r);
                    }
                }
            }
            SensorEvent::CallDone(span) => {
                out.push(2);
                ts(&mut out, span.start);
                ts(&mut out, span.end);
                if let Some(b) = control.on_call_done(span, sim.now()) {
                    sim.submit(b).unwrap();
                }
            }
            // The simulator's calls never fail.
            SensorEvent::CallFailed(span, applied) => control.on_call_failed(span, applied),
        }
    }
    out
}

fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    })
}

#[test]
fn one_seed_gives_one_trace_byte_for_byte() {
    let a = trace(7);
    let b = trace(7);
    let c = trace(8);
    println!(
        "trace: {} bytes, fnv1a {:016x} twice; seed 8: {} bytes, fnv1a {:016x}",
        a.len(),
        fnv1a(&a),
        c.len(),
        fnv1a(&c)
    );
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn flicker_shows_in_the_row_profile_at_its_frequency() {
    // 3 ms exposure (214 lines), 5 % at 100 Hz: the row profile's
    // modulation, over a 10 ms light period, is about 5 % × sinc.
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let last_rows = |scene: Scene| {
        let mut config = SimConfig::new(&mode, 5).unwrap();
        config.frames = 3;
        let start = Request {
            frame_length: 2500,
            exposure: 214,
            analogue_gain: 128,
        };
        let control = SensorControl::new(&sensor, &mode, start);
        let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
        let mut stats = sim.new_stats().unwrap();
        while sim.next_event(&mut stats).unwrap() != SensorEvent::End {}
        stats.rows().to_vec()
    };
    let steady = Scene::new(Positive::new(2.0).unwrap());
    let flicker = steady
        .clone()
        .flicker(FlickerHz::Hz100, Fraction::new(0.05).unwrap());
    // The steady run's rows divide out the scene's texture.
    let (rows, base) = (last_rows(flicker), last_rows(steady));
    // One light period = 10 ms = 714.29 lines = 357.14 quad rows.
    let w = std::f64::consts::TAU / 357.14;
    let (mut re, mut im) = (0.0, 0.0);
    for (i, (&r, &b)) in rows.iter().zip(&base).enumerate() {
        let v = f64::from(r) / f64::from(b) - 1.0;
        re += v * (w * i as f64).cos();
        im += v * (w * i as f64).sin();
    }
    let amplitude = 2.0 * (re * re + im * im).sqrt() / rows.len() as f64;
    // sinc(π·3 ms/10 ms) = 0.858: 5 % → 4.3 %.
    println!("flicker amplitude in the row profile: {amplitude:.4}");
    assert!((amplitude - 0.0429).abs() < 0.005, "amplitude {amplitude}");
}

/// Keeps the controls.
struct Hold;

impl Controller for Hold {
    fn on_frame(&mut self, _: &FrameView, _: &FrameStats) -> Option<Request> {
        None
    }
}

#[test]
fn the_light_colour_shows_in_the_zones() {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let point = |m: f64, r: f64, b: f64| LocusPoint {
        mired: Mired::new(m).unwrap(),
        r: ChromaRatio::new(r).unwrap(),
        b: ChromaRatio::new(b).unwrap(),
    };
    let locus = Locus::try_from(vec![
        point(154.0, 0.48, 0.72),
        point(222.0, 0.58, 0.57),
        point(351.0, 0.78, 0.38),
    ])
    .unwrap();
    let mut config = mode_config(3);
    config.frames = 120;
    let scene = scene()
        .lit(locus, Mired::new(351.0).unwrap())
        .white_step(40, Mired::new(154.0).unwrap())
        .unwrap()
        .white_ramp(80, 30, Mired::new(222.0).unwrap())
        .unwrap()
        .colourful(Fraction::new(0.3).unwrap());
    let truth = scene.clone();
    assert_eq!(truth.mired_at(39), Some(351.0));
    assert_eq!(truth.mired_at(40), Some(154.0));
    assert_eq!(truth.mired_at(95), Some(154.0 + 68.0 * 15.0 / 30.0));
    assert_eq!(truth.mired_at(119), Some(222.0));
    let mut control = SensorControl::new(&sensor, &mode, START);
    let mut sim = SimSensor::new(&sensor, &mode, config, scene, control.wanted()).unwrap();
    let mut stats = sim.new_stats().unwrap();
    let (mut grey, mut zones) = (0usize, 0usize);
    loop {
        match drive(&mut sim, &mut control, &mut Hold, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(_)) => {
                let (k, _) = sim.truth().last_frame.unwrap();
                let w = truth.white_at(k);
                for z in stats.zones() {
                    let g = 0.5 * (z.mean_dn(1) + z.mean_dn(2));
                    let (r, b) = (z.mean_dn(0) / g, z.mean_dn(3) / g);
                    zones += 1;
                    grey +=
                        usize::from((r / w[0] - 1.0).abs() < 0.01 && (b / w[3] - 1.0).abs() < 0.01);
                }
            }
            _ => {}
        }
    }
    let share = grey as f64 / zones as f64;
    println!("light colour: {grey} of {zones} zone readings grey within 1 % ({share:.3})");
    // 30 % of zones coloured; the others carry the light's colour.
    assert!((0.6..0.8).contains(&share), "{share}");
}

/// Every landing, every settled call and the counters of one run.
type OrderRun = (
    Vec<FrameView>,
    Vec<hyprnux_camera_stack_sensor::ledger::WriteRecord>,
    hyprnux_camera_stack_sensor::scheduler::ControlCounters,
);

fn order_run(seed: u64, frame_after_next_sof: bool) -> OrderRun {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    let mut config = mode_config(seed);
    config.frame_after_next_sof = frame_after_next_sof;
    config.late_calls = Some(Fraction::new(0.01).unwrap());
    config.drops = drops(seed + 100, 30);
    let mut control = SensorControl::new(&sensor, &mode, START);
    let mut sim = SimSensor::new(&sensor, &mode, config, scene(), control.wanted()).unwrap();
    let mut stats = sim.new_stats().unwrap();
    let mut controller = Scripted::new(seed, 10);
    let (mut views, mut calls) = (Vec::new(), Vec::new());
    loop {
        match drive(&mut sim, &mut control, &mut controller, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(view) => views.extend(view),
            Step::CallDone(_) => {
                let settled = control.ledger().records().find(|r| r.span.is_some());
                calls.push(*settled.unwrap());
            }
            Step::StartOfFrame(_) => {}
        }
    }
    (views, calls, control.counters())
}

/// P30: one seed gives the same landings, the same calls (issue frame,
/// start of frame, batch, span, slip, landing frames) and the same counters
/// whether each frame's buffer comes before or after the next start of
/// frame, with 30 drops and 1 % late calls.
#[test]
fn a_frame_after_the_next_start_of_frame_changes_nothing() {
    for seed in [1, 2, 3] {
        let (views, calls, counters) = order_run(seed, false);
        let (views_after, calls_after, counters_after) = order_run(seed, true);
        println!(
            "order seed {seed}: {} landings, {} calls, {counters:?}",
            views.len(),
            calls.len()
        );
        assert_eq!(views.len(), 2970);
        assert!(calls.len() > 300, "the run must write");
        assert_eq!(views, views_after, "landings");
        assert_eq!(calls, calls_after, "calls");
        assert_eq!(counters, counters_after, "counters");
    }
}

/// The mean signal, in DN over every channel of every zone, of the frames of
/// a run that holds `exposure` at `frame_length` (gain x1) from the first
/// frame to the last, and the frames that sat in the dead zone. The controls
/// go into the simulator as they are: the scheduler would refuse an exposure
/// above the frame length, and the point is to see what the sensor does
/// with one.
fn held_signal(mut config: SimConfig, frame_length: u32, exposure: u32) -> (f64, u64) {
    let sensor = sensor();
    let mode = sensor.modes()[0].clone();
    config.frames = 12;
    // The full window: x 2, y 0, 3852 x 2176, the sensor file's active area.
    let window = config.window;
    assert_eq!(
        (window.x(), window.y(), window.w(), window.h()),
        (2, 0, 3852, 2176)
    );
    let mut control = SensorControl::new(&sensor, &mode, START);
    let initial = ControlState {
        frame_length: Lines::new(frame_length).unwrap(),
        exposure: Lines::new(exposure).unwrap(),
        analogue_gain: GainCode::new(128).unwrap(),
        ..control.wanted()
    };
    let mut sim = SimSensor::new(&sensor, &mode, config, scene(), initial).unwrap();
    let mut stats = sim.new_stats().unwrap();
    let (mut sum, mut readings) = (0.0, 0u32);
    loop {
        match drive(&mut sim, &mut control, &mut Hold, &mut stats).unwrap() {
            Step::End => break,
            Step::Frame(Some(_)) => {
                for z in stats.zones() {
                    for channel in 0..4 {
                        sum += z.mean_dn(channel);
                        readings += 1;
                    }
                }
            }
            _ => {}
        }
    }
    assert!(readings > 0, "the run must read some frames");
    (
        sum / f64::from(readings),
        sim.truth().counters.dead_zone_frames,
    )
}

/// At full window and a fixed gain the signal follows the
/// exposure register, with the saturation off and on (below the cap it makes
/// no difference): 1248 → 2496 lines doubles it, 2496 → 1248 halves it.
#[test]
fn the_exposure_doubles_the_signal_at_full_window() {
    for saturating in [false, true] {
        let mut config = mode_config(5);
        config.saturating = saturating;
        let (half, _) = held_signal(config.clone(), 2500, 1248);
        let (full, zone) = held_signal(config, 2500, 2496);
        let up = full / half;
        let down = half / full;
        println!(
            "signal (saturating {saturating}): 1248 lines {half:.2} DN, 2496 lines {full:.2} DN, \
             x{up:.4} up, x{down:.4} down"
        );
        assert_eq!(zone, 0, "2496 lines at 2500 is not the dead zone");
        assert!(
            (up - 2.0).abs() < 0.04,
            "1248 -> 2496: x{up}, wanted x2 +-2 %"
        );
        assert!(
            (down - 0.5).abs() < 0.01,
            "2496 -> 1248: x{down}, wanted x0.5 +-2 %"
        );
    }
}

/// With the saturation on, the card's dead zone shows up in
/// the signal: 2500 → 4992 lines at a 2500-line frame changes nothing (ratio
/// 1.0), and both equal the signal at the 2496 cap. With it off (the default)
/// the signal still follows the register, as it did before the option.
#[test]
fn a_saturating_sensor_stops_at_frame_length_minus_margin() {
    let unpatched = Driver::Fixed(Lines::new(4992).unwrap());
    let mut saturating = mode_config(6);
    saturating.driver = unpatched;
    saturating.saturating = true;
    let (cap, zone_cap) = held_signal(saturating.clone(), 2500, 2496);
    let (at_2500, zone_2500) = held_signal(saturating.clone(), 2500, 2500);
    let (at_4992, zone_4992) = held_signal(saturating, 2500, 4992);
    let ratio = at_4992 / at_2500;
    println!(
        "saturating: cap 2496 {cap:.2} DN, 2500 {at_2500:.2} DN, 4992 {at_4992:.2} DN, \
         ratio {ratio:.4}; dead-zone frames {zone_cap}, {zone_2500}, {zone_4992}"
    );
    assert!(
        (ratio - 1.0).abs() < 0.02,
        "2500 -> 4992: x{ratio}, wanted x1"
    );
    assert!(
        (at_4992 / cap - 1.0).abs() < 0.02,
        "4992 against the 2496 cap: {at_4992} against {cap}"
    );
    assert_eq!(zone_cap, 0);
    assert!(zone_2500 > 0 && zone_4992 > 0, "the counters stay");

    // Default: no saturation, the register is the signal.
    let mut plain = mode_config(6);
    plain.driver = unpatched;
    assert!(!plain.saturating, "the default is today's behaviour");
    let (plain_cap, _) = held_signal(plain.clone(), 2500, 2496);
    let (plain_4992, _) = held_signal(plain, 2500, 4992);
    let plain_ratio = plain_4992 / plain_cap;
    println!("not saturating: 4992 / 2496 = x{plain_ratio:.4}");
    assert!(
        (plain_ratio - 4992.0 / 2496.0).abs() < 0.04,
        "x{plain_ratio}, wanted x2"
    );
}
