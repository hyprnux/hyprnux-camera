//! Control pass lines P22, P24-P29, P33-P35: -sensor's `drive` over the
//! capture stream on the fake kernel ([`Rig`]), the simulator's truth as
//! the referee. Each test prints its numbers (`-- --nocapture`).

use hyprnux_camera_stack_sensor::ledger::{Applied, ControlBatch, ControlWrite};
use hyprnux_camera_stack_sensor::sim::{Driver, SimConfig, SplitMix64};
use hyprnux_camera_stack_sensor::units::{Fraction, GainCode, Lines};
use hyprnux_camera_stack_sensor::{Controller, FrameStats, FrameView, Request, Step};

use hyprnux_camera_stack_uapi::subdev::CID_HBLANK;

use super::stream::START;
use crate::controls::{self, CID_ANALOGUE_GAIN, CID_DIGITAL_GAIN, CID_EXPOSURE, CID_VBLANK};
use crate::fake::{rig, Rig, Script, SyncAt};
use crate::kernel::{Errno, ExtControl, Op};

/// Asks for random controls every 1 to `every` frames (SR:15): frame
/// lengths 2500..=4760, exposures up to the frame length (clamped by the
/// scheduler), gains over the whole range.
struct Scripted {
    rng: SplitMix64,
    every: u64,
    wait: u64,
    max_fl: u64,
}

impl Scripted {
    fn new(seed: u64, every: u64) -> Self {
        Self {
            rng: SplitMix64::new(seed),
            every,
            wait: 0,
            max_fl: 4760,
        }
    }

    /// The same at 2500 lines (35 ms, the most starts of frame per second).
    fn at_2500(seed: u64, every: u64) -> Self {
        Self {
            max_fl: 2500,
            ..Self::new(seed, every)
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
struct Out {
    starts: u64,
    landed: u64,
    usable: u64,
    misattributed: u64,
    /// Of those, the frame index was wrong.
    wrong_index: u64,
    calls_done: u64,
    slipped: u64,
    slipped_flagged: u64,
    /// The most fake wake-ups between two starts of frame handed out.
    max_wakes_per_frame: u64,
    controls_failed: bool,
    /// Calls made after the first refusal.
    calls_after_refusal: u64,
}

fn config(seed: u64, frames: u64) -> SimConfig {
    let mut c = rig::sim_config(seed).unwrap();
    c.frames = frames;
    c
}

fn rig_with(script: Script, config: SimConfig) -> Rig {
    Rig::start(script, config, START).unwrap()
}

/// Runs the rig to the end of the simulator.
fn run(rig: &mut Rig, controller: &mut impl Controller) -> Out {
    let mut o = Out::default();
    let mut wakes_at_sof = rig.io.kernel().counters().wakes;
    loop {
        let failed_before = rig.io.counters().failed_calls;
        match rig.step(controller).unwrap() {
            Step::End => break,
            Step::StartOfFrame(_) => {
                let wakes = rig.io.kernel().counters().wakes;
                o.max_wakes_per_frame = o.max_wakes_per_frame.max(wakes - wakes_at_sof);
                wakes_at_sof = wakes;
                o.starts += 1;
            }
            Step::Frame(view) => {
                let Some(view) = view else { continue };
                let (k, truth) = rig.io.last_truth().unwrap();
                o.landed += 1;
                let wrong = view.landing.frame.get() != k || view.controls.state != truth;
                if view.usable {
                    o.usable += 1;
                    o.misattributed += u64::from(wrong);
                    o.wrong_index += u64::from(view.landing.frame.get() != k);
                }
            }
            Step::CallDone(_) => {
                if rig.io.counters().failed_calls > failed_before {
                    continue;
                }
                o.calls_done += 1;
                let call = rig
                    .io
                    .kernel()
                    .with_sim(|s| s.truth().last_call)
                    .flatten()
                    .unwrap();
                let record = rig
                    .control
                    .ledger()
                    .records()
                    .find(|r| r.span.is_some())
                    .copied()
                    .unwrap();
                if call.slipped {
                    o.slipped += 1;
                    o.slipped_flagged += u64::from(!record.certain());
                }
            }
        }
        if rig.io.counters().failed_calls > 0 {
            o.calls_after_refusal = rig.io.counters().calls;
        }
    }
    o.controls_failed = rig.control.controls_failed();
    o
}

fn ext(id: u32, value: i32) -> ExtControl {
    ExtControl::new(id, value)
}

#[test]
fn p24_every_batch_shape_encodes_and_decodes() {
    let height = 2176;
    let values = |c: usize, hi: bool| match c {
        0 => ControlWrite::FrameLength(Lines::new(if hi { 32767 } else { 2500 }).unwrap()),
        1 => ControlWrite::Exposure(Lines::new(if hi { 2496 } else { 4 }).unwrap()),
        _ => ControlWrite::AnalogueGain(GainCode::new(if hi { 1984 } else { 128 }).unwrap()),
    };
    let orders = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let mut shapes = 0;
    for order in orders {
        for len in 1..=3 {
            for hi in [false, true] {
                let mut batch = ControlBatch::new();
                for &c in &order[..len] {
                    batch.push(values(c, hi));
                }
                let encoded = controls::encode(&batch, height);
                assert_eq!(encoded.len(), len);
                for (w, e) in batch.iter().zip(encoded.as_slice()) {
                    let (id, value) = match w {
                        ControlWrite::FrameLength(l) => (CID_VBLANK, l.get() - height),
                        ControlWrite::Exposure(l) => (CID_EXPOSURE, l.get()),
                        ControlWrite::AnalogueGain(g) => (CID_ANALOGUE_GAIN, g.get()),
                        ControlWrite::DigitalGain(g) => (CID_DIGITAL_GAIN, g.get()),
                    };
                    assert_eq!((e.id(), e.value()), (id, value as i32));
                }
                assert_eq!(controls::decode(encoded.as_slice(), height), Some(batch));
                shapes += 1;
            }
        }
    }
    // The digital gain (digital-gain = "unity") encodes and decodes the
    // same; a repeat, a negative value: refused by the fake.
    let mut unity = ControlBatch::new();
    unity.push(ControlWrite::AnalogueGain(GainCode::new(320).unwrap()));
    unity.push(ControlWrite::DigitalGain(GainCode::new(1024).unwrap()));
    let encoded = controls::encode(&unity, height);
    assert_eq!(
        encoded
            .as_slice()
            .iter()
            .map(|e| (e.id(), e.value()))
            .collect::<Vec<_>>(),
        [(CID_ANALOGUE_GAIN, 320), (CID_DIGITAL_GAIN, 1024)]
    );
    assert_eq!(controls::decode(encoded.as_slice(), height), Some(unity));
    let twice = [ext(CID_EXPOSURE, 10), ext(CID_EXPOSURE, 11)];
    assert_eq!(controls::decode(&twice, height), None);
    assert_eq!(controls::decode(&[ext(CID_VBLANK, -1)], height), None);
    println!(
        "P24: {shapes} batch shapes encode (VBLANK = frame length - 2176) and decode the same"
    );
}

#[test]
fn p25_p33_p34_scripted_ae_three_thousand_frames() {
    let mut rig = rig_with(Script::default(), config(1, 3000));
    let k = rig.io.kernel().calls(Op::Dequeue);
    let before = [
        Op::DequeueEvent,
        Op::Dequeue,
        Op::Queue,
        Op::SetControls,
        Op::Arm,
        Op::Wait,
    ]
    .map(|op| rig.io.kernel().calls(op));
    let all_before = rig.io.kernel().all_calls();
    let o = run(&mut rig, &mut Scripted::new(7, 10));
    let io = rig.io.counters();
    let fake = rig.io.kernel().counters();
    let stream = rig.io.stream().counters();
    let after = [
        Op::DequeueEvent,
        Op::Dequeue,
        Op::Queue,
        Op::SetControls,
        Op::Arm,
        Op::Wait,
    ]
    .map(|op| rig.io.kernel().calls(op));
    let d: Vec<u64> = after.iter().zip(before).map(|(a, b)| a - b).collect();
    let others = rig.io.kernel().all_calls() - all_before - d.iter().sum::<u64>();
    println!(
        "P25: {} starts, {} frames landed, {} calls, at most {} per frame, {} started after D (latest {} ns after SOF), {} refused ids",
        o.starts, o.landed, io.calls, io.max_calls_per_frame, io.starts_after_d, io.max_start_offset_ns, fake.bad_controls
    );
    println!(
        "P33: DQEVENT {} DQBUF {} QBUF {} S_EXT_CTRLS {} arms {} waits {} others {}; starts {} captured {} one-shot {} (DQBUF before {k})",
        d[0], d[1], d[2], d[3], d[4], d[5], others, stream.starts_of_frame, stream.captured, stream.one_shot_dequeues
    );
    println!(
        "P34: at most {} wake-ups between two starts of frame, {} in all for {} starts",
        o.max_wakes_per_frame, fake.wakes, o.starts
    );
    assert_eq!(o.starts, 3000);
    assert!(io.max_calls_per_frame <= 1);
    assert_eq!(io.starts_after_d, 0);
    assert_eq!(fake.bad_controls, 0);
    assert_eq!(o.misattributed, 0);
    // P33: per frame one DQEVENT, one DQBUF, one QBUF, one S_EXT_CTRLS
    // per write; a one-shot dequeue adds an arm and a DQBUF.
    assert_eq!(d[0], stream.starts_of_frame);
    assert_eq!(d[1], stream.captured + stream.arms);
    assert_eq!(d[2], stream.captured);
    assert_eq!(d[3], io.calls);
    assert_eq!(d[4], stream.arms);
    assert_eq!(others, 0);
    assert!(o.max_wakes_per_frame <= 2);
    rig.finish().unwrap();
}

#[test]
fn p26_controls_land_on_the_intended_frame() {
    for (share, seeds) in [(0.01, [1, 2, 3]), (0.30, [1, 2, 3])] {
        for seed in seeds {
            let mut c = config(seed, 3000);
            c.late_calls = Some(Fraction::new(share).unwrap());
            let mut rig = rig_with(Script::default(), c);
            let o = run(&mut rig, &mut Scripted::new(seed + 10, 10));
            let landed = 100.0 * (o.calls_done - o.slipped) as f64 / o.calls_done as f64;
            println!(
                "P26: {:.0} % late calls, seed {seed}: {} calls, {:.2} % on issue frame + delay, {} slipped, {} flagged, {} usable frames, {} misattributed, {} lost",
                share * 100.0,
                o.calls_done,
                landed,
                o.slipped,
                o.slipped_flagged,
                o.usable,
                o.misattributed,
                rig.io.stream().starts().lost()
            );
            if share < 0.05 {
                assert!(landed >= 99.0);
            }
            assert_eq!(o.slipped_flagged, o.slipped);
            assert_eq!(o.misattributed, 0);
            rig.finish().unwrap();
        }
    }
}

#[test]
fn p27_control_errors_are_uncertain_and_re_issued() {
    // Alone, all-or-nothing then partial; then two in a row.
    let alone = vec![(10, Errno::IO, 3), (40, Errno::INVAL, 1)];
    let in_row = vec![(10, Errno::IO, 3), (11, Errno::IO, 1)];
    for (name, errors, failed) in [("alone", alone, false), ("two in a row", in_row, true)] {
        let mut rig = rig_with(
            Script {
                control_errors: errors,
                ..Script::default()
            },
            config(1, 300),
        );
        let o = run(&mut rig, &mut Scripted::new(3, 3));
        let io = rig.io.counters();
        let failed_records = rig
            .control
            .ledger()
            .records()
            .filter(|r| !r.certain())
            .count();
        println!(
            "P27 {name}: {} refused, {} calls in all, controls_failed {}, {} starts, {} frames landed, {} misattributed, {failed_records} uncertain records kept",
            io.failed_calls, io.calls, o.controls_failed, o.starts, o.landed, o.misattributed
        );
        assert_eq!(io.failed_calls, 2);
        assert_eq!(o.controls_failed, failed);
        assert_eq!(o.starts, 300);
        assert_eq!(o.misattributed, 0);
        if !failed {
            // Re-issued: calls went on after the second refusal.
            assert!(io.calls > 42);
        } else {
            assert_eq!(io.calls, 12);
        }
        rig.finish().unwrap();
    }
}

/// M9 on the fake kernel: the refusal carries error_idx and count through
/// the seam; refused at validation (error_idx = count, EACCES as the real
/// ov08x40 answers a read-only control) the call leaves no trace in the
/// ledger, refused after a prefix it lands the prefix and doubts only the
/// rest; either way no usable frame is misattributed.
#[test]
fn p27b_a_refused_call_lands_what_the_kernel_wrote() {
    for (name, idx) in [("validation", 3u32), ("after one", 1)] {
        let mut rig = rig_with(
            Script {
                control_errors: vec![(10, Errno::ACCESS, idx)],
                ..Script::default()
            },
            config(1, 300),
        );
        let mut controller = Scripted::new(3, 3);
        // Up to the refused call, then up to its event.
        while rig.io.counters().failed_calls == 0 {
            assert_ne!(rig.step(&mut controller).unwrap(), Step::End);
        }
        while !matches!(rig.step(&mut controller).unwrap(), Step::CallDone(_)) {}
        let record = rig
            .control
            .ledger()
            .records()
            .find(|r| r.failed)
            .copied()
            .unwrap();
        let count = record.batch.len() as u32;
        let applied = Applied::from_error_idx(idx.min(count), count);
        for (position, write) in record.batch.iter().enumerate() {
            let c = write.control();
            let written = matches!(applied, Applied::Prefix(n) if position < n);
            match applied {
                Applied::Nothing => assert_eq!(record.landing(c), None, "{name}"),
                _ => assert_eq!(record.refused(c), !written, "{name} {c:?}"),
            }
            assert_eq!(
                rig.control.ledger().doubtful(c),
                record.refused(c),
                "{name} {c:?}"
            );
        }
        let o = run(&mut rig, &mut controller);
        println!(
            "P27b {name}: batch of {count}, {applied:?}, {} frames landed, {} usable, {} misattributed",
            o.landed, o.usable, o.misattributed
        );
        assert_eq!(rig.io.counters().failed_calls, 1);
        assert!(!o.controls_failed);
        assert_eq!(o.misattributed, 0);
        rig.finish().unwrap();
    }
}

#[test]
fn p28_driver_limits_read_once_the_file_wins() {
    for (name, driver, differs) in [
        ("fixed 4992", Driver::Fixed(Lines::new(4992).unwrap()), true),
        ("follows frame length", Driver::FollowsFrameLength, false),
    ] {
        let mut c = config(1, 1000);
        c.driver = driver;
        let mut rig = rig_with(Script::default(), c);
        let queries = rig.io.kernel().calls(Op::QueryControl);
        let limits = rig.io.stream().driver_limits().unwrap();
        let sensor = rig.sensor.clone();
        let mode = sensor.mode("full").unwrap();
        let diff = limits.differences(&sensor, mode, Lines::new(START.frame_length).unwrap());
        let o = run(&mut rig, &mut Scripted::new(5, 4));
        let truth = rig.io.kernel().with_sim(|s| s.truth().counters).unwrap();
        println!(
            "P28 {name}: {queries} QUERY_EXT_CTRL, exposure max {} -> differences {diff:?}; {} frames, {} dead-zone frames, {} driver clamps",
            limits.exposure.unwrap().maximum, o.starts, truth.dead_zone_frames, truth.driver_clamps
        );
        // EXPOSURE, ANALOGUE_GAIN, VBLANK, then PIXEL_RATE and HBLANK (this
        // driver answers neither: EINVAL, once each).
        assert_eq!(queries, 5);
        assert_eq!(diff.any(), differs);
        assert_eq!(diff.ranges(), differs);
        assert_eq!(diff.exposure_max, differs);
        assert!(!diff.line_time, "no PIXEL_RATE: the file's line time holds");
        assert_eq!(truth.dead_zone_frames, 0);
        assert_eq!(rig.io.kernel().calls(Op::QueryControl), 5);
        rig.finish().unwrap();
    }
}

/// The driver's line time, (width + HBLANK) / PIXEL_RATE, is
/// compared with the file's 14.0 µs (304 714 285 Hz at the OV08X40's 4266
/// pixels a line) with a tolerance of 0.5 %. The file's pixel rate agrees;
/// 320 MHz (13.331 µs, 4.8 % fast) is the difference to log; 0.47 % off is
/// inside the tolerance and 0.57 % off outside it. A control that does not
/// answer leaves the file's line time and no difference.
#[test]
fn p28b_the_drivers_line_time_is_compared_with_the_files() {
    // (name, pixel rate, differs, driver line time in ps)
    let cases = [
        ("the file's 304714285 Hz", 304_714_285, false, 14_000_000),
        ("320 MHz", 320_000_000, true, 13_331_250),
        ("0.47 % slow, inside", 303_300_000, false, 14_065_282),
        ("0.57 % slow, outside", 303_000_000, true, 14_079_208),
    ];
    for (name, rate, differs, ps) in cases {
        let script = Script {
            pixel_rate: Some(rate),
            ..Script::default()
        };
        let mut rig = rig_with(script, config(1, 300));
        let queries = rig.io.kernel().calls(Op::QueryControl);
        let limits = rig.io.stream().driver_limits().unwrap();
        let sensor = rig.sensor.clone();
        let mode = sensor.mode("full").unwrap();
        let width = mode.size().w();
        let diff = limits.differences(&sensor, mode, Lines::new(START.frame_length).unwrap());
        let gap = limits.line_time_gap(mode);
        println!(
            "P28b {name}: {queries} QUERY_EXT_CTRL, line time {:?} ps against the file's {} ps -> {diff:?}, gap {gap:?}",
            limits.line_time_ps(width),
            mode.line_time().ps()
        );
        assert_eq!(queries, 5, "{name}");
        assert_eq!(limits.pixel_rate, Some(rate), "{name}");
        assert_eq!(limits.hblank, Some(410), "{name}");
        assert_eq!(limits.line_time_ps(width), Some(ps), "{name}");
        assert_eq!(diff.line_time, differs, "{name}");
        assert_eq!(gap.is_some(), differs, "{name}");
        assert_eq!(diff.any(), differs, "{name}");
        assert!(!diff.ranges(), "the ranges agree: {name}");
        if let Some(gap) = gap {
            assert_eq!((gap.driver_ps, gap.file_ps), (ps, mode.line_time().ps()));
            assert!(gap.percent().abs() > 0.5, "{name}: {}", gap.percent());
        }
        let o = run(&mut rig, &mut Scripted::new(5, 4));
        assert_eq!(o.misattributed, 0, "{name}");
        rig.finish().unwrap();
    }
    // 320 MHz is faster than the file: a negative gap of about -4.8 %.
    let script = Script {
        pixel_rate: Some(320_000_000),
        ..Script::default()
    };
    let rig = rig_with(script, config(1, 10));
    let limits = rig.io.stream().driver_limits().unwrap();
    let sensor = rig.sensor.clone();
    let gap = limits
        .line_time_gap(sensor.mode("full").unwrap())
        .unwrap()
        .percent();
    println!("P28b 320 MHz: the driver's line time is {gap:.2} % of the file's off");
    assert!((gap + 4.78).abs() < 0.01, "{gap}");

    // One of the two terms missing (EINVAL) or not answering (EBUSY twice):
    // the file's line time holds, nothing to log.
    for (name, errno, queries) in [
        ("HBLANK EINVAL", Errno::INVAL, 5),
        ("HBLANK EBUSY", Errno::BUSY, 6),
    ] {
        let script = Script {
            pixel_rate: Some(320_000_000),
            query_errors: vec![(CID_HBLANK, errno, u32::MAX)],
            ..Script::default()
        };
        let rig = rig_with(script, config(1, 10));
        let asked = rig.io.kernel().calls(Op::QueryControl);
        let limits = rig.io.stream().driver_limits().unwrap();
        let sensor = rig.sensor.clone();
        let mode = sensor.mode("full").unwrap();
        println!(
            "P28b {name}: {asked} QUERY_EXT_CTRL, line time {:?}",
            limits.line_time_ps(mode.size().w())
        );
        assert_eq!(asked, queries, "{name}");
        assert_eq!(
            (limits.pixel_rate, limits.hblank),
            (Some(320_000_000), None),
            "{name}"
        );
        assert_eq!(limits.line_time_ps(mode.size().w()), None, "{name}");
        assert!(limits.line_time_gap(mode).is_none(), "{name}");
        assert!(
            !limits
                .differences(&sensor, mode, Lines::new(START.frame_length).unwrap())
                .any(),
            "{name}"
        );
    }
}

/// Runs the rig to the end; the distinct (frame length, exposure, gain)
/// values the simulator ran, as the truth of each landed frame gives them.
fn ran(rig: &mut Rig, controller: &mut impl Controller) -> [usize; 3] {
    let mut seen: [Vec<u32>; 3] = Default::default();
    loop {
        match rig.step(controller).unwrap() {
            Step::End => break,
            Step::Frame(Some(_)) => {
                let (_, truth) = rig.io.last_truth().unwrap();
                let values = [
                    truth.frame_length.get(),
                    truth.exposure.get(),
                    truth.analogue_gain.get(),
                ];
                for (seen, value) in seen.iter_mut().zip(values) {
                    if !seen.contains(&value) {
                        seen.push(value);
                    }
                }
            }
            _ => {}
        }
    }
    seen.map(|s| s.len())
}

/// N2: a refused QUERY_EXT_CTRL of EXPOSURE is judged by its errno.
/// EINVAL and ENOTTY are permanent: the control is absent and no write
/// names it (the simulator keeps the warm exposure). A passing error is
/// asked again once: answered then, the range is read; refused again, the
/// control is unread and still written, so the simulator runs the
/// exposures asked. ENODEV refuses the start.
#[test]
fn n2_a_refused_control_query_is_judged_by_its_errno() {
    // (case, errno, queries answered so, read, unread, absent, queries):
    // the queries count the five reads, PIXEL_RATE and HBLANK (EINVAL, once
    // each) after EXPOSURE, ANALOGUE_GAIN and VBLANK.
    let cases = [
        ("EINVAL", Errno::INVAL, u32::MAX, false, None, true, 5),
        ("ENOTTY", Errno::NOTTY, u32::MAX, false, None, true, 5),
        ("EBUSY once", Errno::BUSY, 1, true, None, false, 6),
        (
            "EBUSY always",
            Errno::BUSY,
            u32::MAX,
            false,
            Some(Errno::BUSY),
            false,
            6,
        ),
        (
            "EIO always",
            Errno::IO,
            u32::MAX,
            false,
            Some(Errno::IO),
            false,
            6,
        ),
    ];
    for (name, errno, times, read, unread, absent, queries) in cases {
        let script = Script {
            query_errors: vec![(CID_EXPOSURE, errno, times)],
            ..Script::default()
        };
        let mut rig = rig_with(script, config(1, 300));
        let limits = rig.io.stream().driver_limits().unwrap();
        let asked = rig.io.kernel().calls(Op::QueryControl);
        let [fl, exposures, gains] = ran(&mut rig, &mut Scripted::new(5, 3));
        let io = rig.io.counters();
        let fake = rig.io.kernel().counters();
        println!(
            "N2 {name}: {asked} QUERY_EXT_CTRL, exposure read {}, unread {:?}, absent {}; the simulator ran {fl} frame lengths, {exposures} exposures, {gains} gains; {} calls, {} refused, {} refused ids",
            limits.exposure.is_some(),
            limits.unread.exposure,
            limits.lacks(CID_EXPOSURE),
            io.calls,
            io.failed_calls,
            fake.bad_controls
        );
        assert_eq!(limits.exposure.is_some(), read, "{name}");
        assert_eq!(limits.unread.exposure, unread, "{name}");
        assert_eq!(limits.lacks(CID_EXPOSURE), absent, "{name}");
        assert!(
            limits.analogue_gain.is_some() && limits.vblank.is_some(),
            "{name}"
        );
        assert_eq!(asked, queries, "{name}");
        // Absent: never written; otherwise driven.
        assert_eq!(exposures == 1, absent, "{name}");
        assert!(fl > 1 && gains > 1, "{name}");
        assert_eq!((io.failed_calls, fake.bad_controls), (0, 0), "{name}");
        rig.finish().unwrap();
    }
    let gone = Script {
        query_errors: vec![(CID_EXPOSURE, Errno::NODEV, u32::MAX)],
        ..Script::default()
    };
    let refused = Rig::start(gone, config(1, 10), START).err();
    println!("N2 ENODEV: the start refused: {refused:?}");
    assert!(refused.is_some());
}

/// N2 (a) and (b): EXPOSURE unread (EIO on every query) and refused in
/// every write that names it. Its own call is refused once, in the warm
/// start: the start goes on with the frame length and gain written, the
/// refusal is given once, and the exposure is no longer written. The
/// stream then drives the frame length and the gain on every batch with
/// no refusal, and the scheduler never gives up the controls.
#[test]
fn n2_an_unread_control_never_holds_the_others_back() {
    let script = Script {
        query_errors: vec![(CID_EXPOSURE, Errno::IO, u32::MAX)],
        refused_controls: vec![(CID_EXPOSURE, Errno::IO)],
        ..Script::default()
    };
    let mut rig = rig_with(script, config(1, 300));
    let warm = rig.io.kernel().warm().unwrap();
    let given_up = rig.io.stream_mut().take_given_up();
    let again = rig.io.stream_mut().take_given_up();
    let limits = rig.io.stream().driver_limits().unwrap();
    let [fl, exposures, gains] = ran(&mut rig, &mut Scripted::new(5, 3));
    let io = rig.io.counters();
    let fake = rig.io.kernel().counters();
    let later = rig.io.stream_mut().take_given_up();
    println!(
        "N2 (a)(b): warm batch written {warm:?}; given up {given_up:?}, then {again:?} and {later:?} after {} calls; the simulator ran {fl} frame lengths, {exposures} exposures, {gains} gains; {} refused calls, {} refusals by the fake, controls_failed {}",
        io.calls,
        io.failed_calls,
        fake.control_refusals,
        rig.control.controls_failed()
    );
    let want = controls::batch_of(&rig.control.wanted());
    assert_eq!(warm.len(), 2);
    assert!(warm
        .iter()
        .all(|w| want.iter().any(|v| v.control() == w.control())));
    assert!(matches!(given_up, Some((CID_EXPOSURE, e)) if e.errno == Errno::IO));
    assert_eq!((again, later), (None, None));
    assert!(limits.lacks(CID_EXPOSURE));
    assert_eq!(exposures, 1);
    assert!(fl > 1 && gains > 1);
    assert!(io.calls > 20);
    assert_eq!((io.failed_calls, fake.control_refusals), (0, 1));
    assert!(!rig.control.controls_failed());
    rig.finish().unwrap();
}

#[test]
fn p29_one_warm_start_write_before_streamon() {
    let mut rig = rig_with(Script::default(), config(1, 100));
    let fake = rig.io.kernel().counters();
    let warm = rig.io.kernel().warm().unwrap();
    let want = controls::batch_of(&rig.control.wanted());
    println!(
        "P29: {} S_EXT_CTRLS before STREAMON carrying {warm:?}; {} between STREAMON and the first SOF",
        fake.warm_calls, fake.early_calls
    );
    assert_eq!(fake.warm_calls, 1);
    assert_eq!(warm, want);
    run(&mut rig, &mut Scripted::new(1, 2));
    let fake = rig.io.kernel().counters();
    assert_eq!((fake.warm_calls, fake.early_calls), (1, 0));
    rig.finish().unwrap();
}

#[test]
fn p22_shallow_event_queue_and_a_hundred_ms_call() {
    // Depth 2 as the spec says: a 100 ms call spans at most two starts of
    // frame at 35 ms, so the queue cannot overflow; depth 1 makes it.
    for depth in [2, 1] {
        let mut c = config(1, 300);
        c.late_calls = Some(Fraction::new(0.02).unwrap());
        c.late_call_ns = (100_000_000, 100_000_001);
        let mut rig = rig_with(
            Script {
                event_depth: Some(depth),
                ..Script::default()
            },
            c,
        );
        let o = run(&mut rig, &mut Scripted::at_2500(9, 2));
        let fake = rig.io.kernel().counters();
        let io = rig.io.counters();
        let starts = rig.io.stream().starts();
        let late = rig.io.kernel().with_sim(|s| s.truth().counters).unwrap();
        println!(
            "P22 depth {depth}: {} starts handed out, {} events dropped by the queue, {} lost counted, {} starved buffers, {} frames landed, {} calls ({} slipped), {} started after D, {} misattributed",
            o.starts, fake.events_dropped, starts.lost(), fake.starved, o.landed, io.calls, late.slipped_calls, io.starts_after_d, o.misattributed
        );
        assert!(late.slipped_calls > 0);
        if depth == 1 {
            assert!(fake.events_dropped > 0);
        }
        assert_eq!(starts.lost(), fake.events_dropped);
        assert_eq!(o.starts + fake.events_dropped, 300);
        assert_eq!(fake.starved, 0);
        assert_eq!(io.starts_after_d, 0);
        assert_eq!(o.misattributed, 0);
        rig.finish().unwrap();
    }
}

#[test]
fn p35_same_seed_same_control_trace() {
    let hash = |seed: u64| {
        let mut rig = rig_with(Script::default(), config(seed, 300));
        run(&mut rig, &mut Scripted::new(seed, 5));
        let h = rig.io.kernel().call_hash();
        rig.finish().unwrap();
        h
    };
    let (a, b, c) = (hash(1), hash(1), hash(2));
    println!("P35 with controls: seed 1 {a:#018x} twice {b:#018x}; seed 2 {c:#018x}");
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn p23_no_frame_sync_windows_open_at_dequeue() {
    let mut rig = rig_with(
        Script {
            sync_at: SyncAt::Nowhere,
            ..Script::default()
        },
        config(1, 300),
    );
    assert_eq!(rig.io.stream().sync_source(), None);
    let o = run(&mut rig, &mut Scripted::new(4, 3));
    let fake = rig.io.kernel().counters();
    let control = rig.control.counters();
    let lost = rig.control.clock().counters().lost;
    println!(
        "P23: {} starts from buffers, {} frames landed, {} lost, {} starved, {} calls, {} uncertain, {} deferred, {} usable frames, {} misattributed ({} by frame index)",
        o.starts, o.landed, lost, fake.starved, control.calls, control.uncertain, control.deferred, o.usable, o.misattributed, o.wrong_index
    );
    assert_eq!(o.starts, 300);
    assert_eq!((lost, fake.starved), (0, 0));
    assert!(control.calls > 0);
    assert_eq!(control.uncertain, control.calls);
    assert_eq!(o.misattributed, 0);
    rig.finish().unwrap();
}
