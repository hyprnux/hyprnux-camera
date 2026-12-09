//! Stream pass lines P10-P21 and P35 (stream part): the fake kernel driven
//! by the sensor simulator, the GPU stand-in at 2.2 ms. Each test prints
//! its numbers (`cargo test -- --nocapture`).

use std::path::Path as FsPath;

use hyprnux_camera_stack_sensor::clock::Constant;
use hyprnux_camera_stack_sensor::ledger::ControlBatch;
use hyprnux_camera_stack_sensor::sim::{Scene, SimConfig, SimSensor};
use hyprnux_camera_stack_sensor::units::{Lines, Positive};
use hyprnux_camera_stack_sensor::{FrameClock, Request, SensorControl, SensorDescription};
use hyprnux_camera_stack_uapi::video::{BUF_FLAG_TIMESTAMP_MONOTONIC, BUF_FLAG_TSTAMP_SRC_SOE};

use super::{catalog, full, platform, SENSOR};
use crate::events::SyncSource;
use crate::fake::{
    Event, FakeGraph, FakeKernel, Gone, Handle, Script, SyncAt, GPU_NS, GPU_TOKEN, MEDIA_DEV,
    READOUT_NS,
};
use crate::graph::{self, Want};
use crate::kernel::{Done, Errno, Kernel, Op, Ready, Timestamp, Topology};
use crate::stream::{
    Lane, Outcome, Outcomes, Stamps, StartError, StopReason, Stream, StreamConfig,
};
use crate::trace::Trace;

const EVENTS: u64 = 1;
const CAPTURE: u64 = 2;
/// 2500 lines of 14 µs.
const PERIOD_NS: u64 = 35_000_000;

pub(crate) fn sensor() -> SensorDescription {
    SensorDescription::from_yaml(FsPath::new("ov08x40.yaml"), SENSOR.as_bytes()).unwrap()
}

pub(crate) const START: Request = Request {
    frame_length: 2500,
    exposure: 1200,
    analogue_gain: 256,
};

/// A simulator config for `frames` frames with `drops`.
pub(crate) fn sim_config(seed: u64, frames: u64, drops: Vec<u64>) -> SimConfig {
    let d = sensor();
    let mode = d.mode("full").unwrap();
    let mut config = SimConfig::new(mode, seed).unwrap();
    config.frames = frames;
    config.drops = drops;
    config
}

pub(crate) fn sim_with(config: SimConfig) -> SimSensor {
    let d = sensor();
    let mode = d.mode("full").unwrap();
    let initial = SensorControl::new(&d, mode, START).wanted();
    let scene = Scene::new(Positive::new(0.08).unwrap());
    SimSensor::new(&d, mode, config, scene, initial).unwrap()
}

pub(crate) fn sim(seed: u64, frames: u64, drops: Vec<u64>) -> SimSensor {
    sim_with(sim_config(seed, frames, drops))
}

pub(crate) fn config() -> StreamConfig {
    StreamConfig {
        buffers: 4,
        readout_ns: READOUT_NS,
        period_ns: PERIOD_NS,
        events_token: EVENTS,
        capture_token: CAPTURE,
        // The stream lines run without the warm start (controls.rs has it).
        warm: ControlBatch::new(),
        fallback: false,
    }
}

/// A graph start, then a stream start driven by `sim`.
pub(crate) fn start(
    kernel: &mut FakeKernel,
    media: &Handle,
    sim: SimSensor,
) -> Result<Stream<FakeKernel>, StartError> {
    start_on(kernel, media, sim, Lane::Export)
}

/// [`start`] on `lane`.
pub(crate) fn start_on(
    kernel: &mut FakeKernel,
    media: &Handle,
    sim: SimSensor,
    lane: Lane,
) -> Result<Stream<FakeKernel>, StartError> {
    let mut stream = prepare_on(kernel, media, sim, lane)?;
    stream.stream_on(kernel)?;
    Ok(stream)
}

/// [`start_on`] up to STREAMON.
pub(crate) fn prepare_on(
    kernel: &mut FakeKernel,
    media: &Handle,
    sim: SimSensor,
    lane: Lane,
) -> Result<Stream<FakeKernel>, StartError> {
    let catalog = catalog();
    let platform = platform(&catalog);
    let want = Want {
        catalog: &catalog,
        platform: &platform,
        size: full(),
        packed: false,
    };
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let (path, opened) = graph::start(kernel, media, want, &mut topology, &mut trace).unwrap();
    kernel.attach(sim);
    Stream::prepare_with(kernel, opened, &path, config(), lane, trace)
}

/// The ordered stop: STREAMOFF, the GPU's last completions, close.
pub(crate) fn finish(kernel: &mut FakeKernel, mut stream: Stream<FakeKernel>) -> Trace {
    let mut out = Outcomes::new();
    stream.stop(kernel, &mut out);
    while let Some(slot) = kernel.gpu_finish() {
        stream.release(kernel, slot, &mut out);
    }
    stream.close(kernel).unwrap()
}

#[derive(Debug, Default)]
pub(crate) struct Run {
    pub(crate) sofs: Vec<(Timestamp, u32)>,
    pub(crate) captured: Vec<u64>,
    pub(crate) errors: Vec<u64>,
    pub(crate) stopped: Option<StopReason>,
    /// Frames lost per the frame clock.
    pub(crate) lost: u64,
    pub(crate) wakes: u64,
}

/// Runs the daemon's loop until the simulator ends or the stream stops;
/// `gpu(n)` is the stand-in's time for the n-th captured buffer.
fn drive(
    kernel: &mut FakeKernel,
    stream: &mut Stream<FakeKernel>,
    gpu: impl Fn(usize) -> u64,
) -> Run {
    drive_with(kernel, stream, gpu, |_, _, _| {})
}

/// [`drive`], with `captured(stream, slot, done)` called on each captured
/// buffer before it goes to the stand-in.
pub(crate) fn drive_with(
    kernel: &mut FakeKernel,
    stream: &mut Stream<FakeKernel>,
    gpu: impl Fn(usize) -> u64,
    mut captured: impl FnMut(&mut Stream<FakeKernel>, usize, &Done),
) -> Run {
    let mut run = Run::default();
    let mut clock = FrameClock::new(sensor().mode("full").unwrap().line_time());
    let lengths = Constant(Lines::new(2500).unwrap());
    let mut ready = [Ready::default(); 8];
    let mut out = Outcomes::new();
    let wakes = kernel.counters().wakes;
    'run: loop {
        let n = kernel.wait(&mut ready).unwrap();
        if n == 0 {
            break;
        }
        for r in ready[..n].iter().copied() {
            out.clear();
            if r.token == GPU_TOKEN {
                while let Some(slot) = kernel.gpu_done() {
                    stream.release(kernel, slot, &mut out);
                }
            } else {
                stream.on_ready(kernel, r, &mut out);
            }
            for o in out.iter() {
                match o {
                    Outcome::StartOfFrame { ts, frame } => run.sofs.push((ts, frame)),
                    Outcome::Captured { slot, done } => {
                        captured(stream, slot, &done);
                        kernel.gpu_submit(slot, gpu(run.captured.len()));
                        clock.land(Timestamp::from_ns(done.timestamp_ns), &lengths);
                        run.captured.push(done.timestamp_ns);
                    }
                    Outcome::BufferError { done } => {
                        clock.land(Timestamp::from_ns(done.timestamp_ns), &lengths);
                        run.errors.push(done.timestamp_ns);
                    }
                    Outcome::Stopped(reason) => run.stopped = Some(reason),
                }
            }
            if run.stopped.is_some() {
                break 'run;
            }
        }
    }
    run.lost = clock.counters().lost;
    run.wakes = kernel.counters().wakes - wakes;
    run
}

pub(crate) fn fake(script: Script) -> (FakeKernel, Handle) {
    let mut kernel = FakeKernel::new(FakeGraph::ipu6(), script);
    let media = kernel.open_media(MEDIA_DEV).unwrap();
    (kernel, media)
}

fn ascending(ts: &[u64]) -> bool {
    ts.windows(2).all(|w| w[0] < w[1])
}

#[test]
fn p10_p19_p20_three_hundred_frames_without_a_hole() {
    let eof = Some(BUF_FLAG_TIMESTAMP_MONOTONIC);
    for (name, multiplanar, flags, start_stamp) in [
        ("single-planar", false, None, false),
        ("multi-planar", true, None, false),
        ("end-of-frame timestamps", false, eof, false),
        ("end-of-frame flag, start stamps (IPU6)", false, eof, true),
    ] {
        let (mut kernel, media) = fake(Script {
            multiplanar,
            timestamp_flags: flags,
            eof_flag_start_stamp: start_stamp,
            ..Script::default()
        });
        let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
        assert_eq!(kernel.calls(Op::ExportBuffer), 4);
        let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
        let c = kernel.counters();
        eprintln!(
            "P10 {name}: captured {}, lost {}, starved {}, min queued at SOF {:?}, QBUF {}, EXPBUF {}, wakes {}",
            run.captured.len(),
            run.lost,
            c.starved,
            c.min_queued_at_sof,
            kernel.calls(Op::Queue),
            kernel.calls(Op::ExportBuffer),
            run.wakes
        );
        assert_eq!(run.stopped, None);
        assert_eq!(run.captured.len(), 300);
        assert!(ascending(&run.captured));
        assert_eq!(run.lost, 0);
        assert_eq!(c.starved, 0);
        assert!(c.min_queued_at_sof.unwrap() >= 2);
        // 4 at start, then each slot once per frame.
        assert_eq!(kernel.calls(Op::Queue), 4 + 300);
        assert_eq!(kernel.calls(Op::ExportBuffer), 4);
        // Every buffer time is its start of frame (D12): within 0.1 ms of
        // the frame_sync of the same frame.
        let worst = run
            .captured
            .iter()
            .zip(&run.sofs)
            .map(|(&b, &(s, _))| b.abs_diff(s.ns()))
            .max()
            .unwrap();
        eprintln!(
            "P19 {name}: buffer to frame_sync worst {worst} ns, stamps {:?}",
            stream.stamps()
        );
        assert!(worst < 100_000);
        // The rule is decided at the first end-of-frame buffer only.
        match (flags, start_stamp, stream.stamps()) {
            (None, _, Stamps::Undecided)
            | (Some(_), false, Stamps::EndOfFrame { .. })
            | (Some(_), true, Stamps::StartOfFrame { .. }) => {}
            (_, _, other) => panic!("{name}: stamps {other:?}"),
        }
        finish(&mut kernel, stream);
        assert_eq!(kernel.live(), 1);
    }
}

/// A timing given to the running stream, no restart, is the one
/// the next end-of-frame stamps are taken back by. The buffers stamp the end
/// of the frame, a whole readout after its start; from frame 100 the
/// readout is told to be half of it, so from a few frames on (the buffers
/// already dequeued keep the old one) each buffer time lies half a readout
/// after the frame_sync of the same frame; before, within 0.1 ms of it.
#[test]
fn the_readout_follows_a_new_timing_on_the_running_stream() {
    let (mut kernel, media) = fake(Script {
        timestamp_flags: Some(BUF_FLAG_TIMESTAMP_MONOTONIC),
        eof_flag_start_stamp: false,
        ..Script::default()
    });
    let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
    let mut told = 0;
    let run = drive_with(
        &mut kernel,
        &mut stream,
        |_| GPU_NS,
        |s, _, _| {
            told += 1;
            if told == 100 {
                s.set_timing(READOUT_NS / 2, PERIOD_NS);
            }
        },
    );
    assert_eq!(run.stopped, None);
    assert_eq!(run.captured.len(), 300);
    let gaps: Vec<u64> = run
        .captured
        .iter()
        .zip(&run.sofs)
        .map(|(&b, &(s, _))| b.abs_diff(s.ns()))
        .collect();
    eprintln!(
        "frame_sync gap before {} ns, after {} ns (readout {READOUT_NS} ns)",
        gaps[50], gaps[200]
    );
    assert!(gaps[..100].iter().all(|&g| g < 100_000));
    assert!(gaps[110..]
        .iter()
        .all(|&g| g.abs_diff(READOUT_NS / 2) < 100_000));
    finish(&mut kernel, stream);
}

#[test]
fn p11_drops_are_counted_from_timestamps() {
    let drops: Vec<u64> = (0..30).map(|i| 50 + i * 100).collect();
    for gaps in [false, true] {
        let (mut kernel, media) = fake(Script {
            sequence_gaps: gaps,
            ..Script::default()
        });
        let mut stream = start(&mut kernel, &media, sim(1, 3001, drops.clone())).unwrap();
        let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
        let sofs = run.sofs.len() as u64;
        eprintln!(
            "P11 sequence gaps {gaps}: captured {}, lost {}, starts {sofs}, wakes {} (2 per start + {} one-shot)",
            run.captured.len(),
            run.lost,
            run.wakes,
            stream.counters().one_shot_dequeues
        );
        assert_eq!(run.stopped, None);
        assert_eq!(run.lost, 30);
        assert_eq!(run.captured.len(), 3000 - 30);
        assert!(run.wakes <= 2 * sofs + 30);
        finish(&mut kernel, stream);
    }
}

#[test]
fn p12_a_slow_consumer_holds_slots() {
    // One slot for 3 periods: the queue keeps 2.
    let (mut kernel, media) = fake(Script::default());
    let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
    let run = drive(&mut kernel, &mut stream, |n| {
        if n == 100 {
            3 * PERIOD_NS
        } else {
            GPU_NS
        }
    });
    let c = kernel.counters();
    eprintln!(
        "P12 one slot held: starved {}, min queued at SOF {:?}, lost {}",
        c.starved, c.min_queued_at_sof, run.lost
    );
    assert_eq!(c.starved, 0);
    assert!(c.min_queued_at_sof.unwrap() >= 2);
    assert_eq!(run.lost, 0);
    finish(&mut kernel, stream);

    // Three slots for 4 periods each: starvation, counted as holes.
    let (mut kernel, media) = fake(Script::default());
    let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
    let run = drive(&mut kernel, &mut stream, |n| {
        if (100..103).contains(&n) {
            4 * PERIOD_NS
        } else {
            GPU_NS
        }
    });
    let c = kernel.counters();
    eprintln!(
        "P12 three slots held: starved {}, lost per the clock {}, captured {}",
        c.starved,
        run.lost,
        run.captured.len()
    );
    assert!(c.starved > 0);
    assert_eq!(run.lost, c.starved);
    assert_eq!(run.stopped, None);
    assert_eq!(run.captured.len() as u64, 300 - c.starved);
    finish(&mut kernel, stream);
}

#[test]
fn p13_buffer_errors_go_back_at_once() {
    let (mut kernel, media) = fake(Script {
        error_buffers: vec![50, 120],
        short_buffers: vec![80],
        ..Script::default()
    });
    let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
    let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
    eprintln!(
        "P13: errors {}, captured {}, lost {}, QBUF {}",
        run.errors.len(),
        run.captured.len(),
        run.lost,
        kernel.calls(Op::Queue)
    );
    assert_eq!(run.errors.len(), 3);
    assert_eq!(stream.counters().buffer_errors, 3);
    assert_eq!(run.captured.len(), 297);
    assert_eq!(run.lost, 0);
    assert_eq!(kernel.calls(Op::Queue), 4 + 300);
    finish(&mut kernel, stream);
}

#[test]
fn p14_p16_a_queue_error_stops_in_order() {
    let (mut kernel, media) = fake(Script {
        queue_error_after: Some(100),
        ..Script::default()
    });
    let before = kernel.live();
    let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
    let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
    eprintln!(
        "P14: stopped {:?} after {} frames",
        run.stopped,
        run.captured.len()
    );
    match run.stopped {
        Some(StopReason::Error(e)) => assert_eq!(e.errno, Errno::IO),
        other => panic!("{other:?}"),
    }
    let mark = kernel.log().len();
    finish(&mut kernel, stream);
    assert_eq!(kernel.live(), before);
    // The order: unsubscribe and STREAMOFF in the stopping wake, then the
    // exports, REQBUFS(0), the nodes.
    let log = kernel.log();
    let at = |e: &Event| log.iter().position(|x| x == e).unwrap();
    let unsubscribe = at(&Event::Call(
        Op::Unsubscribe,
        Some("Intel IPU6 CSI2 4".into()),
    ));
    let off = at(&Event::Call(
        Op::StreamOff,
        Some("Intel IPU6 ISYS Capture 32".into()),
    ));
    assert!(unsubscribe < off && off < mark);
    let tail: Vec<&Event> = log[mark..].iter().collect();
    let reqbufs = tail
        .iter()
        .position(|e| matches!(e, Event::Call(Op::RequestBuffers, _)))
        .unwrap();
    let exports = tail
        .iter()
        .filter(|e| **e == &Event::Closed("export".into()))
        .count();
    assert_eq!(exports, 4);
    assert!(tail[..reqbufs]
        .iter()
        .all(|e| **e == Event::Closed("export".into())));
    assert!(tail[reqbufs + 1..]
        .iter()
        .all(|e| matches!(e, Event::Closed(_))));
    eprintln!(
        "P16: after the stop {:?}; EBUSY {}",
        tail,
        kernel.counters().ebusy
    );
    assert_eq!(kernel.counters().ebusy, 0);
}

#[test]
fn p15_a_device_gone_then_back() {
    for how in [Gone::Removed, Gone::Reenumerated(5)] {
        let (mut kernel, media) = fake(Script {
            gone_after: Some((100, how)),
            ..Script::default()
        });
        let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
        let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
        assert_eq!(run.stopped, Some(StopReason::DeviceGone));
        let calls = kernel.all_calls();
        let mark = kernel.log().len();
        finish(&mut kernel, stream);
        // After the device is gone: only closes.
        assert_eq!(kernel.all_calls(), calls);
        assert!(kernel.log()[mark..]
            .iter()
            .all(|e| matches!(e, Event::Closed(_))));
        assert_eq!(kernel.live(), 1);
        if how == Gone::Removed {
            kernel.readd(9);
        }
        let mut stream = start(&mut kernel, &media, sim(2, 301, vec![])).unwrap();
        let again = drive(&mut kernel, &mut stream, |_| GPU_NS);
        eprintln!(
            "P15 {how:?}: stopped after {} frames; then {} frames, {} lost, stale ids {}",
            run.captured.len(),
            again.captured.len(),
            again.lost,
            kernel.stale_ids()
        );
        assert_eq!(again.stopped, None);
        assert_eq!(again.captured.len(), 300);
        assert_eq!(again.lost, 0);
        assert_eq!(kernel.stale_ids(), 0);
        finish(&mut kernel, stream);
        assert_eq!(kernel.live(), 1);
    }
}

/// A prepared stream (everything but STREAMON) closes in order
/// without STREAMON; prepared, then started, it streams whole.
#[test]
fn a_prepared_stream_closes_without_streamon_or_starts_whole() {
    let (mut kernel, media) = fake(Script::default());
    let before = kernel.live();
    let stream = prepare_on(&mut kernel, &media, sim(1, 301, vec![]), Lane::Export).unwrap();
    assert!(!stream.streaming());
    let mark = kernel.log().len();
    stream.close(&mut kernel).unwrap();
    let log = kernel.log();
    assert!(!log
        .iter()
        .any(|e| matches!(e, Event::Call(Op::StreamOn | Op::StreamOff, _))));
    let tail = &log[mark..];
    let unsubscribe = tail
        .iter()
        .position(|e| matches!(e, Event::Call(Op::Unsubscribe, _)))
        .unwrap();
    let reqbufs = tail
        .iter()
        .position(|e| matches!(e, Event::Call(Op::RequestBuffers, _)))
        .unwrap();
    assert!(unsubscribe < reqbufs);
    assert_eq!(kernel.live(), before);
    assert_eq!(kernel.counters().exports, 0);

    let mut stream = prepare_on(&mut kernel, &media, sim(2, 301, vec![]), Lane::Export).unwrap();
    stream.stream_on(&mut kernel).unwrap();
    assert!(stream.streaming());
    let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
    assert_eq!(run.stopped, None);
    assert_eq!(run.captured.len(), 300);
    assert_eq!(run.lost, 0);
    finish(&mut kernel, stream);
    assert_eq!(kernel.live(), before);
}

#[test]
fn p17_a_hundred_starts_and_stops() {
    let (mut kernel, media) = fake(Script::default());
    let before = kernel.live();
    let mut stops = [0u32; 4];
    for i in 0..100u64 {
        let mut drops = vec![];
        match i % 4 {
            1 => drops.push(10),
            2 => kernel.script(|s| s.queue_error_after = Some(15)),
            3 => kernel.script(|s| s.gone_after = Some((15, Gone::Reenumerated(i)))),
            _ => {}
        }
        let mut stream = start(&mut kernel, &media, sim(i, 31, drops)).unwrap();
        let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
        stops[match run.stopped {
            None => 0,
            Some(StopReason::Error(_)) => 1,
            Some(StopReason::DeviceGone) => 2,
            Some(_) => 3,
        }] += 1;
        finish(&mut kernel, stream);
        assert_eq!(kernel.live(), 1, "run {i}");
    }
    eprintln!(
        "P17: 100 runs (ended, error, device gone, other) = {stops:?}; live handles {} (before {before}), EBUSY {}",
        kernel.live(),
        kernel.counters().ebusy
    );
    assert_eq!(stops, [50, 25, 25, 0]);
    assert_eq!(kernel.live(), before);
    assert_eq!(kernel.counters().exports, 0);
}

#[test]
fn p18_late_buffers_take_one_more_wake() {
    let measure = |late: Vec<u64>| {
        let (mut kernel, media) = fake(Script {
            late_buffers: late,
            ..Script::default()
        });
        let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
        let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
        let calls = kernel.all_calls() - kernel.calls(Op::Wait);
        let shots = stream.counters().one_shot_dequeues;
        finish(&mut kernel, stream);
        (run, calls, shots)
    };
    let (base, base_calls, base_shots) = measure(vec![]);
    let (late, late_calls, shots) = measure(vec![50, 51, 200]);
    eprintln!(
        "P18: wakes {} -> {}, calls {} -> {}, one-shot dequeues {base_shots} -> {shots}, lost {}",
        base.wakes, late.wakes, base_calls, late_calls, late.lost
    );
    assert_eq!(base_shots, 0);
    assert_eq!(shots, 3);
    assert_eq!(late.lost, 0);
    assert_eq!(late.captured.len(), 300);
    assert_eq!(late.wakes, base.wakes + 3);
    assert_eq!(late_calls, base_calls + 2 * 3);
}

#[test]
fn p19_timestamps_without_monotonic_refuse() {
    let (mut kernel, media) = fake(Script {
        timestamp_flags: Some(BUF_FLAG_TSTAMP_SRC_SOE),
        ..Script::default()
    });
    let mut stream = start(&mut kernel, &media, sim(1, 31, vec![])).unwrap();
    let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
    let reason = run.stopped.unwrap();
    eprintln!("P19: {reason}");
    assert_eq!(
        reason,
        StopReason::Timestamps {
            flags: BUF_FLAG_TSTAMP_SRC_SOE
        }
    );
    assert!(reason.to_string().contains("TIMESTAMP_MONOTONIC"));
    assert!(run.captured.is_empty());
    finish(&mut kernel, stream);
    assert_eq!(kernel.live(), 1);
}

#[test]
fn p21_the_frame_sync_source_is_found_in_order() {
    for (at, want, tries) in [
        (SyncAt::Csi2, SyncSource::Csi2, 1),
        (SyncAt::Bridge, SyncSource::Bridge, 2),
        (SyncAt::Sensor, SyncSource::Sensor, 3),
    ] {
        let (mut kernel, media) = fake(Script {
            sync_at: at,
            ..Script::default()
        });
        let mut stream = start(&mut kernel, &media, sim(1, 301, vec![])).unwrap();
        assert_eq!(stream.sync_source(), Some(want));
        assert_eq!(kernel.calls(Op::Subscribe), tries);
        assert_eq!(stream.trace().count(Op::Subscribe), tries);
        let run = drive(&mut kernel, &mut stream, |_| GPU_NS);
        // Each start lands on the simulator's frame of the same number.
        let frames: Vec<u32> = run.sofs.iter().map(|&(_, f)| f).collect();
        let expected: Vec<u32> = (0..301).collect();
        eprintln!(
            "P21 {at:?}: source {want:?} after {tries} subscriptions, {} starts in order",
            frames.len()
        );
        assert_eq!(frames, expected);
        assert!(run.sofs.windows(2).all(|w| w[0].0 < w[1].0));
        assert_eq!(run.lost, 0);
        finish(&mut kernel, stream);
    }
    let (mut kernel, media) = fake(Script {
        sync_at: SyncAt::Nowhere,
        ..Script::default()
    });
    let refused = start(&mut kernel, &media, sim(1, 31, vec![])).unwrap_err();
    eprintln!("P21 nowhere: {refused}; live {}", kernel.live());
    assert_eq!(refused, StartError::NoFrameSync);
    assert_eq!(kernel.live(), 1);
    assert_eq!(kernel.counters().ebusy, 0);
}

#[test]
fn p35_stream_trace_is_reproducible() {
    let hash = |seed: u64| {
        let (mut kernel, media) = fake(Script {
            late_buffers: vec![20, 90],
            error_buffers: vec![40],
            ..Script::default()
        });
        let mut stream = start(&mut kernel, &media, sim(seed, 301, vec![60, 61])).unwrap();
        drive(&mut kernel, &mut stream, |_| GPU_NS);
        finish(&mut kernel, stream);
        kernel.call_hash()
    };
    let (a, b, c) = (hash(1), hash(1), hash(2));
    eprintln!("P35 stream: seed 1 {a:#018x} twice {b:#018x}, seed 2 {c:#018x}");
    assert_eq!(a, b);
    assert_ne!(a, c);
}
