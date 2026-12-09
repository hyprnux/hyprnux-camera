//! S2 of the service specification: the paced fake on real memfds and the
//! real clock, the one shared event set, and the sensor found whatever its
//! I2C bus number.

use std::io::{Read, Write};
use std::os::fd::AsFd;

use hyprnux_camera_stack_sensor::ledger::ControlBatch;
use hyprnux_camera_stack_uapi::{monotonic_ns, round_up_to_page, REQUIRED_SEALS};

use super::{catalog, full, platform};
use crate::fake::paced::{ERROR_FRAME, HOT_PIXELS, SENSOR_NAME, STALL_LAST_FRAME};
use crate::fake::{FakeGraph, FakeKernel, Handle, Paced, PacedConfig, Scenario, READOUT_NS};
use crate::graph::{self, Listed, ListedWhy, Path, Want};
use crate::kernel::{BufferBytes, Interest, Kernel, Ready, Topology};
use crate::stream::{Lane, Outcome, Outcomes, Stream, StreamConfig};
use crate::trace::Trace;
use crate::Uapi;

const EVENTS_TOKEN: u64 = 1;
const CAPTURE_TOKEN: u64 = 2;
const SOCKET_TOKEN: u64 = 100;
const SYNC_TOKEN: u64 = 101;
/// The full size's SGRBG10P image: 4820 bytes per line, 2176 lines.
const IMAGE: u64 = 4820 * 2176;

fn start(paced: &mut Paced, lane: Lane) -> (Handle, Path, Stream<Paced>) {
    let catalog = catalog();
    let platform = platform(&catalog);
    let media = paced.open_media(Paced::MEDIA).unwrap();
    let want = Want {
        catalog: &catalog,
        platform: &platform,
        size: full(),
        packed: true,
    };
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let (path, opened) = graph::start(paced, &media, want, &mut topology, &mut trace).unwrap();
    let config = StreamConfig {
        buffers: 4,
        readout_ns: READOUT_NS,
        period_ns: paced.period_ns(),
        events_token: EVENTS_TOKEN,
        capture_token: CAPTURE_TOKEN,
        warm: ControlBatch::new(),
        fallback: false,
    };
    let stream = Stream::start_with(paced, opened, &path, config, lane, trace).unwrap();
    (media, path, stream)
}

/// The byte at `offset` of a mapping read as little-endian words.
fn byte_at(bytes: &impl BufferBytes, offset: usize) -> u8 {
    let word = bytes.load_u64(offset & !7).unwrap();
    (word >> (8 * (offset & 7))) as u8
}

/// Sample `x` of line `y` of a packed SGRBG10P image.
fn sample_at(bytes: &impl BufferBytes, x: usize, y: usize) -> u16 {
    let group = y * 4820 + x / 4 * 5;
    let high = u16::from(byte_at(bytes, group + x % 4));
    let low = u16::from(byte_at(bytes, group + 4) >> (2 * (x % 4))) & 3;
    (high << 2) | low
}

/// What one paced run saw.
#[derive(Debug, Default)]
struct Run {
    sequences: Vec<u32>,
    timestamps: Vec<u64>,
    /// The real time each buffer was handed out.
    handed: Vec<u64>,
    others: Vec<u64>,
    sofs: u64,
}

/// Streams until `frames` buffers were captured; `each(paced, stream, slot,
/// n)` sees every captured buffer before it is released, `tick(n, others)`
/// runs after every wake with the captures so far and the caller's tokens
/// that wake returned.
fn run(
    paced: &mut Paced,
    stream: &mut Stream<Paced>,
    frames: usize,
    mut each: impl FnMut(&mut Paced, &Stream<Paced>, usize, usize),
    mut tick: impl FnMut(usize, &[u64]),
) -> Run {
    let mut seen = Run::default();
    let mut ready = [Ready::default(); 8];
    let mut out = Outcomes::new();
    let bound = 10 * paced.period_ns();
    while seen.sequences.len() < frames {
        let n = paced.wait_timeout(&mut ready, Some(bound)).unwrap();
        assert!(n > 0, "no wake within 10 periods");
        let mark = seen.others.len();
        for r in ready[..n].iter().copied() {
            if r.token != EVENTS_TOKEN && r.token != CAPTURE_TOKEN {
                seen.others.push(r.token);
                continue;
            }
            out.clear();
            stream.on_ready(paced, r, &mut out);
            for o in out.iter() {
                match o {
                    Outcome::StartOfFrame { .. } => seen.sofs += 1,
                    Outcome::Captured { slot, done } => {
                        let now = monotonic_ns();
                        assert!(done.timestamp_ns <= now, "a frame from the future");
                        each(paced, stream, slot, seen.sequences.len());
                        seen.sequences.push(done.sequence);
                        seen.timestamps.push(done.timestamp_ns);
                        seen.handed.push(now);
                        let mut back = Outcomes::new();
                        stream.release(paced, slot, &mut back);
                        assert!(back.is_empty(), "{back:?}");
                    }
                    other => panic!("unexpected {other:?}"),
                }
            }
        }
        tick(seen.sequences.len(), &seen.others[mark..]);
    }
    seen
}

fn stop(paced: &mut Paced, stream: Stream<Paced>) {
    let mut stream = stream;
    let mut out = Outcomes::new();
    stream.stop(paced, &mut out);
    stream.close(paced).unwrap();
}

/// S2 pass line 1: 300 frames paced at the sensor's period on real sealed
/// memfds, on each lane this machine has: contiguous sequences, start
/// times exactly 35.000 ms apart, the frames handed out at the real pace,
/// the buffers painted (hot pixels at 1023) and read through the export or
/// the mapping.
#[test]
fn s2_300_paced_frames_on_real_memfds() {
    let probe = Paced::new(PacedConfig::new(Scenario::Steady)).unwrap();
    let mut lanes = vec![("L0c map", false)];
    if probe.has_udmabuf() {
        lanes.push(("L0a udmabuf", true));
    } else {
        println!("S2: /dev/udmabuf does not open here: lane L0a not run");
    }
    drop(probe);
    for (name, export) in lanes {
        let mut paced = Paced::new(PacedConfig::new(Scenario::Steady)).unwrap();
        let period = paced.period_ns();
        assert_eq!(period, 35_000_000, "2500 lines of 14 µs");
        let lane = if export { Lane::Export } else { Lane::Map };
        let (_media, path, mut stream) = start(&mut paced, lane);
        assert_eq!(path.sensor.name, SENSOR_NAME);
        let hot = paced.hot_pixels().unwrap();
        let size = round_up_to_page(IMAGE);
        let mut checked = 0;
        let seen = run(
            &mut paced,
            &mut stream,
            300,
            |paced, stream, slot, n| {
                let memory = paced.buffer(slot).unwrap();
                if n < 4 {
                    assert_eq!(memory.memfd().size(), size);
                    assert!(memory.memfd().seals().unwrap().contains(REQUIRED_SEALS));
                }
                if n % 50 != 0 {
                    return;
                }
                // The consumer's view is the painted memory.
                let (x, y) = hot[n / 50 % HOT_PIXELS];
                let word = (y * 4820 + x / 4 * 5) & !7;
                if export {
                    let dma_buf = stream.export(slot).unwrap();
                    assert_eq!(dma_buf.size().unwrap(), size);
                    assert_eq!(
                        dma_buf.read_u64(word as u64).unwrap(),
                        memory.load_u64(word).unwrap()
                    );
                } else {
                    let mapping = stream.mapping(slot).unwrap();
                    assert_eq!(mapping.len() as u64, size);
                    assert_eq!(sample_at(mapping, x, y), 1023, "hot pixel ({x}, {y})");
                    assert_eq!(mapping.load_u64(word), memory.load_u64(word));
                }
                assert_eq!(sample_at(memory, x, y), 1023);
                checked += 1;
            },
            |_, _| {},
        );
        let first = seen.sequences[0];
        let holes = seen
            .sequences
            .windows(2)
            .filter(|w| w[1] != w[0] + 1)
            .count();
        assert_eq!(holes, 0, "{name}: sequences {:?}", seen.sequences);
        assert_eq!(seen.sequences[299], first + 299);
        // Every start lies exactly on the 35 ms grid. The driver numbers the
        // buffers it fills (F16), so a frame that found no queued buffer (the
        // test thread late by 3 periods on a loaded machine) shows only as
        // a 70 ms step; each such step must be one the model counted.
        let periods: Vec<u64> = seen.timestamps.windows(2).map(|w| w[1] - w[0]).collect();
        let off_grid = periods
            .iter()
            .filter(|&&p| p == 0 || p % period != 0)
            .count();
        assert_eq!(off_grid, 0, "{name}: {periods:?}");
        let missed: u64 = periods.iter().map(|p| p / period - 1).sum();
        let starved = paced.inner().counters().starved;
        assert_eq!(missed, starved, "{name}: {periods:?}");
        assert!(missed <= 3, "{name}: {missed} frames found no buffer");
        // The timestamps are the model's on the real clock. A frame's buffer
        // is done at the next start of frame (as on the IPU6), so none may
        // be handed out before its timestamp plus one period: the fake never
        // runs ahead of the clock. And the last one is not far behind it:
        // no drift over 300 frames.
        let lags: Vec<u64> = seen
            .handed
            .iter()
            .zip(&seen.timestamps)
            .map(|(h, t)| h - t)
            .collect();
        let early = lags.iter().filter(|&&l| l < period).count();
        assert_eq!(early, 0, "{name}: {lags:?}");
        assert!(lags[299] < period + 100_000_000, "{name}: {lags:?}");
        let real = seen.handed[299] - seen.handed[4];
        let mut sorted = lags.clone();
        sorted.sort_unstable();
        let counters = paced.counters();
        // Steady light and controls: each of the 4 buffers painted once.
        assert_eq!(counters.paints, 4, "{name}");
        assert_eq!(checked, 6);
        assert!(counters.epoll_waits <= 2 * 300 + 8, "{name}: {counters:?}");
        stop(&mut paced, stream);
        println!(
            "S2 {name}: 300 frames, sequences {first}..={}, 0 holes, every start on the \
             35.000 ms grid, {missed} frames without a buffer, frames 4..299 handed out over {:.3} ms real (295 x 35 = 10325), \
             frames handed out {:.3}..{:.3} ms after their timestamp (never before 35) (median {:.3}, 99th {:.3}); {} SOFs; {} waits, {} epoll_waits, \
             {} paced wakes, latest model step {:.3} ms late; {} paints in {:.3} ms CPU",
            seen.sequences[299],
            real as f64 / 1e6,
            *lags.iter().min().unwrap() as f64 / 1e6,
            *lags.iter().max().unwrap() as f64 / 1e6,
            sorted[sorted.len() / 2] as f64 / 1e6,
            sorted[sorted.len() * 99 / 100] as f64 / 1e6,
            seen.sofs,
            counters.waits,
            counters.epoll_waits,
            counters.paced_wakes,
            counters.max_late_ns as f64 / 1e6,
            counters.paints,
            counters.paint_ns as f64 / 1e6,
        );
    }
}

/// S2 pass line 2 on the paced fake: the stream's sources and the caller's
/// own fds (a socket, a pipe standing in for the GPU's sync_file) come out
/// of the same waits, one `epoll_wait` per wake at most, and a caller's
/// bound ends a wait with 0.
#[test]
fn s2_one_event_set_serves_the_stream_and_the_callers_fds() {
    let mut paced = Paced::new(PacedConfig::new(Scenario::Steady)).unwrap();
    let (mut socket, peer) = std::os::unix::net::UnixStream::pair().unwrap();
    let (reader, mut writer) = std::io::pipe().unwrap();
    let read = Interest {
        read: true,
        ..Interest::default()
    };
    paced.register(peer.as_fd(), SOCKET_TOKEN, read).unwrap();
    paced.register(reader.as_fd(), SYNC_TOKEN, read).unwrap();
    // A second registration of the same fd changes it, not the count.
    paced.register(reader.as_fd(), SYNC_TOKEN, read).unwrap();
    assert_eq!(paced.counters().registered, 2);
    let (_media, _path, mut stream) = start(&mut paced, Lane::Map);
    let mut wrote = (false, false);
    let mut got = (0, 0);
    let mut byte = [0u8; 1];
    let seen = run(
        &mut paced,
        &mut stream,
        40,
        |_, _, _, _| {},
        |n, others| {
            // Read what woke us, as the daemon's socket and sync handlers
            // would: level-triggered, an unread fd wakes every wait.
            for &token in others {
                if token == SOCKET_TOKEN {
                    (&peer).read_exact(&mut byte).unwrap();
                    got.0 += 1;
                } else if token == SYNC_TOKEN {
                    (&reader).read_exact(&mut byte).unwrap();
                    got.1 += 1;
                }
            }
            if n == 10 && !wrote.0 {
                socket.write_all(b"x").unwrap();
                wrote.0 = true;
            }
            if n == 20 && !wrote.1 {
                writer.write_all(b"y").unwrap();
                wrote.1 = true;
            }
        },
    );
    // Each write came back once, in the waits that also carried the
    // frames, and the frames went on with no hole.
    assert_eq!(got, (1, 1), "{:?}", seen.others);
    assert_eq!(seen.others.len(), 2, "{:?}", seen.others);
    let holes = seen
        .sequences
        .windows(2)
        .filter(|w| w[1] != w[0] + 1)
        .count();
    assert_eq!(holes, 0);
    let counters = paced.counters();
    // One set: every wait returned the model's sources, or ended in exactly
    // one epoll_wait over the caller's fds, after the paced wakes.
    assert_eq!(
        counters.waits,
        counters.model_returns + counters.other_returns + counters.timeouts
    );
    assert_eq!(
        counters.epoll_waits,
        counters.paced_wakes + counters.other_returns + counters.timeouts
    );
    assert_eq!((counters.other_returns, counters.timeouts), (2, 0));
    paced.deregister(peer.as_fd(), SOCKET_TOKEN).unwrap();
    paced.deregister(reader.as_fd(), SYNC_TOKEN).unwrap();
    assert_eq!(paced.counters().registered, 0);
    stop(&mut paced, stream);

    // Not streaming, a fd registered: the caller's bound ends the wait.
    paced.register(peer.as_fd(), SOCKET_TOKEN, read).unwrap();
    socket.write_all(b"z").unwrap();
    let mut ready = [Ready::default(); 4];
    let before = monotonic_ns();
    let n = paced.wait_timeout(&mut ready, Some(5_000_000)).unwrap();
    let waited = monotonic_ns() - before;
    // A byte waiting: the socket is ready at once.
    assert_eq!(
        (n, ready[0].token, ready[0].readable),
        (1, SOCKET_TOKEN, true)
    );
    paced.deregister(peer.as_fd(), SOCKET_TOKEN).unwrap();
    paced
        .register(reader.as_fd(), SYNC_TOKEN, Interest::default())
        .unwrap();
    let before = monotonic_ns();
    let n = paced.wait_timeout(&mut ready, Some(5_000_000)).unwrap();
    let bounded = monotonic_ns() - before;
    assert_eq!(n, 0, "no interest: only an error or a hang-up wakes");
    assert!(bounded >= 5_000_000, "{bounded}");
    assert_eq!(paced.counters().timeouts, 1);
    paced.deregister(reader.as_fd(), SYNC_TOKEN).unwrap();
    // Nothing registered, not streaming, no bound: nothing can ever wake.
    assert_eq!(paced.wait_timeout(&mut ready, None).unwrap(), 0);
    println!(
        "S2: 40 frames with a socket and a pipe in the same set: 0 holes, each write back \
         once; {} waits = {} model + {} caller fds + 0 bounds; {} epoll_waits = {} paced \
         wakes + {} caller fds; a ready socket returned in {:.3} ms, a 5 ms bound returned \
         0 after {:.3} ms",
        counters.waits,
        counters.model_returns,
        counters.other_returns,
        counters.epoll_waits,
        counters.paced_wakes,
        counters.other_returns,
        waited as f64 / 1e6,
        bounded as f64 / 1e6,
    );
}

/// S2 pass line 2 on the real side: `Uapi` registers the caller's fds in
/// its own epoll set (the one its capture nodes are armed in) and waits on
/// it once, bounded or not.
#[test]
fn s2_uapi_shares_its_epoll_set() {
    let mut uapi = Uapi::new().unwrap();
    let (mut socket, peer) = std::os::unix::net::UnixStream::pair().unwrap();
    let (reader, mut writer) = std::io::pipe().unwrap();
    let read = Interest {
        read: true,
        ..Interest::default()
    };
    uapi.register(peer.as_fd(), SOCKET_TOKEN, read).unwrap();
    uapi.register(reader.as_fd(), SYNC_TOKEN, read).unwrap();
    let mut ready = [Ready::default(); 4];
    let before = monotonic_ns();
    assert_eq!(uapi.wait_timeout(&mut ready, Some(2_000_000)).unwrap(), 0);
    assert!(monotonic_ns() - before >= 2_000_000);
    writer.write_all(b"y").unwrap();
    assert_eq!(uapi.wait_timeout(&mut ready, None).unwrap(), 1);
    assert_eq!((ready[0].token, ready[0].readable), (SYNC_TOKEN, true));
    uapi.deregister(reader.as_fd(), SYNC_TOKEN).unwrap();
    socket.write_all(b"x").unwrap();
    assert_eq!(uapi.wait(&mut ready).unwrap(), 1);
    assert_eq!(ready[0].token, SOCKET_TOKEN);
    // Events 0 while streaming (decision 5): only a hang-up wakes.
    uapi.register(peer.as_fd(), SOCKET_TOKEN, Interest::default())
        .unwrap();
    assert_eq!(uapi.wait_timeout(&mut ready, Some(0)).unwrap(), 0);
    drop(socket);
    assert_eq!(uapi.wait_timeout(&mut ready, Some(0)).unwrap(), 1);
    assert!(ready[0].hang_up);
    uapi.deregister(peer.as_fd(), SOCKET_TOKEN).unwrap();
    assert!(uapi.deregister(peer.as_fd(), SOCKET_TOKEN).is_err());
    println!("S2: Uapi: two fds in its epoll set, bounded and unbounded waits, events 0");
}

/// S2 pass line 3: the colour sensor is found through its link into the
/// bridge, under the bus number of 2026-11-19 (18) and of 2026-11-15 (22),
/// whatever the ids, on the fake and on the paced fake.
#[test]
fn s2_the_sensor_is_found_under_both_bus_numbers() {
    let catalog = catalog();
    let platform = platform(&catalog);
    for (sensor, seed) in [
        ("ov08x40 18-0036", None),
        ("ov08x40 22-0036", None),
        ("ov08x40 18-0036", Some(11)),
        ("ov08x40 22-0036", Some(29)),
    ] {
        let mut graph = FakeGraph::ipu6_named(sensor);
        if let Some(seed) = seed {
            graph.renumber(seed, 700);
        }
        let mut kernel = FakeKernel::new(graph, crate::fake::Script::default());
        let media = kernel.open_media(crate::fake::MEDIA_DEV).unwrap();
        let want = Want {
            catalog: &catalog,
            platform: &platform,
            size: full(),
            packed: true,
        };
        let mut topology = Topology::default();
        let mut trace = Trace::new();
        let (path, _opened) =
            graph::start(&mut kernel, &media, want, &mut topology, &mut trace).unwrap();
        assert_eq!(
            [
                path.sensor.name.as_str(),
                path.bridge.as_ref().map_or("", |b| b.node.name.as_str()),
                path.csi2.name.as_str(),
                path.capture.name.as_str()
            ],
            [
                sensor,
                "Intel CVS",
                "Intel IPU6 CSI2 4",
                "Intel IPU6 ISYS Capture 32"
            ]
        );
        assert_eq!(
            path.listed,
            [Listed {
                entity: "hm1092 17-0024".into(),
                why: ListedWhy::Gazed
            }]
        );
        println!(
            "S2: {sensor} (ids shuffled: {}) -> {:?}",
            seed.is_some(),
            path.sensor
        );
    }
    for sensor in ["ov08x40 18-0036", "ov08x40 22-0036"] {
        let mut config = PacedConfig::new(Scenario::Steady);
        config.sensor_name = sensor.into();
        let mut paced = Paced::new(config).unwrap();
        let catalog = catalog.clone();
        let media = paced.open_media(Paced::MEDIA).unwrap();
        let want = Want {
            catalog: &catalog,
            platform: &platform,
            size: full(),
            packed: true,
        };
        let mut topology = Topology::default();
        let mut trace = Trace::new();
        let (path, _opened) =
            graph::start(&mut paced, &media, want, &mut topology, &mut trace).unwrap();
        assert_eq!(path.sensor.name, sensor);
    }
}

/// A bench sensor without a file, straight on CSI2 0, mounted at
/// 180 degrees: described from its driver, streamed by the paced fake in
/// its own mode, Bayer order (BGGR after the flips) and depth; the frames
/// are neither black nor saturated, and green is the brightest channel.
#[test]
fn a_bench_sensor_without_a_file_streams_in_its_own_mode_and_order() {
    let catalog = catalog();
    let platform = platform(&catalog);
    let mut config = PacedConfig::new(Scenario::Steady);
    config.bench = vec![crate::fake::BenchSensor::preset("unknown").unwrap()];
    let mut paced = Paced::new(config).unwrap();
    let media = paced.open_media(Paced::MEDIA).unwrap();
    let want = Want {
        catalog: &catalog,
        platform: &platform,
        size: full(),
        packed: false,
    };
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let (path, opened) = graph::start(&mut paced, &media, want, &mut topology, &mut trace).unwrap();
    assert!(path.bridge.is_none() && path.flipped);
    paced.stream_as(path.description(&catalog).unwrap());
    let stride = opened.format.bytesperline as usize;
    assert_eq!((opened.format.width, stride), (2000, 4032));
    // 1760 lines of 12.5 µs.
    assert_eq!(paced.period_ns(), 22_000_000);
    let config = StreamConfig {
        buffers: 4,
        readout_ns: READOUT_NS,
        period_ns: paced.period_ns(),
        events_token: EVENTS_TOKEN,
        capture_token: CAPTURE_TOKEN,
        warm: ControlBatch::new(),
        fallback: false,
    };
    let mut stream =
        Stream::start_with(&mut paced, opened, &path, config, Lane::Map, trace).unwrap();
    // Per Bayer site (line parity, column parity): sum and count.
    let mut sites = [(0u64, 0u64); 4];
    let seen = run(
        &mut paced,
        &mut stream,
        12,
        |paced, _stream, slot, n| {
            if n < 4 {
                return;
            }
            let memory = paced.buffer(slot).unwrap();
            for y in (0..1500).step_by(15) {
                for x in (0..2000).step_by(25) {
                    let at = y * stride + 2 * x;
                    let v =
                        u64::from(byte_at(memory, at)) | u64::from(byte_at(memory, at + 1)) << 8;
                    let site = &mut sites[(y % 2) * 2 + x % 2];
                    site.0 += v;
                    site.1 += 1;
                }
            }
        },
        |_, _| {},
    );
    assert_eq!(seen.sequences.len(), 12);
    let means: Vec<f64> = sites
        .iter()
        .map(|&(sum, count)| sum as f64 / count.max(1) as f64)
        .collect();
    let mean = means.iter().sum::<f64>() / 4.0;
    // The black level assumed at 10 bits is 64, the white 1023.
    assert!(
        mean > 64.0 + 16.0 && mean < 1023.0 - 16.0,
        "mean {mean}: {means:?}"
    );
    // BGGR: green at (0, 1) and (1, 0), above blue (0, 0) and red (1, 1).
    let green = means[1].min(means[2]);
    assert!(green > means[0] && green > means[3], "{means:?}");
    println!("bench: 12 frames of xx2000 2000x1500 BGGR10, mean {mean:.1}, sites {means:?}");
    stop(&mut paced, stream);
}

#[test]
fn scenarios_are_named_for_the_pipeline_flag() {
    for s in Scenario::ALL {
        assert_eq!(Scenario::parse(s.name()), Some(s));
    }
    for later in ["gone", "gpu-loss", "", "Steady"] {
        assert_eq!(Scenario::parse(later), None);
    }
}

/// The two fault scenarios the pipeline's flag needs tonight: a buffer in
/// error at frame 90 comes back as such and the stream goes on; after
/// frame 120 of a stall nothing starts, and a bounded wait says so.
#[test]
fn stall_and_buffer_error_scenarios() {
    for scenario in [Scenario::BufferError, Scenario::Stall] {
        let mut paced = Paced::new(PacedConfig::new(scenario)).unwrap();
        let (_media, _path, mut stream) = start(&mut paced, Lane::Map);
        let mut ready = [Ready::default(); 8];
        let mut out = Outcomes::new();
        let (mut captured, mut errors, mut last_sof) = (0u32, Vec::new(), None);
        let bound = 4 * paced.period_ns();
        loop {
            let n = paced.wait_timeout(&mut ready, Some(bound)).unwrap();
            if n == 0 {
                break;
            }
            for r in ready[..n].iter().copied() {
                out.clear();
                stream.on_ready(&mut paced, r, &mut out);
                for o in out.iter() {
                    match o {
                        Outcome::StartOfFrame { frame, .. } => last_sof = Some(frame),
                        Outcome::Captured { slot, .. } => {
                            captured += 1;
                            let mut back = Outcomes::new();
                            stream.release(&mut paced, slot, &mut back);
                        }
                        Outcome::BufferError { done } => errors.push(done.sequence),
                        other => panic!("unexpected {other:?}"),
                    }
                }
            }
            if scenario == Scenario::BufferError && captured >= 100 {
                break;
            }
        }
        match scenario {
            Scenario::BufferError => {
                assert_eq!(errors, [ERROR_FRAME as u32]);
                assert!(captured >= 100);
            }
            _ => {
                // Frames 0..=120 started; the stall ended the waits.
                assert_eq!(last_sof, Some(STALL_LAST_FRAME as u32));
                assert!(errors.is_empty());
                assert!(paced.counters().timeouts >= 1);
            }
        }
        println!(
            "S2 {}: {captured} captured, errors at {errors:?}, last start of frame {last_sof:?}",
            scenario.name()
        );
        stop(&mut paced, stream);
    }
}
