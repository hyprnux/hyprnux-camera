//! The daemon in this process, served over socket pairs to fake relays (no
//! PipeWire): the whole flow with stamps read back through the mapped
//! buffers, starving consumers, hostile peers, every format and size.

use std::collections::VecDeque;
use std::num::NonZeroU32;
use std::os::fd::{AsFd, OwnedFd};
use std::path::Path;
use std::thread::{self, JoinHandle};

use hyprnux_camera_stack_proto::testing::{open_720p, sealed_memfd, FakeError, FakeRelay};
use hyprnux_camera_stack_proto::{
    encode, AddBuffers, BufferCount, CameraId, ClientName, Connection, Envelope, FrameReady, Hello,
    Layout, LayoutKind, Listener, MemoryKind, Message, OpenStream, PeerCredentials, PixelFormat,
    RecvError, RefuseReason, Role, SendError, Size, SlotBuffer, SlotId, SlotSet, SocketPath,
    StreamOpened, StreamOptions, StreamState, MAX_DATAGRAM_BYTES, VERSION,
};
use hyprnux_camera_stack_uapi::{
    DmaBuf, EventSet, FrameClock, MappedMemfd, SealedMemfd, UapiError, UdmabufDevice,
    UDMABUF_DEVICE,
};

use crate::daemon::Daemon;
use crate::pattern::{self, Pattern};

fn own_uid() -> u32 {
    rustix::process::getuid().as_raw()
}

/// True, with a `skipped:` line, when `/dev/udmabuf` does not exist (the open
/// fails with ENOENT on that path): the build container has no such device
/// node. Any other failure (a device that is there but cannot be opened) is
/// not this case: the test goes on and fails as before.
fn skipped_without_udmabuf() -> bool {
    let absent = matches!(
        UdmabufDevice::open(Path::new(UDMABUF_DEVICE)),
        Err(UapiError::OpenDevice { source, .. }) if source.kind() == std::io::ErrorKind::NotFound
    );
    if absent {
        eprintln!("skipped: {UDMABUF_DEVICE} does not exist (build container)");
    }
    absent
}

/// A daemon thread serving `count` socket pairs, the seat owned by
/// `seat_owner`; it returns once every client is gone.
fn daemon(seat_owner: u32, count: usize) -> (Vec<Connection>, JoinHandle<()>) {
    daemon_with(seat_owner, count, |_| {})
}

fn daemon_with(
    seat_owner: u32,
    count: usize,
    tune: impl Fn(&Connection),
) -> (Vec<Connection>, JoinHandle<()>) {
    let (ends, clients): (Vec<_>, Vec<_>) = (0..count).map(|_| Connection::pair().unwrap()).unzip();
    ends.iter().for_each(&tune);
    let thread = thread::spawn(move || {
        let mut daemon = Daemon::new(None, Some(seat_owner)).unwrap();
        for end in ends {
            let peer = end.peer_credentials().unwrap();
            daemon.adopt(end, peer);
        }
        daemon.run().unwrap();
    });
    (clients, thread)
}

fn relay(seat_owner: u32) -> (FakeRelay, JoinHandle<()>) {
    let (mut clients, thread) = daemon(seat_owner, 1);
    (FakeRelay::new(clients.remove(0)), thread)
}

/// The consumer's side of the buffers: each slot's memfd mapped, and its
/// udmabuf when the stream uses them.
struct Ring {
    pattern: Pattern,
    slots: Vec<(SlotId, MappedMemfd, Option<DmaBuf>)>,
}

impl Ring {
    /// Allocates the opened stream's buffers as the relay does (sealed
    /// memfds, udmabufs of them) and hands them over with AddBuffers.
    fn load(relay: &mut FakeRelay, opened: StreamOpened, memory: MemoryKind) -> Self {
        let size = u64::from(opened.layout.buffer_size());
        let device = (memory == MemoryKind::MemfdUdmabuf)
            .then(|| UdmabufDevice::open(Path::new(UDMABUF_DEVICE)).unwrap());
        let mut buffers = Vec::new();
        let mut slots = Vec::new();
        for slot in opened.slots.iter() {
            let memfd = SealedMemfd::create(c"hyprnux-camera-test-slot", size).unwrap();
            let udmabuf = device.as_ref().map(|device| device.create(&memfd).unwrap());
            buffers.push(SlotBuffer {
                slot,
                memfd: clone(&memfd),
                udmabuf: udmabuf.as_ref().map(clone),
            });
            slots.push((slot, memfd.into_mapped().unwrap(), udmabuf));
        }
        let add = AddBuffers::new(memory, buffers).unwrap();
        assert!(matches!(
            relay.request(Message::AddBuffers(add)),
            Ok(Message::Ack)
        ));
        Self {
            pattern: Pattern::new(opened.layout),
            slots,
        }
    }

    /// Whether `frame`'s slot carries exactly its stamp: `Some(true)` when
    /// whole and right, `Some(false)` when whole but another frame's
    /// (stale), `None` when torn. Through the udmabuf too when there is one.
    fn check(&mut self, frame: &FrameReady) -> Option<bool> {
        let pattern = self.pattern;
        let (_, mapping, udmabuf) = self
            .slots
            .iter_mut()
            .find(|(slot, ..)| *slot == frame.slot)
            .unwrap();
        let level = pattern.read_stamp(mapping.as_mut_slice())?;
        let expected = pattern::stamp_level(frame.sequence);
        if let Some(udmabuf) = udmabuf {
            // The stamp's first row through the udmabuf's own pages.
            let word = udmabuf.read_u64(0).unwrap();
            if word.to_le_bytes() != [level; 8] {
                return None;
            }
        }
        Some(level == expected)
    }
}

fn clone(fd: &impl AsFd) -> OwnedFd {
    fd.as_fd().try_clone_to_owned().unwrap()
}

fn frame(relay: &mut FakeRelay) -> FrameReady {
    match relay.next_event().unwrap() {
        Message::FrameReady(frame) => frame,
        other => panic!("expected FrameReady, got {:?}", other.kind()),
    }
}

/// What a consumer saw over a run of frames.
#[derive(Debug, Default)]
struct Seen {
    frames: u64,
    torn: u64,
    stale: u64,
    /// Consecutive FrameReady more than 1.5 periods apart: outputs skipped.
    output_gaps: u64,
    /// The outputs the daemon said it skipped.
    skipped: u64,
    /// Capture gaps over 1.5 periods: frames whose sequence or timestamp
    /// advance the skipped outputs do not explain (the frame clock lost one).
    capture_gaps: u64,
    last: Option<(u64, u64)>,
}

impl Seen {
    fn take(&mut self, ring: &mut Ring, frame: &FrameReady, period: u64) {
        self.frames += 1;
        match ring.check(frame) {
            None => self.torn += 1,
            Some(false) => self.stale += 1,
            Some(true) => {}
        }
        self.skipped += u64::from(frame.outputs_skipped);
        if let Some((sequence, timestamp)) = self.last {
            let advance = frame.sequence - sequence;
            let elapsed = frame.timestamp_ns - timestamp;
            if elapsed * 2 > period * 3 {
                self.output_gaps += 1;
            }
            if advance != 1 + u64::from(frame.outputs_skipped) || elapsed != advance * period {
                self.capture_gaps += 1;
            }
        }
        self.last = Some((frame.sequence, frame.timestamp_ns));
    }
}

/// Reads `count` frames, keeping each slot until `hold` newer frames have
/// arrived (0: released at once).
fn consume(relay: &mut FakeRelay, ring: &mut Ring, seen: &mut Seen, count: u64, hold: usize) {
    let mut held = VecDeque::new();
    for _ in 0..count {
        let frame = frame(relay);
        seen.take(ring, &frame, frame.duration_ns.get());
        held.push_back(frame.slot);
        while held.len() > hold {
            relay.release(held.pop_front().unwrap()).unwrap();
        }
    }
    held.into_iter()
        .for_each(|slot| relay.release(slot).unwrap());
}

fn open(relay: &mut FakeRelay, memory: MemoryKind) -> (Ring, u64) {
    relay.hello(Role::Relay).unwrap();
    let opened = relay.open_stream(open_720p(memory).unwrap()).unwrap();
    (Ring::load(relay, opened, memory), 35_000_000)
}

fn whole_flow(memory: MemoryKind) {
    let (mut relay, daemon) = relay(own_uid());
    let welcome = relay.hello(Role::Relay).unwrap();
    assert_eq!(welcome.version.major, 1);
    let cameras = relay.list_cameras().unwrap();
    assert_eq!(cameras.as_slice()[0].id.as_str(), pattern::CAMERA_ID);
    assert_eq!(relay.status().unwrap().stream, StreamState::Idle);
    let opened = relay.open_stream(open_720p(memory).unwrap()).unwrap();
    assert_eq!(opened.layout.buffer_size(), 1_384_448);
    let mut ring = Ring::load(&mut relay, opened, memory);
    assert_eq!(relay.status().unwrap().stream, StreamState::Opened);
    relay.start().unwrap();
    let mut seen = Seen::default();
    consume(&mut relay, &mut ring, &mut seen, 300, 0);
    let status = relay.status().unwrap();
    assert_eq!(status.stream, StreamState::Streaming);
    relay.stop().unwrap();
    relay.close().unwrap();
    assert_eq!(relay.status().unwrap().stream, StreamState::Idle);
    eprintln!("whole flow {memory:?}: {seen:?}, status {status:?}");
    assert_eq!((seen.frames, seen.torn, seen.stale), (300, 0, 0));
    assert_eq!(
        (seen.capture_gaps, seen.output_gaps, seen.skipped),
        (0, 0, 0)
    );
    drop(relay);
    daemon.join().unwrap();
}

#[test]
fn the_whole_flow_over_memfds() {
    whole_flow(MemoryKind::Memfd);
}

#[test]
fn the_whole_flow_over_udmabufs() {
    if skipped_without_udmabuf() {
        return;
    }
    whole_flow(MemoryKind::MemfdUdmabuf);
}

/// Stage 2 pass item 9: a consumer holding each buffer 3 frame periods,
/// then one holding every slot for 10 frames.
#[test]
fn starving_consumers_lose_outputs_never_timestamps() {
    if skipped_without_udmabuf() {
        return;
    }
    let (mut relay, daemon) = relay(own_uid());
    let (mut ring, period) = open(&mut relay, MemoryKind::MemfdUdmabuf);
    relay.start().unwrap();
    let mut slow = Seen::default();
    consume(&mut relay, &mut ring, &mut slow, 300, 3);
    eprintln!("holding 3 periods: {slow:?}");
    assert_eq!((slow.frames, slow.torn, slow.stale), (300, 0, 0));
    assert_eq!(slow.capture_gaps, 0);

    // Every slot held for 10 frame periods, then released.
    let mut hog = Seen::default();
    let held: Vec<_> = (0..4).map(|_| frame(&mut relay)).collect();
    held.iter()
        .for_each(|frame| hog.take(&mut ring, frame, period));
    pause(10 * period);
    held.iter()
        .for_each(|frame| relay.release(frame.slot).unwrap());
    consume(&mut relay, &mut ring, &mut hog, 20, 0);
    eprintln!("holding every slot 10 periods: {hog:?}");
    assert_eq!((hog.torn, hog.stale, hog.capture_gaps), (0, 0, 0));
    assert!(hog.skipped >= 9, "{hog:?}");
    let status = relay.status().unwrap();
    assert_eq!(status.outputs_skipped, hog.skipped);
    relay.close().unwrap();
    drop(relay);
    daemon.join().unwrap();
}

/// FrameReady never waits behind a full relay socket: with the daemon's
/// send buffer at its minimum and a relay that stops reading, frames are
/// counted skipped and the relay keeps its connection.
#[test]
fn a_relay_that_stops_reading_loses_frames_not_its_connection() {
    let (mut clients, daemon) = daemon_with(own_uid(), 1, |end| {
        rustix::net::sockopt::set_socket_send_buffer_size(end, 1).unwrap();
    });
    let mut relay = FakeRelay::new(clients.remove(0));
    let (mut ring, period) = open(&mut relay, MemoryKind::Memfd);
    relay.start().unwrap();
    pause(20 * period);
    let mut seen = Seen::default();
    consume(&mut relay, &mut ring, &mut seen, 40, 0);
    let status = relay.status().unwrap();
    eprintln!("stopped reading 20 periods: {seen:?}, status {status:?}");
    assert!(status.outputs_skipped > 0);
    assert_eq!((seen.torn, seen.stale, seen.capture_gaps), (0, 0, 0));
    relay.close().unwrap();
    drop(relay);
    daemon.join().unwrap();
}

#[test]
fn every_format_and_size_streams_its_stamp() {
    let (mut relay, daemon) = relay(own_uid());
    relay.hello(Role::Relay).unwrap();
    let camera = relay.list_cameras().unwrap().as_slice()[0].clone();
    for format in PixelFormat::ALL {
        for &size in camera.sizes.as_slice() {
            // r5 finding 1: the packed layout a MemFd consumer reads, and the
            // linear one, are the daemon's for every format and size.
            for kind in [LayoutKind::Linear, LayoutKind::Packed] {
                let open = OpenStream {
                    size,
                    format,
                    layout: kind,
                    buffers: BufferCount::new(2).unwrap(),
                    ..open_720p(MemoryKind::Memfd).unwrap()
                };
                let opened = relay.open_stream(open).unwrap();
                assert_eq!(
                    opened.layout,
                    Layout::of_kind(format, size, kind).unwrap(),
                    "{format:?} {size:?} {kind:?}"
                );
                let mut ring = Ring::load(&mut relay, opened, MemoryKind::Memfd);
                relay.start().unwrap();
                let frame = frame(&mut relay);
                assert_eq!(
                    ring.check(&frame),
                    Some(true),
                    "{format:?} {size:?} {kind:?}"
                );
                relay.close().unwrap();
            }
        }
    }
    drop(relay);
    daemon.join().unwrap();
}

#[test]
fn bad_requests_are_refused_and_the_stream_lives_on() {
    let (mut relay, daemon) = relay(own_uid());
    relay.hello(Role::Relay).unwrap();
    // Settings options with mistakes, or not TOML at all: journal notes,
    // never a refusal (TREATMENT.md 4.6); the stream opens.
    for text in ["{\"x\":1}", "brightness = 9\ncontrst = 1\n"] {
        let mut open = open_720p(MemoryKind::Memfd).unwrap();
        open.options = StreamOptions::new(text.into()).unwrap();
        relay.open_stream(open).unwrap();
        relay.close().unwrap();
    }
    let mut open = open_720p(MemoryKind::Memfd).unwrap();
    open.camera = CameraId::new("virtual-9").unwrap();
    assert_eq!(
        refused(relay.open_stream(open)),
        RefuseReason::UnknownCamera
    );
    let open = OpenStream {
        size: Size::new(1000, 500).unwrap(),
        ..open_720p(MemoryKind::Memfd).unwrap()
    };
    assert_eq!(refused(relay.open_stream(open)), RefuseReason::Unsupported);

    // The fake relay sends plain memfds as udmabufs: refused whole.
    relay
        .open_stream(open_720p(MemoryKind::MemfdUdmabuf).unwrap())
        .unwrap();
    assert_eq!(refused(relay.add_buffers()), RefuseReason::InvalidBuffers);
    assert_eq!(refused(relay.start()), RefuseReason::State);
    relay.close().unwrap();

    // Memfds without seals, or too small: refused whole.
    for memfd in [unsealed_memfd(1_384_448), sealed_memfd(1_380_352).unwrap()] {
        relay
            .open_stream(open_720p(MemoryKind::Memfd).unwrap())
            .unwrap();
        let buffers = SlotSet::first(BufferCount::new(4).unwrap())
            .iter()
            .map(|slot| SlotBuffer {
                slot,
                memfd: clone(&memfd),
                udmabuf: None,
            })
            .collect();
        let add = AddBuffers::new(MemoryKind::Memfd, buffers).unwrap();
        let reason = refused(relay.request(Message::AddBuffers(add)));
        assert_eq!(reason, RefuseReason::InvalidBuffers);
        relay.close().unwrap();
    }

    // Real buffers after the refusals: the stream runs.
    let opened = relay
        .open_stream(open_720p(MemoryKind::Memfd).unwrap())
        .unwrap();
    let mut ring = Ring::load(&mut relay, opened, MemoryKind::Memfd);
    relay.start().unwrap();
    let frame = frame(&mut relay);
    assert_eq!(ring.check(&frame), Some(true));
    relay.close().unwrap();
    drop(relay);
    daemon.join().unwrap();
}

fn refused<T>(result: Result<T, FakeError>) -> RefuseReason {
    match result {
        Err(FakeError::Refused(reason)) => reason,
        Err(error) => panic!("expected a refusal, got {error}"),
        Ok(_) => panic!("expected a refusal, got an answer"),
    }
}

fn unsealed_memfd(size: u64) -> OwnedFd {
    use rustix::fs::{ftruncate, memfd_create, MemfdFlags};
    let fd = memfd_create("hyprnux-camera-test-unsealed", MemfdFlags::CLOEXEC).unwrap();
    ftruncate(&fd, size).unwrap();
    fd
}

/// One hostile peer per case next to a well-behaved one: the hostile one is
/// disconnected, the other is still served.
#[test]
fn hostile_peers_are_disconnected_and_the_daemon_lives() {
    let (mut clients, daemon) = daemon(own_uid(), 5);
    let mut good = FakeRelay::new(clients.remove(0));
    good.hello(Role::Control).unwrap();
    let datagram = |message: Message| {
        let mut bytes = [0u8; MAX_DATAGRAM_BYTES];
        let len = encode(
            &Envelope::new(NonZeroU32::new(1), message).unwrap(),
            &mut bytes,
        );
        bytes[..len].to_vec()
    };
    let memfd = sealed_memfd(4096).unwrap();
    let cases: [(&str, Vec<u8>, Vec<&OwnedFd>); 4] = [
        ("garbage", b"not a datagram at all".to_vec(), vec![]),
        ("oversize", vec![0x5a; MAX_DATAGRAM_BYTES + 1], vec![]),
        (
            "wrong fd count",
            datagram(Message::ListCameras),
            vec![&memfd],
        ),
        ("before Hello", datagram(Message::ListCameras), vec![]),
    ];
    for ((case, bytes, fds), connection) in cases.into_iter().zip(clients) {
        let hostile = FakeRelay::new(connection);
        let fds: Vec<_> = fds.iter().map(|fd| fd.as_fd()).collect();
        hostile.send_raw(&bytes, &fds).unwrap();
        assert!(hostile.expect_closed().is_ok(), "{case}");
        assert!(good.list_cameras().is_ok(), "after {case}");
    }
    drop(good);
    daemon.join().unwrap();
}

#[test]
fn roles_follow_the_peer_uid() {
    // The seat belongs to another uid: no relay, but control is granted.
    let (mut clients, daemon) = daemon(own_uid() + 1, 3);
    let mut relay = FakeRelay::new(clients.remove(0));
    assert!(matches!(
        relay.hello(Role::Relay),
        Err(FakeError::Refused(RefuseReason::Role))
    ));
    assert!(relay.expect_closed().is_ok());
    let mut control = FakeRelay::new(clients.remove(0));
    control.hello(Role::Control).unwrap();
    let result = control.open_stream(open_720p(MemoryKind::Memfd).unwrap());
    assert!(matches!(
        result,
        Err(FakeError::Refused(RefuseReason::Role))
    ));
    let mut admin = FakeRelay::new(clients.remove(0));
    assert!(matches!(
        admin.hello(Role::Admin),
        Err(FakeError::Refused(RefuseReason::Role))
    ));
    drop((relay, control, admin));
    daemon.join().unwrap();
}

/// 12 connections from one uid, then 30 from 30 other uids: 8 of the first
/// are taken (the per-uid cap), then 24 of the others (the total cap).
#[test]
fn connections_are_capped_per_uid_and_in_total() {
    let uids = (0..42).map(|n| if n < 12 { 5000 } else { 5000 + n });
    let (ends, clients): (Vec<_>, Vec<_>) = uids
        .map(|uid| {
            let (end, client) = Connection::pair().unwrap();
            ((end, uid), client)
        })
        .unzip();
    let daemon = thread::spawn(move || {
        let mut daemon = Daemon::new(None, Some(own_uid())).unwrap();
        for (end, uid) in ends {
            let peer = PeerCredentials {
                uid,
                ..end.peer_credentials().unwrap()
            };
            daemon.adopt(end, peer);
        }
        daemon.run().unwrap();
    });
    let served: Vec<bool> = clients
        .into_iter()
        .map(|client| FakeRelay::new(client).hello(Role::Control).is_ok())
        .collect();
    let taken = |range: std::ops::Range<usize>| served[range].iter().filter(|&&ok| ok).count();
    assert_eq!(taken(0..12), crate::daemon::MAX_CLIENTS_PER_UID);
    assert_eq!(
        taken(12..42),
        crate::daemon::MAX_CLIENTS - crate::daemon::MAX_CLIENTS_PER_UID
    );
    daemon.join().unwrap();
}

#[test]
fn one_relay_per_uid() {
    let (mut clients, daemon) = daemon(own_uid(), 2);
    let mut first = FakeRelay::new(clients.remove(0));
    let mut second = FakeRelay::new(clients.remove(0));
    first.hello(Role::Relay).unwrap();
    assert!(matches!(
        second.hello(Role::Relay),
        Err(FakeError::Refused(RefuseReason::Busy))
    ));
    drop((first, second));
    daemon.join().unwrap();
}

/// A client that sends requests and never reads its replies: once the
/// socket is full and its queue reaches the limit it is disconnected.
#[test]
fn a_client_that_stops_draining_is_disconnected() {
    let (mut clients, daemon) = daemon(own_uid(), 2);
    let mut good = FakeRelay::new(clients.remove(0));
    good.hello(Role::Control).unwrap();
    let flooder = clients.remove(0);
    let hello = Hello {
        version: VERSION,
        role: Role::Control,
        name: ClientName::new("flooder").unwrap(),
    };
    let request = |id: u32, message| Envelope::new(NonZeroU32::new(id), message).unwrap();
    flooder.send(&request(1, Message::Hello(hello))).unwrap();
    let mut sent = 0u32;
    let closed = loop {
        match flooder.send(&request(sent + 2, Message::GetStatus)) {
            Ok(()) => sent += 1,
            Err(SendError::WouldBlock) => wait_writable(&flooder),
            Err(SendError::Closed) => break true,
            Err(SendError::Io(error)) => panic!("{error}"),
        }
        if sent == 1_000_000 {
            break false;
        }
    };
    assert!(closed, "still connected after {sent} unread replies");
    let mut replies = 0;
    loop {
        match flooder.recv() {
            Ok(_) => replies += 1,
            Err(RecvError::WouldBlock) => flooder.wait_readable().unwrap(),
            Err(RecvError::Closed) => break,
            Err(error) => panic!("{error}"),
        }
    }
    eprintln!("flooder: {sent} requests sent, {replies} replies read after the close");
    assert!(good.list_cameras().is_ok());
    drop((good, flooder));
    daemon.join().unwrap();
}

fn wait_writable(connection: &Connection) {
    use rustix::event::{poll, PollFd, PollFlags};
    let mut fds = [PollFd::new(connection, PollFlags::OUT)];
    poll(&mut fds, None).unwrap();
}

/// Blocks for `ns` on a timerfd (no sleep: the workspace forbids it).
fn pause(ns: u64) {
    let clock = FrameClock::start(ns).unwrap();
    let events = EventSet::new().unwrap();
    events.add(clock.as_fd(), 0).unwrap();
    events.wait(&mut Vec::new()).unwrap();
}

/// The daemon's start over a real path (in HYPRNUX_CAMERA_TEST_RUN_DIR;
/// without it the test says so and checks nothing): a socket nobody answers
/// on is replaced, a live one or any other file is left alone.
#[test]
fn a_stale_socket_is_replaced_and_a_live_one_is_not() {
    let Some(dir) = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR") else {
        println!("skipped: HYPRNUX_CAMERA_TEST_RUN_DIR is not set");
        return;
    };
    // Short names: the whole path must fit sun_path (107 bytes).
    let dir = Path::new(&dir).join("dl");
    std::fs::create_dir_all(&dir).unwrap();
    let path = SocketPath::new(dir.join("d.sock")).unwrap();
    let _ = std::fs::remove_file(path.as_path());

    drop(Listener::bind(&path).unwrap());
    let listener = crate::listen(&path).unwrap();
    let _client = Connection::connect(&path).unwrap();
    assert!(listener.accept().unwrap().is_some());

    let live = crate::listen(&path).unwrap_err().to_string();
    assert!(live.starts_with("another daemon serves"), "{live}");
    assert!(Connection::connect(&path).is_ok());
    drop(listener);
    std::fs::remove_file(path.as_path()).unwrap();

    std::fs::write(path.as_path(), b"").unwrap();
    let other = crate::listen(&path).unwrap_err().to_string();
    assert!(other.ends_with("exists and is not a socket"), "{other}");
    std::fs::remove_file(path.as_path()).unwrap();
    let left = std::fs::read_dir(&dir).unwrap().count();
    assert_eq!(left, 0, "the temporary names are all gone");
}

/// A command line with `--slow-gpu 150` on `pipeline`.
fn slow_gpu_args(pipeline: &str) -> impl Iterator<Item = String> {
    [
        "--pipeline",
        pipeline,
        "--socket",
        "/run/slow-gpu-test.sock",
        "--slow-gpu",
        "150",
    ]
    .map(String::from)
    .into_iter()
}

/// The slow-GPU knob is for the fake pipelines: refused with the camera
/// and the virtual pipeline.
#[cfg(feature = "fake-camera")]
#[test]
fn the_slow_gpu_knob_is_for_fake_pipelines_only() {
    let fake = crate::parse(slow_gpu_args("fake:steady")).map(|o| o.slow_gpu);
    assert!(matches!(fake, Ok(Some(_))));
    for pipeline in ["ipu6", "virtual"] {
        match crate::parse(slow_gpu_args(pipeline)) {
            Err(crate::Usage(line)) => assert!(line.contains("fake:<scenario> only"), "{line}"),
            Ok(_) => panic!("--slow-gpu accepted with {pipeline}"),
        }
    }
}

/// The fake camera's padded pitch is whole bytes, for the fake pipelines
/// only.
#[cfg(feature = "fake-camera")]
#[test]
fn the_fake_pitch_is_for_fake_pipelines_only() {
    let args = |pipeline: &str, pitch: &str| {
        [
            "--pipeline",
            pipeline,
            "--socket",
            "/run/fake-pitch-test.sock",
            "--fake-pitch",
            pitch,
        ]
        .map(String::from)
        .into_iter()
    };
    let fake = crate::parse(args("fake:steady", "4864")).map(|o| o.fake_pitch);
    assert!(matches!(fake, Ok(Some(4864))));
    match crate::parse(args("fake:steady", "4.8k")) {
        Err(crate::Usage(line)) => assert!(line.contains("whole bytes"), "{line}"),
        Ok(_) => panic!("--fake-pitch 4.8k accepted"),
    }
    for pipeline in ["ipu6", "virtual"] {
        match crate::parse(args(pipeline, "4864")) {
            Err(crate::Usage(line)) => assert!(line.contains("fake:<scenario> only"), "{line}"),
            Ok(_) => panic!("--fake-pitch accepted with {pipeline}"),
        }
    }
}

/// The bench's sensors are named presets, for the fake pipelines only.
#[cfg(feature = "fake-camera")]
#[test]
fn the_fake_sensors_are_presets_for_fake_pipelines_only() {
    let args = |pipeline: &str, sensors: &str| {
        [
            "--pipeline",
            pipeline,
            "--socket",
            "/run/fake-sensor-test.sock",
            "--fake-sensor",
            sensors,
        ]
        .map(String::from)
        .into_iter()
    };
    let names = |options: crate::Options| -> Vec<String> {
        options
            .fake_sensors
            .iter()
            .map(|s| s.entity.clone())
            .collect()
    };
    let fake = crate::parse(args("fake:steady", "mono,unknown")).map(names);
    assert!(
        matches!(&fake, Ok(n) if n == &["xx0100 6-0010", "xx2000 5-0010"]),
        "{:?}",
        fake.as_ref().err()
    );
    match crate::parse(args("fake:steady", "unknown,ov99")) {
        Err(crate::Usage(line)) => assert!(line.contains("unknown, mono, ov02e10"), "{line}"),
        Ok(_) => panic!("--fake-sensor ov99 accepted"),
    }
    match crate::parse(args("ipu6", "unknown")) {
        Err(crate::Usage(line)) => assert!(line.contains("fake:<scenario> only"), "{line}"),
        Ok(_) => panic!("--fake-sensor accepted with ipu6"),
    }
}

/// A build without `fake-camera` (the package's) has no slow-GPU knob:
/// `--slow-gpu` is an unknown argument, exit 64.
#[cfg(not(feature = "fake-camera"))]
#[test]
fn a_build_without_the_fake_has_no_slow_gpu_knob() {
    for pipeline in ["ipu6", "virtual"] {
        match crate::parse(slow_gpu_args(pipeline)) {
            Err(crate::Usage(line)) => assert!(line.contains("unknown argument"), "{line}"),
            Ok(_) => panic!("--slow-gpu accepted with {pipeline}"),
        }
    }
}

/// A command line with `--inject-device-loss VALUE` on `pipeline`.
fn inject_args(pipeline: &str, value: &str) -> impl Iterator<Item = String> {
    [
        "--pipeline",
        pipeline,
        "--socket",
        "/run/inject-test.sock",
        "--inject-device-loss",
        value,
    ]
    .map(String::from)
    .into_iter()
}

/// The device-loss injection is for the fake pipelines: refused with the
/// camera and the virtual pipeline; a value that is not a frame and a point
/// is refused whatever the pipeline.
#[cfg(feature = "fault-injection")]
#[test]
fn the_device_loss_injection_is_refused_outside_fake_pipelines() {
    for pipeline in ["ipu6", "virtual"] {
        match crate::parse(inject_args(pipeline, "100")) {
            Err(crate::Usage(line)) => assert_eq!(
                line,
                "--inject-device-loss works with --pipeline fake:<scenario> only"
            ),
            Ok(_) => panic!("--inject-device-loss accepted with {pipeline}"),
        }
    }
    for wrong in ["", "x", "100:later", "-1", "4294967296"] {
        match crate::parse(inject_args("ipu6", wrong)) {
            Err(crate::Usage(line)) => assert!(line.contains("FRAME:submit"), "{line}"),
            Ok(_) => panic!("--inject-device-loss {wrong:?} accepted"),
        }
    }
}

/// The option repeats: the losses come in the order given, each with its
/// point (the completion when none is said).
#[cfg(all(feature = "fake-camera", feature = "fault-injection"))]
#[test]
fn the_device_loss_injection_repeats_in_the_order_given() {
    use crate::camera::inject::Loss;
    use hyprnux_camera_stack_gpu::LossPoint;

    let args = [
        "--pipeline",
        "fake:steady",
        "--socket",
        "/run/inject-test.sock",
        "--inject-device-loss",
        "100",
        "--inject-device-loss",
        "250:submit",
    ]
    .map(String::from)
    .into_iter();
    let losses = crate::parse(args).map(|o| o.inject_device_loss);
    let expected = [
        Loss {
            frame: 100,
            point: LossPoint::Completion,
        },
        Loss {
            frame: 250,
            point: LossPoint::Submit,
        },
    ];
    assert!(
        matches!(&losses, Ok(l) if l == &expected),
        "{:?}",
        losses.as_ref().err()
    );
}

/// A build without `fault-injection` (the package's) has no such option:
/// `--inject-device-loss` is an unknown argument, exit 64.
#[cfg(not(feature = "fault-injection"))]
#[test]
fn a_build_without_fault_injection_has_no_device_loss_option() {
    for pipeline in ["ipu6", "virtual"] {
        match crate::parse(inject_args(pipeline, "100")) {
            Err(crate::Usage(line)) => assert!(line.contains("unknown argument"), "{line}"),
            Ok(_) => panic!("--inject-device-loss accepted with {pipeline}"),
        }
    }
}

/// A command line on `pipeline`, the socket in `/run/served-test/`, then
/// `extra` flags.
fn served_args(pipeline: &str, extra: &[&str]) -> impl Iterator<Item = String> {
    let mut args = vec![
        "--pipeline",
        pipeline,
        "--socket",
        "/run/served-test/stack.sock",
    ];
    args.extend_from_slice(extra);
    args.into_iter()
        .map(String::from)
        .collect::<Vec<_>>()
        .into_iter()
}

/// The real pipeline reads the drivers in `/sys` and keeps the `served`
/// file in the socket's folder.
#[test]
fn the_real_pipeline_reads_sys_and_keeps_the_served_file_beside_its_socket() {
    let options = crate::parse(served_args("ipu6", &[])).unwrap();
    assert_eq!(
        crate::sys_root(&options),
        Some(Path::new("/sys").to_owned())
    );
    assert_eq!(
        crate::served_file(&options),
        Some(Path::new("/run/served-test/served").to_owned())
    );
}

/// A fake pipeline given no `--sys-root` has no tree, so it never reads the
/// machine's own `/sys`; given one, it reads that. `--served-file` replaces
/// the place beside the socket.
#[cfg(feature = "fake-camera")]
#[test]
fn a_fake_pipeline_has_no_sys_root_unless_given_one() {
    let options = crate::parse(served_args("fake:steady", &[])).unwrap();
    assert_eq!(crate::sys_root(&options), None);
    assert_eq!(
        crate::served_file(&options),
        Some(Path::new("/run/served-test/served").to_owned())
    );
    let given = served_args(
        "fake:steady",
        &["--sys-root", "/run/tree", "--served-file", "/run/tree/s1"],
    );
    let options = crate::parse(given).unwrap();
    assert_eq!(
        crate::sys_root(&options),
        Some(Path::new("/run/tree").to_owned())
    );
    assert_eq!(
        crate::served_file(&options),
        Some(Path::new("/run/tree/s1").to_owned())
    );
}

/// `--sys-root` and `--served-file` are for the fake pipelines: refused with
/// the camera and the virtual pipeline.
#[cfg(feature = "fake-camera")]
#[test]
fn the_sys_root_and_the_served_file_are_for_fake_pipelines_only() {
    for flag in ["--sys-root", "--served-file"] {
        for pipeline in ["ipu6", "virtual"] {
            match crate::parse(served_args(pipeline, &[flag, "/run/tree"])) {
                Err(crate::Usage(line)) => {
                    assert!(line.contains(flag), "{line}");
                    assert!(line.contains("fake:<scenario> only"), "{line}");
                }
                Ok(_) => panic!("{flag} accepted with {pipeline}"),
            }
        }
    }
}

/// A build without `fake-camera` (the package's) has neither flag: each is
/// an unknown argument, exit 64.
#[cfg(not(feature = "fake-camera"))]
#[test]
fn a_build_without_the_fake_has_no_sys_root_or_served_file_flags() {
    for flag in ["--sys-root", "--served-file"] {
        match crate::parse(served_args("ipu6", &[flag, "/run/tree"])) {
            Err(crate::Usage(line)) => assert!(line.contains("unknown argument"), "{line}"),
            Ok(_) => panic!("{flag} accepted by the package's build"),
        }
    }
}

/// `--fake-stock-drivers` makes the fake answer with the kernel's own
/// drivers; without it the fake answers with DKMS's.
#[cfg(feature = "fake-camera")]
#[test]
fn the_stock_drivers_switch_is_off_unless_given_to_a_fake_pipeline() {
    let options = crate::parse(served_args("fake:steady", &[])).unwrap();
    assert!(!options.fake_stock_drivers);
    let options = crate::parse(served_args("fake:steady", &["--fake-stock-drivers"])).unwrap();
    assert!(options.fake_stock_drivers);
    for pipeline in ["ipu6", "virtual"] {
        match crate::parse(served_args(pipeline, &["--fake-stock-drivers"])) {
            Err(crate::Usage(line)) => {
                assert!(line.contains("--fake-stock-drivers"), "{line}");
                assert!(line.contains("fake:<scenario> only"), "{line}");
            }
            Ok(_) => panic!("--fake-stock-drivers accepted with {pipeline}"),
        }
    }
}

/// A build without `fake-camera` (the package's) has no such switch: the
/// flag is refused, with a value or without, and no driver is ever said to
/// be anything but what the machine's own tree says.
#[cfg(not(feature = "fake-camera"))]
#[test]
fn a_build_without_the_fake_has_no_stock_drivers_switch() {
    for extra in [
        &["--fake-stock-drivers"][..],
        &["--fake-stock-drivers", "x"],
    ] {
        for pipeline in ["ipu6", "virtual"] {
            assert!(
                crate::parse(served_args(pipeline, extra)).is_err(),
                "{extra:?} accepted with {pipeline}"
            );
        }
    }
}

/// `--fake-stock-drivers-when FILE` makes the fake answer with the kernel's
/// own drivers once FILE exists; without it the switch is not set.
#[cfg(feature = "fake-camera")]
#[test]
fn the_stock_drivers_when_switch_is_off_unless_given_to_a_fake_pipeline() {
    let options = crate::parse(served_args("fake:steady", &[])).unwrap();
    assert_eq!(options.fake_stock_drivers_when, None);
    let given = served_args(
        "fake:steady",
        &["--fake-stock-drivers-when", "/run/tree/stock"],
    );
    let options = crate::parse(given).unwrap();
    assert_eq!(
        options.fake_stock_drivers_when.as_deref(),
        Some(Path::new("/run/tree/stock"))
    );
    assert!(!options.fake_stock_drivers);
    for pipeline in ["ipu6", "virtual"] {
        let given = served_args(pipeline, &["--fake-stock-drivers-when", "/run/tree/stock"]);
        match crate::parse(given) {
            Err(crate::Usage(line)) => {
                assert!(line.contains("--fake-stock-drivers-when"), "{line}");
                assert!(line.contains("fake:<scenario> only"), "{line}");
            }
            Ok(_) => panic!("--fake-stock-drivers-when accepted with {pipeline}"),
        }
    }
    // A switch that takes a file does not take none.
    assert!(crate::parse(served_args("fake:steady", &["--fake-stock-drivers-when"])).is_err());
}

/// A build without `fake-camera` (the package's) has no such switch either.
#[cfg(not(feature = "fake-camera"))]
#[test]
fn a_build_without_the_fake_has_no_stock_drivers_when_switch() {
    for pipeline in ["ipu6", "virtual"] {
        assert!(
            crate::parse(served_args(
                pipeline,
                &["--fake-stock-drivers-when", "/run/stock"]
            ))
            .is_err(),
            "--fake-stock-drivers-when accepted with {pipeline}"
        );
    }
}
