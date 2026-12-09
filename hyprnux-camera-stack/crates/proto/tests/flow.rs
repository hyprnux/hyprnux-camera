//! The whole flow between the fake daemon and the fake relay over a socket
//! pair (and once over the real listener): handshake, roles, a stream with
//! real memfds, frames and releases, stops, refusals and disconnections.

use std::num::NonZeroU32;
use std::os::fd::{AsFd, OwnedFd};
use std::thread;

use hyprnux_camera_stack_proto::testing::{
    open_720p, sealed_memfd, virtual_camera, FakeDaemon, FakeError, FakeRelay, Served,
    FRAME_PERIOD_NS,
};
use hyprnux_camera_stack_proto::{
    encode, AddBuffers, ClientName, Connection, DecodeError, Envelope, Features, FrameReady, Hello,
    Listener, MemoryKind, Message, MessageKind, Plane, RecvError, RefuseReason, Role, Side,
    SlotBuffer, SlotId, SocketPath, Status, StopReason, StreamState, Version, Welcome,
    HEADER_BYTES, MAGIC, MAX_DATAGRAM_BYTES, MAX_FDS, VERSION,
};
use rustix::fs::{ftruncate, memfd_create, MemfdFlags};

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;
type Fake<T = ()> = std::result::Result<T, FakeError>;

/// Who owns the seat's active session, as logind would say.
#[derive(Clone, Copy)]
enum Seat {
    /// The relay's user.
    Mine,
    /// Another user.
    Other,
    /// Nobody (greeter, or no seat).
    Nobody,
}

/// Runs the fake daemon in its own thread, serving `messages` messages and
/// then doing `after`, and the fake relay on this thread doing `relay`.
/// Returns what the relay returned and what the daemon served.
fn run<T>(
    seat: Seat,
    messages: usize,
    after: impl FnOnce(&mut FakeDaemon) -> Fake + Send + 'static,
    relay: impl FnOnce(&mut FakeRelay) -> Result<T>,
) -> Result<(T, Vec<Served>)> {
    let (daemon_end, relay_end) = Connection::pair()?;
    let uid = relay_end.peer_credentials()?.uid;
    let active = match seat {
        Seat::Mine => Some(uid),
        Seat::Other => Some(uid.wrapping_add(1)),
        Seat::Nobody => None,
    };
    let mut daemon = FakeDaemon::new(daemon_end, virtual_camera()?, active);
    let daemon = thread::spawn(move || -> Fake<Vec<Served>> {
        let served = (0..messages).map(|_| daemon.serve()).collect::<Fake<_>>()?;
        after(&mut daemon)?;
        Ok(served)
    });
    let mut fake = FakeRelay::new(relay_end);
    let result = relay(&mut fake);
    drop(fake);
    let served = daemon.join().map_err(|_| "the daemon thread panicked")?;
    let value = result?;
    Ok((value, served?))
}

fn nothing(_: &mut FakeDaemon) -> Fake {
    Ok(())
}

fn refused<T>(result: Fake<T>) -> Option<RefuseReason> {
    match result {
        Err(FakeError::Refused(reason)) => Some(reason),
        _ => None,
    }
}

fn closed<T>(result: Fake<T>) -> bool {
    matches!(result, Err(FakeError::Recv(RecvError::Closed)))
}

fn frame(relay: &mut FakeRelay) -> Result<FrameReady> {
    match relay.next_event()? {
        Message::FrameReady(frame) => Ok(frame),
        other => Err(format!("expected FrameReady, got {:?}", other.kind()).into()),
    }
}

fn datagram(envelope: &Envelope) -> Vec<u8> {
    let mut buffer = [0u8; MAX_DATAGRAM_BYTES];
    let len = encode(envelope, &mut buffer);
    buffer[..len].to_vec()
}

/// A datagram with a well-formed header around `body`.
fn raw(kind: MessageKind, id: u32, body: &[u8]) -> Vec<u8> {
    let mut datagram = Vec::with_capacity(HEADER_BYTES + body.len());
    datagram.extend(MAGIC.to_le_bytes());
    datagram.extend(kind.code().to_le_bytes());
    datagram.extend(0u16.to_le_bytes());
    datagram.extend(u32::try_from(body.len()).unwrap_or(u32::MAX).to_le_bytes());
    datagram.extend(id.to_le_bytes());
    datagram.extend(body);
    datagram
}

#[test]
fn a_stream_runs_from_hello_to_close() -> Result {
    use MessageKind as K;
    let (daemon_end, relay_end) = Connection::pair()?;
    let uid = relay_end.peer_credentials()?.uid;
    let mut daemon = FakeDaemon::new(daemon_end, virtual_camera()?, Some(uid));
    let daemon = thread::spawn(move || -> Fake<_> {
        let mut served = Vec::new();
        let mut slots = Vec::new();
        // Hello, ListCameras, GetStatus, OpenStream, AddBuffers, Start.
        for _ in 0..6 {
            served.push(daemon.serve()?);
        }
        // Four slots: four frames, then the fifth finds none free.
        for _ in 0..5 {
            slots.push(daemon.publish_frame()?);
        }
        served.push(daemon.serve()?);
        slots.push(daemon.publish_frame()?);
        // ReleaseBuffer twice, GetStatus, Stop, Close, then the end.
        for _ in 0..6 {
            served.push(daemon.serve()?);
        }
        Ok((served, slots))
    });

    let mut relay = FakeRelay::new(relay_end);
    let welcome = relay.hello(Role::Relay)?;
    assert_eq!(welcome.version, VERSION);
    assert_eq!(welcome.features, Features::default());
    let cameras = relay.list_cameras()?;
    assert_eq!(cameras.as_slice(), [virtual_camera()?].as_slice());
    let idle = Status {
        stream: StreamState::Idle,
        frames_ready: 0,
        outputs_skipped: 0,
    };
    assert_eq!(relay.status()?, idle);
    let opened = relay.open_stream(open_720p(MemoryKind::Memfd)?)?;
    // The design's table: NV12 1280x720, stride 1280, buffer 1_384_448.
    assert_eq!(opened.layout.buffer_size(), 1_384_448);
    let luma = Plane {
        offset: 0,
        stride: 1280,
    };
    let chroma = Plane {
        offset: 921_600,
        stride: 1280,
    };
    assert_eq!(opened.layout.planes(), [luma, chroma]);
    assert_eq!(opened.slots.bits(), 0b1111);
    relay.add_buffers()?;
    relay.start()?;
    for sequence in 0..4u64 {
        let frame = frame(&mut relay)?;
        assert_eq!(u64::from(frame.slot.index()), sequence);
        assert_eq!(frame.sequence, sequence);
        assert_eq!(frame.timestamp_ns, sequence * FRAME_PERIOD_NS);
        assert_eq!(frame.duration_ns.get(), FRAME_PERIOD_NS);
        assert_eq!(frame.outputs_skipped, 0);
        assert_eq!(relay.read_stamp(frame.slot)?, sequence);
    }
    relay.release(SlotId::new(0)?)?;
    let frame = frame(&mut relay)?;
    assert_eq!(frame.slot, SlotId::new(0)?);
    assert_eq!(frame.sequence, 5, "sequence 4 was skipped");
    assert_eq!(frame.outputs_skipped, 1);
    assert_eq!(relay.read_stamp(frame.slot)?, 5);
    relay.release(SlotId::new(1)?)?;
    relay.release(SlotId::new(1)?)?;
    let streaming = Status {
        stream: StreamState::Streaming,
        frames_ready: 5,
        outputs_skipped: 1,
    };
    assert_eq!(relay.status()?, streaming);
    relay.stop()?;
    relay.close()?;
    drop(relay);

    let (served, slots) = daemon.join().map_err(|_| "the daemon thread panicked")??;
    let slot = |index| SlotId::new(index).ok();
    assert_eq!(slots, [slot(0), slot(1), slot(2), slot(3), None, slot(0)]);
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Done(K::ListCameras),
            Served::Done(K::GetStatus),
            Served::Done(K::OpenStream),
            Served::Done(K::AddBuffers),
            Served::Done(K::Start),
            Served::Done(K::ReleaseBuffer),
            Served::Done(K::ReleaseBuffer),
            Served::Ignored(K::ReleaseBuffer),
            Served::Done(K::GetStatus),
            Served::Done(K::Stop),
            Served::Done(K::Close),
            Served::PeerClosed,
        ]
    );
    Ok(())
}

#[test]
fn a_refused_hello_closes_the_connection() -> Result {
    let other_major = |relay: &mut FakeRelay| -> Result<Option<RefuseReason>> {
        let hello = Hello {
            version: Version {
                major: VERSION.major + 1,
                minor: 0,
            },
            role: Role::Relay,
            name: ClientName::new("next-relay")?,
        };
        let reason = refused(relay.request(Message::Hello(hello)));
        relay.expect_closed()?;
        Ok(reason)
    };
    let as_role = |role| {
        move |relay: &mut FakeRelay| -> Result<Option<RefuseReason>> {
            let reason = refused(relay.hello(role));
            relay.expect_closed()?;
            Ok(reason)
        }
    };
    let hello = MessageKind::Hello;
    let (reason, served) = run(Seat::Mine, 1, nothing, other_major)?;
    assert_eq!(reason, Some(RefuseReason::Version));
    assert_eq!(served, [Served::Refused(hello, RefuseReason::Version)]);
    // A relay needs the active session: nobody's, or another user's, is not.
    for seat in [Seat::Nobody, Seat::Other] {
        let (reason, served) = run(seat, 1, nothing, as_role(Role::Relay))?;
        assert_eq!(reason, Some(RefuseReason::Role));
        assert_eq!(served, [Served::Refused(hello, RefuseReason::Role)]);
    }
    // Admin is root's alone.
    let (reason, _) = run(Seat::Mine, 1, nothing, as_role(Role::Admin))?;
    assert_eq!(reason, Some(RefuseReason::Role));
    Ok(())
}

#[test]
fn minors_one_apart_meet_at_the_lower() -> Result {
    let next_minor = |relay: &mut FakeRelay| -> Result<Message> {
        let hello = Hello {
            version: Version {
                major: VERSION.major,
                minor: VERSION.minor + 1,
            },
            role: Role::Relay,
            name: ClientName::new("next-relay")?,
        };
        Ok(relay.request(Message::Hello(hello))?)
    };
    let (welcome, _) = run(Seat::Mine, 1, nothing, next_minor)?;
    match welcome {
        Message::Welcome(welcome) => assert_eq!(welcome.version, VERSION),
        other => return Err(format!("expected Welcome, got {:?}", other.kind()).into()),
    }
    Ok(())
}

#[test]
fn control_clients_get_what_their_seat_allows() -> Result {
    use MessageKind as K;
    let role = RefuseReason::Role;
    // Another user's session: a control client may say hello, nothing more.
    let restricted = |relay: &mut FakeRelay| -> Result<Vec<Option<RefuseReason>>> {
        relay.hello(Role::Control)?;
        Ok(vec![
            refused(relay.list_cameras()),
            refused(relay.status()),
            refused(relay.open_stream(open_720p(MemoryKind::Memfd)?)),
        ])
    };
    let (reasons, served) = run(Seat::Other, 4, nothing, restricted)?;
    assert_eq!(reasons, [Some(role); 3]);
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Refused(K::ListCameras, role),
            Served::Refused(K::GetStatus, role),
            Served::Refused(K::OpenStream, role),
        ]
    );
    // Its own session: it lists and asks the status; streams are the relay's.
    let full = |relay: &mut FakeRelay| -> Result<Option<RefuseReason>> {
        relay.hello(Role::Control)?;
        relay.list_cameras()?;
        relay.status()?;
        Ok(refused(relay.open_stream(open_720p(MemoryKind::Memfd)?)))
    };
    let (reason, _) = run(Seat::Mine, 4, nothing, full)?;
    assert_eq!(reason, Some(role));
    Ok(())
}

#[test]
fn requests_out_of_their_phase_are_refused() -> Result {
    use MessageKind as K;
    let state = RefuseReason::State;
    let relay_side = |relay: &mut FakeRelay| -> Result<(Vec<Option<RefuseReason>>, StreamState)> {
        relay.hello(Role::Relay)?;
        let mut reasons = vec![
            refused(relay.start()),
            refused(relay.stop()),
            refused(relay.close()),
        ];
        relay.release(SlotId::new(0)?)?;
        relay.open_stream(open_720p(MemoryKind::Memfd)?)?;
        reasons.push(refused(relay.open_stream(open_720p(MemoryKind::Memfd)?)));
        reasons.push(refused(relay.start()));
        relay.add_buffers()?;
        reasons.push(refused(relay.stop()));
        relay.close()?;
        Ok((reasons, relay.status()?.stream))
    };
    let ((reasons, stream), served) = run(Seat::Mine, 12, nothing, relay_side)?;
    assert_eq!(reasons, [Some(state); 6]);
    assert_eq!(stream, StreamState::Idle);
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Refused(K::Start, state),
            Served::Refused(K::Stop, state),
            Served::Refused(K::Close, state),
            Served::Ignored(K::ReleaseBuffer),
            Served::Done(K::OpenStream),
            Served::Refused(K::OpenStream, state),
            Served::Refused(K::Start, state),
            Served::Done(K::AddBuffers),
            Served::Refused(K::Stop, state),
            Served::Done(K::Close),
            Served::Done(K::GetStatus),
        ]
    );
    Ok(())
}

#[test]
fn anything_before_hello_or_a_second_hello_disconnects() -> Result {
    let early = |relay: &mut FakeRelay| -> Result<bool> { Ok(closed(relay.list_cameras())) };
    let (was_closed, served) = run(Seat::Mine, 1, nothing, early)?;
    assert!(was_closed);
    let list = MessageKind::ListCameras;
    assert_eq!(served, [Served::Disconnected(Some(list), None)]);
    let twice = |relay: &mut FakeRelay| -> Result<bool> {
        relay.hello(Role::Relay)?;
        Ok(closed(relay.hello(Role::Relay)))
    };
    let (was_closed, served) = run(Seat::Mine, 2, nothing, twice)?;
    assert!(was_closed);
    let hello = MessageKind::Hello;
    assert_eq!(served[1], Served::Disconnected(Some(hello), None));
    Ok(())
}

#[test]
fn a_malformed_datagram_from_the_relay_disconnects_it() -> Result {
    let memfds = (0..=MAX_FDS)
        .map(|_| sealed_memfd(4096))
        .collect::<std::io::Result<Vec<_>>>()?;
    let add = MessageKind::AddBuffers;
    let welcome = Envelope::new(
        NonZeroU32::new(1),
        Message::Welcome(Welcome {
            version: VERSION,
            features: Features::default(),
        }),
    )?;
    let cases = [
        (
            b"not a datagram of ours".to_vec(),
            0,
            DecodeError::Magic(0x2074_6f6e),
        ),
        (
            raw(add, 2, &[2, 0x0F]),
            3,
            DecodeError::Fds {
                kind: add,
                expected: 4,
                got: 3,
            },
        ),
        (
            raw(add, 2, &[2, 0x0F]),
            MAX_FDS + 1,
            DecodeError::TooManyFds,
        ),
        (vec![0; MAX_DATAGRAM_BYTES + 1], 0, DecodeError::Oversized),
        (
            datagram(&welcome),
            0,
            DecodeError::WrongSide {
                kind: MessageKind::Welcome,
                sender: Side::Client,
            },
        ),
    ];
    for (bytes, count, error) in cases {
        let fds: Vec<_> = memfds[..count].iter().map(AsFd::as_fd).collect();
        let relay_side = |relay: &mut FakeRelay| -> Result {
            relay.hello(Role::Relay)?;
            relay.send_raw(&bytes, &fds)?;
            Ok(relay.expect_closed()?)
        };
        let ((), served) = run(Seat::Mine, 2, nothing, relay_side)?;
        let hello = Served::Done(MessageKind::Hello);
        assert_eq!(served, [hello, Served::Disconnected(None, Some(error))]);
    }
    Ok(())
}

/// A memfd of `size` bytes without seals.
fn unsealed_memfd(size: u64) -> Result<OwnedFd> {
    let fd = memfd_create("unsealed", MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)?;
    ftruncate(&fd, size)?;
    Ok(fd)
}

#[test]
fn an_unsound_buffer_set_is_refused_whole() -> Result {
    use MessageKind as K;
    let invalid = RefuseReason::InvalidBuffers;
    let relay_side = |relay: &mut FakeRelay| -> Result<Vec<Option<RefuseReason>>> {
        relay.hello(Role::Relay)?;
        let opened = relay.open_stream(open_720p(MemoryKind::Memfd)?)?;
        let size = u64::from(opened.layout.buffer_size());
        let sound = |udmabuf: bool| -> Result<Vec<SlotBuffer>> {
            let buffer = |slot| -> Result<SlotBuffer> {
                let udmabuf = if udmabuf {
                    Some(sealed_memfd(size)?)
                } else {
                    None
                };
                let memfd = sealed_memfd(size)?;
                Ok(SlotBuffer {
                    slot,
                    memfd,
                    udmabuf,
                })
            };
            opened.slots.iter().map(buffer).collect()
        };
        // One slot unsealed, one slot short, two slots of four, and the
        // memory kind the stream was not opened with.
        let mut unsealed = sound(false)?;
        unsealed[3].memfd = unsealed_memfd(size)?;
        let mut short = sound(false)?;
        short[3].memfd = sealed_memfd(size - 4096)?;
        let mut two = sound(false)?;
        two.truncate(2);
        let sets = [
            AddBuffers::new(MemoryKind::Memfd, unsealed)?,
            AddBuffers::new(MemoryKind::Memfd, short)?,
            AddBuffers::new(MemoryKind::Memfd, two)?,
            AddBuffers::new(MemoryKind::MemfdUdmabuf, sound(true)?)?,
        ];
        let reasons = sets
            .into_iter()
            .map(|set| refused(relay.request(Message::AddBuffers(set))))
            .collect();
        relay.add_buffers()?;
        Ok(reasons)
    };
    let (reasons, served) = run(Seat::Mine, 7, nothing, relay_side)?;
    assert_eq!(reasons, [Some(invalid); 4]);
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Done(K::OpenStream),
            Served::Refused(K::AddBuffers, invalid),
            Served::Refused(K::AddBuffers, invalid),
            Served::Refused(K::AddBuffers, invalid),
            Served::Refused(K::AddBuffers, invalid),
            Served::Done(K::AddBuffers),
        ]
    );
    Ok(())
}

#[test]
fn a_stream_stopped_by_the_daemon_returns_the_relay_to_ready() -> Result {
    use MessageKind as K;
    let stop_after_one_frame = |daemon: &mut FakeDaemon| -> Fake {
        daemon.publish_frame()?;
        daemon.stop_stream(StopReason::SeatInactive)?;
        // Start (refused), GetStatus, OpenStream.
        for _ in 0..3 {
            daemon.serve()?;
        }
        Ok(())
    };
    let relay_side = |relay: &mut FakeRelay| -> Result<(Option<RefuseReason>, Status)> {
        relay.hello(Role::Relay)?;
        relay.open_stream(open_720p(MemoryKind::MemfdUdmabuf)?)?;
        relay.add_buffers()?;
        relay.start()?;
        let first = frame(relay)?;
        assert_eq!(relay.read_stamp(first.slot)?, 0);
        match relay.next_event()? {
            Message::StreamStopped(StopReason::SeatInactive) => {}
            other => return Err(format!("expected StreamStopped, got {:?}", other.kind()).into()),
        }
        let start = refused(relay.start());
        let status = relay.status()?;
        relay.open_stream(open_720p(MemoryKind::Memfd)?)?;
        Ok((start, status))
    };
    let ((start, status), served) = run(Seat::Mine, 4, stop_after_one_frame, relay_side)?;
    assert_eq!(start, Some(RefuseReason::State));
    let idle = Status {
        stream: StreamState::Idle,
        frames_ready: 0,
        outputs_skipped: 0,
    };
    assert_eq!(status, idle);
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Done(K::OpenStream),
            Served::Done(K::AddBuffers),
            Served::Done(K::Start),
        ]
    );
    Ok(())
}

#[test]
fn the_relay_refuses_what_a_daemon_never_sends() -> Result {
    let hello = Envelope::new(
        NonZeroU32::new(1),
        Message::Hello(Hello {
            version: VERSION,
            role: Role::Relay,
            name: ClientName::new("not-a-daemon")?,
        }),
    )?;
    let stopped = raw(MessageKind::StreamStopped, 0, &[1]);
    let memfd = sealed_memfd(4096)?;
    let cases = [
        (
            datagram(&hello),
            vec![],
            DecodeError::WrongSide {
                kind: MessageKind::Hello,
                sender: Side::Daemon,
            },
        ),
        (
            stopped,
            vec![memfd.as_fd()],
            DecodeError::Fds {
                kind: MessageKind::StreamStopped,
                expected: 0,
                got: 1,
            },
        ),
    ];
    for (bytes, fds, error) in cases {
        let (daemon_end, relay_end) = Connection::pair()?;
        let daemon = FakeDaemon::new(daemon_end, virtual_camera()?, None);
        daemon.send_raw(&bytes, &fds)?;
        let mut relay = FakeRelay::new(relay_end);
        match relay.next_event() {
            Err(FakeError::Recv(RecvError::Malformed(got))) => assert_eq!(got, error),
            other => return Err(format!("expected {error:?}, got {other:?}").into()),
        }
    }
    Ok(())
}

/// The listener over a real path, in the directory named by
/// HYPRNUX_CAMERA_TEST_RUN_DIR (the lane's results directory); without it
/// the test says so and checks nothing.
#[test]
fn the_listener_is_its_users_and_names_its_peer() -> Result {
    let Some(dir) = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR") else {
        println!("skipped: HYPRNUX_CAMERA_TEST_RUN_DIR is not set");
        return Ok(());
    };
    let path = SocketPath::new(std::path::Path::new(&dir).join("l.sock"))?;
    let listener = Listener::bind(&path)?;
    let checked = check_listener(&listener, &path);
    std::fs::remove_file(path.as_path())?;
    checked
}

fn check_listener(listener: &Listener, path: &SocketPath) -> Result {
    use std::os::unix::fs::PermissionsExt;
    let mode = std::fs::metadata(path.as_path())?.permissions().mode();
    assert_eq!(mode & 0o777, 0o660);
    let again = Listener::bind(path).map(drop).map_err(|error| error.kind());
    assert_eq!(again, Err(std::io::ErrorKind::AddrInUse));
    let dir = path.as_path().parent().ok_or("no directory")?;
    assert_eq!(temporaries(dir)?, Vec::<String>::new());
    assert!(listener.accept()?.is_none());

    let client = Connection::connect(path)?;
    let accepted = listener.accept()?.ok_or("no pending connection")?;
    assert_eq!(i64::from(accepted.peer.pid), i64::from(std::process::id()));
    let own = client.peer_credentials()?;
    assert_eq!((accepted.peer.uid, accepted.peer.gid), (own.uid, own.gid));

    let uid = accepted.peer.uid;
    let mut daemon = FakeDaemon::new(accepted.connection, virtual_camera()?, Some(uid));
    let daemon = thread::spawn(move || daemon.serve());
    let mut relay = FakeRelay::new(client);
    relay.hello(Role::Relay)?;
    let served = daemon.join().map_err(|_| "the daemon thread panicked")??;
    assert_eq!(served, Served::Done(MessageKind::Hello));
    Ok(())
}

/// The temporary socket names `Listener::bind` left in `dir`.
fn temporaries(dir: &std::path::Path) -> Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let name = entry?.file_name().to_string_lossy().into_owned();
        if name.starts_with(".hxcs-") {
            names.push(name);
        }
    }
    Ok(names)
}

/// A directory of the test's own under HYPRNUX_CAMERA_TEST_RUN_DIR, holding
/// no `name` an earlier run left; `None` without the variable.
fn own_dir(test: &str, name: &str) -> Result<Option<std::path::PathBuf>> {
    let Some(dir) = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR") else {
        println!("skipped: HYPRNUX_CAMERA_TEST_RUN_DIR is not set");
        return Ok(None);
    };
    let dir = std::path::Path::new(&dir).join(test);
    std::fs::create_dir_all(&dir)?;
    match std::fs::remove_file(dir.join(name)) {
        Err(error) if error.kind() != std::io::ErrorKind::NotFound => return Err(error.into()),
        _ => {}
    }
    Ok(Some(dir))
}

/// The race a relay watching the directory would lose: the socket's final
/// name appears by a rename (IN_MOVED_TO), never by a create, so a connect
/// on that event finds it mode 0660 and listening.
#[test]
fn the_socket_name_appears_only_once_listening() -> Result {
    use rustix::fs::inotify::{self, CreateFlags, ReadFlags, WatchFlags};
    use std::os::unix::fs::PermissionsExt;
    let Some(dir) = own_dir("appear", "a.sock")? else {
        return Ok(());
    };
    let path = SocketPath::new(dir.join("a.sock"))?;
    let watch = inotify::init(CreateFlags::CLOEXEC | CreateFlags::NONBLOCK)?;
    inotify::add_watch(&watch, &dir, WatchFlags::CREATE | WatchFlags::MOVED_TO)?;
    let listener = Listener::bind(&path)?;

    let mut buffer = [std::mem::MaybeUninit::<u8>::uninit(); 4096];
    let mut reader = inotify::Reader::new(&watch, &mut buffer);
    let mut events = Vec::new();
    loop {
        match reader.next() {
            Ok(event) => {
                let name = event
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned());
                events.push((event.events(), name.unwrap_or_default()));
            }
            Err(rustix::io::Errno::AGAIN) => break,
            Err(error) => return Err(error.into()),
        }
    }
    let ours: Vec<_> = events.iter().filter(|(_, name)| name == "a.sock").collect();
    assert_eq!(ours.len(), 1, "events: {events:?}");
    assert!(
        ours[0].0.contains(ReadFlags::MOVED_TO),
        "events: {events:?}"
    );
    assert!(!ours[0].0.contains(ReadFlags::CREATE), "events: {events:?}");
    let created = events
        .iter()
        .filter(|(flags, name)| flags.contains(ReadFlags::CREATE) && name.starts_with(".hxcs-"));
    assert_eq!(created.count(), 1, "events: {events:?}");

    let mode = std::fs::metadata(path.as_path())?.permissions().mode();
    assert_eq!(mode & 0o777, 0o660);
    let _client = Connection::connect(&path)?;
    assert!(listener.accept()?.is_some());
    assert_eq!(temporaries(&dir)?, Vec::<String>::new());
    std::fs::remove_file(path.as_path())?;
    Ok(())
}

/// A socket nobody listens on any more (the daemon's stale socket) still
/// holds its name: bind says EADDRINUSE and leaves nothing behind; once the
/// file is removed, bind succeeds.
#[test]
fn a_stale_socket_holds_its_name_until_removed() -> Result {
    use std::io::ErrorKind;
    let Some(dir) = own_dir("stale", "s.sock")? else {
        return Ok(());
    };
    let path = SocketPath::new(dir.join("s.sock"))?;
    drop(Listener::bind(&path)?);
    let refused = Connection::connect(&path)
        .map(drop)
        .map_err(|error| error.kind());
    assert_eq!(refused, Err(ErrorKind::ConnectionRefused));
    let again = Listener::bind(&path)
        .map(drop)
        .map_err(|error| error.kind());
    assert_eq!(again, Err(ErrorKind::AddrInUse));
    assert_eq!(temporaries(&dir)?, Vec::<String>::new());

    std::fs::remove_file(path.as_path())?;
    let listener = Listener::bind(&path)?;
    let _client = Connection::connect(&path)?;
    assert!(listener.accept()?.is_some());
    std::fs::remove_file(path.as_path())?;
    Ok(())
}

/// The fake daemon refuses what the real camera's daemon refuses,
/// an OpenStream asking the packed layout (Unsupported), and opens the
/// linear one; only a fake opted in with `accepting_packed` (the virtual
/// pipeline's rule) opens the packed one.
#[test]
fn the_fake_daemon_opens_the_linear_layout_only_unless_opted_in() -> Result {
    use hyprnux_camera_stack_proto::{Layout, LayoutKind, PixelFormat};
    // I420 at 1280x720: the packed layout is not the linear one.
    let packed = || -> Result<_> {
        Ok(hyprnux_camera_stack_proto::OpenStream {
            format: PixelFormat::I420,
            layout: LayoutKind::Packed,
            ..open_720p(MemoryKind::Memfd)?
        })
    };
    let (layout, served) = run(Seat::Mine, 3, nothing, |relay| {
        relay.hello(Role::Relay)?;
        assert_eq!(
            refused(relay.open_stream(packed()?)),
            Some(RefuseReason::Unsupported)
        );
        Ok(relay.open_stream(open_720p(MemoryKind::Memfd)?)?.layout)
    })?;
    assert_eq!(
        served[1],
        Served::Refused(MessageKind::OpenStream, RefuseReason::Unsupported)
    );
    let linear = open_720p(MemoryKind::Memfd)?;
    assert_eq!(
        layout,
        Layout::of_kind(linear.format, linear.size, LayoutKind::Linear)?
    );

    let (daemon_end, relay_end) = Connection::pair()?;
    let uid = relay_end.peer_credentials()?.uid;
    let mut daemon = FakeDaemon::new(daemon_end, virtual_camera()?, Some(uid)).accepting_packed();
    let daemon =
        thread::spawn(move || -> Fake<Vec<Served>> { (0..2).map(|_| daemon.serve()).collect() });
    let mut relay = FakeRelay::new(relay_end);
    relay.hello(Role::Relay)?;
    let opened = relay.open_stream(packed()?)?;
    drop(relay);
    let served = daemon.join().map_err(|_| "the daemon thread panicked")??;
    assert_eq!(served[1], Served::Done(MessageKind::OpenStream));
    assert_eq!(
        opened.layout,
        Layout::packed(PixelFormat::I420, linear.size)?
    );
    assert_ne!(
        opened.layout,
        Layout::of_kind(PixelFormat::I420, linear.size, LayoutKind::Linear)?
    );
    Ok(())
}

/// Protocol 1.1: OpenStream carries the user's preset and sensor
/// texts and SetOptions replaces the options of the open stream, which keeps
/// its phase. A 1.0 daemon welcomes a 1.1 relay at 1.0, lists its cameras
/// without sensor names, and closes the connection on SetOptions (an unknown
/// type there), which is why the relay sends it only at 1.1.
#[test]
fn set_options_reaches_a_1_1_daemon_and_closes_a_1_0_one() -> Result {
    use hyprnux_camera_stack_proto::{
        OpenStream, SensorName, SensorText, StreamOptions, UserPreset,
    };
    use MessageKind as K;
    let options = StreamOptions::new("exposure = 2\n".into())?
        .with_preset(Some(UserPreset::new("night", "gain = 4\n".into())?))
        .with_sensor(Some(SensorText::new("[colour]\n".into())?));
    let camera = virtual_camera()?.id;

    let (daemon_end, relay_end) = Connection::pair()?;
    let uid = relay_end.peer_credentials()?.uid;
    let mut daemon = FakeDaemon::new(daemon_end, virtual_camera()?, Some(uid));
    let daemon = thread::spawn(move || -> Fake<_> {
        let served = (0..6).map(|_| daemon.serve()).collect::<Fake<Vec<_>>>()?;
        Ok((served, daemon.options().to_vec(), daemon.phase()))
    });
    let mut relay = FakeRelay::new(relay_end);
    assert_eq!(relay.hello(Role::Relay)?.version, VERSION);
    assert_eq!(
        refused(relay.set_options(camera.clone(), options.clone())),
        Some(RefuseReason::State)
    );
    relay.open_stream(OpenStream {
        options: options.clone(),
        ..open_720p(MemoryKind::Memfd)?
    })?;
    relay.add_buffers()?;
    relay.start()?;
    relay.set_options(camera.clone(), StreamOptions::default())?;
    drop(relay);
    let (served, seen, phase) = daemon.join().map_err(|_| "the daemon thread panicked")??;
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Refused(K::SetOptions, RefuseReason::State),
            Served::Done(K::OpenStream),
            Served::Done(K::AddBuffers),
            Served::Done(K::Start),
            Served::Done(K::SetOptions),
        ]
    );
    assert_eq!(
        seen,
        [
            (K::OpenStream, options.clone()),
            (K::SetOptions, StreamOptions::default())
        ]
    );
    assert_eq!(phase, hyprnux_camera_stack_proto::Phase::Streaming);

    let old = Version { major: 1, minor: 0 };
    let mut named = virtual_camera()?;
    named.sensor = Some(SensorName::new("ov08x40")?);
    let (daemon_end, relay_end) = Connection::pair()?;
    let mut daemon = FakeDaemon::new(daemon_end, named, Some(uid)).speaking(old);
    let daemon =
        thread::spawn(move || -> Fake<Vec<Served>> { (0..3).map(|_| daemon.serve()).collect() });
    let mut relay = FakeRelay::new(relay_end);
    assert_eq!(relay.hello(Role::Relay)?.version, old);
    let cameras = relay.list_cameras()?;
    assert_eq!(cameras.as_slice(), [virtual_camera()?].as_slice());
    assert!(closed(relay.set_options(camera, options)));
    drop(relay);
    let served = daemon.join().map_err(|_| "the daemon thread panicked")??;
    assert_eq!(
        served,
        [
            Served::Done(K::Hello),
            Served::Done(K::ListCameras),
            Served::Disconnected(None, Some(DecodeError::UnknownType(41))),
        ]
    );
    Ok(())
}
