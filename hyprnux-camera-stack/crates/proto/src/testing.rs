//! A fake daemon and a fake relay (feature `test-support`), so each side is
//! developed and tested without the other: the daemon's tests drive it with
//! [`FakeRelay`], the relay's tests serve it with [`FakeDaemon`], over
//! [`Connection::pair`] or a real socket.
//!
//! Both are synchronous: each call blocks (in poll(), no timeout) until the
//! other side answers, so the two run in two threads. Frames carry a stamp:
//! the fake daemon writes the sequence (u64 LE) at offset 0 of the slot's
//! memfd, the fake relay reads it back through its own copy of the memfd.
//!
//! What the fakes leave to the real programs: the fake daemon checks the
//! memfd seals and sizes but not the udmabuf's provenance (its fdinfo), and
//! the fake relay sends a second sealed memfd where a udmabuf goes. A test
//! of the real daemon's MemfdUdmabuf path makes its own udmabufs and sends
//! them with [`FakeRelay::request`].

use std::collections::VecDeque;
use std::io;
use std::num::{NonZeroU32, NonZeroU64};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use rustix::fs::{
    fcntl_add_seals, fcntl_get_seals, fstat, ftruncate, memfd_create, MemfdFlags, SealFlags,
};
use rustix::io::{pread, pwrite};

use crate::{
    check, grant, negotiate_minor, AddBuffers, BufferCount, CameraChange, CameraChanged, CameraId,
    CameraInfo, CameraKind, CameraList, ClientName, Connection, DecodeError, Envelope, Features,
    FormatSet, Fraction, FrameFlags, FrameRateRange, FrameReady, Grant, Hello, Layout, LayoutKind,
    Location, MemoryKind, Message, MessageClass, MessageKind, OpenStream, Phase, PixelFormat,
    RecvError, RefuseReason, Role, SendError, SensorName, SensorText, SetOptions, Size, SizeList,
    SlotBuffer, SlotId, SlotSet, Status, StopReason, StreamOpened, StreamOptions, StreamState,
    StrideAlign, UserPreset, Verdict, Version, Welcome, VERSION,
};

/// The virtual pipeline's frame period: 200/7 fps.
pub const FRAME_PERIOD_NS: u64 = 35_000_000;

/// A fake peer failed.
#[derive(Debug, thiserror::Error)]
pub enum FakeError {
    /// Sending failed.
    #[error(transparent)]
    Send(#[from] SendError),
    /// Receiving failed (the peer closed, or sent a malformed datagram).
    #[error(transparent)]
    Recv(#[from] RecvError),
    /// A value out of its bounds.
    #[error(transparent)]
    Invalid(#[from] crate::InvalidValue),
    /// A system call failed.
    #[error(transparent)]
    Io(#[from] io::Error),
    /// The daemon refused the request.
    #[error("refused: {0:?}")]
    Refused(RefuseReason),
    /// A message the flow does not expect here.
    #[error("unexpected {0:?}")]
    Unexpected(MessageKind),
    /// The fake daemon's connection is closed.
    #[error("connection closed")]
    Closed,
}

/// A sealed memfd of `size` bytes, as the relay allocates each slot:
/// MFD_CLOEXEC | MFD_ALLOW_SEALING, then F_SEAL_SHRINK | F_SEAL_GROW |
/// F_SEAL_SEAL.
pub fn sealed_memfd(size: u64) -> io::Result<OwnedFd> {
    let fd = memfd_create(
        "hyprnux-camera-slot",
        MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING,
    )?;
    ftruncate(&fd, size)?;
    fcntl_add_seals(&fd, SealFlags::SHRINK | SealFlags::GROW | SealFlags::SEAL)?;
    Ok(fd)
}

/// Writes a frame's stamp at offset 0 of its slot.
pub fn write_stamp(slot: BorrowedFd<'_>, stamp: u64) -> io::Result<()> {
    let written = pwrite(slot, &stamp.to_le_bytes(), 0)?;
    if written == 8 {
        Ok(())
    } else {
        Err(io::Error::other("short stamp write"))
    }
}

/// Reads the stamp at offset 0 of a slot.
pub fn read_stamp(slot: BorrowedFd<'_>) -> io::Result<u64> {
    let mut stamp = [0u8; 8];
    let read = pread(slot, &mut stamp, 0)?;
    if read == 8 {
        Ok(u64::from_le_bytes(stamp))
    } else {
        Err(io::Error::other("short stamp read"))
    }
}

/// The virtual pipeline's camera as the fakes offer it, the same as the
/// daemon's: color, external, NV12, I420, YUY2, BGRA and P010, the 10 sizes
/// of the test pattern's ladder from 1920x1080 down to 320x240, 1 to 200/7
/// fps.
pub fn virtual_camera() -> Result<CameraInfo, crate::InvalidValue> {
    let ladder = [
        (1920, 1080),
        (1440, 1080),
        (1280, 960),
        (1280, 720),
        (1024, 768),
        (960, 540),
        (854, 480),
        (640, 480),
        (640, 360),
        (320, 240),
    ];
    let sizes = ladder
        .into_iter()
        .map(|(w, h)| Size::new(w, h))
        .collect::<Result<_, _>>()?;
    Ok(CameraInfo {
        id: CameraId::new("virtual-0")?,
        kind: CameraKind::Color,
        location: Location::External,
        formats: FormatSet::of(&PixelFormat::ALL)?,
        sizes: SizeList::new(sizes)?,
        rates: FrameRateRange::new(Fraction::new(1, 1)?, Fraction::new(200, 7)?)?,
        sensor: None,
    })
}

/// The OpenStream of a 1280x720 NV12 consumer at 200/7 fps with 4 buffers.
pub fn open_720p(memory: MemoryKind) -> Result<OpenStream, crate::InvalidValue> {
    let rate = Fraction::new(200, 7)?;
    Ok(OpenStream {
        camera: CameraId::new("virtual-0")?,
        size: Size::new(1280, 720)?,
        format: PixelFormat::Nv12,
        memory,
        layout: LayoutKind::Linear,
        rates: FrameRateRange::new(rate, rate)?,
        buffers: BufferCount::new(4)?,
        options: StreamOptions::default(),
    })
}

/// A camera with every list and string at its bound: a 64-byte id ending in
/// `tag`, every format, 16 sizes.
fn largest_camera(tag: u8) -> Result<CameraInfo, crate::InvalidValue> {
    let mut id = "c".repeat(CameraId::MAX_BYTES - 1);
    id.push(char::from(b'0' + tag));
    let sizes = (1..=16u16)
        .map(|step| Size::new(step * 480, step * 270))
        .collect::<Result<_, _>>()?;
    Ok(CameraInfo {
        id: CameraId::new(&id)?,
        kind: CameraKind::Infrared,
        location: Location::Back,
        formats: FormatSet::of(&PixelFormat::ALL)?,
        sizes: SizeList::new(sizes)?,
        rates: FrameRateRange::new(Fraction::new(1, u32::MAX)?, Fraction::new(u32::MAX, 1)?)?,
        sensor: Some(SensorName::new(&"s".repeat(SensorName::MAX_BYTES))?),
    })
}

/// One envelope of every message kind, each at its largest where it has a
/// bound (strings, lists, slots, descriptors), with request ids 1, 2, ... on
/// requests and replies. The codec tests round-trip them; the fuzz test
/// mutates their datagrams.
pub fn samples() -> Result<Vec<Envelope>, FakeError> {
    let largest =
        || -> Result<Vec<CameraInfo>, crate::InvalidValue> { (0..8).map(largest_camera).collect() };
    let all_slots = SlotSet::first(BufferCount::new(BufferCount::MAX)?);
    let buffers = all_slots
        .iter()
        .map(|slot| {
            Ok(SlotBuffer {
                slot,
                memfd: sealed_memfd(4096)?,
                udmabuf: Some(sealed_memfd(4096)?),
            })
        })
        .collect::<io::Result<_>>()?;
    let mut options = String::from("{\"pad\":\"");
    options.extend(std::iter::repeat_n(
        'x',
        StreamOptions::MAX_BYTES - options.len() - 2,
    ));
    options.push_str("\"}");
    let options = StreamOptions::new(options)?
        .with_preset(Some(UserPreset::new(
            &"p".repeat(UserPreset::NAME_MAX_BYTES),
            "#".repeat(UserPreset::MAX_BYTES),
        )?))
        .with_sensor(Some(SensorText::new("#".repeat(SensorText::MAX_BYTES))?));
    let messages = vec![
        Message::Hello(Hello {
            version: VERSION,
            role: Role::Admin,
            name: ClientName::new(&"~".repeat(ClientName::MAX_BYTES))?,
        }),
        Message::Welcome(Welcome {
            version: VERSION,
            features: Features::default(),
        }),
        Message::Refused(RefuseReason::Internal),
        Message::Ack,
        Message::ListCameras,
        Message::Cameras(CameraList::new(largest()?)?),
        Message::CameraChanged(CameraChanged {
            change: CameraChange::Changed,
            camera: largest_camera(9)?,
        }),
        Message::GetStatus,
        Message::Status(Status {
            stream: StreamState::Streaming,
            frames_ready: u64::MAX,
            outputs_skipped: u64::MAX,
        }),
        Message::OpenStream(OpenStream {
            camera: largest_camera(0)?.id,
            size: Size::new(Size::MAX_DIMENSION, Size::MAX_DIMENSION)?,
            format: PixelFormat::P010,
            memory: MemoryKind::MemfdUdmabuf,
            layout: LayoutKind::Packed,
            rates: FrameRateRange::new(Fraction::new(1, 1)?, Fraction::new(200, 7)?)?,
            buffers: BufferCount::new(BufferCount::MAX)?,
            options: options.clone(),
        }),
        Message::StreamOpened(StreamOpened {
            layout: Layout::linear(
                PixelFormat::I420,
                Size::new(3856, 2176)?,
                StrideAlign::new(4096)?,
            )?,
            slots: all_slots,
        }),
        Message::AddBuffers(AddBuffers::new(MemoryKind::MemfdUdmabuf, buffers)?),
        Message::Start,
        Message::FrameReady(FrameReady {
            slot: SlotId::new(SlotId::COUNT - 1)?,
            sequence: u64::MAX,
            timestamp_ns: u64::MAX,
            duration_ns: NonZeroU64::MAX,
            exposure_ns: u64::MAX,
            gain_milli: NonZeroU32::MAX,
            outputs_skipped: u32::MAX,
            flags: FrameFlags::DISCONTINUITY | FrameFlags::CORRUPT | FrameFlags::REPEATED,
        }),
        Message::ReleaseBuffer(SlotId::new(SlotId::COUNT - 1)?),
        Message::Stop,
        Message::StreamStopped(StopReason::Error),
        Message::Close,
        Message::SetOptions(SetOptions {
            camera: largest_camera(0)?.id,
            options,
        }),
    ];
    let mut id = 0;
    messages
        .into_iter()
        .map(|message| {
            let envelope = match message.kind().class() {
                MessageClass::Event => Envelope::event(message),
                MessageClass::Request | MessageClass::Reply => {
                    id += 1;
                    Envelope::new(NonZeroU32::new(id), message)
                }
            };
            Ok(envelope?)
        })
        .collect()
}

/// What [`FakeDaemon::serve`] did with one message.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Served {
    /// Handled and answered (or, for ReleaseBuffer, applied).
    Done(MessageKind),
    /// Answered `Refused`; after a refused Hello the connection is closed.
    Refused(MessageKind, RefuseReason),
    /// Dropped: a ReleaseBuffer for a slot the relay does not hold.
    Ignored(MessageKind),
    /// A protocol violation (out of phase, or malformed): connection closed.
    Disconnected(Option<MessageKind>, Option<DecodeError>),
    /// The relay closed the connection.
    PeerClosed,
}

struct FakeStream {
    opened: StreamOpened,
    memory: MemoryKind,
    /// The memfd of each slot, once AddBuffers is accepted.
    memfds: Vec<(SlotId, OwnedFd)>,
    /// Slots the daemon may write (bit set); the others are the relay's.
    free: u8,
    sequence: u64,
    frames_ready: u64,
    skipped_total: u64,
    skipped_pending: u32,
}

/// The daemon side, serving one connection with one camera.
pub struct FakeDaemon {
    connection: Option<Connection>,
    camera: CameraInfo,
    active_uid: Option<u32>,
    phase: Phase,
    grant: Option<Grant>,
    stream: Option<FakeStream>,
    /// OpenStream may ask the packed layout (opt-in, [`Self::accepting_packed`]).
    packed: bool,
    /// The version it speaks ([`Self::speaking`]) and the one negotiated.
    version: Version,
    negotiated: Version,
    /// SetOptions is refused with this reason ([`Self::refusing_set_options`]).
    refuse_set: Option<RefuseReason>,
    /// The options of each OpenStream and SetOptions, in arrival order.
    options: Vec<(MessageKind, StreamOptions)>,
}

impl FakeDaemon {
    /// Serves `connection` (the daemon's end) with `camera`; `active_uid` is
    /// the uid owning the seat's active session, as logind would say. Like
    /// the real camera's daemon, it refuses an OpenStream that asks any
    /// layout but [`LayoutKind::Linear`] (Unsupported: the ISP writes the
    /// linear layout only).
    pub fn new(connection: Connection, camera: CameraInfo, active_uid: Option<u32>) -> Self {
        Self {
            connection: Some(connection),
            camera,
            active_uid,
            phase: Phase::Greeting,
            grant: None,
            stream: None,
            packed: false,
            version: VERSION,
            negotiated: VERSION,
            refuse_set: None,
            options: Vec::new(),
        }
    }

    /// The fake also accepts [`LayoutKind::Packed`], as the daemon's virtual
    /// pipeline does (`--pipeline virtual`), never its real camera. Only a
    /// test about the packed layout itself opts in.
    pub fn accepting_packed(mut self) -> Self {
        self.packed = true;
        self
    }

    /// The fake speaks `version` instead of this crate's. At 1.0 it is an
    /// older daemon: a 1.1 message or field closes the connection, as its
    /// decoder refuses them (an unknown type, bytes after the body).
    pub fn speaking(mut self, version: Version) -> Self {
        self.version = version;
        self.negotiated = version;
        self
    }

    /// The fake refuses SetOptions with `reason`, as a daemon that cannot
    /// apply the user's level to the open stream.
    pub fn refusing_set_options(mut self, reason: RefuseReason) -> Self {
        self.refuse_set = Some(reason);
        self
    }

    /// The options each OpenStream and SetOptions carried, oldest first.
    pub fn options(&self) -> &[(MessageKind, StreamOptions)] {
        &self.options
    }

    /// The connection's phase.
    pub fn phase(&self) -> Phase {
        self.phase
    }

    fn connection(&self) -> Result<&Connection, FakeError> {
        self.connection.as_ref().ok_or(FakeError::Closed)
    }

    /// Waits for one message and answers it as the protocol says.
    pub fn serve(&mut self) -> Result<Served, FakeError> {
        let connection = self.connection()?;
        connection.wait_readable()?;
        let envelope = match connection.recv() {
            Ok(envelope) => envelope,
            Err(RecvError::Closed) => {
                self.connection = None;
                return Ok(Served::PeerClosed);
            }
            Err(RecvError::Malformed(error)) => {
                self.connection = None;
                return Ok(Served::Disconnected(None, Some(error)));
            }
            Err(error) => return Err(error.into()),
        };
        let id = envelope.id();
        let kind = envelope.message().kind();
        if let Some(error) = self.unknown_at_1_0(envelope.message()) {
            self.connection = None;
            return Ok(Served::Disconnected(None, Some(error)));
        }
        match check(self.phase, self.grant, kind) {
            Verdict::Proceed => {}
            Verdict::Refuse(reason) => {
                self.reply(id, Message::Refused(reason))?;
                return Ok(Served::Refused(kind, reason));
            }
            Verdict::Ignore => return Ok(Served::Ignored(kind)),
            Verdict::Disconnect => {
                self.connection = None;
                return Ok(Served::Disconnected(Some(kind), None));
            }
        }
        let answer = match envelope.into_message() {
            Message::Hello(hello) => self.hello(&hello)?,
            Message::ListCameras => Ok(Some(Message::Cameras(CameraList::new(vec![self
                .camera
                .for_version(self.negotiated)])?))),
            Message::SetOptions(set) => self.set_options(set),
            Message::GetStatus => Ok(Some(Message::Status(self.status()))),
            Message::OpenStream(open) => self.open(&open),
            Message::AddBuffers(add) => self.add(add),
            Message::ReleaseBuffer(slot) => return Ok(self.release(slot)),
            Message::Close => {
                self.stream = None;
                Ok(Some(Message::Ack))
            }
            Message::Start | Message::Stop => Ok(Some(Message::Ack)),
            other => return Err(FakeError::Unexpected(other.kind())),
        };
        match answer {
            Ok(reply) => {
                if let Some(reply) = reply {
                    self.reply(id, reply)?;
                }
                self.phase = self.phase.after(kind);
                Ok(Served::Done(kind))
            }
            Err(reason) => {
                self.reply(id, Message::Refused(reason))?;
                if kind == MessageKind::Hello {
                    self.connection = None;
                }
                Ok(Served::Refused(kind, reason))
            }
        }
    }

    fn reply(&self, id: crate::RequestId, message: Message) -> Result<(), FakeError> {
        let envelope = Envelope::new(id, message)?;
        Ok(self.connection()?.send(&envelope)?)
    }

    fn hello(&mut self, hello: &Hello) -> Result<Result<Option<Message>, RefuseReason>, FakeError> {
        let Some(version) = negotiate_minor(self.version, hello.version) else {
            return Ok(Err(RefuseReason::Version));
        };
        let peer = self.connection()?.peer_credentials()?;
        Ok(grant(hello.role, peer.uid, self.active_uid).map(|granted| {
            self.grant = Some(granted);
            self.negotiated = version;
            Some(Message::Welcome(Welcome {
                version,
                features: Features::default(),
            }))
        }))
    }

    /// What a 1.0 decoder says of `message`, when the fake speaks 1.0 and
    /// the message is SetOptions or carries the 1.1 texts.
    fn unknown_at_1_0(&self, message: &Message) -> Option<DecodeError> {
        if self.version.minor > 0 {
            return None;
        }
        match message {
            Message::SetOptions(_) => {
                Some(DecodeError::UnknownType(MessageKind::SetOptions.code()))
            }
            Message::OpenStream(open)
                if open.options.preset().is_some() || open.options.sensor().is_some() =>
            {
                Some(DecodeError::Trailing {
                    kind: MessageKind::OpenStream,
                    extra: 1,
                })
            }
            _ => None,
        }
    }

    fn set_options(&mut self, set: SetOptions) -> Result<Option<Message>, RefuseReason> {
        if let Some(reason) = self.refuse_set {
            return Err(reason);
        }
        if set.camera != self.camera.id {
            return Err(RefuseReason::UnknownCamera);
        }
        self.options.push((MessageKind::SetOptions, set.options));
        Ok(Some(Message::Ack))
    }

    fn status(&self) -> Status {
        let stream = match self.phase {
            Phase::Greeting | Phase::Ready => StreamState::Idle,
            Phase::Opened | Phase::Loaded => StreamState::Opened,
            Phase::Streaming => StreamState::Streaming,
        };
        let (frames_ready, outputs_skipped) = self
            .stream
            .as_ref()
            .map_or((0, 0), |s| (s.frames_ready, s.skipped_total));
        Status {
            stream,
            frames_ready,
            outputs_skipped,
        }
    }

    fn open(&mut self, open: &OpenStream) -> Result<Option<Message>, RefuseReason> {
        let camera = &self.camera;
        if open.camera != camera.id {
            return Err(RefuseReason::UnknownCamera);
        }
        let offered = camera.formats.contains(open.format)
            && camera.sizes.as_slice().contains(&open.size)
            && open.rates.max().cmp_value(camera.rates.max()).is_le()
            && open.rates.min().cmp_value(camera.rates.min()).is_ge();
        if !offered {
            return Err(RefuseReason::Unsupported);
        }
        // The real camera's rule (daemon camera/mod.rs, OpenStream): the
        // linear layout only, refused as Unsupported.
        if open.layout != LayoutKind::Linear && !self.packed {
            return Err(RefuseReason::Unsupported);
        }
        let layout = Layout::of_kind(open.format, open.size, open.layout)
            .map_err(|_| RefuseReason::Unsupported)?;
        self.options
            .push((MessageKind::OpenStream, open.options.clone()));
        let opened = StreamOpened {
            layout,
            slots: SlotSet::first(open.buffers),
        };
        self.stream = Some(FakeStream {
            opened,
            memory: open.memory,
            memfds: Vec::new(),
            free: 0,
            sequence: 0,
            frames_ready: 0,
            skipped_total: 0,
            skipped_pending: 0,
        });
        Ok(Some(Message::StreamOpened(opened)))
    }

    /// The set is checked whole and refused whole: the memory kind and the
    /// slots of StreamOpened, F_SEAL_SHRINK on every memfd, and each memfd at
    /// least the layout's buffer size.
    fn add(&mut self, add: AddBuffers) -> Result<Option<Message>, RefuseReason> {
        let stream = self.stream.as_mut().ok_or(RefuseReason::State)?;
        let buffer_size = i64::from(stream.opened.layout.buffer_size());
        let sound = |buffer: &SlotBuffer| {
            let sealed =
                fcntl_get_seals(&buffer.memfd).is_ok_and(|seals| seals.contains(SealFlags::SHRINK));
            let large = fstat(&buffer.memfd).is_ok_and(|stat| stat.st_size >= buffer_size);
            sealed && large
        };
        if add.memory() != stream.memory
            || add.slots() != stream.opened.slots
            || !add.buffers().iter().all(sound)
        {
            return Err(RefuseReason::InvalidBuffers);
        }
        stream.free = add.slots().bits();
        stream.memfds = add
            .into_buffers()
            .into_iter()
            .map(|buffer| (buffer.slot, buffer.memfd))
            .collect();
        Ok(Some(Message::Ack))
    }

    fn release(&mut self, slot: SlotId) -> Served {
        let held = self.stream.as_mut().filter(|stream| {
            stream.opened.slots.contains(slot) && stream.free & (1 << slot.index()) == 0
        });
        match held {
            Some(stream) => {
                stream.free |= 1 << slot.index();
                Served::Done(MessageKind::ReleaseBuffer)
            }
            None => Served::Ignored(MessageKind::ReleaseBuffer),
        }
    }

    /// Publishes the next frame while streaming: stamps the lowest free slot
    /// and sends FrameReady. With no free slot, or a full socket, the frame
    /// counts as an output skipped (the slot stays free) and the next
    /// FrameReady carries the count. Returns the slot used.
    pub fn publish_frame(&mut self) -> Result<Option<SlotId>, FakeError> {
        if self.phase != Phase::Streaming {
            return Err(FakeError::Unexpected(MessageKind::FrameReady));
        }
        let connection = self.connection.as_ref().ok_or(FakeError::Closed)?;
        let stream = self.stream.as_mut().ok_or(FakeError::Closed)?;
        let sequence = stream.sequence;
        stream.sequence += 1;
        let free = stream
            .memfds
            .iter()
            .find(|(slot, _)| stream.free & (1 << slot.index()) != 0);
        let Some((slot, memfd)) = free else {
            stream.skipped_total += 1;
            stream.skipped_pending += 1;
            return Ok(None);
        };
        let slot = *slot;
        write_stamp(memfd.as_fd(), sequence)?;
        let frame = FrameReady {
            slot,
            sequence,
            timestamp_ns: sequence * FRAME_PERIOD_NS,
            duration_ns: NonZeroU64::MIN.saturating_add(FRAME_PERIOD_NS - 1),
            exposure_ns: FRAME_PERIOD_NS / 2,
            gain_milli: NonZeroU32::MIN.saturating_add(999),
            outputs_skipped: stream.skipped_pending,
            flags: FrameFlags::default(),
        };
        match connection.send(&Envelope::event(Message::FrameReady(frame))?) {
            Ok(()) => {
                stream.free &= !(1 << slot.index());
                stream.frames_ready += 1;
                stream.skipped_pending = 0;
                Ok(Some(slot))
            }
            Err(SendError::WouldBlock) => {
                stream.skipped_total += 1;
                stream.skipped_pending += 1;
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    /// Ends the stream on the daemon's side (seat change, suspend, device
    /// gone...): StreamStopped, buffers dropped, phase Ready.
    pub fn stop_stream(&mut self, reason: StopReason) -> Result<(), FakeError> {
        let envelope = Envelope::event(Message::StreamStopped(reason))?;
        self.connection()?.send(&envelope)?;
        self.stream = None;
        self.phase = self.phase.after(MessageKind::StreamStopped);
        Ok(())
    }

    /// Sends raw bytes and descriptors, for the relay's error paths.
    pub fn send_raw(&self, datagram: &[u8], fds: &[BorrowedFd<'_>]) -> Result<(), FakeError> {
        Ok(self.connection()?.send_raw(datagram, fds)?)
    }
}

/// The relay side: one request at a time, events kept in arrival order.
pub struct FakeRelay {
    connection: Connection,
    next_id: u32,
    events: VecDeque<Message>,
    opened: Option<(StreamOpened, MemoryKind)>,
    /// The relay's own copy of each slot's memfd.
    ring: Vec<(SlotId, OwnedFd)>,
}

impl FakeRelay {
    /// Drives `connection` (the client's end).
    pub fn new(connection: Connection) -> Self {
        Self {
            connection,
            next_id: 1,
            events: VecDeque::new(),
            opened: None,
            ring: Vec::new(),
        }
    }

    /// Sends a request and waits for its reply; events that arrive first
    /// are kept for [`FakeRelay::next_event`]. `Refused` is an error.
    pub fn request(&mut self, message: Message) -> Result<Message, FakeError> {
        let id = NonZeroU32::new(self.next_id).ok_or(FakeError::Closed)?;
        self.next_id = self.next_id.wrapping_add(1).max(1);
        self.connection.send(&Envelope::new(Some(id), message)?)?;
        loop {
            let envelope = self.receive()?;
            match (envelope.id(), envelope.into_message()) {
                (None, event) => self.events.push_back(event),
                (Some(reply), Message::Refused(reason)) if reply == id => {
                    return Err(FakeError::Refused(reason))
                }
                (Some(reply), message) if reply == id => return Ok(message),
                (Some(_), message) => return Err(FakeError::Unexpected(message.kind())),
            }
        }
    }

    fn receive(&self) -> Result<Envelope, FakeError> {
        loop {
            match self.connection.recv() {
                Err(RecvError::WouldBlock) => self.connection.wait_readable()?,
                result => return Ok(result?),
            }
        }
    }

    fn expect_ack(&mut self, message: Message) -> Result<(), FakeError> {
        match self.request(message)? {
            Message::Ack => Ok(()),
            other => Err(FakeError::Unexpected(other.kind())),
        }
    }

    /// Hello with this crate's version, `role` and the name "fake-relay".
    pub fn hello(&mut self, role: Role) -> Result<Welcome, FakeError> {
        self.hello_speaking(role, VERSION)
    }

    /// Hello as a relay of `version` (an older relay: 1.0).
    pub fn hello_speaking(&mut self, role: Role, version: Version) -> Result<Welcome, FakeError> {
        let hello = Hello {
            version,
            role,
            name: ClientName::new("fake-relay")?,
        };
        match self.request(Message::Hello(hello))? {
            Message::Welcome(welcome) => Ok(welcome),
            other => Err(FakeError::Unexpected(other.kind())),
        }
    }

    /// SetOptions on the open stream of `camera` (1.1).
    pub fn set_options(
        &mut self,
        camera: CameraId,
        options: StreamOptions,
    ) -> Result<(), FakeError> {
        self.expect_ack(Message::SetOptions(SetOptions { camera, options }))
    }

    /// ListCameras.
    pub fn list_cameras(&mut self) -> Result<CameraList, FakeError> {
        match self.request(Message::ListCameras)? {
            Message::Cameras(cameras) => Ok(cameras),
            other => Err(FakeError::Unexpected(other.kind())),
        }
    }

    /// GetStatus.
    pub fn status(&mut self) -> Result<Status, FakeError> {
        match self.request(Message::GetStatus)? {
            Message::Status(status) => Ok(status),
            other => Err(FakeError::Unexpected(other.kind())),
        }
    }

    /// OpenStream; the layout is kept for [`FakeRelay::add_buffers`].
    pub fn open_stream(&mut self, open: OpenStream) -> Result<StreamOpened, FakeError> {
        let memory = open.memory;
        match self.request(Message::OpenStream(open))? {
            Message::StreamOpened(opened) => {
                self.opened = Some((opened, memory));
                Ok(opened)
            }
            other => Err(FakeError::Unexpected(other.kind())),
        }
    }

    /// AddBuffers with one sealed memfd per slot of the opened stream, of its
    /// buffer size (and a second sealed memfd standing in for each udmabuf
    /// with MemfdUdmabuf). The relay keeps its own copies to read stamps.
    pub fn add_buffers(&mut self) -> Result<(), FakeError> {
        let (opened, memory) = self
            .opened
            .ok_or(FakeError::Unexpected(MessageKind::AddBuffers))?;
        let size = u64::from(opened.layout.buffer_size());
        let mut buffers = Vec::new();
        let mut ring = Vec::new();
        for slot in opened.slots.iter() {
            let memfd = sealed_memfd(size)?;
            ring.push((slot, memfd.try_clone()?));
            let udmabuf = match memory {
                MemoryKind::MemfdUdmabuf => Some(sealed_memfd(size)?),
                MemoryKind::Memfd => None,
            };
            buffers.push(SlotBuffer {
                slot,
                memfd,
                udmabuf,
            });
        }
        self.expect_ack(Message::AddBuffers(AddBuffers::new(memory, buffers)?))?;
        self.ring = ring;
        Ok(())
    }

    /// Start.
    pub fn start(&mut self) -> Result<(), FakeError> {
        self.expect_ack(Message::Start)
    }

    /// Stop.
    pub fn stop(&mut self) -> Result<(), FakeError> {
        self.expect_ack(Message::Stop)
    }

    /// Close: the stream and the relay's ring are dropped.
    pub fn close(&mut self) -> Result<(), FakeError> {
        self.expect_ack(Message::Close)?;
        self.opened = None;
        self.ring.clear();
        Ok(())
    }

    /// The next event (FrameReady, StreamStopped, CameraChanged), waiting
    /// for one if none is kept. StreamStopped drops the relay's ring.
    pub fn next_event(&mut self) -> Result<Message, FakeError> {
        let event = match self.events.pop_front() {
            Some(event) => event,
            None => {
                let envelope = self.receive()?;
                if envelope.id().is_some() {
                    return Err(FakeError::Unexpected(envelope.message().kind()));
                }
                envelope.into_message()
            }
        };
        if let Message::StreamStopped(_) = event {
            self.opened = None;
            self.ring.clear();
        }
        Ok(event)
    }

    /// The stamp in a slot, read through the relay's copy of its memfd.
    pub fn read_stamp(&self, slot: SlotId) -> Result<u64, FakeError> {
        let (_, memfd) = self
            .ring
            .iter()
            .find(|(held, _)| *held == slot)
            .ok_or(FakeError::Unexpected(MessageKind::FrameReady))?;
        Ok(read_stamp(memfd.as_fd())?)
    }

    /// ReleaseBuffer (a notification: no reply).
    pub fn release(&self, slot: SlotId) -> Result<(), FakeError> {
        let envelope = Envelope::event(Message::ReleaseBuffer(slot))?;
        Ok(self.connection.send(&envelope)?)
    }

    /// Sends raw bytes and descriptors, for the daemon's error paths.
    pub fn send_raw(&self, datagram: &[u8], fds: &[BorrowedFd<'_>]) -> Result<(), FakeError> {
        Ok(self.connection.send_raw(datagram, fds)?)
    }

    /// Waits for the daemon to close the connection; anything else it sends
    /// first is an error.
    pub fn expect_closed(&self) -> Result<(), FakeError> {
        match self.receive() {
            Err(FakeError::Recv(RecvError::Closed)) => Ok(()),
            Ok(envelope) => Err(FakeError::Unexpected(envelope.message().kind())),
            Err(error) => Err(error),
        }
    }
}
