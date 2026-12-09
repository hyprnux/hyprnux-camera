//! The messages, their kinds and the envelope that carries a request id.

use std::num::{NonZeroU32, NonZeroU64};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use crate::layout::{Layout, PixelFormat};
use crate::socket::Side;
use crate::types::{
    invalid, BufferCount, CameraChange, CameraId, CameraKind, ClientName, Features, FormatSet,
    FrameFlags, FrameRateRange, InvalidValue, LayoutKind, Location, MemoryKind, RefuseReason,
    RequestId, Role, SensorName, Size, SizeList, SlotId, SlotSet, StopReason, StreamOptions,
    StreamState, Version,
};

/// Whether a message carries a request id, and whose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MessageClass {
    /// Client to daemon, a non-zero id the reply echoes.
    Request,
    /// Daemon to client, the id of the request it answers.
    Reply,
    /// Either way, id 0, no reply: daemon events and ReleaseBuffer.
    Event,
}

/// A message type, its u16 on the wire. Codes 0x1000-0x1FFF are reserved for
/// the gazed graph client; this version refuses them like any unknown type.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MessageKind {
    /// Client: version, role and name; the first message of a connection.
    Hello = 1,
    /// Daemon: the negotiated version and features.
    Welcome = 2,
    /// Daemon: the request is refused, with its reason.
    Refused = 3,
    /// Daemon: the request (AddBuffers, Start, Stop, Close, SetOptions) is
    /// done.
    Ack = 4,
    /// Client: list the cameras.
    ListCameras = 16,
    /// Daemon: the cameras.
    Cameras = 17,
    /// Daemon event: a camera appeared, disappeared or changed.
    CameraChanged = 18,
    /// Client: the daemon's stream state and counters.
    GetStatus = 19,
    /// Daemon: the status.
    Status = 20,
    /// Client: open a stream on a camera.
    OpenStream = 32,
    /// Daemon: the stream's buffer layout and slots.
    StreamOpened = 33,
    /// Client: the ring's descriptors, one set per slot.
    AddBuffers = 34,
    /// Client: start (or resume) frames.
    Start = 35,
    /// Client: pause frames; the stream and its buffers stay.
    Stop = 36,
    /// Client: end the stream; every slot returns to the relay.
    Close = 37,
    /// Daemon event: a frame is complete in a slot.
    FrameReady = 38,
    /// Client notification: a slot is free again.
    ReleaseBuffer = 39,
    /// Daemon event: the daemon ended the stream.
    StreamStopped = 40,
    /// Client (1.1): the user's level changed while a stream is open.
    SetOptions = 41,
}

impl MessageKind {
    const ALL: [Self; 19] = [
        Self::Hello,
        Self::Welcome,
        Self::Refused,
        Self::Ack,
        Self::ListCameras,
        Self::Cameras,
        Self::CameraChanged,
        Self::GetStatus,
        Self::Status,
        Self::OpenStream,
        Self::StreamOpened,
        Self::AddBuffers,
        Self::Start,
        Self::Stop,
        Self::Close,
        Self::FrameReady,
        Self::ReleaseBuffer,
        Self::StreamStopped,
        Self::SetOptions,
    ];

    /// Its u16 on the wire.
    pub fn code(self) -> u16 {
        self as u16
    }

    /// The kind of a wire code, if this version defines it.
    pub fn from_code(code: u16) -> Option<Self> {
        Self::ALL.into_iter().find(|kind| kind.code() == code)
    }

    /// Which side sends it.
    pub fn sender(self) -> Side {
        match self {
            Self::Hello
            | Self::ListCameras
            | Self::GetStatus
            | Self::OpenStream
            | Self::AddBuffers
            | Self::Start
            | Self::Stop
            | Self::Close
            | Self::ReleaseBuffer
            | Self::SetOptions => Side::Client,
            _ => Side::Daemon,
        }
    }

    /// Request, reply or event.
    pub fn class(self) -> MessageClass {
        match self {
            Self::Welcome
            | Self::Refused
            | Self::Ack
            | Self::Cameras
            | Self::Status
            | Self::StreamOpened => MessageClass::Reply,
            Self::CameraChanged | Self::FrameReady | Self::ReleaseBuffer | Self::StreamStopped => {
                MessageClass::Event
            }
            _ => MessageClass::Request,
        }
    }
}

/// Hello: the client's protocol version, the role it asks for, its name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Hello {
    /// The client's version.
    pub version: Version,
    /// The role asked for; [`crate::grant`] decides.
    pub role: Role,
    /// For the daemon's journal.
    pub name: ClientName,
}

/// Welcome: the version both sides speak and the daemon's features.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Welcome {
    /// The negotiated version ([`crate::negotiate_minor`]).
    pub version: Version,
    /// Features offered on this connection.
    pub features: Features,
}

/// One camera as the daemon offers it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraInfo {
    /// Stable across restarts and hotplug.
    pub id: CameraId,
    /// Color or infrared.
    pub kind: CameraKind,
    /// Where it faces.
    pub location: Location,
    /// Output formats.
    pub formats: FormatSet,
    /// Output sizes, largest first by convention.
    pub sizes: SizeList,
    /// Frame-rate range.
    pub rates: FrameRateRange,
    /// Its sensor's name (1.1), which names its files: `None` for a camera
    /// with no sensor files, and on a 1.0 connection.
    pub sensor: Option<SensorName>,
}

impl CameraInfo {
    /// The camera as a peer speaking `version` reads it: without the 1.1
    /// fields on a 1.0 connection.
    pub fn for_version(&self, version: Version) -> CameraInfo {
        let mut camera = self.clone();
        if version.minor == 0 {
            camera.sensor = None;
        }
        camera
    }
}

/// The daemon's cameras: 0 to 8.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct CameraList(Vec<CameraInfo>);

impl CameraList {
    /// The most cameras one reply lists.
    pub const MAX: usize = 8;

    /// The list, if it holds at most [`CameraList::MAX`] cameras.
    pub fn new(cameras: Vec<CameraInfo>) -> Result<Self, InvalidValue> {
        if cameras.len() <= Self::MAX {
            Ok(Self(cameras))
        } else {
            Err(invalid("camera list"))
        }
    }

    /// The cameras.
    pub fn as_slice(&self) -> &[CameraInfo] {
        &self.0
    }
}

/// CameraChanged: what happened, and the camera's info (its last, when
/// removed).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CameraChanged {
    /// Added, removed or changed.
    pub change: CameraChange,
    /// The camera.
    pub camera: CameraInfo,
}

/// Status: the stream of the asking connection and the daemon's counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status {
    /// The connection's stream.
    pub stream: StreamState,
    /// FrameReady messages sent on this stream.
    pub frames_ready: u64,
    /// Outputs skipped on this stream (no free slot, or a full socket).
    pub outputs_skipped: u64,
}

/// OpenStream: the stream the relay's consumer fixated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OpenStream {
    /// Which camera.
    pub camera: CameraId,
    /// Output size.
    pub size: Size,
    /// Output format.
    pub format: PixelFormat,
    /// How the relay supplies the ring.
    pub memory: MemoryKind,
    /// Which layout the ring's consumers read: the daemon builds it with
    /// [`Layout::of_kind`].
    pub layout: LayoutKind,
    /// Acceptable frame rates; the daemon stays inside.
    pub rates: FrameRateRange,
    /// Ring size.
    pub buffers: BufferCount,
    /// The user's option layer (with 1.1, its preset and sensor texts).
    pub options: StreamOptions,
}

/// SetOptions (1.1): the user's level changed while the relay's stream is
/// open; the daemon applies it to that stream (Ack), each key by its class.
/// The relay sends it only on a 1.1 connection; otherwise, and when it is
/// refused, the next OpenStream carries the texts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SetOptions {
    /// The open stream's camera.
    pub camera: CameraId,
    /// The same texts as OpenStream's.
    pub options: StreamOptions,
}

/// StreamOpened: the layout of every buffer and the ring's slots (as many as
/// OpenStream asked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamOpened {
    /// Format, size, planes, buffer size.
    pub layout: Layout,
    /// The slots AddBuffers must fill, all of them.
    pub slots: SlotSet,
}

/// The descriptors of one slot in AddBuffers.
#[derive(Debug)]
pub struct SlotBuffer {
    /// The slot.
    pub slot: SlotId,
    /// The sealed memfd (F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL).
    pub memfd: OwnedFd,
    /// The udmabuf made from it, with [`MemoryKind::MemfdUdmabuf`] only.
    pub udmabuf: Option<OwnedFd>,
}

/// AddBuffers: one [`SlotBuffer`] per slot, in ascending slot order; on the
/// wire, each slot's memfd then its udmabuf.
#[derive(Debug)]
pub struct AddBuffers {
    memory: MemoryKind,
    slots: SlotSet,
    buffers: Vec<SlotBuffer>,
}

impl AddBuffers {
    /// The set, if its slots are distinct (2 to 8) and each carries exactly
    /// the descriptors `memory` names. It is sorted by slot.
    pub fn new(memory: MemoryKind, mut buffers: Vec<SlotBuffer>) -> Result<Self, InvalidValue> {
        buffers.sort_by_key(|buffer| buffer.slot);
        let bits = buffers
            .iter()
            .try_fold(0u8, |bits, buffer| {
                let bit = 1 << buffer.slot.index();
                (bits & bit == 0).then_some(bits | bit)
            })
            .ok_or(invalid("slot set"))?;
        let slots = SlotSet::from_bits(bits)?;
        let udmabuf = memory == MemoryKind::MemfdUdmabuf;
        if buffers
            .iter()
            .any(|buffer| buffer.udmabuf.is_some() != udmabuf)
        {
            return Err(invalid("buffer descriptors"));
        }
        Ok(Self {
            memory,
            slots,
            buffers,
        })
    }

    /// The memory kind.
    pub fn memory(&self) -> MemoryKind {
        self.memory
    }

    /// The slots filled.
    pub fn slots(&self) -> SlotSet {
        self.slots
    }

    /// The buffers, ascending by slot.
    pub fn buffers(&self) -> &[SlotBuffer] {
        &self.buffers
    }

    /// The buffers, owned.
    pub fn into_buffers(self) -> Vec<SlotBuffer> {
        self.buffers
    }
}

/// FrameReady: a frame is complete (GPU work done) in a slot, which the
/// relay owns until ReleaseBuffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameReady {
    /// Where the frame is.
    pub slot: SlotId,
    /// Capture sequence (V4L2 sequence, unwrapped).
    pub sequence: u64,
    /// Sensor timestamp, CLOCK_MONOTONIC nanoseconds (the PipeWire pts).
    pub timestamp_ns: u64,
    /// Frame duration in nanoseconds.
    pub duration_ns: NonZeroU64,
    /// Exposure in nanoseconds.
    pub exposure_ns: u64,
    /// Total gain in thousandths (1000 is 1.0x).
    pub gain_milli: NonZeroU32,
    /// Outputs skipped since the previous FrameReady.
    pub outputs_skipped: u32,
    /// Discontinuity, corrupt, repeated.
    pub flags: FrameFlags,
}

/// Every message of protocol 1.1. Bodies are in [`crate::encode`].
#[derive(Debug)]
pub enum Message {
    /// Client, request.
    Hello(Hello),
    /// Daemon, reply to Hello.
    Welcome(Welcome),
    /// Daemon, reply to any request.
    Refused(RefuseReason),
    /// Daemon, reply to AddBuffers, Start, Stop, Close or SetOptions.
    Ack,
    /// Client, request.
    ListCameras,
    /// Daemon, reply to ListCameras.
    Cameras(CameraList),
    /// Daemon, event.
    CameraChanged(CameraChanged),
    /// Client, request.
    GetStatus,
    /// Daemon, reply to GetStatus.
    Status(Status),
    /// Client, request.
    OpenStream(OpenStream),
    /// Daemon, reply to OpenStream.
    StreamOpened(StreamOpened),
    /// Client, request, with descriptors.
    AddBuffers(AddBuffers),
    /// Client, request.
    Start,
    /// Client, request.
    Stop,
    /// Client, request.
    Close,
    /// Daemon, event.
    FrameReady(FrameReady),
    /// Client, notification.
    ReleaseBuffer(SlotId),
    /// Daemon, event.
    StreamStopped(StopReason),
    /// Client, request (1.1).
    SetOptions(SetOptions),
}

impl Message {
    /// Its kind.
    pub fn kind(&self) -> MessageKind {
        match self {
            Self::Hello(_) => MessageKind::Hello,
            Self::Welcome(_) => MessageKind::Welcome,
            Self::Refused(_) => MessageKind::Refused,
            Self::Ack => MessageKind::Ack,
            Self::ListCameras => MessageKind::ListCameras,
            Self::Cameras(_) => MessageKind::Cameras,
            Self::CameraChanged(_) => MessageKind::CameraChanged,
            Self::GetStatus => MessageKind::GetStatus,
            Self::Status(_) => MessageKind::Status,
            Self::OpenStream(_) => MessageKind::OpenStream,
            Self::StreamOpened(_) => MessageKind::StreamOpened,
            Self::AddBuffers(_) => MessageKind::AddBuffers,
            Self::Start => MessageKind::Start,
            Self::Stop => MessageKind::Stop,
            Self::Close => MessageKind::Close,
            Self::FrameReady(_) => MessageKind::FrameReady,
            Self::ReleaseBuffer(_) => MessageKind::ReleaseBuffer,
            Self::StreamStopped(_) => MessageKind::StreamStopped,
            Self::SetOptions(_) => MessageKind::SetOptions,
        }
    }

    /// The descriptors it carries, in wire order.
    pub fn fds(&self) -> Vec<BorrowedFd<'_>> {
        let Self::AddBuffers(add) = self else {
            return Vec::new();
        };
        add.buffers
            .iter()
            .flat_map(|buffer| std::iter::once(&buffer.memfd).chain(buffer.udmabuf.as_ref()))
            .map(AsFd::as_fd)
            .collect()
    }
}

/// A message with its request id, checked against its class: a request or a
/// reply has a non-zero id, an event has none.
#[derive(Debug)]
pub struct Envelope {
    id: RequestId,
    message: Message,
}

impl Envelope {
    /// The envelope, if `id` fits the message's class.
    pub fn new(id: RequestId, message: Message) -> Result<Self, InvalidValue> {
        let event = message.kind().class() == MessageClass::Event;
        if id.is_none() == event {
            Ok(Self { id, message })
        } else {
            Err(invalid("request id"))
        }
    }

    /// An event or notification (id 0).
    pub fn event(message: Message) -> Result<Self, InvalidValue> {
        Self::new(None, message)
    }

    /// The request id.
    pub fn id(&self) -> RequestId {
        self.id
    }

    /// The message.
    pub fn message(&self) -> &Message {
        &self.message
    }

    /// The message, owned.
    pub fn into_message(self) -> Message {
        self.message
    }
}
