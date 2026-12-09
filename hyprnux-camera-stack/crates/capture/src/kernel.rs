//! The kernel seam: every kernel operation the capture path makes, as one
//! trait with owned handle types (dropping a handle closes it) and plain
//! value types.
//!
//! The real side (`real.rs`) maps each method to one call of -uapi; the fake
//! (`fake.rs`) models the graph, the queue and the events for the tests.
//! Errors carry the operation and the errno and are `Copy`: no `String` is
//! built on the frame path.

pub use hyprnux_camera_stack_sensor::ledger::Applied;
pub use hyprnux_camera_stack_sensor::units::Timestamp;
pub use hyprnux_camera_stack_uapi::subdev::{ControlInfo, ExtControl, FrameSync, SelectionRect};
use hyprnux_camera_stack_uapi::subdev::{MbusFormat, Route, SubdevCaps};
pub use hyprnux_camera_stack_uapi::video::Done;
use hyprnux_camera_stack_uapi::video::{PixFormat, VideoCaps};
pub use hyprnux_camera_stack_uapi::{Errno, Interest, Ready};

use std::os::fd::BorrowedFd;

/// A character device by number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DevNode {
    pub major: u32,
    pub minor: u32,
}

/// One end of a link, as `MEDIA_IOC_SETUP_LINK` names it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadRef {
    pub entity: u32,
    pub index: u32,
}

/// `MEDIA_IOC_DEVICE_INFO`, the fields the walk reads.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MediaInfo {
    pub driver: String,
    pub model: String,
    pub bus_info: String,
    pub media_version: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entity {
    pub id: u32,
    pub name: String,
    /// `MEDIA_ENT_F_*`.
    pub function: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Interface {
    pub id: u32,
    /// `MEDIA_INTF_T_*`.
    pub kind: u32,
    pub devnode: DevNode,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pad {
    pub id: u32,
    pub entity: u32,
    pub index: u32,
    /// `MEDIA_PAD_FL_*`.
    pub flags: u32,
}

/// A data link joins two pad ids; an interface link joins an interface id
/// (`source`) to an entity id (`sink`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Link {
    pub id: u32,
    pub source: u32,
    pub sink: u32,
    /// `MEDIA_LNK_FL_*`, the link type included.
    pub flags: u32,
}

/// `MEDIA_IOC_G_TOPOLOGY`, walked once per start (twice with the read back);
/// the arrays keep their capacity from one walk to the next.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Topology {
    pub version: u64,
    pub entities: Vec<Entity>,
    pub interfaces: Vec<Interface>,
    pub pads: Vec<Pad>,
    pub links: Vec<Link>,
}

/// Every kernel operation of the seam, for errors, counters and the trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Op {
    OpenMedia,
    MediaInfo,
    Topology,
    SetupLink,
    LockGraph,
    OpenSubdev,
    OpenVideo,
    SubdevCaps,
    ClientCap,
    GetFormat,
    SetFormat,
    GetRouting,
    SetRouting,
    VideoFormat,
    QueryControl,
    SetControls,
    Subscribe,
    Unsubscribe,
    DequeueEvent,
    RequestBuffers,
    ExportBuffer,
    Queue,
    Dequeue,
    StreamOn,
    StreamOff,
    Arm,
    Wait,
    MapBuffer,
}

impl Op {
    /// The number of operations, for per-operation counters.
    pub const COUNT: usize = 28;

    /// The operation's index in per-operation counters.
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Whether the call changes kernel state (the trace records these).
    pub const fn mutates(self) -> bool {
        matches!(
            self,
            Op::SetupLink
                | Op::ClientCap
                | Op::SetFormat
                | Op::SetRouting
                | Op::VideoFormat
                | Op::SetControls
                | Op::StreamOn
                | Op::StreamOff
        )
    }

    /// The kernel call's name.
    pub const fn name(self) -> &'static str {
        match self {
            Op::OpenMedia => "open media",
            Op::MediaInfo => "MEDIA_IOC_DEVICE_INFO",
            Op::Topology => "MEDIA_IOC_G_TOPOLOGY",
            Op::SetupLink => "MEDIA_IOC_SETUP_LINK",
            Op::LockGraph => "flock graph",
            Op::OpenSubdev => "open subdev",
            Op::OpenVideo => "open video",
            Op::SubdevCaps => "VIDIOC_SUBDEV_QUERYCAP",
            Op::ClientCap => "VIDIOC_SUBDEV_S_CLIENT_CAP",
            Op::GetFormat => "VIDIOC_SUBDEV_G_FMT",
            Op::SetFormat => "VIDIOC_SUBDEV_S_FMT",
            Op::GetRouting => "VIDIOC_SUBDEV_G_ROUTING",
            Op::SetRouting => "VIDIOC_SUBDEV_S_ROUTING",
            Op::VideoFormat => "VIDIOC_S_FMT",
            Op::QueryControl => "VIDIOC_QUERY_EXT_CTRL",
            Op::SetControls => "VIDIOC_S_EXT_CTRLS",
            Op::Subscribe => "VIDIOC_SUBSCRIBE_EVENT",
            Op::Unsubscribe => "VIDIOC_UNSUBSCRIBE_EVENT",
            Op::DequeueEvent => "VIDIOC_DQEVENT",
            Op::RequestBuffers => "VIDIOC_REQBUFS",
            Op::ExportBuffer => "VIDIOC_EXPBUF",
            Op::Queue => "VIDIOC_QBUF",
            Op::Dequeue => "VIDIOC_DQBUF",
            Op::StreamOn => "VIDIOC_STREAMON",
            Op::StreamOff => "VIDIOC_STREAMOFF",
            Op::Arm => "epoll_ctl",
            Op::Wait => "epoll_wait",
            Op::MapBuffer => "mmap",
        }
    }
}

/// A refused kernel call: which one and why.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("{} failed: {errno}", op.name())]
pub struct KernelError {
    pub op: Op,
    pub errno: Errno,
    /// For a refused `VIDIOC_S_EXT_CTRLS`: the kernel's `error_idx` and the
    /// call's `count`; `None` for every other call.
    pub controls: Option<RefusedControls>,
}

/// Where a refused `VIDIOC_S_EXT_CTRLS` stopped, as the kernel reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefusedControls {
    pub error_idx: u32,
    pub count: u32,
}

impl RefusedControls {
    /// The controls of the call the driver wrote ([`Applied::from_error_idx`]:
    /// `error_idx` = `count` is a refusal at validation, nothing written,
    /// as M9 showed on the real ov08x40).
    pub const fn written(self) -> Applied {
        Applied::from_error_idx(self.error_idx, self.count)
    }
}

impl KernelError {
    pub const fn new(op: Op, errno: Errno) -> Self {
        Self {
            op,
            errno,
            controls: None,
        }
    }

    /// A refused `VIDIOC_S_EXT_CTRLS` with the kernel's `error_idx`.
    pub const fn controls(errno: Errno, error_idx: u32, count: u32) -> Self {
        Self {
            op: Op::SetControls,
            errno,
            controls: Some(RefusedControls { error_idx, count }),
        }
    }
}

/// What backs the capture queue's buffers (`V4L2_MEMORY_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Memory {
    /// The driver's buffers (lanes L0a, L0c and L1).
    #[default]
    Mmap,
    /// Buffers another device exported, queued by fd (lane L0b).
    Dmabuf,
}

/// The bytes of a read-only buffer mapping, read as 64-bit words.
pub trait BufferBytes {
    /// The mapped length in bytes.
    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The word at byte `offset`; `None` unless `offset` is a multiple of 8
    /// inside the mapping.
    fn load_u64(&self, offset: usize) -> Option<u64>;
}

/// What taking the graph lock found.
#[derive(Debug)]
pub enum Locked<L> {
    /// Ours until dropped.
    Taken(L),
    /// Another process holds it; nothing waited.
    Busy,
}

/// The kernel as the capture path sees it. Handles close when dropped.
pub trait Kernel {
    type Media;
    type Lock;
    type Subdev;
    type Video;
    /// An exported buffer (a dma-buf); dropping it closes it.
    type Export;
    /// A read-only mapping of a buffer; dropping it unmaps it.
    type Mapping: BufferBytes;

    fn open_media(&mut self, dev: DevNode) -> Result<Self::Media, KernelError>;
    fn media_info(&mut self, media: &Self::Media) -> Result<MediaInfo, KernelError>;
    /// Fills `into`, reusing its arrays.
    fn topology(&mut self, media: &Self::Media, into: &mut Topology) -> Result<(), KernelError>;
    fn setup_link(
        &mut self,
        media: &Self::Media,
        source: PadRef,
        sink: PadRef,
        flags: u32,
    ) -> Result<(), KernelError>;
    /// The exclusive, non-waiting lock of this media device's graph.
    fn lock_graph(&mut self, media: &Self::Media) -> Result<Locked<Self::Lock>, KernelError>;

    fn open_subdev(&mut self, dev: DevNode) -> Result<Self::Subdev, KernelError>;
    fn subdev_caps(&mut self, subdev: &Self::Subdev) -> Result<SubdevCaps, KernelError>;
    /// `S_CLIENT_CAP(STREAMS)`.
    fn set_client_streams(&mut self, subdev: &Self::Subdev) -> Result<(), KernelError>;
    /// `S_FMT` with `set`, else `G_FMT`, on (`pad`, stream 0); returns what
    /// the driver holds.
    fn subdev_format(
        &mut self,
        subdev: &Self::Subdev,
        pad: u32,
        set: Option<MbusFormat>,
    ) -> Result<MbusFormat, KernelError>;
    /// `G_ROUTING` into `routes`; returns the route count.
    fn subdev_routing(
        &mut self,
        subdev: &Self::Subdev,
        routes: &mut [Route],
    ) -> Result<u32, KernelError>;
    /// `S_ROUTING` with `routes`.
    fn set_subdev_routing(
        &mut self,
        subdev: &Self::Subdev,
        routes: &mut [Route],
    ) -> Result<(), KernelError>;

    // What a sensor without a file is described from: read-only
    // calls, their refusals counted as `GetFormat`. A kernel that cannot
    // answer refuses them (ENOTTY), and the sensor is then described from
    // what it did answer.

    /// `ENUM_MBUS_CODE` of (`pad`, stream 0) at `index`: `None` past the
    /// last code.
    fn subdev_enum_code(
        &mut self,
        subdev: &Self::Subdev,
        pad: u32,
        index: u32,
    ) -> Result<Option<u32>, KernelError> {
        let _ = (subdev, pad, index);
        Err(KernelError::new(Op::GetFormat, Errno::NOTTY))
    }

    /// `ENUM_FRAME_SIZE` of (`pad`, `code`) at `index`: the entry's largest
    /// size, `None` past the last entry.
    fn subdev_enum_size(
        &mut self,
        subdev: &Self::Subdev,
        pad: u32,
        code: u32,
        index: u32,
    ) -> Result<Option<(u32, u32)>, KernelError> {
        let _ = (subdev, pad, code, index);
        Err(KernelError::new(Op::GetFormat, Errno::NOTTY))
    }

    /// `G_SELECTION` of (`pad`, `target`) on the active state.
    fn subdev_selection(
        &mut self,
        subdev: &Self::Subdev,
        pad: u32,
        target: u32,
    ) -> Result<SelectionRect, KernelError> {
        let _ = (subdev, pad, target);
        Err(KernelError::new(Op::GetFormat, Errno::NOTTY))
    }

    /// Opens the capture node with the queue type its capabilities name
    /// (multi-planar only when single-planar capture is absent).
    fn open_video(&mut self, dev: DevNode) -> Result<(Self::Video, VideoCaps), KernelError>;
    /// `S_FMT` on the capture queue; returns what the driver set.
    fn set_video_format(
        &mut self,
        video: &Self::Video,
        format: &PixFormat,
    ) -> Result<PixFormat, KernelError>;

    /// `VIDIOC_QUERY_EXT_CTRL` of control `id`: its range.
    fn query_control(&mut self, subdev: &Self::Subdev, id: u32)
        -> Result<ControlInfo, KernelError>;
    /// `VIDIOC_S_EXT_CTRLS` of `controls`, `which` = CUR_VAL, applied in
    /// array order. A refusal carries `error_idx` and `count`
    /// ([`KernelError::controls`]): what it wrote is
    /// [`RefusedControls::written`] (M9).
    fn set_controls(
        &mut self,
        subdev: &Self::Subdev,
        controls: &mut [ExtControl],
    ) -> Result<(), KernelError>;

    // The stream half: buffers, frame-start events, readiness, time.

    /// `VIDIOC_SUBSCRIBE_EVENT(V4L2_EVENT_FRAME_SYNC, id 0)`.
    fn subscribe_frame_sync(&mut self, subdev: &Self::Subdev) -> Result<(), KernelError>;
    /// `VIDIOC_UNSUBSCRIBE_EVENT` of the same.
    fn unsubscribe_frame_sync(&mut self, subdev: &Self::Subdev) -> Result<(), KernelError>;
    /// `VIDIOC_DQEVENT`, non-blocking: `None` when no event is pending.
    fn dequeue_event(&mut self, subdev: &Self::Subdev) -> Result<Option<FrameSync>, KernelError>;
    /// `VIDIOC_REQBUFS` of `count` buffers of `memory` (0 frees them);
    /// returns the count granted and the queue's `V4L2_BUF_CAP_*`.
    fn request_buffers(
        &mut self,
        video: &Self::Video,
        count: u32,
        memory: Memory,
    ) -> Result<(u32, u32), KernelError>;
    /// `VIDIOC_EXPBUF` of buffer `index`, read-only and close-on-exec (D6).
    fn export_buffer(
        &mut self,
        video: &Self::Video,
        index: u32,
    ) -> Result<Self::Export, KernelError>;
    /// `VIDIOC_QBUF` of MMAP buffer `index`.
    fn queue(&mut self, video: &Self::Video, index: u32) -> Result<(), KernelError>;
    /// `VIDIOC_QBUF` of DMABUF buffer `index` backed by `fd` (lane L0b).
    fn queue_dmabuf(
        &mut self,
        video: &Self::Video,
        index: u32,
        fd: BorrowedFd<'_>,
    ) -> Result<(), KernelError>;
    /// Maps MMAP buffer `index` shared and read-only (lanes L0c and L1).
    fn map_read_only(
        &mut self,
        video: &Self::Video,
        index: u32,
    ) -> Result<Self::Mapping, KernelError>;
    /// `VIDIOC_DQBUF`, non-blocking: `None` when no buffer is done (EAGAIN).
    fn dequeue(&mut self, video: &Self::Video) -> Result<Option<Done>, KernelError>;
    /// `VIDIOC_STREAMON` (`on`) or `VIDIOC_STREAMOFF`.
    fn stream(&mut self, video: &Self::Video, on: bool) -> Result<(), KernelError>;
    /// Watches `subdev` for pending events (EPOLLPRI, level), as `token`.
    fn arm_events(&mut self, subdev: &Self::Subdev, token: u64) -> Result<(), KernelError>;
    /// Watches `video` for one done buffer (EPOLLIN | EPOLLONESHOT), as
    /// `token`; re-arming an armed node changes nothing.
    fn arm_capture(&mut self, video: &Self::Video, token: u64) -> Result<(), KernelError>;
    /// Waits until a watched source is ready; fills `ready` and returns how
    /// many entries it filled (0: nothing can ever become ready).
    fn wait(&mut self, ready: &mut [Ready]) -> Result<usize, KernelError>;
    /// CLOCK_MONOTONIC, the clock of the event and buffer timestamps.
    fn now(&self) -> Timestamp;

    // The shared event set: the kernel owns the one epoll set, and the
    // daemon's own fds (sockets, the GPU completion, the settings folders'
    // inotify watch) are watched in it, so one wake is one
    // epoll_wait. A ready entry whose token is not one of the stream's
    // tokens is the caller's own source (`Ready::Other(token)` of the
    // service specification): `Stream::on_ready` ignores it. The caller
    // picks tokens distinct from the stream's `events_token` and
    // `capture_token`.

    /// Watches `fd` as `token` for `interest` (no interest at all: only
    /// errors and hang-ups); an fd already watched has its token and
    /// interest replaced. The fd stays the caller's: deregister it before
    /// closing it. Refused (ENOSYS) by a kernel without a real event set.
    fn register(
        &mut self,
        fd: BorrowedFd<'_>,
        token: u64,
        interest: Interest,
    ) -> Result<(), KernelError> {
        let _ = (fd, token, interest);
        Err(KernelError::new(Op::Arm, Errno::NOSYS))
    }

    /// Stops watching `fd`, registered as `token`. The fd is needed because
    /// epoll removes by fd; the token lets a fake count its sources.
    fn deregister(&mut self, fd: BorrowedFd<'_>, token: u64) -> Result<(), KernelError> {
        let _ = (fd, token);
        Err(KernelError::new(Op::Arm, Errno::NOSYS))
    }

    /// [`Self::wait`] bounded by `timeout_ns` (`None`: no bound): 0 when
    /// nothing became ready within it. A kernel without a real clock
    /// refuses a bound (ENOSYS).
    fn wait_timeout(
        &mut self,
        ready: &mut [Ready],
        timeout_ns: Option<u64>,
    ) -> Result<usize, KernelError> {
        match timeout_ns {
            None => self.wait(ready),
            Some(_) => Err(KernelError::new(Op::Wait, Errno::NOSYS)),
        }
    }
}
