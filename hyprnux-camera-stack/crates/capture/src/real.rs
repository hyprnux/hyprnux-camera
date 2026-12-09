//! The real side of the seam: each method is one call of -uapi (two for a
//! capture node that has only a multi-planar queue, and for an arm that
//! registers its node). No `unsafe` here: every kernel call is in -uapi.
//!
//! This side is compiled with the crate and never run by its tests: they
//! construct only the fake. The daemon builds a [`Uapi`] and runs the same
//! graph, stream and control code over it.

use std::os::fd::{AsFd, BorrowedFd};
use std::path::PathBuf;

use hyprnux_camera_stack_uapi::media::{self, MediaDevice};
use hyprnux_camera_stack_uapi::subdev::{MbusFormat, Route, SubdevCaps, SubdevDevice};
use hyprnux_camera_stack_uapi::video::{
    BufferMapping, PixFormat, VideoCaps, VideoDevice, CAP_VIDEO_CAPTURE, CAP_VIDEO_CAPTURE_MPLANE,
    MEMORY_DMABUF, MEMORY_MMAP,
};
use hyprnux_camera_stack_uapi::{
    char_device_path, monotonic_ns, DmaBuf, EventSet, GraphLock, Interest, LockOutcome, UapiError,
};

use crate::kernel::{
    BufferBytes, ControlInfo, DevNode, Done, Entity, Errno, ExtControl, FrameSync, Interface,
    Kernel, KernelError, Link, Locked, MediaInfo, Memory, Op, Pad, PadRef, Ready, SelectionRect,
    Timestamp, Topology,
};

/// The frame-sync event id: the first (and only) stream of a sub-device.
const FRAME_SYNC_ID: u32 = 0;
/// The stream every format call targets (one stream per pad here).
const STREAM: u32 = 0;

/// The kernel through -uapi, with the epoll set the stream's nodes are
/// watched in.
#[derive(Debug)]
pub struct Uapi {
    events: EventSet,
    /// The last topology read, its arrays reused from walk to walk.
    scratch: media::Topology,
}

impl Uapi {
    pub fn new() -> Result<Self, KernelError> {
        Ok(Self {
            events: EventSet::new().map_err(fail(Op::Wait))?,
            scratch: media::Topology::default(),
        })
    }

    /// [`Kernel::wait`] bounded by `timeout_ns`: 0 when nothing became ready
    /// within it. For a bench's stall watchdog only; the daemon's loop waits
    /// with no bound.
    pub fn wait_within(
        &mut self,
        ready: &mut [Ready],
        timeout_ns: u64,
    ) -> Result<usize, KernelError> {
        self.events
            .wait_ready_within(ready, Some(timeout_ns))
            .map_err(fail(Op::Wait))
    }

    /// Watches `fd` as `token` with `interest`: changed in place when it is
    /// already watched, added otherwise.
    fn watch(&self, fd: impl AsFd, token: u64, interest: Interest) -> Result<(), KernelError> {
        match self.events.modify(fd.as_fd(), token, interest) {
            Err(UapiError::EpollControl(Errno::NOENT)) => self
                .events
                .add_with(fd.as_fd(), token, interest)
                .map_err(fail(Op::Arm)),
            other => other.map_err(fail(Op::Arm)),
        }
    }
}

/// An open media device and its `/dev` path (the graph lock opens it).
#[derive(Debug)]
pub struct RealMedia {
    device: MediaDevice,
    path: PathBuf,
}

/// A refused -uapi call as the seam reports it: the operation and the
/// errno (EIO when the refusal carries none, as a malformed reply); a
/// refused S_EXT_CTRLS keeps the kernel's `error_idx` and `count`.
pub(crate) fn fail(op: Op) -> impl Fn(UapiError) -> KernelError {
    move |e| {
        if let UapiError::Controls {
            errno,
            error_idx,
            count,
        } = e
        {
            return KernelError {
                op,
                ..KernelError::controls(errno, error_idx, count)
            };
        }
        let errno = match e {
            UapiError::EpollCreate(errno)
            | UapiError::EpollControl(errno)
            | UapiError::EpollWait(errno) => errno,
            other => other.errno().unwrap_or(Errno::IO),
        };
        KernelError::new(op, errno)
    }
}

impl BufferBytes for BufferMapping {
    fn len(&self) -> usize {
        BufferMapping::len(self)
    }

    fn load_u64(&self, offset: usize) -> Option<u64> {
        BufferMapping::load_u64(self, offset)
    }
}

/// The paced fake's buffers, read as a consumer would read the capture.
impl BufferBytes for hyprnux_camera_stack_uapi::MappedMemfd {
    fn len(&self) -> usize {
        hyprnux_camera_stack_uapi::MappedMemfd::len(self)
    }

    fn load_u64(&self, offset: usize) -> Option<u64> {
        hyprnux_camera_stack_uapi::MappedMemfd::load_u64(self, offset)
    }
}

fn text(s: Option<&str>) -> String {
    s.unwrap_or_default().to_owned()
}

impl Kernel for Uapi {
    type Media = RealMedia;
    type Lock = GraphLock;
    type Subdev = SubdevDevice;
    type Video = VideoDevice;
    type Export = DmaBuf;
    type Mapping = BufferMapping;

    fn open_media(&mut self, dev: DevNode) -> Result<RealMedia, KernelError> {
        let path = char_device_path(dev.major, dev.minor).map_err(fail(Op::OpenMedia))?;
        let device = MediaDevice::open(dev.major, dev.minor).map_err(fail(Op::OpenMedia))?;
        Ok(RealMedia { device, path })
    }

    fn media_info(&mut self, media: &RealMedia) -> Result<MediaInfo, KernelError> {
        let info = media.device.device_info().map_err(fail(Op::MediaInfo))?;
        Ok(MediaInfo {
            driver: text(info.driver()),
            model: text(info.model()),
            bus_info: text(info.bus_info()),
            media_version: info.media_version(),
        })
    }

    fn topology(&mut self, media: &RealMedia, into: &mut Topology) -> Result<(), KernelError> {
        media
            .device
            .topology(&mut self.scratch)
            .map_err(fail(Op::Topology))?;
        let t = &self.scratch;
        into.version = t.version();
        into.entities.clear();
        into.entities.extend(t.entities().iter().map(|e| Entity {
            id: e.id(),
            name: text(e.name()),
            function: e.function(),
        }));
        into.interfaces.clear();
        into.interfaces.extend(t.interfaces().iter().map(|i| {
            let (major, minor) = i.devnode();
            Interface {
                id: i.id(),
                kind: i.interface_type(),
                devnode: DevNode { major, minor },
            }
        }));
        into.pads.clear();
        into.pads.extend(t.pads().iter().map(|p| Pad {
            id: p.id(),
            entity: p.entity_id(),
            index: p.index(),
            flags: p.flags(),
        }));
        into.links.clear();
        into.links.extend(t.links().iter().map(|l| Link {
            id: l.id(),
            source: l.source_id(),
            sink: l.sink_id(),
            flags: l.flags(),
        }));
        Ok(())
    }

    fn setup_link(
        &mut self,
        media: &RealMedia,
        source: PadRef,
        sink: PadRef,
        flags: u32,
    ) -> Result<(), KernelError> {
        let pad = |p: PadRef| {
            u16::try_from(p.index)
                .map(|index| media::PadRef {
                    entity: p.entity,
                    index,
                })
                .map_err(|_| KernelError::new(Op::SetupLink, Errno::INVAL))
        };
        media
            .device
            .setup_link(pad(source)?, pad(sink)?, flags)
            .map_err(fail(Op::SetupLink))
    }

    fn lock_graph(&mut self, media: &RealMedia) -> Result<Locked<GraphLock>, KernelError> {
        match GraphLock::try_take(&media.path).map_err(fail(Op::LockGraph))? {
            LockOutcome::Taken(lock) => Ok(Locked::Taken(lock)),
            LockOutcome::Busy => Ok(Locked::Busy),
        }
    }

    fn open_subdev(&mut self, dev: DevNode) -> Result<SubdevDevice, KernelError> {
        SubdevDevice::open(dev.major, dev.minor).map_err(fail(Op::OpenSubdev))
    }

    fn subdev_caps(&mut self, subdev: &SubdevDevice) -> Result<SubdevCaps, KernelError> {
        subdev.querycap().map_err(fail(Op::SubdevCaps))
    }

    fn set_client_streams(&mut self, subdev: &SubdevDevice) -> Result<(), KernelError> {
        subdev
            .set_client_streams()
            .map(|_| ())
            .map_err(fail(Op::ClientCap))
    }

    fn subdev_format(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        set: Option<MbusFormat>,
    ) -> Result<MbusFormat, KernelError> {
        let op = if set.is_some() {
            Op::SetFormat
        } else {
            Op::GetFormat
        };
        subdev.format(pad, STREAM, set).map_err(fail(op))
    }

    fn subdev_routing(
        &mut self,
        subdev: &SubdevDevice,
        routes: &mut [Route],
    ) -> Result<u32, KernelError> {
        subdev.routing(routes).map_err(fail(Op::GetRouting))
    }

    fn set_subdev_routing(
        &mut self,
        subdev: &SubdevDevice,
        routes: &mut [Route],
    ) -> Result<(), KernelError> {
        subdev
            .set_routing(routes)
            .map(|_| ())
            .map_err(fail(Op::SetRouting))
    }

    fn subdev_enum_code(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        index: u32,
    ) -> Result<Option<u32>, KernelError> {
        subdev.enum_code(pad, index).map_err(fail(Op::GetFormat))
    }

    fn subdev_enum_size(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        code: u32,
        index: u32,
    ) -> Result<Option<(u32, u32)>, KernelError> {
        subdev
            .enum_size(pad, code, index)
            .map_err(fail(Op::GetFormat))
    }

    fn subdev_selection(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        target: u32,
    ) -> Result<SelectionRect, KernelError> {
        subdev.selection(pad, target).map_err(fail(Op::GetFormat))
    }

    /// Opened single-planar first; reopened multi-planar when the node has
    /// only that queue (M6).
    fn open_video(&mut self, dev: DevNode) -> Result<(VideoDevice, VideoCaps), KernelError> {
        let open = |multiplanar| {
            VideoDevice::open(dev.major, dev.minor, multiplanar).map_err(fail(Op::OpenVideo))
        };
        let video = open(false)?;
        let caps = video.querycap().map_err(fail(Op::OpenVideo))?;
        let only_mplane = caps.device_caps & CAP_VIDEO_CAPTURE == 0
            && caps.device_caps & CAP_VIDEO_CAPTURE_MPLANE != 0;
        if only_mplane {
            drop(video);
            return Ok((open(true)?, caps));
        }
        Ok((video, caps))
    }

    fn set_video_format(
        &mut self,
        video: &VideoDevice,
        format: &PixFormat,
    ) -> Result<PixFormat, KernelError> {
        video.set_format(format).map_err(fail(Op::VideoFormat))
    }

    fn query_control(
        &mut self,
        subdev: &SubdevDevice,
        id: u32,
    ) -> Result<ControlInfo, KernelError> {
        subdev.query_control(id).map_err(fail(Op::QueryControl))
    }

    fn set_controls(
        &mut self,
        subdev: &SubdevDevice,
        controls: &mut [ExtControl],
    ) -> Result<(), KernelError> {
        subdev.set_controls(controls).map_err(fail(Op::SetControls))
    }

    fn subscribe_frame_sync(&mut self, subdev: &SubdevDevice) -> Result<(), KernelError> {
        subdev
            .subscribe_frame_sync(FRAME_SYNC_ID)
            .map_err(fail(Op::Subscribe))
    }

    fn unsubscribe_frame_sync(&mut self, subdev: &SubdevDevice) -> Result<(), KernelError> {
        subdev
            .unsubscribe_frame_sync(FRAME_SYNC_ID)
            .map_err(fail(Op::Unsubscribe))
    }

    fn dequeue_event(&mut self, subdev: &SubdevDevice) -> Result<Option<FrameSync>, KernelError> {
        subdev.dequeue_event().map_err(fail(Op::DequeueEvent))
    }

    fn request_buffers(
        &mut self,
        video: &VideoDevice,
        count: u32,
        memory: Memory,
    ) -> Result<(u32, u32), KernelError> {
        let memory = match memory {
            Memory::Mmap => MEMORY_MMAP,
            Memory::Dmabuf => MEMORY_DMABUF,
        };
        video
            .request_buffers(count, memory)
            .map_err(fail(Op::RequestBuffers))
    }

    fn export_buffer(&mut self, video: &VideoDevice, index: u32) -> Result<DmaBuf, KernelError> {
        video.export(index).map_err(fail(Op::ExportBuffer))
    }

    fn queue(&mut self, video: &VideoDevice, index: u32) -> Result<(), KernelError> {
        video.queue(index).map_err(fail(Op::Queue))
    }

    fn queue_dmabuf(
        &mut self,
        video: &VideoDevice,
        index: u32,
        fd: BorrowedFd<'_>,
    ) -> Result<(), KernelError> {
        video.queue_dmabuf(index, fd).map_err(fail(Op::Queue))
    }

    fn map_read_only(
        &mut self,
        video: &VideoDevice,
        index: u32,
    ) -> Result<BufferMapping, KernelError> {
        video.map_read_only(index).map_err(fail(Op::MapBuffer))
    }

    fn dequeue(&mut self, video: &VideoDevice) -> Result<Option<Done>, KernelError> {
        video.dequeue().map_err(fail(Op::Dequeue))
    }

    fn stream(&mut self, video: &VideoDevice, on: bool) -> Result<(), KernelError> {
        let op = if on { Op::StreamOn } else { Op::StreamOff };
        video.stream(on).map_err(fail(op))
    }

    fn arm_events(&mut self, subdev: &SubdevDevice, token: u64) -> Result<(), KernelError> {
        let interest = Interest {
            priority: true,
            ..Interest::default()
        };
        self.watch(subdev, token, interest)
    }

    fn arm_capture(&mut self, video: &VideoDevice, token: u64) -> Result<(), KernelError> {
        let interest = Interest {
            read: true,
            one_shot: true,
            ..Interest::default()
        };
        self.watch(video, token, interest)
    }

    /// Blocks until a watched node is ready; never returns 0.
    fn wait(&mut self, ready: &mut [Ready]) -> Result<usize, KernelError> {
        self.events.wait_ready(ready).map_err(fail(Op::Wait))
    }

    fn register(
        &mut self,
        fd: BorrowedFd<'_>,
        token: u64,
        interest: Interest,
    ) -> Result<(), KernelError> {
        self.watch(fd, token, interest)
    }

    fn deregister(&mut self, fd: BorrowedFd<'_>, _token: u64) -> Result<(), KernelError> {
        self.events.remove(fd).map_err(fail(Op::Arm))
    }

    /// One epoll_wait over the capture nodes and every registered fd.
    fn wait_timeout(
        &mut self,
        ready: &mut [Ready],
        timeout_ns: Option<u64>,
    ) -> Result<usize, KernelError> {
        self.events
            .wait_ready_within(ready, timeout_ns)
            .map_err(fail(Op::Wait))
    }

    fn now(&self) -> Timestamp {
        Timestamp::from_ns(monotonic_ns())
    }
}
