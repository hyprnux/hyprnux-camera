//! The errors of the kernel calls, named after what was being done.
//! Where the kernel gave an errno it is carried; a variant without one names a
//! condition this crate found itself.

use std::path::PathBuf;

use rustix::io::Errno;

/// A refused kernel call, or a result the crate cannot use.
#[derive(Debug, thiserror::Error)]
pub enum UapiError {
    #[error("memfd_create failed: {0}")]
    MemfdCreate(#[source] Errno),
    #[error(
        "a memfd cannot be {0} bytes long: udmabuf needs a non-zero multiple of the page size"
    )]
    MemfdSize(u64),
    #[error("cannot size the memfd to {size} bytes: {source}")]
    MemfdResize { size: u64, source: Errno },
    #[error("cannot seal the memfd: {0}")]
    Seal(#[source] Errno),
    #[error("cannot read the memfd seals: {0}")]
    ReadSeals(#[source] Errno),
    #[error("the memfd carries seals {found:#x}, which lack {missing:#x}")]
    SealsMissing { found: u32, missing: u32 },
    #[error("a mapping of {0} bytes does not fit the address space")]
    MappingTooLarge(u64),
    #[error("cannot map the memfd: {0}")]
    Map(#[source] Errno),
    #[error("cannot map capture buffer {index} read-only: {source}")]
    MapBuffer {
        index: u32,
        #[source]
        source: Errno,
    },
    #[error("mmap reported success with a null address")]
    MapReturnedNull,
    #[error("the memfd's fd number does not fit UDMABUF_CREATE's 32-bit field")]
    FdOutOfRange,
    #[error("cannot open {path}: {source}")]
    OpenDevice {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("UDMABUF_CREATE refused the memfd: {0}")]
    UdmabufCreate(#[source] Errno),
    #[error("cannot read the dma-buf size: {0}")]
    DmaBufSize(#[source] Errno),
    #[error("DMA_BUF_IOCTL_SYNC failed: {0}")]
    DmaBufSync(#[source] Errno),
    #[error("DMA_BUF_IOCTL_EXPORT_SYNC_FILE failed: {0}")]
    ExportSyncFile(#[source] Errno),
    #[error("DMA_BUF_IOCTL_EXPORT_SYNC_FILE succeeded but returned fd {0}")]
    ExportReturnedNoFd(i32),
    #[error("DMA_BUF_IOCTL_IMPORT_SYNC_FILE failed: {0}")]
    ImportSyncFile(#[source] Errno),
    #[error("waiting on a sync_file failed: {0}")]
    SyncFileWait(#[source] Errno),
    #[error("the sync_file fd is in error (poll revents {0:#x})")]
    SyncFileBroken(u32),
    #[error("SYNC_IOC_FILE_INFO failed: {0}")]
    SyncFileInfo(#[source] Errno),
    #[error("polling a dma-buf for its implicit fences failed: {0}")]
    DmaBufPoll(#[source] Errno),
    #[error("the dma-buf fd is in error (poll revents {0:#x})")]
    DmaBufPollBroken(u32),
    #[error("CPU {cpu} is beyond the affinity mask's {limit} CPUs")]
    NoSuchCpu { cpu: usize, limit: usize },
    #[error("cannot pin the thread to CPU {cpu}: {source}")]
    PinThread { cpu: usize, source: Errno },
    #[error("epoll_create1 failed: {0}")]
    EpollCreate(#[source] Errno),
    #[error("epoll_ctl failed: {0}")]
    EpollControl(#[source] Errno),
    #[error("epoll_wait failed: {0}")]
    EpollWait(#[source] Errno),
    #[error(
        "a frame clock cannot have a period of {0} ns: it must be above 0 and at most one minute"
    )]
    FramePeriod(u64),
    #[error("timerfd_create failed: {0}")]
    TimerCreate(#[source] Errno),
    #[error("timerfd_settime failed: {0}")]
    TimerSet(#[source] Errno),
    #[error("reading the timerfd's expiry count failed: {0}")]
    TimerRead(#[source] Errno),
    #[error("{call} failed: {errno}")]
    Ioctl { call: &'static str, errno: Errno },
    #[error("the media topology changed between its count and array calls three times")]
    TopologyUnstable,
    #[error("character device {major}:{minor} refused: {reason}")]
    DeviceNode {
        major: u32,
        minor: u32,
        reason: &'static str,
    },
    #[error("cannot open character device {major}:{minor}: {errno}")]
    DeviceOpen {
        major: u32,
        minor: u32,
        errno: Errno,
    },
    #[error("VIDIOC_EXPBUF succeeded but returned fd {0}")]
    ExportBufferNoFd(i32),
    #[error("VIDIOC_S_EXT_CTRLS failed at control {error_idx} of {count}: {errno}")]
    Controls {
        errno: Errno,
        error_idx: u32,
        count: u32,
    },
    #[error("VIDIOC_DQEVENT returned event type {0}, which was never subscribed")]
    UnexpectedEvent(u32),
    #[error("cannot open the lock file {path}: {errno}")]
    LockOpen { path: PathBuf, errno: Errno },
    #[error("cannot lock {path}: {errno}")]
    Lock { path: PathBuf, errno: Errno },
    #[error("cannot fstat the received fd: {0}")]
    Stat(#[source] Errno),
    #[error("the received fd is not a memfd")]
    NotAMemfd,
    #[error("a received memfd of {size} bytes is outside {min}..={max} or off the page grid")]
    ReceivedSize { size: u64, min: u64, max: u64 },
    #[error("cannot read the fd's fdinfo: {0}")]
    FdInfo(#[source] std::io::Error),
    #[error("the received fd is not a udmabuf (exporter {0:?})")]
    NotAUdmabuf(String),
    #[error("offset {offset} is not an aligned word inside the {size}-byte dma-buf")]
    DmaBufOffset { offset: u64, size: u64 },
    #[error("cannot map the dma-buf: {0}")]
    DmaBufMap(#[source] Errno),
    #[error("inotify_init1 failed: {0}")]
    InotifyInit(#[source] Errno),
    #[error("cannot watch {path}: {errno}")]
    InotifyWatch { path: PathBuf, errno: Errno },
    #[error("reading the inotify events failed: {0}")]
    InotifyRead(#[source] Errno),
}

impl UapiError {
    /// The errno of a refused ioctl, open or lock, the one a caller branches
    /// on (EAGAIN, ENODEV, EBUSY...).
    pub fn errno(&self) -> Option<Errno> {
        match self {
            Self::Ioctl { errno, .. }
            | Self::DeviceOpen { errno, .. }
            | Self::Controls { errno, .. }
            | Self::LockOpen { errno, .. }
            | Self::Lock { errno, .. }
            | Self::MapBuffer { source: errno, .. } => Some(*errno),
            _ => None,
        }
    }
}
