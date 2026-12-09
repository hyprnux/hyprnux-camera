//! sync_file fds: a fence the kernel signals, waited on by poll.
//!
//! A sync_file becomes readable (POLLIN) when its fence signals. The wait here
//! is one `poll` with no timeout: the thread sleeps until the kernel wakes it,
//! with no timer and no loop on the clock. An event loop adds the fd to its
//! epoll set instead. [`SyncFile::probe`] is the one-shot readiness probe (a
//! zero timeout, one call) a bench uses to record that a fence is still
//! pending at a given point.
//!
//! [`SyncFile::info`] reads the fence state and the time each fence signalled
//! with `SYNC_IOC_FILE_INFO`. Layouts and request number from
//! `linux/sync_file.h`:
//! - `struct sync_file_info { char name[32]; __s32 status; __u32 flags;
//!   __u32 num_fences; __u32 pad; __u64 sync_fence_info; }`;
//! - `struct sync_fence_info { char obj_name[32]; char driver_name[32];
//!   __s32 status; __u32 flags; __u64 timestamp_ns; }`;
//! - `SYNC_IOC_FILE_INFO = _IOWR('>', 4, struct sync_file_info)`.
//!
//! A fence's signal time is in CLOCK_MONOTONIC nanoseconds, the clock
//! [`monotonic_ns`](crate::monotonic_ns) reads.

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use rustix::event::PollFlags;
use rustix::io::Errno;
use rustix::ioctl::{opcode, Opcode, Updater};

use crate::poll::{poll_fd, PollFailure, PollMode};
use crate::UapiError;

/// `struct sync_file_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RawSyncFileInfo {
    name: [u8; 32],
    status: i32,
    flags: u32,
    num_fences: u32,
    pad: u32,
    sync_fence_info: u64,
}

/// `struct sync_fence_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct RawFenceInfo {
    obj_name: [u8; 32],
    driver_name: [u8; 32],
    status: i32,
    flags: u32,
    timestamp_ns: u64,
}

const _: () = assert!(std::mem::size_of::<RawSyncFileInfo>() == 56);
const _: () = assert!(std::mem::size_of::<RawFenceInfo>() == 80);

impl RawSyncFileInfo {
    const ZERO: Self = Self {
        name: [0; 32],
        status: 0,
        flags: 0,
        num_fences: 0,
        pad: 0,
        sync_fence_info: 0,
    };
}

impl RawFenceInfo {
    const ZERO: Self = Self {
        obj_name: [0; 32],
        driver_name: [0; 32],
        status: 0,
        flags: 0,
        timestamp_ns: 0,
    };
}

const SYNC_IOC_MAGIC: u8 = b'>';
/// `SYNC_IOC_FILE_INFO`.
const SYNC_IOC_FILE_INFO: Opcode = opcode::read_write::<RawSyncFileInfo>(SYNC_IOC_MAGIC, 4);

/// A fence's state as the kernel reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceStatus {
    /// Not signalled yet.
    Active,
    /// Signalled without error.
    Signalled,
    /// Signalled with this (negative) error.
    Error(i32),
}

impl FenceStatus {
    fn from_raw(status: i32) -> Self {
        match status {
            0 => Self::Active,
            1 => Self::Signalled,
            error => Self::Error(error),
        }
    }
}

/// One fence of a sync_file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FenceInfo {
    /// The timeline (fence context) name the driver gives.
    pub timeline: String,
    /// The driver that owns the fence.
    pub driver: String,
    pub status: FenceStatus,
    /// When the fence signalled, in CLOCK_MONOTONIC nanoseconds; `None`
    /// while it has not.
    pub signalled_at_ns: Option<u64>,
}

/// What `SYNC_IOC_FILE_INFO` reports about a sync_file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncFileInfo {
    /// The state of the whole sync_file: signalled once every fence is.
    pub status: FenceStatus,
    pub fences: Vec<FenceInfo>,
}

impl SyncFileInfo {
    /// When the sync_file signalled: the latest signal time of its fences,
    /// once every one has signalled. `None` while one is pending, and for a
    /// sync_file that lists no fence at all (nothing to date it by).
    pub fn signalled_at_ns(&self) -> Option<u64> {
        let mut latest = None;
        for fence in &self.fences {
            let at = fence.signalled_at_ns?;
            latest = Some(latest.map_or(at, |so_far: u64| so_far.max(at)));
        }
        latest
    }
}

/// An owned sync_file fd.
#[derive(Debug)]
pub struct SyncFile {
    fd: OwnedFd,
}

impl SyncFile {
    /// Wraps an fd the caller knows to be a sync_file, such as the one
    /// `vkGetFenceFdKHR` returns for a SYNC_FD export.
    pub fn from_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Gives the fd up, for an API that takes ownership of it (a SYNC_FD
    /// semaphore import).
    pub fn into_fd(self) -> OwnedFd {
        self.fd
    }

    /// Sleeps until the fence signals: `poll(POLLIN)` with an infinite
    /// timeout, restarted only when a signal interrupts it.
    pub fn wait(&self) -> Result<(), UapiError> {
        poll_fd(self.fd.as_fd(), PollFlags::IN, PollMode::Wait)
            .map(|_| ())
            .map_err(Self::poll_error)
    }

    /// One-shot readiness probe: one `poll(POLLIN)` with a zero timeout,
    /// never repeated. `true` if the fence has signalled at this instant.
    pub fn probe(&self) -> Result<bool, UapiError> {
        poll_fd(self.fd.as_fd(), PollFlags::IN, PollMode::Probe).map_err(Self::poll_error)
    }

    fn poll_error(failure: PollFailure) -> UapiError {
        match failure {
            PollFailure::Call(error) => UapiError::SyncFileWait(error),
            PollFailure::Broken(revents) => UapiError::SyncFileBroken(revents),
        }
    }

    /// The fence state and each fence's signal time (`SYNC_IOC_FILE_INFO`,
    /// asked twice: once for the fence count, once for the fences).
    pub fn info(&self) -> Result<SyncFileInfo, UapiError> {
        let mut count = RawSyncFileInfo::ZERO;
        // SAFETY: `num_fences` is zero, so the kernel only fills `count`.
        unsafe { file_info(self.fd.as_fd(), &mut count) }.map_err(UapiError::SyncFileInfo)?;
        let mut fences = vec![RawFenceInfo::ZERO; count.num_fences as usize];
        let mut info = RawSyncFileInfo {
            num_fences: count.num_fences,
            sync_fence_info: fences.as_mut_ptr() as u64,
            ..RawSyncFileInfo::ZERO
        };
        // SAFETY: `sync_fence_info` points at `fences`, which holds
        // `num_fences` writable entries and outlives the call. A sync_file's
        // fence never changes, so the count the kernel finds is the one it
        // gave above.
        unsafe { file_info(self.fd.as_fd(), &mut info) }.map_err(UapiError::SyncFileInfo)?;
        // The kernel reports how many it wrote; never read beyond them.
        fences.truncate(info.num_fences as usize);
        Ok(SyncFileInfo {
            status: FenceStatus::from_raw(info.status),
            fences: fences
                .iter()
                .map(|fence| FenceInfo {
                    timeline: c_name(&fence.obj_name),
                    driver: c_name(&fence.driver_name),
                    status: FenceStatus::from_raw(fence.status),
                    signalled_at_ns: (fence.status == 1).then_some(fence.timestamp_ns),
                })
                .collect(),
        })
    }
}

/// One `SYNC_IOC_FILE_INFO` call on `fd`.
///
/// # Safety
///
/// If `info.num_fences` is non-zero, `info.sync_fence_info` must be the
/// address of that many writable `RawFenceInfo` entries, valid for the call.
unsafe fn file_info(fd: BorrowedFd<'_>, info: &mut RawSyncFileInfo) -> Result<(), Errno> {
    // SAFETY: SYNC_IOC_FILE_INFO reads and writes a `struct sync_file_info`,
    // whose layout `RawSyncFileInfo` has (size asserted); the borrow lasts for
    // the call only.
    let request = unsafe { Updater::<SYNC_IOC_FILE_INFO, RawSyncFileInfo>::new(info) };
    // SAFETY: the request is well formed (above); the array the kernel may
    // also write is the caller's guarantee (this function's contract).
    unsafe { rustix::ioctl::ioctl(fd, request) }
}

/// The NUL-terminated name in a fixed `char[32]` field.
fn c_name(raw: &[u8; 32]) -> String {
    let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
    String::from_utf8_lossy(&raw[..end]).into_owned()
}

impl AsFd for SyncFile {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::header::Header;
    use crate::monotonic_ns;

    #[test]
    fn layouts_and_request_number_match_the_header() {
        let Some(header) = Header::read("/usr/include/linux/sync_file.h") else {
            return;
        };
        let file = header.layout("sync_file_info").unwrap();
        assert_eq!(file.size, std::mem::size_of::<RawSyncFileInfo>());
        assert_eq!(
            file.offset("status"),
            Some(std::mem::offset_of!(RawSyncFileInfo, status))
        );
        assert_eq!(
            file.offset("num_fences"),
            Some(std::mem::offset_of!(RawSyncFileInfo, num_fences))
        );
        assert_eq!(
            file.offset("sync_fence_info"),
            Some(std::mem::offset_of!(RawSyncFileInfo, sync_fence_info))
        );
        let fence = header.layout("sync_fence_info").unwrap();
        assert_eq!(fence.size, std::mem::size_of::<RawFenceInfo>());
        assert_eq!(
            fence.offset("driver_name"),
            Some(std::mem::offset_of!(RawFenceInfo, driver_name))
        );
        assert_eq!(
            fence.offset("status"),
            Some(std::mem::offset_of!(RawFenceInfo, status))
        );
        assert_eq!(
            fence.offset("timestamp_ns"),
            Some(std::mem::offset_of!(RawFenceInfo, timestamp_ns))
        );
        assert_eq!(
            header.ioctl("SYNC_IOC_FILE_INFO").unwrap(),
            SYNC_IOC_FILE_INFO
        );
    }

    #[test]
    fn names_stop_at_the_first_nul() {
        let mut raw = [0u8; 32];
        raw[..4].copy_from_slice(b"i915");
        assert_eq!(c_name(&raw), "i915");
        assert_eq!(c_name(&[b'x'; 32]), "x".repeat(32));
    }

    #[test]
    fn the_signal_time_needs_every_fence() {
        let fence = |at| FenceInfo {
            timeline: String::new(),
            driver: String::new(),
            status: FenceStatus::Signalled,
            signalled_at_ns: at,
        };
        let empty = SyncFileInfo {
            status: FenceStatus::Signalled,
            fences: Vec::new(),
        };
        assert_eq!(empty.signalled_at_ns(), None);
        let both = SyncFileInfo {
            status: FenceStatus::Signalled,
            fences: vec![fence(Some(5)), fence(Some(9))],
        };
        assert_eq!(both.signalled_at_ns(), Some(9));
        let pending = SyncFileInfo {
            status: FenceStatus::Active,
            fences: vec![fence(Some(5)), fence(None)],
        };
        assert_eq!(pending.signalled_at_ns(), None);
    }

    /// An idle udmabuf exports a signalled sync_file: the probe, the info
    /// and the clock agree on it. Needs /dev/udmabuf.
    #[test]
    fn an_idle_buffer_exports_a_signalled_fence() {
        use crate::{CpuAccess, SealedMemfd, UdmabufDevice, UDMABUF_DEVICE};
        let device = match UdmabufDevice::open(std::path::Path::new(UDMABUF_DEVICE)) {
            Ok(device) => device,
            Err(error) => {
                eprintln!("skipped: {error}");
                return;
            }
        };
        let memfd = SealedMemfd::create(c"sync-file-test", crate::page_size()).unwrap();
        let dma_buf = device.create(&memfd).unwrap();
        let sync_file = dma_buf.export_sync_file(CpuAccess::Write).unwrap();
        assert!(sync_file.probe().unwrap());
        let info = sync_file.info().unwrap();
        assert_eq!(info.status, FenceStatus::Signalled);
        assert!(!info.fences.is_empty());
        let signalled = info.signalled_at_ns().unwrap();
        assert!(signalled <= monotonic_ns());
    }
}
