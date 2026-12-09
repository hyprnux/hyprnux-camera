//! A dma-buf fd: its size, the CPU-access bracket and its implicit fences.
//!
//! The implicit-fence calls are the S4 contract of the design: a reader
//! attaches its completion as a read fence (`import_sync_file(Read)`), the
//! writer takes the buffer's fences as a sync_file
//! (`export_sync_file(Write)`) and waits on it on the GPU, and attaches its
//! own completion as a write fence. `poll()` on the dma-buf waits on the same
//! fences: POLLIN for the writers, POLLOUT for every user. [`DmaBuf::wait`]
//! sleeps on it with no timeout; [`DmaBuf::probe`] is the one-shot readiness
//! probe (a zero timeout, one call) a bench uses to record that a fence is
//! still pending.
//!
//! Layouts and request numbers from `linux/dma-buf.h`:
//! - `struct dma_buf_sync { __u64 flags; }`,
//!   `DMA_BUF_IOCTL_SYNC = _IOW('b', 0, struct dma_buf_sync)`;
//! - `struct dma_buf_export_sync_file { __u32 flags; __s32 fd; }`,
//!   `DMA_BUF_IOCTL_EXPORT_SYNC_FILE = _IOWR('b', 2, ...)`;
//! - `struct dma_buf_import_sync_file { __u32 flags; __s32 fd; }`,
//!   `DMA_BUF_IOCTL_IMPORT_SYNC_FILE = _IOW('b', 3, ...)`.

use std::fs::File;
use std::io::Read;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::event::PollFlags;
use rustix::fs::SeekFrom;
use rustix::ioctl::{opcode, Opcode, Setter, Updater};
use rustix::mm::{MapFlags, ProtFlags};

use crate::poll::{poll_fd, PollFailure, PollMode};
use crate::{SyncFile, UapiError};

/// The most of an fdinfo file read: a dma-buf's holds a few short lines.
const FDINFO_BYTES: u64 = 4096;

/// `DMA_BUF_SYNC_READ`.
const SYNC_READ: u32 = 1 << 0;
/// `DMA_BUF_SYNC_WRITE` (the header writes it `2 << 0`).
const SYNC_WRITE: u32 = 2;
/// `DMA_BUF_SYNC_START`.
const SYNC_START: u64 = 0 << 2;
/// `DMA_BUF_SYNC_END`.
const SYNC_END: u64 = 1 << 2;

/// `struct dma_buf_sync`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufSync {
    flags: u64,
}

/// `struct dma_buf_export_sync_file`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufExportSyncFile {
    flags: u32,
    fd: i32,
}

/// `struct dma_buf_import_sync_file`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct DmaBufImportSyncFile {
    flags: u32,
    fd: i32,
}

const _: () = assert!(std::mem::size_of::<DmaBufSync>() == 8);
const _: () = assert!(std::mem::size_of::<DmaBufExportSyncFile>() == 8);
const _: () = assert!(std::mem::size_of::<DmaBufImportSyncFile>() == 8);

const DMA_BUF_BASE: u8 = b'b';
/// `DMA_BUF_IOCTL_SYNC`.
const DMA_BUF_IOCTL_SYNC: Opcode = opcode::write::<DmaBufSync>(DMA_BUF_BASE, 0);
/// `DMA_BUF_IOCTL_EXPORT_SYNC_FILE`.
const DMA_BUF_IOCTL_EXPORT_SYNC_FILE: Opcode =
    opcode::read_write::<DmaBufExportSyncFile>(DMA_BUF_BASE, 2);
/// `DMA_BUF_IOCTL_IMPORT_SYNC_FILE`.
const DMA_BUF_IOCTL_IMPORT_SYNC_FILE: Opcode =
    opcode::write::<DmaBufImportSyncFile>(DMA_BUF_BASE, 3);

/// The direction of a CPU access or of an implicit fence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CpuAccess {
    Read,
    Write,
    ReadWrite,
}

impl CpuAccess {
    /// The `DMA_BUF_SYNC_READ`/`WRITE` bits.
    fn flags(self) -> u32 {
        match self {
            Self::Read => SYNC_READ,
            Self::Write => SYNC_WRITE,
            Self::ReadWrite => SYNC_READ | SYNC_WRITE,
        }
    }

    /// The poll event that waits for the fences an access must wait for:
    /// POLLIN (the writers) for a read, POLLOUT (every user) otherwise.
    fn poll_event(self) -> PollFlags {
        match self {
            Self::Read => PollFlags::IN,
            Self::Write | Self::ReadWrite => PollFlags::OUT,
        }
    }
}

/// An owned dma-buf fd.
#[derive(Debug)]
pub struct DmaBuf {
    fd: OwnedFd,
}

impl DmaBuf {
    /// Wraps an fd the caller knows to be a dma-buf.
    pub(crate) fn from_fd(fd: OwnedFd) -> Self {
        Self { fd }
    }

    /// Takes a dma-buf another process sent, refusing any fd whose exporter
    /// is not udmabuf (the `exp_name` line of its fdinfo; an fd that is no
    /// dma-buf has none). Whether it covers the pages of a given memfd is
    /// the caller's check ([`Self::read_u64`] against a stamp).
    pub fn adopt_udmabuf(fd: OwnedFd) -> Result<Self, UapiError> {
        let path = format!("/proc/self/fdinfo/{}", fd.as_raw_fd());
        let mut info = String::new();
        File::open(path)
            .and_then(|file| file.take(FDINFO_BYTES).read_to_string(&mut info))
            .map_err(UapiError::FdInfo)?;
        let exporter = info
            .lines()
            .find_map(|line| line.strip_prefix("exp_name:"))
            .map(str::trim);
        match exporter {
            Some("udmabuf") => Ok(Self { fd }),
            other => Err(UapiError::NotAUdmabuf(
                other.unwrap_or("none").chars().take(32).collect(),
            )),
        }
    }

    /// The buffer size in bytes, as `lseek(fd, 0, SEEK_END)` reports it.
    pub fn size(&self) -> Result<u64, UapiError> {
        rustix::fs::seek(&self.fd, SeekFrom::End(0)).map_err(UapiError::DmaBufSize)
    }

    /// The 64-bit word at byte `offset` (a multiple of 8 inside the
    /// buffer), read through a read-only shared mapping of the one page that
    /// holds it, unmapped before returning. For a check, never a frame path.
    pub fn read_u64(&self, offset: u64) -> Result<u64, UapiError> {
        let size = self.size()?;
        let page = crate::page_size();
        if !offset.is_multiple_of(8) || offset.checked_add(8).is_none_or(|end| end > size) {
            return Err(UapiError::DmaBufOffset { offset, size });
        }
        let base = offset - offset % page;
        let len = usize::try_from(page).map_err(|_| UapiError::MappingTooLarge(page))?;
        // The word's place in its page, below the page size (a usize above).
        let within = (offset - base) as usize;
        // SAFETY: a null hint lets the kernel pick a fresh range, so nothing
        // of this process is replaced. `[base, base + page)` lies inside the
        // buffer: the word does (checked above), and a dma-buf size reported
        // by lseek is a page multiple. The mapping is read-only and unmapped
        // below, before anything else can use it.
        let ptr = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ,
                MapFlags::SHARED,
                &self.fd,
                base,
            )
        }
        .map_err(UapiError::DmaBufMap)?;
        // SAFETY: `ptr + within` is inside the live mapping and 8-byte
        // aligned (the mapping is page-aligned, `within` a multiple of 8);
        // the word is only read, atomically, so a writer elsewhere (another
        // mapping, another process, a device) cannot make the read undefined.
        let word = unsafe { AtomicU64::from_ptr(ptr.cast::<u8>().add(within).cast()) }
            .load(Ordering::Relaxed);
        // SAFETY: the range was mapped above with this length and is unmapped
        // once; munmap of it can only fail on bad arguments, which it is not.
        let _ = unsafe { rustix::mm::munmap(ptr, len) };
        Ok(word)
    }

    /// Runs `access_fn` inside a `DMA_BUF_IOCTL_SYNC` START/END bracket for
    /// `access`. The bracket tells the exporter that the CPU is accessing the
    /// buffer; what it does with the caches is the exporter's. A udmabuf does
    /// no cache maintenance on x86, so a CPU producer or reader of a buffer a
    /// non-snooping device uses also follows the `cpu_cache` contract inside
    /// the bracket ([`crate::MappedMemfd::write_back`]).
    pub fn with_cpu_access<R>(
        &self,
        access: CpuAccess,
        access_fn: impl FnOnce() -> R,
    ) -> Result<R, UapiError> {
        self.sync(SYNC_START | u64::from(access.flags()))?;
        let result = access_fn();
        self.sync(SYNC_END | u64::from(access.flags()))?;
        Ok(result)
    }

    /// Maps the whole dma-buf shared and read-only, for a CPU reader that
    /// brackets its reads with [`Self::with_cpu_access`]
    /// ([`CpuAccess::Read`]). Drop the mapping before the exporter frees the
    /// buffer.
    pub fn map_read_only(&self) -> Result<crate::video::BufferMapping, UapiError> {
        let size = self.size()?;
        let len = usize::try_from(size).map_err(|_| UapiError::MappingTooLarge(size))?;
        // SAFETY: a null hint lets the kernel pick a fresh range, so no Rust
        // allocation is replaced. The range is mapped PROT_READ: nothing in
        // this process can write it. The mapping holds its own reference to
        // the dma-buf, so its pages stay valid while it lives.
        let ptr = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                len,
                rustix::mm::ProtFlags::READ,
                rustix::mm::MapFlags::SHARED,
                &self.fd,
                0,
            )
        }
        .map_err(UapiError::Map)?;
        let ptr = std::ptr::NonNull::new(ptr.cast::<u8>()).ok_or(UapiError::MapReturnedNull)?;
        Ok(crate::video::BufferMapping::from_mapped(ptr, len))
    }

    fn sync(&self, flags: u64) -> Result<(), UapiError> {
        // SAFETY: DMA_BUF_IOCTL_SYNC takes a pointer to a `struct dma_buf_sync`
        // the kernel only reads; `DmaBufSync` has its layout (size asserted).
        let request =
            unsafe { Setter::<DMA_BUF_IOCTL_SYNC, DmaBufSync>::new(DmaBufSync { flags }) };
        // SAFETY: the request is well formed (above) and `self.fd` is a dma-buf.
        unsafe { rustix::ioctl::ioctl(&self.fd, request) }.map_err(UapiError::DmaBufSync)
    }

    /// A sync_file holding the buffer's implicit fences for `access`: for
    /// [`CpuAccess::Read`] it signals when the writers are done, otherwise
    /// when every user is done.
    pub fn export_sync_file(&self, access: CpuAccess) -> Result<SyncFile, UapiError> {
        let mut argument = DmaBufExportSyncFile {
            flags: access.flags(),
            fd: -1,
        };
        // SAFETY: EXPORT_SYNC_FILE reads `flags` and writes `fd` in a
        // `struct dma_buf_export_sync_file`, whose layout `argument` has; the
        // borrow lasts for the call only.
        let request = unsafe {
            Updater::<DMA_BUF_IOCTL_EXPORT_SYNC_FILE, DmaBufExportSyncFile>::new(&mut argument)
        };
        // SAFETY: the request is well formed (above) and `self.fd` is a dma-buf.
        unsafe { rustix::ioctl::ioctl(&self.fd, request) }.map_err(UapiError::ExportSyncFile)?;
        if argument.fd < 0 {
            return Err(UapiError::ExportReturnedNoFd(argument.fd));
        }
        // SAFETY: on success the kernel stored a new sync_file fd, owned by the
        // caller, in `argument.fd` (checked non-negative above).
        let fd = unsafe { OwnedFd::from_raw_fd(argument.fd) };
        Ok(SyncFile::from_fd(fd))
    }

    /// Adds `sync_file` to the buffer's implicit fences: as a read fence for
    /// [`CpuAccess::Read`], otherwise as a write fence. The kernel takes its
    /// own reference; `sync_file` stays the caller's.
    pub fn import_sync_file(
        &self,
        access: CpuAccess,
        sync_file: &SyncFile,
    ) -> Result<(), UapiError> {
        let argument = DmaBufImportSyncFile {
            flags: access.flags(),
            fd: sync_file.as_fd().as_raw_fd(),
        };
        // SAFETY: IMPORT_SYNC_FILE takes a pointer to a
        // `struct dma_buf_import_sync_file` the kernel only reads, laid out as
        // `DmaBufImportSyncFile`; the fd in it stays open for the call.
        let request = unsafe {
            Setter::<DMA_BUF_IOCTL_IMPORT_SYNC_FILE, DmaBufImportSyncFile>::new(argument)
        };
        // SAFETY: the request is well formed (above) and `self.fd` is a dma-buf.
        unsafe { rustix::ioctl::ioctl(&self.fd, request) }.map_err(UapiError::ImportSyncFile)
    }

    /// Sleeps until `access` may start: `poll()` with no timeout on POLLIN
    /// (the writers are done) for [`CpuAccess::Read`], on POLLOUT (every user
    /// is done) otherwise. Restarted only when a signal interrupts it.
    pub fn wait(&self, access: CpuAccess) -> Result<(), UapiError> {
        poll_fd(self.fd.as_fd(), access.poll_event(), PollMode::Wait)
            .map(|_| ())
            .map_err(Self::poll_error)
    }

    /// One-shot readiness probe: one `poll()` with a zero timeout on the
    /// event [`DmaBuf::wait`] would sleep on, never repeated. `true` if
    /// `access` could start at this instant.
    pub fn probe(&self, access: CpuAccess) -> Result<bool, UapiError> {
        poll_fd(self.fd.as_fd(), access.poll_event(), PollMode::Probe).map_err(Self::poll_error)
    }

    fn poll_error(failure: PollFailure) -> UapiError {
        match failure {
            PollFailure::Call(error) => UapiError::DmaBufPoll(error),
            PollFailure::Broken(revents) => UapiError::DmaBufPollBroken(revents),
        }
    }
}

impl AsFd for DmaBuf {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;
    use crate::{SealedMemfd, UdmabufDevice, UDMABUF_DEVICE};

    #[test]
    fn request_numbers_match_the_header_macros() {
        // _IOW = 1 << 30, _IOWR = 3 << 30; size 8 << 16; 'b' = 0x62 << 8.
        assert_eq!(DMA_BUF_IOCTL_SYNC, 0x4008_6200);
        assert_eq!(DMA_BUF_IOCTL_EXPORT_SYNC_FILE, 0xC008_6202);
        assert_eq!(DMA_BUF_IOCTL_IMPORT_SYNC_FILE, 0x4008_6203);
    }

    #[test]
    fn layouts_match_the_header() {
        assert_eq!(std::mem::offset_of!(DmaBufExportSyncFile, fd), 4);
        assert_eq!(std::mem::offset_of!(DmaBufImportSyncFile, fd), 4);
        assert_eq!(SYNC_START | u64::from(CpuAccess::Write.flags()), 2);
        assert_eq!(SYNC_END | u64::from(CpuAccess::ReadWrite.flags()), 7);
    }

    /// Reads the installed `linux/dma-buf.h` and compares its request numbers,
    /// struct layouts and flag values with the hand-written ones above.
    #[test]
    fn the_installed_header_agrees() {
        let Some(header) = crate::header::Header::read("/usr/include/linux/dma-buf.h") else {
            return;
        };
        assert_eq!(
            header.ioctl("DMA_BUF_IOCTL_SYNC").unwrap(),
            DMA_BUF_IOCTL_SYNC
        );
        assert_eq!(
            header.ioctl("DMA_BUF_IOCTL_EXPORT_SYNC_FILE").unwrap(),
            DMA_BUF_IOCTL_EXPORT_SYNC_FILE
        );
        assert_eq!(
            header.ioctl("DMA_BUF_IOCTL_IMPORT_SYNC_FILE").unwrap(),
            DMA_BUF_IOCTL_IMPORT_SYNC_FILE
        );
        for (name, size, fd_offset) in [
            (
                "dma_buf_export_sync_file",
                std::mem::size_of::<DmaBufExportSyncFile>(),
                std::mem::offset_of!(DmaBufExportSyncFile, fd),
            ),
            (
                "dma_buf_import_sync_file",
                std::mem::size_of::<DmaBufImportSyncFile>(),
                std::mem::offset_of!(DmaBufImportSyncFile, fd),
            ),
        ] {
            let layout = header.layout(name).unwrap();
            assert_eq!(layout.size, size, "{name}");
            assert_eq!(layout.offset("flags"), Some(0), "{name}");
            assert_eq!(layout.offset("fd"), Some(fd_offset), "{name}");
        }
        let sync = header.layout("dma_buf_sync").unwrap();
        assert_eq!(sync.size, std::mem::size_of::<DmaBufSync>());
        assert_eq!(
            header.constant("DMA_BUF_SYNC_READ").unwrap(),
            u64::from(SYNC_READ)
        );
        assert_eq!(
            header.constant("DMA_BUF_SYNC_WRITE").unwrap(),
            u64::from(SYNC_WRITE)
        );
        assert_eq!(header.constant("DMA_BUF_SYNC_START").unwrap(), SYNC_START);
        assert_eq!(header.constant("DMA_BUF_SYNC_END").unwrap(), SYNC_END);
    }

    fn test_buffer() -> Option<(SealedMemfd, DmaBuf)> {
        let device = match UdmabufDevice::open(Path::new(UDMABUF_DEVICE)) {
            Ok(device) => device,
            Err(error) => {
                eprintln!("skipped: {error}");
                return None;
            }
        };
        let memfd = SealedMemfd::create(c"uapi-test", crate::page_size() * 2).unwrap();
        let dma_buf = device.create(&memfd).unwrap();
        Some((memfd, dma_buf))
    }

    /// Needs /dev/udmabuf; says so and stops when it is absent.
    #[test]
    fn cpu_writes_in_a_bracket_reach_the_memfd() {
        let Some((memfd, dma_buf)) = test_buffer() else {
            return;
        };
        let mut mapping = memfd.into_mapped().unwrap();
        dma_buf
            .with_cpu_access(CpuAccess::Write, || mapping.as_mut_slice()[7] = 0x5A)
            .unwrap();
        let word = dma_buf
            .with_cpu_access(CpuAccess::Read, || mapping.load_u64(0))
            .unwrap();
        assert_eq!(word.map(|word| word.to_le_bytes()[7]), Some(0x5A));
    }

    /// A received udmabuf is taken, anything else refused; its pages read
    /// back what the memfd mapping wrote. Needs /dev/udmabuf.
    #[test]
    fn a_received_udmabuf_is_recognised_and_read_back() {
        let Some((memfd, dma_buf)) = test_buffer() else {
            return;
        };
        let received = dma_buf.as_fd().try_clone_to_owned().unwrap();
        let adopted = DmaBuf::adopt_udmabuf(received).unwrap();
        let not_dma_buf = memfd.as_fd().try_clone_to_owned().unwrap();
        assert!(matches!(
            DmaBuf::adopt_udmabuf(not_dma_buf),
            Err(UapiError::NotAUdmabuf(exporter)) if exporter == "none"
        ));
        let mapping = memfd.into_mapped().unwrap();
        let last = mapping.len() - 8;
        assert!(mapping.store_u64(last, 0x0123_4567_89AB_CDEF));
        assert_eq!(
            adopted.read_u64(last as u64).unwrap(),
            0x0123_4567_89AB_CDEF
        );
        assert!(matches!(
            adopted.read_u64(last as u64 + 8),
            Err(UapiError::DmaBufOffset { .. })
        ));
        assert!(matches!(
            adopted.read_u64(4),
            Err(UapiError::DmaBufOffset { .. })
        ));
    }

    /// An idle buffer exports an already signalled sync_file, which can be
    /// imported back as a write fence. Needs /dev/udmabuf.
    #[test]
    fn implicit_fences_round_trip() {
        let Some((_memfd, dma_buf)) = test_buffer() else {
            return;
        };
        let sync_file = dma_buf.export_sync_file(CpuAccess::Write).unwrap();
        sync_file.wait().unwrap();
        dma_buf
            .import_sync_file(CpuAccess::Write, &sync_file)
            .unwrap();
        dma_buf
            .export_sync_file(CpuAccess::Read)
            .unwrap()
            .wait()
            .unwrap();
    }

    /// An idle buffer is ready for both directions, by probe and by wait.
    /// Needs /dev/udmabuf.
    #[test]
    fn an_idle_buffer_polls_ready() {
        let Some((_memfd, dma_buf)) = test_buffer() else {
            return;
        };
        for access in [CpuAccess::Read, CpuAccess::Write] {
            assert!(dma_buf.probe(access).unwrap());
            dma_buf.wait(access).unwrap();
        }
    }
}
