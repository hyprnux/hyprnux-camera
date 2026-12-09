//! Kernel calls of the Hyprnux camera stack: sealed memfds and their
//! mappings, udmabuf, dma-buf CPU-access brackets and implicit fences (with
//! their poll), sync_file waits and fence info, the CPU cache maintenance a
//! producer or reader needs around a non-snooping device, thread pinning for
//! the benches, and the capture path's calls: the media controller
//! ([`media`]), V4L2 capture nodes ([`video`]) and sub-devices ([`subdev`]),
//! character devices opened by number, the graph lock and the event set;
//! and the settings folders watched by inotify ([`FolderWatch`]).
//!
//! This is the crate where `unsafe` lives: each ioctl layout is written by hand
//! from the kernel UAPI headers (`linux/udmabuf.h`, `linux/dma-buf.h`,
//! `linux/sync_file.h`), checked by a compile-time size assertion and by unit
//! tests that read the installed header and compare its request numbers and
//! struct layouts with ours, and every `unsafe` block states why it holds. The types it returns are safe to
//! use: a [`SealedMemfd`] cannot exist without its seals, a [`DmaBuf`] closes
//! its fd when dropped, a [`MappedMemfd`] is the one mapping Rust code touches
//! and unmaps itself.
//!
//! The stack runs on x86-64 Linux only: the cache maintenance is x86's.

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
compile_error!("hyprnux-camera-stack-uapi builds for x86-64 Linux only");

mod affinity;
mod clock;
mod cpu_cache;
mod devnode;
mod dma_buf;
mod error;
mod event;
mod folders;
#[cfg(test)]
mod header;
mod ioctl;
mod lock;
pub mod media;
mod memfd;
mod poll;
pub mod subdev;
mod sync_file;
mod udmabuf;
pub mod video;

pub use affinity::{keep_current_thread_off, pin_current_thread};
pub use clock::{boottime_ns, monotonic_ns, process_cpu_ns, thread_cpu_ns};
pub use cpu_cache::{
    cache_line_bytes, store_fence, store_non_temporal, write_back_instruction, WriteBack,
};
pub use devnode::{char_device_path, open_char_device};
pub use dma_buf::{CpuAccess, DmaBuf};
pub use error::UapiError;
pub use event::{EventSet, FrameClock, Interest, Ready, MAX_FRAME_PERIOD_NS};
pub use folders::FolderWatch;
pub use lock::{GraphLock, LockOutcome};
pub use memfd::{DeviceMapping, MappedMemfd, SealedMemfd, REQUIRED_SEALS};
pub use rustix::fs::SealFlags;
pub use rustix::io::Errno;
pub use sync_file::{FenceInfo, FenceStatus, SyncFile, SyncFileInfo};
pub use udmabuf::{UdmabufDevice, UDMABUF_DEVICE};

/// The system page size in bytes, the unit udmabuf sizes and offsets are
/// counted in.
pub fn page_size() -> u64 {
    // usize to u64 never truncates on the 64-bit targets the stack builds for,
    // and a page size is at most a few MiB on any target.
    rustix::param::page_size() as u64
}

/// `size` rounded up to the next multiple of [`page_size`].
pub fn round_up_to_page(size: u64) -> u64 {
    let page = page_size();
    size.div_ceil(page) * page
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounding_to_pages_keeps_exact_multiples() {
        let page = page_size();
        assert_eq!(round_up_to_page(page * 3), page * 3);
        assert_eq!(round_up_to_page(page * 3 + 1), page * 4);
        assert_eq!(round_up_to_page(1), page);
    }
}
