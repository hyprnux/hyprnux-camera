//! Sealed memfds, the memory behind every udmabuf of the stack, and their CPU
//! mappings.
//!
//! A udmabuf pins the memfd's pages. If the file could shrink, the device would
//! keep pages the file no longer has and every mapping of the tail would fault
//! with SIGBUS; if it could grow, its size would no longer match the buffer
//! layout. A [`SealedMemfd`] therefore carries [`REQUIRED_SEALS`] from its
//! creation on, and checks them back with `F_GET_SEALS`.
//!
//! Two kinds of mapping exist, so that Rust code never holds two views of the
//! same bytes:
//! - [`MappedMemfd`], made once per memfd ([`SealedMemfd::into_mapped`]
//!   consumes the memfd): the one mapping Rust code reads and writes. Writes
//!   go through `&mut self`; reads through `&self` are atomic word loads, so a
//!   reader on another thread, or a device writing the same pages, never
//!   meets a Rust reference that assumes the bytes do not change.
//! - [`DeviceMapping`] ([`SealedMemfd::map_for_device`]): an address range for
//!   a device import (a Vulkan host-pointer import), which Rust code never
//!   dereferences.
//! - A read-only [`crate::video::BufferMapping`]
//!   ([`SealedMemfd::map_read_only`]): read only by atomic word loads, as
//!   the mapping of a buffer a device writes.

use std::ffi::{c_void, CStr};
use std::ops::{Range, RangeInclusive};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::fs::{FileType, MemfdFlags, SealFlags};
use rustix::mm::{MapFlags, ProtFlags};

use crate::cpu_cache::{store_non_temporal, write_back_range, WriteBack};
use crate::UapiError;

/// The seals every stack memfd carries: no shrink, no grow, no further seal.
/// No write seal: the CPU writes frames through its mapping.
pub const REQUIRED_SEALS: SealFlags = SealFlags::SHRINK
    .union(SealFlags::GROW)
    .union(SealFlags::SEAL);

/// A memfd of a fixed, page-multiple size, sealed with [`REQUIRED_SEALS`].
#[derive(Debug)]
pub struct SealedMemfd {
    fd: OwnedFd,
    size: u64,
}

impl SealedMemfd {
    /// Creates a close-on-exec memfd of `size` bytes and seals it.
    ///
    /// `size` must be a non-zero multiple of the page size, as udmabuf needs.
    pub fn create(name: &CStr, size: u64) -> Result<Self, UapiError> {
        if size == 0 || !size.is_multiple_of(crate::page_size()) {
            return Err(UapiError::MemfdSize(size));
        }
        let fd = rustix::fs::memfd_create(name, MemfdFlags::CLOEXEC | MemfdFlags::ALLOW_SEALING)
            .map_err(UapiError::MemfdCreate)?;
        rustix::fs::ftruncate(&fd, size)
            .map_err(|source| UapiError::MemfdResize { size, source })?;
        rustix::fs::fcntl_add_seals(&fd, REQUIRED_SEALS).map_err(UapiError::Seal)?;
        let memfd = Self { fd, size };
        let found = memfd.seals()?;
        if !found.contains(REQUIRED_SEALS) {
            return Err(UapiError::SealsMissing {
                found: found.bits(),
                missing: REQUIRED_SEALS.difference(found).bits(),
            });
        }
        Ok(memfd)
    }

    /// Takes a memfd another process sent, after checking it whole: a
    /// regular file whose size is a page multiple inside `sizes`, carrying
    /// [`REQUIRED_SEALS`] (only a memfd made with `MFD_ALLOW_SEALING` can
    /// carry the SHRINK seal). Anything else is refused and `fd` is closed.
    pub fn adopt(fd: OwnedFd, sizes: RangeInclusive<u64>) -> Result<Self, UapiError> {
        let stat = rustix::fs::fstat(&fd).map_err(UapiError::Stat)?;
        if FileType::from_raw_mode(stat.st_mode) != FileType::RegularFile {
            return Err(UapiError::NotAMemfd);
        }
        let size = u64::try_from(stat.st_size).map_err(|_| UapiError::NotAMemfd)?;
        if !sizes.contains(&size) || size == 0 || !size.is_multiple_of(crate::page_size()) {
            return Err(UapiError::ReceivedSize {
                size,
                min: *sizes.start(),
                max: *sizes.end(),
            });
        }
        let memfd = Self { fd, size };
        let found = memfd.seals()?;
        if !found.contains(REQUIRED_SEALS) {
            return Err(UapiError::SealsMissing {
                found: found.bits(),
                missing: REQUIRED_SEALS.difference(found).bits(),
            });
        }
        Ok(memfd)
    }

    /// The size in bytes, fixed by the seals.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The seals the kernel reports (`F_GET_SEALS`).
    pub fn seals(&self) -> Result<SealFlags, UapiError> {
        rustix::fs::fcntl_get_seals(&self.fd).map_err(UapiError::ReadSeals)
    }

    /// Maps the whole memfd shared, readable and writable, and keeps the
    /// memfd inside the mapping: there is one such mapping per memfd.
    pub fn into_mapped(self) -> Result<MappedMemfd, UapiError> {
        let (ptr, len) = map_shared(&self.fd, self.size)?;
        Ok(MappedMemfd {
            memfd: self,
            ptr,
            len,
        })
    }

    /// A second mapping of the same pages for a device import only: Rust
    /// code gets its address, never its bytes.
    pub fn map_for_device(&self) -> Result<DeviceMapping, UapiError> {
        let (ptr, len) = map_shared(&self.fd, self.size)?;
        Ok(DeviceMapping { ptr, len })
    }

    /// A shared, read-only mapping of the whole memfd, of the type a capture
    /// buffer's mapping has: a reader loads words from it atomically and a
    /// host-pointer import takes its address (lane L0c). The camera fake
    /// hands it out as the capture buffer's mapping, while the
    /// [`MappedMemfd`] of the same pages writes the frame.
    pub fn map_read_only(&self) -> Result<crate::video::BufferMapping, UapiError> {
        let len = usize::try_from(self.size).map_err(|_| UapiError::MappingTooLarge(self.size))?;
        // SAFETY: a null hint lets the kernel pick a fresh range, so no Rust
        // allocation is replaced. The range is mapped PROT_READ, so nothing in
        // this process writes through it, and the SHRINK seal keeps every page
        // of it in the file while the mapping lives (no SIGBUS).
        let ptr = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ,
                MapFlags::SHARED,
                &self.fd,
                0,
            )
        }
        .map_err(UapiError::Map)?;
        let ptr = NonNull::new(ptr.cast::<u8>()).ok_or(UapiError::MapReturnedNull)?;
        Ok(crate::video::BufferMapping::from_mapped(ptr, len))
    }
}

impl AsFd for SealedMemfd {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// Maps `size` bytes of `fd` shared, readable and writable.
fn map_shared(fd: &OwnedFd, size: u64) -> Result<(NonNull<u8>, usize), UapiError> {
    let len = usize::try_from(size).map_err(|_| UapiError::MappingTooLarge(size))?;
    // SAFETY: a null hint lets the kernel pick a fresh range, so no existing
    // Rust allocation is replaced. The length is the memfd size, non-zero,
    // and the SHRINK seal guarantees the file keeps every page of the range
    // for as long as the mapping lives, so no access through it can fault
    // with SIGBUS.
    let ptr = unsafe {
        rustix::mm::mmap(
            std::ptr::null_mut(),
            len,
            ProtFlags::READ | ProtFlags::WRITE,
            MapFlags::SHARED,
            fd,
            0,
        )
    }
    .map_err(UapiError::Map)?;
    let ptr = NonNull::new(ptr.cast::<u8>()).ok_or(UapiError::MapReturnedNull)?;
    Ok((ptr, len))
}

/// Unmaps a range `mmap` returned (here, or a capture buffer's mapping).
pub(crate) fn unmap(ptr: NonNull<u8>, len: usize) {
    // SAFETY: the range was returned by `mmap` with this length and its owner
    // unmaps it once, when it drops. munmap of a range we own can only fail
    // on bad arguments, and a destructor has no one to report to.
    let _ = unsafe { rustix::mm::munmap(ptr.as_ptr().cast(), len) };
}

/// The shared, read-write mapping of a whole [`SealedMemfd`], which it owns.
///
/// It is the only mapping of the memfd that Rust code reads or writes
/// ([`SealedMemfd::into_mapped`] consumed the memfd). Writes need `&mut self`,
/// so no read of this process overlaps them; reads through `&self` are atomic
/// loads, which stay defined while another thread reads too. A device that
/// imports a udmabuf over the same memfd sees the same pages; the CPU caches
/// are kept coherent with it by [`Self::write_back`] and
/// [`Self::store_non_temporal`] (see `cpu_cache`).
#[derive(Debug)]
pub struct MappedMemfd {
    memfd: SealedMemfd,
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is plain shared memory, valid on every thread; the
// pointer is owned (unmapped once, on drop) and never aliased by another
// `MappedMemfd`.
unsafe impl Send for MappedMemfd {}
// SAFETY: `&self` gives only atomic loads, atomic stores and cache
// write-backs, all defined when several threads use them at once; byte
// slices are given out through `&mut self` alone.
unsafe impl Sync for MappedMemfd {}

impl MappedMemfd {
    /// The memfd behind the mapping (for UDMABUF_CREATE, a device mapping or
    /// its seals).
    pub fn memfd(&self) -> &SealedMemfd {
        &self.memfd
    }

    /// The mapped length in bytes, the memfd's size.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: a sealed memfd is at least one page.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The mapped bytes, writable. Only this borrow can read or write them
    /// while it lives.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is the start of a live mapping of `len` writable
        // bytes that no truncation can shorten (SHRINK seal). This is the only
        // mapping Rust code accesses (the memfd was consumed to make it), and
        // `&mut self` excludes every other access through it for the borrow.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }

    /// The 64-bit word at byte `offset`, loaded atomically; `None` unless
    /// `offset` is a multiple of 8 inside the mapping.
    pub fn load_u64(&self, offset: usize) -> Option<u64> {
        self.word(offset).map(|word| word.load(Ordering::Relaxed))
    }

    /// Stores `value` atomically at byte `offset`; `false` unless `offset` is
    /// a multiple of 8 inside the mapping.
    pub fn store_u64(&self, offset: usize, value: u64) -> bool {
        self.word(offset)
            .map(|word| word.store(value, Ordering::Relaxed))
            .is_some()
    }

    /// The XOR of every 64-bit word of the mapping, so that a caller reads
    /// the whole buffer into the CPU caches and the reads are not elided.
    pub fn read_digest(&self) -> u64 {
        (0..self.len)
            .step_by(8)
            .filter_map(|offset| self.load_u64(offset))
            .fold(0, |digest, word| digest ^ word)
    }

    /// Writes back to memory, and evicts, every cache line overlapping
    /// `range` (clamped to the mapping). No fence: run
    /// [`crate::store_fence`] after the last write-back.
    pub fn write_back(&self, range: Range<usize>) -> WriteBack {
        let end = range.end.min(self.len);
        let start = range.start.min(end);
        // SAFETY: `[start, end)` is inside this live mapping (clamped above).
        unsafe { write_back_range(self.ptr.as_ptr().wrapping_add(start), end - start) }
    }

    /// Copies `src` to byte `offset` with stores that leave nothing in the
    /// CPU caches (see `cpu_cache`); `false` when it does not fit. No fence:
    /// run [`crate::store_fence`] after the last copy.
    pub fn store_non_temporal(&mut self, offset: usize, src: &[u8]) -> bool {
        let Some(end) = offset.checked_add(src.len()) else {
            return false;
        };
        match self.as_mut_slice().get_mut(offset..end) {
            Some(dst) => store_non_temporal(dst, src),
            None => false,
        }
    }

    fn word(&self, offset: usize) -> Option<&AtomicU64> {
        if !offset.is_multiple_of(8) || offset.checked_add(8)? > self.len {
            return None;
        }
        // SAFETY: the word is inside the live mapping (checked above) and
        // 8-byte aligned (the mapping is page-aligned and `offset` a multiple
        // of 8). Plain accesses to it happen only through `&mut self`, which
        // cannot overlap this `&self` borrow, so every access while the
        // returned reference lives is atomic.
        Some(unsafe { AtomicU64::from_ptr(self.ptr.as_ptr().wrapping_add(offset).cast()) })
    }
}

impl Drop for MappedMemfd {
    fn drop(&mut self) {
        unmap(self.ptr, self.len);
    }
}

/// A shared mapping of a [`SealedMemfd`] whose bytes Rust code never touches:
/// its address and length are handed to a device import.
#[derive(Debug)]
pub struct DeviceMapping {
    ptr: NonNull<u8>,
    len: usize,
}

impl DeviceMapping {
    /// The start of the range, for an import call.
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr.as_ptr().cast()
    }

    /// The length of the range in bytes.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: a sealed memfd is at least one page.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for DeviceMapping {
    fn drop(&mut self) {
        unmap(self.ptr, self.len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_memfd_is_born_sealed() {
        let memfd = SealedMemfd::create(c"uapi-test", crate::page_size() * 2).unwrap();
        let seals = memfd.seals().unwrap();
        assert!(seals.contains(REQUIRED_SEALS), "seals {seals:?}");
        assert!(!seals.contains(SealFlags::WRITE));
        // The seals hold: the file can neither shrink nor grow.
        assert!(rustix::fs::ftruncate(&memfd, crate::page_size()).is_err());
        assert!(rustix::fs::ftruncate(&memfd, crate::page_size() * 3).is_err());
    }

    #[test]
    fn sizes_off_the_page_grid_are_refused() {
        assert!(matches!(
            SealedMemfd::create(c"uapi-test", 0),
            Err(UapiError::MemfdSize(0))
        ));
        let odd = crate::page_size() + 1;
        assert!(matches!(
            SealedMemfd::create(c"uapi-test", odd),
            Err(UapiError::MemfdSize(size)) if size == odd
        ));
    }

    #[test]
    fn a_received_memfd_is_checked_whole() {
        let page = crate::page_size();
        let fd = |memfd: &SealedMemfd| memfd.as_fd().try_clone_to_owned().unwrap();
        let memfd = SealedMemfd::create(c"uapi-test", page * 2).unwrap();
        assert_eq!(
            SealedMemfd::adopt(fd(&memfd), page..=page * 2)
                .unwrap()
                .size(),
            page * 2
        );
        assert!(matches!(
            SealedMemfd::adopt(fd(&memfd), page * 3..=page * 4),
            Err(UapiError::ReceivedSize { .. })
        ));
        // Unsealed (no MFD_ALLOW_SEALING: only SEAL is set).
        let plain = rustix::fs::memfd_create(c"uapi-test", MemfdFlags::CLOEXEC).unwrap();
        rustix::fs::ftruncate(&plain, page).unwrap();
        assert!(matches!(
            SealedMemfd::adopt(plain, 1..=page),
            Err(UapiError::SealsMissing { .. })
        ));
        // Not a regular file.
        let eventfd = rustix::event::eventfd(0, rustix::event::EventfdFlags::CLOEXEC).unwrap();
        assert!(matches!(
            SealedMemfd::adopt(eventfd, 1..=page),
            Err(UapiError::NotAMemfd)
        ));
    }

    #[test]
    fn writes_are_read_back_as_words() {
        let memfd = SealedMemfd::create(c"uapi-test", crate::page_size()).unwrap();
        let mut mapped = memfd.into_mapped().unwrap();
        assert_eq!(mapped.len() as u64, mapped.memfd().size());
        mapped.as_mut_slice()[8..16].copy_from_slice(&0xA5u64.to_le_bytes());
        assert_eq!(mapped.load_u64(8), Some(0xA5));
        assert_eq!(mapped.load_u64(9), None, "unaligned");
        assert_eq!(mapped.load_u64(mapped.len()), None, "outside");
        assert!(mapped.store_u64(16, 7));
        assert_eq!(mapped.as_mut_slice()[16], 7);
        assert_eq!(mapped.read_digest(), 0xA5 ^ 7);
    }

    #[test]
    fn the_device_mapping_shares_the_pages() {
        let memfd = SealedMemfd::create(c"uapi-test", crate::page_size()).unwrap();
        let device = memfd.map_for_device().unwrap();
        let mut mapped = memfd.into_mapped().unwrap();
        assert_eq!(device.len(), mapped.len());
        assert_ne!(
            device.as_ptr().cast::<u8>(),
            mapped.as_mut_slice().as_mut_ptr()
        );
        // The device mapping outlives nothing it depends on: dropping it
        // leaves the Rust mapping intact.
        drop(device);
        mapped.as_mut_slice()[0] = 1;
        assert_eq!(mapped.load_u64(0), Some(1));
    }

    #[test]
    fn the_read_only_mapping_sees_the_writes() {
        let page = crate::page_size();
        let memfd = SealedMemfd::create(c"uapi-test", page * 2).unwrap();
        let reader = memfd.map_read_only().unwrap();
        let mut mapped = memfd.into_mapped().unwrap();
        assert_eq!(reader.len(), mapped.len());
        let last = mapped.len() - 8;
        mapped.as_mut_slice()[last..].copy_from_slice(&0x5Au64.to_le_bytes());
        assert_eq!(reader.load_u64(last), Some(0x5A));
        assert_eq!(reader.load_u64(mapped.len()), None, "outside");
        // It outlives the writer's mapping: the pages stay with it.
        drop(mapped);
        assert_eq!(reader.load_u64(last), Some(0x5A));
    }

    #[test]
    fn non_temporal_stores_land_in_the_mapping() {
        let memfd = SealedMemfd::create(c"uapi-test", crate::page_size()).unwrap();
        let mut mapped = memfd.into_mapped().unwrap();
        let src: Vec<u8> = (0..40u8).collect();
        assert!(mapped.store_non_temporal(3, &src));
        crate::store_fence();
        assert_eq!(&mapped.as_mut_slice()[3..43], &src[..]);
        assert!(!mapped.store_non_temporal(mapped.len() - 1, &src));
        mapped.write_back(0..mapped.len());
        crate::store_fence();
        assert_eq!(&mapped.as_mut_slice()[3..43], &src[..]);
    }
}
