//! `/dev/udmabuf`: turns a sealed memfd into a dma-buf over the same pages.
//!
//! Layout and request number from `linux/udmabuf.h`:
//! `struct udmabuf_create { __u32 memfd; __u32 flags; __u64 offset; __u64 size; }`
//! and `UDMABUF_CREATE = _IOW('u', 0x42, struct udmabuf_create)`. The ioctl
//! returns the new dma-buf fd as its result.

use std::os::fd::{AsFd, AsRawFd, FromRawFd, OwnedFd};
use std::path::Path;

use rustix::ioctl::{opcode, Ioctl, IoctlOutput, Opcode};

use crate::{DmaBuf, SealedMemfd, UapiError};

/// The udmabuf misc device.
pub const UDMABUF_DEVICE: &str = "/dev/udmabuf";

/// `struct udmabuf_create`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct UdmabufCreate {
    memfd: u32,
    flags: u32,
    offset: u64,
    size: u64,
}

const _: () = assert!(std::mem::size_of::<UdmabufCreate>() == 24);
const _: () = assert!(std::mem::align_of::<UdmabufCreate>() == 8);

/// `UDMABUF_FLAGS_CLOEXEC`: the returned dma-buf fd is close-on-exec.
const UDMABUF_FLAGS_CLOEXEC: u32 = 0x01;

/// `UDMABUF_CREATE`.
const UDMABUF_CREATE: Opcode = opcode::write::<UdmabufCreate>(b'u', 0x42);

/// The UDMABUF_CREATE call: the argument is read by the kernel, the result is
/// a new fd.
struct CreateRequest(UdmabufCreate);

// SAFETY: the opcode is UDMABUF_CREATE, whose argument is a pointer to a
// `struct udmabuf_create` the kernel only reads (IS_MUTATING = false), laid out
// as `UdmabufCreate` (size asserted above). On success the ioctl returns a
// fresh fd that nothing else owns, so wrapping it in an `OwnedFd` is sound.
unsafe impl Ioctl for CreateRequest {
    type Output = OwnedFd;
    const IS_MUTATING: bool = false;

    fn opcode(&self) -> Opcode {
        UDMABUF_CREATE
    }

    fn as_ptr(&mut self) -> *mut std::ffi::c_void {
        std::ptr::addr_of_mut!(self.0).cast()
    }

    unsafe fn output_from_ptr(
        out: IoctlOutput,
        _: *mut std::ffi::c_void,
    ) -> rustix::io::Result<OwnedFd> {
        // SAFETY: a successful UDMABUF_CREATE returns a new, open fd owned by
        // the caller (the trait contract: `out` comes from a call that did not
        // fail).
        Ok(unsafe { OwnedFd::from_raw_fd(out) })
    }
}

/// An open `/dev/udmabuf`.
#[derive(Debug)]
pub struct UdmabufDevice {
    fd: OwnedFd,
}

impl UdmabufDevice {
    /// Opens the udmabuf device at `path` (normally [`UDMABUF_DEVICE`]).
    pub fn open(path: &Path) -> Result<Self, UapiError> {
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .map_err(|source| UapiError::OpenDevice {
                path: path.to_path_buf(),
                source,
            })?;
        Ok(Self { fd: file.into() })
    }

    /// Creates a close-on-exec dma-buf over the whole of `memfd`.
    ///
    /// The memfd's size is a page multiple and its SHRINK seal is set, the two
    /// conditions the kernel checks; [`SealedMemfd`] guarantees both.
    pub fn create(&self, memfd: &SealedMemfd) -> Result<DmaBuf, UapiError> {
        let memfd_fd =
            u32::try_from(memfd.as_fd().as_raw_fd()).map_err(|_| UapiError::FdOutOfRange)?;
        let request = CreateRequest(UdmabufCreate {
            memfd: memfd_fd,
            flags: UDMABUF_FLAGS_CLOEXEC,
            offset: 0,
            size: memfd.size(),
        });
        // SAFETY: `request` is a UDMABUF_CREATE with a well-formed argument
        // (see the `Ioctl` impl), sent to the udmabuf device fd.
        let fd =
            unsafe { rustix::ioctl::ioctl(&self.fd, request) }.map_err(UapiError::UdmabufCreate)?;
        Ok(DmaBuf::from_fd(fd))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_request_number_matches_the_header_macro() {
        // _IOW('u', 0x42, 24 bytes) = write (1 << 30) | size << 16 | 'u' << 8 | 0x42.
        assert_eq!(UDMABUF_CREATE, 0x4018_7542);
    }

    #[test]
    fn the_layout_matches_the_header() {
        assert_eq!(std::mem::offset_of!(UdmabufCreate, memfd), 0);
        assert_eq!(std::mem::offset_of!(UdmabufCreate, flags), 4);
        assert_eq!(std::mem::offset_of!(UdmabufCreate, offset), 8);
        assert_eq!(std::mem::offset_of!(UdmabufCreate, size), 16);
    }

    /// Needs read-write access to /dev/udmabuf; says so and stops when the
    /// device is absent, instead of passing silently.
    #[test]
    fn a_udmabuf_spans_the_whole_memfd() {
        let device = match UdmabufDevice::open(Path::new(UDMABUF_DEVICE)) {
            Ok(device) => device,
            Err(error) => {
                eprintln!("skipped: {error}");
                return;
            }
        };
        let memfd = SealedMemfd::create(c"uapi-test", crate::page_size() * 4).unwrap();
        let dma_buf = device.create(&memfd).unwrap();
        assert_eq!(dma_buf.size().unwrap(), memfd.size());
    }
}
