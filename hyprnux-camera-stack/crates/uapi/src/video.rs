//! A V4L2 capture node: capabilities, the format, the buffer queue (MMAP
//! buffers, exported as dma-bufs) and streaming.
//!
//! Layouts and request numbers from `linux/videodev2.h` (x86-64):
//! `v4l2_capability` 104 B, `v4l2_format` 208 B (the union at 8),
//! `v4l2_pix_format` 48 B, packed `v4l2_pix_format_mplane` 192 B,
//! `v4l2_requestbuffers` 20 B, `v4l2_buffer` 88 B (timestamp at 24, sequence
//! at 56, `m` at 64, length at 72), `v4l2_plane` 64 B, `v4l2_exportbuffer`
//! 64 B. A multi-planar queue is driven with exactly one plane.
//!
//! Buffers are MMAP (exported, lane L0a, or mapped read-only,
//! [`BufferMapping`], lanes L0c and L1) or DMABUF (queued by fd, lane L0b).

use std::cell::Cell;
use std::ffi::c_void;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, FromRawFd, OwnedFd};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

use rustix::io::Errno;
use rustix::ioctl::{opcode, Opcode};
use rustix::mm::{MapFlags, ProtFlags};

use crate::ioctl::update;
use crate::{DmaBuf, UapiError};

/// `V4L2_CAP_VIDEO_CAPTURE`.
pub const CAP_VIDEO_CAPTURE: u32 = 0x1;
/// `V4L2_CAP_VIDEO_CAPTURE_MPLANE`.
pub const CAP_VIDEO_CAPTURE_MPLANE: u32 = 0x1000;
/// `V4L2_CAP_STREAMING`.
pub const CAP_STREAMING: u32 = 0x0400_0000;
/// `V4L2_CAP_IO_MC`.
pub const CAP_IO_MC: u32 = 0x2000_0000;
/// `V4L2_BUF_TYPE_VIDEO_CAPTURE`.
pub const BUF_TYPE_CAPTURE: u32 = 1;
/// `V4L2_BUF_TYPE_VIDEO_CAPTURE_MPLANE`.
pub const BUF_TYPE_CAPTURE_MPLANE: u32 = 9;
/// `V4L2_MEMORY_MMAP`.
pub const MEMORY_MMAP: u32 = 1;
/// `V4L2_MEMORY_DMABUF`.
pub const MEMORY_DMABUF: u32 = 4;
/// `V4L2_FIELD_NONE`.
pub const FIELD_NONE: u32 = 1;
/// `V4L2_BUF_FLAG_ERROR`.
pub const BUF_FLAG_ERROR: u32 = 0x40;
/// `V4L2_BUF_FLAG_TIMESTAMP_MASK`.
pub const BUF_FLAG_TIMESTAMP_MASK: u32 = 0xe000;
/// `V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC`.
pub const BUF_FLAG_TIMESTAMP_MONOTONIC: u32 = 0x2000;
/// `V4L2_BUF_FLAG_TSTAMP_SRC_MASK`.
pub const BUF_FLAG_TSTAMP_SRC_MASK: u32 = 0x0007_0000;
/// `V4L2_BUF_FLAG_TSTAMP_SRC_SOE`.
pub const BUF_FLAG_TSTAMP_SRC_SOE: u32 = 0x0001_0000;
/// `V4L2_BUF_CAP_SUPPORTS_DMABUF`.
pub const BUF_CAP_SUPPORTS_DMABUF: u32 = 1 << 2;
/// `V4L2_BUF_CAP_SUPPORTS_ORPHANED_BUFS`.
pub const BUF_CAP_SUPPORTS_ORPHANED_BUFS: u32 = 1 << 4;
/// `V4L2_PIX_FMT_SGRBG10`, 10-bit samples in 16-bit containers.
pub const PIX_FMT_SGRBG10: u32 = 0x3031_4142;
/// `V4L2_PIX_FMT_SGRBG10P`, 10-bit samples packed 4 in 5 bytes.
pub const PIX_FMT_SGRBG10P: u32 = 0x4141_6770;

/// `v4l2_fourcc(a, b, c, d)`.
pub const fn fourcc(code: [u8; 4]) -> u32 {
    code[0] as u32 | (code[1] as u32) << 8 | (code[2] as u32) << 16 | (code[3] as u32) << 24
}

/// The Bayer capture formats, per colour order (BGGR, GBRG, GRBG, RGGB):
/// 8-bit samples (`V4L2_PIX_FMT_SBGGR8` ...).
pub const PIX_FMT_BAYER8: [u32; 4] = [
    fourcc(*b"BA81"),
    fourcc(*b"GBRG"),
    fourcc(*b"GRBG"),
    fourcc(*b"RGGB"),
];
/// 10-bit samples in 16-bit containers (`V4L2_PIX_FMT_SBGGR10` ...).
pub const PIX_FMT_BAYER10: [u32; 4] = [
    fourcc(*b"BG10"),
    fourcc(*b"GB10"),
    fourcc(*b"BA10"),
    fourcc(*b"RG10"),
];
/// 10-bit samples packed 4 in 5 bytes (`V4L2_PIX_FMT_SBGGR10P` ...).
pub const PIX_FMT_BAYER10P: [u32; 4] = [
    fourcc(*b"pBAA"),
    fourcc(*b"pGAA"),
    fourcc(*b"pgAA"),
    fourcc(*b"pRAA"),
];
/// 12-bit samples in 16-bit containers (`V4L2_PIX_FMT_SBGGR12` ...).
pub const PIX_FMT_BAYER12: [u32; 4] = [
    fourcc(*b"BG12"),
    fourcc(*b"GB12"),
    fourcc(*b"BA12"),
    fourcc(*b"RG12"),
];

/// `struct v4l2_capability`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct V4l2Capability {
    driver: [u8; 16],
    card: [u8; 32],
    bus_info: [u8; 32],
    version: u32,
    capabilities: u32,
    device_caps: u32,
    reserved: [u32; 3],
}

/// `struct v4l2_pix_format`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct V4l2PixFormat {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    bytesperline: u32,
    sizeimage: u32,
    colorspace: u32,
    private: u32,
    flags: u32,
    ycbcr_enc: u32,
    quantization: u32,
    xfer_func: u32,
}

/// `struct v4l2_plane_pix_format` (packed).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
struct V4l2PlanePixFormat {
    sizeimage: u32,
    bytesperline: u32,
    reserved: [u16; 6],
}

/// `struct v4l2_pix_format_mplane` (packed).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
struct V4l2PixFormatMplane {
    width: u32,
    height: u32,
    pixelformat: u32,
    field: u32,
    colorspace: u32,
    plane_fmt: [V4l2PlanePixFormat; 8],
    num_planes: u8,
    flags: u8,
    ycbcr_enc: u8,
    quantization: u8,
    xfer_func: u8,
    reserved: [u8; 7],
}

/// The `fmt` union of `struct v4l2_format`; its pointer-holding members
/// (`v4l2_window`) give it an 8-byte alignment.
#[repr(C)]
#[derive(Clone, Copy)]
union V4l2FormatUnion {
    pix: V4l2PixFormat,
    pix_mp: V4l2PixFormatMplane,
    raw: [u8; 200],
    align: u64,
}

/// `struct v4l2_format`.
#[repr(C)]
#[derive(Clone, Copy)]
struct V4l2Format {
    buf_type: u32,
    fmt: V4l2FormatUnion,
}

/// `struct v4l2_requestbuffers`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2RequestBuffers {
    count: u32,
    buf_type: u32,
    memory: u32,
    capabilities: u32,
    flags: u8,
    reserved: [u8; 3],
}

/// `struct timeval` on x86-64.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct Timeval {
    seconds: i64,
    microseconds: i64,
}

/// `struct v4l2_buffer`; `m` holds the MMAP offset, the plane array pointer
/// or the dma-buf fd, by queue type and memory.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2Buffer {
    index: u32,
    buf_type: u32,
    bytesused: u32,
    flags: u32,
    field: u32,
    timestamp: Timeval,
    timecode: [u32; 4],
    sequence: u32,
    memory: u32,
    m: u64,
    length: u32,
    reserved2: u32,
    request_fd: i32,
}

/// `struct v4l2_plane`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2Plane {
    bytesused: u32,
    length: u32,
    m: u64,
    data_offset: u32,
    reserved: [u32; 11],
}

/// `struct v4l2_exportbuffer`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2ExportBuffer {
    buf_type: u32,
    index: u32,
    plane: u32,
    flags: u32,
    fd: i32,
    reserved: [u32; 11],
}

const _: () = assert!(size_of::<V4l2Capability>() == 104);
const _: () = assert!(size_of::<V4l2PixFormat>() == 48);
const _: () = assert!(size_of::<V4l2PlanePixFormat>() == 20);
const _: () = assert!(size_of::<V4l2PixFormatMplane>() == 192);
const _: () = assert!(size_of::<V4l2Format>() == 208);
const _: () = assert!(std::mem::offset_of!(V4l2Format, fmt) == 8);
const _: () = assert!(size_of::<V4l2RequestBuffers>() == 20);
const _: () = assert!(size_of::<V4l2Buffer>() == 88);
const _: () = assert!(std::mem::offset_of!(V4l2Buffer, timestamp) == 24);
const _: () = assert!(std::mem::offset_of!(V4l2Buffer, sequence) == 56);
const _: () = assert!(std::mem::offset_of!(V4l2Buffer, m) == 64);
const _: () = assert!(std::mem::offset_of!(V4l2Buffer, length) == 72);
const _: () = assert!(size_of::<V4l2Plane>() == 64);
const _: () = assert!(size_of::<V4l2ExportBuffer>() == 64);

const V: u8 = b'V';
const VIDIOC_QUERYCAP: Opcode = opcode::read::<V4l2Capability>(V, 0);
const VIDIOC_G_FMT: Opcode = opcode::read_write::<V4l2Format>(V, 4);
const VIDIOC_S_FMT: Opcode = opcode::read_write::<V4l2Format>(V, 5);
const VIDIOC_REQBUFS: Opcode = opcode::read_write::<V4l2RequestBuffers>(V, 8);
const VIDIOC_QUERYBUF: Opcode = opcode::read_write::<V4l2Buffer>(V, 9);
const VIDIOC_QBUF: Opcode = opcode::read_write::<V4l2Buffer>(V, 15);
const VIDIOC_EXPBUF: Opcode = opcode::read_write::<V4l2ExportBuffer>(V, 16);
const VIDIOC_DQBUF: Opcode = opcode::read_write::<V4l2Buffer>(V, 17);
const VIDIOC_STREAMON: Opcode = opcode::write::<i32>(V, 18);
const VIDIOC_STREAMOFF: Opcode = opcode::write::<i32>(V, 19);

/// What a capture node is and can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VideoCaps {
    /// `capabilities` (the whole device).
    pub capabilities: u32,
    /// `device_caps` (this node).
    pub device_caps: u32,
}

/// A single-plane image format, as set and as read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PixFormat {
    pub width: u32,
    pub height: u32,
    pub pixelformat: u32,
    pub field: u32,
    /// Read back only: bytes per line, padding included.
    pub bytesperline: u32,
    /// Read back only: bytes per image.
    pub sizeimage: u32,
}

/// A completed buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Done {
    pub index: u32,
    pub flags: u32,
    pub bytesused: u32,
    pub sequence: u32,
    /// The buffer timestamp in ns, on the clock its flags name.
    pub timestamp_ns: u64,
}

/// An open capture node driven with one queue type (single- or
/// multi-planar) and MMAP buffers.
#[derive(Debug)]
pub struct VideoDevice {
    fd: OwnedFd,
    multiplanar: bool,
    /// The memory of the buffers requested last (DQBUF names it).
    memory: Cell<u32>,
}

impl VideoDevice {
    /// Opens the capture node (major, minor) ([`crate::open_char_device`]);
    /// `multiplanar` picks the queue type every later call uses.
    pub fn open(major: u32, minor: u32, multiplanar: bool) -> Result<Self, UapiError> {
        crate::open_char_device(major, minor).map(|fd| Self {
            fd,
            multiplanar,
            memory: Cell::new(MEMORY_MMAP),
        })
    }

    fn buf_type(&self) -> u32 {
        if self.multiplanar {
            BUF_TYPE_CAPTURE_MPLANE
        } else {
            BUF_TYPE_CAPTURE
        }
    }

    /// `VIDIOC_QUERYCAP`.
    pub fn querycap(&self) -> Result<VideoCaps, UapiError> {
        let mut cap = V4l2Capability {
            driver: [0; 16],
            card: [0; 32],
            bus_info: [0; 32],
            version: 0,
            capabilities: 0,
            device_caps: 0,
            reserved: [0; 3],
        };
        // SAFETY: QUERYCAP takes a pointer to a `struct v4l2_capability`,
        // laid out as `V4l2Capability` (size asserted); it holds no pointer.
        unsafe { update::<VIDIOC_QUERYCAP, _>(self.fd.as_fd(), "VIDIOC_QUERYCAP", &mut cap) }?;
        Ok(VideoCaps {
            capabilities: cap.capabilities,
            device_caps: cap.device_caps,
        })
    }

    /// `VIDIOC_S_FMT` with `format` (its read-back fields ignored); returns
    /// what the driver set.
    pub fn set_format(&self, format: &PixFormat) -> Result<PixFormat, UapiError> {
        let mut raw = self.encode(format);
        // SAFETY: S_FMT takes a pointer to a `struct v4l2_format`, laid out as
        // `V4l2Format` (size and union offset asserted); the single- and
        // multi-planar members hold no pointer.
        unsafe { update::<VIDIOC_S_FMT, _>(self.fd.as_fd(), "VIDIOC_S_FMT", &mut raw) }?;
        Ok(self.decode(&raw))
    }

    /// `VIDIOC_G_FMT`: the format in force.
    pub fn format(&self) -> Result<PixFormat, UapiError> {
        let mut raw = V4l2Format {
            buf_type: self.buf_type(),
            fmt: V4l2FormatUnion { raw: [0; 200] },
        };
        // SAFETY: as in `set_format`.
        unsafe { update::<VIDIOC_G_FMT, _>(self.fd.as_fd(), "VIDIOC_G_FMT", &mut raw) }?;
        Ok(self.decode(&raw))
    }

    fn encode(&self, format: &PixFormat) -> V4l2Format {
        let mut raw = V4l2Format {
            buf_type: self.buf_type(),
            fmt: V4l2FormatUnion { raw: [0; 200] },
        };
        if self.multiplanar {
            let plane = V4l2PlanePixFormat {
                sizeimage: 0,
                bytesperline: 0,
                reserved: [0; 6],
            };
            raw.fmt.pix_mp = V4l2PixFormatMplane {
                width: format.width,
                height: format.height,
                pixelformat: format.pixelformat,
                field: format.field,
                colorspace: 0,
                plane_fmt: [plane; 8],
                num_planes: 1,
                flags: 0,
                ycbcr_enc: 0,
                quantization: 0,
                xfer_func: 0,
                reserved: [0; 7],
            };
        } else {
            raw.fmt.pix = V4l2PixFormat {
                width: format.width,
                height: format.height,
                pixelformat: format.pixelformat,
                field: format.field,
                bytesperline: 0,
                sizeimage: 0,
                colorspace: 0,
                private: 0,
                flags: 0,
                ycbcr_enc: 0,
                quantization: 0,
                xfer_func: 0,
            };
        }
        raw
    }

    fn decode(&self, raw: &V4l2Format) -> PixFormat {
        if self.multiplanar {
            // SAFETY: every bit pattern is a valid `V4l2PixFormatMplane`
            // (integers only), and the union was initialised whole.
            let mp = unsafe { raw.fmt.pix_mp };
            let plane = mp.plane_fmt[0];
            PixFormat {
                width: mp.width,
                height: mp.height,
                pixelformat: mp.pixelformat,
                field: mp.field,
                bytesperline: plane.bytesperline,
                sizeimage: plane.sizeimage,
            }
        } else {
            // SAFETY: as above, for `V4l2PixFormat`.
            let pix = unsafe { raw.fmt.pix };
            PixFormat {
                width: pix.width,
                height: pix.height,
                pixelformat: pix.pixelformat,
                field: pix.field,
                bytesperline: pix.bytesperline,
                sizeimage: pix.sizeimage,
            }
        }
    }

    /// `VIDIOC_REQBUFS`: `count` buffers of `memory` (0 frees them); returns
    /// the count granted and the queue's `V4L2_BUF_CAP_*`.
    pub fn request_buffers(&self, count: u32, memory: u32) -> Result<(u32, u32), UapiError> {
        let mut request = V4l2RequestBuffers {
            count,
            buf_type: self.buf_type(),
            memory,
            ..V4l2RequestBuffers::default()
        };
        // SAFETY: REQBUFS takes a pointer to a `struct v4l2_requestbuffers`,
        // laid out as `V4l2RequestBuffers` (size asserted); no pointer.
        unsafe { update::<VIDIOC_REQBUFS, _>(self.fd.as_fd(), "VIDIOC_REQBUFS", &mut request) }?;
        if count > 0 {
            self.memory.set(memory);
        }
        Ok((request.count, request.capabilities))
    }

    /// Runs a buffer call with `buffer` and, on a multi-planar queue, a
    /// one-plane array; returns the plane as the kernel left it.
    ///
    /// # Safety
    ///
    /// `OP` must be QUERYBUF, QBUF or DQBUF (a pointer to a `v4l2_buffer`).
    unsafe fn buffer_call<const OP: Opcode>(
        &self,
        call: &'static str,
        buffer: &mut V4l2Buffer,
        plane: &mut V4l2Plane,
    ) -> Result<(), UapiError> {
        buffer.buf_type = self.buf_type();
        if self.multiplanar {
            buffer.m = std::ptr::from_mut(plane) as u64;
            buffer.length = 1;
        }
        // SAFETY: the caller passes a buffer request; `V4l2Buffer` has the
        // kernel's layout (size and offsets asserted); on a multi-planar queue
        // `m` points at one live `V4l2Plane` and `length` says 1, so the
        // kernel reads and writes exactly that plane during the call.
        unsafe { update::<OP, _>(self.fd.as_fd(), call, buffer) }
    }

    /// `VIDIOC_QUERYBUF`: the buffer's length in bytes and its MMAP offset.
    pub fn query_buffer(&self, index: u32) -> Result<(u32, u32), UapiError> {
        let mut buffer = V4l2Buffer {
            index,
            memory: MEMORY_MMAP,
            ..V4l2Buffer::default()
        };
        let mut plane = V4l2Plane::default();
        // SAFETY: QUERYBUF takes a `v4l2_buffer`.
        unsafe { self.buffer_call::<VIDIOC_QUERYBUF>("VIDIOC_QUERYBUF", &mut buffer, &mut plane) }?;
        Ok(if self.multiplanar {
            (plane.length, plane.m as u32)
        } else {
            (buffer.length, buffer.m as u32)
        })
    }

    /// `VIDIOC_QBUF` of the MMAP buffer `index`.
    pub fn queue(&self, index: u32) -> Result<(), UapiError> {
        let mut buffer = V4l2Buffer {
            index,
            memory: MEMORY_MMAP,
            ..V4l2Buffer::default()
        };
        let mut plane = V4l2Plane::default();
        // SAFETY: QBUF takes a `v4l2_buffer`.
        unsafe { self.buffer_call::<VIDIOC_QBUF>("VIDIOC_QBUF", &mut buffer, &mut plane) }
    }

    /// `VIDIOC_QBUF` of DMABUF buffer `index` backed by `fd` (lane L0b). The
    /// kernel takes its own reference to the dma-buf; queue each index with
    /// the same fd every time, or the driver maps the new one again.
    pub fn queue_dmabuf(&self, index: u32, fd: BorrowedFd<'_>) -> Result<(), UapiError> {
        // `m.fd` (and the plane's `m.fd`) is an `__s32` at the start of an
        // 8-byte union: its bytes first, the rest zero, on any byte order.
        let mut bytes = [0u8; 8];
        bytes[..4].copy_from_slice(&fd.as_raw_fd().to_ne_bytes());
        let m = u64::from_ne_bytes(bytes);
        let mut buffer = V4l2Buffer {
            index,
            memory: MEMORY_DMABUF,
            m,
            ..V4l2Buffer::default()
        };
        let mut plane = V4l2Plane {
            m,
            ..V4l2Plane::default()
        };
        // SAFETY: QBUF takes a `v4l2_buffer`; the fd number it carries is
        // open for the whole call (`fd` is borrowed across it).
        unsafe { self.buffer_call::<VIDIOC_QBUF>("VIDIOC_QBUF", &mut buffer, &mut plane) }
    }

    /// `VIDIOC_DQBUF`, non-blocking: `None` when no buffer is done (EAGAIN).
    pub fn dequeue(&self) -> Result<Option<Done>, UapiError> {
        let mut buffer = V4l2Buffer {
            memory: self.memory.get(),
            ..V4l2Buffer::default()
        };
        let mut plane = V4l2Plane::default();
        // SAFETY: DQBUF takes a `v4l2_buffer`.
        match unsafe { self.buffer_call::<VIDIOC_DQBUF>("VIDIOC_DQBUF", &mut buffer, &mut plane) } {
            Err(UapiError::Ioctl {
                errno: Errno::AGAIN,
                ..
            }) => return Ok(None),
            other => other?,
        }
        let bytesused = if self.multiplanar {
            plane.bytesused
        } else {
            buffer.bytesused
        };
        let seconds = u64::try_from(buffer.timestamp.seconds).unwrap_or(0);
        let micros = u64::try_from(buffer.timestamp.microseconds).unwrap_or(0);
        Ok(Some(Done {
            index: buffer.index,
            flags: buffer.flags,
            bytesused,
            sequence: buffer.sequence,
            timestamp_ns: seconds
                .saturating_mul(1_000_000_000)
                .saturating_add(micros.saturating_mul(1_000)),
        }))
    }

    /// `VIDIOC_EXPBUF` of buffer `index` (plane 0) as a read-only,
    /// close-on-exec dma-buf.
    pub fn export(&self, index: u32) -> Result<DmaBuf, UapiError> {
        let mut export = V4l2ExportBuffer {
            buf_type: self.buf_type(),
            index,
            flags: (rustix::fs::OFlags::RDONLY | rustix::fs::OFlags::CLOEXEC).bits(),
            fd: -1,
            ..V4l2ExportBuffer::default()
        };
        // SAFETY: EXPBUF takes a pointer to a `struct v4l2_exportbuffer`,
        // laid out as `V4l2ExportBuffer` (size asserted); no pointer.
        unsafe { update::<VIDIOC_EXPBUF, _>(self.fd.as_fd(), "VIDIOC_EXPBUF", &mut export) }?;
        if export.fd < 0 {
            return Err(UapiError::ExportBufferNoFd(export.fd));
        }
        // SAFETY: on success the kernel stored a new dma-buf fd, owned by the
        // caller, in `export.fd` (checked non-negative above).
        Ok(DmaBuf::from_fd(unsafe { OwnedFd::from_raw_fd(export.fd) }))
    }

    /// `VIDIOC_STREAMON` (`on`) or `VIDIOC_STREAMOFF`.
    pub fn stream(&self, on: bool) -> Result<(), UapiError> {
        let mut buf_type = self.buf_type() as i32;
        if on {
            // SAFETY: STREAMON takes a pointer to an int the kernel reads.
            unsafe {
                update::<VIDIOC_STREAMON, _>(self.fd.as_fd(), "VIDIOC_STREAMON", &mut buf_type)
            }
        } else {
            // SAFETY: STREAMOFF takes a pointer to an int the kernel reads.
            unsafe {
                update::<VIDIOC_STREAMOFF, _>(self.fd.as_fd(), "VIDIOC_STREAMOFF", &mut buf_type)
            }
        }
    }
}

impl VideoDevice {
    /// Maps MMAP buffer `index` shared and read-only (lanes L0c and L1):
    /// QUERYBUF for its length and offset, then `mmap`. Map each buffer once
    /// per start and drop the mappings before REQBUFS(0), which the kernel
    /// refuses (EBUSY) while one lives.
    pub fn map_read_only(&self, index: u32) -> Result<BufferMapping, UapiError> {
        let (length, offset) = self.query_buffer(index)?;
        let len = usize::try_from(length).map_err(|_| UapiError::MappingTooLarge(length.into()))?;
        let map_error = |source| UapiError::MapBuffer { index, source };
        // SAFETY: a null hint lets the kernel pick a fresh range, so no Rust
        // allocation is replaced. The range is mapped PROT_READ: nothing in
        // this process can write it. The kernel keeps the buffer's pages for
        // as long as the mapping lives (REQBUFS(0) is refused meanwhile), so
        // no access inside `len` can fault.
        let ptr = unsafe {
            rustix::mm::mmap(
                std::ptr::null_mut(),
                len,
                ProtFlags::READ,
                MapFlags::SHARED,
                &self.fd,
                u64::from(offset),
            )
        }
        .map_err(map_error)?;
        let ptr = NonNull::new(ptr.cast::<u8>()).ok_or(UapiError::MapReturnedNull)?;
        Ok(BufferMapping { ptr, len })
    }
}

impl AsFd for VideoDevice {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// A shared, read-only mapping of one MMAP capture buffer, which it owns
/// (unmapped on drop).
///
/// The ISYS writes the buffer while it is queued; read it only between its
/// DQBUF and its next QBUF, when the bytes are the frame's. Reads are atomic
/// 64-bit loads, defined even if the device writes at the same time (the
/// bytes are then torn, never undefined).
#[derive(Debug)]
pub struct BufferMapping {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: the mapping is plain shared memory, valid on every thread; the
// pointer is owned (unmapped once, on drop) and not aliased by another
// `BufferMapping`.
unsafe impl Send for BufferMapping {}
// SAFETY: `&self` gives only atomic loads and the address, both fine from
// several threads at once.
unsafe impl Sync for BufferMapping {}

impl BufferMapping {
    /// Owns the read-only shared mapping `[ptr, ptr + len)` (the caller made
    /// it with `mmap` and hands it over; it is unmapped on drop).
    pub(crate) fn from_mapped(ptr: NonNull<u8>, len: usize) -> Self {
        Self { ptr, len }
    }

    /// The start of the range, for a host-pointer import (lane L0c).
    pub fn as_ptr(&self) -> *const c_void {
        self.ptr.as_ptr().cast_const().cast()
    }

    /// The mapped length in bytes, the buffer's length.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Never: the kernel refuses an empty mapping.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The 64-bit word at byte `offset`, loaded atomically; `None` unless
    /// `offset` is a multiple of 8 inside the mapping.
    pub fn load_u64(&self, offset: usize) -> Option<u64> {
        if !offset.is_multiple_of(8) || offset.checked_add(8)? > self.len {
            return None;
        }
        // SAFETY: the word is inside the live mapping (checked above) and
        // 8-byte aligned (the mapping is page-aligned, `offset` a multiple of
        // 8). Rust code never writes it (PROT_READ), and a relaxed load of a
        // lock-free `AtomicU64` is allowed on read-only memory, so every
        // access while the reference lives is an atomic load.
        let word = unsafe { AtomicU64::from_ptr(self.ptr.as_ptr().wrapping_add(offset).cast()) };
        Some(word.load(Ordering::Relaxed))
    }
}

impl Drop for BufferMapping {
    fn drop(&mut self) {
        crate::memfd::unmap(self.ptr, self.len);
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;
    use crate::header::Header;

    /// U1 (video): sizes, offsets, request numbers and constants against the
    /// installed `linux/videodev2.h`.
    #[test]
    fn the_installed_header_agrees() {
        let Some(header) = Header::read_all(&[
            "/usr/include/linux/v4l2-common.h",
            "/usr/include/linux/videodev2.h",
        ]) else {
            return;
        };
        for (name, request, probe) in [
            ("VIDIOC_QUERYCAP", VIDIOC_QUERYCAP, 0x8068_5600),
            ("VIDIOC_G_FMT", VIDIOC_G_FMT, 0xc0d0_5604),
            ("VIDIOC_S_FMT", VIDIOC_S_FMT, 0xc0d0_5605),
            ("VIDIOC_REQBUFS", VIDIOC_REQBUFS, 0xc014_5608),
            ("VIDIOC_QUERYBUF", VIDIOC_QUERYBUF, 0xc058_5609),
            ("VIDIOC_QBUF", VIDIOC_QBUF, 0xc058_560f),
            ("VIDIOC_EXPBUF", VIDIOC_EXPBUF, 0xc040_5610),
            ("VIDIOC_DQBUF", VIDIOC_DQBUF, 0xc058_5611),
            ("VIDIOC_STREAMON", VIDIOC_STREAMON, 0x4004_5612),
            ("VIDIOC_STREAMOFF", VIDIOC_STREAMOFF, 0x4004_5613),
        ] {
            assert_eq!(header.ioctl(name).unwrap(), request, "{name}");
            assert_eq!(request, probe, "{name} against the C probe");
        }
        for (name, size) in [
            ("v4l2_capability", size_of::<V4l2Capability>()),
            ("v4l2_pix_format", size_of::<V4l2PixFormat>()),
            ("v4l2_plane_pix_format", size_of::<V4l2PlanePixFormat>()),
            ("v4l2_pix_format_mplane", size_of::<V4l2PixFormatMplane>()),
            ("v4l2_format", size_of::<V4l2Format>()),
            ("v4l2_requestbuffers", size_of::<V4l2RequestBuffers>()),
            ("v4l2_buffer", size_of::<V4l2Buffer>()),
            ("v4l2_plane", size_of::<V4l2Plane>()),
            ("v4l2_exportbuffer", size_of::<V4l2ExportBuffer>()),
        ] {
            assert_eq!(header.layout(name).unwrap().size, size, "{name}");
        }
        let offsets = |name: &str, fields: &[(&str, usize)]| {
            let layout = header.layout(name).unwrap();
            for (field, offset) in fields {
                assert_eq!(layout.offset(field), Some(*offset), "{name}.{field}");
            }
        };
        offsets(
            "v4l2_capability",
            &[("device_caps", offset_of!(V4l2Capability, device_caps))],
        );
        offsets(
            "v4l2_pix_format",
            &[
                ("bytesperline", offset_of!(V4l2PixFormat, bytesperline)),
                ("sizeimage", offset_of!(V4l2PixFormat, sizeimage)),
            ],
        );
        offsets(
            "v4l2_pix_format_mplane",
            &[
                ("plane_fmt", offset_of!(V4l2PixFormatMplane, plane_fmt)),
                ("num_planes", offset_of!(V4l2PixFormatMplane, num_planes)),
            ],
        );
        offsets("v4l2_format", &[("fmt", offset_of!(V4l2Format, fmt))]);
        offsets(
            "v4l2_requestbuffers",
            &[("capabilities", offset_of!(V4l2RequestBuffers, capabilities))],
        );
        offsets(
            "v4l2_buffer",
            &[
                ("flags", offset_of!(V4l2Buffer, flags)),
                ("timestamp", offset_of!(V4l2Buffer, timestamp)),
                ("sequence", offset_of!(V4l2Buffer, sequence)),
                ("memory", offset_of!(V4l2Buffer, memory)),
                ("m", offset_of!(V4l2Buffer, m)),
                ("length", offset_of!(V4l2Buffer, length)),
            ],
        );
        offsets(
            "v4l2_plane",
            &[
                ("m", offset_of!(V4l2Plane, m)),
                ("data_offset", offset_of!(V4l2Plane, data_offset)),
            ],
        );
        offsets(
            "v4l2_exportbuffer",
            &[
                ("flags", offset_of!(V4l2ExportBuffer, flags)),
                ("fd", offset_of!(V4l2ExportBuffer, fd)),
            ],
        );
        for (name, value) in [
            ("V4L2_CAP_VIDEO_CAPTURE", CAP_VIDEO_CAPTURE),
            ("V4L2_CAP_VIDEO_CAPTURE_MPLANE", CAP_VIDEO_CAPTURE_MPLANE),
            ("V4L2_CAP_STREAMING", CAP_STREAMING),
            ("V4L2_CAP_IO_MC", CAP_IO_MC),
            ("V4L2_BUF_FLAG_ERROR", BUF_FLAG_ERROR),
            ("V4L2_BUF_FLAG_TIMESTAMP_MASK", BUF_FLAG_TIMESTAMP_MASK),
            (
                "V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC",
                BUF_FLAG_TIMESTAMP_MONOTONIC,
            ),
            ("V4L2_BUF_FLAG_TSTAMP_SRC_MASK", BUF_FLAG_TSTAMP_SRC_MASK),
            ("V4L2_BUF_FLAG_TSTAMP_SRC_SOE", BUF_FLAG_TSTAMP_SRC_SOE),
            ("V4L2_BUF_CAP_SUPPORTS_DMABUF", BUF_CAP_SUPPORTS_DMABUF),
            (
                "V4L2_BUF_CAP_SUPPORTS_ORPHANED_BUFS",
                BUF_CAP_SUPPORTS_ORPHANED_BUFS,
            ),
        ] {
            assert_eq!(header.constant(name).unwrap(), u64::from(value), "{name}");
        }
        // Enum values and fourcc macros the reader does not evaluate: the C
        // probe's values (capture/probe/sizes.txt) and the header's text.
        assert_eq!(PIX_FMT_SGRBG10, u32::from_le_bytes(*b"BA10"));
        assert_eq!(PIX_FMT_SGRBG10P, u32::from_le_bytes(*b"pgAA"));
        assert_eq!(
            (
                BUF_TYPE_CAPTURE,
                BUF_TYPE_CAPTURE_MPLANE,
                MEMORY_MMAP,
                MEMORY_DMABUF,
                FIELD_NONE
            ),
            (1, 9, 1, 4, 1)
        );
    }

    /// The Bayer tables against the header's `v4l2_fourcc` lines.
    #[test]
    fn the_bayer_fourccs_are_the_headers() {
        assert_eq!(PIX_FMT_BAYER10[2], PIX_FMT_SGRBG10);
        assert_eq!(PIX_FMT_BAYER10P[2], PIX_FMT_SGRBG10P);
        let Ok(text) = std::fs::read_to_string("/usr/include/linux/videodev2.h") else {
            return;
        };
        let fourcc_of = |name: &str| -> Option<u32> {
            let line = text
                .lines()
                .find(|l| l.split_whitespace().nth(1) == Some(name))?;
            let args = line.split("v4l2_fourcc(").nth(1)?;
            let chars: Vec<u8> = args
                .split(',')
                .take(4)
                .filter_map(|c| c.trim().trim_end_matches(')').as_bytes().get(1).copied())
                .collect();
            Some(fourcc(chars.try_into().ok()?))
        };
        for (table, suffix) in [
            (PIX_FMT_BAYER8, "8"),
            (PIX_FMT_BAYER10, "10"),
            (PIX_FMT_BAYER10P, "10P"),
            (PIX_FMT_BAYER12, "12"),
        ] {
            for (order, value) in ["BGGR", "GBRG", "GRBG", "RGGB"].iter().zip(table) {
                let name = format!("V4L2_PIX_FMT_S{order}{suffix}");
                assert_eq!(fourcc_of(&name), Some(value), "{name}");
            }
        }
    }
}
