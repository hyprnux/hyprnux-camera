//! The output ring's memory (design §2, "Output memory: one story"): the
//! relay allocates every buffer, because it holds the udmabuf ACL. Per
//! buffer, a sealed memfd (MFD_CLOEXEC | MFD_ALLOW_SEALING, ftruncate, then
//! F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL) and, when /dev/udmabuf opens,
//! the udmabuf made from it. The same pages go to PipeWire (as DmaBuf or
//! MemFd) and to the daemon (AddBuffers): no copy anywhere.

use std::io;
use std::os::fd::{AsFd, BorrowedFd};
use std::path::Path;

use hyprnux_camera_stack_proto::{Layout, MemoryKind, SlotBuffer, SlotId};
use hyprnux_camera_stack_uapi::{DmaBuf, SealedMemfd, UapiError, UdmabufDevice};

/// The bytes [`SlotMemory::repack`] moves at a time (whole rows, at least
/// one): the buffer is reused row block after row block and stays in the
/// cache. A whole plane at once took a fresh 33.5 MB buffer a frame and
/// cost the relay 69.5 ms of CPU a 3852x2176 BGRA frame, twice the frame
/// period, 23.9 ms an NV12 one.
const REPACK_CHUNK_BYTES: usize = 1 << 20;

/// Makes the ring's buffers, with or without udmabuf.
#[derive(Debug)]
pub struct Allocator {
    udmabuf: Option<UdmabufDevice>,
}

impl Allocator {
    /// Opens the udmabuf device at `path`. Without it the ring is memfd only
    /// and the node offers MemFd alone; the error says why.
    pub fn open(path: &Path) -> (Self, Option<UapiError>) {
        match UdmabufDevice::open(path) {
            Ok(device) => (
                Self {
                    udmabuf: Some(device),
                },
                None,
            ),
            Err(error) => (Self { udmabuf: None }, Some(error)),
        }
    }

    /// The memory kind every buffer of this allocator has.
    pub fn memory(&self) -> MemoryKind {
        match self.udmabuf {
            Some(_) => MemoryKind::MemfdUdmabuf,
            None => MemoryKind::Memfd,
        }
    }

    /// One buffer of `layout`'s size: a sealed memfd, and its udmabuf.
    pub fn allocate(&self, layout: &Layout) -> Result<SlotMemory, UapiError> {
        let memfd = SealedMemfd::create(c"hyprnux-camera-slot", u64::from(layout.buffer_size()))?;
        let udmabuf = self
            .udmabuf
            .as_ref()
            .map(|device| device.create(&memfd))
            .transpose()?;
        Ok(SlotMemory { memfd, udmabuf })
    }
}

/// One buffer's memory.
#[derive(Debug)]
pub struct SlotMemory {
    memfd: SealedMemfd,
    udmabuf: Option<DmaBuf>,
}

impl SlotMemory {
    /// Bytes, fixed by the seals.
    pub fn size(&self) -> u64 {
        self.memfd.size()
    }

    /// The memfd.
    pub fn memfd(&self) -> BorrowedFd<'_> {
        self.memfd.as_fd()
    }

    /// The udmabuf over the memfd's pages, when the allocator had the device.
    pub fn udmabuf(&self) -> Option<BorrowedFd<'_>> {
        self.udmabuf.as_ref().map(AsFd::as_fd)
    }

    /// Moves the frame written in `from` (the daemon's linear layout) to
    /// `to` (the packed layout a MemFd consumer reads as one block), in
    /// place. Plane by plane in order, [`REPACK_CHUNK_BYTES`] of
    /// whole rows at a time: read, closed up to `to`'s stride, and written
    /// at `to`'s offset. Every plane of `to` starts no later and is no
    /// wider than in `from`, so rows written never cover rows still to be
    /// read. A plane already in place is left alone (the luma plane,
    /// mostly).
    pub fn repack(&self, from: &Layout, to: &Layout) -> io::Result<()> {
        let invalid = |why: &str| io::Error::new(io::ErrorKind::InvalidInput, why.to_owned());
        if from.format() != to.format() || from.size() != to.size() {
            return Err(invalid("repack between different frames"));
        }
        let end = to
            .packed_size()
            .ok_or_else(|| invalid("repack to a padded layout"))?;
        if u64::from(from.buffer_size()) > self.size() {
            return Err(invalid("repack from a layout larger than the buffer"));
        }
        let planes = to.planes();
        let mut bytes = Vec::new();
        for (index, (src, dst)) in from.planes().iter().zip(planes).enumerate() {
            let next = planes.get(index + 1).map_or(end, |plane| plane.offset);
            let rows = (next - dst.offset) / dst.stride;
            if dst.offset > src.offset || dst.stride > src.stride {
                return Err(invalid("repack to a later or wider plane"));
            }
            if dst.offset == src.offset && dst.stride == src.stride {
                continue;
            }
            let (src_stride, dst_stride) = (src.stride as usize, dst.stride as usize);
            let rows = rows as usize;
            let chunk_rows = (REPACK_CHUNK_BYTES / src_stride).clamp(1, rows.max(1));
            bytes.resize(src_stride * chunk_rows, 0);
            let mut row = 0;
            while row < rows {
                let count = chunk_rows.min(rows - row);
                let chunk = &mut bytes[..src_stride * count];
                read_all_at(
                    self.memfd(),
                    chunk,
                    u64::from(src.offset) + (row * src_stride) as u64,
                )?;
                for line in 1..count {
                    chunk.copy_within(
                        line * src_stride..line * src_stride + dst_stride,
                        line * dst_stride,
                    );
                }
                write_all_at(
                    self.memfd(),
                    &chunk[..dst_stride * count],
                    u64::from(dst.offset) + (row * dst_stride) as u64,
                )?;
                row += count;
            }
        }
        Ok(())
    }

    /// The buffer as AddBuffers carries it for `slot`: duplicates of its
    /// descriptors, closed here once sent (the daemon receives its own).
    pub fn slot_buffer(&self, slot: SlotId) -> io::Result<SlotBuffer> {
        Ok(SlotBuffer {
            slot,
            memfd: self.memfd().try_clone_to_owned()?,
            udmabuf: self
                .udmabuf()
                .map(|fd| fd.try_clone_to_owned())
                .transpose()?,
        })
    }
}

/// Fills `bytes` from `fd` at `offset`.
fn read_all_at(fd: BorrowedFd<'_>, mut bytes: &mut [u8], mut offset: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let read = rustix::io::pread(fd, &mut *bytes, offset)?;
        if read == 0 {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        bytes = &mut bytes[read..];
        offset += read as u64;
    }
    Ok(())
}

/// Writes all of `bytes` to `fd` at `offset`.
fn write_all_at(fd: BorrowedFd<'_>, mut bytes: &[u8], mut offset: u64) -> io::Result<()> {
    while !bytes.is_empty() {
        let written = rustix::io::pwrite(fd, bytes, offset)?;
        if written == 0 {
            return Err(io::ErrorKind::WriteZero.into());
        }
        bytes = &bytes[written..];
        offset += written as u64;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_proto::{PixelFormat, Size, StrideAlign};
    use hyprnux_camera_stack_uapi::{SealFlags, REQUIRED_SEALS, UDMABUF_DEVICE};
    use rustix::fs::{fcntl_get_seals, fstat, seek, SeekFrom};

    /// The sizes the node can offer: the OV08X40's full image and 3840x2160,
    /// then the virtual camera's, the design's ladder from
    /// 320x240 up to 1920x1080 with 854x480 (§5, §2, plan 2b).
    const SIZES: [(u16, u16); 12] = [
        (3852, 2176),
        (3840, 2160),
        (1920, 1080),
        (1440, 1080),
        (1280, 960),
        (1280, 720),
        (1024, 768),
        (960, 540),
        (854, 480),
        (640, 480),
        (640, 360),
        (320, 240),
    ];

    /// Every format and size: the memfd is exactly the layout's size, carries
    /// the three seals (and they hold: no grow, no shrink, no new seal), and
    /// the udmabuf spans the same bytes. Without /dev/udmabuf the memfd half
    /// still runs and the test says what it skipped.
    #[test]
    fn every_format_and_size_allocates_sealed_buffers() {
        let _serial = crate::serial();
        let (allocator, missing) = Allocator::open(Path::new(UDMABUF_DEVICE));
        if let Some(error) = &missing {
            eprintln!("udmabuf half skipped: {error}");
        }
        let mut checked = 0;
        for format in PixelFormat::ALL {
            for (width, height) in SIZES {
                let size = Size::new(width, height).unwrap();
                let layout = Layout::linear(format, size, StrideAlign::DEFAULT).unwrap();
                let memory = allocator.allocate(&layout).unwrap();
                let expected = u64::from(layout.buffer_size());
                assert_eq!(memory.size(), expected);
                let stat = fstat(memory.memfd()).unwrap();
                assert_eq!(u64::try_from(stat.st_size).unwrap(), expected);
                let seals = fcntl_get_seals(memory.memfd()).unwrap();
                assert!(
                    seals.contains(REQUIRED_SEALS),
                    "{format:?} {width}x{height}"
                );
                assert!(rustix::fs::ftruncate(memory.memfd(), expected * 2).is_err());
                assert!(rustix::fs::ftruncate(memory.memfd(), 0).is_err());
                assert!(rustix::fs::fcntl_add_seals(memory.memfd(), SealFlags::WRITE).is_err());
                match memory.udmabuf() {
                    Some(fd) => assert_eq!(seek(fd, SeekFrom::End(0)).unwrap(), expected),
                    None => assert!(missing.is_some()),
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 60);
    }

    /// AddBuffers gets duplicates of the same open files; the ring keeps its
    /// own descriptors.
    #[test]
    fn a_slot_buffer_duplicates_the_descriptors() {
        let _serial = crate::serial();
        let (allocator, _) = Allocator::open(Path::new(UDMABUF_DEVICE));
        let size = Size::new(1280, 720).unwrap();
        let layout = Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap();
        let memory = allocator.allocate(&layout).unwrap();
        let buffer = memory.slot_buffer(SlotId::new(3).unwrap()).unwrap();
        assert_eq!(buffer.slot.index(), 3);
        assert_eq!(buffer.udmabuf.is_some(), memory.udmabuf().is_some());
        let ours = fstat(memory.memfd()).unwrap();
        let theirs = fstat(&buffer.memfd).unwrap();
        assert_eq!((ours.st_dev, ours.st_ino), (theirs.st_dev, theirs.st_ino));
        assert_ne!(
            std::os::fd::AsRawFd::as_raw_fd(&buffer.memfd),
            std::os::fd::AsRawFd::as_raw_fd(&memory.memfd())
        );
        drop(buffer);
        assert_eq!(fstat(memory.memfd()).unwrap().st_ino, ours.st_ino);
        assert_eq!(layout.buffer_size(), 1_384_448);
    }

    /// The byte at column `col` of row `row` of plane `plane`, as the test
    /// writes it into the linear frame (padding is 0xEE).
    fn pixel(plane: usize, row: usize, col: usize) -> u8 {
        ((plane * 101 + row * 7 + col * 13) % 251) as u8
    }

    /// A frame the daemon wrote in the linear layout, moved in
    /// place to the packed one, is exactly the packed frame, for every
    /// format at every size where the two layouts differ (NV12 at
    /// 1920x1080, I420 at most sizes, the 854-wide rows, the 3852-wide
    /// full image), and a call with
    /// the same layout on both sides changes nothing.
    #[test]
    fn a_linear_frame_repacks_in_place_to_the_packed_layout() {
        let _serial = crate::serial();
        let (allocator, _) = Allocator::open(Path::new(UDMABUF_DEVICE));
        let mut moved = 0;
        for format in PixelFormat::ALL {
            for (w, h) in SIZES {
                let size = Size::new(w, h).unwrap();
                let linear = Layout::linear(format, size, StrideAlign::DEFAULT).unwrap();
                let packed = Layout::packed(format, size).unwrap();
                let end = packed.packed_size().unwrap() as usize;
                let memory = allocator.allocate(&linear).unwrap();
                let mut frame = vec![0xEE; linear.buffer_size() as usize];
                let rows_of = |index: usize| {
                    let next = packed
                        .planes()
                        .get(index + 1)
                        .map_or(end, |p| p.offset as usize);
                    (next - packed.planes()[index].offset as usize)
                        / packed.planes()[index].stride as usize
                };
                for (index, plane) in linear.planes().iter().enumerate() {
                    let row_bytes = packed.planes()[index].stride as usize;
                    for row in 0..rows_of(index) {
                        let start = plane.offset as usize + row * plane.stride as usize;
                        for col in 0..row_bytes {
                            frame[start + col] = pixel(index, row, col);
                        }
                    }
                }
                write_all_at(memory.memfd(), &frame, 0).unwrap();
                memory.repack(&linear, &packed).unwrap();
                let mut out = vec![0; end];
                read_all_at(memory.memfd(), &mut out, 0).unwrap();
                let mut expected = Vec::with_capacity(end);
                for index in 0..packed.planes().len() {
                    let row_bytes = packed.planes()[index].stride as usize;
                    for row in 0..rows_of(index) {
                        expected.extend((0..row_bytes).map(|col| pixel(index, row, col)));
                    }
                }
                assert!(out == expected, "{format:?} {w}x{h}");
                if linear != packed {
                    moved += 1;
                }
                // The same layout on both sides: nothing moves.
                memory.repack(&packed, &packed).unwrap();
                let mut again = vec![0; end];
                read_all_at(memory.memfd(), &mut again, 0).unwrap();
                assert!(again == expected, "{format:?} {w}x{h} twice");
            }
        }
        assert!(moved > 10, "{moved}");
        // A frame of another format, or into a padded layout, is refused.
        let size = Size::new(1280, 720).unwrap();
        let nv12 = Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap();
        let i420 = Layout::linear(PixelFormat::I420, size, StrideAlign::DEFAULT).unwrap();
        let memory = allocator.allocate(&i420).unwrap();
        assert!(memory
            .repack(&nv12, &Layout::packed(PixelFormat::I420, size).unwrap())
            .is_err());
        assert!(memory
            .repack(&Layout::packed(PixelFormat::I420, size).unwrap(), &i420)
            .is_err());
    }
}
