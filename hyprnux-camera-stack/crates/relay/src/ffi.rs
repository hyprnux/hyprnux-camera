//! The relay's calls into libpipewire that pipewire-rs leaves raw: the one
//! module of the relay where `unsafe` is allowed, each block with its
//! SAFETY comment. With ALLOC_BUFFERS the relay describes every buffer
//! PipeWire allocated (add_buffer), stamps its chunks and header before
//! queueing it, and dequeues the ones consumers gave back.

use std::ffi::CStr;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::ptr::{self, NonNull};

use hyprnux_camera_stack_proto::{FrameFlags, Layout, PixelFormat};
use pipewire::spa::sys as spa_sys;
use pipewire::stream::Stream;
use pipewire::sys as pw_sys;

use crate::flow::Delivery;
use crate::params::Fixed;

/// The version of the libpipewire this process runs with
/// (pw_get_library_version).
pub fn library_version() -> &'static str {
    // SAFETY: pw_get_library_version takes no argument and returns a pointer
    // to a static NUL-terminated string owned by libpipewire, valid for the
    // life of the process (pipewire/version.h).
    let version = unsafe { CStr::from_ptr(pipewire::sys::pw_get_library_version()) };
    version.to_str().unwrap_or("(not UTF-8)")
}

/// One buffer of the node's stream, as PipeWire handed it to add_buffer.
/// Valid until its remove_buffer: the glue drops every copy there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PwBuffer(NonNull<pw_sys::pw_buffer>);

impl PwBuffer {
    /// Wraps the pointer of an add_buffer callback or of a dequeue.
    pub fn new(raw: *mut pw_sys::pw_buffer) -> Option<Self> {
        NonNull::new(raw).map(Self)
    }

    /// add_buffer: the fixed format's spa_data blocks ([`Fixed::blocks`]:
    /// one for a packed MemFd frame, else one per plane), all on `fd` (the
    /// udmabuf for DmaBuf, the memfd for MemFd) over the whole buffer,
    /// readable and mappable (a MemFd follower maps a DmaBuf; §5 pass item
    /// 12). No mapping in the relay: `data` stays NULL.
    pub fn describe(self, fd: BorrowedFd<'_>, fixed: &Fixed) -> Result<(), &'static str> {
        let (kind, layout) = (fixed.data, &fixed.layout);
        // SAFETY: PipeWire passed this pw_buffer to add_buffer and keeps it
        // alive until remove_buffer; with ALLOC_BUFFERS its spa_buffer has
        // n_datas spa_data entries for the relay to fill (pipewire/stream.h),
        // and nothing else touches them during the callback.
        let datas = unsafe {
            let buffer = self.0.as_ref().buffer;
            match buffer.as_ref() {
                Some(buffer) if !buffer.datas.is_null() => {
                    std::slice::from_raw_parts_mut(buffer.datas, buffer.n_datas as usize)
                }
                _ => return Err("buffer without data"),
            }
        };
        if datas.len() != fixed.blocks() {
            return Err("block count differs from the Buffers param");
        }
        for data in datas {
            data.type_ = kind.spa_type();
            data.flags = spa_sys::SPA_DATA_FLAG_READABLE | spa_sys::SPA_DATA_FLAG_MAPPABLE;
            data.fd = i64::from(fd.as_raw_fd());
            data.mapoffset = 0;
            data.maxsize = layout.buffer_size();
            data.data = ptr::null_mut();
        }
        Ok(())
    }

    /// Before queueing: each block's chunk (offset, stride, bytes) from the
    /// daemon's layout ([`chunk`]), and the header meta (pts = sensor timestamp, seq =
    /// capture sequence, discontinuity and corruption flags; §5 "Metadata").
    pub fn stamp(self, delivery: &Delivery<'_>) {
        let frame = delivery.frame;
        let corrupt = frame.flags.contains(FrameFlags::CORRUPT);
        let layout = delivery.layout;
        // SAFETY: the buffer was dequeued by the relay and is not queued, so
        // PipeWire does not read it now; its spa_buffer, the n_datas data
        // entries with their chunks and the n_metas meta entries were set up
        // by PipeWire at add_buffer and live until remove_buffer. Each
        // pointer is checked for NULL before use, and a header meta is
        // written only when its size holds a spa_meta_header.
        unsafe {
            let Some(buffer) = self.0.as_ref().buffer.as_mut() else {
                return;
            };
            if !buffer.datas.is_null() {
                let datas = std::slice::from_raw_parts_mut(buffer.datas, buffer.n_datas as usize);
                let blocks = datas.len();
                for (index, data) in datas.iter_mut().enumerate() {
                    let (Some(chunk), Some((offset, stride, size))) =
                        (data.chunk.as_mut(), chunk(layout, blocks, index))
                    else {
                        continue;
                    };
                    chunk.offset = offset;
                    chunk.stride = i32::try_from(stride).unwrap_or(i32::MAX);
                    chunk.size = size;
                    chunk.flags = if corrupt {
                        spa_sys::SPA_CHUNK_FLAG_CORRUPTED as i32
                    } else {
                        0
                    };
                }
            }
            if !buffer.metas.is_null() {
                let metas = std::slice::from_raw_parts_mut(buffer.metas, buffer.n_metas as usize);
                let size = std::mem::size_of::<spa_sys::spa_meta_header>();
                let header = metas
                    .iter()
                    .find(|meta| {
                        meta.type_ == spa_sys::SPA_META_Header && meta.size as usize >= size
                    })
                    .and_then(|meta| meta.data.cast::<spa_sys::spa_meta_header>().as_mut());
                if let Some(header) = header {
                    let mut flags = 0;
                    if delivery.discontinuity {
                        flags |= spa_sys::SPA_META_HEADER_FLAG_DISCONT;
                    }
                    if corrupt {
                        flags |= spa_sys::SPA_META_HEADER_FLAG_CORRUPTED;
                    }
                    header.flags = flags;
                    header.offset = 0;
                    header.pts = i64::try_from(frame.timestamp_ns).unwrap_or(i64::MAX);
                    header.dts_offset = 0;
                    header.seq = frame.sequence;
                }
            }
        }
    }
}

/// The chunk (offset, stride, bytes) of block `index` of a buffer with
/// `blocks` blocks: one block per plane, each over its plane; or one block
/// holding a multi-plane frame, from the first plane to the end of the last,
/// with the first plane's stride. `None` past the last block.
fn chunk(layout: &Layout, blocks: usize, index: usize) -> Option<(u32, u32, u32)> {
    let planes = layout.planes();
    let height = u32::from(layout.size().height());
    let bytes = |plane: usize| {
        let rows = plane_rows(layout.format(), plane, height);
        planes[plane].stride.saturating_mul(rows)
    };
    if blocks == 1 {
        let (first, last) = (planes.first()?, planes.len() - 1);
        let end = planes[last].offset.saturating_add(bytes(last));
        return (index == 0).then(|| (first.offset, first.stride, end - first.offset));
    }
    let plane = planes.get(index)?;
    Some((plane.offset, plane.stride, bytes(index)))
}

/// Rows of `plane`: chroma planes of the 4:2:0 formats have half the rows.
fn plane_rows(format: PixelFormat, plane: usize, height: u32) -> u32 {
    match (format, plane) {
        (PixelFormat::Nv12 | PixelFormat::I420 | PixelFormat::P010, 1..) => height / 2,
        _ => height,
    }
}

/// The next buffer consumers gave back, if any (never blocks).
pub fn dequeue(stream: &Stream) -> Option<PwBuffer> {
    // SAFETY: `stream` is a live stream; pw_stream_dequeue_buffer returns
    // one of its buffers or NULL, and touches nothing the relay holds.
    PwBuffer::new(unsafe { stream.dequeue_raw_buffer() })
}

/// Hands `buffer` to the graph.
pub fn queue(stream: &Stream, buffer: PwBuffer) {
    // SAFETY: `buffer` belongs to `stream` (added by it, not removed since:
    // the glue drops its copies at remove_buffer) and the relay holds it:
    // the flow queues a ring buffer only after it came back by dequeue.
    unsafe { stream.queue_raw_buffer(buffer.0.as_ptr()) }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunk sizes cover each plane exactly: rows times stride, chroma
    /// halved for the 4:2:0 formats.
    #[test]
    fn plane_rows_follow_the_formats() {
        assert_eq!(plane_rows(PixelFormat::Nv12, 0, 720), 720);
        assert_eq!(plane_rows(PixelFormat::Nv12, 1, 720), 360);
        assert_eq!(plane_rows(PixelFormat::I420, 2, 720), 360);
        assert_eq!(plane_rows(PixelFormat::P010, 1, 1080), 540);
        assert_eq!(plane_rows(PixelFormat::Yuy2, 0, 720), 720);
        assert_eq!(plane_rows(PixelFormat::Bgra, 0, 240), 240);
    }

    /// F2: one block carries the whole packed frame (NV12 1280x720: the
    /// 1382400 bytes libwebrtc expects, not the 921600 of the luma plane);
    /// per-plane blocks keep each plane's own chunk.
    #[test]
    fn chunks_cover_the_frame_or_each_plane() {
        use hyprnux_camera_stack_proto::{Size, StrideAlign};
        let layout = |format| {
            let size = Size::new(1280, 720).unwrap();
            Layout::linear(format, size, StrideAlign::DEFAULT).unwrap()
        };
        let nv12 = layout(PixelFormat::Nv12);
        assert_eq!(chunk(&nv12, 1, 0), Some((0, 1280, 1_382_400)));
        assert_eq!(chunk(&nv12, 1, 1), None);
        assert_eq!(chunk(&nv12, 2, 0), Some((0, 1280, 921_600)));
        assert_eq!(chunk(&nv12, 2, 1), Some((921_600, 1280, 460_800)));
        assert_eq!(chunk(&nv12, 2, 2), None);
        let yuy2 = layout(PixelFormat::Yuy2);
        assert_eq!(chunk(&yuy2, 1, 0), Some((0, 2560, 1_843_200)));
        let i420 = layout(PixelFormat::I420);
        assert_eq!(
            chunk(&i420, 3, 2),
            Some((i420.planes()[2].offset, 640, 230_400))
        );
        for format in PixelFormat::ALL {
            let layout = layout(format);
            if let Some(packed) = layout.packed_size() {
                assert_eq!(chunk(&layout, 1, 0).map(|c| c.2), Some(packed));
            }
        }
    }
}
