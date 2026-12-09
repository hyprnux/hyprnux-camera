//! Pixel formats and the output buffer layout (StreamOpened): one linear
//! allocation per buffer, its planes at offsets, never disjoint images.

use crate::types::{invalid, InvalidValue, LayoutKind, Size};

/// Buffer sizes and the canonical plane offsets are page multiples (udmabuf
/// needs page-sized buffers; the stack runs on x86-64).
const PAGE_BYTES: u64 = 4096;

/// An output pixel format, named on the wire by its DRM fourcc.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PixelFormat {
    /// Y plane, then interleaved CbCr at half height (DRM `NV12`).
    Nv12 = 0,
    /// Y, Cb and Cr planes, chroma halved both ways (DRM `YU12`).
    I420 = 1,
    /// Packed Y0 Cb Y1 Cr (DRM `YUYV`).
    Yuy2 = 2,
    /// Packed B G R A bytes (DRM `AR24`, ARGB8888 little-endian).
    Bgra = 3,
    /// NV12 layout with 16-bit samples, 10 significant bits (DRM `P010`).
    P010 = 4,
}

impl PixelFormat {
    /// Every format, in wire-bit order.
    pub const ALL: [Self; 5] = [Self::Nv12, Self::I420, Self::Yuy2, Self::Bgra, Self::P010];

    /// Its DRM fourcc.
    pub fn fourcc(self) -> u32 {
        let code = match self {
            Self::Nv12 => b"NV12",
            Self::I420 => b"YU12",
            Self::Yuy2 => b"YUYV",
            Self::Bgra => b"AR24",
            Self::P010 => b"P010",
        };
        u32::from_le_bytes(*code)
    }

    /// The format of a DRM fourcc, if the stack outputs it.
    pub fn from_fourcc(fourcc: u32) -> Option<Self> {
        Self::ALL.into_iter().find(|f| f.fourcc() == fourcc)
    }

    /// Its bit in a [`crate::FormatSet`].
    pub(crate) fn bit(self) -> u8 {
        1 << self as u8
    }

    /// How many planes a buffer holds.
    pub fn plane_count(self) -> usize {
        match self {
            Self::Yuy2 | Self::Bgra => 1,
            Self::Nv12 | Self::P010 => 2,
            Self::I420 => 3,
        }
    }

    /// Bytes of one row of `plane`, before stride padding (width is even).
    fn row_bytes(self, plane: usize, width: u64) -> u64 {
        match (self, plane) {
            (Self::Nv12, _) | (Self::I420, 0) => width,
            (Self::I420, _) => width / 2,
            (Self::Yuy2 | Self::P010, _) => width * 2,
            (Self::Bgra, _) => width * 4,
        }
    }

    /// Rows of `plane` (height is even).
    fn rows(self, plane: usize, height: u64) -> u64 {
        match (self, plane) {
            (Self::Nv12 | Self::I420 | Self::P010, 1..) => height / 2,
            _ => height,
        }
    }
}

/// The row alignment A of a linear layout: a power of two up to 4096. The
/// design's default is 64, with 256 as the fallback a consumer may force.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StrideAlign(u32);

impl StrideAlign {
    /// The default A.
    pub const DEFAULT: Self = Self(64);

    /// The alignment, if it is a power of two up to 4096.
    pub fn new(bytes: u32) -> Result<Self, InvalidValue> {
        if bytes.is_power_of_two() && u64::from(bytes) <= PAGE_BYTES {
            Ok(Self(bytes))
        } else {
            Err(invalid("stride alignment"))
        }
    }

    /// The alignment in bytes.
    pub fn get(self) -> u32 {
        self.0
    }
}

/// One plane of a buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Plane {
    /// Byte offset of its first row in the buffer.
    pub offset: u32,
    /// Bytes from one row to the next.
    pub stride: u32,
}

/// The layout of every buffer of a stream: format, size, planes and the
/// buffer size. Valid by construction: the plane count is the format's, each
/// stride holds its row, planes follow each other without overlap, and the
/// last ends inside the buffer, a page multiple of at most
/// [`Layout::MAX_SLOT_BYTES`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Layout {
    format: PixelFormat,
    size: Size,
    planes: [Plane; 3],
    buffer_size: u32,
}

impl Layout {
    /// The largest buffer (BGRA at 8192x8192).
    pub const MAX_SLOT_BYTES: u32 = 1 << 28;

    /// The layout these planes describe, if it is sound.
    pub fn new(
        format: PixelFormat,
        size: Size,
        planes: &[Plane],
        buffer_size: u32,
    ) -> Result<Self, InvalidValue> {
        if planes.len() != format.plane_count() {
            return Err(invalid("plane count"));
        }
        let buffer = u64::from(buffer_size);
        if buffer == 0 || buffer_size > Self::MAX_SLOT_BYTES || buffer % PAGE_BYTES != 0 {
            return Err(invalid("buffer size"));
        }
        let mut end = 0;
        for (index, plane) in planes.iter().enumerate() {
            let offset = u64::from(plane.offset);
            let stride = u64::from(plane.stride);
            if stride < format.row_bytes(index, u64::from(size.width())) || offset < end {
                return Err(invalid("plane"));
            }
            end = offset + stride * format.rows(index, u64::from(size.height()));
            if end > buffer {
                return Err(invalid("plane"));
            }
        }
        let mut stored = [Plane::default(); 3];
        stored[..planes.len()].copy_from_slice(planes);
        Ok(Self {
            format,
            size,
            planes: stored,
            buffer_size,
        })
    }

    /// The stack's linear layout: stride = align(row bytes, A), each plane at
    /// a page-aligned offset, the buffer rounded up to a page.
    pub fn linear(
        format: PixelFormat,
        size: Size,
        align: StrideAlign,
    ) -> Result<Self, InvalidValue> {
        Self::build(format, size, u64::from(align.get()), PAGE_BYTES)
    }

    /// The packed layout: each stride is its row's bytes and each plane
    /// starts where the one before ends; only the buffer is rounded up to a
    /// page. [`Layout::packed_size`] is always `Some` for it.
    pub fn packed(format: PixelFormat, size: Size) -> Result<Self, InvalidValue> {
        Self::build(format, size, 1, 1)
    }

    /// The layout of `kind` (OpenStream): [`Layout::linear`] at the default
    /// A, or [`Layout::packed`].
    pub fn of_kind(
        format: PixelFormat,
        size: Size,
        kind: LayoutKind,
    ) -> Result<Self, InvalidValue> {
        match kind {
            LayoutKind::Linear => Self::linear(format, size, StrideAlign::DEFAULT),
            LayoutKind::Packed => Self::packed(format, size),
        }
    }

    /// Strides rounded up to `align`, plane offsets to `plane_align`, the
    /// buffer to a page.
    fn build(
        format: PixelFormat,
        size: Size,
        align: u64,
        plane_align: u64,
    ) -> Result<Self, InvalidValue> {
        let round_up = |value: u64, to: u64| value.div_ceil(to) * to;
        let to_u32 = |value: u64| u32::try_from(value).map_err(|_| invalid("buffer size"));
        let mut planes = [Plane::default(); 3];
        let mut end = 0;
        for (index, plane) in planes.iter_mut().take(format.plane_count()).enumerate() {
            let offset = round_up(end, plane_align);
            let row = format.row_bytes(index, u64::from(size.width()));
            let stride = round_up(row, align);
            *plane = Plane {
                offset: to_u32(offset)?,
                stride: to_u32(stride)?,
            };
            end = offset + stride * format.rows(index, u64::from(size.height()));
        }
        let buffer_size = to_u32(round_up(end, PAGE_BYTES))?;
        Self::new(format, size, &planes[..format.plane_count()], buffer_size)
    }

    /// The pixel format.
    pub fn format(&self) -> PixelFormat {
        self.format
    }

    /// The frame size.
    pub fn size(&self) -> Size {
        self.size
    }

    /// The planes, as many as the format has.
    pub fn planes(&self) -> &[Plane] {
        &self.planes[..self.format.plane_count()]
    }

    /// Bytes of one buffer: what each memfd must hold at least.
    pub fn buffer_size(&self) -> u32 {
        self.buffer_size
    }

    /// The frame's bytes when its planes follow each other with no padding
    /// (every stride is its row's bytes, every plane starts where the one
    /// before ends): the frame a consumer reading one block as a packed
    /// frame expects. `None` when the layout pads a row or a plane.
    pub fn packed_size(&self) -> Option<u32> {
        let width = u64::from(self.size.width());
        let height = u64::from(self.size.height());
        let mut end = 0;
        for (index, plane) in self.planes().iter().enumerate() {
            let row = self.format.row_bytes(index, width);
            if u64::from(plane.offset) != end || u64::from(plane.stride) != row {
                return None;
            }
            end += row * self.format.rows(index, height);
        }
        u32::try_from(end).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nv12(width: u16, height: u16) -> Layout {
        let size = Size::new(width, height).unwrap();
        Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap()
    }

    /// The design's NV12 table (section 2, A = 64), row by row.
    #[test]
    fn linear_nv12_matches_the_design_table() {
        for (w, h, stride, uv, buffer) in [
            (640, 480, 640, 307_200, 462_848),
            (854, 480, 896, 430_080, 647_168),
            (1280, 720, 1280, 921_600, 1_384_448),
            (1920, 1080, 1920, 2_076_672, 3_117_056),
            (3856, 2176, 3904, 8_495_104, 12_742_656),
        ] {
            let layout = nv12(w, h);
            assert_eq!(layout.planes()[0], Plane { offset: 0, stride });
            assert_eq!(layout.planes()[1], Plane { offset: uv, stride });
            assert_eq!(layout.buffer_size(), buffer, "{w}x{h}");
        }
    }

    /// A layout is packed when no row and no plane is padded: NV12, P010,
    /// YUY2 and BGRA at 1280x720 are; NV12 at 1920x1080 (chroma at a page),
    /// NV12 at 854x480 (stride 896) and I420 (V at a page) are not.
    #[test]
    fn packed_size_only_without_padding() {
        let packed = |format, width, height| {
            let size = Size::new(width, height).unwrap();
            Layout::linear(format, size, StrideAlign::DEFAULT)
                .unwrap()
                .packed_size()
        };
        assert_eq!(packed(PixelFormat::Nv12, 1280, 720), Some(1_382_400));
        assert_eq!(packed(PixelFormat::Nv12, 640, 480), Some(460_800));
        assert_eq!(packed(PixelFormat::P010, 1280, 720), Some(2_764_800));
        assert_eq!(packed(PixelFormat::Yuy2, 1280, 720), Some(1_843_200));
        assert_eq!(packed(PixelFormat::Bgra, 1280, 720), Some(3_686_400));
        assert_eq!(packed(PixelFormat::Nv12, 1920, 1080), None);
        assert_eq!(packed(PixelFormat::Nv12, 854, 480), None);
        assert_eq!(packed(PixelFormat::I420, 1280, 720), None);
        assert_eq!(packed(PixelFormat::I420, 640, 480), None);
    }

    /// The packed layout (r5 finding 1: Chromium's I420 crash): every format
    /// at every size of the virtual camera is packed, with the frame's bytes
    /// as `packed_size` and the buffer rounded up to a page. I420 1280x720:
    /// U at 921600, V at 1152000, 1382400 B in 1384448.
    #[test]
    fn packed_layouts_are_packed_at_every_size() {
        let size = |w, h| Size::new(w, h).unwrap();
        let i420 = Layout::packed(PixelFormat::I420, size(1280, 720)).unwrap();
        assert_eq!(
            i420.planes(),
            &[
                Plane {
                    offset: 0,
                    stride: 1280
                },
                Plane {
                    offset: 921_600,
                    stride: 640
                },
                Plane {
                    offset: 1_152_000,
                    stride: 640
                },
            ]
        );
        assert_eq!(i420.packed_size(), Some(1_382_400));
        assert_eq!(i420.buffer_size(), 1_384_448);
        for format in PixelFormat::ALL {
            for (w, h) in [
                (1920, 1080),
                (1440, 1080),
                (854, 480),
                (640, 480),
                (320, 240),
            ] {
                let layout = Layout::of_kind(format, size(w, h), LayoutKind::Packed).unwrap();
                let bytes = layout.packed_size().unwrap();
                assert_eq!(
                    layout.buffer_size(),
                    bytes.div_ceil(4096) * 4096,
                    "{format:?} {w}x{h}"
                );
            }
            let linear = Layout::of_kind(format, size(854, 480), LayoutKind::Linear).unwrap();
            assert_eq!(
                linear,
                Layout::linear(format, size(854, 480), StrideAlign::DEFAULT).unwrap()
            );
        }
    }

    /// "P010 at full size: 25 276 416 B" (section 2).
    #[test]
    fn linear_p010_full_size_matches_the_design() {
        let size = Size::new(3856, 2176).unwrap();
        let layout = Layout::linear(PixelFormat::P010, size, StrideAlign::DEFAULT).unwrap();
        assert_eq!(layout.buffer_size(), 25_276_416);
    }

    #[test]
    fn linear_fits_every_format_at_the_largest_size_and_alignment() {
        let size = Size::new(Size::MAX_DIMENSION, Size::MAX_DIMENSION).unwrap();
        let align = StrideAlign::new(4096).unwrap();
        for format in PixelFormat::ALL {
            let layout = Layout::linear(format, size, align).unwrap();
            assert!(layout.buffer_size() <= Layout::MAX_SLOT_BYTES);
        }
    }

    #[test]
    fn unsound_layouts_are_refused() {
        let size = Size::new(640, 480).unwrap();
        let good = nv12(640, 480);
        let planes = good.planes();
        let refuse = |planes: &[Plane], buffer: u32| {
            Layout::new(PixelFormat::Nv12, size, planes, buffer).unwrap_err()
        };
        // Wrong plane count.
        assert_eq!(refuse(&planes[..1], good.buffer_size()).what, "plane count");
        // Stride shorter than a row.
        let short = [
            planes[0],
            Plane {
                offset: planes[1].offset,
                stride: 639,
            },
        ];
        assert_eq!(refuse(&short, good.buffer_size()).what, "plane");
        // Overlapping planes.
        let overlap = [
            planes[0],
            Plane {
                offset: 1,
                stride: 640,
            },
        ];
        assert_eq!(refuse(&overlap, good.buffer_size()).what, "plane");
        // Last plane past the end, one page short.
        assert_eq!(refuse(planes, good.buffer_size() - 4096).what, "plane");
        // Not a page multiple, zero, one page past the bound.
        assert_eq!(refuse(planes, good.buffer_size() + 1).what, "buffer size");
        assert_eq!(refuse(planes, 0).what, "buffer size");
        assert_eq!(
            refuse(planes, Layout::MAX_SLOT_BYTES + 4096).what,
            "buffer size"
        );
    }

    #[test]
    fn fourccs_round_trip_and_strangers_are_refused() {
        for format in PixelFormat::ALL {
            assert_eq!(PixelFormat::from_fourcc(format.fourcc()), Some(format));
        }
        assert_eq!(PixelFormat::from_fourcc(u32::from_le_bytes(*b"XR24")), None);
    }

    #[test]
    fn stride_alignment_bounds() {
        assert!(StrideAlign::new(4096).is_ok());
        assert!(StrideAlign::new(8192).is_err());
        assert!(StrideAlign::new(96).is_err());
        assert!(StrideAlign::new(0).is_err());
    }
}
