//! The output buffer layouts (design, "Buffers at both ends", Output).
//!
//! One allocation per buffer, planes at offsets inside it, never one image
//! per plane: the relay allocates one sealed memfd per slot and wraps it in
//! one udmabuf, so a consumer gets the same pages as DmaBuf or MemFd.
//!
//! Each plane's stride is `align(width × bytes per sample, A)`, `A` = 64 by
//! default and 256 as the fallback some consumers need; the layout carries
//! `A`, so the kernels never change with it. Every plane after the first
//! starts on a 4096-byte page, and the buffer is a whole number of pages, so
//! the memfd size the relay truncates to is the layout's size.
//!
//! [`OutputLayout::compare`] is P1's judge for the output stages: two
//! buffers of one layout compared pixel by pixel in codes, under
//! [`OutputTolerance::p1`].

use serde::Serialize;

/// The page every plane after the first starts on, and the buffer rounds to.
pub const PAGE: u64 = 4096;

/// The output pixel formats the ISP pass writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum OutputFormat {
    /// 8-bit Y plane, then interleaved CbCr at half width and half height
    /// (the default).
    Nv12,
    /// 8-bit Y, Cb and Cr planes, chroma at half width and half height.
    I420,
    /// 8-bit B, G, R, A per pixel, one plane.
    Bgra,
    /// 8-bit Y0 Cb Y1 Cr per pixel pair, one plane (4:2:2, chroma averaged
    /// horizontally only).
    Yuy2,
    /// 10 bits in the high bits of 16-bit little-endian words: a Y plane,
    /// then interleaved CbCr at half width and half height.
    P010,
}

impl OutputFormat {
    /// The format's number in the parameter block.
    pub fn code(self) -> u32 {
        use crate::abi::format;
        match self {
            Self::Nv12 => format::NV12,
            Self::I420 => format::I420,
            Self::Bgra => format::BGRA,
            Self::Yuy2 => format::YUY2,
            Self::P010 => format::P010,
        }
    }
}

/// The row alignment `A` of every plane's stride: a power of two from 4 to
/// 4096 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RowAlign(u32);

impl RowAlign {
    /// The default: 64 bytes.
    pub const DEFAULT: RowAlign = RowAlign(64);
    /// The fallback when a consumer needs it: 256 bytes.
    pub const FALLBACK: RowAlign = RowAlign(256);

    /// Refuses a value that is not a power of two in 4..=4096.
    pub fn new(bytes: u32) -> Result<RowAlign, OutputError> {
        if !bytes.is_power_of_two() || !(4..=4096).contains(&bytes) {
            return Err(OutputError::Align(bytes));
        }
        Ok(RowAlign(bytes))
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

impl Default for RowAlign {
    fn default() -> RowAlign {
        RowAlign::DEFAULT
    }
}

/// One plane inside the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PlaneLayout {
    /// Bytes from the start of the buffer.
    pub offset: u64,
    /// Bytes from one row to the next.
    pub stride: u32,
    /// Bytes of a row that hold samples (the rest is padding).
    pub row_bytes: u32,
    pub rows: u32,
}

impl PlaneLayout {
    /// Bytes from the plane's start to the end of its last row's stride.
    pub fn size(&self) -> u64 {
        u64::from(self.stride) * u64::from(self.rows)
    }

    pub fn end(&self) -> u64 {
        self.offset + self.size()
    }
}

/// A validated output buffer layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct OutputLayout {
    format: OutputFormat,
    width: u32,
    height: u32,
    align: RowAlign,
    planes: Vec<PlaneLayout>,
    size: u64,
}

/// An output size or alignment the kernels cannot write.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum OutputError {
    #[error("row alignment {0} is not a power of two from 4 to 4096 bytes")]
    Align(u32),
    #[error("an output of {width}x{height} is empty, odd or beyond 32767 per side")]
    Size { width: u32, height: u32 },
    #[error("a buffer of {0} bytes is beyond the kernels' 32-bit byte addresses")]
    TooLarge(u64),
    #[error("a {format:?} buffer needs {need} bytes; the two given hold {left} and {right}")]
    Short {
        format: OutputFormat,
        need: u64,
        left: usize,
        right: usize,
    },
}

/// P1's tolerance on output codes (design, stage 1 gates): float outputs
/// within 1/255 on at least 99.9 % of pixels and within 2/255 everywhere;
/// P010 within 2/1023 on at least 99.9 %. The design gives P010 no maximum,
/// so it takes the 8-bit maximum at its own scale, `⌊2/255 · 1023⌋` = 8
/// codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OutputTolerance {
    /// Codes a pixel may differ by and still count as near.
    pub near: u32,
    /// Codes no pixel may differ by more than.
    pub max: u32,
}

impl OutputTolerance {
    /// P1's tolerance for `format`.
    pub fn p1(format: OutputFormat) -> OutputTolerance {
        match format {
            OutputFormat::P010 => OutputTolerance { near: 2, max: 8 },
            OutputFormat::Nv12 | OutputFormat::I420 | OutputFormat::Bgra | OutputFormat::Yuy2 => {
                OutputTolerance { near: 1, max: 2 }
            }
        }
    }
}

/// Two output buffers compared pixel by pixel. A pixel's difference is the
/// largest over the codes it reads: its Y and its cell's (or pair's) Cb and
/// Cr, or its B, G, R and A.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OutputComparison {
    pub tolerance: OutputTolerance,
    pub pixels: u64,
    /// Pixels more than `tolerance.near` codes apart.
    pub far: u64,
    /// The largest difference, in codes.
    pub max_diff: u32,
    /// The first pixel `(x, y)` in raster order with that difference, when
    /// it is not 0.
    pub worst: Option<(u32, u32)>,
}

impl OutputComparison {
    /// At least 99.9 % of the pixels near and none beyond the maximum; a
    /// comparison of no pixels never passes.
    pub fn passes(&self) -> bool {
        self.pixels > 0
            && self.far.saturating_mul(1000) <= self.pixels
            && self.max_diff <= self.tolerance.max
    }
}

fn align_up(value: u64, to: u64) -> u64 {
    value.div_ceil(to) * to
}

impl OutputLayout {
    /// The layout of a `width` × `height` buffer in `format`. Both sides must
    /// be even: the planner only makes even outputs and every chroma format
    /// pairs pixels.
    pub fn new(
        format: OutputFormat,
        width: u32,
        height: u32,
        align: RowAlign,
    ) -> Result<OutputLayout, OutputError> {
        let side_ok = |v: u32| (2..=32_766).contains(&v) && v.is_multiple_of(2);
        if !side_ok(width) || !side_ok(height) {
            return Err(OutputError::Size { width, height });
        }
        let a = u64::from(align.get());
        let row = |bytes: u64| -> (u32, u32) {
            // Sides are below 2^15 and samples at most 4 bytes: both fit u32.
            (align_up(bytes, a) as u32, bytes as u32)
        };
        let w = u64::from(width);
        let mut planes = Vec::with_capacity(3);
        let mut push = |row_bytes: u64, rows: u32| {
            let offset = planes
                .last()
                .map_or(0, |p: &PlaneLayout| align_up(p.end(), PAGE));
            let (stride, row_bytes) = row(row_bytes);
            planes.push(PlaneLayout {
                offset,
                stride,
                row_bytes,
                rows,
            });
        };
        match format {
            OutputFormat::Nv12 => {
                push(w, height);
                push(w, height / 2);
            }
            OutputFormat::I420 => {
                push(w, height);
                push(w / 2, height / 2);
                push(w / 2, height / 2);
            }
            OutputFormat::Bgra => push(4 * w, height),
            OutputFormat::Yuy2 => push(2 * w, height),
            OutputFormat::P010 => {
                push(2 * w, height);
                push(2 * w, height / 2);
            }
        }
        let size = align_up(planes.last().map_or(0, PlaneLayout::end), PAGE);
        if size > u64::from(u32::MAX) {
            return Err(OutputError::TooLarge(size));
        }
        Ok(OutputLayout {
            format,
            width,
            height,
            align,
            planes,
            size,
        })
    }

    pub fn format(&self) -> OutputFormat {
        self.format
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn align(&self) -> RowAlign {
        self.align
    }

    /// The planes in order: Y then CbCr (NV12, P010), Y, Cb, Cr (I420), or
    /// the single packed plane (BGRA, YUY2).
    pub fn planes(&self) -> &[PlaneLayout] {
        &self.planes
    }

    /// The bytes one buffer takes: the last plane's end, rounded to a page.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// The bytes a ring of `slots` buffers takes.
    pub fn ring_bytes(&self, slots: u32) -> u64 {
        self.size * u64::from(slots)
    }

    /// One stored code: sample `sample` of row `row` of plane `plane`
    /// (P010's 10 bits from the top of its little-endian word, so the low
    /// six bits are not part of the code).
    fn code(&self, buf: &[u8], plane: usize, row: u32, sample: u32) -> u32 {
        let p = &self.planes[plane];
        let at = p.offset as usize + row as usize * p.stride as usize;
        match self.format {
            OutputFormat::P010 => {
                let i = at + 2 * sample as usize;
                u32::from(u16::from_le_bytes([buf[i], buf[i + 1]]) >> 6)
            }
            OutputFormat::Nv12 | OutputFormat::I420 | OutputFormat::Bgra | OutputFormat::Yuy2 => {
                u32::from(buf[at + sample as usize])
            }
        }
    }

    /// Compares two buffers of this layout under [`OutputTolerance::p1`];
    /// row padding and the page tail are not compared. Refuses a buffer
    /// shorter than the layout.
    pub fn compare(&self, left: &[u8], right: &[u8]) -> Result<OutputComparison, OutputError> {
        let need = self.size;
        if (left.len() as u64) < need || (right.len() as u64) < need {
            return Err(OutputError::Short {
                format: self.format,
                need,
                left: left.len(),
                right: right.len(),
            });
        }
        let mut c = OutputComparison {
            tolerance: OutputTolerance::p1(self.format),
            pixels: 0,
            far: 0,
            max_diff: 0,
            worst: None,
        };
        for y in 0..self.height {
            for x in 0..self.width {
                let (row, pair) = (y / 2, x / 2);
                // (plane, row, sample) of each code the pixel reads; the
                // three-code formats repeat their Y.
                let taps: [(usize, u32, u32); 4] = match self.format {
                    OutputFormat::Nv12 | OutputFormat::P010 => [
                        (0, y, x),
                        (1, row, 2 * pair),
                        (1, row, 2 * pair + 1),
                        (0, y, x),
                    ],
                    OutputFormat::I420 => [(0, y, x), (1, row, pair), (2, row, pair), (0, y, x)],
                    OutputFormat::Bgra => [
                        (0, y, 4 * x),
                        (0, y, 4 * x + 1),
                        (0, y, 4 * x + 2),
                        (0, y, 4 * x + 3),
                    ],
                    OutputFormat::Yuy2 => [
                        (0, y, 2 * x),
                        (0, y, 4 * pair + 1),
                        (0, y, 4 * pair + 3),
                        (0, y, 2 * x),
                    ],
                };
                let diff = taps.iter().fold(0, |d, &(p, r, s)| {
                    d.max(self.code(left, p, r, s).abs_diff(self.code(right, p, r, s)))
                });
                c.pixels += 1;
                if diff > c.tolerance.near {
                    c.far += 1;
                }
                if diff > c.max_diff {
                    c.max_diff = diff;
                    c.worst = Some((x, y));
                }
            }
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The design's NV12 table at A = 64: size, stride, UV offset, buffer,
    /// ring of 4.
    #[test]
    fn nv12_matches_the_design_table() {
        let table = [
            (640, 480, 640, 307_200, 462_848, 1_851_392),
            (854, 480, 896, 430_080, 647_168, 2_588_672),
            (1280, 720, 1280, 921_600, 1_384_448, 5_537_792),
            (1920, 1080, 1920, 2_076_672, 3_117_056, 12_468_224),
            (3856, 2176, 3904, 8_495_104, 12_742_656, 50_970_624),
        ];
        for (w, h, stride, uv, buffer, ring) in table {
            let l = OutputLayout::new(OutputFormat::Nv12, w, h, RowAlign::DEFAULT).unwrap();
            let [y_plane, uv_plane] = l.planes() else {
                panic!("NV12 has two planes");
            };
            assert_eq!(y_plane.stride, stride, "{w}x{h}");
            assert_eq!(y_plane.offset, 0);
            assert_eq!(uv_plane.stride, stride, "{w}x{h}");
            assert_eq!(uv_plane.offset, uv, "{w}x{h}");
            assert_eq!(uv_plane.rows, h / 2);
            assert_eq!(l.size(), buffer, "{w}x{h}");
            assert_eq!(l.ring_bytes(4), ring, "{w}x{h}");
        }
    }

    #[test]
    fn p010_at_full_size_matches_the_design() {
        let l = OutputLayout::new(OutputFormat::P010, 3856, 2176, RowAlign::DEFAULT).unwrap();
        assert_eq!(l.size(), 25_276_416);
        assert_eq!(l.planes()[0].stride, 7744);
        assert_eq!(l.planes()[1].offset, 16_850_944);
    }

    #[test]
    fn other_formats_place_their_planes() {
        let i420 = OutputLayout::new(OutputFormat::I420, 854, 480, RowAlign::DEFAULT).unwrap();
        let p = i420.planes();
        assert_eq!(p.len(), 3);
        assert_eq!((p[0].stride, p[1].stride, p[2].stride), (896, 448, 448));
        assert_eq!(p[1].offset, 430_080);
        assert_eq!(p[2].offset, 430_080 + 110_592);
        assert!(p.iter().skip(1).all(|plane| plane.offset % PAGE == 0));
        let bgra = OutputLayout::new(OutputFormat::Bgra, 854, 480, RowAlign::FALLBACK).unwrap();
        assert_eq!(bgra.planes()[0].stride, 3584);
        assert_eq!(bgra.planes()[0].row_bytes, 3416);
        let yuy2 = OutputLayout::new(OutputFormat::Yuy2, 1920, 1080, RowAlign::DEFAULT).unwrap();
        assert_eq!(yuy2.planes()[0].stride, 3840);
        assert_eq!(yuy2.size(), 4_149_248);
    }

    #[test]
    fn the_fallback_alignment_widens_strides() {
        let l = OutputLayout::new(OutputFormat::Nv12, 854, 480, RowAlign::FALLBACK).unwrap();
        assert_eq!(l.planes()[0].stride, 1024);
    }

    fn small(format: OutputFormat) -> (OutputLayout, Vec<u8>) {
        let l = OutputLayout::new(format, 64, 32, RowAlign::DEFAULT).unwrap();
        let buf = vec![128u8; l.size() as usize];
        (l, buf)
    }

    #[test]
    fn identical_buffers_compare_equal_and_nothing_never_passes() {
        use OutputFormat::*;
        for format in [Nv12, I420, Bgra, Yuy2, P010] {
            let (l, _) = small(format);
            let a: Vec<u8> = (0..l.size()).map(|i| (i * 7 % 251) as u8).collect();
            let c = l.compare(&a, &a).unwrap();
            assert_eq!(
                (c.pixels, c.far, c.max_diff, c.worst),
                (64 * 32, 0, 0, None)
            );
            assert!(c.passes(), "{format:?}");
        }
        let empty = OutputComparison {
            tolerance: OutputTolerance::p1(Nv12),
            pixels: 0,
            far: 0,
            max_diff: 0,
            worst: None,
        };
        assert!(!empty.passes());
    }

    #[test]
    fn p1_allows_a_thousandth_of_the_pixels_beyond_one_code() {
        // 64x32 = 2048 pixels: 2 may be far (2·1000 <= 2048), 3 may not.
        let (l, a) = small(OutputFormat::Nv12);
        let mut b = a.clone();
        // The Y plane's stride is 64: every Y one code up is near.
        for v in &mut b[..64 * 32] {
            *v += 1;
        }
        let near = l.compare(&a, &b).unwrap();
        assert_eq!((near.far, near.max_diff), (0, 1));
        assert!(near.passes());
        b[0] = 130;
        b[5] = 130;
        let two = l.compare(&a, &b).unwrap();
        assert_eq!((two.far, two.max_diff, two.worst), (2, 2, Some((0, 0))));
        assert!(two.passes());
        b[64 * 31 + 63] = 130;
        let three = l.compare(&a, &b).unwrap();
        assert_eq!(three.far, 3);
        assert!(!three.passes());
    }

    #[test]
    fn a_chroma_code_reaches_every_pixel_that_reads_it() {
        let (l, a) = small(OutputFormat::Nv12);
        let mut b = a.clone();
        let uv = l.planes()[1];
        // Cr of cell (1, 2), byte 2·1 + 1 of CbCr row 2: pixels x 2..=3,
        // y 4..=5.
        b[(uv.offset + 2 * u64::from(uv.stride)) as usize + 3] = 131;
        let c = l.compare(&a, &b).unwrap();
        assert_eq!((c.far, c.max_diff, c.worst), (4, 3, Some((2, 4))));
        assert!(!c.passes());
        // YUY2: the pair's Cb (byte 1) reaches pixels 0 and 1, its Y1
        // (byte 2) pixel 1 only.
        let (l, a) = small(OutputFormat::Yuy2);
        let mut b = a.clone();
        b[1] = 130;
        assert_eq!(l.compare(&a, &b).unwrap().far, 2);
        let mut b = a.clone();
        b[2] = 130;
        let c = l.compare(&a, &b).unwrap();
        assert_eq!((c.far, c.worst), (1, Some((1, 0))));
    }

    #[test]
    fn p010_compares_ten_bit_codes() {
        let (l, _) = small(OutputFormat::P010);
        let word = |code: u16| (code << 6).to_le_bytes();
        let mut a = vec![0u8; l.size() as usize];
        a[..2].copy_from_slice(&word(500));
        let mut b = a.clone();
        b[..2].copy_from_slice(&word(502));
        let c = l.compare(&a, &b).unwrap();
        assert_eq!((c.far, c.max_diff), (0, 2));
        assert!(c.passes());
        b[..2].copy_from_slice(&((500u16 << 6) | 0x3f).to_le_bytes());
        assert_eq!(l.compare(&a, &b).unwrap().max_diff, 0);
        b[..2].copy_from_slice(&word(509));
        let c = l.compare(&a, &b).unwrap();
        assert_eq!((c.far, c.max_diff), (1, 9));
        assert!(!c.passes());
    }

    #[test]
    fn short_buffers_are_refused() {
        let (l, a) = small(OutputFormat::Bgra);
        assert!(matches!(
            l.compare(&a, &a[1..]),
            Err(OutputError::Short { .. })
        ));
    }

    #[test]
    fn bad_sizes_and_alignments_are_refused() {
        assert!(RowAlign::new(48).is_err());
        assert!(RowAlign::new(2).is_err());
        assert_eq!(RowAlign::new(128).unwrap().get(), 128);
        for (w, h) in [(0, 480), (641, 480), (640, 481), (40_000, 2)] {
            assert!(matches!(
                OutputLayout::new(OutputFormat::Nv12, w, h, RowAlign::DEFAULT),
                Err(OutputError::Size { .. })
            ));
        }
    }
}
