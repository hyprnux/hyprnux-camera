//! The `virtual` pipeline: a camera with no device, whose frames are a test
//! pattern written straight into the relay's buffers.
//!
//! The pattern is eight vertical gray bars with neutral chroma, painted once
//! per buffer when the relay hands it over, and a solid stamp at x 0, y 0,
//! [`STAMP_WIDTH`] pixels wide over the full height, repainted every frame:
//! its gray level (the luma in YUV formats) is `k × 256 / 8 + 16`, `k` being
//! the frame's sequence number modulo 8, so a consumer checks each stamp
//! against its presentation time. Only the stamp changes from frame to
//! frame, so a frame costs one block of rows, not a whole buffer.

use std::ops::Range;

use hyprnux_camera_stack_proto::{
    CameraId, CameraInfo, CameraKind, FormatSet, Fraction, FrameRateRange, InvalidValue, Layout,
    Location, PixelFormat, Size, SizeList,
};

/// The stamp's width in pixels.
pub const STAMP_WIDTH: usize = 64;

/// The virtual camera's id.
pub const CAMERA_ID: &str = "virtual-0";

/// The bars' gray levels, left to right (video-range luma).
const BAR_LEVELS: [u8; 8] = [235, 204, 173, 142, 110, 79, 48, 16];

/// Neutral chroma, 8-bit.
const NEUTRAL: u8 = 128;

/// The sizes the camera offers, largest first: the design's ladder
/// (section 5) and the output table's (section 2), from 320x240 to
/// 1920x1080 (the pattern is painted on the CPU; the relay itself has no
/// upper bound now). The same list as proto's
/// `testing::virtual_camera()`.
const SIZES: [(u16, u16); 10] = [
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

/// The virtual camera: every output format, the sizes above, 1 to 200/7
/// frames per second.
pub fn camera() -> Result<CameraInfo, InvalidValue> {
    let sizes = SIZES
        .into_iter()
        .map(|(width, height)| Size::new(width, height))
        .collect::<Result<_, _>>()?;
    Ok(CameraInfo {
        id: CameraId::new(CAMERA_ID)?,
        kind: CameraKind::Color,
        location: Location::External,
        formats: FormatSet::of(&PixelFormat::ALL)?,
        sizes: SizeList::new(sizes)?,
        rates: FrameRateRange::new(Fraction::new(1, 1)?, Fraction::new(200, 7)?)?,
        // A pattern: no sensor, no sensor file.
        sensor: None,
    })
}

/// The stamp's gray level for frame `sequence`.
pub fn stamp_level(sequence: u64) -> u8 {
    // (sequence mod 8) × 32 + 16 ≤ 240: always fits a byte.
    ((sequence % 8) * 32 + 16) as u8
}

/// The pattern for one stream layout.
#[derive(Clone, Copy, Debug)]
pub struct Pattern {
    layout: Layout,
}

impl Pattern {
    pub fn new(layout: Layout) -> Self {
        Self { layout }
    }

    /// Bytes per pixel of plane 0.
    fn pixel_bytes(&self) -> usize {
        match self.layout.format() {
            PixelFormat::Nv12 | PixelFormat::I420 => 1,
            PixelFormat::Yuy2 | PixelFormat::P010 => 2,
            PixelFormat::Bgra => 4,
        }
    }

    fn width(&self) -> usize {
        usize::from(self.layout.size().width())
    }

    fn height(&self) -> usize {
        usize::from(self.layout.size().height())
    }

    /// The byte range of row `y` of `plane`, `bytes` long from its start.
    fn row(&self, plane: usize, y: usize, bytes: usize) -> Range<usize> {
        let plane = self.layout.planes()[plane];
        let start = plane.offset as usize + y * plane.stride as usize;
        start..start + bytes
    }

    /// Paints `level` gray over `pixels` (a run of plane 0's row, whole
    /// pixels; an even count in YUY2).
    fn paint_gray(&self, pixels: &mut [u8], level: u8) {
        match self.layout.format() {
            PixelFormat::Nv12 | PixelFormat::I420 => pixels.fill(level),
            PixelFormat::Yuy2 => pixels.as_chunks_mut::<2>().0.fill([level, NEUTRAL]),
            // 10 significant bits in the high bits of a little-endian u16.
            PixelFormat::P010 => pixels.as_chunks_mut::<2>().0.fill([0, level]),
            PixelFormat::Bgra => pixels
                .as_chunks_mut::<4>()
                .0
                .fill([level, level, level, 255]),
        }
    }

    /// The whole frame: bars on plane 0, neutral chroma planes. Run once per
    /// buffer; `buffer` is at least the layout's size.
    pub fn paint_background(&self, buffer: &mut [u8]) {
        let (width, height, bytes) = (self.width(), self.height(), self.pixel_bytes());
        for y in 0..height {
            let row = &mut buffer[self.row(0, y, width * bytes)];
            for (bar, level) in BAR_LEVELS.into_iter().enumerate() {
                // Even pixel edges, so a YUY2 pair never straddles two bars.
                let from = (bar * width / 8) & !1;
                let to = ((bar + 1) * width / 8) & !1;
                self.paint_gray(&mut row[from * bytes..to * bytes], level);
            }
        }
        let chroma_rows = height / 2;
        match self.layout.format() {
            PixelFormat::Nv12 => self.fill_rows(buffer, 1, chroma_rows, width, &[NEUTRAL]),
            PixelFormat::I420 => {
                self.fill_rows(buffer, 1, chroma_rows, width / 2, &[NEUTRAL]);
                self.fill_rows(buffer, 2, chroma_rows, width / 2, &[NEUTRAL]);
            }
            PixelFormat::P010 => self.fill_rows(buffer, 1, chroma_rows, width * 2, &[0, NEUTRAL]),
            PixelFormat::Yuy2 | PixelFormat::Bgra => {}
        }
    }

    fn fill_rows(&self, buffer: &mut [u8], plane: usize, rows: usize, bytes: usize, unit: &[u8]) {
        for y in 0..rows {
            buffer[self.row(plane, y, bytes)]
                .chunks_exact_mut(unit.len())
                .for_each(|chunk| chunk.copy_from_slice(unit));
        }
    }

    /// The stamp of `level` (from [`stamp_level`]); its chroma is the
    /// background's, already neutral.
    pub fn paint_stamp(&self, buffer: &mut [u8], level: u8) {
        for range in self.stamp_rows() {
            self.paint_gray(&mut buffer[range], level);
        }
    }

    /// The byte ranges the stamp covers, one per row: what a frame writes,
    /// and so what the cache write-back covers.
    pub fn stamp_rows(&self) -> impl Iterator<Item = Range<usize>> + '_ {
        let bytes = STAMP_WIDTH * self.pixel_bytes();
        (0..self.height()).map(move |y| self.row(0, y, bytes))
    }

    /// The level of the stamp in `buffer` if every byte of it says the
    /// same level, `None` if it is torn (two levels) or not a stamp. For
    /// the tests; reads the stamp rows only.
    #[cfg(test)]
    pub fn read_stamp(&self, buffer: &[u8]) -> Option<u8> {
        let first = buffer[self.row(0, 0, 4)].to_vec();
        let level = match self.layout.format() {
            PixelFormat::P010 => first[1],
            _ => first[0],
        };
        let mut expected = vec![0; STAMP_WIDTH * self.pixel_bytes()];
        self.paint_gray(&mut expected, level);
        self.stamp_rows()
            .all(|range| buffer[range] == expected[..])
            .then_some(level)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_proto::StrideAlign;

    fn layout(format: PixelFormat, width: u16, height: u16) -> Layout {
        Layout::linear(
            format,
            Size::new(width, height).unwrap(),
            StrideAlign::DEFAULT,
        )
        .unwrap()
    }

    #[test]
    fn levels_follow_the_sequence() {
        let levels: Vec<u8> = (0..9).map(stamp_level).collect();
        assert_eq!(levels, [16, 48, 80, 112, 144, 176, 208, 240, 16]);
    }

    #[test]
    fn the_camera_offers_every_format_and_the_default_size() {
        let camera = camera().unwrap();
        for format in PixelFormat::ALL {
            assert!(camera.formats.contains(format));
        }
        assert!(camera
            .sizes
            .as_slice()
            .contains(&Size::new(1280, 720).unwrap()));
        assert_eq!(camera.rates.max(), Fraction::new(200, 7).unwrap());
    }

    /// The section 2 table at A = 64, NV12.
    #[test]
    fn layouts_match_the_design_table() {
        for (width, height, stride, uv, buffer) in [
            (640, 480, 640, 307_200, 462_848),
            (854, 480, 896, 430_080, 647_168),
            (1280, 720, 1280, 921_600, 1_384_448),
            (1920, 1080, 1920, 2_076_672, 3_117_056),
            (3856, 2176, 3904, 8_495_104, 12_742_656),
        ] {
            let layout = layout(PixelFormat::Nv12, width, height);
            assert_eq!(layout.planes()[0].stride, stride);
            assert_eq!(layout.planes()[1].offset, uv);
            assert_eq!(layout.buffer_size(), buffer);
        }
    }

    #[test]
    fn every_format_and_size_takes_its_stamp_whole() {
        let camera = camera().unwrap();
        for format in PixelFormat::ALL {
            for &size in camera.sizes.as_slice() {
                let layout = layout(format, size.width(), size.height());
                let pattern = Pattern::new(layout);
                let mut buffer = vec![0u8; layout.buffer_size() as usize];
                pattern.paint_background(&mut buffer);
                for sequence in [0, 5] {
                    let level = stamp_level(sequence);
                    pattern.paint_stamp(&mut buffer, level);
                    assert_eq!(
                        pattern.read_stamp(&buffer),
                        Some(level),
                        "{format:?} {size:?}"
                    );
                }
                // A torn stamp (its last row from another frame) is caught.
                let last = pattern.stamp_rows().last().unwrap();
                pattern.paint_gray(&mut buffer[last], stamp_level(1));
                assert_eq!(pattern.read_stamp(&buffer), None, "{format:?} {size:?}");
            }
        }
    }

    #[test]
    fn nv12_bytes_are_as_specified() {
        let layout = layout(PixelFormat::Nv12, 1280, 720);
        let pattern = Pattern::new(layout);
        let mut buffer = vec![0u8; layout.buffer_size() as usize];
        pattern.paint_background(&mut buffer);
        pattern.paint_stamp(&mut buffer, stamp_level(3));
        // Stamp 64x720 of luma 112, then the first bar.
        assert!(buffer[..64].iter().all(|&byte| byte == 112));
        assert_eq!(buffer[64], 235);
        let last_row = 719 * 1280;
        assert!(buffer[last_row..last_row + 64]
            .iter()
            .all(|&byte| byte == 112));
        assert_eq!(buffer[last_row + 1279], 16);
        // Chroma neutral everywhere.
        assert!(buffer[921_600..921_600 + 1280 * 360]
            .iter()
            .all(|&byte| byte == 128));
    }

    /// The daemon's camera is the one the fakes offer: one list of formats
    /// and sizes for the daemon, proto's fakes and the relay's tests.
    #[test]
    fn the_camera_is_the_fakes_camera() {
        let fakes = hyprnux_camera_stack_proto::testing::virtual_camera().unwrap();
        assert_eq!(camera().unwrap(), fakes);
    }
}
