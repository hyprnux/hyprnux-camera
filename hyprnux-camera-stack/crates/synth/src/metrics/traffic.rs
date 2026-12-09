//! Bytes per frame: what one fused ISP pass reads and writes.
//!
//! The model is the design's: the packed raw frame (stride × rows), the
//! static defect bitmap (1 bit per sensor pixel, rows of whole u32 words),
//! the temporal state read and written once each at 3.25 bytes per output
//! pixel (the design's 6.7 MB at 1080p), and the output's payload (its
//! planes' rows without padding). Statistics and parameter buffers are
//! under a megabyte and left out, as the design leaves them out.

use serde::Serialize;

use super::decode::ImageLayout;
use crate::packing::RawLayout;

/// Temporal state per output pixel, in quarter bytes (3.25 bytes).
pub const TEMPORAL_QUARTER_BYTES_PER_PIXEL: usize = 13;

/// One frame's traffic, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Traffic {
    pub raw_read: usize,
    pub defect_bitmap_read: usize,
    pub temporal_read: usize,
    pub temporal_write: usize,
    pub output_write: usize,
    /// The output buffer, padding included.
    pub output_buffer: usize,
    pub total: usize,
}

/// The defect bitmap of a `width` × `height` sensor.
pub fn defect_bitmap_bytes(width: usize, height: usize) -> usize {
    width.div_ceil(32) * 4 * height
}

/// The traffic of a frame read from `raw` into `output`, with or without
/// the temporal stage.
pub fn frame_traffic(raw: &RawLayout, output: &ImageLayout, temporal: bool) -> Traffic {
    let raw_read = raw.frame_bytes();
    let defect_bitmap_read = defect_bitmap_bytes(raw.width, raw.height);
    let state = if temporal {
        (output.width * output.height * TEMPORAL_QUARTER_BYTES_PER_PIXEL).div_ceil(4)
    } else {
        0
    };
    let output_write = output.payload_bytes();
    Traffic {
        raw_read,
        defect_bitmap_read,
        temporal_read: state,
        temporal_write: state,
        output_write,
        output_buffer: output.min_bytes(),
        total: raw_read + defect_bitmap_read + 2 * state + output_write,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metrics::decode::PixelFormat;
    use crate::packing::Packing;
    use crate::sensor::SensorDesc;

    #[test]
    fn the_1080p_budget_is_the_designs() {
        let sensor = SensorDesc::ov08x40();
        let raw = RawLayout::new(&sensor, Packing::Csi2Raw10, 4820).unwrap();
        let nv12 = ImageLayout::aligned(PixelFormat::Nv12, 1920, 1080, 64, 4096).unwrap();
        let t = frame_traffic(&raw, &nv12, true);
        assert_eq!(t.raw_read, 10_488_320);
        assert_eq!(t.defect_bitmap_read, 1_053_184);
        assert_eq!(t.temporal_read, 6_739_200);
        assert_eq!(t.output_write, 3_110_400);
        assert_eq!(t.total, 28_130_304);
        assert!(t.total <= 30_000_000);
        assert_eq!(
            frame_traffic(&raw, &nv12, false).total,
            28_130_304 - 2 * 6_739_200
        );
    }
}
