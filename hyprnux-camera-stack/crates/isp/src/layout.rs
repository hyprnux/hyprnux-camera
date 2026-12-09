//! The input layout record: how a raw frame lies in its buffer and what its
//! samples mean (design, "Buffers at both ends", Input and Generic inputs).
//!
//! The record is validated whole: a layout the ISP cannot read exactly is
//! refused before any table, plan or pipeline is built from it. It carries
//! everything the sensor domain needs that does not change per frame: the
//! size and stride (VIDIOC_G_FMT's bytesperline), the packing and its bit
//! depth, the CFA order or mono, the optional 4-cell quad with its phase, the
//! black level per CFA position, the white level, the high-bit validity mask
//! and the active area (the columns and rows that hold image).
//!
//! The gpu crate's `FrameLayout` knows RAW10 only (its line-sums check), so
//! the ISP keeps its own record and converts to it where a RAW10 layout meets
//! that check.
//!
//! Sample scale. Every sensor-domain value is kept on one scale whatever the
//! bit depth: 1/16 of a 10-bit DN. A sample of depth `d` is shifted left by
//! `14 - d` bits ([`RawLayout::sample_shift`]), so RAW8, RAW10, RAW12 and
//! 14-bit containers all fill the same u16 12.4 plane with the same headroom
//! and the same +64 DN pedestal, and no stage after S1 knows the depth.

use hyprnux_camera_stack_gpu::{FrameLayout, Packing as GpuPacking};
use serde::Serialize;

/// The largest width or height a layout may have: defect-list entries hold a
/// coordinate in 15 bits.
pub const MAX_DIMENSION: u32 = 32_767;

/// The smallest active area per axis: the dynamic defect test reflects its
/// distance-2 neighbours inside the area, which needs at least 5 samples.
pub const MIN_ACTIVE: u32 = 8;

/// The deepest sample the 12.4 plane takes at full precision.
pub const MAX_BIT_DEPTH: u32 = 14;

/// The lowest black level of a `depth`-bit sensor: the highest sample,
/// `(2^depth − 1 − black)·2^(14 − depth)` above black, times the highest
/// gain grid value, plus the pedestal, stays within the u16 12.4 plane
/// (63, 15, 255 and 1023 DN at 10, 8, 12 and 14 bits). S2 then never
/// clamps a sample at the top, so no statistic needs an overflow count.
pub fn min_black(depth: u32) -> u16 {
    let shift = MAX_BIT_DEPTH - depth.min(MAX_BIT_DEPTH);
    let top = (1u32 << (MAX_BIT_DEPTH - shift)) - 1;
    let fits = |black: u32| {
        let pre = (top - black) << shift;
        ((pre * u32::from(crate::tables::GAIN_MAX) + 2048) >> 12) + crate::params::PEDESTAL
            <= u32::from(u16::MAX)
    };
    (0..=top).find(|&b| fits(b)).unwrap_or(top) as u16
}

/// How the samples of a line are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Packing {
    /// One 8-bit sample per byte.
    Raw8,
    /// MIPI CSI-2 RAW10: 4 pixels in 5 bytes; bytes 0..3 hold bits 9..2 of
    /// P0..P3, byte 4 holds bits 1..0 of Pi in its bits 2i+1..2i.
    Csi2Raw10,
    /// MIPI CSI-2 RAW12: 2 pixels in 3 bytes; bytes 0..1 hold bits 11..4 of
    /// P0 and P1, byte 2 holds bits 3..0 of P0 in its low nibble and of P1 in
    /// its high nibble.
    Csi2Raw12,
    /// One sample per 16-bit little-endian container, LSB-aligned; bits at
    /// or above the bit depth must be 0 (the high-bit validity check).
    Unpacked16,
}

impl Packing {
    /// The bytes `width` samples take, padding excluded (a last partial
    /// group takes its whole group).
    pub fn line_bytes(self, width: u32) -> u64 {
        let width = u64::from(width);
        match self {
            Self::Raw8 => width,
            Self::Csi2Raw10 => width.div_ceil(4) * 5,
            Self::Csi2Raw12 => width.div_ceil(2) * 3,
            Self::Unpacked16 => width * 2,
        }
    }

    /// The bit depth the packing fixes; `None` for 16-bit containers, whose
    /// depth the sensor gives.
    pub fn native_depth(self) -> Option<u32> {
        match self {
            Self::Raw8 => Some(8),
            Self::Csi2Raw10 => Some(10),
            Self::Csi2Raw12 => Some(12),
            Self::Unpacked16 => None,
        }
    }

    /// The value of the kernels' `PACKING` constant and of the parameter
    /// block's packing word.
    pub fn code(self) -> u32 {
        match self {
            Self::Raw8 => 0,
            Self::Csi2Raw10 => 1,
            Self::Csi2Raw12 => 2,
            Self::Unpacked16 => 3,
        }
    }
}

/// The colour filter: a 2x2 Bayer order (the colour at the frame's (0,0),
/// (1,0), (0,1), (1,1)), or none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Cfa {
    Rggb,
    Grbg,
    Gbrg,
    Bggr,
    /// No colour filter: one channel, no demosaic.
    Mono,
}

/// The four statistics channels of a Bayer quad, in slot order. Gr is the
/// green on the red rows, Gb the green on the blue rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Channel {
    R,
    Gr,
    Gb,
    B,
}

impl Channel {
    /// Slot order: R 0, Gr 1, Gb 2, B 3.
    pub fn index(self) -> usize {
        match self {
            Self::R => 0,
            Self::Gr => 1,
            Self::Gb => 2,
            Self::B => 3,
        }
    }
}

impl Cfa {
    /// The channel at a CFA position (`(x & 1) + 2 * (y & 1)` in absolute
    /// mode coordinates); `None` for mono.
    pub fn channel(self, position: usize) -> Option<Channel> {
        use Channel::{Gb, Gr, B, R};
        let order = match self {
            Self::Rggb => [R, Gr, Gb, B],
            Self::Grbg => [Gr, R, B, Gb],
            Self::Gbrg => [Gb, B, R, Gr],
            Self::Bggr => [B, Gb, Gr, R],
            Self::Mono => return None,
        };
        order.get(position).copied()
    }

    /// Where a position's sample is summed in the statistics: its channel's
    /// slot index, or for mono the position itself (the four words then hold
    /// the sums of the four positions of each 2x2 quad).
    pub fn stats_index(self, position: usize) -> usize {
        self.channel(position).map_or(position, Channel::index)
    }

    pub fn is_mono(self) -> bool {
        self == Self::Mono
    }

    /// The value of the parameter block's CFA word.
    pub fn code(self) -> u32 {
        match self {
            Self::Rggb => 0,
            Self::Grbg => 1,
            Self::Gbrg => 2,
            Self::Bggr => 3,
            Self::Mono => 4,
        }
    }
}

/// The CFA position of an absolute mode coordinate.
pub fn cfa_position(x: u32, y: u32) -> usize {
    ((x & 1) + 2 * (y & 1)) as usize
}

/// An integer rectangle in absolute mode coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

impl Rect {
    pub fn right(&self) -> u32 {
        self.x + self.width
    }

    pub fn bottom(&self) -> u32 {
        self.y + self.height
    }

    /// Whether `other` lies inside this rectangle.
    pub fn contains_rect(&self, other: &Rect) -> bool {
        other.x >= self.x
            && other.y >= self.y
            && other.right() <= self.right()
            && other.bottom() <= self.bottom()
    }

    pub fn area(&self) -> u64 {
        u64::from(self.width) * u64::from(self.height)
    }
}

/// The 4-cell (quad Bayer) grid: the sensor's 2x2 cells of one colour, read
/// out remosaicked. `cell_phase` is where the grid starts, modulo 4, in mode
/// coordinates; each component is 0 or 2, so the Bayer phase is kept.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Quad {
    pub cell_phase: (u32, u32),
}

/// The layout's fields as given; [`RawLayout::new`] validates them whole.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct LayoutSpec {
    pub width: u32,
    pub height: u32,
    /// Bytes from one line to the next (bytesperline).
    pub stride: u32,
    pub packing: Packing,
    /// Significant bits per sample: the packing's own depth, or 8..=14 for
    /// 16-bit containers.
    pub bit_depth: u32,
    pub cfa: Cfa,
    pub quad: Option<Quad>,
    /// Black level per CFA position, in the sensor's DN.
    pub black: [u16; 4],
    /// The largest sample value the sensor delivers, in its DN.
    pub white: u16,
    /// A sample at or above `white - clip_margin` is flagged clipped.
    pub clip_margin: u16,
    /// The columns and rows that hold image.
    pub active: Rect,
}

/// A validated input layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RawLayout {
    spec: LayoutSpec,
}

/// A layout the ISP cannot read exactly.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error("a frame of {width}x{height} is empty or beyond {MAX_DIMENSION} per side")]
    Size { width: u32, height: u32 },
    #[error("{packing:?} carries {native} bits per sample, not {given}")]
    DepthMismatch {
        packing: Packing,
        native: u32,
        given: u32,
    },
    #[error("a 16-bit container takes 8 to {MAX_BIT_DEPTH} significant bits, not {0}")]
    ContainerDepth(u32),
    #[error("stride {stride} is below the {needed} bytes a line needs")]
    StrideTooSmall { stride: u32, needed: u64 },
    #[error("stride {0} is not a multiple of 4: the kernels read 32-bit words")]
    StrideNotWordAligned(u32),
    #[error("a frame of {0} bytes is beyond the kernels' 32-bit byte addresses")]
    FrameTooLarge(u64),
    #[error("white level {white} does not fit {depth} bits or leaves no room above the clip margin {margin}")]
    White { white: u16, depth: u32, margin: u16 },
    #[error("black level {black} at CFA position {position} is not below white {white}")]
    Black {
        position: usize,
        black: u16,
        white: u16,
    },
    #[error("black level {black} at CFA position {position} is under {min}: the highest {depth}-bit sample at the highest gain would leave the 12.4 plane")]
    BlackLow {
        position: usize,
        black: u16,
        min: u16,
        depth: u32,
    },
    #[error("active area {0:?} is not inside the frame, starts on an odd coordinate or is under {MIN_ACTIVE} per side")]
    Active(Rect),
    #[error("cell phase {0:?} is not on the Bayer grid: each component must be 0 or 2")]
    CellPhase((u32, u32)),
    #[error("a buffer of {size} bytes is smaller than the {needed}-byte frame")]
    BufferTooSmall { size: u64, needed: u64 },
    #[error("the line-sums check reads RAW10 only, not {packing:?} at {depth} bits")]
    NotRaw10 { packing: Packing, depth: u32 },
    #[error("the gpu crate refused the layout: {0}")]
    Gpu(#[from] hyprnux_camera_stack_gpu::LayoutError),
}

impl RawLayout {
    /// Validates the whole record or refuses it.
    pub fn new(spec: LayoutSpec) -> Result<RawLayout, LayoutError> {
        let LayoutSpec {
            width,
            height,
            stride,
            packing,
            bit_depth,
            black,
            white,
            clip_margin,
            active,
            quad,
            ..
        } = spec;
        if !(1..=MAX_DIMENSION).contains(&width) || !(1..=MAX_DIMENSION).contains(&height) {
            return Err(LayoutError::Size { width, height });
        }
        match packing.native_depth() {
            Some(native) if native != bit_depth => {
                return Err(LayoutError::DepthMismatch {
                    packing,
                    native,
                    given: bit_depth,
                })
            }
            None if !(8..=MAX_BIT_DEPTH).contains(&bit_depth) => {
                return Err(LayoutError::ContainerDepth(bit_depth))
            }
            _ => {}
        }
        let needed = packing.line_bytes(width);
        if u64::from(stride) < needed {
            return Err(LayoutError::StrideTooSmall { stride, needed });
        }
        if !stride.is_multiple_of(4) {
            return Err(LayoutError::StrideNotWordAligned(stride));
        }
        let frame_bytes = u64::from(stride) * u64::from(height);
        if frame_bytes > u64::from(u32::MAX) {
            return Err(LayoutError::FrameTooLarge(frame_bytes));
        }
        if u32::from(white) >= 1 << bit_depth || white <= clip_margin {
            return Err(LayoutError::White {
                white,
                depth: bit_depth,
                margin: clip_margin,
            });
        }
        if let Some((position, &level)) = black.iter().enumerate().find(|(_, &b)| b >= white) {
            return Err(LayoutError::Black {
                position,
                black: level,
                white,
            });
        }
        let min = min_black(bit_depth);
        if let Some((position, &level)) = black.iter().enumerate().find(|(_, &b)| b < min) {
            return Err(LayoutError::BlackLow {
                position,
                black: level,
                min,
                depth: bit_depth,
            });
        }
        let frame = Rect {
            x: 0,
            y: 0,
            width,
            height,
        };
        if !frame.contains_rect(&active)
            || !active.x.is_multiple_of(2)
            || !active.y.is_multiple_of(2)
            || active.width < MIN_ACTIVE
            || active.height < MIN_ACTIVE
        {
            return Err(LayoutError::Active(active));
        }
        if let Some(Quad { cell_phase }) = quad {
            let on_grid = |c: u32| c == 0 || c == 2;
            if !on_grid(cell_phase.0) || !on_grid(cell_phase.1) {
                return Err(LayoutError::CellPhase(cell_phase));
            }
        }
        Ok(RawLayout { spec })
    }

    /// The fields as validated.
    pub fn spec(&self) -> &LayoutSpec {
        &self.spec
    }

    pub fn width(&self) -> u32 {
        self.spec.width
    }

    pub fn height(&self) -> u32 {
        self.spec.height
    }

    pub fn stride(&self) -> u32 {
        self.spec.stride
    }

    pub fn packing(&self) -> Packing {
        self.spec.packing
    }

    pub fn bit_depth(&self) -> u32 {
        self.spec.bit_depth
    }

    pub fn cfa(&self) -> Cfa {
        self.spec.cfa
    }

    pub fn quad(&self) -> Option<Quad> {
        self.spec.quad
    }

    pub fn black(&self) -> [u16; 4] {
        self.spec.black
    }

    pub fn white(&self) -> u16 {
        self.spec.white
    }

    pub fn active(&self) -> Rect {
        self.spec.active
    }

    /// The bits a valid sample may set.
    pub fn valid_mask(&self) -> u16 {
        // bit_depth <= 14, so the shift stays inside u16.
        ((1u32 << self.spec.bit_depth) - 1) as u16
    }

    /// The high-bit validity mask: bits a stored sample must leave clear. Only
    /// 16-bit containers can set them; a packed sample has no such bits.
    pub fn invalid_mask(&self) -> u16 {
        match self.spec.packing {
            Packing::Unpacked16 => !self.valid_mask(),
            _ => 0,
        }
    }

    /// The left shift that puts a sample on the sensor-domain scale (1/16 of
    /// a 10-bit DN): `14 - bit_depth`.
    pub fn sample_shift(&self) -> u32 {
        MAX_BIT_DEPTH - self.spec.bit_depth
    }

    /// A sample at or above this value (in the sensor's DN) is clipped.
    pub fn clip_threshold(&self) -> u16 {
        self.spec.white - self.spec.clip_margin
    }

    /// `stride × height`: the bytes a buffer must hold.
    pub fn frame_bytes(&self) -> u64 {
        u64::from(self.spec.stride) * u64::from(self.spec.height)
    }

    /// Refuses a buffer smaller than the frame (the dma-buf size from
    /// lseek(SEEK_END), or a slice's length).
    pub fn check_buffer(&self, size: u64) -> Result<(), LayoutError> {
        let needed = self.frame_bytes();
        if size < needed {
            return Err(LayoutError::BufferTooSmall { size, needed });
        }
        Ok(())
    }

    /// 32-bit words per row of the static defect bitmap (1 bit per pixel).
    pub fn bitmap_words_per_row(&self) -> u32 {
        self.spec.width.div_ceil(32)
    }
}

/// The gpu crate's layout for the RAW10 line-sums check (the S1 and S9
/// benches' per-line checksums), from an ISP layout that is RAW10: packed
/// CSI-2 RAW10, or 16-bit containers of 10-bit samples.
impl TryFrom<&RawLayout> for FrameLayout {
    type Error = LayoutError;

    fn try_from(layout: &RawLayout) -> Result<FrameLayout, LayoutError> {
        let packing = match (layout.packing(), layout.bit_depth()) {
            (Packing::Csi2Raw10, 10) => GpuPacking::Csi2Raw10,
            (Packing::Unpacked16, 10) => GpuPacking::Unpacked16,
            (packing, depth) => return Err(LayoutError::NotRaw10 { packing, depth }),
        };
        Ok(FrameLayout::new(
            layout.width(),
            layout.height(),
            layout.stride(),
            packing,
        )?)
    }
}

/// The bench sensor until the `-sensor` crate exists: the OV08X40 mode
/// SGRBG10 3856x2176, active area (2,0)/3852x2176, black 64 DN, white 1023,
/// clipped from 1019 (white - 4 DN), on a 4-cell grid whose phase is taken
/// as (0,0) until the correlation map measures it.
pub fn ov08x40(packing: Packing, stride: u32) -> Result<RawLayout, LayoutError> {
    RawLayout::new(LayoutSpec {
        width: 3856,
        height: 2176,
        stride,
        packing,
        bit_depth: 10,
        cfa: Cfa::Grbg,
        quad: Some(Quad { cell_phase: (0, 0) }),
        black: [64; 4],
        white: 1023,
        clip_margin: 4,
        active: Rect {
            x: 2,
            y: 0,
            width: 3852,
            height: 2176,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec() -> LayoutSpec {
        *ov08x40(Packing::Unpacked16, 7744).unwrap().spec()
    }

    #[test]
    fn the_bench_strides_are_accepted() {
        for (packing, stride) in [
            (Packing::Unpacked16, 7744),
            (Packing::Csi2Raw10, 4820),
            (Packing::Csi2Raw10, 4864),
        ] {
            let layout = ov08x40(packing, stride).unwrap();
            assert_eq!(layout.frame_bytes(), u64::from(stride) * 2176);
        }
        let unpacked = ov08x40(Packing::Unpacked16, 7744).unwrap();
        assert_eq!(unpacked.frame_bytes(), 16_850_944);
        assert_eq!(unpacked.invalid_mask(), 0xFC00);
        assert_eq!(unpacked.sample_shift(), 4);
        assert_eq!(unpacked.clip_threshold(), 1019);
        assert_eq!(unpacked.bitmap_words_per_row(), 121);
        assert_eq!(ov08x40(Packing::Csi2Raw10, 4820).unwrap().invalid_mask(), 0);
    }

    #[test]
    fn line_bytes_follow_each_packing() {
        assert_eq!(Packing::Csi2Raw10.line_bytes(3856), 4820);
        assert_eq!(Packing::Csi2Raw12.line_bytes(3856), 5784);
        assert_eq!(Packing::Csi2Raw12.line_bytes(5), 9);
        assert_eq!(Packing::Raw8.line_bytes(3856), 3856);
        assert_eq!(Packing::Unpacked16.line_bytes(3856), 7712);
    }

    #[test]
    fn every_bad_field_is_refused() {
        let bad = |edit: &dyn Fn(&mut LayoutSpec)| {
            let mut s = spec();
            edit(&mut s);
            RawLayout::new(s).unwrap_err()
        };
        assert!(matches!(bad(&|s| s.width = 0), LayoutError::Size { .. }));
        assert!(matches!(
            bad(&|s| s.stride = 7710),
            LayoutError::StrideTooSmall { .. }
        ));
        assert!(matches!(
            bad(&|s| s.stride = 7746),
            LayoutError::StrideNotWordAligned(_)
        ));
        assert!(matches!(
            bad(&|s| s.bit_depth = 16),
            LayoutError::ContainerDepth(16)
        ));
        assert!(matches!(
            bad(&|s| s.packing = Packing::Csi2Raw12),
            LayoutError::DepthMismatch { .. }
        ));
        assert!(matches!(
            bad(&|s| s.white = 1024),
            LayoutError::White { .. }
        ));
        assert!(matches!(
            bad(&|s| s.black[3] = 1023),
            LayoutError::Black { position: 3, .. }
        ));
        assert!(matches!(
            bad(&|s| s.black[1] = 62),
            LayoutError::BlackLow {
                position: 1,
                min: 63,
                ..
            }
        ));
        assert_eq!(
            [8, 10, 12, 14].map(min_black),
            [15, 63, 255, 1023],
            "the 12.4 plane holds the top sample at the highest gain"
        );
        assert!(matches!(bad(&|s| s.active.x = 3), LayoutError::Active(_)));
        assert!(matches!(
            bad(&|s| s.active.width = 3856),
            LayoutError::Active(_)
        ));
        assert!(matches!(
            bad(&|s| s.quad = Some(Quad { cell_phase: (1, 0) })),
            LayoutError::CellPhase(_)
        ));
        assert!(matches!(
            bad(&|s| {
                s.stride = 200_000;
                s.height = 30_000;
            }),
            LayoutError::FrameTooLarge(_)
        ));
    }

    #[test]
    fn a_short_buffer_is_refused() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        assert!(layout.check_buffer(4864 * 2176).is_ok());
        assert!(matches!(
            layout.check_buffer(4864 * 2176 - 1),
            Err(LayoutError::BufferTooSmall { .. })
        ));
    }

    #[test]
    fn cfa_positions_map_to_channels() {
        assert_eq!(Cfa::Grbg.channel(cfa_position(0, 0)), Some(Channel::Gr));
        assert_eq!(Cfa::Grbg.channel(cfa_position(1, 0)), Some(Channel::R));
        assert_eq!(Cfa::Grbg.channel(cfa_position(0, 1)), Some(Channel::B));
        assert_eq!(Cfa::Grbg.channel(cfa_position(3, 5)), Some(Channel::Gb));
        assert_eq!(Cfa::Rggb.stats_index(0), 0);
        assert_eq!(Cfa::Bggr.stats_index(0), 3);
        assert_eq!(Cfa::Mono.stats_index(2), 2);
    }

    #[test]
    fn raw10_layouts_convert_to_the_gpu_record() {
        let layout = ov08x40(Packing::Csi2Raw10, 4820).unwrap();
        let gpu = FrameLayout::try_from(&layout).unwrap();
        assert_eq!(gpu.stride(), 4820);
        let mut s = spec();
        s.packing = Packing::Csi2Raw12;
        s.bit_depth = 12;
        s.stride = 5784;
        s.white = 4095;
        s.black = [256; 4];
        let raw12 = RawLayout::new(s).unwrap();
        assert!(matches!(
            FrameLayout::try_from(&raw12),
            Err(LayoutError::NotRaw10 { .. })
        ));
    }
}
