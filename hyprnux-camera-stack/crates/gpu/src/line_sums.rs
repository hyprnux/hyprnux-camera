//! The line-sums check: the frame layout it reads, the RAW10 packings, and
//! the CPU mirror of `kernels/line_sums.wgsl`.
//!
//! For each line the kernel and [`line_sums`] compute S (the sum of the 10-bit
//! samples), W (the sum of sample × (x + 1), wrapping modulo 2^32) and C (the
//! count of samples with a bit at or above bit 10 set). Comparing the two on
//! every line shows whether the GPU read what the CPU wrote; since the input
//! buffer is the dma-buf's own pages (no copy: see the memory ledger), equal
//! sums on every line are the S1 bench's evidence of reads in place.
//!
//! [`frame_line_sums`] reads a whole stored frame on the CPU, line for line as
//! the kernel does. It is the CPU lane (L2) of the S9 bench until the CPU ISP
//! exists.

use serde::Serialize;

/// The bits of a RAW10 sample.
pub const SAMPLE_MASK: u16 = 0x3FF;

/// Bytes of one CSI-2 RAW10 group.
pub const CSI2_GROUP_BYTES: usize = 5;
/// Pixels of one CSI-2 RAW10 group.
pub const CSI2_GROUP_PIXELS: usize = 4;

/// How the samples of a line are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Packing {
    /// One sample per 16-bit little-endian container, high bits included.
    Unpacked16,
    /// MIPI CSI-2 RAW10: 4 pixels in 5 bytes, bytes 0..3 holding bits 9..2 of
    /// P0..P3 and byte 4 holding bits 1..0 of Pi in its bits 2i+1..2i.
    Csi2Raw10,
}

impl Packing {
    /// The value of the kernel's `packing` push constant.
    pub(crate) fn kernel_code(self) -> u32 {
        match self {
            Self::Unpacked16 => 0,
            Self::Csi2Raw10 => 1,
        }
    }

    /// The bytes `width` samples take, padding excluded.
    pub fn line_bytes(self, width: u32) -> u64 {
        let width = u64::from(width);
        match self {
            Self::Unpacked16 => width * 2,
            Self::Csi2Raw10 => width.div_ceil(4) * 5,
        }
    }

    /// Where bit `bit` (0..=9) of sample `x` is stored: the byte offset from
    /// the start of the line, and the bit inside that byte.
    pub fn bit_location(self, x: u32, bit: u32) -> Result<(u64, u8), LayoutError> {
        if bit > 9 {
            return Err(LayoutError::NotASampleBit(bit));
        }
        let x = u64::from(x);
        let (byte, bit_in_byte) = match self {
            Self::Unpacked16 => (x * 2 + u64::from(bit / 8), bit % 8),
            Self::Csi2Raw10 => {
                let group_start = x / 4 * 5;
                let lane = (x % 4) as u32;
                if bit >= 2 {
                    (group_start + u64::from(lane), bit - 2)
                } else {
                    (group_start + 4, 2 * lane + bit)
                }
            }
        };
        // bit_in_byte < 8 in every arm above.
        Ok((byte, bit_in_byte as u8))
    }
}

/// A validated frame layout: every line holds `width` samples in `packing`,
/// lines start `stride` bytes apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FrameLayout {
    width: u32,
    height: u32,
    stride: u32,
    packing: Packing,
}

/// A layout or buffer the kernel cannot read.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LayoutError {
    #[error("a frame of {width}x{height} has no samples")]
    Empty { width: u32, height: u32 },
    #[error("stride {stride} is below the {needed} bytes a line needs")]
    StrideTooSmall { stride: u32, needed: u64 },
    #[error("stride {0} is not a multiple of 4: the kernel reads 32-bit words")]
    StrideNotWordAligned(u32),
    #[error("a frame of {0} bytes is beyond the kernel's 32-bit byte addresses")]
    FrameTooLarge(u64),
    #[error("a buffer of {size} bytes is smaller than the {needed}-byte frame")]
    BufferTooSmall { size: u64, needed: u64 },
    #[error("{got} bytes given where {needed} are needed")]
    WrongLength { got: usize, needed: usize },
    #[error("bit {0} is not one of a RAW10 sample's bits 0..=9")]
    NotASampleBit(u32),
}

impl FrameLayout {
    /// Validates the whole layout or refuses it.
    pub fn new(
        width: u32,
        height: u32,
        stride: u32,
        packing: Packing,
    ) -> Result<Self, LayoutError> {
        if width == 0 || height == 0 {
            return Err(LayoutError::Empty { width, height });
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
        Ok(Self {
            width,
            height,
            stride,
            packing,
        })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Bytes from the start of one line to the next.
    pub fn stride(&self) -> u32 {
        self.stride
    }

    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// `stride × height`: the bytes a buffer must hold.
    pub fn frame_bytes(&self) -> u64 {
        u64::from(self.stride) * u64::from(self.height)
    }

    /// Refuses a buffer too small for the frame.
    pub fn check_buffer(&self, size: u64) -> Result<(), LayoutError> {
        let needed = self.frame_bytes();
        if size < needed {
            return Err(LayoutError::BufferTooSmall { size, needed });
        }
        Ok(())
    }

    /// The kernel's push constants: width, height, stride in bytes, packing.
    pub(crate) fn push_constants(&self) -> [u32; 4] {
        [
            self.width,
            self.height,
            self.stride,
            self.packing.kernel_code(),
        ]
    }
}

/// S, W and C of one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct LineSums {
    /// Sum of the 10-bit samples.
    pub s: u32,
    /// Sum of sample × (x + 1), wrapping modulo 2^32.
    pub w: u32,
    /// Samples with a bit at or above bit 10 set.
    pub c: u32,
}

/// The sums of one line of samples, `samples[x]` being sample x as stored
/// (its high bits included when the packing keeps them).
pub fn line_sums(samples: &[u16]) -> LineSums {
    let mut sums = LineSums::default();
    for (x, &value) in (1u32..).zip(samples) {
        let masked = u32::from(value & SAMPLE_MASK);
        sums.s = sums.s.wrapping_add(masked);
        sums.w = sums.w.wrapping_add(masked.wrapping_mul(x));
        sums.c += u32::from(value > SAMPLE_MASK);
    }
    sums
}

/// The sums of every line of a frame stored in `bytes` as `layout` says,
/// computed on the CPU from the stored bytes: what the kernel computes, read
/// the way it reads them (16-bit little-endian containers with their high
/// bits, or CSI-2 RAW10 groups; the padding after each line is not read).
pub fn frame_line_sums(layout: &FrameLayout, bytes: &[u8]) -> Result<Vec<LineSums>, LayoutError> {
    layout.check_buffer(bytes.len() as u64)?;
    let width = layout.width as usize;
    // The layout holds each line within its stride.
    let stored = layout.packing.line_bytes(layout.width) as usize;
    let mut samples = Vec::with_capacity(width + CSI2_GROUP_PIXELS);
    let mut sums = Vec::with_capacity(layout.height as usize);
    // check_buffer: `bytes` holds `height` whole strides.
    for line in bytes
        .chunks_exact(layout.stride as usize)
        .take(layout.height as usize)
    {
        let line = &line[..stored];
        samples.clear();
        match layout.packing {
            Packing::Unpacked16 => samples.extend(
                line.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&container| u16::from_le_bytes(container)),
            ),
            Packing::Csi2Raw10 => {
                for group in line.as_chunks::<CSI2_GROUP_BYTES>().0 {
                    let low_bits = group[CSI2_GROUP_PIXELS];
                    for (lane, &high_bits) in group[..CSI2_GROUP_PIXELS].iter().enumerate() {
                        let low = u16::from(low_bits >> (2 * lane)) & 3;
                        samples.push(u16::from(high_bits) << 2 | low);
                    }
                }
                // A last partial group's zero samples are not the frame's.
                samples.truncate(width);
            }
        }
        sums.push(line_sums(&samples));
    }
    Ok(sums)
}

/// Packs samples into CSI-2 RAW10 groups. Only the low 10 bits of each sample
/// are kept; a last partial group is completed with zero samples.
pub fn pack_csi2_raw10(samples: &[u16], out: &mut [u8]) -> Result<(), LayoutError> {
    let needed = samples.len().div_ceil(CSI2_GROUP_PIXELS) * CSI2_GROUP_BYTES;
    if out.len() != needed {
        return Err(LayoutError::WrongLength {
            got: out.len(),
            needed,
        });
    }
    for (group, bytes) in samples
        .chunks(CSI2_GROUP_PIXELS)
        .zip(out.as_chunks_mut::<CSI2_GROUP_BYTES>().0)
    {
        let mut pixels = [0u16; CSI2_GROUP_PIXELS];
        pixels[..group.len()].copy_from_slice(group);
        let mut low_bits = 0u8;
        for (lane, (&pixel, byte)) in pixels.iter().zip(bytes.iter_mut()).enumerate() {
            let value = pixel & SAMPLE_MASK;
            // value < 1024, so value >> 2 < 256 and value & 3 < 4.
            *byte = (value >> 2) as u8;
            low_bits |= ((value & 3) as u8) << (2 * lane);
        }
        bytes[CSI2_GROUP_PIXELS] = low_bits;
    }
    Ok(())
}

/// Writes samples as 16-bit little-endian containers, high bits included.
pub fn pack_unpacked16(samples: &[u16], out: &mut [u8]) -> Result<(), LayoutError> {
    if out.len() != samples.len() * 2 {
        return Err(LayoutError::WrongLength {
            got: out.len(),
            needed: samples.len() * 2,
        });
    }
    for (&sample, bytes) in samples.iter().zip(out.as_chunks_mut::<2>().0) {
        *bytes = sample.to_le_bytes();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The inverse of [`pack_csi2_raw10`], written from the format's
    /// definition as the test oracle.
    fn unpack_csi2_raw10(bytes: &[u8], width: usize) -> Vec<u16> {
        let mut samples = Vec::with_capacity(width);
        for group in bytes.as_chunks::<5>().0 {
            for lane in 0..4 {
                let high = u16::from(group[lane]) << 2;
                let low = u16::from(group[4] >> (2 * lane)) & 3;
                samples.push(high | low);
            }
        }
        samples.truncate(width);
        samples
    }

    #[test]
    fn packing_round_trips_every_value() {
        let samples: Vec<u16> = (0..1024u16).chain([1023, 0, 512]).collect();
        let mut packed = vec![0u8; samples.len().div_ceil(4) * 5];
        pack_csi2_raw10(&samples, &mut packed).unwrap();
        assert_eq!(unpack_csi2_raw10(&packed, samples.len()), samples);
    }

    #[test]
    fn packing_keeps_ten_bits_only() {
        let mut packed = [0u8; 5];
        pack_csi2_raw10(&[0xFFFF, 0x0400, 0x07FF, 0x0001], &mut packed).unwrap();
        assert_eq!(unpack_csi2_raw10(&packed, 4), [0x3FF, 0x000, 0x3FF, 0x001]);
    }

    #[test]
    fn packed_bytes_follow_the_csi2_order() {
        // P0 = 0b11_0000_0001 (0x301), P1 = 0x002, P2 = 0x3FC, P3 = 0x003.
        let mut packed = [0u8; 5];
        pack_csi2_raw10(&[0x301, 0x002, 0x3FC, 0x003], &mut packed).unwrap();
        assert_eq!(packed, [0xC0, 0x00, 0xFF, 0x00, 0b11_00_10_01]);
    }

    #[test]
    fn unpacked_containers_are_little_endian() {
        let mut out = [0u8; 4];
        pack_unpacked16(&[0x0123, 0xF3FF], &mut out).unwrap();
        assert_eq!(out, [0x23, 0x01, 0xFF, 0xF3]);
        assert!(pack_unpacked16(&[1], &mut out).is_err());
    }

    /// A frame of `layout` whose lines are `lines`, packed, each line's
    /// padding filled with 0xA5 (which a reader must not count).
    fn stored_frame(layout: &FrameLayout, lines: &[Vec<u16>]) -> Vec<u8> {
        let mut bytes = vec![0xA5u8; layout.frame_bytes() as usize];
        let stored = layout.packing().line_bytes(layout.width()) as usize;
        for (line, samples) in bytes.chunks_exact_mut(layout.stride() as usize).zip(lines) {
            match layout.packing() {
                Packing::Unpacked16 => pack_unpacked16(samples, &mut line[..stored]).unwrap(),
                Packing::Csi2Raw10 => pack_csi2_raw10(samples, &mut line[..stored]).unwrap(),
            }
        }
        bytes
    }

    #[test]
    fn frame_sums_read_the_stored_frame() {
        // 7 samples: CSI-2 ends on a partial group.
        let lines: Vec<Vec<u16>> = (0u16..3)
            .map(|y| {
                (0u16..7)
                    .map(|x| (x * 151 + y * 977) | (x % 3) << 10)
                    .collect()
            })
            .collect();
        let unpacked = FrameLayout::new(7, 3, 16, Packing::Unpacked16).unwrap();
        let sums = frame_line_sums(&unpacked, &stored_frame(&unpacked, &lines)).unwrap();
        // The containers keep the high bits: C counts them.
        let expected: Vec<LineSums> = lines.iter().map(|line| line_sums(line)).collect();
        assert_eq!(sums, expected);
        assert!(sums.iter().any(|line| line.c > 0));

        let csi2 = FrameLayout::new(7, 3, 12, Packing::Csi2Raw10).unwrap();
        let sums = frame_line_sums(&csi2, &stored_frame(&csi2, &lines)).unwrap();
        // RAW10 keeps ten bits: C is zero, S and W are the masked samples'.
        let masked: Vec<LineSums> = lines
            .iter()
            .map(|line| line_sums(&unpack_csi2_raw10(&pack_line(line), line.len())))
            .collect();
        assert_eq!(sums, masked);
        assert!(sums.iter().all(|line| line.c == 0));

        // A short buffer is refused.
        assert!(frame_line_sums(&csi2, &[0; 35]).is_err());
    }

    fn pack_line(samples: &[u16]) -> Vec<u8> {
        let mut out = vec![0; samples.len().div_ceil(4) * 5];
        pack_csi2_raw10(samples, &mut out).unwrap();
        out
    }

    #[test]
    fn hand_computed_lines() {
        // S = 1 + 2 + 3, W = 1·1 + 2·2 + 3·3, no high bit.
        assert_eq!(line_sums(&[1, 2, 3]), LineSums { s: 6, w: 14, c: 0 });
        // 0x0401 counts as 1 with a high bit; 0xFFFF as 1023 with one.
        assert_eq!(
            line_sums(&[0x0401, 0xFFFF]),
            LineSums {
                s: 1 + 1023,
                w: 1 + 1023 * 2,
                c: 2
            }
        );
        assert_eq!(line_sums(&[]), LineSums::default());
    }

    #[test]
    fn the_weighted_sum_wraps() {
        // 3856 samples of 1023: W = 1023 · 3856 · 3857 / 2, beyond 2^32.
        let line = vec![1023u16; 3856];
        let exact: u64 = 1023 * 3856 * 3857 / 2;
        assert!(exact > u64::from(u32::MAX));
        let sums = line_sums(&line);
        assert_eq!(u64::from(sums.w), exact % (1 << 32));
        assert_eq!(sums.s, 1023 * 3856);
    }

    #[test]
    fn bit_locations_address_the_stored_bit() {
        let samples: Vec<u16> = (0..8).map(|i| 0x155 + i).collect();
        let mut packed = vec![0u8; 10];
        pack_csi2_raw10(&samples, &mut packed).unwrap();
        for x in 0..8u32 {
            for bit in 0..10u32 {
                let (byte, bit_in_byte) = Packing::Csi2Raw10.bit_location(x, bit).unwrap();
                let mut flipped = packed.clone();
                flipped[byte as usize] ^= 1 << bit_in_byte;
                let mut expected = samples.clone();
                expected[x as usize] ^= 1 << bit;
                assert_eq!(unpack_csi2_raw10(&flipped, 8), expected, "x {x} bit {bit}");
            }
        }
        assert_eq!(Packing::Unpacked16.bit_location(3, 9).unwrap(), (7, 1));
        assert!(Packing::Unpacked16.bit_location(0, 10).is_err());
    }

    #[test]
    fn layouts_are_validated_whole() {
        let unpacked = FrameLayout::new(3856, 2176, 7744, Packing::Unpacked16).unwrap();
        assert_eq!(unpacked.frame_bytes(), 16_850_944);
        let packed = FrameLayout::new(3856, 2176, 4820, Packing::Csi2Raw10).unwrap();
        assert_eq!(packed.frame_bytes(), 4820 * 2176);
        assert_eq!(Packing::Csi2Raw10.line_bytes(3856), 4820);
        assert!(matches!(
            FrameLayout::new(3856, 2176, 4816, Packing::Csi2Raw10),
            Err(LayoutError::StrideTooSmall { .. })
        ));
        assert!(matches!(
            FrameLayout::new(3856, 2176, 4822, Packing::Csi2Raw10),
            Err(LayoutError::StrideNotWordAligned(4822))
        ));
        assert!(FrameLayout::new(0, 2176, 7744, Packing::Unpacked16).is_err());
        assert!(unpacked.check_buffer(16_850_944).is_ok());
        assert!(unpacked.check_buffer(16_850_943).is_err());
    }
}
