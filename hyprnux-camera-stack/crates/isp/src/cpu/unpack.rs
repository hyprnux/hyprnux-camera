//! S1 on the CPU: reading samples out of a packed or unpacked line, and the
//! inverse packing the tests and the bench use to build inputs.
//!
//! Unpacking keeps every stored bit, high bits of 16-bit containers
//! included: the validity check (S2) needs them, and a sample with high bits
//! set must be flagged, never silently masked into a plausible value.

use crate::layout::Packing;

/// A line too short for the samples asked of it.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UnpackError {
    #[error(
        "a line of {got} bytes cannot hold samples {first}..{end} in {packing:?} ({needed} bytes)"
    )]
    Short {
        packing: Packing,
        first: u32,
        end: u32,
        needed: usize,
        got: usize,
    },
    #[error("sample {value} does not fit {packing:?}")]
    Value { packing: Packing, value: u16 },
}

/// Pixels per packing group and bytes per group.
fn group(packing: Packing) -> (usize, usize) {
    match packing {
        Packing::Raw8 => (1, 1),
        Packing::Csi2Raw10 => (4, 5),
        Packing::Csi2Raw12 => (2, 3),
        Packing::Unpacked16 => (1, 2),
    }
}

/// Unpacks samples `first .. first + out.len()` of `line` into `out`.
pub fn unpack_range(
    packing: Packing,
    line: &[u8],
    first: u32,
    out: &mut [u16],
) -> Result<(), UnpackError> {
    let (pixels, bytes) = group(packing);
    let first_px = first as usize;
    let end_px = first_px + out.len();
    let g0 = first_px / pixels;
    let g1 = end_px.div_ceil(pixels);
    let needed = g1 * bytes;
    let src = line.get(g0 * bytes..needed).ok_or(UnpackError::Short {
        packing,
        first,
        end: end_px as u32,
        needed,
        got: line.len(),
    })?;
    let skip = first_px - g0 * pixels;
    match packing {
        Packing::Raw8 => {
            for (o, &b) in out.iter_mut().zip(src) {
                *o = u16::from(b);
            }
        }
        Packing::Unpacked16 => {
            let (pairs, _) = src.as_chunks::<2>();
            for (o, p) in out.iter_mut().zip(pairs) {
                *o = u16::from_le_bytes(*p);
            }
        }
        Packing::Csi2Raw10 => {
            let (groups, _) = src.as_chunks::<5>();
            let samples = groups.iter().flat_map(|g| {
                let low = g[4];
                [0, 1, 2, 3].map(|i| (u16::from(g[i]) << 2) | u16::from((low >> (2 * i)) & 3))
            });
            for (o, v) in out.iter_mut().zip(samples.skip(skip)) {
                *o = v;
            }
        }
        Packing::Csi2Raw12 => {
            let (groups, _) = src.as_chunks::<3>();
            let samples = groups.iter().flat_map(|g| {
                [
                    (u16::from(g[0]) << 4) | u16::from(g[2] & 0xF),
                    (u16::from(g[1]) << 4) | u16::from(g[2] >> 4),
                ]
            });
            for (o, v) in out.iter_mut().zip(samples.skip(skip)) {
                *o = v;
            }
        }
    }
    Ok(())
}

/// Packs `samples` into the start of `line`, a last partial group padded
/// with zero samples. A 16-bit container keeps all 16 bits (so a test can set
/// high bits); a packed sample must fit its depth.
pub fn pack_line(packing: Packing, samples: &[u16], line: &mut [u8]) -> Result<(), UnpackError> {
    let (pixels, bytes) = group(packing);
    let needed = samples.len().div_ceil(pixels) * bytes;
    let got = line.len();
    let dst = line.get_mut(..needed).ok_or(UnpackError::Short {
        packing,
        first: 0,
        end: samples.len() as u32,
        needed,
        got,
    })?;
    let depth = packing.native_depth().unwrap_or(16);
    if let Some(&value) = samples.iter().find(|&&v| u32::from(v) >> depth != 0) {
        return Err(UnpackError::Value { packing, value });
    }
    match packing {
        Packing::Raw8 => {
            for (d, &s) in dst.iter_mut().zip(samples) {
                *d = s as u8;
            }
        }
        Packing::Unpacked16 => {
            for (d, &s) in dst.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                d.copy_from_slice(&s.to_le_bytes());
            }
        }
        Packing::Csi2Raw10 => {
            for (d, s) in dst.as_chunks_mut::<5>().0.iter_mut().zip(samples.chunks(4)) {
                let px = |i: usize| s.get(i).copied().unwrap_or(0);
                let mut low = 0u8;
                for (i, byte) in d[..4].iter_mut().enumerate() {
                    *byte = (px(i) >> 2) as u8;
                    low |= ((px(i) & 3) as u8) << (2 * i);
                }
                d[4] = low;
            }
        }
        Packing::Csi2Raw12 => {
            for (d, s) in dst.as_chunks_mut::<3>().0.iter_mut().zip(samples.chunks(2)) {
                let px = |i: usize| s.get(i).copied().unwrap_or(0);
                d[0] = (px(0) >> 4) as u8;
                d[1] = (px(1) >> 4) as u8;
                d[2] = ((px(0) & 0xF) | ((px(1) & 0xF) << 4)) as u8;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(packing: Packing, max: u16) {
        let samples: Vec<u16> = (0..37u32)
            .map(|i| ((i.wrapping_mul(2_654_435_761) >> 7) % (u32::from(max) + 1)) as u16)
            .collect();
        let mut line = vec![0u8; packing.line_bytes(37) as usize + 3];
        pack_line(packing, &samples, &mut line).unwrap();
        for first in [0u32, 1, 2, 3, 5, 9] {
            let mut out = vec![0u16; 37 - first as usize];
            unpack_range(packing, &line, first, &mut out).unwrap();
            assert_eq!(out, &samples[first as usize..], "{packing:?} from {first}");
        }
    }

    #[test]
    fn every_packing_round_trips_from_any_column() {
        round_trip(Packing::Raw8, 255);
        round_trip(Packing::Csi2Raw10, 1023);
        round_trip(Packing::Csi2Raw12, 4095);
        round_trip(Packing::Unpacked16, u16::MAX);
    }

    #[test]
    fn csi2_raw10_bit_layout_is_the_standard_one() {
        // P0 = 0x3FF, P1 = 0x001, P2 = 0x200, P3 = 0x0AA.
        let mut line = [0u8; 5];
        pack_line(Packing::Csi2Raw10, &[0x3FF, 0x001, 0x200, 0x0AA], &mut line).unwrap();
        assert_eq!(line, [0xFF, 0x00, 0x80, 0x2A, 0b10_00_01_11]);
        let mut raw12 = [0u8; 3];
        pack_line(Packing::Csi2Raw12, &[0xABC, 0x123], &mut raw12).unwrap();
        assert_eq!(raw12, [0xAB, 0x12, 0x3C]);
    }

    #[test]
    fn short_lines_and_wide_values_are_refused() {
        let mut out = [0u16; 8];
        assert!(unpack_range(Packing::Csi2Raw10, &[0; 9], 0, &mut out).is_err());
        assert!(pack_line(Packing::Csi2Raw10, &[1024], &mut [0; 5]).is_err());
        assert!(pack_line(Packing::Raw8, &[1, 2], &mut [0; 1]).is_err());
    }
}
