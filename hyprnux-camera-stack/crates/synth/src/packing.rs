//! Raw frame layouts: how the samples of a line become bytes, and how far
//! apart lines start.
//!
//! - Unpacked: one sample per 16-bit little-endian container, high bits
//!   included (the only layout that carries corruption).
//! - MIPI CSI-2 RAW10: 4 pixels in 5 bytes; bytes 0..3 hold bits 9..2 of
//!   P0..P3 and byte 4 holds bits 1..0 of Pi in its bits 2i+1..2i; a partial
//!   last group is zero-filled. This is the convention of the GPU crate's
//!   `pack_csi2_raw10` (read, not linked: the two must stay byte-identical,
//!   and a test pins its published test vector).
//! - MIPI CSI-2 RAW12: 2 pixels in 3 bytes; bytes 0 and 1 hold bits 11..4 of
//!   P0 and P1, byte 2 holds bits 3..0 of P0 in its low nibble and of P1 in
//!   its high nibble.
//! - RAW8: one byte per sample.
//!
//! The bytes after a line's samples, up to the stride, are padding: zeros,
//! or seeded garbage that a reader must never use.

use serde::Serialize;

use crate::error::{invalid, SynthError};
use crate::rng::{Purpose, Rng, StreamKey};
use crate::sensor::SensorDesc;

/// How a line's samples are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Packing {
    Unpacked16,
    Csi2Raw10,
    Csi2Raw12,
    Raw8,
}

impl Packing {
    /// The bytes `width` samples take, padding excluded.
    pub fn line_bytes(self, width: usize) -> usize {
        match self {
            Packing::Unpacked16 => width * 2,
            Packing::Csi2Raw10 => width.div_ceil(4) * 5,
            Packing::Csi2Raw12 => width.div_ceil(2) * 3,
            Packing::Raw8 => width,
        }
    }

    /// The sample depth a packed layout holds; the unpacked one holds any.
    pub fn bits(self) -> Option<u8> {
        match self {
            Packing::Unpacked16 => None,
            Packing::Csi2Raw10 => Some(10),
            Packing::Csi2Raw12 => Some(12),
            Packing::Raw8 => Some(8),
        }
    }
}

/// What fills the bytes between a line's end and the next stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Padding {
    Zero,
    /// Garbage from the stream (seed, frame, Padding, row).
    Seeded {
        seed: u64,
        frame: u64,
    },
}

/// A validated raw layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct RawLayout {
    pub packing: Packing,
    pub width: usize,
    pub height: usize,
    pub stride: usize,
}

impl RawLayout {
    /// `sensor`'s frame in `packing` at `stride` bytes per line; refused when
    /// the packing does not hold the sensor's depth or the stride is short.
    pub fn new(sensor: &SensorDesc, packing: Packing, stride: usize) -> Result<Self, SynthError> {
        if let Some(bits) = packing.bits() {
            if bits != sensor.bits() {
                return Err(invalid(
                    "raw layout",
                    format!(
                        "{packing:?} holds {bits} bits, the sensor has {}",
                        sensor.bits()
                    ),
                ));
            }
        }
        let width = sensor.width() as usize;
        let needed = packing.line_bytes(width);
        if stride < needed {
            return Err(invalid(
                "raw layout",
                format!("stride {stride} is below the {needed} bytes a line needs"),
            ));
        }
        Ok(Self {
            packing,
            width,
            height: sensor.height() as usize,
            stride,
        })
    }

    pub fn line_bytes(&self) -> usize {
        self.packing.line_bytes(self.width)
    }

    pub fn frame_bytes(&self) -> usize {
        self.stride * self.height
    }

    /// The frame's bytes.
    pub fn pack(&self, samples: &[u16], padding: Padding) -> Result<Vec<u8>, SynthError> {
        if samples.len() != self.width * self.height {
            return Err(invalid(
                "raw layout",
                format!(
                    "{} samples for {}x{}",
                    samples.len(),
                    self.width,
                    self.height
                ),
            ));
        }
        let mut bytes = vec![0u8; self.frame_bytes()];
        let line_bytes = self.line_bytes();
        for (y, (line, out)) in samples
            .chunks_exact(self.width)
            .zip(bytes.chunks_exact_mut(self.stride))
            .enumerate()
        {
            let (data, pad) = out.split_at_mut(line_bytes);
            pack_line(self.packing, line, data);
            if let Padding::Seeded { seed, frame } = padding {
                let mut rng =
                    Rng::stream(StreamKey::frame(seed, frame, Purpose::Padding, y as u64));
                for chunk in pad.chunks_mut(8) {
                    let word = rng.next_u64().to_le_bytes();
                    chunk.copy_from_slice(&word[..chunk.len()]);
                }
            }
        }
        Ok(bytes)
    }

    /// The samples back from the frame's bytes (padding ignored).
    pub fn unpack(&self, bytes: &[u8]) -> Result<Vec<u16>, SynthError> {
        if bytes.len() != self.frame_bytes() {
            return Err(invalid(
                "raw layout",
                format!(
                    "{} bytes for a {}-byte frame",
                    bytes.len(),
                    self.frame_bytes()
                ),
            ));
        }
        let mut samples = vec![0u16; self.width * self.height];
        let line_bytes = self.line_bytes();
        for (line, out) in bytes
            .chunks_exact(self.stride)
            .zip(samples.chunks_exact_mut(self.width))
        {
            unpack_line(self.packing, &line[..line_bytes], out);
        }
        Ok(samples)
    }
}

/// Packs one line into exactly `packing.line_bytes(line.len())` bytes.
fn pack_line(packing: Packing, line: &[u16], out: &mut [u8]) {
    match packing {
        Packing::Unpacked16 => {
            for (sample, bytes) in line.iter().zip(out.as_chunks_mut::<2>().0) {
                *bytes = sample.to_le_bytes();
            }
        }
        Packing::Csi2Raw10 => {
            for (group, bytes) in line.chunks(4).zip(out.as_chunks_mut::<5>().0) {
                let mut pixels = [0u16; 4];
                pixels[..group.len()].copy_from_slice(group);
                let mut low = 0u8;
                for (lane, &pixel) in pixels.iter().enumerate() {
                    let value = pixel & 0x3FF;
                    bytes[lane] = (value >> 2) as u8;
                    low |= ((value & 3) as u8) << (2 * lane);
                }
                bytes[4] = low;
            }
        }
        Packing::Csi2Raw12 => {
            for (pair, bytes) in line.chunks(2).zip(out.as_chunks_mut::<3>().0) {
                let p0 = pair[0] & 0xFFF;
                let p1 = pair.get(1).map_or(0, |p| p & 0xFFF);
                bytes[0] = (p0 >> 4) as u8;
                bytes[1] = (p1 >> 4) as u8;
                bytes[2] = ((p0 & 0xF) | ((p1 & 0xF) << 4)) as u8;
            }
        }
        Packing::Raw8 => {
            for (sample, byte) in line.iter().zip(out.iter_mut()) {
                *byte = (sample & 0xFF) as u8;
            }
        }
    }
}

fn unpack_line(packing: Packing, data: &[u8], out: &mut [u16]) {
    match packing {
        Packing::Unpacked16 => {
            for (sample, bytes) in out.iter_mut().zip(data.as_chunks::<2>().0) {
                *sample = u16::from_le_bytes([bytes[0], bytes[1]]);
            }
        }
        Packing::Csi2Raw10 => {
            for (group, bytes) in out.chunks_mut(4).zip(data.as_chunks::<5>().0) {
                for (lane, sample) in group.iter_mut().enumerate() {
                    *sample =
                        (u16::from(bytes[lane]) << 2) | (u16::from(bytes[4] >> (2 * lane)) & 3);
                }
            }
        }
        Packing::Csi2Raw12 => {
            for (pair, bytes) in out.chunks_mut(2).zip(data.as_chunks::<3>().0) {
                pair[0] = (u16::from(bytes[0]) << 4) | u16::from(bytes[2] & 0xF);
                if let Some(p1) = pair.get_mut(1) {
                    *p1 = (u16::from(bytes[1]) << 4) | u16::from(bytes[2] >> 4);
                }
            }
        }
        Packing::Raw8 => {
            for (sample, &byte) in out.iter_mut().zip(data) {
                *sample = u16::from(byte);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sensor::{Cfa, Rect};

    fn sensor(width: u32, bits: u8, cfa: Cfa) -> SensorDesc {
        let white = ((1u32 << bits) - 1) as u16;
        SensorDesc::new(
            "t",
            width,
            4,
            cfa,
            bits,
            0,
            white,
            Rect::new(0, 0, width, 4),
            None,
        )
        .unwrap()
    }

    #[test]
    fn raw10_matches_the_gpu_crate_test_vector() {
        // [0x301, 0x002, 0x3FC, 0x003] → [0xC0, 0x00, 0xFF, 0x00, 0b11_00_10_01].
        let mut out = [0u8; 5];
        pack_line(Packing::Csi2Raw10, &[0x301, 0x002, 0x3FC, 0x003], &mut out);
        assert_eq!(out, [0xC0, 0x00, 0xFF, 0x00, 0b11_00_10_01]);
    }

    #[test]
    fn raw12_places_its_nibbles() {
        let mut out = [0u8; 3];
        pack_line(Packing::Csi2Raw12, &[0xABC, 0x123], &mut out);
        assert_eq!(out, [0xAB, 0x12, 0x3C]);
    }

    #[test]
    fn every_layout_round_trips() {
        for (bits, cfa, packing, width, stride) in [
            (10, Cfa::Grbg, Packing::Unpacked16, 3856, 7744),
            (10, Cfa::Grbg, Packing::Csi2Raw10, 3856, 4820),
            (10, Cfa::Grbg, Packing::Csi2Raw10, 3856, 4864),
            (10, Cfa::Grbg, Packing::Csi2Raw10, 6, 12),
            (12, Cfa::Rggb, Packing::Csi2Raw12, 4056, 6144),
            (12, Cfa::Rggb, Packing::Csi2Raw12, 6, 9),
            (8, Cfa::Mono, Packing::Raw8, 1280, 1280),
            (8, Cfa::Mono, Packing::Raw8, 7, 16),
        ] {
            let sensor = sensor(width, bits, cfa);
            let layout = RawLayout::new(&sensor, packing, stride).unwrap();
            let mut rng = Rng::from_seed(u64::from(bits) * 7 + width as u64);
            let max = 1u64 << bits;
            let samples: Vec<u16> = (0..width as usize * 4)
                .map(|_| rng.below(max) as u16)
                .collect();
            for padding in [Padding::Zero, Padding::Seeded { seed: 1, frame: 2 }] {
                let bytes = layout.pack(&samples, padding).unwrap();
                assert_eq!(bytes.len(), stride * 4);
                assert_eq!(
                    layout.unpack(&bytes).unwrap(),
                    samples,
                    "{packing:?} {width}"
                );
            }
        }
        let unpacked = RawLayout::new(&sensor(8, 10, Cfa::Grbg), Packing::Unpacked16, 16).unwrap();
        let corrupt = vec![0xFC00 | 5; 32];
        assert_eq!(
            unpacked
                .unpack(&unpacked.pack(&corrupt, Padding::Zero).unwrap())
                .unwrap(),
            corrupt
        );
    }

    #[test]
    fn bad_layouts_are_refused() {
        let s = sensor(3856, 10, Cfa::Grbg);
        assert!(RawLayout::new(&s, Packing::Csi2Raw10, 4819).is_err());
        assert!(RawLayout::new(&s, Packing::Csi2Raw12, 8000).is_err());
        let layout = RawLayout::new(&s, Packing::Unpacked16, 7744).unwrap();
        assert!(layout.pack(&[0; 10], Padding::Zero).is_err());
        assert!(layout.unpack(&[0; 10]).is_err());
    }
}
