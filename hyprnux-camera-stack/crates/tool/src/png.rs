//! A lossless 8-bit RGB PNG writer with no image or compression crate: the
//! zlib stream is made of stored (uncompressed) deflate blocks, and the
//! CRC-32 and Adler-32 checksums are computed here.
//!
//! Every row is written with filter 0 (none). The image data goes out in
//! one IDAT chunk per stored block (at most 65 535 bytes of scanlines), the
//! zlib header in the first and the Adler-32 trailer in a last chunk of its
//! own, so the writer holds one block at a time, never the whole stream.

use std::io::{self, Write};

/// The PNG signature.
pub const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
/// The largest stored deflate block.
pub const STORED_MAX: usize = 65_535;

/// The CRC-32 table (IEEE 802.3, reflected polynomial 0xEDB88320).
const CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut n = 0;
    while n < 256 {
        let mut c = n as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            k += 1;
        }
        table[n] = c;
        n += 1;
    }
    table
};

/// A running CRC-32.
#[derive(Debug, Clone, Copy)]
pub struct Crc32(u32);

impl Default for Crc32 {
    fn default() -> Self {
        Crc32(0xFFFF_FFFF)
    }
}

impl Crc32 {
    pub fn update(&mut self, bytes: &[u8]) {
        let mut c = self.0;
        for &b in bytes {
            c = CRC_TABLE[((c ^ u32::from(b)) & 0xFF) as usize] ^ (c >> 8);
        }
        self.0 = c;
    }

    pub fn value(self) -> u32 {
        self.0 ^ 0xFFFF_FFFF
    }
}

/// The CRC-32 of `bytes`.
pub fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = Crc32::default();
    crc.update(bytes);
    crc.value()
}

/// A running Adler-32.
#[derive(Debug, Clone, Copy)]
pub struct Adler32 {
    a: u32,
    b: u32,
}

impl Default for Adler32 {
    fn default() -> Self {
        Adler32 { a: 1, b: 0 }
    }
}

impl Adler32 {
    const MOD: u32 = 65_521;
    /// The most bytes summed before a reduction keeps `b` within u32.
    const RUN: usize = 5552;

    pub fn update(&mut self, bytes: &[u8]) {
        for run in bytes.chunks(Self::RUN) {
            for &byte in run {
                self.a += u32::from(byte);
                self.b += self.a;
            }
            self.a %= Self::MOD;
            self.b %= Self::MOD;
        }
    }

    pub fn value(self) -> u32 {
        (self.b << 16) | self.a
    }
}

/// The Adler-32 of `bytes`.
pub fn adler32(bytes: &[u8]) -> u32 {
    let mut adler = Adler32::default();
    adler.update(bytes);
    adler.value()
}

/// A refused image, or the writer's error.
#[derive(Debug)]
pub enum PngError {
    Size {
        width: u32,
        height: u32,
    },
    Length {
        got: usize,
        want: usize,
        width: u32,
        height: u32,
    },
    Io(io::Error),
}

impl std::fmt::Display for PngError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PngError::Size { width, height } => write!(
                f,
                "an image of {width}x{height} is empty or above 2^31-1 a side"
            ),
            PngError::Length {
                got,
                want,
                width,
                height,
            } => write!(f, "{got} RGB bytes, not {want} for {width}x{height}"),
            PngError::Io(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for PngError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            PngError::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<io::Error> for PngError {
    fn from(error: io::Error) -> Self {
        PngError::Io(error)
    }
}

fn chunk(out: &mut impl Write, kind: &[u8; 4], parts: &[&[u8]]) -> io::Result<()> {
    let len: usize = parts.iter().map(|p| p.len()).sum();
    let len = u32::try_from(len).map_err(|_| io::Error::other("a chunk above 4 GiB"))?;
    out.write_all(&len.to_be_bytes())?;
    out.write_all(kind)?;
    let mut crc = Crc32::default();
    crc.update(kind);
    for part in parts {
        out.write_all(part)?;
        crc.update(part);
    }
    out.write_all(&crc.value().to_be_bytes())
}

/// Writes `rgb` (`height` rows of `width` R, G, B bytes, no padding) as an
/// 8-bit RGB PNG into `out`.
pub fn write_rgb(
    out: &mut impl Write,
    width: u32,
    height: u32,
    rgb: &[u8],
) -> Result<(), PngError> {
    let side = 1..=i32::MAX as u32;
    if !side.contains(&width) || !side.contains(&height) {
        return Err(PngError::Size { width, height });
    }
    let row = width as usize * 3;
    let want = row * height as usize;
    if rgb.len() != want {
        return Err(PngError::Length {
            got: rgb.len(),
            want,
            width,
            height,
        });
    }
    out.write_all(&SIGNATURE)?;
    let mut ihdr = [0u8; 13];
    ihdr[..4].copy_from_slice(&width.to_be_bytes());
    ihdr[4..8].copy_from_slice(&height.to_be_bytes());
    // Bit depth 8, colour type 2 (RGB), deflate, filter method 0, no
    // interlace.
    ihdr[8..].copy_from_slice(&[8, 2, 0, 0, 0]);
    chunk(out, b"IHDR", &[&ihdr])?;

    // The scanline stream: per row, filter byte 0 then the row.
    let line = row + 1;
    let total = line * height as usize;
    let mut adler = Adler32::default();
    let mut block = vec![0u8; STORED_MAX.min(total)];
    let mut at = 0usize;
    let mut first = true;
    while at < total {
        let n = STORED_MAX.min(total - at);
        let data = &mut block[..n];
        let mut filled = 0;
        while filled < n {
            let p = at + filled;
            let (r, offset) = (p / line, p % line);
            if offset == 0 {
                data[filled] = 0;
                filled += 1;
                continue;
            }
            let take = (line - offset).min(n - filled);
            let src = r * row + offset - 1;
            data[filled..filled + take].copy_from_slice(&rgb[src..src + take]);
            filled += take;
        }
        adler.update(data);
        at += n;
        let last = at == total;
        let len = n as u16;
        let header = [
            u8::from(last),
            len as u8,
            (len >> 8) as u8,
            !len as u8,
            (!len >> 8) as u8,
        ];
        // zlib: deflate, 32 KiB window, no dictionary, fastest level
        // (0x7801 is a multiple of 31).
        let zlib: &[u8] = if first { &[0x78, 0x01] } else { &[] };
        first = false;
        chunk(out, b"IDAT", &[zlib, &header, data])?;
    }
    chunk(out, b"IDAT", &[&adler.value().to_be_bytes()])?;
    chunk(out, b"IEND", &[])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A reader of what [`write_rgb`] writes, and nothing else: the chunks
    /// and their CRCs, the zlib header, stored blocks only, the Adler-32,
    /// filter 0 rows. Returns the size and the RGB bytes.
    fn read_stored(png: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
        let rest = png.strip_prefix(&SIGNATURE[..]).ok_or("no signature")?;
        let mut at = 0;
        let (mut width, mut height) = (0, 0);
        let mut zlib = Vec::new();
        let mut ended = false;
        while at < rest.len() {
            let len = u32::from_be_bytes(rest[at..at + 4].try_into().map_err(|_| "len")?) as usize;
            let kind = &rest[at + 4..at + 8];
            let data = &rest[at + 8..at + 8 + len];
            let crc = u32::from_be_bytes(
                rest[at + 8 + len..at + 12 + len]
                    .try_into()
                    .map_err(|_| "crc")?,
            );
            if crc32(&rest[at + 4..at + 8 + len]) != crc {
                return Err(format!("bad CRC in {:?}", std::str::from_utf8(kind)));
            }
            match kind {
                b"IHDR" => {
                    width = u32::from_be_bytes(data[..4].try_into().map_err(|_| "w")?);
                    height = u32::from_be_bytes(data[4..8].try_into().map_err(|_| "h")?);
                    if data[8..] != [8, 2, 0, 0, 0] {
                        return Err("not 8-bit RGB".into());
                    }
                }
                b"IDAT" => zlib.extend_from_slice(data),
                b"IEND" => ended = true,
                _ => return Err("an unexpected chunk".into()),
            }
            at += 12 + len;
        }
        if !ended || zlib.len() < 6 || (u32::from(zlib[0]) << 8 | u32::from(zlib[1])) % 31 != 0 {
            return Err("no IEND or a bad zlib header".into());
        }
        let mut stream = Vec::new();
        let mut p = 2;
        loop {
            let last = zlib[p] & 1 != 0;
            if zlib[p] & 6 != 0 {
                return Err("not a stored block".into());
            }
            let len = usize::from(u16::from_le_bytes([zlib[p + 1], zlib[p + 2]]));
            let nlen = u16::from_le_bytes([zlib[p + 3], zlib[p + 4]]);
            if nlen != !(len as u16) {
                return Err("LEN and NLEN disagree".into());
            }
            stream.extend_from_slice(&zlib[p + 5..p + 5 + len]);
            p += 5 + len;
            if last {
                break;
            }
        }
        let adler = u32::from_be_bytes(zlib[p..p + 4].try_into().map_err(|_| "adler")?);
        if adler != adler32(&stream) || p + 4 != zlib.len() {
            return Err("bad Adler-32 or trailing bytes".into());
        }
        let line = width as usize * 3 + 1;
        if stream.len() != line * height as usize {
            return Err("the scanlines' length".into());
        }
        let mut rgb = Vec::with_capacity(stream.len());
        for row in stream.chunks(line) {
            if row[0] != 0 {
                return Err("a filter other than 0".into());
            }
            rgb.extend_from_slice(&row[1..]);
        }
        Ok((width, height, rgb))
    }

    fn round_trip(width: u32, height: u32) {
        let rgb: Vec<u8> = (0..width as usize * height as usize * 3)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
            .collect();
        let mut png = Vec::new();
        write_rgb(&mut png, width, height, &rgb).unwrap();
        let (w, h, back) = read_stored(&png).unwrap();
        assert_eq!((w, h), (width, height));
        assert_eq!(back, rgb, "{width}x{height}");
    }

    #[test]
    fn the_checksums_of_known_strings() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32(&[]), 1);
        // Above one reduction run of 0xFF bytes, against the plain sums.
        let ones = vec![0xFFu8; 70_000];
        let (mut a, mut b) = (1u64, 0u64);
        for &x in &ones {
            a = (a + u64::from(x)) % 65_521;
            b = (b + a) % 65_521;
        }
        assert_eq!(adler32(&ones), ((b << 16) | a) as u32);
    }

    #[test]
    fn images_read_back_byte_for_byte() {
        round_trip(1, 1);
        round_trip(7, 3);
        // One block exactly, then one byte over, then several blocks with
        // rows split across them.
        round_trip(21_845, 1);
        round_trip(21_845, 2);
        round_trip(1000, 70);
    }

    #[test]
    fn a_wrong_length_or_size_is_refused() {
        let mut out = Vec::new();
        assert!(matches!(
            write_rgb(&mut out, 2, 2, &[0; 11]),
            Err(PngError::Length { .. })
        ));
        assert!(matches!(
            write_rgb(&mut out, 0, 2, &[]),
            Err(PngError::Size { .. })
        ));
    }
}
