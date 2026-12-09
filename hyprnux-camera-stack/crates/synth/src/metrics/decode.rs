//! Output buffers to planes: NV12, I420, BGRA, YUY2 and P010 with explicit
//! strides and plane offsets, in the code domain, the 8-bit domain, or
//! linear light.
//!
//! Formats (the usual FourCC definitions):
//! - NV12: a Y plane, then one interleaved Cb,Cr plane at half width and half
//!   height (8 bits);
//! - I420: Y, then Cb, then Cr planes, each chroma plane at half size;
//! - BGRA: one plane, 4 bytes per pixel in the order B, G, R, A;
//! - YUY2: one plane of 4-byte groups Y0 Cb Y1 Cr (4:2:2);
//! - P010: like NV12 with 16-bit little-endian containers holding 10 bits in
//!   their most significant bits.
//!
//! Colorimetry (ITU-R BT.601 and BT.709): Y′ = Kr·R′ + (1 − Kr − Kb)·G′ +
//! Kb·B′, Cb = (B′ − Y′) / (2(1 − Kb)), Cr = (R′ − Y′) / (2(1 − Kr)), with
//! (Kr, Kb) = (0.299, 0.114) or (0.2126, 0.0722). n-bit codes: full range
//! Y = (2ⁿ − 1)·Y′ and C = (2ⁿ − 1)·C + 2ⁿ⁻¹; limited range Y = (219·Y′ +
//! 16)·2ⁿ⁻⁸ and C = (224·C + 128)·2ⁿ⁻⁸. Transfer: the sRGB decoding function
//! (IEC 61966-2-1) or the inverse of the BT.709 OETF. Decoding upsamples
//! chroma by replication (each chroma sample covers its 2x2 or 2x1 block);
//! the test encoder averages Cb and Cr over that block.

use serde::Serialize;

use super::plane::Plane;
use crate::error::{invalid, SynthError};
use crate::scene::srgb_to_linear;

/// An output pixel format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum PixelFormat {
    Nv12,
    I420,
    Bgra,
    Yuy2,
    P010,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Range {
    Full,
    Limited,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Matrix {
    Bt601,
    Bt709,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Transfer {
    Srgb,
    Bt709,
}

/// How code values map to light.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Colorimetry {
    pub matrix: Matrix,
    pub range: Range,
    pub transfer: Transfer,
}

impl Matrix {
    /// (Kr, Kb).
    pub fn coefficients(self) -> (f64, f64) {
        match self {
            Matrix::Bt601 => (0.299, 0.114),
            Matrix::Bt709 => (0.2126, 0.0722),
        }
    }
}

impl Transfer {
    /// Non-linear signal (0..1) to linear light.
    pub fn to_linear(self, v: f64) -> f64 {
        let v = v.clamp(0.0, 1.0);
        match self {
            Transfer::Srgb => srgb_to_linear(v),
            Transfer::Bt709 => {
                if v < 0.081 {
                    v / 4.5
                } else {
                    ((v + 0.099) / 1.099).powf(1.0 / 0.45)
                }
            }
        }
    }

    /// Linear light (0..1) to the non-linear signal.
    pub fn from_linear(self, l: f64) -> f64 {
        let l = l.clamp(0.0, 1.0);
        match self {
            Transfer::Srgb => {
                if l <= 0.003_130_8 {
                    12.92 * l
                } else {
                    1.055 * l.powf(1.0 / 2.4) - 0.055
                }
            }
            Transfer::Bt709 => {
                if l < 0.018 {
                    4.5 * l
                } else {
                    1.099 * l.powf(0.45) - 0.099
                }
            }
        }
    }
}

/// Normalised R′G′B′ to (Y′, Cb, Cr).
pub fn ycbcr_from_rgb(rgb: [f64; 3], matrix: Matrix) -> [f64; 3] {
    let (kr, kb) = matrix.coefficients();
    let y = kr * rgb[0] + (1.0 - kr - kb) * rgb[1] + kb * rgb[2];
    [
        y,
        (rgb[2] - y) / (2.0 * (1.0 - kb)),
        (rgb[0] - y) / (2.0 * (1.0 - kr)),
    ]
}

/// (Y′, Cb, Cr) to normalised R′G′B′.
pub fn rgb_from_ycbcr(ycc: [f64; 3], matrix: Matrix) -> [f64; 3] {
    let (kr, kb) = matrix.coefficients();
    let kg = 1.0 - kr - kb;
    let r = ycc[0] + 2.0 * (1.0 - kr) * ycc[2];
    let b = ycc[0] + 2.0 * (1.0 - kb) * ycc[1];
    let g = (ycc[0] - kr * r - kb * b) / kg;
    [r, g, b]
}

/// A normalised value to its n-bit code.
pub fn to_code(value: f64, bits: u8, range: Range, chroma: bool) -> u16 {
    let max = f64::from((1u32 << bits) - 1);
    let scale = f64::from(1u32 << (bits - 8));
    let code = match (range, chroma) {
        (Range::Full, false) => max * value,
        (Range::Full, true) => max * value + f64::from(1u32 << (bits - 1)),
        (Range::Limited, false) => (219.0 * value + 16.0) * scale,
        (Range::Limited, true) => (224.0 * value + 128.0) * scale,
    };
    code.round().clamp(0.0, max) as u16
}

/// An n-bit code to its normalised value.
pub fn from_code(code: f64, bits: u8, range: Range, chroma: bool) -> f64 {
    let max = f64::from((1u32 << bits) - 1);
    let scale = f64::from(1u32 << (bits - 8));
    match (range, chroma) {
        (Range::Full, false) => code / max,
        (Range::Full, true) => (code - f64::from(1u32 << (bits - 1))) / max,
        (Range::Limited, false) => (code / scale - 16.0) / 219.0,
        (Range::Limited, true) => (code / scale - 128.0) / 224.0,
    }
}

/// Where one plane of a buffer starts and how far apart its rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PlaneLayout {
    pub offset: usize,
    pub stride: usize,
}

/// A validated buffer layout.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ImageLayout {
    pub format: PixelFormat,
    pub width: usize,
    pub height: usize,
    pub planes: Vec<PlaneLayout>,
}

fn align(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

impl ImageLayout {
    /// (bytes per row, rows) of each plane.
    fn plane_shapes(format: PixelFormat, width: usize, height: usize) -> Vec<(usize, usize)> {
        let (cw, ch) = (width.div_ceil(2), height.div_ceil(2));
        match format {
            PixelFormat::Nv12 => vec![(width, height), (2 * cw, ch)],
            PixelFormat::I420 => vec![(width, height), (cw, ch), (cw, ch)],
            PixelFormat::Bgra => vec![(4 * width, height)],
            PixelFormat::Yuy2 => vec![(2 * width, height)],
            PixelFormat::P010 => vec![(2 * width, height), (4 * cw, ch)],
        }
    }

    /// A layout from explicit planes; refused when a plane is missing, a
    /// stride is short, or YUY2 has an odd width.
    pub fn new(
        format: PixelFormat,
        width: usize,
        height: usize,
        planes: Vec<PlaneLayout>,
    ) -> Result<Self, SynthError> {
        let shapes = Self::plane_shapes(format, width, height);
        if width == 0 || height == 0 || planes.len() != shapes.len() {
            return Err(invalid(
                "image layout",
                format!("{format:?} {width}x{height} with {} planes", planes.len()),
            ));
        }
        if format == PixelFormat::Yuy2 && !width.is_multiple_of(2) {
            return Err(invalid("image layout", "YUY2 needs an even width"));
        }
        for (plane, (bytes, _)) in planes.iter().zip(&shapes) {
            if plane.stride < *bytes {
                return Err(invalid(
                    "image layout",
                    format!("stride {} below {bytes}", plane.stride),
                ));
            }
        }
        Ok(Self {
            format,
            width,
            height,
            planes,
        })
    }

    /// The packed layout of the design's output table: strides aligned to
    /// `stride_align` bytes, each plane after the first at the previous
    /// plane's end aligned to `plane_align`.
    pub fn aligned(
        format: PixelFormat,
        width: usize,
        height: usize,
        stride_align: usize,
        plane_align: usize,
    ) -> Result<Self, SynthError> {
        let mut planes = Vec::new();
        let mut offset = 0;
        for (bytes, rows) in Self::plane_shapes(format, width, height) {
            let stride = align(bytes, stride_align.max(1));
            planes.push(PlaneLayout { offset, stride });
            offset = align(offset + stride * rows, plane_align.max(1));
        }
        Self::new(format, width, height, planes)
    }

    /// The bytes a buffer needs: the end of the last plane's last row.
    pub fn min_bytes(&self) -> usize {
        Self::plane_shapes(self.format, self.width, self.height)
            .iter()
            .zip(&self.planes)
            .map(|(&(bytes, rows), p)| p.offset + p.stride * (rows - 1) + bytes)
            .max()
            .unwrap_or(0)
    }

    /// The bytes a writer stores: every plane's rows without their padding.
    pub fn payload_bytes(&self) -> usize {
        Self::plane_shapes(self.format, self.width, self.height)
            .iter()
            .map(|(bytes, rows)| bytes * rows)
            .sum()
    }

    /// The sample depth of the format.
    pub fn bits(&self) -> u8 {
        if self.format == PixelFormat::P010 {
            10
        } else {
            8
        }
    }
}

/// A decoded buffer, in code values.
#[derive(Debug, Clone, PartialEq)]
pub enum Decoded {
    /// Y′CbCr codes; chroma planes at their stored size, each chroma sample
    /// covering `chroma_block` luma samples.
    Yuv {
        bits: u8,
        y: Plane,
        cb: Plane,
        cr: Plane,
        chroma_block: (usize, usize),
    },
    /// R′G′B′ codes (8 bits).
    Rgb { r: Plane, g: Plane, b: Plane },
}

fn read_u16(bytes: &[u8], at: usize) -> f64 {
    f64::from(u16::from_le_bytes([bytes[at], bytes[at + 1]]) >> 6)
}

/// Decodes `bytes` laid out as `layout`.
pub fn decode(bytes: &[u8], layout: &ImageLayout) -> Result<Decoded, SynthError> {
    if bytes.len() < layout.min_bytes() {
        return Err(invalid(
            "decode",
            format!(
                "{} bytes for a layout of {}",
                bytes.len(),
                layout.min_bytes()
            ),
        ));
    }
    let (w, h) = (layout.width, layout.height);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let p = &layout.planes;
    let at8 = |plane: usize, x: usize, y: usize| {
        f64::from(bytes[p[plane].offset + y * p[plane].stride + x])
    };
    match layout.format {
        PixelFormat::Nv12 => Ok(Decoded::Yuv {
            bits: 8,
            y: Plane::from_fn(w, h, |x, y| at8(0, x, y))?,
            cb: Plane::from_fn(cw, ch, |x, y| at8(1, 2 * x, y))?,
            cr: Plane::from_fn(cw, ch, |x, y| at8(1, 2 * x + 1, y))?,
            chroma_block: (2, 2),
        }),
        PixelFormat::I420 => Ok(Decoded::Yuv {
            bits: 8,
            y: Plane::from_fn(w, h, |x, y| at8(0, x, y))?,
            cb: Plane::from_fn(cw, ch, |x, y| at8(1, x, y))?,
            cr: Plane::from_fn(cw, ch, |x, y| at8(2, x, y))?,
            chroma_block: (2, 2),
        }),
        PixelFormat::P010 => {
            let at16 = |plane: usize, x: usize, y: usize| {
                read_u16(bytes, p[plane].offset + y * p[plane].stride + 2 * x)
            };
            Ok(Decoded::Yuv {
                bits: 10,
                y: Plane::from_fn(w, h, |x, y| at16(0, x, y))?,
                cb: Plane::from_fn(cw, ch, |x, y| at16(1, 2 * x, y))?,
                cr: Plane::from_fn(cw, ch, |x, y| at16(1, 2 * x + 1, y))?,
                chroma_block: (2, 2),
            })
        }
        PixelFormat::Yuy2 => Ok(Decoded::Yuv {
            bits: 8,
            y: Plane::from_fn(w, h, |x, y| at8(0, 2 * x, y))?,
            cb: Plane::from_fn(w / 2, h, |x, y| at8(0, 4 * x + 1, y))?,
            cr: Plane::from_fn(w / 2, h, |x, y| at8(0, 4 * x + 3, y))?,
            chroma_block: (2, 1),
        }),
        PixelFormat::Bgra => Ok(Decoded::Rgb {
            r: Plane::from_fn(w, h, |x, y| at8(0, 4 * x + 2, y))?,
            g: Plane::from_fn(w, h, |x, y| at8(0, 4 * x + 1, y))?,
            b: Plane::from_fn(w, h, |x, y| at8(0, 4 * x, y))?,
        }),
    }
}

impl Decoded {
    pub fn width(&self) -> usize {
        match self {
            Decoded::Yuv { y, .. } => y.width(),
            Decoded::Rgb { r, .. } => r.width(),
        }
    }

    pub fn height(&self) -> usize {
        match self {
            Decoded::Yuv { y, .. } => y.height(),
            Decoded::Rgb { r, .. } => r.height(),
        }
    }

    /// Luma codes scaled to 8 bits (the 8-bit domain): Y codes of a Y′CbCr
    /// buffer, or Y′ of an RGB buffer's codes through `matrix`.
    pub fn luma_8bit(&self, matrix: Matrix) -> Result<Plane, SynthError> {
        match self {
            Decoded::Yuv { bits, y, .. } => {
                let scale = f64::from(1u32 << (bits - 8));
                Plane::new(
                    y.width(),
                    y.height(),
                    y.data().iter().map(|v| v / scale).collect(),
                )
            }
            Decoded::Rgb { r, g, b } => {
                let (kr, kb) = matrix.coefficients();
                let kg = 1.0 - kr - kb;
                Plane::from_fn(r.width(), r.height(), |x, y| {
                    kr * r.get(x, y) + kg * g.get(x, y) + kb * b.get(x, y)
                })
            }
        }
    }

    /// Normalised non-linear R′G′B′ (0..1, unclamped).
    pub fn rgb_nonlinear(&self, colorimetry: Colorimetry) -> Result<[Plane; 3], SynthError> {
        match self {
            Decoded::Rgb { r, g, b } => {
                let norm = |p: &Plane| {
                    Plane::new(
                        p.width(),
                        p.height(),
                        p.data().iter().map(|v| v / 255.0).collect(),
                    )
                };
                Ok([norm(r)?, norm(g)?, norm(b)?])
            }
            Decoded::Yuv {
                bits,
                y,
                cb,
                cr,
                chroma_block,
            } => {
                let (bx, by) = *chroma_block;
                let range = colorimetry.range;
                let pixel = |x: usize, yy: usize| {
                    let ycc = [
                        from_code(y.get(x, yy), *bits, range, false),
                        from_code(cb.get(x / bx, yy / by), *bits, range, true),
                        from_code(cr.get(x / bx, yy / by), *bits, range, true),
                    ];
                    rgb_from_ycbcr(ycc, colorimetry.matrix)
                };
                let (w, h) = (y.width(), y.height());
                Ok([
                    Plane::from_fn(w, h, |x, yy| pixel(x, yy)[0])?,
                    Plane::from_fn(w, h, |x, yy| pixel(x, yy)[1])?,
                    Plane::from_fn(w, h, |x, yy| pixel(x, yy)[2])?,
                ])
            }
        }
    }

    /// Linear-light RGB (0..1) through the transfer's decoding function.
    pub fn rgb_linear(&self, colorimetry: Colorimetry) -> Result<[Plane; 3], SynthError> {
        let [r, g, b] = self.rgb_nonlinear(colorimetry)?;
        let linear = |p: Plane| {
            let data = p
                .data()
                .iter()
                .map(|&v| colorimetry.transfer.to_linear(v))
                .collect();
            Plane::new(p.width(), p.height(), data)
        };
        Ok([linear(r)?, linear(g)?, linear(b)?])
    }
}

/// Encodes normalised non-linear R′G′B′ planes into `layout` (the test
/// encoder: chroma is the mean Cb, Cr over each block; BGRA alpha is 255;
/// padding is zero).
pub fn encode(
    rgb: &[Plane; 3],
    layout: &ImageLayout,
    colorimetry: Colorimetry,
) -> Result<Vec<u8>, SynthError> {
    let (w, h) = (layout.width, layout.height);
    if rgb.iter().any(|p| p.width() != w || p.height() != h) {
        return Err(invalid("encode", "planes and layout differ in size"));
    }
    let mut out = vec![0u8; layout.min_bytes()];
    let p = layout.planes.clone();
    let bits = layout.bits();
    let range = colorimetry.range;
    let ycc = |x: usize, y: usize| {
        ycbcr_from_rgb(
            [rgb[0].get(x, y), rgb[1].get(x, y), rgb[2].get(x, y)],
            colorimetry.matrix,
        )
    };
    // Mean chroma over the block at (cx, cy).
    let chroma = |cx: usize, cy: usize, bx: usize, by: usize| {
        let (mut cb, mut cr, mut n) = (0.0, 0.0, 0.0);
        for y in cy * by..((cy + 1) * by).min(h) {
            for x in cx * bx..((cx + 1) * bx).min(w) {
                let v = ycc(x, y);
                cb += v[1];
                cr += v[2];
                n += 1.0;
            }
        }
        (
            to_code(cb / n, bits, range, true),
            to_code(cr / n, bits, range, true),
        )
    };
    let put16 = |out: &mut [u8], at: usize, code: u16| {
        out[at..at + 2].copy_from_slice(&(code << 6).to_le_bytes());
    };
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    match layout.format {
        PixelFormat::Bgra => {
            for y in 0..h {
                for x in 0..w {
                    let at = p[0].offset + y * p[0].stride + 4 * x;
                    let v = |c: usize| to_code(rgb[c].get(x, y), 8, Range::Full, false) as u8;
                    out[at..at + 4].copy_from_slice(&[v(2), v(1), v(0), 255]);
                }
            }
        }
        PixelFormat::Yuy2 => {
            for y in 0..h {
                for cx in 0..w / 2 {
                    let (cb, cr) = chroma(cx, y, 2, 1);
                    let at = p[0].offset + y * p[0].stride + 4 * cx;
                    let y0 = to_code(ycc(2 * cx, y)[0], 8, range, false) as u8;
                    let y1 = to_code(ycc(2 * cx + 1, y)[0], 8, range, false) as u8;
                    out[at..at + 4].copy_from_slice(&[y0, cb as u8, y1, cr as u8]);
                }
            }
        }
        PixelFormat::Nv12 | PixelFormat::I420 | PixelFormat::P010 => {
            for y in 0..h {
                for x in 0..w {
                    let code = to_code(ycc(x, y)[0], bits, range, false);
                    if bits == 10 {
                        put16(&mut out, p[0].offset + y * p[0].stride + 2 * x, code);
                    } else {
                        out[p[0].offset + y * p[0].stride + x] = code as u8;
                    }
                }
            }
            for cy in 0..ch {
                for cx in 0..cw {
                    let (cb, cr) = chroma(cx, cy, 2, 2);
                    match layout.format {
                        PixelFormat::Nv12 => {
                            let at = p[1].offset + cy * p[1].stride + 2 * cx;
                            out[at] = cb as u8;
                            out[at + 1] = cr as u8;
                        }
                        PixelFormat::I420 => {
                            out[p[1].offset + cy * p[1].stride + cx] = cb as u8;
                            out[p[2].offset + cy * p[2].stride + cx] = cr as u8;
                        }
                        _ => {
                            let at = p[1].offset + cy * p[1].stride + 4 * cx;
                            put16(&mut out, at, cb);
                            put16(&mut out, at + 2, cr);
                        }
                    }
                }
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BT709_LIMITED: Colorimetry = Colorimetry {
        matrix: Matrix::Bt709,
        range: Range::Limited,
        transfer: Transfer::Bt709,
    };

    #[test]
    fn the_nv12_table_layout_matches_the_design() {
        // 1920x1080: stride 1920, UV at 2 076 672, 3 117 056 B with the
        // buffer rounded to 4096.
        let layout = ImageLayout::aligned(PixelFormat::Nv12, 1920, 1080, 64, 4096).unwrap();
        assert_eq!(layout.planes[0].stride, 1920);
        assert_eq!(layout.planes[1].offset, 2_076_672);
        assert_eq!(align(layout.min_bytes(), 4096), 3_117_056);
    }

    #[test]
    fn codes_round_trip_in_both_ranges() {
        for bits in [8u8, 10] {
            for range in [Range::Full, Range::Limited] {
                for chroma in [false, true] {
                    let v = if chroma { 0.2 } else { 0.6 };
                    let code = to_code(v, bits, range, chroma);
                    let back = from_code(f64::from(code), bits, range, chroma);
                    let step = 1.0 / f64::from((1u32 << bits) - 1);
                    assert!((back - v).abs() <= step, "{bits} {range:?} {chroma}");
                }
            }
        }
        assert_eq!(to_code(0.0, 10, Range::Limited, false), 64);
        assert_eq!(to_code(1.0, 10, Range::Limited, false), 940);
        assert_eq!(to_code(0.0, 8, Range::Limited, true), 128);
        let rgb = [0.3, 0.6, 0.9];
        let back = rgb_from_ycbcr(ycbcr_from_rgb(rgb, Matrix::Bt601), Matrix::Bt601);
        assert!(back.iter().zip(rgb).all(|(a, b)| (a - b).abs() < 1e-12));
        for t in [Transfer::Srgb, Transfer::Bt709] {
            for l in [0.001, 0.01, 0.2, 0.9] {
                assert!((t.to_linear(t.from_linear(l)) - l).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn every_format_decodes_what_it_encodes() {
        let (w, h) = (6, 4);
        let rgb = [
            Plane::from_fn(w, h, |x, _| 0.1 + 0.1 * x as f64).unwrap(),
            Plane::from_fn(w, h, |_, y| 0.2 + 0.1 * y as f64).unwrap(),
            Plane::from_fn(w, h, |x, y| 0.5 + 0.02 * (x + y) as f64).unwrap(),
        ];
        for format in [
            PixelFormat::Nv12,
            PixelFormat::I420,
            PixelFormat::Bgra,
            PixelFormat::Yuy2,
            PixelFormat::P010,
        ] {
            let layout = ImageLayout::aligned(format, w, h, 16, 64).unwrap();
            let bytes = encode(&rgb, &layout, BT709_LIMITED).unwrap();
            let decoded = decode(&bytes, &layout).unwrap();
            let back = decoded.rgb_nonlinear(BT709_LIMITED).unwrap();
            // Luma is exact to a code; chroma is a block mean, so compare the
            // block means of each channel.
            let luma = decoded.luma_8bit(Matrix::Bt709).unwrap();
            let y_true = ycbcr_from_rgb(
                [rgb[0].get(3, 2), rgb[1].get(3, 2), rgb[2].get(3, 2)],
                Matrix::Bt709,
            )[0];
            let y_code = if format == PixelFormat::Bgra {
                y_true * 255.0
            } else {
                219.0 * y_true + 16.0
            };
            assert!((luma.get(3, 2) - y_code).abs() < 0.6, "{format:?}");
            for c in 0..3 {
                let mean = |p: &Plane| p.mean();
                assert!(
                    (mean(&back[c]) - mean(&rgb[c])).abs() < 0.01,
                    "{format:?} {c}"
                );
            }
        }
        let short = ImageLayout::new(
            PixelFormat::Nv12,
            4,
            2,
            vec![
                PlaneLayout {
                    offset: 0,
                    stride: 3,
                },
                PlaneLayout {
                    offset: 8,
                    stride: 4,
                },
            ],
        );
        assert!(short.is_err());
        let layout = ImageLayout::aligned(PixelFormat::P010, 4, 2, 1, 1).unwrap();
        assert!(decode(&[0u8; 4], &layout).is_err());
    }
}
