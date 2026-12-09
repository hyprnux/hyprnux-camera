//! What one floor stream is: the raw frame it reads, the window of it each
//! reduction covers, the NV12 output it writes, and the per-frame colour
//! words (white balance, colour matrix, black level folded into one integer
//! matrix) and tone table both the kernels and the CPU reference use.

use hyprnux_camera_stack_isp::{
    FrameColour, FrameParams, OutputError, OutputFormat, OutputLayout, ParamError, PlanRequest,
    Rect, ReductionMode, RowAlign, ToneCurve,
};

use crate::abi::{self, push, Reduce, BLACK, BLOCK_H, BLOCK_W, LIN_MAX, MATRIX_SHIFT, WHITE};

/// The OV08X40's full mode, CSI-2 RAW10 packed (5 bytes per 4 samples).
pub const RAW_WIDTH: u32 = 3856;
pub const RAW_HEIGHT: u32 = 2176;
/// The packed line's bytes, and the line pitch when nothing pads it; a
/// capture may pad each line (the IPU6's bytesperline is 4864):
/// [`Geometry::with_raw_stride`].
pub const RAW_STRIDE: u32 = 4820;

/// The full-size output: the sensor's active columns 2..3854, every row.
pub const FULL: (u32, u32) = (3852, 2176);
/// The window the factor 2 and 3 reductions cover: 3840x2160 from (8, 8),
/// centred in the active area, a multiple of 12 by 6 samples.
pub const WINDOW_ORIGIN: (u32, u32) = (8, 8);
pub const WINDOW: (u32, u32) = (3840, 2160);

/// The bench's white balance (R, Gr, Gb, B): the full ISP bench's.
pub const BENCH_WHITE_BALANCE: [f64; 4] = [1.85, 1.0, 1.0, 1.55];
/// The bench's camera-to-sRGB matrix: not an identity, rows summing to one,
/// so the matrix costs what a calibrated one would.
pub const BENCH_CCM: [[f64; 3]; 3] = [
    [1.6, -0.45, -0.15],
    [-0.25, 1.5, -0.25],
    [-0.05, -0.55, 1.6],
];

/// A size or value the floor cannot run with.
#[derive(Debug, thiserror::Error)]
pub enum SetupError {
    #[error(transparent)]
    Output(#[from] OutputError),
    #[error(transparent)]
    Param(#[from] ParamError),
    #[error("{0}")]
    Value(String),
}

/// One stream's geometry: where the reduction reads and where it writes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Geometry {
    pub reduce: Reduce,
    /// The raw sample of output (0, 0)'s window, (even, even).
    pub origin: (u32, u32),
    pub output: OutputLayout,
    /// Bytes from one packed raw line to the next (the capture's
    /// bytesperline): [`RAW_STRIDE`] unless the capture pads its lines.
    pub raw_stride: u32,
}

impl Geometry {
    /// The reduction's stream over the OV08X40 frame: full size for
    /// [`Reduce::Bilinear`], else the 3840x2160 window over the factor;
    /// packed lines of [`RAW_STRIDE`] bytes, no padding.
    pub fn new(reduce: Reduce) -> Result<Geometry, SetupError> {
        let (origin, (w, h)) = match reduce.factor() {
            1 => ((2, 0), FULL),
            f => (WINDOW_ORIGIN, (WINDOW.0 / f, WINDOW.1 / f)),
        };
        let output = OutputLayout::new(OutputFormat::Nv12, w, h, RowAlign::DEFAULT)?;
        let geometry = Geometry {
            reduce,
            origin,
            output,
            raw_stride: RAW_STRIDE,
        };
        geometry.check()?;
        Ok(geometry)
    }

    /// The same stream over raw lines `stride` bytes apart: each line's
    /// [`RAW_STRIDE`] packed bytes, then the capture's padding, never read.
    /// Refused below the packed line, and off a 4-byte step: the kernels
    /// address the frame in 32-bit words.
    pub fn with_raw_stride(self, stride: u32) -> Result<Geometry, SetupError> {
        if stride < RAW_STRIDE || !stride.is_multiple_of(4) {
            return Err(SetupError::Value(format!(
                "packed lines of {RAW_STRIDE} bytes read on a pitch of at least {RAW_STRIDE} \
                 bytes, a multiple of 4, not {stride}"
            )));
        }
        if u64::from(stride) * u64::from(RAW_HEIGHT) > u64::from(u32::MAX) {
            return Err(SetupError::Value(format!(
                "a raw frame of {RAW_HEIGHT} lines of {stride} bytes exceeds 2^32 bytes"
            )));
        }
        Ok(Geometry {
            raw_stride: stride,
            ..self
        })
    }

    fn check(&self) -> Result<(), SetupError> {
        let (w, h) = self.size();
        if w % BLOCK_W != 0 || h % BLOCK_H != 0 {
            return Err(SetupError::Value(format!(
                "an output of {w}x{h} is not whole {BLOCK_W}x{BLOCK_H} blocks"
            )));
        }
        let planes = self.output.planes();
        if planes.len() != 2
            || planes
                .iter()
                .any(|p| p.offset % 4 != 0 || p.stride % 4 != 0)
        {
            return Err(SetupError::Value("NV12 planes not word-aligned".into()));
        }
        Ok(())
    }

    pub fn size(&self) -> (u32, u32) {
        (self.output.width(), self.output.height())
    }

    /// Invocations across and down: one per block.
    pub fn blocks(&self) -> (u32, u32) {
        let (w, h) = self.size();
        (w / BLOCK_W, h / BLOCK_H)
    }

    /// The raw frame's bytes, its lines' padding included.
    pub fn raw_bytes(&self) -> usize {
        self.raw_stride as usize * RAW_HEIGHT as usize
    }

    /// The output buffer's bytes (the layout's, page-aligned).
    pub fn output_bytes(&self) -> usize {
        self.output.size() as usize
    }

    /// The raw rectangle the stream reads: output pixel (i, j) covers raw
    /// `origin + (i, j)·factor` over `factor` × `factor` pixels.
    pub fn window(&self) -> Rect {
        let f = self.reduce.factor();
        let (w, h) = self.size();
        Rect {
            x: self.origin.0,
            y: self.origin.1,
            width: w * f,
            height: h * f,
        }
    }

    /// The full pipeline's plan request for this stream (one read
    /// window): the same output size, [`Geometry::window`] as its crop and,
    /// when the floor reduces, the footprint mode, so each output pixel of
    /// both paths reads the same raw pixels. The rule's own mode at factor
    /// 2 and 3 is the even 4x4 block; at factor 2 its centre sits one raw
    /// pixel up and left of the footprint's (half an output pixel).
    pub fn full_request(&self) -> PlanRequest {
        let (w, h) = self.size();
        let mut request = PlanRequest::new(w, h);
        request.crop = Some(self.window());
        if self.reduce.factor() > 1 {
            request.mode_override = Some(ReductionMode::Footprint);
        }
        request
    }
}

/// The colour stage's integers for a reduction: per output channel i,
/// `lin_i = clamp((Σ_j m[i][j]·X_j + m[i][3]) >> MATRIX_SHIFT, 0, LIN_MAX)`
/// on the reduction's channel sums X (black included, `sum_scale` times the
/// mean sample).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColourWords {
    pub m: [[i32; 4]; 3],
}

impl ColourWords {
    /// White balance `wb` (R, Gr, Gb, B; the greens share the mean gain)
    /// then `ccm`, black 64 and white 1023 mapped to 0 and [`LIN_MAX`].
    pub fn new(
        reduce: Reduce,
        wb: [f64; 4],
        ccm: [[f64; 3]; 3],
    ) -> Result<ColourWords, SetupError> {
        let gains = [wb[0], 0.5 * (wb[1] + wb[2]), wb[3]];
        ColourWords::from_gains(reduce, gains, ccm.map(|r| [r[0], r[1], r[2], 0.0]))
    }

    /// The frame's colour, as the full pipeline's S8 reads it
    /// ([`FrameColour::of`]): white balance, digital and residual gain
    /// folded together, then the CCM with its offset.
    pub fn of_frame(reduce: Reduce, frame: &FrameParams) -> Result<ColourWords, SetupError> {
        let colour = FrameColour::of(frame)?;
        ColourWords::from_gains(
            reduce,
            colour.gains.map(f64::from),
            colour.ccm.map(|r| r.map(f64::from)),
        )
    }

    /// Per-channel `gains` (R, G, B) then `ccm` (rows of 3 coefficients
    /// and an offset in linear 0..=1 units), black 64 and white 1023
    /// mapped to 0 and [`LIN_MAX`].
    pub fn from_gains(
        reduce: Reduce,
        gains: [f64; 3],
        ccm: [[f64; 4]; 3],
    ) -> Result<ColourWords, SetupError> {
        let s = f64::from(reduce.sum_scale());
        let unit = f64::from(LIN_MAX as u32) / f64::from(WHITE - BLACK) / s;
        let one = f64::from(1u32 << MATRIX_SHIFT);
        let black = i64::from(BLACK) * i64::from(reduce.sum_scale());
        let mut m = [[0i32; 4]; 3];
        for (row, ccm_row) in m.iter_mut().zip(ccm) {
            let lift = (ccm_row[3] * f64::from(LIN_MAX as u32) * one).round();
            if lift.is_nan() || lift.abs() >= f64::from(1u32 << 30) {
                return Err(SetupError::Value(format!("matrix offset {lift}")));
            }
            let mut offset = (1i64 << (MATRIX_SHIFT - 1)) + lift as i64;
            for j in 0..3 {
                let k = (unit * ccm_row[j] * gains[j] * one).round();
                if k.is_nan() || k.abs() >= f64::from(1u32 << 20) {
                    return Err(SetupError::Value(format!("matrix word {k}")));
                }
                let k = k as i32;
                row[j] = k;
                offset -= i64::from(k) * black;
            }
            row[3] = i32::try_from(offset)
                .map_err(|_| SetupError::Value(format!("matrix offset {offset}")))?;
        }
        Ok(ColourWords { m })
    }

    /// The bench's colour for `reduce`.
    pub fn bench(reduce: Reduce) -> Result<ColourWords, SetupError> {
        ColourWords::new(reduce, BENCH_WHITE_BALANCE, BENCH_CCM)
    }

    /// `lin` of channel sums `x`, as the kernels compute it.
    pub fn apply(&self, x: [i32; 3]) -> [usize; 3] {
        self.m.map(|row| {
            let v = row[0] * x[0] + row[1] * x[1] + row[2] * x[2] + row[3];
            (v >> MATRIX_SHIFT).clamp(0, LIN_MAX) as usize
        })
    }
}

/// The tone table of `curve`: [`LIN_MAX`] + 1 entries of 10-bit codes,
/// entry i the curve at linear `i / LIN_MAX` ([`ToneCurve::codes`]). The
/// curve is the full pipeline's, built in `hyprnux_camera_stack_isp::tone`,
/// so both paths tone a linear value the same way.
pub fn tone_lut_of(curve: &ToneCurve) -> Vec<u32> {
    curve.codes(LIN_MAX as usize + 1, abi::TONE_MAX)
}

/// The stream default's tone table: no tone curve, the sRGB transfer.
pub fn tone_lut() -> Vec<u32> {
    tone_lut_of(&ToneCurve::srgb())
}

/// The push-constant words of one frame.
pub fn push_words(geometry: &Geometry, colour: &ColourWords, frame: u32, flags: u32) -> Vec<u32> {
    let mut words = vec![0u32; push::WORDS as usize];
    for (i, row) in colour.m.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            words[push::MATRIX + 4 * i + j] = v as u32;
        }
    }
    let planes = geometry.output.planes();
    let (bx, by) = geometry.blocks();
    words[push::X0] = geometry.origin.0;
    words[push::Y0] = geometry.origin.1;
    words[push::RAW_STRIDE_WORDS] = geometry.raw_stride / 4;
    words[push::RAW_HEIGHT] = RAW_HEIGHT;
    words[push::Y_STRIDE_WORDS] = planes[0].stride / 4;
    words[push::UV_OFFSET_WORDS] = (planes[1].offset / 4) as u32;
    words[push::UV_STRIDE_WORDS] = planes[1].stride / 4;
    words[push::BLOCKS_X] = bx;
    words[push::BLOCKS_Y] = by;
    words[push::FRAME] = frame;
    words[push::FLAGS] = flags;
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The full pipeline's plan of [`Geometry::full_request`] reads what the
    /// floor reads: the same output, origin and step, every footprint
    /// centred (P9 error 0).
    #[test]
    fn the_full_request_reads_the_floors_footprints() {
        use hyprnux_camera_stack_isp::{ov08x40, plan, Packing, Ratio};
        let layout = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        for reduce in Reduce::ALL {
            let g = Geometry::new(reduce).unwrap();
            let p = plan(&layout, &g.full_request()).unwrap();
            let f = i128::from(reduce.factor());
            assert_eq!(p.output, g.size(), "{reduce:?}");
            assert_eq!(p.step, Ratio::int(f), "{reduce:?}");
            let origin = (i128::from(g.origin.0), i128::from(g.origin.1));
            assert_eq!(
                p.sampling_origin,
                (Ratio::int(origin.0), Ratio::int(origin.1)),
                "{reduce:?}"
            );
            assert_eq!(p.centre_error, (Ratio::ZERO, Ratio::ZERO), "{reduce:?}");
            let want = if f == 1 {
                ReductionMode::Demosaic
            } else {
                ReductionMode::Footprint
            };
            assert_eq!(p.mode, want, "{reduce:?}");
        }
        // Full size reads the whole active area: the crop changes nothing.
        let full = Geometry::new(Reduce::Bilinear).unwrap();
        let (w, h) = full.size();
        let natural = plan(&layout, &PlanRequest::new(w, h)).unwrap();
        let cropped = plan(&layout, &full.full_request()).unwrap();
        assert_eq!(natural.sampling_origin, cropped.sampling_origin);
        assert_eq!(natural.mode, cropped.mode);
    }

    #[test]
    fn the_three_sizes() {
        let full = Geometry::new(Reduce::Bilinear).unwrap();
        assert_eq!(full.size(), (3852, 2176));
        assert_eq!(full.output.planes()[0].stride, 3904);
        assert_eq!(full.blocks(), (963, 1088));
        let half = Geometry::new(Reduce::Bin2).unwrap();
        assert_eq!(half.size(), (1920, 1080));
        assert_eq!(half.blocks(), (480, 540));
        let third = Geometry::new(Reduce::Mean3).unwrap();
        assert_eq!(third.size(), (1280, 720));
        assert_eq!(third.blocks(), (320, 360));
        assert_eq!(RAW_STRIDE % 4, 0);
    }

    /// The 4x4 block reads the window and the centring of the centred
    /// cell: the same output, origin and window, the sums' scale apart.
    #[test]
    fn the_block_reduction_has_the_centred_cells_geometry() {
        let block = Geometry::new(Reduce::Block4).unwrap();
        let centred = Geometry::new(Reduce::Bin2Centred).unwrap();
        assert_eq!(block.size(), (1920, 1080));
        assert_eq!(block.blocks(), (480, 540));
        assert_eq!(block.origin, centred.origin);
        assert_eq!(block.window(), centred.window());
        assert_eq!(block.output, centred.output);
        assert_eq!(Reduce::Block4.sum_scale(), 8);
        assert_eq!(Reduce::Block4.label(), "block4");
    }

    /// A padded pitch reaches the kernels' push word and the frame's size;
    /// one under the packed line, or off a word, is refused.
    #[test]
    fn a_padded_pitch_is_the_kernels_stride() {
        let colour = ColourWords::bench(Reduce::Mean3).unwrap();
        for stride in [RAW_STRIDE, 4832, 4864] {
            let g = Geometry::new(Reduce::Mean3)
                .unwrap()
                .with_raw_stride(stride)
                .unwrap();
            assert_eq!(g.raw_stride, stride);
            assert_eq!(g.raw_bytes(), stride as usize * RAW_HEIGHT as usize);
            let words = push_words(&g, &colour, 0, 0);
            assert_eq!(words[push::RAW_STRIDE_WORDS], stride / 4);
        }
        assert_eq!(Geometry::new(Reduce::Bin2).unwrap().raw_stride, RAW_STRIDE);
        for stride in [4816, 4822, 4866, 0] {
            assert!(
                Geometry::new(Reduce::Bin2)
                    .unwrap()
                    .with_raw_stride(stride)
                    .is_err(),
                "{stride}"
            );
        }
    }

    #[test]
    fn black_is_zero_and_white_balanced_white_clips() {
        for reduce in Reduce::ALL {
            let s = reduce.sum_scale();
            let c = ColourWords::bench(reduce).unwrap();
            assert_eq!(c.apply([64 * s; 3]), [0, 0, 0], "{reduce:?}");
            // White without gains: the identity colour gives the top code.
            let id = ColourWords::new(
                reduce,
                [1.0; 4],
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            )
            .unwrap();
            assert_eq!(id.apply([1023 * s; 3]), [4095; 3], "{reduce:?}");
            assert_eq!(id.apply([64 * s; 3]), [0; 3], "{reduce:?}");
        }
    }

    #[test]
    fn a_frame_colour_folds_like_s8() {
        let frame = FrameParams {
            white_balance: [1.85, 1.0, 1.1, 1.55],
            digital_gain: 1.25,
            residual_gain: 0.9,
            ccm: [
                [1.6, -0.45, -0.15, 0.01],
                [-0.25, 1.5, -0.25, 0.0],
                [-0.05, -0.55, 1.6, -0.02],
            ],
            ..FrameParams::default()
        };
        let colour = FrameColour::of(&frame).unwrap();
        for reduce in Reduce::ALL {
            let s = reduce.sum_scale();
            let words = ColourWords::of_frame(reduce, &frame).unwrap();
            for x in [[100, 200, 300], [400, 380, 500], [900, 700, 640]] {
                let lin = words.apply(x.map(|v| v * s));
                // S8: gain · (X − black) / (white − black), the CCM, its
                // offset, clamped to 0..=1.
                let n =
                    [0, 1, 2].map(|j| f64::from(colour.gains[j]) * f64::from(x[j] - 64) / 959.0);
                for i in 0..3 {
                    let m = colour.ccm[i].map(f64::from);
                    let want =
                        (m[0] * n[0] + m[1] * n[1] + m[2] * n[2] + m[3]).clamp(0.0, 1.0) * 4095.0;
                    assert!(
                        (lin[i] as f64 - want).abs() <= 1.0,
                        "{reduce:?} {x:?} {i}: {} vs {want}",
                        lin[i]
                    );
                }
            }
        }
        let identity = ColourWords::of_frame(Reduce::Bin2, &FrameParams::default()).unwrap();
        let id3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        assert_eq!(
            identity,
            ColourWords::new(Reduce::Bin2, [1.0; 4], id3).unwrap()
        );
        let bad = FrameParams {
            digital_gain: 0.0,
            ..FrameParams::default()
        };
        assert!(matches!(
            ColourWords::of_frame(Reduce::Bin2, &bad),
            Err(SetupError::Param(_))
        ));
    }

    #[test]
    fn the_bench_colour_through_a_frame_gives_the_bench_words() {
        let frame = FrameParams {
            white_balance: BENCH_WHITE_BALANCE.map(|v| v as f32),
            ccm: BENCH_CCM.map(|r| [r[0] as f32, r[1] as f32, r[2] as f32, 0.0]),
            ..FrameParams::default()
        };
        for reduce in Reduce::ALL {
            assert_eq!(
                ColourWords::of_frame(reduce, &frame).unwrap(),
                ColourWords::bench(reduce).unwrap(),
                "{reduce:?}"
            );
        }
    }

    #[test]
    fn the_lut_samples_the_full_paths_curve() {
        let curve = ToneCurve::srgb();
        let lut = tone_lut_of(&curve);
        for (i, &code) in lut.iter().enumerate() {
            let want = curve.at(i as f32 / 4095.0) * 1023.0;
            assert!(
                (f64::from(code) - f64::from(want)).abs() <= 0.5 + 1e-3,
                "{i}"
            );
        }
    }

    #[test]
    fn the_lut_is_the_srgb_oetf() {
        let lut = tone_lut();
        assert_eq!(lut.len(), 4096);
        assert_eq!((lut[0], lut[4095]), (0, 1023));
        assert!(lut.windows(2).all(|w| w[0] <= w[1]));
        // Mid grey (18 %) near code 471.
        assert!((470..=473).contains(&lut[737]), "{}", lut[737]);
    }
}
