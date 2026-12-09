//! The output stages' per-stream configuration (S5-S8) and the table set
//! computed once from it at stream start. The CPU reference reads these
//! tables, and the kernels read the same numbers from storage buffers
//! ([`StreamTables::lut`], [`AxisWeights::to_words`], ...), so the two can
//! never disagree on a weight or a code.
//!
//! - [`AxisWeights`]: S5's separable f32 weights per output column (or row).
//!   For `isp_reduce` there is one entry per sensor parity, taps 2 apart,
//!   normalised per parity (a colour's mean), plus each parity's share of the
//!   output's total weight (mono). For `isp_full` there is one entry per
//!   output over every pixel, taps 1 apart: the coverage box (area mode), the
//!   Mitchell-Netravali cubic with B = C = 1/3 scaled by the step (cubic
//!   mode), or one tap (demosaic only). Taps outside the sensor region are
//!   dropped and the rest renormalised.
//! - [`ModeFactors`]: the variance multiplier of one output channel against
//!   one sensor sample, `Σwx² · Σwy² · block factor`, and how much a 3x3
//!   mean of outputs keeps of a pixel's variance (1/9 for outputs that
//!   share no sample, more where the resampling's taps overlap), and the
//!   same-colour samples one output averages, from which the per-frame
//!   output noise model [`OutputNoise`] follows.
//! - [`TemporalVariant`]: which motion test S6 runs, the design's or the
//!   local 3x3 one.
//! - The tone + OETF LUT: 1024 f32 entries over linear 0..=1, read with
//!   linear interpolation, composing the 3A tone curve with the stream's
//!   transfer function.
//! - The code matrix: three rows of `[kR, kG, kB, offset]` taking R′G′B′ in
//!   0..=1 to Y′, Cb, Cr codes (or to R, G, B codes for BGRA), range and
//!   bit depth folded in.
//! - The 5x5 spatial weights of S7's luma and chroma filters.
//!
//! Every table is built in f64 from exact rationals and stored as f32.

use serde::Serialize;

use crate::abi::age::{ZC_HIGH, ZC_LOW, Z_SCALE};
use crate::layout::{RawLayout, Rect};
use crate::output::{OutputError, OutputFormat, OutputLayout, RowAlign};
use crate::plan::{EntryPoint, Plan, ReductionMode};
use crate::ratio::Ratio;
use crate::tables::{AxisTable, NoiseAtGain};
use crate::tone::ToneCurve;

/// Entries of the tone + OETF table.
pub const LUT_ENTRIES: usize = 1024;
/// The temporal age cap in whole frames ([`crate::abi::age`]: ages are
/// kept in units of 1/32 frame, `AGE_ONE`).
pub use crate::abi::age::AGE_CAP;
/// The motion test's lower and upper z ([`crate::abi::age`]'s band): below
/// the first the age grows, above the second it is 0, in between it falls
/// linearly. The parameter block records them; the kernels take the band
/// as constants.
pub const Z_LOW: f32 = (ZC_LOW / Z_SCALE) as f32;
pub const Z_HIGH: f32 = (ZC_HIGH / Z_SCALE) as f32;
/// S7's filters are 5x5.
pub const SPATIAL_TAPS: usize = 25;
/// Under [`TemporalVariant::Local3x3`], an exposure ratio `E_t/E_s` above
/// this, or below its inverse, halves every age first, as a timestamp gap
/// does. The state is scaled by the ratio the control ledger reports; on a
/// real step that ratio can be off (the exposure applied a frame late, the
/// gain not quite linear), and a wrong scale reads as a level error the
/// test does not see as motion, so the state is trusted half as long. Below
/// 25 % the AE's steady trims keep their full age: a step of 1.25 at the
/// cap leaves the first frame's σ before S7 at most 1.09 times the steady
/// one (state variance `r/15` of the frame's instead of `1/15`).
pub const EXPOSURE_STEP: f32 = 1.25;
/// The 4-cell block factors at k = 2 the mode factors use (the nearest
/// measurement to a 2-sample-per-axis mean): G and R/B.
const BLOCK_FACTOR_G: f32 = 1.38;
const BLOCK_FACTOR_RB: f32 = 1.865;

/// Which motion test S6 runs. Both compare the 3x3 mean of `D = X − S`
/// with its predicted noise; they differ in the level the noise is read at,
/// in the variance ratio of the 3x3 mean, and in the exposure-step rule.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum TemporalVariant {
    /// The design's test (§8.2): the noise at the pixel's own
    /// inverse-variance level `L = (v·X + S)/(1 + v)`, the white-noise
    /// ratio [`OutputNoise::luma_mean3`]; ages halved only after a gap.
    #[default]
    Doc,
    /// The noise at the 3x3 mean of `L` (the same window as `D`, so a
    /// noisy pixel does not pick its own threshold), the ratio times
    /// [`OutputNoise::luma_corr3`] for the 4-cell correlation; ages also
    /// halved when the exposure steps by more than [`EXPOSURE_STEP`].
    Local3x3,
}

impl TemporalVariant {
    pub const ALL: [TemporalVariant; 2] = [TemporalVariant::Doc, TemporalVariant::Local3x3];

    /// The name the bench and the reports use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Doc => "doc",
            Self::Local3x3 => "local3x3",
        }
    }
}

/// The Y′CbCr matrix the stream declares (SPA colorMatrix).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum YcbcrMatrix {
    Bt601,
    Bt709,
}

impl YcbcrMatrix {
    /// `(Kr, Kb)`.
    fn kr_kb(self) -> (f64, f64) {
        match self {
            Self::Bt601 => (0.299, 0.114),
            Self::Bt709 => (0.2126, 0.0722),
        }
    }

    pub fn code(self) -> u32 {
        match self {
            Self::Bt601 => 0,
            Self::Bt709 => 1,
        }
    }
}

/// The code range the stream declares (SPA colorRange).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum YcbcrRange {
    /// Y′ 0..=2^n−1, chroma centred on 2^(n−1).
    Full,
    /// Y′ 16..=235 and chroma 16..=240, times 2^(n−8).
    Limited,
}

impl YcbcrRange {
    pub fn code(self) -> u32 {
        match self {
            Self::Full => 0,
            Self::Limited => 1,
        }
    }
}

/// Where a subsampled chroma sample sits (SPA chromaSite).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ChromaSiting {
    /// Type 0: on the left pixel of each pair horizontally, between the two
    /// rows vertically; filtered [1 2 1]/4 across columns 2i−1..=2i+1 and
    /// [1 1]/2 down the row pair.
    Left,
    /// Centred in the 2x2 (2x1 for YUY2) block: a box average.
    Centre,
}

impl ChromaSiting {
    pub fn code(self) -> u32 {
        use crate::abi::siting;
        match self {
            Self::Left => siting::LEFT,
            Self::Centre => siting::CENTRE,
        }
    }
}

/// The transfer function (OETF) the stream declares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Transfer {
    /// Gamma 1: P7's linear domain.
    Linear,
    /// IEC 61966-2-1.
    Srgb,
    /// ITU-R BT.709.
    Bt709,
    /// A pure power of 1/2.2: P7's display domain.
    Gamma22,
}

impl Transfer {
    pub fn code(self) -> u32 {
        match self {
            Self::Linear => 0,
            Self::Srgb => 1,
            Self::Bt709 => 2,
            Self::Gamma22 => 3,
        }
    }

    /// The encoded value of linear `x` in 0..=1.
    pub fn encode(self, x: f64) -> f64 {
        match self {
            Self::Linear => x,
            Self::Srgb if x <= 0.003_130_8 => 12.92 * x,
            Self::Srgb => 1.055 * x.powf(1.0 / 2.4) - 0.055,
            Self::Bt709 if x < 0.018 => 4.5 * x,
            Self::Bt709 => 1.099 * x.powf(0.45) - 0.099,
            Self::Gamma22 => x.powf(1.0 / 2.2),
        }
    }
}

/// What the stream declares about its colours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Colorimetry {
    pub matrix: YcbcrMatrix,
    pub range: YcbcrRange,
    pub siting: ChromaSiting,
    pub transfer: Transfer,
}

impl Default for Colorimetry {
    /// BT.709 limited range, left siting, sRGB transfer.
    fn default() -> Colorimetry {
        Colorimetry {
            matrix: YcbcrMatrix::Bt709,
            range: YcbcrRange::Limited,
            siting: ChromaSiting::Left,
            transfer: Transfer::Srgb,
        }
    }
}

/// The full-size demosaic's constants.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DemosaicConfig {
    /// ε of the direction weights `1/(ε + D/σ)²`, in noise σ.
    pub direction_eps: f32,
    /// Gr/Gb balance: the full correction while the local Gr−Gb difference
    /// is below `k·σ_Δ`, none above `2k·σ_Δ`, a ramp between.
    pub balance_k: f32,
    /// The guided filter's regularisation, in units of the local noise
    /// variance.
    pub guided_eps: f32,
    /// On a 4-cell sensor: the levels (signal DN) below which the output is
    /// the quad-level reconstruction and above which it is the full-size
    /// demosaic; `None` turns the blend off.
    pub quad_blend: Option<(f32, f32)>,
}

impl Default for DemosaicConfig {
    /// ε 1, balance k 3, guided ε 1, blend over the measured structure
    /// switch, 55 to 120 DN.
    fn default() -> DemosaicConfig {
        DemosaicConfig {
            direction_eps: 1.0,
            balance_k: 3.0,
            guided_eps: 1.0,
            quad_blend: Some((55.0, 120.0)),
        }
    }
}

/// S7's switches and strengths.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct SpatialConfig {
    pub luma: bool,
    pub chroma: bool,
    /// The range σ in units of the local noise σ.
    pub range_k: f32,
    /// The spatial σ of the luma filter, output px.
    pub luma_sigma: f32,
    /// The spatial σ of the chroma filter, half-resolution px.
    pub chroma_sigma: f32,
}

impl Default for SpatialConfig {
    fn default() -> SpatialConfig {
        SpatialConfig {
            luma: true,
            chroma: true,
            range_k: 2.0,
            luma_sigma: 1.2,
            chroma_sigma: 1.2,
        }
    }
}

/// One output stream's configuration of S5-S8, validated by
/// [`StreamTables::new`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StreamConfig {
    pub format: OutputFormat,
    pub align: RowAlign,
    pub colorimetry: Colorimetry,
    /// S6 on. Off, the state still records each good frame (age 0), so a
    /// corrupt frame is repeated from it either way.
    pub temporal: bool,
    /// S6's motion test.
    pub temporal_variant: TemporalVariant,
    /// The capture period, for the timestamp-gap rule.
    pub period_ns: u64,
    pub spatial: SpatialConfig,
    /// Highlights blend toward luminance by `min(1, k · clipped fraction)`.
    pub highlight_k: f32,
    pub demosaic: DemosaicConfig,
    /// The 3A tone curve on 1024 points of linear 0..=1, non-decreasing in
    /// 0..=1; `None` is the identity.
    pub tone: Option<Vec<f32>>,
    /// The output-noise model's fitted corrections for this mode and size.
    pub noise_fit: NoiseFit,
}

/// The block factors the bench fits per mode and size on the correlated
/// generator (design §8.1): each multiplies the variance the mode factors
/// predict for luma, C1 and C2, so it carries what `Σw²` times the k = 2
/// block factor misses (the correlation across colours and across a wider
/// footprint, the demosaic's own noise gain). [`NoiseFit::NONE`] keeps the
/// prediction as is.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct NoiseFit {
    pub luma: f32,
    pub c1: f32,
    pub c2: f32,
}

impl NoiseFit {
    pub const NONE: NoiseFit = NoiseFit {
        luma: 1.0,
        c1: 1.0,
        c2: 1.0,
    };
}

impl Default for NoiseFit {
    fn default() -> NoiseFit {
        NoiseFit::NONE
    }
}

impl Default for StreamConfig {
    /// NV12 at A = 64, the default colorimetry, temporal (the design's
    /// test) and spatial on, a 35.0 ms period.
    fn default() -> StreamConfig {
        StreamConfig {
            format: OutputFormat::Nv12,
            align: RowAlign::DEFAULT,
            colorimetry: Colorimetry::default(),
            temporal: true,
            temporal_variant: TemporalVariant::Doc,
            period_ns: 35_000_000,
            spatial: SpatialConfig::default(),
            highlight_k: 2.0,
            demosaic: DemosaicConfig::default(),
            tone: None,
            noise_fit: NoiseFit::NONE,
        }
    }
}

/// A stream configuration the output stages cannot run.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum StreamError {
    #[error(transparent)]
    Output(#[from] OutputError),
    #[error("{what} = {value} is not a finite number in its range")]
    Value { what: &'static str, value: f32 },
    #[error("the tone curve has {0} points where 1024 non-decreasing values in 0..=1 are needed")]
    Tone(usize),
    #[error("the period {0} ns is not in 1 ms..=1 s")]
    Period(u64),
    #[error("output {output} has no tap inside the sensor region")]
    NoTap { output: u32 },
    #[error("an isp_reduce plan carries no tap tables")]
    MissingTables,
    #[error("quad blend levels ({0}, {1}) must satisfy 0 ≤ low < high")]
    QuadBlend(f32, f32),
}

/// The taps of one output on one phase.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Taps<'a> {
    /// The first tap, an absolute sensor coordinate.
    pub first: u32,
    /// Sensor pixels between taps: 2 per parity, 1 over RGB.
    pub spacing: u32,
    /// This phase's part of the output's total weight (1 with one phase).
    pub share: f32,
    /// Normalised weights: they sum to 1.
    pub weights: &'a [f32],
}

/// S5's separable weights along one axis. Entry `(output, phase)` holds its
/// first tap, its count, its share and `max_taps` weights (0-padded).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AxisWeights {
    outputs: u32,
    phases: u32,
    spacing: u32,
    max_taps: u32,
    #[serde(skip)]
    first: Vec<u32>,
    #[serde(skip)]
    count: Vec<u32>,
    #[serde(skip)]
    share: Vec<f32>,
    #[serde(skip)]
    weights: Vec<f32>,
}

/// One output's taps before normalisation: first tap and raw weights.
type RawTaps = (u32, Vec<f64>);

impl AxisWeights {
    fn build(outputs: u32, phases: u32, spacing: u32, entries: Vec<RawTaps>) -> AxisWeights {
        let max_taps = entries.iter().map(|(_, w)| w.len()).max().unwrap_or(0);
        let n = entries.len();
        let mut first = Vec::with_capacity(n);
        let mut count = Vec::with_capacity(n);
        let mut share = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n * max_taps);
        for out in entries.chunks(phases as usize) {
            let all: f64 = out.iter().flat_map(|(_, w)| w.iter()).sum();
            for (f, w) in out {
                let total: f64 = w.iter().sum();
                first.push(*f);
                count.push(w.len() as u32);
                share.push((total / all) as f32);
                weights.extend(w.iter().map(|v| (v / total) as f32));
                weights.resize(weights.len() + max_taps - w.len(), 0.0);
            }
        }
        AxisWeights {
            outputs,
            phases,
            spacing,
            max_taps: max_taps as u32,
            first,
            count,
            share,
            weights,
        }
    }

    /// `isp_reduce`'s weights from the planner's integer tap table: each
    /// parity's weights over its total.
    pub fn from_table(table: &AxisTable) -> Result<AxisWeights, StreamError> {
        let mut entries = Vec::with_capacity(2 * table.outputs() as usize);
        for o in 0..table.outputs() {
            for parity in 0..2 {
                let e = table
                    .entry(o, parity)
                    .filter(|e| e.total > 0)
                    .ok_or(StreamError::NoTap { output: o })?;
                entries.push((e.first, e.weights.iter().map(|&w| f64::from(w)).collect()));
            }
        }
        Ok(AxisWeights::build(table.outputs(), 2, 2, entries))
    }

    /// The taps `lo..hi` keeps of `x0..=x1`, weighed by `weigh`.
    fn clipped(
        o: u32,
        (x0, x1): (i128, i128),
        (lo, hi): (u32, u32),
        weigh: impl Fn(i128) -> f64,
    ) -> Result<RawTaps, StreamError> {
        let a = x0.max(i128::from(lo));
        let b = x1.min(i128::from(hi) - 1);
        let mut w = Vec::new();
        for x in a..=b {
            w.push(weigh(x));
        }
        // Zero weights (a box edge on a pixel edge) are trimmed; the cubic's
        // negative lobes are taps like any other.
        while w.last().is_some_and(|&v| v == 0.0) {
            w.pop();
        }
        let lead = w.iter().take_while(|&&v| v == 0.0).count();
        if lead == w.len() {
            return Err(StreamError::NoTap { output: o });
        }
        let first =
            u32::try_from(a + lead as i128).map_err(|_| StreamError::NoTap { output: o })?;
        Ok((first, w.split_off(lead)))
    }

    /// Area resampling: output `o` is the box `[origin + o·s, origin +
    /// (o+1)·s)`, each pixel `[x, x+1)` weighing its overlap with it; taps
    /// limited to `lo..hi`.
    pub fn area(
        outputs: u32,
        origin: Ratio,
        step: Ratio,
        (lo, hi): (u32, u32),
    ) -> Result<AxisWeights, StreamError> {
        let mut entries = Vec::with_capacity(outputs as usize);
        for o in 0..outputs {
            let a = origin + Ratio::int(i128::from(o)) * step;
            let b = a + step;
            let overlap = |x: i128| {
                let v = b.min(Ratio::int(x + 1)) - a.max(Ratio::int(x));
                v.max(Ratio::ZERO).to_f64()
            };
            entries.push(Self::clipped(
                o,
                (a.floor(), b.ceil() - 1),
                (lo, hi),
                overlap,
            )?);
        }
        Ok(AxisWeights::build(outputs, 1, 1, entries))
    }

    /// Mitchell-Netravali cubic, B = C = 1/3, scaled by the step: pixel `x`
    /// weighs `k((x + ½ − c)/s)` with `c = origin + (o + ½)·s`, over
    /// `|x + ½ − c| < 2s`; taps limited to `lo..hi`.
    pub fn cubic(
        outputs: u32,
        origin: Ratio,
        step: Ratio,
        (lo, hi): (u32, u32),
    ) -> Result<AxisWeights, StreamError> {
        let two_s = step * Ratio::int(2);
        let s = step.to_f64();
        let mut entries = Vec::with_capacity(outputs as usize);
        for o in 0..outputs {
            let c = origin + (Ratio::int(i128::from(o)) + Ratio::HALF) * step;
            let x0 = (c - Ratio::HALF - two_s).floor() + 1;
            let x1 = (c - Ratio::HALF + two_s).ceil() - 1;
            let weigh = |x: i128| {
                let t = (Ratio::int(x) + Ratio::HALF - c).to_f64() / s;
                mitchell(t)
            };
            entries.push(Self::clipped(o, (x0, x1), (lo, hi), weigh)?);
        }
        Ok(AxisWeights::build(outputs, 1, 1, entries))
    }

    /// Demosaic only (s = 1): output `o` is pixel `origin + o`.
    pub fn identity(outputs: u32, origin: u32) -> AxisWeights {
        let entries = (0..outputs).map(|o| (origin + o, vec![1.0])).collect();
        AxisWeights::build(outputs, 1, 1, entries)
    }

    pub fn outputs(&self) -> u32 {
        self.outputs
    }

    /// 2 for `isp_reduce` (one entry per parity), 1 for `isp_full`.
    pub fn phases(&self) -> u32 {
        self.phases
    }

    pub fn max_taps(&self) -> u32 {
        self.max_taps
    }

    /// The taps of `output` on `phase`; `None` outside the table.
    pub fn taps(&self, output: u32, phase: u32) -> Option<Taps<'_>> {
        if output >= self.outputs || phase >= self.phases {
            return None;
        }
        let e = (output * self.phases + phase) as usize;
        let at = e * self.max_taps as usize;
        let count = *self.count.get(e)? as usize;
        Some(Taps {
            first: *self.first.get(e)?,
            spacing: self.spacing,
            share: *self.share.get(e)?,
            weights: self.weights.get(at..at + count)?,
        })
    }

    /// The sensor coordinates `outputs` read, every phase: lowest first tap
    /// to one past the highest last tap.
    pub fn span(&self, outputs: std::ops::Range<u32>) -> Option<(u32, u32)> {
        let mut span: Option<(u32, u32)> = None;
        for o in outputs {
            for p in 0..self.phases {
                let t = self.taps(o, p)?;
                let last = t.first + t.spacing * (t.weights.len() as u32 - 1) + 1;
                span = Some(span.map_or((t.first, last), |(a, b)| (a.min(t.first), b.max(last))));
            }
        }
        span
    }

    /// `Σw²` of `output` on `phase`: its weighted mean's variance against
    /// one sample's, for independent samples; 0 outside the table.
    pub fn square_sum(&self, output: u32, phase: u32) -> f64 {
        self.taps(output, phase).map_or(0.0, |t| {
            t.weights.iter().map(|&w| f64::from(w * w)).sum::<f64>()
        })
    }

    /// The mean over outputs of [`AxisWeights::square_sum`] on `phase`.
    pub fn mean_square_sum(&self, phase: u32) -> f64 {
        let total: f64 = (0..self.outputs).map(|o| self.square_sum(o, phase)).sum();
        total / f64::from(self.outputs.max(1))
    }

    /// For independent samples on `phase`: the variance of the mean of 3
    /// neighbouring cells over one cell's, a cell being the mean of `group`
    /// adjacent outputs (1 for luma, 2 for the half-resolution chroma),
    /// averaged over the interior cells. 1/3 when neighbours share no
    /// sample; more where the filter's taps overlap.
    pub fn mean3_ratio(&self, phase: u32, group: u32) -> f64 {
        let cells = self.outputs / group.max(1);
        let cell = |c: u32, scale: f64, into: &mut Vec<(u32, f64)>| {
            for o in c * group..(c + 1) * group {
                if let Some(t) = self.taps(o, phase) {
                    for (k, &w) in t.weights.iter().enumerate() {
                        into.push((t.first + k as u32 * t.spacing, f64::from(w) * scale));
                    }
                }
            }
        };
        // Σw² of a sparse weight list, equal positions merged.
        let square_sum = |v: &mut Vec<(u32, f64)>| {
            v.sort_by_key(|&(p, _)| p);
            let mut total = 0.0;
            let mut i = 0;
            while i < v.len() {
                let mut w = 0.0;
                let p = v[i].0;
                while i < v.len() && v[i].0 == p {
                    w += v[i].1;
                    i += 1;
                }
                total += w * w;
            }
            total
        };
        let (mut one, mut three) = (0.0, 0.0);
        let mut v = Vec::new();
        for c in 1..cells.saturating_sub(1) {
            let scale = 1.0 / f64::from(group);
            v.clear();
            cell(c, scale, &mut v);
            one += square_sum(&mut v);
            v.clear();
            for n in c - 1..=c + 1 {
                cell(n, scale / 3.0, &mut v);
            }
            three += square_sum(&mut v);
        }
        if one > 0.0 {
            three / one
        } else {
            1.0 / 3.0
        }
    }

    /// The table as the kernels read it: per entry, first tap, count, share
    /// (f32 bits), then `max_taps` weights (f32 bits).
    pub fn to_words(&self) -> Vec<u32> {
        let n = self.first.len();
        let stride = 3 + self.max_taps as usize;
        let mut words = Vec::with_capacity(n * stride);
        for e in 0..n {
            words.push(self.first[e]);
            words.push(self.count[e]);
            words.push(self.share[e].to_bits());
            let at = e * self.max_taps as usize;
            words.extend(
                self.weights[at..at + self.max_taps as usize]
                    .iter()
                    .map(|w| w.to_bits()),
            );
        }
        words
    }
}

/// The Mitchell-Netravali kernel with B = C = 1/3.
fn mitchell(t: f64) -> f64 {
    let (b, c) = (1.0 / 3.0, 1.0 / 3.0);
    let x = t.abs();
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b))
            / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

/// S5's variance multipliers per output channel against one sensor sample,
/// and how its weights correlate neighbouring outputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ModeFactors {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    /// The variance of a 3x3 mean of luma over one pixel's
    /// ([`AxisWeights::mean3_ratio`] across x times along y): 1/9 when
    /// neighbouring outputs share no sample.
    pub luma_mean3: f32,
    /// The same at half resolution, for the chroma.
    pub chroma_mean3: f32,
    /// The same-colour sensor samples one output averages per axis: `1/Σw²`
    /// averaged over the phases, the geometric mean of the two axes;
    /// `isp_full` counts half its pixels (one colour in two per axis). The
    /// block size `k` at which [`OutputNoise::new`] reads the 4-cell block
    /// factors.
    pub samples: f32,
    /// The stream's fitted corrections of the luma, C1 and C2 variances.
    pub fit: NoiseFit,
}

/// The 4-cell block factor `F(k)` of a k×k block of same-colour samples
/// (`Var(block sum)/(k²σ²)`) from the noise model's values at k = 2 and
/// k = 16: 1 at k ≤ 1 (one sample), linear in `log₂k` from 1 to `F(2)` and
/// from `F(2)` to `F(16)`, held at `F(16)` beyond (the correlation reaches
/// about 6 px).
pub fn block_factor(k: f32, (f2, f16): (f32, f32)) -> f32 {
    if k <= 1.0 {
        1.0
    } else if k <= 2.0 {
        1.0 + (f2 - 1.0) * k.log2()
    } else if k <= 16.0 {
        f2 + (f16 - f2) * ((k.log2() - 1.0) * (1.0 / 3.0))
    } else {
        f16
    }
}

/// The per-frame noise of the output domain, `σ² = a·max(level, 0) + b` in
/// signal DN², for each quantity S6 and S7 test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OutputNoise {
    /// One sensor sample after the S2 gain.
    pub sample: (f32, f32),
    /// An output pixel's luma `(R + 2G + B)/4`.
    pub luma: (f32, f32),
    /// A half-resolution `C1 = (R − B)/2`.
    pub c1: (f32, f32),
    /// A half-resolution `C2 = (2G − R − B)/4`.
    pub c2: (f32, f32),
    /// [`ModeFactors::luma_mean3`] and [`ModeFactors::chroma_mean3`]: S6's
    /// 3x3 means of the differences have these times the pixel's variance
    /// for white noise.
    pub luma_mean3: f32,
    pub chroma_mean3: f32,
    /// What S6's local3x3 test multiplies those ratios by for the 4-cell
    /// correlation (at least 1): luma, C1 and C2. See [`OutputNoise::new`].
    pub luma_corr3: f32,
    pub c1_corr3: f32,
    pub c2_corr3: f32,
}

impl OutputNoise {
    /// From the sensor's Poisson-Gauss model at the frame's gain, the mean
    /// S2 gain `g` (Q4.12 over 4096) and the mode's factors. One sample
    /// after the gain has `σ² = g·a·v + g²·b` at post-gain level `v`; luma
    /// takes `(K_R + 4K_G + K_B)/16` of it, C1 `(K_R + K_B)/16` and C2
    /// `(4K_G + K_R + K_B)/64` (their 2x2 mean quarters the pixel's), each
    /// times its fitted correction.
    ///
    /// The correlation factors of the 3x3 means. The mean of a k×k block of
    /// same-colour samples has variance `σ²·F(k)/k²` ([`block_factor`]),
    /// where white noise would give `σ²/k²`. One output averages
    /// `k₁ = samples` per axis, and the fit already holds `F(k₁)` in the
    /// pixel's variance. A 3x3 mean of outputs averages `k₃ = k₁/√f₃` per
    /// axis (`f₃` the white ratio, so `k₁²/k₃² = f₃`), so its variance over
    /// the pixel's is `f₃·F(k₃)/F(k₁)`: the factor is `F(k₃)/F(k₁)`. Luma
    /// and C2 weigh R, G and B by 1, 4 and 1 in variance, so they mix
    /// `2·F_RB + 4·F_G`; C1 takes R and B alone, `F_RB`. A chroma cell
    /// averages 2x2 outputs, `2k₁` per axis, and its 3x3 mean `2k₁/√f₃c`.
    /// G's two sites are counted at R's `k` (one class).
    pub fn new(noise: &NoiseAtGain, mean_gain: f32, f: &ModeFactors) -> OutputNoise {
        let (a, b) = (noise.a * mean_gain, noise.b * mean_gain * mean_gain);
        let scaled = |k: f32| (a * k, b * k);
        let bf = noise.factors;
        let green = |k: f32| block_factor(k, (bf.green_k2, bf.green_k16));
        let red_blue = |k: f32| block_factor(k, (bf.rb_k2, bf.rb_k16));
        let mixed = |k: f32| 2.0 * red_blue(k) + 4.0 * green(k);
        let k1 = f.samples;
        let k3 = k1 / f.luma_mean3.sqrt();
        let kc1 = 2.0 * k1;
        let kc3 = kc1 / f.chroma_mean3.sqrt();
        OutputNoise {
            sample: (a, b),
            luma: scaled((f.r + 4.0 * f.g + f.b) / 16.0 * f.fit.luma),
            c1: scaled((f.r + f.b) / 16.0 * f.fit.c1),
            c2: scaled((4.0 * f.g + f.r + f.b) / 64.0 * f.fit.c2),
            luma_mean3: f.luma_mean3,
            chroma_mean3: f.chroma_mean3,
            luma_corr3: mixed(k3) / mixed(k1),
            c1_corr3: red_blue(kc3) / red_blue(kc1),
            c2_corr3: mixed(kc3) / mixed(kc1),
        }
    }
}

/// The per-stream tables of S5-S8.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StreamTables {
    pub config: StreamConfig,
    pub output: OutputLayout,
    pub x: AxisWeights,
    pub y: AxisWeights,
    pub factors: ModeFactors,
    /// Tone + OETF over linear 0..=1, `LUT_ENTRIES` points.
    #[serde(skip)]
    pub lut: Vec<f32>,
    /// The lookup's squeeze that goes with `lut`
    /// ([`ToneCurve::squeeze`]): 0, the table over linear 0..=1.
    #[serde(skip)]
    pub tone_squeeze: f32,
    /// Y′, Cb, Cr rows (R, G, B for BGRA): `[kR, kG, kB, offset]` in codes.
    pub codes: [[f32; 4]; 3],
    /// The largest code: 255, or 1023 for P010.
    pub code_max: f32,
    /// The 5x5 spatial weights, row-major from (−2, −2).
    pub luma_weights: [f32; SPATIAL_TAPS],
    pub chroma_weights: [f32; SPATIAL_TAPS],
    /// 1 over the signal of a white sample, 10-bit-scale DN.
    pub inv_white: f32,
    /// S7 is skipped where the range σ falls below this (a quarter of an
    /// output code in linear signal DN).
    pub off_sigma: f32,
}

fn check(what: &'static str, value: f32, ok: impl Fn(f32) -> bool) -> Result<(), StreamError> {
    if value.is_finite() && ok(value) {
        Ok(())
    } else {
        Err(StreamError::Value { what, value })
    }
}

pub(crate) fn spatial_weights(sigma: f32) -> [f32; SPATIAL_TAPS] {
    let mut w = [0.0f32; SPATIAL_TAPS];
    let s2 = 2.0 * f64::from(sigma) * f64::from(sigma);
    for (i, v) in w.iter_mut().enumerate() {
        let dx = (i % 5) as f64 - 2.0;
        let dy = (i / 5) as f64 - 2.0;
        *v = (-(dx * dx + dy * dy) / s2).exp() as f32;
    }
    w
}

impl StreamTables {
    /// Validates `config` against `plan` and builds every table.
    pub fn new(
        layout: &RawLayout,
        plan: &Plan,
        config: StreamConfig,
    ) -> Result<StreamTables, StreamError> {
        let positive = |v: f32| v > 0.0;
        check("highlight k", config.highlight_k, |v| v >= 0.0)?;
        let sp = config.spatial;
        check("range k", sp.range_k, positive)?;
        check("luma sigma", sp.luma_sigma, positive)?;
        check("chroma sigma", sp.chroma_sigma, positive)?;
        let dm = config.demosaic;
        check("direction eps", dm.direction_eps, positive)?;
        check("balance k", dm.balance_k, positive)?;
        check("guided eps", dm.guided_eps, positive)?;
        let fit = config.noise_fit;
        check("luma noise fit", fit.luma, positive)?;
        check("C1 noise fit", fit.c1, positive)?;
        check("C2 noise fit", fit.c2, positive)?;
        if let Some((lo, hi)) = dm.quad_blend {
            if !(lo.is_finite() && hi.is_finite() && lo >= 0.0 && lo < hi) {
                return Err(StreamError::QuadBlend(lo, hi));
            }
        }
        if !(1_000_000..=1_000_000_000).contains(&config.period_ns) {
            return Err(StreamError::Period(config.period_ns));
        }
        // The one tone builder both paths read (crate::tone).
        let lut = ToneCurve::new(config.tone.as_deref(), config.colorimetry.transfer)?.into_lut();
        let (w, h) = plan.output;
        let output = OutputLayout::new(config.format, w, h, config.align)?;
        let (x, y) = axis_weights(plan)?;
        let factors = ModeFactors {
            fit: config.noise_fit,
            ..mode_factors(layout, plan, &x, &y)
        };
        let bits = if config.format == OutputFormat::P010 {
            10
        } else {
            8
        };
        let code_max = f64::from((1u32 << bits) - 1);
        let codes = code_matrix(config.format, config.colorimetry, bits);
        let depth_scale = f64::from(1u32 << 10) / f64::from(1u32 << layout.bit_depth());
        let white = layout
            .black()
            .iter()
            .map(|&b| (f64::from(layout.white()) - f64::from(b)) * depth_scale)
            .fold(0.0f64, f64::max);
        if white <= 0.0 {
            return Err(StreamError::Value {
                what: "white − black",
                value: white as f32,
            });
        }
        Ok(StreamTables {
            output,
            x,
            y,
            factors,
            lut,
            tone_squeeze: 0.0,
            codes,
            code_max: code_max as f32,
            luma_weights: spatial_weights(sp.luma_sigma),
            chroma_weights: spatial_weights(sp.chroma_sigma),
            inv_white: (1.0 / white) as f32,
            off_sigma: (0.25 * white / code_max) as f32,
            config,
        })
    }

    /// The tone + OETF table's words (f32 bits).
    pub fn lut_words(&self) -> Vec<u32> {
        self.lut.iter().map(|v| v.to_bits()).collect()
    }
}

/// S5's weights for the plan's mode.
fn axis_weights(plan: &Plan) -> Result<(AxisWeights, AxisWeights), StreamError> {
    let r: Rect = plan.sensor_rect;
    let (w, h) = plan.output;
    let (sx, sy) = plan.sampling_origin;
    let xs = (r.x, r.right());
    let ys = (r.y, r.bottom());
    match (plan.entry, plan.mode) {
        (EntryPoint::IspReduce, _) => {
            let (tx, ty) = plan.tables.as_ref().ok_or(StreamError::MissingTables)?;
            Ok((AxisWeights::from_table(tx)?, AxisWeights::from_table(ty)?))
        }
        (_, ReductionMode::DemosaicCubic) => Ok((
            AxisWeights::cubic(w, sx, plan.step, xs)?,
            AxisWeights::cubic(h, sy, plan.step, ys)?,
        )),
        (_, ReductionMode::DemosaicArea) => Ok((
            AxisWeights::area(w, sx, plan.step, xs)?,
            AxisWeights::area(h, sy, plan.step, ys)?,
        )),
        _ => {
            let ox = u32::try_from(sx.floor()).map_err(|_| StreamError::NoTap { output: 0 })?;
            let oy = u32::try_from(sy.floor()).map_err(|_| StreamError::NoTap { output: 0 })?;
            Ok((AxisWeights::identity(w, ox), AxisWeights::identity(h, oy)))
        }
    }
}

/// The mean of `f` over the phases of `a`.
fn phase_mean(a: &AxisWeights, f: impl Fn(u32) -> f64) -> f64 {
    (0..a.phases()).map(f).sum::<f64>() / f64::from(a.phases())
}

/// S5's factors: the channels' variance multipliers, the 3x3-mean ratios
/// and the same-colour samples per output, each axis's averaged over its
/// phases.
fn mode_factors(layout: &RawLayout, plan: &Plan, x: &AxisWeights, y: &AxisWeights) -> ModeFactors {
    let (r, g, b) = channel_factors(layout, plan, x, y);
    let mean3 = |group: u32| {
        let axis = |a: &AxisWeights| phase_mean(a, |p| a.mean3_ratio(p, group));
        (axis(x) * axis(y)) as f32
    };
    let count = |a: &AxisWeights| 1.0 / phase_mean(a, |p| a.mean_square_sum(p));
    let per_axis = (count(x) * count(y)).sqrt();
    let samples = if plan.entry == EntryPoint::IspFull {
        per_axis * 0.5
    } else {
        per_axis
    };
    ModeFactors {
        r,
        g,
        b,
        luma_mean3: mean3(1),
        chroma_mean3: mean3(2),
        samples: samples as f32,
        fit: NoiseFit::NONE,
    }
}

/// The variance multipliers of R, G and B. `isp_reduce`: the channel's
/// parities' `Σwx²·Σwy²` times the noise model's k = 2 block factor (G
/// averages Gr and Gb, a quarter of their sum). `isp_full`: the
/// resampling's `Σwx²·Σwy²`, the demosaic taken as one sample.
fn channel_factors(
    layout: &RawLayout,
    plan: &Plan,
    x: &AxisWeights,
    y: &AxisWeights,
) -> (f32, f32, f32) {
    if plan.entry == EntryPoint::IspFull {
        let k = (x.mean_square_sum(0) * y.mean_square_sum(0)) as f32;
        return (k, k, k);
    }
    let k = |pos: usize| {
        (x.mean_square_sum((pos & 1) as u32) * y.mean_square_sum((pos >> 1) as u32)) as f32
    };
    let cfa = layout.cfa();
    if cfa.is_mono() {
        let m = (0..4).map(k).sum::<f32>() / 16.0;
        return (m, m, m);
    }
    let mut ch = [0.0f32; 4];
    for pos in 0..4 {
        ch[cfa.stats_index(pos)] = k(pos);
    }
    // Block factors at the k = 2 measurement; the bench's fit corrects them
    // per mode and size.
    let (fg, frb) = (BLOCK_FACTOR_G, BLOCK_FACTOR_RB);
    (ch[0] * frb, (ch[1] + ch[2]) * 0.25 * fg, ch[3] * frb)
}

/// The code matrix for the format and colorimetry, at `bits` per sample.
fn code_matrix(format: OutputFormat, c: Colorimetry, bits: u32) -> [[f32; 4]; 3] {
    let max = f64::from((1u32 << bits) - 1);
    if format == OutputFormat::Bgra {
        return [
            [max as f32, 0.0, 0.0, 0.0],
            [0.0, max as f32, 0.0, 0.0],
            [0.0, 0.0, max as f32, 0.0],
        ];
    }
    let (kr, kb) = c.matrix.kr_kb();
    let kg = 1.0 - kr - kb;
    let unit = f64::from(1u32 << (bits - 8));
    let (y_scale, y_off, c_scale, c_off) = match c.range {
        YcbcrRange::Full => (max, 0.0, max, f64::from(1u32 << (bits - 1))),
        YcbcrRange::Limited => (219.0 * unit, 16.0 * unit, 224.0 * unit, 128.0 * unit),
    };
    let cb = 2.0 * (1.0 - kb);
    let cr = 2.0 * (1.0 - kr);
    let row = |k: [f64; 3], scale: f64, off: f64| {
        [
            (k[0] * scale) as f32,
            (k[1] * scale) as f32,
            (k[2] * scale) as f32,
            off as f32,
        ]
    };
    [
        row([kr, kg, kb], y_scale, y_off),
        row([-kr / cb, -kg / cb, (1.0 - kb) / cb], c_scale, c_off),
        row([(1.0 - kr) / cr, -kg / cr, -kb / cr], c_scale, c_off),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing};
    use crate::plan::{plan, PlanRequest};
    use crate::tables::NoiseModel;

    fn tables(w: u32, h: u32) -> (Plan, StreamTables) {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let p = plan(&layout, &PlanRequest::new(w, h)).unwrap();
        let t = StreamTables::new(&layout, &p, StreamConfig::default()).unwrap();
        (p, t)
    }

    fn assert_unit_sums(a: &AxisWeights) {
        assert!(a.outputs() > 0);
        for o in 0..a.outputs() {
            let mut shares = 0.0f64;
            for p in 0..a.phases() {
                let t = a.taps(o, p).unwrap();
                assert!(!t.weights.is_empty());
                let sum: f64 = t.weights.iter().map(|&w| f64::from(w)).sum();
                assert!((sum - 1.0).abs() < 1e-6, "output {o} phase {p}: {sum}");
                assert!(t.weights.iter().all(|&w| w != 0.0));
                shares += f64::from(t.share);
            }
            assert!((shares - 1.0).abs() < 1e-6, "output {o}: shares {shares}");
        }
    }

    /// Block, footprint, area, cubic and identity weights each sum to one
    /// per output and parity, and the parity shares to one per output.
    #[test]
    fn every_mode_weighs_to_one() {
        for (w, h, mode) in [
            (1920, 1080, ReductionMode::Block4),
            (1280, 720, ReductionMode::Block4),
            (640, 480, ReductionMode::Footprint),
            (2560, 1440, ReductionMode::Footprint),
            (3840, 2160, ReductionMode::DemosaicCubic),
            (3852, 2176, ReductionMode::Demosaic),
        ] {
            let (p, t) = tables(w, h);
            assert_eq!(p.mode, mode, "{w}x{h}");
            assert_unit_sums(&t.x);
            assert_unit_sums(&t.y);
        }
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let mut request = PlanRequest::new(2880, 1620);
        request.mode_override = Some(ReductionMode::DemosaicArea);
        let p = plan(&layout, &request).unwrap();
        let t = StreamTables::new(&layout, &p, StreamConfig::default()).unwrap();
        assert_eq!(p.mode, ReductionMode::DemosaicArea);
        assert_unit_sums(&t.x);
        assert_unit_sums(&t.y);
    }

    #[test]
    fn the_mean3_ratio_is_a_ninth_without_overlap() {
        let (_, t) = tables(3852, 2176);
        assert!((t.factors.luma_mean3 - 1.0 / 9.0).abs() < 1e-6);
        assert!((t.factors.chroma_mean3 - 1.0 / 9.0).abs() < 1e-6);
        // The cubic's lobes and the block's 4 px at a step of 2 overlap.
        for (w, h) in [(3840, 2160), (1920, 1080)] {
            let f = tables(w, h).1.factors;
            assert!(f.luma_mean3 > 0.12 && f.luma_mean3 < 1.0, "{w}x{h}: {f:?}");
            assert!(
                f.chroma_mean3 > 0.11 && f.chroma_mean3 < 1.0,
                "{w}x{h}: {f:?}"
            );
        }
    }

    #[test]
    fn the_block_takes_two_equal_taps_per_parity() {
        let (_, t) = tables(1920, 1080);
        let taps = t.x.taps(10, 1).unwrap();
        assert_eq!(taps.spacing, 2);
        assert_eq!(taps.weights, &[0.5, 0.5]);
        assert_eq!(taps.share, 0.5);
        assert_eq!(taps.first % 2, 1);
    }

    #[test]
    fn the_cubic_is_symmetric_at_a_centred_output() {
        // s = 1: the cubic at a pixel centre is the kernel at integers:
        // k(0) = 8/9, k(±1) = 1/18, k(±2) = 0.
        let w = AxisWeights::cubic(4, Ratio::int(10), Ratio::ONE, (0, 100)).unwrap();
        let t = w.taps(1, 0).unwrap();
        assert_eq!(t.first, 10);
        let expect = [1.0 / 18.0, 8.0 / 9.0, 1.0 / 18.0];
        for (got, want) in t.weights.iter().zip(expect) {
            assert!((f64::from(*got) - want).abs() < 1e-6);
        }
        assert_eq!(t.weights.len(), 3);
    }

    #[test]
    fn the_lut_and_codes_follow_the_colorimetry() {
        let (_, t) = tables(1920, 1080);
        assert_eq!(t.lut.len(), LUT_ENTRIES);
        assert_eq!(t.lut[0], 0.0);
        assert!((t.lut[1023] - 1.0).abs() < 1e-6);
        // BT.709 limited: white gives Y 235, grey chroma 128.
        let y: f32 = t.codes[0][..3].iter().sum::<f32>() + t.codes[0][3];
        assert!((y - 235.0).abs() < 1e-3);
        let cb: f32 = t.codes[1][..3].iter().sum::<f32>() + t.codes[1][3];
        assert!((cb - 128.0).abs() < 1e-3);
        assert!((t.inv_white - 1.0 / 959.0).abs() < 1e-9);
    }

    #[test]
    fn bad_configs_are_refused() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let p = plan(&layout, &PlanRequest::new(640, 480)).unwrap();
        let mut c = StreamConfig::default();
        c.spatial.range_k = f32::NAN;
        assert!(StreamTables::new(&layout, &p, c).is_err());
        let c = StreamConfig {
            tone: Some(vec![0.5; 10]),
            ..StreamConfig::default()
        };
        assert!(matches!(
            StreamTables::new(&layout, &p, c),
            Err(StreamError::Tone(10))
        ));
        let mut c = StreamConfig::default();
        c.demosaic.quad_blend = Some((120.0, 55.0));
        assert!(matches!(
            StreamTables::new(&layout, &p, c),
            Err(StreamError::QuadBlend(..))
        ));
        let c = StreamConfig {
            period_ns: 0,
            ..StreamConfig::default()
        };
        assert!(matches!(
            StreamTables::new(&layout, &p, c),
            Err(StreamError::Period(0))
        ));
    }

    /// The spatial weights `IspPass::set_spatial` writes are the ones the
    /// tables are built with: the default σ of 1.2 gives the original
    /// table, a σ of 1.2 reached as 12 tenths included, and a wider σ gives
    /// a wider, still symmetric kernel with the centre tap at one.
    #[test]
    fn the_spatial_weights_follow_their_sigma() {
        let (_, t) = tables(1920, 1080);
        assert_eq!(t.config.spatial.luma_sigma, 1.2);
        assert_eq!(t.luma_weights, spatial_weights(1.2));
        assert_eq!(t.chroma_weights, spatial_weights(1.2));
        let tenths = 12.0f32 / 10.0;
        assert_eq!(tenths.to_bits(), 1.2f32.to_bits());
        assert_eq!(spatial_weights(tenths), t.luma_weights);
        let wide = spatial_weights(1.6);
        assert_eq!(wide[SPATIAL_TAPS / 2], 1.0);
        for (i, &w) in wide.iter().enumerate() {
            assert_eq!(w, wide[SPATIAL_TAPS - 1 - i], "tap {i}");
            assert!(w >= t.luma_weights[i], "tap {i}");
        }
        assert!(wide[0] > t.luma_weights[0]);
    }

    #[test]
    fn the_block_factor_interpolates_in_log2() {
        let f = (1.38f32, 2.43f32);
        assert_eq!(block_factor(0.5, f), 1.0);
        assert_eq!(block_factor(1.0, f), 1.0);
        assert!((block_factor(2f32.sqrt(), f) - 1.19).abs() < 1e-6);
        assert!((block_factor(2.0, f) - 1.38).abs() < 1e-6);
        assert!((block_factor(4.0, f) - (1.38 + 1.05 / 3.0)).abs() < 1e-6);
        assert!((block_factor(16.0, f) - 2.43).abs() < 1e-6);
        assert_eq!(block_factor(40.0, f), 2.43);
    }

    #[test]
    fn the_local_correlation_factors_are_at_least_one() {
        let model = NoiseModel::ov08x40();
        for (w, h) in [
            (640, 480),
            (1280, 720),
            (1920, 1080),
            (3840, 2160),
            (3852, 2176),
        ] {
            let (_, t) = tables(w, h);
            let n = OutputNoise::new(model.at(38.75), 1.0, &t.factors);
            for c in [n.luma_corr3, n.c1_corr3, n.c2_corr3] {
                assert!(c.is_finite() && c >= 1.0, "{w}x{h}: {n:?}");
            }
        }
        // 1080p V1: two samples per parity and axis; full size: one pixel in
        // two per axis is of a given colour.
        assert!((tables(1920, 1080).1.factors.samples - 2.0).abs() < 1e-6);
        assert!((tables(3852, 2176).1.factors.samples - 0.5).abs() < 1e-6);
    }
}
