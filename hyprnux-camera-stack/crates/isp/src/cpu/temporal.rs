//! S6: the temporal filter, a recursive average whose age a motion test
//! resets, in linear camera RGB divided by the exposure (an AE step is not
//! motion).
//!
//! The state holds the last output of the stream in the units of the frame
//! that wrote it, with that frame's exposure `E_s`; this frame reads it as
//! `S = decode(state)·r`, `r = E_t / E_s`, which compares `X/E_t` with
//! `S/E_s` in the frame's own units. It is stored as u16: luma at full
//! resolution `⌊16·S + ½⌋ + 1024` (12.4 with the 64 DN pedestal, like the
//! sensor plane), chroma at half resolution `⌊16·C + ½⌋ + 32768`, and one u8
//! age per 2x2 cell. Two copies alternate (ping-pong): a frame reads one and
//! writes the other, so a corrupt frame can leave the state untouched.
//!
//! Per frame (the host decides the first four in [`TemporalState::plan_frame`]):
//!
//! - **Reset** (no state, or the 3A asked): every cell takes age 0.
//! - **Gap**: a gap above 1.5 periods since the frame that wrote the state
//!   halves every age first (a corrupt frame in between counts: the state
//!   is then two periods old).
//! - **Off**: every cell takes age 0 (the output is the frame); the state is
//!   still written, so a later corrupt frame repeats the last good one.
//! - **Corrupt**: the state is not written; with a valid state the output is
//!   the state (`S`, and its ages for S7) and the frame is flagged repeated,
//!   without one the output is the frame.
//! - Otherwise, with `a₀` the cell's previous age in frames (kept in units
//!   of 1/32 frame, [`crate::abi::age`], so `a₀` need not be whole): per
//!   pixel `D = X − S`; the state's variance relative to the frame's
//!   `v = 1/k`, `k = a₀ + 1` up to age 6, then rising linearly to 15 at the
//!   cap of 7 (a recursive mean of weight ⅛); the level
//!   `L = (v·X + S)/(1 + v)`, the
//!   inverse-variance mean of frame and state; `σ_X² = a_Y·max(L, 0) + b_Y`
//!   (the output-domain luma model); `σ_d² = σ_X²·(1 + v)`;
//!   `z = |mean₃ₓ₃(D)|/(σ_d·√f₃)` (edges clamped), `f₃` the stream's
//!   3x3-mean variance ratio ([`OutputNoise::luma_mean3`]: 1/9 when
//!   neighbouring outputs share no sample, more where S5's resampling
//!   correlates them, which would otherwise read as motion). `L` is
//!   uncorrelated with `D` (independent for Gaussian noise), so whether a
//!   pixel resets does not depend on the sign of its noise; a level taken
//!   from `S` alone resets dark pixels whose state is low more often than
//!   those whose state is high, which lifted the bench's dark flat by up
//!   to 0.03 DN per frame in the demosaic modes. The cell takes the
//!   largest `z` of its four pixels and its new age is the grown age
//!   `C = min(a₀ + 1, 7)` scaled by `s(z) = (4 − z)/2` clamped to [0, 1]:
//!   `C` below `z = 2`, `0` above `z = 4`, falling linearly between (a
//!   continuous ramp, to 1/32 frame). Each pixel becomes
//!   `S′ = S + (X − S)/(a + 1)` (`a` the new age in frames), and `S′ = X`
//!   at age 0.
//! - Chroma runs the same test at half resolution on `C1` and `C2` (their
//!   larger `z`, `σ²` from their own models at the cell's mean of `L`, the
//!   chroma's 3x3-mean ratio), scaling the luma's new age instead of `C`;
//!   the age stored is the luma's.
//!
//! The stream's [`TemporalVariant`] picks the test above (`Doc`) or
//! `Local3x3`, which changes three things and nothing else:
//!
//! - **Level.** `σ_X²` is read at `L₃`, the 3x3 mean of `L` over the same
//!   window as `D` (edges clamped, each pixel's `L` at its own cell's `v`),
//!   instead of the pixel's `L`; the chroma takes the cell's mean of `L₃`.
//!   The window then sets its own threshold: one bright noisy pixel does
//!   not raise the noise its window is tested against.
//! - **Correlation.** The 3x3 mean's variance ratio becomes
//!   `f₃·c₃` (`(f₃·c₃)` computed first), `c₃` the stream's
//!   [`OutputNoise::luma_corr3`] (`c1_corr3`, `c2_corr3` for the chroma):
//!   with the 4-cell noise correlated over about 6 px, a 3x3 mean keeps
//!   `F(k₃)/F(k₁)` more of the pixel's variance than white noise would
//!   (`F` the measured block factor, `k₁` and `k₃` the same-colour samples
//!   per axis behind one output and behind the 3x3 mean). Without it the
//!   test reads that noise as motion at the downscaled sizes.
//! - **Exposure step.** The host also halves every age when `E_t/E_s` is
//!   above [`EXPOSURE_STEP`] or below its inverse (see
//!   [`TemporalState::plan_frame`]).
//!
//! The frame's controls ([`crate::params::FrameControls`]) set two more
//! numbers, both today's at their defaults:
//!
//! - **The age cap** `c` in whole frames (7, fewer under a temporal
//!   strength below 1): the previous age is held under it after the
//!   halving, the grown age is `min(a₀ + 1, c)`, and `k` rises from `c` to
//!   `2c + 1` over the last frame of age (the variance ratio of a recursive
//!   mean of weight `1/(c + 1)`; 7 to 15 at the full cap). A cap of 0
//!   (`temporal` off) leaves every age 0: the output is the frame, as
//!   *Off*, and the state restarts from it.
//! - **The blend stretch** `e` (1/256, above a strength of 1): the update
//!   weight reads the age `a + ⌊(a·e + 128)/256⌋` (at most 448/32), so the
//!   state keeps more of its past while the motion test, `K` and S7 read
//!   the stored age.
//!
//! **Exact decision.** The age is decided from `z`, and an f32 `z`
//! computed in a different order (or with a fused multiply-add, which a GPU
//! compiler may form from any product followed by a sum) differs in its
//! last bits; the age would then differ in one cell and the difference
//! would stay in the recursive state. So the test runs in integers that S6
//! on the GPU (`kernels/output/s6.wgsl`) reproduces bit for bit from the
//! same S5 output and state:
//!
//! - ages `a` in units of 1/32 frame (u8, cap 224); `a₀` is the stored age,
//!   halved exactly (`a >> 1`) after a gap or a local3x3 exposure step;
//! - `K = 32·k`: `a₀ + 32` up to 192, then `8` per unit to 480 at 224
//!   (continuous, so an age one unit apart moves the level by little);
//! - samples `x̂ = ⌊16·X⌉` and state `ŝ = ⌊(u − offset)·r⌉` in 1/16 DN
//!   (`u` the state's code, `r` the exposure ratio; ties to even, since
//!   WGSL's `round` is half-to-even and no sum follows the product for a
//!   compiler to fuse), within ±(2¹⁸ − 1);
//! - `N = |Σ₃ₓ₃(x̂ − ŝ)|` (edges clamped), at most 2²⁰ − 1, so
//!   `mean₃ₓ₃(D) = N/144` DN;
//! - the level `L̂ = ⌊(32·x̂ + K·ŝ)/(K + 32)⌋` (truncated toward 0) in
//!   1/16 DN; local3x3 sums nine of them, each at its own cell's `K`;
//! - the variance `q = max(⌊2¹²·g·a·L⌉ + ⌊2¹²·g·b⌉, ⌊2¹²·g/256⌉)` in
//!   2⁻¹² DN² (`g` the 3x3-mean ratio, `f₃` or `f₃·c₃`; the products are
//!   single f32 multiplications in a fixed order, so both sides round them
//!   alike; the level term is divided by 9, truncated, after local3x3's
//!   nine-sums), the level term within ±2³⁰ and the others within ±2²⁹;
//! - per term, `Zc = ⌈128·z⌉` clamped to [256, 512], exactly: with
//!   `z² = 16·M/P`, `P = 81·(K + 32)·q < 2^45.92` and `M = N²·K < 2⁴⁹`,
//!   `Zc = 512` when `M > P`, `256` when `4·M ≤ P`, and otherwise the
//!   smallest `u` with `u²·P ≥ M·2¹⁸` (every product at most 2^63.92):
//!   a fixed 8-step binary search over (256, 512] on `P` and `M·2¹⁸`
//!   shifted to 14 bits of `P` (u32) gives it within one, and two 64-bit
//!   checks settle it;
//! - the new age `⌊C·(512 − Ẑ)/256⌋`, `Ẑ` the cell's largest `Zc` and `C`
//!   the grown age `min(a₀ + 32, 224)`; the chroma's `⌊α·(512 − Ẑ_c)/256⌋`
//!   from the luma's new age `α`; the weight `32/(α + 32)`.
//!
//! The rule is continuous: one unit of `N` moves `Zc`, and so the age, by
//! at most `⌈128/σ_N⌉` units (`σ_N = √(P/(16·K))`, 144 times the 3x3
//! mean's deviation in DN: one unit above 0.89 DN), so an output moves by
//! at most `|X − S|/33` where the two sides' inputs differ by one unit.
//! Outside the ramp and at whole ages it is the integer rule (the
//! age `min(a₀ + 1, 7)` below `z = 2`, 0 above `z = 4`) times 32. Over
//! many frames the two sides' states are not proved to stay within a
//! bound inside the ramp, where a state difference feeds back through `N`.
//!
//! Rounding is `⌊x + ½⌋` everywhere else (the state's codes).
//!
//! **Output.** In every mode S6 outputs its values as the state stores
//! them, decoded: `decode(encode(v))`, within 1/32 DN of `v`. The GPU's S6
//! is a pass of its own that always writes the back copy (the next state
//! on an update, scratch otherwise), and its tail reads S6's output there;
//! S7 here reads the same values.

use std::num::NonZeroUsize;
use std::ops::Range;

use serde::Serialize;

use super::jobs::{bands, run_jobs, StageError};
use super::opponent::{BandPlanes, OpponentPlanes};
use crate::abi::age::{AGE_ONE, ZC_HIGH, ZC_HINT_BITS, ZC_LOW};
use crate::params::{FrameParams, TemporalFrame};
use crate::stream::{OutputNoise, TemporalVariant, EXPOSURE_STEP};

/// The chroma state's offset: 2048 DN.
pub const CHROMA_OFFSET: f32 = 32_768.0;
/// The luma state's pedestal: 64 DN, as in the sensor plane.
pub const LUMA_OFFSET: f32 = 1024.0;
/// Output rows per S6 job.
const BAND_ROWS: u32 = 16;

/// The update weight `1/(a + 1)` at age `a` (in 1/32 frame): S6's, and
/// S7's strength factor.
#[inline]
pub(crate) fn age_weight(a: u8) -> f32 {
    AGE_ONE as f32 / (f32::from(a) + AGE_ONE as f32)
}

/// S6's update weight at age `a` under the frame's blend stretch `e`
/// (1/256): [`age_weight`] at `a + ⌊(a·e + 128)/256⌋`, so `e = 0` is it
/// exactly.
#[inline]
fn blend_weight(a: u8, stretch: u32) -> f32 {
    let a = u32::from(a);
    let stretched = a + ((a * stretch + 128) >> 8);
    AGE_ONE as f32 / (stretched as f32 + AGE_ONE as f32)
}

#[inline]
fn decode(u: u16, offset: f32) -> f32 {
    (f32::from(u) - offset) * 0.0625
}

#[inline]
fn encode(v: f32, offset: f32) -> u16 {
    ((v * 16.0 + 0.5).floor() + offset).clamp(0.0, 65_535.0) as u16
}

/// The luma state's pedestal and the chroma state's offset, as codes.
const LUMA_ZERO: i32 = 1024;
const CHROMA_ZERO: i32 = 32_768;
/// The bound of a sample or state value, 1/16 DN: 2¹⁸ − 1.
const SAMPLE_LIMIT: f32 = 262_143.0;
/// The bound of `N`, a 3x3 sum of differences in 1/16 DN: 2²⁰ − 1.
const SUM_LIMIT: u32 = (1 << 20) - 1;
/// Variances are in 2⁻¹² DN².
const VARIANCE_ONE: f32 = 4096.0;
/// [`super::opponent::VARIANCE_FLOOR`] (1/256 DN²) in 2⁻¹² DN².
const VARIANCE_FLOOR_Q: f32 = 16.0;
/// The level term's bound and the offset term's (2⁻¹² DN²): their sum
/// stays within i32.
const LEVEL_TERM_LIMIT: f32 = 1_073_741_824.0;
const OFFSET_TERM_LIMIT: f32 = 536_870_912.0;
/// `σ²·2¹²` per unit of a level sum in 1/16 DN: one level (or nine, the
/// term then divided by 9), and a cell's four (or four nine-sums).
const PIXEL_LEVEL_SCALE: f32 = 256.0;
const CELL_LEVEL_SCALE: f32 = 64.0;

/// `⌊16·v⌉`, ties to even: a sample in 1/16 DN.
#[inline]
fn sample_q(v: f32) -> i32 {
    (v * 16.0)
        .round_ties_even()
        .clamp(-SAMPLE_LIMIT, SAMPLE_LIMIT) as i32
}

/// The state's code `u` in this frame's units, 1/16 DN: `⌊(u − zero)·r⌉`.
#[inline]
fn state_q(u: u16, zero: i32, ratio: f32) -> i32 {
    ((i32::from(u) - zero) as f32 * ratio)
        .round_ties_even()
        .clamp(-SAMPLE_LIMIT, SAMPLE_LIMIT) as i32
}

/// `K = 32·k` at age `a` (1/32 frame) under the frame's cap `c` (1/32
/// frame, whole frames): `a + 32` up to `c − 32` (k = age + 1), then
/// `c/32 + 1` per unit to `2·c + 32` at the cap, the variance ratio of a
/// recursive mean of weight `32/(c + 32)`. At the full cap 224: up to the
/// knee [`crate::abi::age::AGE_KNEE_Q`], then 8 per unit to 480 (k from 7 to 15 over the
/// last frame).
#[inline]
fn k_q(a: u32, cap: u32) -> u32 {
    if a + AGE_ONE <= cap {
        a + AGE_ONE
    } else {
        (a + AGE_ONE - cap) * (cap / AGE_ONE + 1) + cap
    }
}

/// The level `(32·x̂ + K·ŝ)/(K + 32)` in 1/16 DN, truncated toward 0.
#[inline]
fn level_q(xq: i32, sq: i32, k: u32) -> i32 {
    let k = k as i32;
    (32 * xq + k * sq) / (k + 32)
}

/// `g·max(a·L + b, 1/256)` in 2⁻¹² DN², `L` = `level_sum`·`scale`/4096 DN
/// (divided by 9 when `ninths`): see the module documentation.
#[inline]
fn variance_q((a, b): (f32, f32), g: f32, level_sum: i32, scale: f32, ninths: bool) -> u32 {
    let level = (((g * a) * level_sum.max(0) as f32) * scale)
        .round_ties_even()
        .clamp(-LEVEL_TERM_LIMIT, LEVEL_TERM_LIMIT) as i32;
    let level = if ninths { level / 9 } else { level };
    let offset = ((g * b) * VARIANCE_ONE)
        .round_ties_even()
        .clamp(-OFFSET_TERM_LIMIT, OFFSET_TERM_LIMIT) as i32;
    let floor = (g * VARIANCE_FLOOR_Q)
        .round_ties_even()
        .clamp(1.0, OFFSET_TERM_LIMIT) as i32;
    (level + offset).max(floor) as u32
}

/// One `z` of the motion test: `z² = 16·N²·K/(81·(K + 32)·q)` at the
/// cell's `K` (`N²·k·2¹²/(20736·(k + 1)·q)` with `k = K/32`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct ZTerm {
    /// `N`, clamped to [`SUM_LIMIT`].
    n: u32,
    /// The variance, 2⁻¹² DN².
    q: u32,
}

impl ZTerm {
    fn new(sum: i32, q: u32) -> ZTerm {
        ZTerm {
            n: sum.unsigned_abs().min(SUM_LIMIT),
            q,
        }
    }

    /// `⌈128·z⌉` clamped to [`ZC_LOW`, `ZC_HIGH`] at `K` = `k`, exactly
    /// (see the module documentation): `P = 81·(K + 32)·q < 2^45.92`,
    /// `M = N²·K < 2⁴⁹`; in the band `M ≤ P`, so `R = M·2¹⁸` and every
    /// `u²·P` (u ≤ 512) stay at or below 2^63.92.
    fn zc(self, k: u32) -> u32 {
        let p = u64::from(81 * (k + AGE_ONE)) * u64::from(self.q);
        let m = u64::from(self.n) * u64::from(self.n) * u64::from(k);
        if m > p {
            return ZC_HIGH;
        }
        if 4 * m <= p {
            return ZC_LOW;
        }
        let r = m << 18;
        let h = zc_hint(p, r);
        // The answer is h − 1, h or h + 1 (see `zc_hint`), and at most
        // ZC_HIGH since R ≤ 512²·P.
        if h > ZC_LOW + 1 && u64::from((h - 1) * (h - 1)) * p >= r {
            h - 1
        } else if u64::from(h * h) * p >= r {
            h
        } else {
            h + 1
        }
    }
}

/// The band's answer on 14-bit operands, in u32: `P` and `R` shifted right
/// by `s` so that `P` keeps 14 bits (`P' ≥ 2¹³` when `s > 0`), then the
/// smallest `v` in (256, 512] with `v²·P' ≥ R'` by 8 halving steps (512
/// when none). `R' < 2¹⁸·(P' + 1) ≤ 2³²` since `R ≤ 2¹⁸·P`, and every
/// `v²·P'` is below 2³². `R'/P'` is within a factor `1 ± 2⁻¹²` of `R/P`,
/// so the threshold `√(R'/P')` is within 1/16 of `√(R/P)` (≤ 512): the
/// exact answer is this one or a neighbour. Integers only, as on the GPU.
#[inline]
fn zc_hint(p: u64, r: u64) -> u32 {
    let s = (u64::BITS - p.leading_zeros()).saturating_sub(ZC_HINT_BITS);
    let (p, r) = ((p >> s) as u32, (r >> s) as u32);
    let mut u = ZC_LOW;
    for i in 1..=8 {
        let v = u + ((ZC_HIGH - ZC_LOW) >> i);
        if v * v * p < r {
            u = v;
        }
    }
    u + 1
}

/// `⌊c·(ZC_HIGH − Ẑ)/256⌋`, `Ẑ` the largest `Zc` of `zs` at `K` = `k`:
/// `c` below `z = 2`, 0 above `z = 4`, linear between.
#[inline]
fn scaled_age(c: u32, k: u32, zs: &[ZTerm]) -> u8 {
    let z = zs.iter().map(|t| t.zc(k)).fold(ZC_LOW, u32::max);
    ((c * (ZC_HIGH - z)) >> 8) as u8
}

/// The luma age rule on a cell's four `z`, from the age grown up to the
/// frame's cap.
#[inline]
fn next_age(a0: u8, k: u32, zs: &[ZTerm], cap: u32) -> u8 {
    scaled_age((u32::from(a0) + AGE_ONE).min(cap), k, zs)
}

/// The chroma age rule on `z₁` and `z₂`, from the luma's new age.
#[inline]
fn chroma_age(a: u8, k: u32, zs: &[ZTerm]) -> u8 {
    scaled_age(u32::from(a), k, zs)
}

/// Each element's sum with its neighbours on the row, ends clamped.
fn row_sums(row: &[i32]) -> Vec<i32> {
    (0..row.len())
        .map(|i| {
            let l = row[i.saturating_sub(1)];
            let r = row[(i + 1).min(row.len() - 1)];
            l + row[i] + r
        })
        .collect()
}

/// One copy of the state: luma codes per pixel (12.4 with the pedestal),
/// C1 and C2 codes and ages (1/32 frame) per 2x2 cell.
#[derive(Debug, Clone, PartialEq)]
pub struct StateCopy {
    pub luma: Vec<u16>,
    pub c1: Vec<u16>,
    pub c2: Vec<u16>,
    pub age: Vec<u8>,
}

/// What the host keeps of a stream's last recorded frame, to decide the
/// next frame's S6 (the CPU state and the GPU pass share it).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalClock {
    valid: bool,
    exposure: f32,
    timestamp_ns: u64,
}

impl Default for TemporalClock {
    fn default() -> TemporalClock {
        TemporalClock {
            valid: false,
            exposure: 1.0,
            timestamp_ns: 0,
        }
    }
}

impl TemporalClock {
    /// Whether the state holds a frame of this stream.
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// The host's decision for a frame: `on` is the stream's switch,
    /// `variant` its motion test, `corrupt` the sensor domain's flag,
    /// `period_ns` the capture period times the lane's publish interval.
    /// Ages are halved after a gap above 1.5 periods and, under local3x3,
    /// when the exposure ratio `r` is a step: `r > EXPOSURE_STEP` or
    /// `r·EXPOSURE_STEP < 1`. The frame's controls give the age cap and
    /// the blend stretch ([`crate::params::FrameControls`]).
    pub fn plan_frame(
        &self,
        frame: &FrameParams,
        on: bool,
        variant: TemporalVariant,
        corrupt: bool,
        period_ns: u64,
    ) -> TemporalFrame {
        let state_valid = self.valid && !frame.temporal_reset;
        let gap = u128::from(frame.timestamp_ns.saturating_sub(self.timestamp_ns));
        let exposure_ratio = if state_valid {
            frame.exposure / self.exposure
        } else {
            1.0
        };
        let step = variant == TemporalVariant::Local3x3
            && (exposure_ratio > EXPOSURE_STEP || exposure_ratio * EXPOSURE_STEP < 1.0);
        TemporalFrame {
            on,
            state_valid,
            halve_age: state_valid && (2 * gap > 3 * u128::from(period_ns) || step),
            update: !corrupt,
            exposure_ratio,
            period_ns,
            variant,
            age_cap: frame.controls.age_cap(),
            age_stretch: frame.controls.age_stretch(),
        }
    }

    /// Records `frame` as the state's, after a run that wrote it.
    pub fn record(&mut self, frame: &FrameParams) {
        self.valid = true;
        self.exposure = frame.exposure;
        self.timestamp_ns = frame.timestamp_ns;
    }
}

/// The temporal state of one stream.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalState {
    width: u32,
    height: u32,
    copies: [StateCopy; 2],
    front: usize,
    clock: TemporalClock,
}

/// What S6 did with a frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TemporalOutcome {
    /// Filtered (or passed at age 0) and written to the state.
    Updated,
    /// Corrupt with a valid state: the output is the state.
    Repeated,
    /// Corrupt without a state: the output is the frame, nothing written.
    PassedCorrupt,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Repeat,
    Fresh,
    Filter,
}

struct Ctx<'a> {
    w: usize,
    h: usize,
    x: &'a OpponentPlanes,
    front: &'a StateCopy,
    ratio: f32,
    halve: bool,
    /// The local3x3 test.
    local: bool,
    noise: OutputNoise,
    mode: Mode,
    /// The frame's age cap (1/32 frame) and blend stretch (1/256).
    cap: u32,
    stretch: u32,
}

/// One band of the state copy being written.
struct StateBand<'a> {
    luma: &'a mut [u16],
    c1: &'a mut [u16],
    c2: &'a mut [u16],
    age: &'a mut [u8],
}

impl StateBand<'_> {
    /// Records the band's output and ages.
    fn write(&mut self, out: &BandPlanes<'_>, ages: &[u8]) {
        for (s, &v) in self.luma.iter_mut().zip(out.y.iter()) {
            *s = encode(v, LUMA_OFFSET);
        }
        for (s, &v) in self.c1.iter_mut().zip(out.c1.iter()) {
            *s = encode(v, CHROMA_OFFSET);
        }
        for (s, &v) in self.c2.iter_mut().zip(out.c2.iter()) {
            *s = encode(v, CHROMA_OFFSET);
        }
        self.age.copy_from_slice(ages);
    }
}

/// One band's writable parts.
struct Band<'a> {
    out: BandPlanes<'a>,
    ages: &'a mut [u8],
    state: Option<StateBand<'a>>,
}

/// S6's output: the filtered planes and the age of each 2x2 cell (1/32
/// frame), which S7 scales its strength by.
#[derive(Debug, Clone, PartialEq)]
pub struct TemporalOutput {
    pub planes: OpponentPlanes,
    pub ages: Vec<u8>,
}

impl TemporalOutput {
    /// Zeroed planes and ages for an even `width` × `height`.
    pub fn new(width: u32, height: u32) -> TemporalOutput {
        TemporalOutput {
            planes: OpponentPlanes::new(width, height),
            ages: vec![0; width as usize * height as usize / 4],
        }
    }
}

impl TemporalState {
    /// An empty (invalid) state for an even `width` × `height` output.
    pub fn new(width: u32, height: u32) -> TemporalState {
        let n = width as usize * height as usize;
        let copy = StateCopy {
            luma: vec![LUMA_OFFSET as u16; n],
            c1: vec![CHROMA_OFFSET as u16; n / 4],
            c2: vec![CHROMA_OFFSET as u16; n / 4],
            age: vec![0; n / 4],
        };
        TemporalState {
            width,
            height,
            copies: [copy.clone(), copy],
            front: 0,
            clock: TemporalClock::default(),
        }
    }

    /// Whether the state holds a frame of this stream.
    pub fn is_valid(&self) -> bool {
        self.clock.is_valid()
    }

    /// The state's luma (12.4 with the pedestal), chroma and ages.
    pub fn luma(&self) -> &[u16] {
        &self.copies[self.front].luma
    }

    /// One age per 2x2 cell, in 1/32 frame ([`crate::abi::age`]).
    pub fn ages(&self) -> &[u8] {
        &self.copies[self.front].age
    }

    /// The state's C1 and C2 codes, one per 2x2 cell.
    pub fn chroma(&self) -> (&[u16], &[u16]) {
        let copy = &self.copies[self.front];
        (&copy.c1, &copy.c2)
    }

    /// The copy S6 reads next (the last update's).
    pub fn front_copy(&self) -> &StateCopy {
        &self.copies[self.front]
    }

    /// The output size the state holds.
    pub fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// What the host keeps of the frame that wrote the state (a GPU pass
    /// seeded from this state takes it too).
    pub fn clock(&self) -> TemporalClock {
        self.clock
    }

    /// The host's decision for a frame ([`TemporalClock::plan_frame`]).
    pub fn plan_frame(
        &self,
        frame: &FrameParams,
        on: bool,
        variant: TemporalVariant,
        corrupt: bool,
        period_ns: u64,
    ) -> TemporalFrame {
        self.clock
            .plan_frame(frame, on, variant, corrupt, period_ns)
    }

    /// Runs S6 on `x` into `out`, and records the frame when `tf.update`.
    pub fn run(
        &mut self,
        x: &OpponentPlanes,
        tf: &TemporalFrame,
        noise: &OutputNoise,
        frame: &FrameParams,
        threads: NonZeroUsize,
        out: &mut TemporalOutput,
    ) -> Result<TemporalOutcome, StageError> {
        let want = (self.width, self.height);
        for (what, got) in [
            ("S6 input", (x.width(), x.height())),
            ("S6 output", (out.planes.width(), out.planes.height())),
        ] {
            if got != want {
                return Err(StageError::Shape { what, got, want });
            }
        }
        if out.ages.len() != self.copies[0].age.len() {
            return Err(StageError::Shape {
                what: "age plane",
                got: (out.ages.len() as u32, 1),
                want: (self.copies[0].age.len() as u32, 1),
            });
        }
        // A cap of 0 (the frame's `temporal` off) leaves every age 0: the
        // frame, as Fresh gives it.
        let (mode, outcome) = match (tf.update, tf.state_valid) {
            (false, true) => (Mode::Repeat, TemporalOutcome::Repeated),
            (false, false) => (Mode::Fresh, TemporalOutcome::PassedCorrupt),
            (true, true) if tf.on && tf.age_cap > 0 => (Mode::Filter, TemporalOutcome::Updated),
            (true, _) => (Mode::Fresh, TemporalOutcome::Updated),
        };
        let rows = bands(self.height, BAND_ROWS);
        let (front, back) = match self.copies.split_at_mut(1) {
            (a, b) if self.front == 0 => (&a[0], &mut b[0]),
            (a, b) => (&b[0], &mut a[0]),
        };
        let ctx = Ctx {
            w: self.width as usize,
            h: self.height as usize,
            x,
            front,
            ratio: tf.exposure_ratio,
            halve: tf.halve_age,
            local: tf.variant == TemporalVariant::Local3x3,
            noise: *noise,
            mode,
            cap: tf.age_cap * AGE_ONE,
            stretch: tf.age_stretch,
        };
        let w = ctx.w;
        let mut jobs = Vec::with_capacity(rows.len());
        let mut ages_rest = &mut out.ages[..];
        let mut state = tf.update.then_some(StateBand {
            luma: &mut back.luma[..],
            c1: &mut back.c1[..],
            c2: &mut back.c2[..],
            age: &mut back.age[..],
        });
        for b in out.planes.bands_mut(&rows) {
            let n = b.rows.len() * w;
            let (a, rest) = std::mem::take(&mut ages_rest).split_at_mut(n / 4);
            ages_rest = rest;
            let band_state = state.as_mut().map(|s| {
                let (l0, l1) = std::mem::take(&mut s.luma).split_at_mut(n);
                s.luma = l1;
                let (a0, a1) = std::mem::take(&mut s.c1).split_at_mut(n / 4);
                s.c1 = a1;
                let (b0, b1) = std::mem::take(&mut s.c2).split_at_mut(n / 4);
                s.c2 = b1;
                let (g0, g1) = std::mem::take(&mut s.age).split_at_mut(n / 4);
                s.age = g1;
                StateBand {
                    luma: l0,
                    c1: a0,
                    c2: b0,
                    age: g0,
                }
            });
            jobs.push(Band {
                out: b,
                ages: a,
                state: band_state,
            });
        }
        run_jobs(threads, jobs, |band| ctx.band(band))?;
        if tf.update {
            self.front = 1 - self.front;
            self.clock.record(frame);
        }
        Ok(outcome)
    }
}

impl Ctx<'_> {
    /// The band in its mode, then its output as the state stores it: S7
    /// reads S6's values decoded from their codes (the GPU's S6 pass
    /// writes them to the back copy, which the tail reads), and an update
    /// records those codes.
    fn band(&self, mut b: Band<'_>) {
        match self.mode {
            Mode::Repeat => self.repeat(&mut b),
            Mode::Fresh => self.fresh(&mut b),
            Mode::Filter => self.filter(&mut b),
        }
        for (plane, offset) in [
            (&mut *b.out.y, LUMA_OFFSET),
            (&mut *b.out.c1, CHROMA_OFFSET),
            (&mut *b.out.c2, CHROMA_OFFSET),
        ] {
            for v in plane.iter_mut() {
                *v = decode(encode(*v, offset), offset);
            }
        }
        if let Some(st) = b.state.as_mut() {
            st.write(&b.out, b.ages);
        }
    }

    /// The state, read in this frame's units.
    fn repeat(&self, b: &mut Band<'_>) {
        let w = self.w;
        let r = b.out.rows.clone();
        let (l0, c0) = (r.start as usize * w, r.start as usize * w / 4);
        for (o, &u) in b.out.y.iter_mut().zip(&self.front.luma[l0..]) {
            *o = decode(u, LUMA_OFFSET) * self.ratio;
        }
        for (o, &u) in b.out.c1.iter_mut().zip(&self.front.c1[c0..]) {
            *o = decode(u, CHROMA_OFFSET) * self.ratio;
        }
        for (o, &u) in b.out.c2.iter_mut().zip(&self.front.c2[c0..]) {
            *o = decode(u, CHROMA_OFFSET) * self.ratio;
        }
        b.ages
            .copy_from_slice(&self.front.age[c0..c0 + b.ages.len()]);
    }

    /// Age 0: the output is the frame.
    fn fresh(&self, b: &mut Band<'_>) {
        let w = self.w;
        let r = b.out.rows.clone();
        let (l0, c0) = (r.start as usize * w, r.start as usize * w / 4);
        let n = b.out.y.len();
        let cn = b.out.c1.len();
        b.out.y.copy_from_slice(&self.x.y[l0..l0 + n]);
        b.out.c1.copy_from_slice(&self.x.c1[c0..c0 + cn]);
        b.out.c2.copy_from_slice(&self.x.c2[c0..c0 + cn]);
        b.ages.fill(0);
    }

    /// `D = x̂ − ŝ` (1/16 DN) over `rows`, rows clamped to the frame, `w`
    /// per row.
    fn differences(
        &self,
        x: &[f32],
        state: &[u16],
        zero: i32,
        w: usize,
        rows: Range<i64>,
        last: i64,
    ) -> Vec<i32> {
        let mut d = Vec::with_capacity(rows.clone().count() * w);
        for y in rows {
            let at = y.clamp(0, last) as usize * w;
            d.extend(
                x[at..at + w]
                    .iter()
                    .zip(&state[at..at + w])
                    .map(|(&xv, &u)| sample_q(xv) - state_q(u, zero, self.ratio)),
            );
        }
        d
    }

    fn filter(&self, b: &mut Band<'_>) {
        let (w, h) = (self.w, self.h);
        let (cw, chh) = (w / 2, h / 2);
        let r = b.out.rows.clone();
        let (y0, y1) = (r.start as usize, r.end as usize);
        let (c0, c1r) = (y0 / 2, y1 / 2);
        let n = &self.noise;
        let x = self.x;
        let front = self.front;
        // Luma differences with one row of halo, and their row sums.
        let d = self.differences(
            &x.y,
            &front.luma,
            LUMA_ZERO,
            w,
            y0 as i64 - 1..y1 as i64 + 1,
            h as i64 - 1,
        );
        let sums: Vec<Vec<i32>> = d.chunks(w).map(row_sums).collect();
        // Local3x3: the levels over the same rows, and their row sums.
        let level_sums: Vec<Vec<i32>> = if self.local {
            let mut l = Vec::with_capacity((y1 - y0 + 2) * w);
            for y in y0 as i64 - 1..y1 as i64 + 1 {
                let yc = y.clamp(0, h as i64 - 1) as usize;
                l.extend((0..w).map(|i| self.pixel_level(yc, i)));
            }
            l.chunks(w).map(row_sums).collect()
        } else {
            Vec::new()
        };
        let (luma_ratio, c1_ratio, c2_ratio) = self.mean_ratios();
        // Per pixel: its z term, the state in this frame's units, and its
        // level (1/16 DN; local3x3: the nine-sum).
        let mut z = vec![ZTerm::default(); (y1 - y0) * w];
        let mut s_luma = vec![0.0f32; (y1 - y0) * w];
        let mut level = vec![0i32; (y1 - y0) * w];
        for j in 0..y1 - y0 {
            let y = y0 + j;
            for i in 0..w {
                let sum = (sums[j][i] + sums[j + 1][i]) + sums[j + 2][i];
                let u = front.luma[y * w + i];
                let k = self.k(self.prev_age(front.age[(y / 2) * cw + i / 2]));
                let l = if self.local {
                    (level_sums[j][i] + level_sums[j + 1][i]) + level_sums[j + 2][i]
                } else {
                    level_q(
                        sample_q(x.y[y * w + i]),
                        state_q(u, LUMA_ZERO, self.ratio),
                        k,
                    )
                };
                let q = variance_q(n.luma, luma_ratio, l, PIXEL_LEVEL_SCALE, self.local);
                z[j * w + i] = ZTerm::new(sum, q);
                s_luma[j * w + i] = decode(u, LUMA_OFFSET) * self.ratio;
                level[j * w + i] = l;
            }
        }
        // Cell ages, then the luma update.
        for cj in c0..c1r {
            let (ja, jb) = ((2 * cj - y0) * w, (2 * cj + 1 - y0) * w);
            for ci in 0..cw {
                let (a, bb) = (ja + 2 * ci, jb + 2 * ci);
                let a0 = self.prev_age(front.age[cj * cw + ci]);
                let k = self.k(a0);
                b.ages[(cj - c0) * cw + ci] =
                    next_age(a0, k, &[z[a], z[a + 1], z[bb], z[bb + 1]], self.cap);
            }
        }
        for j in 0..y1 - y0 {
            let y = y0 + j;
            for i in 0..w {
                let age = b.ages[(y / 2 - c0) * cw + i / 2];
                let xv = x.y[y * w + i];
                let s = s_luma[j * w + i];
                b.out.y[j * w + i] = if age == 0 {
                    xv
                } else {
                    s + (xv - s) * blend_weight(age, self.stretch)
                };
            }
        }
        // Chroma: the same test at half resolution, from the luma's age.
        let d1 = self.differences(
            &x.c1,
            &front.c1,
            CHROMA_ZERO,
            cw,
            c0 as i64 - 1..c1r as i64 + 1,
            chh as i64 - 1,
        );
        let d2 = self.differences(
            &x.c2,
            &front.c2,
            CHROMA_ZERO,
            cw,
            c0 as i64 - 1..c1r as i64 + 1,
            chh as i64 - 1,
        );
        let s1: Vec<Vec<i32>> = d1.chunks(cw).map(row_sums).collect();
        let s2: Vec<Vec<i32>> = d2.chunks(cw).map(row_sums).collect();
        for cj in c0..c1r {
            let j = cj - c0;
            for ci in 0..cw {
                let m1 = (s1[j][ci] + s1[j + 1][ci]) + s1[j + 2][ci];
                let m2 = (s2[j][ci] + s2[j + 1][ci]) + s2[j + 2][ci];
                let (ra, rb) = ((2 * cj - y0) * w + 2 * ci, (2 * cj + 1 - y0) * w + 2 * ci);
                // The cell's level: four levels (or nine-sums) summed.
                let cell = (level[ra] + level[ra + 1]) + (level[rb] + level[rb + 1]);
                let k = self.k(self.prev_age(front.age[cj * cw + ci]));
                let z1 = ZTerm::new(
                    m1,
                    variance_q(n.c1, c1_ratio, cell, CELL_LEVEL_SCALE, self.local),
                );
                let z2 = ZTerm::new(
                    m2,
                    variance_q(n.c2, c2_ratio, cell, CELL_LEVEL_SCALE, self.local),
                );
                let ca = chroma_age(b.ages[j * cw + ci], k, &[z1, z2]);
                let at = cj * cw + ci;
                let o = j * cw + ci;
                for (outp, xp, st) in [
                    (&mut b.out.c1, &x.c1, &front.c1),
                    (&mut b.out.c2, &x.c2, &front.c2),
                ] {
                    let xv = xp[at];
                    outp[o] = if ca == 0 {
                        xv
                    } else {
                        let s = decode(st[at], CHROMA_OFFSET) * self.ratio;
                        s + (xv - s) * blend_weight(ca, self.stretch)
                    };
                }
            }
        }
    }

    /// The level of pixel `(i, y)` in 1/16 DN ([`level_q`]), `K` from its
    /// cell's previous age.
    #[inline]
    fn pixel_level(&self, y: usize, i: usize) -> i32 {
        let w = self.w;
        let k = self.k(self.prev_age(self.front.age[(y / 2) * (w / 2) + i / 2]));
        level_q(
            sample_q(self.x.y[y * w + i]),
            state_q(self.front.luma[y * w + i], LUMA_ZERO, self.ratio),
            k,
        )
    }

    /// The previous age, halved exactly after a gap (or a local3x3 exposure
    /// step), then held under the frame's cap.
    #[inline]
    fn prev_age(&self, a: u8) -> u8 {
        let a = if self.halve { a >> 1 } else { a };
        u32::from(a).min(self.cap) as u8
    }

    /// [`k_q`] at the frame's cap.
    #[inline]
    fn k(&self, a: u8) -> u32 {
        k_q(u32::from(a), self.cap)
    }

    /// The 3x3 means' variance ratios: luma, C1, C2.
    fn mean_ratios(&self) -> (f32, f32, f32) {
        let n = &self.noise;
        if self.local {
            (
                n.luma_mean3 * n.luma_corr3,
                n.chroma_mean3 * n.c1_corr3,
                n.chroma_mean3 * n.c2_corr3,
            )
        } else {
            (n.luma_mean3, n.chroma_mean3, n.chroma_mean3)
        }
    }
}

/// One `z` of the motion test step by step ([`trace_cell`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ZStep {
    /// The 3x3 differences `D` (1/16 DN) row by row, edges clamped, and
    /// their sum `N`.
    pub d: [i32; 9],
    pub sum: i32,
    /// The level (1/16 DN; local3x3: the nine-sum) and the variance `q`
    /// (2⁻¹² DN²).
    pub level: i32,
    pub q: u32,
    /// `P = 81·(K + 32)·q` and `M = N²·K`: `M > P` gives 512, `4·M ≤ P`
    /// 256.
    pub p: u64,
    pub m: u64,
    /// In the band: the hint `h` and the two 64-bit checks
    /// `(h − 1)²·P ≥ R` and `h²·P ≥ R` (`R = M·2¹⁸`); 0 and false outside.
    pub hint: u32,
    pub check_below: bool,
    pub check_at: bool,
    /// `Zc = ⌈128·z⌉` clamped to [256, 512].
    pub zc: u32,
}

impl ZStep {
    fn new(d: [i32; 9], level: i32, q: u32, k: u32) -> ZStep {
        let sum = d.iter().sum();
        let t = ZTerm::new(sum, q);
        let p = u64::from(81 * (k + AGE_ONE)) * u64::from(t.q);
        let m = u64::from(t.n) * u64::from(t.n) * u64::from(k);
        let (hint, check_below, check_at) = if m > p || 4 * m <= p {
            (0, false, false)
        } else {
            let r = m << 18;
            let h = zc_hint(p, r);
            (
                h,
                h > ZC_LOW + 1 && u64::from((h - 1) * (h - 1)) * p >= r,
                u64::from(h * h) * p >= r,
            )
        };
        ZStep {
            d,
            sum,
            level,
            q,
            p,
            m,
            hint,
            check_below,
            check_at,
            zc: t.zc(k),
        }
    }

    fn term(&self) -> ZTerm {
        ZTerm::new(self.sum, self.q)
    }
}

/// S6's age rule at one cell of a filtered frame, step by step: its
/// inputs, each `z`, and the ages it decides ([`trace_cell`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CellTrace {
    /// S5's luma `⌊16·x⌉` (1/16 DN) and the state's luma codes on the 4x4
    /// pixels the cell's tests read (rows and columns `2c − 1 ..= 2c + 2`,
    /// edges clamped).
    pub x_luma: [[i32; 4]; 4],
    pub state_luma: [[u16; 4]; 4],
    /// S5's C1 and C2 (1/16 DN) and the state's codes on the 3x3 cells
    /// around the cell.
    pub x_c1: [[i32; 3]; 3],
    pub x_c2: [[i32; 3]; 3],
    pub state_c1: [[u16; 3]; 3],
    pub state_c2: [[u16; 3]; 3],
    /// The state's age, the previous age (halved after a gap) and `K`.
    pub state_age: u8,
    pub prev_age: u8,
    pub k: u32,
    /// The four pixels' `z` (row-major), then C1's and C2's.
    pub luma: [ZStep; 4],
    pub c1: ZStep,
    pub c2: ZStep,
    /// The new age (stored) and the chroma's.
    pub age: u8,
    pub chroma_age: u8,
}

/// S6's age rule at cell (`cx`, `cy`) step by step, on the S5 planes `x`
/// and the state copy `front` for a filtered frame `tf`: a bench puts the
/// CPU's inputs and the GPU's (read back) through it side by side, the same
/// arithmetic as S6's.
pub fn trace_cell(
    x: &OpponentPlanes,
    front: &StateCopy,
    tf: &TemporalFrame,
    noise: &OutputNoise,
    (cx, cy): (usize, usize),
) -> CellTrace {
    let ctx = Ctx {
        w: x.width() as usize,
        h: x.height() as usize,
        x,
        front,
        ratio: tf.exposure_ratio,
        halve: tf.halve_age,
        local: tf.variant == TemporalVariant::Local3x3,
        noise: *noise,
        mode: Mode::Filter,
        cap: tf.age_cap * AGE_ONE,
        stretch: tf.age_stretch,
    };
    let (w, h) = (ctx.w, ctx.h);
    let cw = w / 2;
    let at = |v: usize, d: usize, n: usize| (v + d).saturating_sub(1).min(n - 1);
    let (luma_ratio, c1_ratio, c2_ratio) = ctx.mean_ratios();
    let state_age = front.age[cy * cw + cx];
    let prev_age = ctx.prev_age(state_age);
    let k = ctx.k(prev_age);
    let mut luma = [ZStep::default(); 4];
    for (p, step) in luma.iter_mut().enumerate() {
        let (i, y) = (2 * cx + p % 2, 2 * cy + p / 2);
        let d = std::array::from_fn(|t| {
            let o = at(y, t / 3, h) * w + at(i, t % 3, w);
            sample_q(x.y[o]) - state_q(front.luma[o], LUMA_ZERO, ctx.ratio)
        });
        let level = if ctx.local {
            (0..9)
                .map(|t| ctx.pixel_level(at(y, t / 3, h), at(i, t % 3, w)))
                .sum()
        } else {
            ctx.pixel_level(y, i)
        };
        let q = variance_q(noise.luma, luma_ratio, level, PIXEL_LEVEL_SCALE, ctx.local);
        *step = ZStep::new(d, level, q, k);
    }
    let age = next_age(prev_age, k, &luma.map(|s| s.term()), ctx.cap);
    let cell = (luma[0].level + luma[1].level) + (luma[2].level + luma[3].level);
    let chroma = |xp: &[f32], st: &[u16], v: (f32, f32), ratio: f32| {
        let d = std::array::from_fn(|t| {
            let o = at(cy, t / 3, h / 2) * cw + at(cx, t % 3, cw);
            sample_q(xp[o]) - state_q(st[o], CHROMA_ZERO, ctx.ratio)
        });
        ZStep::new(
            d,
            cell,
            variance_q(v, ratio, cell, CELL_LEVEL_SCALE, ctx.local),
            k,
        )
    };
    let c1 = chroma(&x.c1, &front.c1, noise.c1, c1_ratio);
    let c2 = chroma(&x.c2, &front.c2, noise.c2, c2_ratio);
    let px = |r: usize, c: usize| at(2 * cy, r, h) * w + at(2 * cx, c, w);
    let cl = |r: usize, c: usize| at(cy, r, h / 2) * cw + at(cx, c, cw);
    CellTrace {
        x_luma: std::array::from_fn(|r| std::array::from_fn(|c| sample_q(x.y[px(r, c)]))),
        state_luma: std::array::from_fn(|r| std::array::from_fn(|c| front.luma[px(r, c)])),
        x_c1: std::array::from_fn(|r| std::array::from_fn(|c| sample_q(x.c1[cl(r, c)]))),
        x_c2: std::array::from_fn(|r| std::array::from_fn(|c| sample_q(x.c2[cl(r, c)]))),
        state_c1: std::array::from_fn(|r| std::array::from_fn(|c| front.c1[cl(r, c)])),
        state_c2: std::array::from_fn(|r| std::array::from_fn(|c| front.c2[cl(r, c)])),
        state_age,
        prev_age,
        k,
        luma,
        c1,
        c2,
        age,
        chroma_age: chroma_age(age, k, &[c1.term(), c2.term()]),
    }
}

/// The luma pixels and the chroma cells (C1 or C2) whose S5 values
/// `⌊16·x⌉` differ between `a` and `b`.
pub fn s5_differences(a: &OpponentPlanes, b: &OpponentPlanes) -> (usize, usize) {
    let luma =
        a.y.iter()
            .zip(&b.y)
            .filter(|(u, v)| sample_q(**u) != sample_q(**v))
            .count();
    let chroma =
        a.c1.iter()
            .zip(&a.c2)
            .zip(b.c1.iter().zip(&b.c2))
            .filter(|((u1, u2), (v1, v2))| {
                sample_q(**u1) != sample_q(**v1) || sample_q(**u2) != sample_q(**v2)
            })
            .count();
    (luma, chroma)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::abi::age::{AGE_CAP, AGE_CAP_Q, AGE_KNEE_Q};

    #[test]
    fn the_state_encoding_rounds_half_up_and_keeps_signs() {
        assert_eq!(encode(0.0, LUMA_OFFSET), 1024);
        assert_eq!(encode(-1.0, LUMA_OFFSET), 1008);
        assert_eq!(encode(1.0 / 32.0, LUMA_OFFSET), 1025);
        assert_eq!(decode(encode(-3.25, CHROMA_OFFSET), CHROMA_OFFSET), -3.25);
    }

    fn cell(n: u32, q: u32) -> [ZTerm; 4] {
        [ZTerm { n, q }; 4]
    }

    /// The largest `q` [`variance_q`] returns: 2³⁰ + 2²⁹.
    const Q_MAX: u32 = 3 << 29;

    /// `N` at `z = 1` for `K` = `k` and `q`, in f64.
    fn n_at_z1(k: u32, q: u32) -> f64 {
        (81.0 * f64::from(k + AGE_ONE) * f64::from(q) / (16.0 * f64::from(k))).sqrt()
    }

    /// `⌈128·z⌉` clamped to [256, 512] from its definition: the smallest
    /// `u` in the range with `u²·P ≥ N²·K·2¹⁸`, in u128.
    fn zc_reference(t: ZTerm, k: u32) -> u32 {
        let p = 81 * u128::from(k + AGE_ONE) * u128::from(t.q);
        let r = (u128::from(t.n).pow(2) * u128::from(k)) << 18;
        let (mut lo, mut hi) = (ZC_LOW, ZC_HIGH);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if u128::from(mid * mid) * p >= r {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        lo
    }

    #[test]
    fn zc_is_exact() {
        // The largest products, at K = 480 and the largest q, fit 64 bits.
        let p_max = 81 * u128::from(k_q(AGE_CAP_Q, AGE_CAP_Q) + AGE_ONE) * u128::from(Q_MAX);
        assert!(p_max << 18 < 1 << 64 && 511 * 511 * p_max < 1 << 64);
        for k in [32, 33, 64, 160, 191, 192, 193, 224, 300, 479, 480] {
            for q in [1, 2, 3, 1000, 65_536, 724_391, Q_MAX] {
                for z in [2.0, 4.0] {
                    // Every N within 3000 of the band's ends.
                    let edge = (z * n_at_z1(k, q)) as i64;
                    for n in (edge - 3000).max(0)..=(edge + 3000).min(i64::from(SUM_LIMIT)) {
                        let t = ZTerm { n: n as u32, q };
                        assert_eq!(t.zc(k), zc_reference(t, k), "K {k} q {q} N {n}");
                    }
                }
                // Every step inside the band: N within 3 of each u's edge,
                // where the hint's rounding could land on a neighbour.
                for u in ZC_LOW..=ZC_HIGH {
                    let edge = (f64::from(u) / 128.0 * n_at_z1(k, q)) as i64;
                    for n in (edge - 3).max(0)..=(edge + 3).min(i64::from(SUM_LIMIT)) {
                        let t = ZTerm { n: n as u32, q };
                        assert_eq!(t.zc(k), zc_reference(t, k), "K {k} q {q} N {n}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_age_is_continuous_at_its_thresholds() {
        for a0 in [0u8, 1, 31, 32, 96, 191, 192, 193, 223, 224] {
            let k = k_q(u32::from(a0), AGE_CAP_Q);
            let c = (u32::from(a0) + AGE_ONE).min(AGE_CAP_Q) as u8;
            for q in [3u32, 1000, 65_536, 724_391] {
                let p = 81 * u64::from(k + AGE_ONE) * u64::from(q);
                // The bound ⌈128/σ_N⌉ = ⌈512·√(K/P)⌉: the smallest b with
                // b²·P ≥ 2¹⁸·K.
                let mut bound = 1;
                while bound * bound * p < u64::from(k) << 18 {
                    bound += 1;
                }
                let first = (1.9 * n_at_z1(k, q)) as u32;
                let last = ((4.1 * n_at_z1(k, q)) as u32 + 2).min(SUM_LIMIT);
                let mut before: Option<(u8, u8)> = None;
                for n in first..=last {
                    let m = u64::from(n) * u64::from(n) * u64::from(k);
                    let luma = next_age(a0, k, &cell(n, q), AGE_CAP_Q);
                    let chroma = chroma_age(c, k, &[ZTerm { n, q }, ZTerm { n: 0, q }]);
                    if 4 * m <= p {
                        assert_eq!((luma, chroma), (c, c), "a0 {a0} q {q} N {n}: z ≤ 2");
                    }
                    if m >= p {
                        assert_eq!((luma, chroma), (0, 0), "a0 {a0} q {q} N {n}: z ≥ 4");
                    }
                    if let Some((l, ch)) = before {
                        let step = u64::from(l.abs_diff(luma).max(ch.abs_diff(chroma)));
                        assert!(step <= bound, "a0 {a0} q {q} N {n}: {step} > {bound}");
                    }
                    before = Some((luma, chroma));
                }
            }
        }
    }

    #[test]
    fn whole_ages_follow_the_design() {
        for age in 0..=AGE_CAP {
            let a0 = (age * AGE_ONE) as u8;
            let k = k_q(u32::from(a0), AGE_CAP_Q);
            // k = age + 1 below the cap, 15 at it.
            let whole_k = if age < AGE_CAP { age + 1 } else { 15 };
            assert_eq!(k, AGE_ONE * whole_k);
            let grown = (age + 1).min(AGE_CAP) * AGE_ONE;
            for q in [1u32, 37, 1400, 99_991, 1 << 30] {
                let unit = n_at_z1(k, q);
                let top = ((5.0 * unit) as u32).min(SUM_LIMIT);
                for step in 0..=2000u32 {
                    let n = (u64::from(top) * u64::from(step) / 2000) as u32;
                    let z128 = 128.0 * f64::from(n) / unit;
                    // At a step of ⌈128·z⌉ the f64 z decides nothing.
                    if (z128 - z128.round()).abs() < 1e-6 {
                        continue;
                    }
                    let want = if z128 < 256.0 {
                        grown
                    } else if z128 > 512.0 {
                        0
                    } else {
                        (grown * (512 - z128.ceil() as u32)) >> 8
                    };
                    assert_eq!(
                        u32::from(next_age(a0, k, &cell(n, q), AGE_CAP_Q)),
                        want,
                        "age {age} q {q} N {n} z {}",
                        z128 / 128.0
                    );
                }
            }
            // The weight is 1/(age + 1) and the level (x̂ + k·ŝ)/(k + 1),
            // bit for bit.
            assert_eq!(age_weight(a0).to_bits(), (1.0 / (age + 1) as f32).to_bits());
            let kw = whole_k as i32;
            for (x, s) in [
                (100, 0),
                (-7, 0),
                (1000, 37),
                (-5000, 4321),
                (262_143, -262_143),
            ] {
                assert_eq!(level_q(x, s, k), (x + kw * s) / (kw + 1), "x̂ {x} ŝ {s}");
            }
        }
    }

    #[test]
    fn k_is_continuous() {
        let k = |a| k_q(a, AGE_CAP_Q);
        assert_eq!((k(0), k(AGE_KNEE_Q), k(AGE_CAP_Q)), (32, 7 * 32, 15 * 32));
        for a in 0..AGE_CAP_Q {
            assert!(k(a + 1) - k(a) <= 8, "age {a}");
        }
        // Under a lower cap c (whole frames): a + 32 up to c − 1 frames,
        // then up to 2c + 1 frames at the cap, within 480 everywhere.
        for frames in 0..=AGE_CAP {
            let cap = frames * AGE_ONE;
            let top = 2 * cap + AGE_ONE;
            assert_eq!(k_q(cap, cap), top, "cap {frames}");
            if frames > 0 {
                assert_eq!(k_q(cap - AGE_ONE, cap), cap, "cap {frames}");
            }
            for a in 0..cap {
                assert!(k_q(a + 1, cap) - k_q(a, cap) <= frames + 1, "cap {frames}");
                assert!(k_q(a, cap) <= top);
            }
        }
    }

    #[test]
    fn the_blend_stretch_is_exact_at_zero_and_grows_the_weights_age() {
        for a in 0..=255u8 {
            assert_eq!(blend_weight(a, 0).to_bits(), age_weight(a).to_bits());
        }
        // Strength 2: the full cap reads as 14 frames of age, 1/15.
        assert_eq!(blend_weight(224, 256), 1.0 / 15.0);
        assert_eq!(blend_weight(0, 256), 1.0);
        for a in 1..=224u8 {
            assert!(blend_weight(a, 128) < age_weight(a), "age {a}");
            assert!(blend_weight(a, 256) <= blend_weight(a, 128), "age {a}");
        }
    }

    /// The bench's full-size moving-edge local3x3 frame 10, cell
    /// (154, 93): the CPU's and the GPU's inputs differed by one unit of
    /// N₁, and the staircase rule gave them ages 0 and 1 frame (4 codes
    /// apart at one pixel). The ramp puts them one unit apart.
    #[test]
    fn the_f10_cell_moves_by_one_unit() {
        let mut zs = [
            ZTerm {
                n: 3541,
                q: 731_443,
            },
            ZTerm {
                n: 5417,
                q: 724_391,
            },
            ZTerm {
                n: 2487,
                q: 742_361,
            },
            ZTerm { n: 527, q: 740_317 },
        ];
        assert_eq!(next_age(0, k_q(0, AGE_CAP_Q), &zs, AGE_CAP_Q), 31);
        zs[1].n = 5416;
        assert_eq!(next_age(0, k_q(0, AGE_CAP_Q), &zs, AGE_CAP_Q), 32);
    }

    /// The Python model of the rule (`s6_age_model.py`, not in this repository), on the
    /// vectors it wrote into `temporal_model.txt`.
    #[test]
    fn the_rule_is_the_design_models() {
        let rows: Vec<Vec<u32>> = include_str!("temporal_model.txt")
            .lines()
            .filter(|l| !l.starts_with('#'))
            .map(|l| l.split(' ').map(|v| v.parse().unwrap()).collect())
            .collect();
        assert_eq!(rows.len(), 40);
        for row in rows {
            let a0 = row[0] as u8;
            let k = k_q(row[0], AGE_CAP_Q);
            let terms: Vec<ZTerm> = row[1..13]
                .chunks(2)
                .map(|t| ZTerm { n: t[0], q: t[1] })
                .collect();
            let zc: Vec<u32> = terms.iter().map(|t| t.zc(k)).collect();
            assert_eq!(zc, row[13..19], "{row:?}");
            let age = next_age(a0, k, &terms[..4], AGE_CAP_Q);
            let chroma = chroma_age(age, k, &terms[4..]);
            assert_eq!([u32::from(age), u32::from(chroma)], row[19..21], "{row:?}");
        }
    }

    /// Two states on the same stream, one with 0.3 % of its luma samples a
    /// unit (1/16 DN) off, as S5's rounding can leave the GPU's: the
    /// difference of their outputs stays bounded over 1200 frames, inside
    /// the ramp too (a 600 ↔ 950 DN edge at 0.3 px/frame, the bench's
    /// noise).
    #[test]
    fn a_lane_difference_stays_bounded() {
        const W: u32 = 64;
        const H: u32 = 32;
        const FRAMES: u32 = 1200;
        const PERIOD: u64 = 33_333_333;
        let noise = OutputNoise {
            sample: (1.45, 25.0),
            luma: (1.45, 25.0),
            c1: (0.4, 8.0),
            c2: (0.4, 8.0),
            luma_mean3: 1.0 / 9.0,
            chroma_mean3: 1.0 / 9.0,
            luma_corr3: 1.0,
            c1_corr3: 1.0,
            c2_corr3: 1.0,
        };
        let one = NonZeroUsize::MIN;
        for variant in [TemporalVariant::Doc, TemporalVariant::Local3x3] {
            let mut rng = 0x2545_f491_4f6c_dd1du64;
            let mut uniform = move || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 11) as f64 / (1u64 << 53) as f64
            };
            let mut lanes = [(); 2].map(|_| (TemporalState::new(W, H), TemporalOutput::new(W, H)));
            let (mut xa, mut xb) = (OpponentPlanes::new(W, H), OpponentPlanes::new(W, H));
            let mut quarter_dy = [0.0f32; 4];
            let mut max_dage = 0;
            for t in 0..FRAMES {
                let edge = 2.0 + 0.3 * f64::from(t % 200);
                let (ya, c1a, c2a) = xa.parts_mut();
                for (i, v) in ya.iter_mut().enumerate() {
                    let cover = (edge - (i as u32 % W) as f64).clamp(0.0, 1.0);
                    let level = 600.0 + 350.0 * cover;
                    let sd = (1.45 * level + 25.0).sqrt();
                    let g = (-2.0 * uniform().max(1e-12).ln()).sqrt()
                        * (std::f64::consts::TAU * uniform()).cos();
                    *v = (level + sd * g) as f32;
                }
                for v in c1a.iter_mut().chain(c2a.iter_mut()) {
                    *v = (8.0 * (uniform() - 0.5)) as f32;
                }
                xb.clone_from(&xa);
                for v in xb.parts_mut().0 {
                    let u = uniform();
                    if u < 0.003 {
                        *v += if u < 0.0015 { 0.0625 } else { -0.0625 };
                    }
                }
                let frame = FrameParams {
                    timestamp_ns: 1_000_000_000 + u64::from(t) * PERIOD,
                    ..FrameParams::default()
                };
                for ((state, out), x) in lanes.iter_mut().zip([&xa, &xb]) {
                    let tf = state.plan_frame(&frame, true, variant, false, PERIOD);
                    state.run(x, &tf, &noise, &frame, one, out).unwrap();
                }
                let [(_, a), (_, b)] = &lanes;
                let dy = a
                    .planes
                    .y()
                    .iter()
                    .zip(b.planes.y())
                    .map(|(p, q)| (p - q).abs())
                    .fold(0.0, f32::max);
                let q = (t * 4 / FRAMES) as usize;
                quarter_dy[q] = quarter_dy[q].max(dy);
                let dage = a
                    .ages
                    .iter()
                    .zip(&b.ages)
                    .map(|(p, q)| p.abs_diff(*q))
                    .max();
                max_dage = max_dage.max(dage.unwrap_or(0));
            }
            let worst = quarter_dy.iter().copied().fold(0.0, f32::max);
            eprintln!("{variant:?}: max |Δy| per quarter {quarter_dy:?} DN, max |Δage| {max_dage}");
            assert!(
                quarter_dy[3] <= 2.0 * quarter_dy[0] + 1.0,
                "{variant:?} grows"
            );
            assert!(worst <= 24.0, "{variant:?}: {worst} DN");
            assert!(max_dage <= 64, "{variant:?}: {max_dage}");
        }
    }

    /// [`trace_cell`] on a frame's inputs decides the ages S6 stored, every
    /// cell, both variants.
    #[test]
    fn the_trace_decides_the_stored_ages() {
        const W: u32 = 20;
        const H: u32 = 14;
        const PERIOD: u64 = 33_333_333;
        let noise = OutputNoise {
            sample: (1.45, 25.0),
            luma: (1.45, 25.0),
            c1: (0.4, 8.0),
            c2: (0.4, 8.0),
            luma_mean3: 1.0 / 9.0,
            chroma_mean3: 1.0 / 9.0,
            luma_corr3: 0.9,
            c1_corr3: 0.8,
            c2_corr3: 0.7,
        };
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut uniform = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            (rng >> 11) as f32 / (1u64 << 53) as f32
        };
        for variant in [TemporalVariant::Doc, TemporalVariant::Local3x3] {
            let mut state = TemporalState::new(W, H);
            let mut out = TemporalOutput::new(W, H);
            let mut x = OpponentPlanes::new(W, H);
            let mut traced = 0;
            for t in 0..6u64 {
                let (y, c1, c2) = x.parts_mut();
                for v in y.iter_mut() {
                    *v = ((600.0 + 60.0 * uniform() * uniform()) * 16.0).round() / 16.0;
                }
                for v in c1.iter_mut().chain(c2.iter_mut()) {
                    *v = ((uniform() - 0.5) * 40.0 * 16.0).round() / 16.0;
                }
                let frame = FrameParams {
                    timestamp_ns: 1_000_000_000 + t * PERIOD,
                    ..FrameParams::default()
                };
                let tf = state.plan_frame(&frame, true, variant, false, PERIOD);
                let before = state.clone();
                state
                    .run(&x, &tf, &noise, &frame, NonZeroUsize::MIN, &mut out)
                    .unwrap();
                if !(tf.update && tf.state_valid && tf.on) {
                    continue;
                }
                for cy in 0..(H / 2) as usize {
                    for cx in 0..(W / 2) as usize {
                        let trace = trace_cell(&x, before.front_copy(), &tf, &noise, (cx, cy));
                        assert_eq!(
                            trace.age,
                            out.ages[cy * (W / 2) as usize + cx],
                            "{variant:?} t {t}"
                        );
                        traced += usize::from(trace.age > 0);
                    }
                }
            }
            assert!(traced > 0, "{variant:?}: every age 0");
        }
    }

    #[test]
    fn the_variance_is_fixed_point_with_the_floor() {
        // g = 1/4, σ² = 2·L + 1 at L = 10 DN (160 in 1/16 DN): 21 DN²,
        // times g and 2¹².
        let noise = (2.0, 1.0);
        assert_eq!(
            variance_q(noise, 0.25, 160, PIXEL_LEVEL_SCALE, false),
            21_504
        );
        // Nine levels then divided by 9, a cell's four, four nine-sums.
        assert_eq!(
            variance_q(noise, 0.25, 9 * 160, PIXEL_LEVEL_SCALE, true),
            21_504
        );
        assert_eq!(
            variance_q(noise, 0.25, 4 * 160, CELL_LEVEL_SCALE, false),
            21_504
        );
        assert_eq!(
            variance_q(noise, 0.25, 36 * 160, CELL_LEVEL_SCALE, true),
            21_504
        );
        // A negative level counts as 0; the floor is 1/256 DN².
        assert_eq!(variance_q(noise, 0.25, -50, PIXEL_LEVEL_SCALE, false), 1024);
        assert_eq!(
            variance_q((0.0, 0.0), 0.25, 160, PIXEL_LEVEL_SCALE, false),
            4
        );
        assert_eq!(
            VARIANCE_FLOOR_Q,
            super::super::opponent::VARIANCE_FLOOR * VARIANCE_ONE
        );
    }

    #[test]
    fn samples_and_state_round_half_to_even() {
        assert_eq!(sample_q(1.0 / 32.0), 0);
        assert_eq!(sample_q(3.0 / 32.0), 2);
        assert_eq!(sample_q(-3.0 / 32.0), -2);
        assert_eq!(sample_q(1.0e9), 262_143);
        assert_eq!(state_q(1024 + 3, LUMA_ZERO, 0.5), 2);
        assert_eq!(state_q(1024 + 5, LUMA_ZERO, 0.5), 2);
        assert_eq!(state_q(32_768 - 160, CHROMA_ZERO, 1.0), -160);
        // Truncated toward 0, as WGSL's i32 division.
        assert_eq!(level_q(100, 0, AGE_ONE), 50);
        assert_eq!(level_q(-7, 0, AGE_ONE), -3);
    }

    #[test]
    fn local3x3_halves_the_ages_on_an_exposure_step() {
        let mut state = TemporalState::new(8, 8);
        state.clock = TemporalClock {
            valid: true,
            exposure: 1.0,
            timestamp_ns: 1_000_000_000,
        };
        let period = 35_000_000;
        // One period later: no gap.
        let plan = |exposure: f32, variant: TemporalVariant| {
            let frame = FrameParams {
                exposure,
                timestamp_ns: 1_000_000_000 + period,
                ..FrameParams::default()
            };
            state.plan_frame(&frame, true, variant, false, period)
        };
        let local = TemporalVariant::Local3x3;
        assert!(plan(2.0, local).halve_age);
        assert!(!plan(2.0, TemporalVariant::Doc).halve_age);
        assert!(!plan(1.2, local).halve_age);
        assert!(!plan(1.25, local).halve_age);
        assert!(plan(0.79, local).halve_age);
        assert!(!plan(0.81, local).halve_age);
        let tf = plan(2.0, local);
        assert_eq!((tf.exposure_ratio, tf.variant), (2.0, local));
        assert_ne!(tf.flags() & crate::params::temporal_flag::LOCAL3X3, 0);
    }
}
