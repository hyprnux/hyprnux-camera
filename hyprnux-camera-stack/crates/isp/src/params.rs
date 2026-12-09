//! The per-frame parameter block: 256 std430 words the host writes into a
//! parameter slot before each submit, and the one place the kernels read
//! their per-stream and per-frame numbers from.
//!
//! Every field has an explicit word offset ([`word`], defined in
//! [`crate::abi`], which also writes the WGSL's), so the two sides cannot
//! disagree. Integers are u32, signed values their two's complement, floats
//! their IEEE-754 bits.
//!
//! Versioning: word 1 holds `major << 16 | minor`. A *minor* bump only gives
//! meaning to words that were reserved (and written 0), so an older kernel
//! reading a newer block still finds every word it knows where it was. A
//! *major* bump moves, resizes or redefines a word, and a kernel refuses a
//! block whose major differs.
//!
//! Version 1.1 gives words 128..192 to S5-S8 ([`StageParams`]): the
//! demosaic's constants, the temporal flags and the frame's exposure ratio,
//! the output-domain noise model, S7's strengths, S8's per-channel gains,
//! code matrix and output planes. A block built without stages (the sensor
//! domain alone) leaves them 0. Words 192..256 stay reserved.
//!
//! Version 1.2 gives S6 its second motion test: bit 4 of the temporal word
//! ([`temporal_flag::LOCAL3X3`]) selects it, and words 157..160
//! ([`word::CORR3`]) carry its 4-cell correlation factors. A 1.1 kernel
//! reads both as reserved and runs the design's test.
//!
//! Version 1.3 gives S3's dynamic test a band of rows per frame: words
//! 37..39 ([`word::DPC_ROWS`]) hold the first and end row of
//! [`dpc_rows`]; the test runs on those rows only, the static map's
//! correction on every row.
//!
//! Version 1.4 gives the frame's controls ([`FrameControls`]) to S6-S8:
//! word 137 ([`word::AGE_CAP`], written 7 since 1.1 and read by no kernel)
//! becomes the frame's age cap, words 192..196 hold S6's blend stretch,
//! S8's vibrance, the tail's unsharp amount and the tone lookup's squeeze,
//! and S7's range factor ([`word::RANGE_K`]) carries the denoise strength.
//! The default controls write the 1.3 block (the version word aside), so
//! the output is the same bit for bit.

use serde::Serialize;

use crate::layout::{RawLayout, Rect};
use crate::output::OutputFormat;
use crate::plan::Plan;
use crate::ratio::{gcd, Ratio};
use crate::stream::{
    Colorimetry, OutputNoise, SpatialConfig, StreamTables, TemporalVariant, AGE_CAP, Z_HIGH, Z_LOW,
};
use crate::tables::{GainGrid, NoiseAtGain, HISTOGRAM_BINS, THRESHOLD_SHIFT};

/// `HIPF` read as a little-endian word.
pub const PARAM_MAGIC: u32 = u32::from_le_bytes(*b"HIPF");
pub const PARAM_VERSION_MAJOR: u32 = 1;
pub const PARAM_VERSION_MINOR: u32 = 4;
pub const PARAM_WORDS: usize = 256;
/// The 12.4 pedestal: 64 DN.
pub const PEDESTAL: u32 = 64 << 4;
/// The defect list's capacity.
pub const MAX_LIST_CAPACITY: u32 = 4096;
/// The histogram reads a 12.4 value shifted by this (1/16 DN to DN).
pub const HISTOGRAM_SHIFT: u32 = 4;
/// The first word of S5-S8.
pub const STAGE_RESERVED: usize = 128;
/// The first word still reserved after S5-S8 and the frame's controls.
pub const STAGE_END: usize = 196;
/// The dynamic defect test's bands: a frame tests one, so every row of the
/// rectangle is tested once in this many consecutive frames (1.07 s at
/// 30 fps). A detection is learned into the map ([`crate::tables::DefectMap::promote`])
/// and replaced on every frame after, so the sweep only delays the first
/// correction of a new defect.
pub const DPC_BANDS: u32 = 32;

/// The rows of `rect` frame `frame_index` runs the dynamic defect test on:
/// band `frame_index % DPC_BANDS` of the rectangle cut into [`DPC_BANDS`]
/// near-equal bands at even rows (a band of a very short rectangle may be
/// empty). The GPU (word [`word::DPC_ROWS`]) and the CPU reference take it
/// from here.
pub fn dpc_rows(rect: Rect, frame_index: u32) -> std::ops::Range<u32> {
    let band = frame_index % DPC_BANDS;
    let cut = |b: u32| {
        let at = rect.y + (u64::from(rect.height) * u64::from(b) / u64::from(DPC_BANDS)) as u32;
        if b == DPC_BANDS {
            rect.bottom()
        } else {
            (at & !1).max(rect.y)
        }
    };
    cut(band)..cut(band + 1)
}

/// The word offsets, the temporal and spatial words' bits and the flags
/// word: defined once in [`crate::abi`], with the WGSL's.
pub use crate::abi::{flag, spatial_flag, temporal_flag, word};

/// The sensor-domain switches of a stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SensorConfig {
    /// S4 on this stream (the primary stream only).
    pub stats: bool,
    pub dpc_static: bool,
    pub dpc_dynamic: bool,
    /// Detections kept per frame, at most 4096.
    pub list_capacity: u32,
    /// Corrupt samples per million above which a frame is flagged corrupt.
    pub corrupt_ppm: u32,
}

impl Default for SensorConfig {
    fn default() -> SensorConfig {
        SensorConfig {
            stats: true,
            dpc_static: true,
            dpc_dynamic: true,
            list_capacity: MAX_LIST_CAPACITY,
            corrupt_ppm: 1000,
        }
    }
}

/// What changes per frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FrameParams {
    pub frame_index: u32,
    pub timestamp_ns: u64,
    pub stats_slot: u32,
    pub temporal_reset: bool,
    /// No free statistics slot: the frame runs without S4.
    pub stats_skipped: bool,
    /// R, Gr, Gb, B.
    pub white_balance: [f32; 4],
    pub digital_gain: f32,
    /// E_t = lines × analogue × digital gain, from the control ledger.
    pub exposure: f32,
    /// The part of the AE's exposure the sensor could not apply, as a gain
    /// in S8.
    pub residual_gain: f32,
    /// Camera RGB to output RGB, 3 rows of 3 coefficients and an offset.
    pub ccm: [[f32; 4]; 3],
    /// The user's controls of S6-S8 for this frame.
    pub controls: FrameControls,
}

impl Default for FrameParams {
    fn default() -> FrameParams {
        FrameParams {
            frame_index: 0,
            timestamp_ns: 0,
            stats_slot: 0,
            temporal_reset: false,
            stats_skipped: false,
            white_balance: [1.0; 4],
            digital_gain: 1.0,
            exposure: 1.0,
            residual_gain: 1.0,
            ccm: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            controls: FrameControls::default(),
        }
    }
}

/// The user's per-frame controls of the full pipeline (version 1.4), each
/// a word of an existing step: [`FrameControls::default`] is today's
/// picture bit for bit, and a change reaches the next frame.
///
/// - `temporal` off: S6 passes the frame (every age 0, the age cap 0); the
///   state is still written, so S6 starts again from this frame when it
///   comes back on, and a corrupt frame still repeats the last good one.
/// - `temporal_strength` `s` (0.25..=2): up to 1 it caps the age at
///   `round(8·s) − 1` whole frames (2, 5 and 8 frames averaged at 0.25,
///   0.625 and 1); above 1 the cap stays 7 and the update weight reads the
///   age stretched by `s` (`32/(a + ⌊(a·e + 128)/256⌋ + 32)`,
///   `e = round(256·(s − 1))`), the motion test unchanged.
/// - `denoise` `d` (0..=2): S7's range factor times `d`; 0 leaves every
///   pixel as S6 gave it (S7's own branch below a quarter of a code).
/// - `sharpness` (0..=4): the tail's luma unsharp amount; 0 skips the step.
/// - `vibrance` `v` (−1..=2): after S8's CCM each channel moves from the
///   pixel's luma by `v·w`, `w` falling from 1 on a grey to 0 at full
///   saturation; 0 skips the step.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct FrameControls {
    pub temporal: bool,
    pub temporal_strength: f32,
    pub denoise: f32,
    pub sharpness: f32,
    pub vibrance: f32,
}

impl Default for FrameControls {
    fn default() -> FrameControls {
        FrameControls {
            temporal: true,
            temporal_strength: 1.0,
            denoise: 1.0,
            sharpness: 0.0,
            vibrance: 0.0,
        }
    }
}

impl FrameControls {
    /// Refuses a value outside its range.
    pub fn check(&self) -> Result<(), ParamError> {
        for (what, value, min, max) in [
            ("temporal strength", self.temporal_strength, 0.25, 2.0),
            ("denoise", self.denoise, 0.0, 2.0),
            ("sharpness", self.sharpness, 0.0, 4.0),
            ("vibrance", self.vibrance, -1.0, 2.0),
        ] {
            if !(value.is_finite() && (min..=max).contains(&value)) {
                return Err(ParamError::Control {
                    what,
                    value,
                    min,
                    max,
                });
            }
        }
        Ok(())
    }

    /// S6's age cap in whole frames: 0 with `temporal` off, else
    /// `round(8·min(s, 1)) − 1` (1 to [`AGE_CAP`]).
    pub fn age_cap(&self) -> u32 {
        if !self.temporal {
            return 0;
        }
        let s = self.temporal_strength.clamp(0.25, 1.0);
        ((8.0 * s).round() as u32).clamp(2, AGE_CAP + 1) - 1
    }

    /// S6's blend stretch in 1/256: `round(256·(s − 1))` above 1, else 0.
    pub fn age_stretch(&self) -> u32 {
        if !self.temporal {
            return 0;
        }
        ((self.temporal_strength.clamp(1.0, 2.0) - 1.0) * 256.0).round() as u32
    }
}

/// One frame's colour, the one definition both ISP paths read:
/// S8 scales it by `1 / white` ([`StageParams::channel_gain`]), the light
/// path folds it into its integer matrix (`hyprnux-camera-stack-floor`'s
/// `ColourWords::of_frame`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameColour {
    /// R, G, B: `(wb · digital) · residual` in f32; G's white balance is
    /// the mean of Gr's and Gb's.
    pub gains: [f32; 3],
    /// Camera RGB to output RGB (rows of 3 coefficients and an offset).
    pub ccm: [[f32; 4]; 3],
}

impl FrameColour {
    /// The colour of `frame`; refuses a gain that is not finite and
    /// positive, or a CCM coefficient that is not finite.
    pub fn of(frame: &FrameParams) -> Result<FrameColour, ParamError> {
        for (what, v) in [
            ("white balance R", frame.white_balance[0]),
            ("white balance Gr", frame.white_balance[1]),
            ("white balance Gb", frame.white_balance[2]),
            ("white balance B", frame.white_balance[3]),
            ("digital gain", frame.digital_gain),
            ("residual gain", frame.residual_gain),
        ] {
            positive(what, v)?;
        }
        if !frame.ccm.iter().flatten().all(|c| c.is_finite()) {
            return Err(ParamError::Ccm);
        }
        let wb = frame.white_balance;
        let gain = |w: f32| (w * frame.digital_gain) * frame.residual_gain;
        Ok(FrameColour {
            gains: [gain(wb[0]), gain((wb[1] + wb[2]) * 0.5), gain(wb[3])],
            ccm: frame.ccm,
        })
    }
}

/// The band one dispatch covers: tile rows `first..end` of `count` bands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct BandParams {
    pub index: u32,
    pub count: u32,
    pub first_row: u32,
    pub end_row: u32,
}

/// A block the kernels cannot take.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ParamError {
    #[error("list capacity {0} is outside 1..={MAX_LIST_CAPACITY}")]
    ListCapacity(u32),
    #[error("corrupt fraction {0} ppm is above 1 000 000")]
    CorruptPpm(u32),
    #[error("{what} = {value} is not a finite positive number")]
    Float { what: &'static str, value: f32 },
    #[error("a CCM coefficient is not finite")]
    Ccm,
    #[error(
        "band {index} of {count} (rows {first}..{end}) is outside the plan's {rows} tile rows"
    )]
    Band {
        index: u32,
        count: u32,
        first: u32,
        end: u32,
        rows: u32,
    },
    #[error("{0} does not fit a 32-bit word")]
    Range(&'static str),
    #[error("the exposure ratio {0} is not a finite positive number")]
    ExposureRatio(f32),
    #[error("{what} = {value} is not a finite number in {min}..={max}")]
    Control {
        what: &'static str,
        value: f32,
        min: f32,
        max: f32,
    },
}

/// S6's per-frame decision, made by the host from the state and the frame.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct TemporalFrame {
    pub on: bool,
    pub state_valid: bool,
    pub halve_age: bool,
    /// The state is written; false on a corrupt frame.
    pub update: bool,
    /// E_t over the state's exposure: the state times it is in this frame's
    /// units (an AE step is not motion). 1 without a valid state.
    pub exposure_ratio: f32,
    /// The period the gap rule used (the capture period times the L2 lane's
    /// publish interval).
    pub period_ns: u64,
    /// The stream's motion test.
    pub variant: TemporalVariant,
    /// The age cap in whole frames ([`FrameControls::age_cap`]; 0: every
    /// age 0, the output the frame).
    pub age_cap: u32,
    /// The update weight's age stretch, 1/256 ([`FrameControls::age_stretch`]).
    pub age_stretch: u32,
}

impl TemporalFrame {
    pub fn flags(&self) -> u32 {
        let mut f = 0;
        for (on, bit) in [
            (self.on, temporal_flag::ON),
            (self.state_valid, temporal_flag::STATE_VALID),
            (self.halve_age, temporal_flag::HALVE_AGE),
            (self.update, temporal_flag::UPDATE),
            (
                self.variant == TemporalVariant::Local3x3,
                temporal_flag::LOCAL3X3,
            ),
        ] {
            if on {
                f |= bit;
            }
        }
        f
    }
}

/// The S5-S8 numbers of one frame of one stream: the CPU reference reads
/// them from here, the kernels from words 128..192, so both use the same
/// f32 values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct StageParams {
    pub direction_eps: f32,
    pub balance_k: f32,
    pub guided_eps: f32,
    pub quad_blend: Option<(f32, f32)>,
    pub noise: OutputNoise,
    pub temporal: TemporalFrame,
    pub spatial: SpatialConfig,
    pub off_sigma: f32,
    /// R, G, B: `((wb · digital) · residual) · (1 / white)`; G's white
    /// balance is the mean of Gr's and Gb's.
    pub channel_gain: [f32; 3],
    pub highlight_k: f32,
    /// Camera RGB to output RGB (rows of 3 coefficients and an offset).
    pub ccm: [[f32; 4]; 3],
    pub format: OutputFormat,
    pub colorimetry: Colorimetry,
    pub code_max: f32,
    pub codes: [[f32; 4]; 3],
    /// (offset, stride) of up to three planes.
    pub planes: [(u32, u32); 3],
    pub output_size: u32,
    /// The frame's vibrance and unsharp amount ([`FrameControls`]).
    pub vibrance: f32,
    pub sharpness: f32,
    /// The tone lookup's squeeze (`StreamTables::tone_squeeze`).
    pub tone_squeeze: f32,
}

impl StageParams {
    /// The frame's stage parameters from the stream's tables; S7's range
    /// factor is the stream's times the frame's denoise strength.
    pub fn new(
        tables: &StreamTables,
        frame: &FrameParams,
        noise: OutputNoise,
        temporal: TemporalFrame,
    ) -> Result<StageParams, ParamError> {
        let colour = FrameColour::of(frame)?;
        if !(temporal.exposure_ratio.is_finite() && temporal.exposure_ratio > 0.0) {
            return Err(ParamError::ExposureRatio(temporal.exposure_ratio));
        }
        let controls = &frame.controls;
        controls.check()?;
        let c = &tables.config;
        let mut planes = [(0u32, 0u32); 3];
        for (slot, p) in planes.iter_mut().zip(tables.output.planes()) {
            *slot = (
                u32::try_from(p.offset).map_err(|_| ParamError::Range("plane offset"))?,
                p.stride,
            );
        }
        Ok(StageParams {
            direction_eps: c.demosaic.direction_eps,
            balance_k: c.demosaic.balance_k,
            guided_eps: c.demosaic.guided_eps,
            quad_blend: c.demosaic.quad_blend,
            noise,
            temporal,
            spatial: SpatialConfig {
                range_k: c.spatial.range_k * controls.denoise,
                ..c.spatial
            },
            off_sigma: tables.off_sigma,
            channel_gain: colour.gains.map(|g| g * tables.inv_white),
            highlight_k: c.highlight_k,
            ccm: colour.ccm,
            format: c.format,
            colorimetry: c.colorimetry,
            code_max: tables.code_max,
            codes: tables.codes,
            planes,
            output_size: u32::try_from(tables.output.size())
                .map_err(|_| ParamError::Range("output size"))?,
            vibrance: controls.vibrance,
            sharpness: controls.sharpness,
            tone_squeeze: tables.tone_squeeze,
        })
    }

    /// Words 128..196 of the block.
    fn write(&self, w: &mut [u32; PARAM_WORDS]) {
        let mut put = |at: usize, values: &[u32]| {
            w[at..at + values.len()].copy_from_slice(values);
        };
        let (lo, hi) = self.quad_blend.unwrap_or((0.0, 0.0));
        let n = &self.noise;
        put(
            word::DIRECTION_EPS,
            &[
                self.direction_eps.to_bits(),
                self.balance_k.to_bits(),
                self.guided_eps.to_bits(),
                lo.to_bits(),
                hi.to_bits(),
                n.sample.0.to_bits(),
                n.sample.1.to_bits(),
            ],
        );
        let t = &self.temporal;
        put(
            word::TEMPORAL,
            &[
                t.flags(),
                t.age_cap,
                Z_LOW.to_bits(),
                Z_HIGH.to_bits(),
                t.exposure_ratio.to_bits(),
                u32::try_from(t.period_ns / 1000).unwrap_or(u32::MAX),
            ],
        );
        put(
            word::MEAN3,
            &[n.luma_mean3.to_bits(), n.chroma_mean3.to_bits()],
        );
        put(
            word::CORR3,
            &[
                n.luma_corr3.to_bits(),
                n.c1_corr3.to_bits(),
                n.c2_corr3.to_bits(),
            ],
        );
        put(
            word::LUMA_NOISE,
            &[
                n.luma.0.to_bits(),
                n.luma.1.to_bits(),
                n.c1.0.to_bits(),
                n.c1.1.to_bits(),
                n.c2.0.to_bits(),
                n.c2.1.to_bits(),
            ],
        );
        let s = &self.spatial;
        let mut sf = 0;
        if s.luma {
            sf |= spatial_flag::LUMA;
        }
        if s.chroma {
            sf |= spatial_flag::CHROMA;
        }
        put(
            word::SPATIAL,
            &[
                sf,
                s.range_k.to_bits(),
                self.off_sigma.to_bits(),
                s.luma_sigma.to_bits(),
                s.chroma_sigma.to_bits(),
            ],
        );
        let g = self.channel_gain;
        let c = &self.colorimetry;
        put(
            word::CHANNEL_GAIN,
            &[
                g[0].to_bits(),
                g[1].to_bits(),
                g[2].to_bits(),
                self.highlight_k.to_bits(),
                self.format.code(),
                if self.format == OutputFormat::P010 {
                    10
                } else {
                    8
                },
                c.matrix.code(),
                c.range.code(),
                c.siting.code(),
                c.transfer.code(),
                self.code_max.to_bits(),
            ],
        );
        let codes: Vec<u32> = self.codes.iter().flatten().map(|v| v.to_bits()).collect();
        put(word::CODES, &codes);
        let planes: Vec<u32> = self.planes.iter().flat_map(|&(o, s)| [o, s]).collect();
        put(word::PLANES, &planes);
        put(word::OUTPUT_SIZE, &[self.output_size]);
        put(
            word::AGE_STRETCH,
            &[
                t.age_stretch,
                self.vibrance.to_bits(),
                self.sharpness.to_bits(),
                self.tone_squeeze.to_bits(),
            ],
        );
    }
}

/// A complete parameter block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParamBlock {
    words: [u32; PARAM_WORDS],
}

fn ratio_words(what: &'static str, v: Ratio) -> Result<(u32, u32), ParamError> {
    let num = u32::try_from(v.num()).map_err(|_| ParamError::Range(what))?;
    let den = u32::try_from(v.den()).map_err(|_| ParamError::Range(what))?;
    Ok((num, den))
}

fn positive(what: &'static str, value: f32) -> Result<u32, ParamError> {
    if !(value.is_finite() && value > 0.0) {
        return Err(ParamError::Float { what, value });
    }
    Ok(value.to_bits())
}

/// All inputs of a block.
#[derive(Debug, Clone, Copy)]
pub struct ParamInputs<'a> {
    pub layout: &'a RawLayout,
    pub plan: &'a Plan,
    pub grid: &'a GainGrid,
    pub noise: &'a NoiseAtGain,
    pub config: &'a SensorConfig,
    pub frame: &'a FrameParams,
    pub band: BandParams,
    /// S5-S8, or `None` for a sensor-domain block (words 128.. stay 0).
    pub stages: Option<&'a StageParams>,
}

impl ParamBlock {
    /// Validates every input and lays the block out.
    pub fn new(inputs: &ParamInputs<'_>) -> Result<ParamBlock, ParamError> {
        let ParamInputs {
            layout,
            plan,
            grid,
            noise,
            config,
            frame,
            band,
            stages,
        } = *inputs;
        if !(1..=MAX_LIST_CAPACITY).contains(&config.list_capacity) {
            return Err(ParamError::ListCapacity(config.list_capacity));
        }
        if config.corrupt_ppm > 1_000_000 {
            return Err(ParamError::CorruptPpm(config.corrupt_ppm));
        }
        let rows = plan.tiles.tiles_y;
        if band.count == 0
            || band.index >= band.count
            || band.first_row >= band.end_row
            || band.end_row > rows
        {
            return Err(ParamError::Band {
                index: band.index,
                count: band.count,
                first: band.first_row,
                end: band.end_row,
                rows,
            });
        }
        let mut w = [0u32; PARAM_WORDS];
        let mut put = |at: usize, values: &[u32]| {
            w[at..at + values.len()].copy_from_slice(values);
        };
        put(
            word::MAGIC,
            &[
                PARAM_MAGIC,
                (PARAM_VERSION_MAJOR << 16) | PARAM_VERSION_MINOR,
                PARAM_WORDS as u32,
            ],
        );
        put(word::FRAME_INDEX, &[frame.frame_index]);
        put(
            word::TIMESTAMP_LO,
            &[frame.timestamp_ns as u32, (frame.timestamp_ns >> 32) as u32],
        );
        let mut flags = 0;
        for (on, bit) in [
            // The kernels read only this bit: statistics this frame.
            (config.stats && !frame.stats_skipped, flag::STATS),
            (config.dpc_static, flag::DPC_STATIC),
            (config.dpc_dynamic, flag::DPC_DYNAMIC),
            (plan.window.phase_sums, flag::PHASE_SUMS),
            (frame.temporal_reset, flag::TEMPORAL_RESET),
            (frame.stats_skipped, flag::STATS_SKIPPED),
        ] {
            if on {
                flags |= bit;
            }
        }
        put(word::FLAGS, &[flags, frame.stats_slot]);
        let a = layout.active();
        let cell = layout
            .quad()
            .map_or(u32::MAX, |q| q.cell_phase.0 | (q.cell_phase.1 << 8));
        put(
            word::WIDTH,
            &[
                layout.width(),
                layout.height(),
                layout.stride(),
                layout.packing().code(),
                layout.bit_depth(),
                layout.cfa().code(),
                cell,
                u32::from(layout.invalid_mask()),
                layout.sample_shift(),
                u32::from(layout.white()),
                u32::from(layout.clip_threshold()),
                a.x,
                a.y,
                a.width,
                a.height,
            ],
        );
        put(word::BLACK, &layout.black().map(u32::from));
        put(
            word::PEDESTAL,
            &[PEDESTAL, grid.id(), grid.nodes_x(), grid.nodes_y()],
        );
        put(
            word::DPC_DISTANCE,
            &[
                plan.tiles.dpc_halo,
                config.list_capacity,
                THRESHOLD_SHIFT,
                HISTOGRAM_SHIFT,
                config.corrupt_ppm,
            ],
        );
        let dpc = dpc_rows(plan.sensor_rect, frame.frame_index);
        put(word::DPC_ROWS, &[dpc.start, dpc.end]);
        let (step_num, step_den) = ratio_words("step", plan.step)?;
        let (sx, sy) = plan.sampling_origin;
        let common = Ratio::new(sx.den() * sy.den() / gcd(sx.den(), sy.den()), 1)
            .ok_or(ParamError::Range("sampling"))?;
        let (sx_num, _) = ratio_words("sampling x", sx * common)?;
        let (sy_num, _) = ratio_words("sampling y", sy * common)?;
        let (den, _) = ratio_words("sampling denominator", common)?;
        let r = plan.sensor_rect;
        let win = plan.window.rect;
        put(
            word::OUTPUT_WIDTH,
            &[
                plan.output.0,
                plan.output.1,
                plan.entry.code(),
                plan.mode.code(),
                plan.variant.map_or(0, |v| v.number()),
                step_num,
                step_den,
                plan.read_origin.0,
                plan.read_origin.1,
                sx_num,
                sy_num,
                den,
                r.x,
                r.y,
                r.width,
                r.height,
                win.x,
                win.y,
                win.width,
                win.height,
                plan.window.zones_x,
                plan.window.zones_y,
                plan.window.row_pairs(),
                HISTOGRAM_BINS,
                plan.alignment,
            ],
        );
        let t = &plan.tiles;
        put(
            word::TILE_WIDTH,
            &[
                t.tile_width,
                t.tile_height,
                t.tiles_x,
                t.tiles_y,
                t.raw_span_x,
                t.raw_span_y,
                band.index,
                band.count,
                band.first_row,
                band.end_row,
            ],
        );
        let mut floats = [0u32; 7];
        for (slot, (what, v)) in floats.iter_mut().zip([
            ("white balance R", frame.white_balance[0]),
            ("white balance Gr", frame.white_balance[1]),
            ("white balance Gb", frame.white_balance[2]),
            ("white balance B", frame.white_balance[3]),
            ("digital gain", frame.digital_gain),
            ("exposure", frame.exposure),
            ("inverse exposure", 1.0 / frame.exposure),
        ]) {
            *slot = positive(what, v)?;
        }
        put(word::WHITE_BALANCE, &floats);
        let f = noise.factors;
        put(
            word::NOISE_A,
            &[
                positive("noise a", noise.a)?,
                noise.b.to_bits(),
                positive("block factor G k2", f.green_k2)?,
                positive("block factor RB k2", f.rb_k2)?,
                positive("block factor G k16", f.green_k16)?,
                positive("block factor RB k16", f.rb_k16)?,
            ],
        );
        if !frame.ccm.iter().flatten().all(|c| c.is_finite()) {
            return Err(ParamError::Ccm);
        }
        let ccm: Vec<u32> = frame.ccm.iter().flatten().map(|c| c.to_bits()).collect();
        put(word::CCM, &ccm);
        if let Some(stages) = stages {
            stages.write(&mut w);
        }
        Ok(ParamBlock { words: w })
    }

    /// The block as the kernels read it.
    pub fn to_words(&self) -> [u32; PARAM_WORDS] {
        self.words
    }

    pub fn word(&self, at: usize) -> u32 {
        self.words.get(at).copied().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout::{ov08x40, Packing};
    use crate::plan::{plan, PlanRequest};
    use crate::tables::NoiseModel;

    fn block(w: u32, h: u32, frame: FrameParams) -> Result<ParamBlock, ParamError> {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let p = plan(&layout, &PlanRequest::new(w, h)).unwrap();
        let grid = GainGrid::identity(9, 3856, 2176).unwrap();
        let noise = NoiseModel::ov08x40();
        let rows = p.tiles.tiles_y;
        ParamBlock::new(&ParamInputs {
            layout: &layout,
            plan: &p,
            grid: &grid,
            noise: noise.at(38.75),
            config: &SensorConfig::default(),
            frame: &frame,
            band: BandParams {
                index: 0,
                count: 1,
                first_row: 0,
                end_row: rows,
            },
            stages: None,
        })
    }

    #[test]
    fn words_sit_at_their_offsets() {
        let frame = FrameParams {
            frame_index: 7,
            timestamp_ns: 0x2_0000_0001,
            exposure: 4.0,
            ..FrameParams::default()
        };
        let b = block(3840, 2160, frame).unwrap();
        let w = b.to_words();
        assert_eq!(w[word::MAGIC].to_le_bytes(), *b"HIPF");
        assert_eq!(w[word::VERSION], (1 << 16) | 4);
        assert_eq!(w[word::SIZE], 256);
        assert_eq!(
            (
                w[word::FRAME_INDEX],
                w[word::TIMESTAMP_LO],
                w[word::TIMESTAMP_HI]
            ),
            (7, 1, 2)
        );
        assert_eq!(
            w[word::FLAGS],
            flag::STATS | flag::DPC_STATIC | flag::DPC_DYNAMIC
        );
        assert_eq!(
            (w[word::WIDTH], w[word::STRIDE], w[word::PACKING]),
            (3856, 4864, 1)
        );
        assert_eq!(w[word::CELL_PHASE], 0);
        assert_eq!(w[word::SAMPLE_SHIFT], 4);
        assert_eq!(w[word::CLIP_THRESHOLD], 1019);
        assert_eq!(&w[word::ACTIVE..word::ACTIVE + 4], &[2, 0, 3852, 2176]);
        assert_eq!(&w[word::BLACK..word::BLACK + 4], &[64; 4]);
        assert_eq!((w[word::PEDESTAL], w[word::GAIN_GRID_ID]), (1024, 9));
        assert_eq!((w[word::STEP_NUM], w[word::STEP_DEN]), (321, 320));
        // Sampling origin (2, 37/8) over the common denominator 8.
        assert_eq!(&w[word::SAMPLING_NUM..=word::SAMPLING_DEN], &[16, 37, 8]);
        assert_eq!(&w[word::WINDOW..word::WINDOW + 4], &[2, 6, 3852, 2164]);
        assert_eq!(w[word::ROW_PAIRS], 1082);
        assert_eq!(f32::from_bits(w[word::INV_EXPOSURE]), 0.25);
        assert_eq!(f32::from_bits(w[word::NOISE_A]), 2.9302);
        assert_eq!(f32::from_bits(w[word::CCM + 5]), 1.0);
        assert!(w[STAGE_RESERVED..].iter().all(|&x| x == 0));
    }

    #[test]
    fn stage_words_sit_at_their_offsets() {
        use crate::stream::{StreamConfig, YcbcrRange};
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let p = plan(&layout, &PlanRequest::new(1920, 1080)).unwrap();
        let tables = StreamTables::new(&layout, &p, StreamConfig::default()).unwrap();
        let grid = GainGrid::identity(9, 3856, 2176).unwrap();
        let model = NoiseModel::ov08x40();
        let noise = OutputNoise::new(model.at(38.75), 1.0, &tables.factors);
        let temporal = TemporalFrame {
            on: true,
            state_valid: true,
            halve_age: false,
            update: true,
            exposure_ratio: 2.0,
            period_ns: 35_000_000,
            variant: TemporalVariant::Local3x3,
            age_cap: AGE_CAP,
            age_stretch: 0,
        };
        let frame = FrameParams {
            white_balance: [2.0, 1.0, 1.0, 1.5],
            ..FrameParams::default()
        };
        assert_eq!(
            (frame.controls.age_cap(), frame.controls.age_stretch()),
            (AGE_CAP, 0)
        );
        let stages = StageParams::new(&tables, &frame, noise, temporal).unwrap();
        let rows = p.tiles.tiles_y;
        let w = ParamBlock::new(&ParamInputs {
            layout: &layout,
            plan: &p,
            grid: &grid,
            noise: model.at(38.75),
            config: &SensorConfig::default(),
            frame: &frame,
            band: BandParams {
                index: 0,
                count: 1,
                first_row: 0,
                end_row: rows,
            },
            stages: Some(&stages),
        })
        .unwrap()
        .to_words();
        let f = |i: usize| f32::from_bits(w[i]);
        assert_eq!(
            (
                f(word::DIRECTION_EPS),
                f(word::BALANCE_K),
                f(word::GUIDED_EPS)
            ),
            (1.0, 3.0, 1.0)
        );
        assert_eq!(
            (f(word::QUAD_BLEND), f(word::QUAD_BLEND + 1)),
            (55.0, 120.0)
        );
        assert_eq!(f(word::SAMPLE_NOISE), 2.9302);
        assert_eq!(
            w[word::TEMPORAL],
            temporal_flag::ON
                | temporal_flag::STATE_VALID
                | temporal_flag::UPDATE
                | temporal_flag::LOCAL3X3
        );
        assert_eq!(w[word::AGE_CAP], 7);
        assert_eq!((f(word::Z_LOW), f(word::Z_HIGH)), (2.0, 4.0));
        assert_eq!(f(word::EXPOSURE_RATIO), 2.0);
        assert_eq!(w[word::PERIOD_US], 35_000);
        assert_eq!(f(word::LUMA_NOISE), noise.luma.0);
        assert_eq!(
            (f(word::MEAN3), f(word::MEAN3 + 1)),
            (noise.luma_mean3, noise.chroma_mean3)
        );
        assert_eq!(f(word::C2_NOISE + 1), noise.c2.1);
        assert_eq!(
            (f(word::CORR3), f(word::CORR3 + 1), f(word::CORR3 + 2)),
            (noise.luma_corr3, noise.c1_corr3, noise.c2_corr3)
        );
        assert_eq!(w[word::SPATIAL], spatial_flag::LUMA | spatial_flag::CHROMA);
        assert_eq!(
            (f(word::RANGE_K), f(word::OFF_SIGMA)),
            (2.0, tables.off_sigma)
        );
        assert_eq!(f(word::CHANNEL_GAIN), 2.0 * tables.inv_white);
        assert_eq!(f(word::CHANNEL_GAIN + 2), 1.5 * tables.inv_white);
        assert_eq!(f(word::HIGHLIGHT_K), 2.0);
        assert_eq!(
            &w[word::OUTPUT_FORMAT..=word::TRANSFER],
            &[0, 8, 1, YcbcrRange::Limited.code(), 0, 1]
        );
        assert_eq!(f(word::CODE_MAX), 255.0);
        let codes: Vec<f32> = w[word::CODES..word::CODES + 12]
            .iter()
            .map(|&x| f32::from_bits(x))
            .collect();
        assert_eq!(codes, tables.codes.concat());
        let planes = tables.output.planes();
        assert_eq!(
            &w[word::PLANES..word::PLANES + 6],
            &[
                0,
                planes[0].stride,
                planes[1].offset as u32,
                planes[1].stride,
                0,
                0
            ]
        );
        assert_eq!(u64::from(w[word::OUTPUT_SIZE]), tables.output.size());
        // The default controls leave the 1.3 block: 7, and 0 from 192 on.
        assert!(w[word::AGE_STRETCH..].iter().all(|&x| x == 0));
        assert_eq!(STAGE_END, word::TONE_SQUEEZE + 1);
    }

    #[test]
    fn the_controls_land_in_their_words() {
        use crate::stream::StreamConfig;
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let p = plan(&layout, &PlanRequest::new(1920, 1080)).unwrap();
        let mut tables = StreamTables::new(&layout, &p, StreamConfig::default()).unwrap();
        tables.tone_squeeze = 0.5;
        let noise = OutputNoise::new(NoiseModel::ov08x40().at(38.75), 1.0, &tables.factors);
        let controls = |c: FrameControls| FrameParams {
            controls: c,
            ..FrameParams::default()
        };
        let neutral = FrameControls::default();
        // The strength's cap and stretch: 2, 5 and 8 frames averaged at
        // 0.25, 0.625 and 1; the stretch above 1; off caps at 0.
        for (s, cap, stretch) in [
            (0.25, 1, 0),
            (0.5, 3, 0),
            (0.625, 4, 0),
            (1.0, 7, 0),
            (1.5, 7, 128),
            (2.0, 7, 256),
        ] {
            let c = FrameControls {
                temporal_strength: s,
                ..neutral
            };
            assert_eq!((c.age_cap(), c.age_stretch()), (cap, stretch), "{s}");
            let off = FrameControls {
                temporal: false,
                ..c
            };
            assert_eq!((off.age_cap(), off.age_stretch()), (0, 0), "{s}");
        }
        let frame = controls(FrameControls {
            denoise: 0.5,
            sharpness: 1.5,
            vibrance: -0.25,
            temporal_strength: 2.0,
            ..neutral
        });
        let state = crate::cpu::TemporalClock::default();
        let tf = state.plan_frame(&frame, true, TemporalVariant::Doc, false, 35_000_000);
        assert_eq!((tf.age_cap, tf.age_stretch), (7, 256));
        let stages = StageParams::new(&tables, &frame, noise, tf).unwrap();
        let mut w = [0u32; PARAM_WORDS];
        stages.write(&mut w);
        let f = |i: usize| f32::from_bits(w[i]);
        assert_eq!((w[word::AGE_CAP], w[word::AGE_STRETCH]), (7, 256));
        assert_eq!(f(word::RANGE_K), 1.0);
        assert_eq!(
            (f(word::VIBRANCE), f(word::SHARPNESS), f(word::TONE_SQUEEZE)),
            (-0.25, 1.5, 0.5)
        );
        for bad in [
            FrameControls {
                denoise: 2.5,
                ..neutral
            },
            FrameControls {
                temporal_strength: 0.0,
                ..neutral
            },
            FrameControls {
                vibrance: f32::NAN,
                ..neutral
            },
            FrameControls {
                sharpness: -1.0,
                ..neutral
            },
        ] {
            assert!(matches!(
                StageParams::new(&tables, &controls(bad), noise, tf),
                Err(ParamError::Control { .. })
            ));
        }
    }

    #[test]
    fn bad_inputs_are_refused() {
        let bad_exposure = FrameParams {
            exposure: 0.0,
            ..FrameParams::default()
        };
        assert!(matches!(
            block(1920, 1080, bad_exposure),
            Err(ParamError::Float { .. })
        ));
        let bad_ccm = FrameParams {
            ccm: [[f32::NAN; 4]; 3],
            ..FrameParams::default()
        };
        assert!(matches!(block(1920, 1080, bad_ccm), Err(ParamError::Ccm)));
        assert!(block(1920, 1080, FrameParams::default()).is_ok());
    }

    /// Any `DPC_BANDS` consecutive frames test every row of the plan's
    /// sensor rectangle once, at the three bench sizes and on odd rectangles.
    #[test]
    fn dpc_bands_cover_every_row_in_a_sweep() {
        let layout = ov08x40(Packing::Csi2Raw10, 4864).unwrap();
        let mut rects: Vec<Rect> = [(1280, 720), (1920, 1080), (3852, 2176)]
            .iter()
            .map(|&(w, h)| plan(&layout, &PlanRequest::new(w, h)).unwrap().sensor_rect)
            .collect();
        rects.push(Rect {
            x: 0,
            y: 3,
            width: 8,
            height: 21,
        });
        rects.push(Rect {
            x: 0,
            y: 0,
            width: 4,
            height: 6,
        });
        for rect in rects {
            for first in [0, 5, u32::MAX - 3] {
                let mut tested = vec![0u32; rect.height as usize];
                for f in 0..DPC_BANDS {
                    let rows = dpc_rows(rect, first.wrapping_add(f));
                    assert!(
                        rows.start >= rect.y && rows.end <= rect.bottom(),
                        "{rect:?}"
                    );
                    for y in rows {
                        tested[(y - rect.y) as usize] += 1;
                    }
                }
                assert!(
                    tested.iter().all(|&n| n == 1),
                    "{rect:?} from frame {first}"
                );
            }
        }
        let b = block(
            1920,
            1080,
            FrameParams {
                frame_index: 11,
                ..FrameParams::default()
            },
        )
        .unwrap();
        let rect = plan(&layout, &PlanRequest::new(1920, 1080))
            .unwrap()
            .sensor_rect;
        let rows = dpc_rows(rect, 11);
        assert_eq!(
            &b.to_words()[word::DPC_ROWS..word::DPC_ROWS + 2],
            &[rows.start, rows.end]
        );
    }
}
