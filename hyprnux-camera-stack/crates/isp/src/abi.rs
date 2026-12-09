//! The interface between the ISP's host code and its kernels, defined once:
//! the parameter block's words and flags, the sensor and output tables'
//! headers, the statistics slot's words and counters, the plane flags, the
//! output format and siting codes, the band copies, the kernels' sizes and
//! the output tile's workgroup memory map (`fmem`).
//!
//! `build.rs` includes this file and writes every entry of
//! [`wgsl_constants`] into each kernel as a WGSL `const` ahead of its
//! source, so no WGSL file declares one of these values (a test of the
//! crate checks it): an offset is written here and nowhere else. The words
//! and bits a stream fixes (its output format and siting, the temporal and
//! spatial switches, the defect correction and phase-sum flags, the static
//! map's presence, the mono, green-diagonal and quad bits) stay in the
//! blocks as the host's record but are not given to the WGSL: a kernel
//! takes them from its specialization (`crate::spec`), so none can branch
//! on them at run time. The crate
//! re-exports the modules where their users look for them
//! (`crate::params::word`, `crate::sensor_pass::table`, ...).
//!
//! This file has no dependency, so the build script can include it.

/// The parameter block's word offsets.
pub mod word {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 1;
    pub const SIZE: usize = 2;
    pub const FRAME_INDEX: usize = 3;
    pub const TIMESTAMP_LO: usize = 4;
    pub const TIMESTAMP_HI: usize = 5;
    pub const FLAGS: usize = 6;
    pub const STATS_SLOT: usize = 7;
    // Input layout.
    pub const WIDTH: usize = 8;
    pub const HEIGHT: usize = 9;
    pub const STRIDE: usize = 10;
    pub const PACKING: usize = 11;
    pub const BIT_DEPTH: usize = 12;
    pub const CFA: usize = 13;
    /// Cell phase x in bits 0..8, y in bits 8..16; 0xFFFF_FFFF with no quad.
    pub const CELL_PHASE: usize = 14;
    pub const INVALID_MASK: usize = 15;
    pub const SAMPLE_SHIFT: usize = 16;
    pub const WHITE: usize = 17;
    pub const CLIP_THRESHOLD: usize = 18;
    pub const ACTIVE: usize = 19; // x, y, w, h
    pub const BLACK: usize = 24; // 4 CFA positions
    pub const PEDESTAL: usize = 28;
    pub const GAIN_GRID_ID: usize = 29;
    pub const GAIN_GRID_NX: usize = 30;
    pub const GAIN_GRID_NY: usize = 31;
    // Defects and statistics.
    pub const DPC_DISTANCE: usize = 32;
    pub const LIST_CAPACITY: usize = 33;
    pub const THRESHOLD_SHIFT: usize = 34;
    pub const HISTOGRAM_SHIFT: usize = 35;
    pub const CORRUPT_PPM: usize = 36;
    /// The rows of the frame's dynamic defect test, first and end
    /// (`crate::params::dpc_rows`).
    pub const DPC_ROWS: usize = 37;
    // Geometry.
    pub const OUTPUT_WIDTH: usize = 40;
    pub const OUTPUT_HEIGHT: usize = 41;
    pub const ENTRY: usize = 42;
    pub const MODE: usize = 43;
    pub const VARIANT: usize = 44;
    pub const STEP_NUM: usize = 45;
    pub const STEP_DEN: usize = 46;
    pub const READ_ORIGIN: usize = 47; // x, y
    pub const SAMPLING_NUM: usize = 49; // x, y over SAMPLING_DEN
    pub const SAMPLING_DEN: usize = 51;
    pub const SENSOR_RECT: usize = 52; // x, y, w, h
    pub const WINDOW: usize = 56; // x, y, w, h
    pub const ZONES_X: usize = 60;
    pub const ZONES_Y: usize = 61;
    pub const ROW_PAIRS: usize = 62;
    pub const BINS: usize = 63;
    pub const ALIGNMENT: usize = 64;
    // Tiles and bands.
    pub const TILE_WIDTH: usize = 66;
    pub const TILE_HEIGHT: usize = 67;
    pub const TILES_X: usize = 68;
    pub const TILES_Y: usize = 69;
    pub const RAW_SPAN_X: usize = 70;
    pub const RAW_SPAN_Y: usize = 71;
    pub const BAND_INDEX: usize = 72;
    pub const BAND_COUNT: usize = 73;
    pub const BAND_FIRST_ROW: usize = 74;
    pub const BAND_END_ROW: usize = 75;
    // Colour and exposure (f32).
    pub const WHITE_BALANCE: usize = 80; // R, Gr, Gb, B
    pub const DIGITAL_GAIN: usize = 84;
    pub const EXPOSURE: usize = 85;
    pub const INV_EXPOSURE: usize = 86;
    pub const NOISE_A: usize = 87;
    pub const NOISE_B: usize = 88;
    pub const BLOCK_FACTORS: usize = 89; // G k2, RB k2, G k16, RB k16
    pub const CCM: usize = 96; // 3 rows of 4
                               // S5: the full-size demosaic (f32).
    pub const DIRECTION_EPS: usize = 128;
    pub const BALANCE_K: usize = 129;
    pub const GUIDED_EPS: usize = 130;
    /// Low, high (signal DN); both 0 with the blend off.
    pub const QUAD_BLEND: usize = 131;
    /// One S2 sample's noise: a, b (σ² = a·v + b).
    pub const SAMPLE_NOISE: usize = 133;
    // S6.
    /// [`super::temporal_flag`] bits.
    pub const TEMPORAL: usize = 136;
    /// The frame's age cap in whole frames: [`super::age::AGE_CAP`], less
    /// under a temporal strength below 1, 0 with `temporal` off (version
    /// 1.4; a 1.3 block always held 7, which its kernels did not read).
    pub const AGE_CAP: usize = 137;
    pub const Z_LOW: usize = 138;
    pub const Z_HIGH: usize = 139;
    /// E_t over the state's exposure (f32).
    pub const EXPOSURE_RATIO: usize = 140;
    /// The period the gap rule used, µs.
    pub const PERIOD_US: usize = 141;
    /// The 3x3-mean variance ratios of luma and chroma (f32).
    pub const MEAN3: usize = 142;
    /// a, b of each output-domain quantity (f32).
    pub const LUMA_NOISE: usize = 144;
    pub const C1_NOISE: usize = 146;
    pub const C2_NOISE: usize = 148;
    // S7.
    /// [`super::spatial_flag`] bits.
    pub const SPATIAL: usize = 152;
    pub const RANGE_K: usize = 153;
    pub const OFF_SIGMA: usize = 154;
    pub const LUMA_SIGMA: usize = 155;
    pub const CHROMA_SIGMA: usize = 156;
    /// S6's local3x3 correlation factors of luma, C1 and C2 (f32; version
    /// 1.2).
    pub const CORR3: usize = 157;
    // S8.
    /// R, G, B: white balance × digital × residual gain / white (f32).
    pub const CHANNEL_GAIN: usize = 160;
    pub const HIGHLIGHT_K: usize = 163;
    pub const OUTPUT_FORMAT: usize = 164;
    pub const OUTPUT_BITS: usize = 165;
    pub const MATRIX: usize = 166;
    pub const RANGE: usize = 167;
    pub const SITING: usize = 168;
    pub const TRANSFER: usize = 169;
    pub const CODE_MAX: usize = 170;
    /// 3 rows of `[kR, kG, kB, offset]` (f32).
    pub const CODES: usize = 172;
    /// 3 × (offset, stride) in bytes; unused planes 0.
    pub const PLANES: usize = 184;
    pub const OUTPUT_SIZE: usize = 190;
    // The frame's controls (version 1.4; each 0 leaves its step as 1.3
    // ran it).
    /// S6's blend stretch `e` (u32, 1/256): the update weight reads the
    /// age `a + ⌊(a·e + 128)/256⌋`.
    pub const AGE_STRETCH: usize = 192;
    /// S8's vibrance after the CCM (f32).
    pub const VIBRANCE: usize = 193;
    /// The tail's luma unsharp amount (f32).
    pub const SHARPNESS: usize = 194;
    /// The tone lookup's squeeze `q` (f32): the table covers linear
    /// `0..=1/(1 − q)`.
    pub const TONE_SQUEEZE: usize = 195;
}

/// The temporal word.
pub mod temporal_flag {
    /// S6 filters (off: every pixel takes age 0).
    pub const ON: u32 = 1;
    /// The state holds a frame of this stream.
    pub const STATE_VALID: u32 = 1 << 1;
    /// The timestamp gap exceeded 1.5 periods, or (local3x3) the exposure
    /// stepped beyond `crate::stream::EXPOSURE_STEP`: ages are halved
    /// first.
    pub const HALVE_AGE: u32 = 1 << 2;
    /// The state is written (clear on a corrupt frame, which is repeated
    /// from the state instead).
    pub const UPDATE: u32 = 1 << 3;
    /// S6 runs the local3x3 test (version 1.2; clear: the design's).
    pub const LOCAL3X3: u32 = 1 << 4;
}

/// S6's ages and motion-test band, as `crate::cpu::temporal` and S6's
/// kernel compute them: ages in units of 1/32 frame in the state's u8, and
/// each `z` as `Zc = ⌈128·z⌉` clamped to the band. The integer tests of the
/// rule hard-code the band's ends (`4·M ≤ P` at z = 2, `M > P` at z = 4)
/// and its width (`>> 8`); the assertion pins them.
pub mod age {
    /// The cap in whole frames: at most 8 frames are averaged.
    pub const AGE_CAP: u32 = 7;
    /// One frame of age.
    pub const AGE_ONE: u32 = 32;
    pub const AGE_CAP_Q: u32 = AGE_CAP * AGE_ONE;
    /// Where `k` leaves `age + 1` for its last step (7 → 15 over the last
    /// frame of age).
    pub const AGE_KNEE_Q: u32 = (AGE_CAP - 1) * AGE_ONE;
    /// `Zc = ⌈Z_SCALE·z⌉`.
    pub const Z_SCALE: u32 = 128;
    /// The band of `z`, 2 to 4, times [`Z_SCALE`]: below it the age grows,
    /// above it the age is 0, in between it falls linearly.
    pub const ZC_LOW: u32 = 2 * Z_SCALE;
    pub const ZC_HIGH: u32 = 4 * Z_SCALE;
    /// The bits of `P` the search for `Zc` keeps in u32 before its two
    /// 64-bit checks: `(ZC_HIGH − 1)²·(2¹⁴ − 1) < 2³²`.
    pub const ZC_HINT_BITS: u32 = 14;

    const _: () = assert!(ZC_HIGH - ZC_LOW == 256 && ZC_HIGH == 2 * ZC_LOW && AGE_CAP_Q <= 255);
    const _: () =
        assert!(((ZC_HIGH - 1) as u64).pow(2) * ((1u64 << ZC_HINT_BITS) - 1) < 1u64 << 32);
}

/// The spatial word.
pub mod spatial_flag {
    pub const LUMA: u32 = 1;
    pub const CHROMA: u32 = 1 << 1;
}

/// The flags word.
pub mod flag {
    /// This frame has statistics: the stream computes them and the frame
    /// did not skip them (the kernels read this bit only).
    pub const STATS: u32 = 1;
    pub const DPC_STATIC: u32 = 1 << 1;
    pub const DPC_DYNAMIC: u32 = 1 << 2;
    pub const PHASE_SUMS: u32 = 1 << 3;
    pub const TEMPORAL_RESET: u32 = 1 << 4;
    pub const STATS_SKIPPED: u32 = 1 << 5;
}

/// The sensor tables' layout: header words holding each table's first word,
/// and the tile entries' shape.
pub mod sensor_table {
    pub const THRESHOLDS: usize = 0;
    pub const BINS: usize = 1;
    pub const GRID: usize = 2;
    pub const COLUMNS: usize = 3;
    pub const ROWS: usize = 4;
    pub const TILES_X: usize = 5;
    pub const TILES_Y: usize = 6;
    /// 1 when a static map is bound.
    pub const STATIC_MAP: usize = 7;
    /// The statistics channel of each CFA position in 2 bits, and the two
    /// bits below.
    pub const CHANNELS: usize = 8;
    pub const HEADER_WORDS: usize = 16;
    /// Per tile column or row: raw lo, hi; taps lo, hi; owned lo, hi; plane
    /// lo, hi; zone of the first owned quad; where the next zone starts.
    pub const TILE_WORDS: usize = 10;
    pub const CH_MONO: u32 = 1 << 8;
    /// Green at CFA positions 0 and 3 (GRBG, GBRG); else at 1 and 2.
    pub const CH_GREEN_DIAGONAL: u32 = 1 << 9;
}

/// The output tables' header past the sensor tables' (each a table's first
/// word, or a value where noted), and the chunk entries' shape.
pub mod output_table {
    pub const CHUNKS_X: usize = super::sensor_table::HEADER_WORDS;
    pub const CHUNKS_Y: usize = 17;
    pub const WEIGHTS_X: usize = 18;
    pub const WEIGHTS_Y: usize = 19;
    /// Value: the x weights' `max_taps`.
    pub const TAPS_X: usize = 20;
    /// Value: the y weights' `max_taps`.
    pub const TAPS_Y: usize = 21;
    pub const LUT: usize = 22;
    pub const LUMA_WEIGHTS: usize = 23;
    pub const CHROMA_WEIGHTS: usize = 24;
    /// Value: the CFA positions of R, Gr, Gb and B in 2 bits each, then
    /// [`POS_MONO`] and [`POS_QUAD`].
    pub const POSITIONS: usize = 25;
    /// Values: the chroma's and the ages' first words in one state copy,
    /// and the words of a copy.
    pub const STATE_CHROMA: usize = 26;
    pub const STATE_AGES: usize = 27;
    pub const STATE_COPY: usize = 28;
    /// The sense pass (`isp_sense`, the sense front): the fold entries
    /// of each axis (`crate::tables::FoldAxis::words`), the values of their
    /// words per entry, then the gain grid's shading planes (one node a
    /// word, plane `c` at `c·nx·ny + j·nx + i`) and its motif by absolute
    /// phase (16 words). Zero on the other fronts.
    pub const FOLD_X: usize = 29;
    pub const FOLD_Y: usize = 30;
    pub const FOLD_STRIDE_X: usize = 31;
    pub const FOLD_STRIDE_Y: usize = 32;
    pub const SHADING: usize = 33;
    pub const MOTIF: usize = 34;
    /// The sense fix-up's cell list: its first word in the defect map's
    /// buffer, past the map (the count, then the cells).
    pub const FIX_CELLS: usize = 35;
    pub const HEADER_WORDS: usize = 36;
    /// Per chunk column or row, in tile order: outputs lo, hi; sensor span
    /// lo, hi.
    pub const CHUNK_WORDS: usize = 4;
    pub const POS_MONO: u32 = 1 << 8;
    pub const POS_QUAD: u32 = 1 << 9;
}

/// The statistics slot's shape.
pub mod slot {
    pub const HEADER_WORDS: usize = 16;
    pub const COUNTER_WORDS: usize = 16;
    pub const ZONE_WORDS: usize = 8;
    /// Per zone with phase sums: 16 phase sums and 4 counts.
    pub const PHASE_ZONE_WORDS: usize = 20;
    /// The histogram's bins (`crate::tables::HISTOGRAM_BINS`).
    pub const HISTOGRAM_WORDS: usize = 256;
}

/// The statistics slot's header and section offsets.
pub mod slot_word {
    pub const MAGIC: usize = 0;
    pub const VERSION: usize = 1;
    pub const FRAME_INDEX: usize = 2;
    pub const TIMESTAMP_LO: usize = 3;
    pub const TIMESTAMP_HI: usize = 4;
    pub const WINDOW: usize = 5;
    pub const ZONES_X: usize = 9;
    pub const ZONES_Y: usize = 10;
    pub const BINS: usize = 11;
    pub const ROW_PAIRS: usize = 12;
    pub const FLAGS: usize = 13;
    pub const GAIN_GRID: usize = 14;
    pub const RESERVED: usize = 15;
    pub const COUNTERS: usize = super::slot::HEADER_WORDS;
    pub const ZONES: usize = COUNTERS + super::slot::COUNTER_WORDS;
}

/// The counters' indices among the slot's 16 (`crate::stats::Counter`).
pub mod counter {
    pub const QUADS: usize = 0;
    pub const VALID_QUADS: usize = 1;
    pub const CLIPPED_R: usize = 2;
    pub const CLIPPED_GR: usize = 3;
    pub const CLIPPED_GB: usize = 4;
    pub const CLIPPED_B: usize = 5;
    pub const CORRUPT: usize = 6;
    pub const STATIC: usize = 7;
    pub const HOT: usize = 8;
    pub const COLD: usize = 9;
    pub const CLIPPED_OUTPUTS: usize = 10;
    pub const UNDERFLOWS: usize = 11;
    pub const LISTED: usize = 12;
    pub const LIST_DROPPED: usize = 13;
    pub const OVERFLOWS: usize = 14;
    pub const RESERVED: usize = 15;
}

/// The per-sample flags of the sensor plane (`crate::cpu::flag`).
pub mod plane_flag {
    /// High bits set in the stored sample (a 16-bit container).
    pub const CORRUPT: u8 = 1;
    /// At or above `white − clip margin` before S3, or replaced from a
    /// clipped neighbour.
    pub const CLIPPED: u8 = 1 << 1;
    /// In the static defect map.
    pub const STATIC: u8 = 1 << 2;
    /// Found hot by the dynamic test.
    pub const HOT: u8 = 1 << 3;
    /// Found cold by the dynamic test.
    pub const COLD: u8 = 1 << 4;
    /// The samples S3 replaces without testing.
    pub const FORCED: u8 = CORRUPT | STATIC;
    /// The kernels' own mark, never in a plane: bit 7 marks a tile sample
    /// S3 has already replaced.
    pub const MARK: u8 = 1 << 7;
    /// Every plane flag.
    pub const PLANE: u8 = CORRUPT | CLIPPED | STATIC | HOT | COLD;
}

/// The push constants of the ISP's kernels (`crate::isp_pass`,
/// `crate::sensor_pass`): every dispatch pushes [`WORDS`] words, its own
/// two first, then the sensor plane's first word in binding 6 at
/// [`PLANE_BASE`] (0 in a plane buffer of its own, a state copy's first
/// word when the plane lives in the back temporal-state copy). The kernels
/// that read or write the plane (`isp_plane.wgsl`, `isp/s5_store.wgsl`)
/// declare it as their `Push` struct's third member, `plane_base`.
pub mod push {
    pub const WORDS: u32 = 3;
    pub const PLANE_BASE: usize = 2;
    /// The sense fix-up's rows word that asks for its lane-order check
    /// instead of a band (`crate::isp_pass`, the start-up self-check).
    pub const SENSE_LANE_CHECK: u32 = u32::MAX;
}

/// The sensor plane (plane kernel → S5): two 16-bit halves per word, the
/// sample at plane index `i` in word `i >> 1`, the even one low. A half is
/// what S5 reads of a sample: its 12.4 value (`crate::cpu::SensorPlane`)
/// to 1/8 DN, ties to even, in the bits of [`VALUE`], and the
/// [`super::plane_flag::CLIPPED`] flag in [`CLIP`]; the other flags stay in
/// the plane kernel (statistics, defect list). The CPU reference's S5
/// reads the same halves ([`of`]).
pub mod plane_half {
    pub const SAMPLES_PER_WORD: u32 = 2;
    pub const CLIP: u16 = 1;
    pub const VALUE: u16 = !CLIP;

    /// The half of a sample with 12.4 `value` and plane `flags`.
    pub fn of(value: u16, flags: u8) -> u16 {
        let q = ((value >> 1) + (value & (value >> 1) & 1)).min(0x7fff);
        (q << 1) | u16::from(flags & super::plane_flag::CLIPPED != 0)
    }
}

/// The S5 planes (S5 kernel → tail), one record of [`CELL_WORDS`] words
/// per 2x2 output cell at `cy·(W/2) + cx`: `[Y00 | Y01 << 16, Y10 | Y11 <<
/// 16, C1 | C2 << 16, K00 | K01 << 8 | K10 << 16 | K11 << 24]`. Luma and
/// chroma are u16 codes on the temporal state's scale (1/16 DN, offset
/// [`Y_ZERO`] or [`C_ZERO`]), the clipped fraction a u8 code in 1/255;
/// each code is `⌊v·scale⌉` (ties to even) plus its offset, clamped to the
/// code's range. The CPU reference stores its S5 output at the same
/// precision (`crate::cpu::resample`): the codes are part of S5's
/// definition, so both sides decode the same values.
pub mod s5 {
    pub const CELL_WORDS: u32 = 4;
    pub const CODE_SCALE: u32 = 16;
    pub const Y_ZERO: u32 = 1024;
    pub const C_ZERO: u32 = 32_768;
    pub const CLIP_SCALE: u32 = 255;

    fn code(v: f32, zero: u32) -> u32 {
        ((v * CODE_SCALE as f32).round_ties_even() + zero as f32).clamp(0.0, 65_535.0) as u32
    }

    fn value(code: u32, zero: u32) -> f32 {
        (code as i32 - zero as i32) as f32 * (1.0 / CODE_SCALE as f32)
    }

    pub fn y_code(v: f32) -> u32 {
        code(v, Y_ZERO)
    }

    pub fn c_code(v: f32) -> u32 {
        code(v, C_ZERO)
    }

    pub fn k_code(k: f32) -> u32 {
        (k.clamp(0.0, 1.0) * CLIP_SCALE as f32).round_ties_even() as u32
    }

    pub fn y_value(code: u32) -> f32 {
        value(code, Y_ZERO)
    }

    pub fn c_value(code: u32) -> f32 {
        value(code, C_ZERO)
    }

    pub fn k_value(code: u32) -> f32 {
        code as f32 * (1.0 / CLIP_SCALE as f32)
    }

    /// Reduce at load's codes come from its integers by this one rounding
    /// (`crate::cpu::fold`, and the load kernel): `v / 2^shift` to the
    /// nearest integer, ties to even, plus `zero`, clamped to 0..=65535.
    /// The fold's `Vq` are in 1/64 DN, so with these shifts it gives the same
    /// code as [`y_code`], [`c_code`] and [`k_code`] on the exact value:
    ///
    /// - Y: `v = Vq_R + Vq_Gr + Vq_Gb + Vq_B` (mono: `4·M`), [`FOLD_Y_SHIFT`];
    /// - C1: `v = Σ_cell (Vq_R − Vq_B)`, [`FOLD_C1_SHIFT`];
    /// - C2: `v = Σ_cell (Vq_Gr + Vq_Gb − Vq_R − Vq_B)`, [`FOLD_C2_SHIFT`];
    /// - clipped fraction: `v = 255·K` with `K` in Q12, [`FOLD_K_SHIFT`],
    ///   zero 0.
    pub fn fold_code(v: i32, shift: u32, zero: u32) -> u32 {
        let q = v >> shift;
        let r = v - (q << shift);
        let half = (1 << shift) >> 1;
        let up = shift > 0 && (r > half || (r == half && q & 1 == 1));
        (i64::from(q + i32::from(up)) + i64::from(zero)).clamp(0, 65_535) as u32
    }

    pub const FOLD_Y_SHIFT: u32 = 4;
    pub const FOLD_C1_SHIFT: u32 = 5;
    pub const FOLD_C2_SHIFT: u32 = 6;
    pub const FOLD_K_SHIFT: u32 = 12;
}

/// The output formats' codes (`crate::output::OutputFormat::code`).
pub mod format {
    pub const NV12: u32 = 0;
    pub const I420: u32 = 1;
    pub const BGRA: u32 = 2;
    pub const YUY2: u32 = 3;
    pub const P010: u32 = 4;
}

/// The chroma sitings' codes (`crate::stream::ChromaSiting::code`).
pub mod siting {
    pub const LEFT: u32 = 0;
    pub const CENTRE: u32 = 1;
}

/// The sizes built into the kernels; the host checks every plan against
/// them before it creates a pipeline.
pub mod size {
    /// Invocations per workgroup: the planner's `WORKGROUP_INVOCATIONS`.
    pub const WORKGROUP: u32 = 256;
    /// Samples a sensor tile holds in workgroup memory.
    pub const TILE_SAMPLES: u32 = 3072;
    /// The sensor tile's values, two to a word, and flags, four to a word.
    pub const TILE_V_WORDS: u32 = TILE_SAMPLES / 2;
    pub const TILE_F_WORDS: u32 = TILE_SAMPLES / 4;
    /// Replacements S3 stores per round (one word each).
    pub const FIX_CAP: u32 = 512;
    /// Quad rows of the window one tile may own (the row-profile
    /// accumulator).
    pub const ROWS_CAP: u32 = 64;
    /// Taps per S5 output and axis the S5 kernels' loops allow.
    pub const MAX_TAPS: u32 = 16;
    /// The sense pass's workgroup: 2x2 output cells per row of cells, and
    /// its rows of cells (one invocation per cell).
    pub const SENSE_COLUMNS: u32 = 64;
    pub const SENSE_ROWS: u32 = WORKGROUP / SENSE_COLUMNS;
    /// The design's workgroup memory budget, in 32-bit words (32 KiB).
    pub const BUDGET_WORDS: u32 = 8192;
    /// The demosaic's halo around a chunk's sensor span
    /// (`crate::plan::DEMOSAIC_HALO`).
    pub const DEMOSAIC_HALO: u32 = 8;
    /// isp_full's stage-5 rounds: outputs per chunk over the workgroup.
    pub const CHUNK_OUT_ROUNDS: u32 = 2;
    /// Outputs one isp_full chunk resamples.
    pub const CHUNK_OUTPUTS: u32 = CHUNK_OUT_ROUNDS * WORKGROUP;
    /// isp_reduce's rounds: cells per chunk over 16.
    pub const REDUCE_ROUNDS: u32 = 24;
    /// Cells one isp_reduce chunk resamples.
    pub const REDUCE_CELLS: u32 = REDUCE_ROUNDS * 16;
    /// Band copies the statistics kernel sums.
    pub const COPY_CAP: u32 = 256;
    /// One band copy: the histogram's bins, then the counters.
    pub const COPY_COUNTERS: u32 = super::slot::HISTOGRAM_WORDS as u32;
    pub const COPY_WORDS: u32 = COPY_COUNTERS + super::slot::COUNTER_WORDS as u32;
    /// Extended (demosaic) pixels one isp_full chunk holds: the demosaic's
    /// two planes (G and RES) fill `fmem` past the scratch offset.
    pub const E_MAX: u32 = (super::fmem::S5_FULL_WORDS - super::fmem::M_SCRATCH) / 2;
    /// isp_full's `stage` array: first the chunk's extended region, one
    /// plane word per pixel, then the chroma staging of stage 5's
    /// resampling (two words per output).
    pub const STAGE_WORDS: u32 = if E_MAX > 2 * CHUNK_OUTPUTS {
        E_MAX
    } else {
        2 * CHUNK_OUTPUTS
    };
}

// The sizes' encodings: an S3 replacement word holds the tile index in 13
// bits, every bounded loop of the kernels divides its count evenly, the row
// accumulator fits the workgroup, a band copy is summed in two rounds, an
// isp_full chunk has no more cells than an isp_reduce one (S5's store), and
// the demosaic's G and RES planes (and the span's four values per pixel)
// fit past the scratch offset.
const _: () = {
    use size::*;
    assert!(TILE_SAMPLES <= 1 << 13);
    assert!(TILE_SAMPLES.is_multiple_of(4 * WORKGROUP));
    assert!(FIX_CAP.is_multiple_of(WORKGROUP));
    assert!(TILE_SAMPLES.is_multiple_of(FIX_CAP));
    assert!(ROWS_CAP <= WORKGROUP);
    assert!(COPY_WORDS <= 2 * WORKGROUP);
    assert!(COPY_CAP >= 1);
    assert!(CHUNK_OUTPUTS.is_multiple_of(WORKGROUP));
    assert!(CHUNK_OUTPUTS / 4 <= WORKGROUP);
    assert!(CHUNK_OUTPUTS / 4 <= REDUCE_CELLS);
    assert!(REDUCE_CELLS.is_multiple_of(16));
    assert!(MAX_TAPS >= 1);
    assert!(fmem::M_SCRATCH + 2 * E_MAX <= fmem::S5_FULL_WORDS);
    assert!(fmem::M_SCRATCH + 4 * (E_MAX / 2) <= fmem::S5_FULL_WORDS);
    assert!(fmem::S5_REDUCE_WORDS < BUDGET_WORDS);
    assert!(fmem::S6_LOCAL_WORDS < BUDGET_WORDS);
    assert!(fmem::TAIL_WORDS < BUDGET_WORDS);
    // S6: a cell per invocation, its ring in one more round, its age words
    // (four cells each, from a multiple of four) in one; the tail: a block
    // per invocation, the blocks left of the tile in one round, S7
    // chroma's window cells in two, its cell pairs in one, the tile's
    // words (BGRA: one per pixel, the most) in PACK_ROUNDS.
    assert!(fmem::S6_CW * fmem::S6_CW == WORKGROUP);
    assert!(fmem::S6_RING <= WORKGROUP);
    assert!(fmem::S6_CW.is_multiple_of(4));
    assert!(fmem::TAIL_CW * fmem::TAIL_CW == WORKGROUP);
    assert!(fmem::R7_CELLS <= 2 * WORKGROUP);
    assert!(fmem::C7_CW.is_multiple_of(2));
    assert!(fmem::C7_PAIRS <= WORKGROUP);
    assert!(fmem::PACK_ROUNDS * WORKGROUP >= fmem::TAIL_TILE * fmem::TAIL_TILE);
};

/// The workgroup memory (`fmem`, 32-bit words holding f32 bits or
/// integers) of the kernels after S4, and the tile geometry it is laid out
/// from: the S5 kernels resample a chunk into the S5 region's planes, then
/// copy them out to the S5 planes in global memory; S6 stages its grid's
/// differences and its cells' new ages; the tail loads S6's result around
/// its tile from the back state copy and stages S7's chroma and S8's
/// codes. Phases
/// reuse the words: a region lives from its first phase to its last, and
/// two regions of one kernel share a word only when their lives do not
/// meet ([`check`]).
pub mod fmem {
    use super::size::WORKGROUP;

    /// Output pixels an S5 tile owns, per axis: its chunks are cut inside
    /// it (`crate::isp_pass`).
    pub const OWN_W: u32 = 32;
    pub const OWN_H: u32 = 16;
    /// The S5 region's halo around the tile, in the S5 kernels' layout
    /// (the S5 region is where a chunk's outputs sit before the copy-out).
    pub const HALO5: u32 = 8;
    /// The S5 region, per pixel and per cell.
    pub const S5_W: u32 = OWN_W + 2 * HALO5;
    pub const S5_H: u32 = OWN_H + 2 * HALO5;
    pub const S5_CW: u32 = S5_W / 2;
    pub const S5_CH: u32 = S5_H / 2;
    /// S6's tile: pixels per side, one 2x2 cell per invocation; its grid,
    /// the tile's cells widened by one (the 3x3 sums' halo), per cell and
    /// per pixel; and the grid's ring, its cells outside the tile.
    pub const S6_TILE: u32 = 32;
    pub const S6_CW: u32 = S6_TILE / 2;
    pub const S6_GRID_CW: u32 = S6_CW + 2;
    pub const S6_GRID_W: u32 = 2 * S6_GRID_CW;
    pub const S6_RING: u32 = S6_GRID_CW * S6_GRID_CW - S6_CW * S6_CW;
    /// S8's pixels: the tile's and the column left of it.
    pub const S8_W: u32 = OWN_W + 1;
    pub const S8_PIXELS: u32 = S8_W * OWN_H;
    /// The tail's tile: pixels per side, one 2x2 cell (a block) per
    /// invocation.
    pub const TAIL_TILE: u32 = 32;
    pub const TAIL_CW: u32 = TAIL_TILE / 2;
    /// S7 luma's windows (6x6 pixels per block): the cells of the tile's
    /// blocks and of the blocks left of it (S8's left siting reads their
    /// right pixels), widened by one, from cell (-2, -1) of the tile.
    pub const Y7_CW: u32 = TAIL_CW + 3;
    pub const Y7_CH: u32 = TAIL_CW + 2;
    pub const Y7_W: u32 = 2 * Y7_CW;
    /// S7 chroma's cells, the tile's widened by one (S8's upsampling reads
    /// them), two side by side per invocation; their 5x5 windows' cells,
    /// the tile's widened by 3.
    pub const C7_CW: u32 = TAIL_CW + 2;
    pub const C7_CELLS: u32 = C7_CW * C7_CW;
    pub const C7_PAIRS: u32 = C7_CELLS / 2;
    pub const R7_CW: u32 = TAIL_CW + 6;
    pub const R7_CELLS: u32 = R7_CW * R7_CW;
    /// S8's codes: the tile's pixels and the column left of it.
    pub const CODES_W: u32 = TAIL_TILE + 1;
    pub const CODES_PIXELS: u32 = CODES_W * TAIL_TILE;
    /// The rounds that write a tile's words.
    pub const PACK_ROUNDS: u32 = TAIL_TILE * TAIL_TILE / WORKGROUP;
    /// S7's 25 luma and 25 chroma spatial weights.
    pub const W7_WORDS: u32 = 50;

    /// The phases a region lives through.
    pub const S5: u8 = 5;
    pub const S6: u8 = 6;
    pub const S7: u8 = 7;
    pub const S8: u8 = 8;

    // Offsets. The S5 kernels: CLIP, the S5 region's planes, then their
    // scratch. S6: its grid's differences, its cells' new ages, then
    // local3x3's levels. The tail: S7's chroma, S6's result past it, then
    // S8's codes over S6's dead planes.
    /// The clipped fraction of S8's pixels (S5).
    pub const M_CLIP: u32 = 0;
    /// The S5 region's luma, and its cells' C1, C2 interleaved (S5).
    pub const M_S5Y: u32 = M_CLIP + S8_PIXELS;
    pub const M_S5C: u32 = M_S5Y + S5_W * S5_H;
    /// S5's scratch: isp_reduce's two staging rounds, isp_full's demosaic
    /// planes.
    pub const M_SCRATCH: u32 = M_S5C + 2 * S5_CW * S5_CH;
    /// S6's grid: D per pixel, C1's and C2's D per cell interleaved (i32);
    /// the tile's new ages (u32); local3x3's level per pixel (i32).
    pub const M_S6D: u32 = 0;
    pub const M_S6DC: u32 = M_S6D + S6_GRID_W * S6_GRID_W;
    pub const M_S6AGE: u32 = M_S6DC + 2 * S6_GRID_CW * S6_GRID_CW;
    pub const M_S6LEVEL: u32 = M_S6AGE + S6_CW * S6_CW;
    /// The tail's S7 chroma per cell, C1 and C2 interleaved (S7, S8).
    pub const M_S7C: u32 = 0;
    /// S6's luma on S7 luma's windows, its luma mean (S7 chroma's guide)
    /// and C1, C2 interleaved on S7 chroma's windows, and S7's spatial
    /// weights (S6, S7).
    pub const M_Y6: u32 = M_S7C + 2 * C7_CELLS;
    pub const M_GUIDE: u32 = M_Y6 + Y7_W * 2 * Y7_CH;
    pub const M_C6: u32 = M_GUIDE + R7_CELLS;
    pub const M_W7: u32 = M_C6 + 2 * R7_CELLS;
    /// S8's codes, three per pixel, over S6's dead planes.
    pub const M_CODES: u32 = M_Y6;

    /// `fmem` of each kernel: isp_reduce's S5 (two staging rounds), S6
    /// (local3x3's levels last), the tail (S8's codes last), and
    /// isp_full's S5, which takes what the budget leaves past its `stage`
    /// array and the ClippedOutputs word: with the extended region at most
    /// E_MAX = (words − M_SCRATCH) / 2 pixels, words + E_MAX + 1 fits the
    /// budget.
    pub const S5_REDUCE_WORDS: u32 = M_SCRATCH + 2 * WORKGROUP;
    pub const S6_WORDS: u32 = M_S6LEVEL;
    pub const S6_LOCAL_WORDS: u32 = M_S6LEVEL + S6_GRID_W * S6_GRID_W;
    pub const TAIL_WORDS: u32 = M_CODES + 3 * CODES_PIXELS;
    pub const S5_FULL_WORDS: u32 = (2 * (super::size::BUDGET_WORDS - 1) + M_SCRATCH) / 3;

    /// The kernels whose `fmem` holds a region, as a set.
    pub const REDUCE: u8 = 1;
    pub const FULL: u8 = 1 << 1;
    pub const S6_DOC: u8 = 1 << 2;
    pub const S6_LOCAL: u8 = 1 << 3;
    pub const TAIL: u8 = 1 << 4;

    /// The words of each kernel's `fmem` (S6_DOC: S6 off or Doc).
    pub const KERNEL_WORDS: [(u8, u32); 5] = [
        (REDUCE, S5_REDUCE_WORDS),
        (FULL, S5_FULL_WORDS),
        (S6_DOC, S6_WORDS),
        (S6_LOCAL, S6_LOCAL_WORDS),
        (TAIL, TAIL_WORDS),
    ];

    /// One region of the map.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct Region {
        pub name: &'static str,
        pub at: u32,
        pub words: u32,
        /// The first and the last phase it is live in.
        pub live: (u8, u8),
        /// The kernels it is in.
        pub kernels: u8,
    }

    const fn region(
        name: &'static str,
        at: u32,
        words: u32,
        live: (u8, u8),
        kernels: u8,
    ) -> Region {
        Region {
            name,
            at,
            words,
            live,
            kernels,
        }
    }

    /// Every region of the map.
    pub const REGIONS: [Region; 15] = [
        region("CLIP", M_CLIP, S8_PIXELS, (S5, S5), REDUCE | FULL),
        region("S5Y", M_S5Y, S5_W * S5_H, (S5, S5), REDUCE | FULL),
        region("S5C", M_S5C, 2 * S5_CW * S5_CH, (S5, S5), REDUCE | FULL),
        region("REDUCE_SCRATCH", M_SCRATCH, 2 * WORKGROUP, (S5, S5), REDUCE),
        region(
            "FULL_SCRATCH",
            M_SCRATCH,
            2 * super::size::E_MAX,
            (S5, S5),
            FULL,
        ),
        region(
            "S6D",
            M_S6D,
            S6_GRID_W * S6_GRID_W,
            (S6, S6),
            S6_DOC | S6_LOCAL,
        ),
        region(
            "S6DC",
            M_S6DC,
            2 * S6_GRID_CW * S6_GRID_CW,
            (S6, S6),
            S6_DOC | S6_LOCAL,
        ),
        region("S6AGE", M_S6AGE, S6_CW * S6_CW, (S6, S6), S6_DOC | S6_LOCAL),
        region(
            "S6LEVEL",
            M_S6LEVEL,
            S6_GRID_W * S6_GRID_W,
            (S6, S6),
            S6_LOCAL,
        ),
        region("S7C", M_S7C, 2 * C7_CELLS, (S7, S8), TAIL),
        region("Y6", M_Y6, Y7_W * 2 * Y7_CH, (S6, S7), TAIL),
        region("GUIDE", M_GUIDE, R7_CELLS, (S6, S7), TAIL),
        region("C6", M_C6, 2 * R7_CELLS, (S6, S7), TAIL),
        region("W7", M_W7, W7_WORDS, (S6, S7), TAIL),
        region("CODES", M_CODES, 3 * CODES_PIXELS, (S8, S8), TAIL),
    ];

    /// The map's rules: every region fits the `fmem` of every kernel it is
    /// in, two regions of one kernel that share a word never live in the
    /// same phase, and isp_full's `fmem`, `stage` array and counter fit
    /// the budget. `Err` names the first region (or rule) broken.
    pub const fn check() -> Result<(), &'static str> {
        let mut i = 0;
        while i < REGIONS.len() {
            let a = REGIONS[i];
            let mut k = 0;
            while k < KERNEL_WORDS.len() {
                let (kernel, words) = KERNEL_WORDS[k];
                if a.kernels & kernel != 0 && a.at + a.words > words {
                    return Err(a.name);
                }
                k += 1;
            }
            let mut j = i + 1;
            while j < REGIONS.len() {
                let b = REGIONS[j];
                let share = a.at < b.at + b.words && b.at < a.at + a.words;
                let meet = a.live.0 <= b.live.1 && b.live.0 <= a.live.1;
                if share && meet && a.kernels & b.kernels != 0 {
                    return Err(b.name);
                }
                j += 1;
            }
            i += 1;
        }
        if S5_FULL_WORDS + super::size::STAGE_WORDS >= super::size::BUDGET_WORDS {
            return Err("budget");
        }
        Ok(())
    }

    const _: () = assert!(check().is_ok(), "the fmem map breaks a rule");
}

/// Every value above that the WGSL reads, by its WGSL name: what `build.rs`
/// writes into each kernel as `const NAME: u32 = value;`.
pub fn wgsl_constants() -> Vec<(&'static str, u32)> {
    use counter as c;
    use output_table as o;
    use plane_flag as pf;
    use sensor_table as t;
    let w = |at: usize| at as u32;
    vec![
        // Parameter block words.
        ("P_FLAGS", w(word::FLAGS)),
        ("P_WIDTH", w(word::WIDTH)),
        ("P_STRIDE", w(word::STRIDE)),
        ("P_BIT_DEPTH", w(word::BIT_DEPTH)),
        ("P_CELL_PHASE", w(word::CELL_PHASE)),
        ("P_INVALID_MASK", w(word::INVALID_MASK)),
        ("P_SAMPLE_SHIFT", w(word::SAMPLE_SHIFT)),
        ("P_CLIP_THRESHOLD", w(word::CLIP_THRESHOLD)),
        ("P_ACTIVE", w(word::ACTIVE)),
        ("P_BLACK", w(word::BLACK)),
        ("P_PEDESTAL", w(word::PEDESTAL)),
        ("P_GAIN_GRID_NX", w(word::GAIN_GRID_NX)),
        ("P_GAIN_GRID_NY", w(word::GAIN_GRID_NY)),
        ("P_DPC_DISTANCE", w(word::DPC_DISTANCE)),
        ("P_LIST_CAPACITY", w(word::LIST_CAPACITY)),
        ("P_THRESHOLD_SHIFT", w(word::THRESHOLD_SHIFT)),
        ("P_HISTOGRAM_SHIFT", w(word::HISTOGRAM_SHIFT)),
        ("P_DPC_ROWS", w(word::DPC_ROWS)),
        ("P_OUTPUT_WIDTH", w(word::OUTPUT_WIDTH)),
        ("P_OUTPUT_HEIGHT", w(word::OUTPUT_HEIGHT)),
        ("P_SENSOR_RECT", w(word::SENSOR_RECT)),
        ("P_WINDOW", w(word::WINDOW)),
        ("P_ZONES_X", w(word::ZONES_X)),
        ("P_ZONES_Y", w(word::ZONES_Y)),
        ("P_ROW_PAIRS", w(word::ROW_PAIRS)),
        ("P_CCM", w(word::CCM)),
        ("P_DIRECTION_EPS", w(word::DIRECTION_EPS)),
        ("P_BALANCE_K", w(word::BALANCE_K)),
        ("P_GUIDED_EPS", w(word::GUIDED_EPS)),
        ("P_QUAD_BLEND", w(word::QUAD_BLEND)),
        ("P_SAMPLE_NOISE", w(word::SAMPLE_NOISE)),
        ("P_TEMPORAL", w(word::TEMPORAL)),
        ("P_AGE_CAP", w(word::AGE_CAP)),
        ("P_EXPOSURE_RATIO", w(word::EXPOSURE_RATIO)),
        ("P_MEAN3", w(word::MEAN3)),
        ("P_LUMA_NOISE", w(word::LUMA_NOISE)),
        ("P_C1_NOISE", w(word::C1_NOISE)),
        ("P_C2_NOISE", w(word::C2_NOISE)),
        ("P_RANGE_K", w(word::RANGE_K)),
        ("P_OFF_SIGMA", w(word::OFF_SIGMA)),
        ("P_CORR3", w(word::CORR3)),
        ("P_CHANNEL_GAIN", w(word::CHANNEL_GAIN)),
        ("P_HIGHLIGHT_K", w(word::HIGHLIGHT_K)),
        ("P_CODE_MAX", w(word::CODE_MAX)),
        ("P_CODES", w(word::CODES)),
        ("P_PLANES", w(word::PLANES)),
        ("P_AGE_STRETCH", w(word::AGE_STRETCH)),
        ("P_VIBRANCE", w(word::VIBRANCE)),
        ("P_SHARPNESS", w(word::SHARPNESS)),
        ("P_TONE_SQUEEZE", w(word::TONE_SQUEEZE)),
        // Its flags and bits.
        ("PF_STATS", flag::STATS),
        ("TF_STATE_VALID", temporal_flag::STATE_VALID),
        ("TF_HALVE_AGE", temporal_flag::HALVE_AGE),
        ("TF_UPDATE", temporal_flag::UPDATE),
        // S6's ages and band.
        ("AGE_ONE", age::AGE_ONE),
        ("AGE_CAP_Q", age::AGE_CAP_Q),
        ("AGE_KNEE_Q", age::AGE_KNEE_Q),
        ("ZC_LOW", age::ZC_LOW),
        ("ZC_HIGH", age::ZC_HIGH),
        ("ZC_HINT_BITS", age::ZC_HINT_BITS),
        // Sensor tables.
        ("T_THRESHOLDS", w(t::THRESHOLDS)),
        ("T_BINS", w(t::BINS)),
        ("T_GRID", w(t::GRID)),
        ("T_COLUMNS", w(t::COLUMNS)),
        ("T_ROWS", w(t::ROWS)),
        ("T_TILES_X", w(t::TILES_X)),
        ("T_TILES_Y", w(t::TILES_Y)),
        ("T_CHANNELS", w(t::CHANNELS)),
        ("T_TILE_WORDS", w(t::TILE_WORDS)),
        // Output tables.
        ("F_CHUNKS_X", w(o::CHUNKS_X)),
        ("F_CHUNKS_Y", w(o::CHUNKS_Y)),
        ("F_WEIGHTS_X", w(o::WEIGHTS_X)),
        ("F_WEIGHTS_Y", w(o::WEIGHTS_Y)),
        ("F_TAPS_X", w(o::TAPS_X)),
        ("F_TAPS_Y", w(o::TAPS_Y)),
        ("F_LUT", w(o::LUT)),
        ("F_LUMA_WEIGHTS", w(o::LUMA_WEIGHTS)),
        ("F_CHROMA_WEIGHTS", w(o::CHROMA_WEIGHTS)),
        ("F_POSITIONS", w(o::POSITIONS)),
        ("F_STATE_CHROMA", w(o::STATE_CHROMA)),
        ("F_STATE_AGES", w(o::STATE_AGES)),
        ("F_STATE_COPY", w(o::STATE_COPY)),
        ("F_CHUNK_WORDS", w(o::CHUNK_WORDS)),
        ("F_FOLD_X", w(o::FOLD_X)),
        ("F_FOLD_Y", w(o::FOLD_Y)),
        ("F_FOLD_STRIDE_X", w(o::FOLD_STRIDE_X)),
        ("F_FOLD_STRIDE_Y", w(o::FOLD_STRIDE_Y)),
        ("F_SHADING", w(o::SHADING)),
        ("F_MOTIF", w(o::MOTIF)),
        ("F_FIX_CELLS", w(o::FIX_CELLS)),
        // Statistics slot.
        ("S_COUNTERS", w(slot_word::COUNTERS)),
        ("S_ZONES", w(slot_word::ZONES)),
        ("S_ZONE_WORDS", w(slot::ZONE_WORDS)),
        ("S_HISTOGRAM_WORDS", w(slot::HISTOGRAM_WORDS)),
        ("S_PHASE_ZONE_WORDS", w(slot::PHASE_ZONE_WORDS)),
        ("C_QUADS", w(c::QUADS)),
        ("C_VALID_QUADS", w(c::VALID_QUADS)),
        ("C_CLIPPED_R", w(c::CLIPPED_R)),
        ("C_CORRUPT", w(c::CORRUPT)),
        ("C_STATIC", w(c::STATIC)),
        ("C_HOT", w(c::HOT)),
        ("C_COLD", w(c::COLD)),
        ("C_CLIPPED_OUTPUTS", w(c::CLIPPED_OUTPUTS)),
        ("C_UNDERFLOWS", w(c::UNDERFLOWS)),
        // Plane flags.
        ("F_CORRUPT", u32::from(pf::CORRUPT)),
        ("F_CLIPPED", u32::from(pf::CLIPPED)),
        ("F_STATIC", u32::from(pf::STATIC)),
        ("F_HOT", u32::from(pf::HOT)),
        ("F_FORCED", u32::from(pf::FORCED)),
        ("F_MARK", u32::from(pf::MARK)),
        ("F_PLANE", u32::from(pf::PLANE)),
        // The sensor plane's halves and the S5 planes' codes.
        ("PH_CLIP", u32::from(plane_half::CLIP)),
        ("PH_VALUE", u32::from(plane_half::VALUE)),
        ("S5_CODE_SCALE", s5::CODE_SCALE),
        ("S5_Y_ZERO", s5::Y_ZERO),
        ("S5_C_ZERO", s5::C_ZERO),
        ("S5_CLIP_SCALE", s5::CLIP_SCALE),
        ("S5_FOLD_Y_SHIFT", s5::FOLD_Y_SHIFT),
        ("S5_FOLD_C1_SHIFT", s5::FOLD_C1_SHIFT),
        ("S5_FOLD_C2_SHIFT", s5::FOLD_C2_SHIFT),
        ("S5_FOLD_K_SHIFT", s5::FOLD_K_SHIFT),
        // Output codes.
        ("FMT_NV12", format::NV12),
        ("FMT_I420", format::I420),
        ("FMT_BGRA", format::BGRA),
        ("FMT_YUY2", format::YUY2),
        ("FMT_P010", format::P010),
        ("SITING_LEFT", siting::LEFT),
        ("SITING_CENTRE", siting::CENTRE),
        // Sizes.
        ("WG", size::WORKGROUP),
        ("TILE_SAMPLES", size::TILE_SAMPLES),
        ("TILE_V_WORDS", size::TILE_V_WORDS),
        ("TILE_F_WORDS", size::TILE_F_WORDS),
        ("FIX_CAP", size::FIX_CAP),
        ("ROWS_CAP", size::ROWS_CAP),
        ("MAX_TAPS", size::MAX_TAPS),
        ("DEMOSAIC_HALO", size::DEMOSAIC_HALO),
        ("CHUNK_OUT_ROUNDS", size::CHUNK_OUT_ROUNDS),
        ("REDUCE_ROUNDS", size::REDUCE_ROUNDS),
        ("COPY_CAP", size::COPY_CAP),
        ("COPY_WORDS", size::COPY_WORDS),
        ("COPY_COUNTERS", size::COPY_COUNTERS),
        ("E_MAX", size::E_MAX),
        ("STAGE_WORDS", size::STAGE_WORDS),
        ("SENSE_COLUMNS", size::SENSE_COLUMNS),
        ("SENSE_ROWS", size::SENSE_ROWS),
        ("SENSE_LANE_CHECK", push::SENSE_LANE_CHECK),
        // The output tile and its workgroup memory.
        ("OWN_W", fmem::OWN_W),
        ("OWN_H", fmem::OWN_H),
        ("HALO5", fmem::HALO5),
        ("S5_W", fmem::S5_W),
        ("S5_CW", fmem::S5_CW),
        ("S6_TILE", fmem::S6_TILE),
        ("S6_CW", fmem::S6_CW),
        ("S6_GRID_CW", fmem::S6_GRID_CW),
        ("S6_GRID_W", fmem::S6_GRID_W),
        ("S6_RING", fmem::S6_RING),
        ("S8_W", fmem::S8_W),
        ("TAIL_TILE", fmem::TAIL_TILE),
        ("TAIL_CW", fmem::TAIL_CW),
        ("Y7_W", fmem::Y7_W),
        ("Y7_CW", fmem::Y7_CW),
        ("Y7_CH", fmem::Y7_CH),
        ("C7_CW", fmem::C7_CW),
        ("C7_PAIRS", fmem::C7_PAIRS),
        ("R7_CW", fmem::R7_CW),
        ("R7_CELLS", fmem::R7_CELLS),
        ("CODES_W", fmem::CODES_W),
        ("PACK_ROUNDS", fmem::PACK_ROUNDS),
        ("M_CLIP", fmem::M_CLIP),
        ("M_S5Y", fmem::M_S5Y),
        ("M_S5C", fmem::M_S5C),
        ("M_SCRATCH", fmem::M_SCRATCH),
        ("M_S6D", fmem::M_S6D),
        ("M_S6DC", fmem::M_S6DC),
        ("M_S6AGE", fmem::M_S6AGE),
        ("M_S6LEVEL", fmem::M_S6LEVEL),
        ("M_S7C", fmem::M_S7C),
        ("M_Y6", fmem::M_Y6),
        ("M_GUIDE", fmem::M_GUIDE),
        ("M_C6", fmem::M_C6),
        ("M_W7", fmem::M_W7),
        ("M_CODES", fmem::M_CODES),
    ]
}

/// The WGSL text of `constants`, one `const NAME: u32 = Nu;` line each.
pub fn wgsl_text(constants: &[(&str, u32)]) -> String {
    let mut out = String::from("// ---- generated by build.rs from src/abi.rs ----\n");
    for (name, value) in constants {
        out.push_str("const ");
        out.push_str(name);
        out.push_str(": u32 = ");
        out.push_str(&value.to_string());
        out.push_str("u;\n");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{plane_flag, plane_half, s5};

    /// A half: the value halved, ties to even, kept on the 12.4 scale, and
    /// the clip bit.
    #[test]
    fn plane_halves_round_half_to_even() {
        let value = |v| plane_half::of(v, 0);
        for (v, h) in [
            (0, 0),
            (1, 0),
            (3, 4),
            (5, 4),
            (7, 8),
            (1024, 1024),
            (65_533, 65_532),
            (65_534, 65_534),
            (65_535, 65_534),
        ] {
            assert_eq!(value(v), h, "{v}");
        }
        assert_eq!(plane_half::of(3, plane_flag::CLIPPED), 5);
        assert_eq!(
            plane_half::of(3, plane_flag::PLANE & !plane_flag::CLIPPED),
            4
        );
        assert_eq!(
            plane_half::of(65_535, plane_flag::CLIPPED) & plane_half::VALUE,
            65_534
        );
    }

    /// The S5 codes: their ends, ties to even, and the clip scale.
    #[test]
    fn s5_codes_round_trip() {
        assert_eq!(s5::y_code(-64.0), 0);
        assert_eq!(s5::y_code(4031.9375), 65_535);
        assert_eq!(s5::y_code(-100.0), 0);
        assert_eq!(s5::y_code(0.03125), 1024);
        assert_eq!(s5::y_code(0.09375), 1026);
        assert_eq!(s5::c_code(0.0), 32_768);
        assert_eq!(s5::c_code(-0.03125), 32_768);
        assert_eq!(s5::k_code(0.5), 128);
        assert_eq!(s5::k_code(1.0), 255);
        assert_eq!(s5::k_code(1.5), 255);
        assert_eq!(s5::y_value(s5::y_code(12.3)), 12.3125);
        assert_eq!(s5::c_value(s5::c_code(-7.0)), -7.0);
        assert_eq!(s5::k_value(255), 1.0);
        for code in [0, 1, 1024, 40_000, 65_535] {
            assert_eq!(s5::y_code(s5::y_value(code)), code);
            assert_eq!(s5::c_code(s5::c_value(code)), code);
        }
        for code in 0..=255 {
            assert_eq!(s5::k_code(s5::k_value(code)), code);
        }
    }
}
