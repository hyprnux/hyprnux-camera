//! The interface between the floor's host code and its kernels, defined
//! once: the integer colour path's constants, the push-constant words, the
//! bindings, the block each invocation owns, and the build's kernel
//! variants. `build.rs` includes this file and writes [`wgsl_constants`]
//! and each variant's own constants ahead of the kernel source, so no WGSL
//! file declares one of these values.
//!
//! This file has no dependency, so the build script can include it.

/// The colour stage's output, the tone table's index: 12 bits, 4095 is
/// white.
pub const LIN_BITS: u32 = 12;
pub const LIN_MAX: i32 = (1 << LIN_BITS) - 1;
/// Tone + OETF codes: 10 bits.
pub const TONE_MAX: u32 = 1023;
/// The colour matrix's fraction bits.
pub const MATRIX_SHIFT: u32 = 14;
/// The Y′ row's fraction bits (Q16 on 10-bit R′G′B′ codes).
pub const Y_SHIFT: u32 = 16;
/// The chroma rows' fraction bits: Q16 on the sum of a 2x2 cell's four
/// codes, so two more.
pub const C_SHIFT: u32 = 18;
/// The raw samples' black level and white (OV08X40, 10 bits).
pub const BLACK: u32 = 64;
pub const WHITE: u32 = 1023;

/// Output pixels an invocation owns: 4 across (one Y word per row, one
/// CbCr word) by 2 down (one chroma row).
pub const BLOCK_W: u32 = 4;
pub const BLOCK_H: u32 = 2;

/// The bindings, every kernel the same (a kernel may leave some unused).
pub mod binding {
    pub const RAW: u32 = 0;
    pub const OUTPUT: u32 = 1;
    pub const LUT: u32 = 2;
    pub const STATS: u32 = 3;
    pub const DEFECTS: u32 = 4;
    /// The previous frame's output (the previous ring slot's, or the pass's
    /// private history), read by the temporal stage; written under
    /// [`super::flag::HISTORY`].
    pub const PREVIOUS: u32 = 5;
    pub const COUNT: u32 = 6;
}

/// The bits of the flags push word ([`push::FLAGS`]).
pub mod flag {
    /// Every dispatch also writes its output words into binding
    /// [`super::binding::PREVIOUS`], after the temporal blend: the pass's
    /// private history, which the next frame's temporal stage reads. The
    /// outputs can then be the consumer's buffers, never read back.
    pub const HISTORY: u32 = 1;
}

/// The push constants' words (`Push` in the kernels): the colour matrix
/// rows (three coefficients and an offset, i32 bits), then the geometry.
pub mod push {
    pub const MATRIX: usize = 0; // 12 words: R row, G row, B row
    pub const X0: usize = 12;
    pub const Y0: usize = 13;
    pub const RAW_STRIDE_WORDS: usize = 14;
    pub const RAW_HEIGHT: usize = 15;
    pub const Y_STRIDE_WORDS: usize = 16;
    pub const UV_OFFSET_WORDS: usize = 17;
    pub const UV_STRIDE_WORDS: usize = 18;
    pub const BLOCKS_X: usize = 19;
    pub const BLOCKS_Y: usize = 20;
    pub const FRAME: usize = 21;
    pub const FLAGS: usize = 22;
    /// The defect map's pixel bits, in words from the map's start.
    pub const DEFECT_PIXELS: usize = 23;
    /// The spatial denoise's luma noise model, `σ² = a·level + b` (f32
    /// bits; level in raw DN above black).
    pub const NOISE_A: usize = 24;
    pub const NOISE_B: usize = 25;
    pub const WORDS: u32 = 28;
}

/// How an output pixel takes its samples from the raw frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reduce {
    /// Full size: bilinear demosaic of the 3x3 neighbourhood.
    Bilinear,
    /// Factor 2: the 2x2 Bayer cell, G the mean of its two greens; R and B
    /// stay where they were sampled (half a pixel off the centre).
    Bin2,
    /// Factor 2: G as in [`Reduce::Bin2`]; R and B interpolated to the
    /// cell's centre from the four nearest samples of their colour
    /// (weights 9, 3, 3, 1 over 16).
    Bin2Centred,
    /// Factor 3: each colour the mean of its sites in the 3x3 block (every
    /// raw sample read once).
    Mean3,
    /// Factor 3: the one 2x2 Bayer cell nearest the block's centre (4 of
    /// the 9 samples).
    Cell3,
    /// Factor 2, the 4x4 block centred on the 2x2 Bayer cell (raw columns
    /// and rows -1..=2 from the cell's first sample, so its sites are the
    /// ones [`Reduce::Bin2Centred`] reads): each colour the mean of its
    /// sites at equal weights (4 of R, 8 of G, 4 of B). Every output pixel
    /// takes the same mix of the four phases of a pattern of period 4, so
    /// a per-site gain of that period cancels (the full pipeline's
    /// `Block4` reduction has the same property).
    Block4,
}

impl Reduce {
    pub const fn factor(self) -> u32 {
        match self {
            Reduce::Bilinear => 1,
            Reduce::Bin2 | Reduce::Bin2Centred | Reduce::Block4 => 2,
            Reduce::Mean3 | Reduce::Cell3 => 3,
        }
    }

    /// The scale of the per-channel sums the kernel forms: each channel's
    /// sum is this many times the channel's (mean) raw value.
    pub const fn sum_scale(self) -> i32 {
        match self {
            Reduce::Bilinear | Reduce::Bin2 | Reduce::Cell3 => 4,
            // 8 sites of G; R and B sum 4 sites, taken twice.
            Reduce::Block4 => 8,
            Reduce::Bin2Centred => 16,
            // lcm(1, 2, 4, 5): a block holds 1, 2, 4 or 5 sites of a colour.
            Reduce::Mean3 => 20,
        }
    }

    pub const fn code(self) -> u32 {
        match self {
            Reduce::Bilinear => 0,
            Reduce::Bin2 => 1,
            Reduce::Bin2Centred => 2,
            Reduce::Mean3 => 3,
            Reduce::Cell3 => 4,
            Reduce::Block4 => 5,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Reduce::Bilinear => "bilinear",
            Reduce::Bin2 => "bin2",
            Reduce::Bin2Centred => "bin2c",
            Reduce::Mean3 => "mean3",
            Reduce::Cell3 => "cell3",
            Reduce::Block4 => "block4",
        }
    }

    pub const ALL: [Reduce; 6] = [
        Reduce::Bilinear,
        Reduce::Bin2,
        Reduce::Bin2Centred,
        Reduce::Mean3,
        Reduce::Cell3,
        Reduce::Block4,
    ];
}

/// The ladder's stages a kernel adds to the floor, as bits.
pub mod stage {
    /// None: the floor.
    pub const NONE: u32 = 0;
    /// 3A statistics in the same pass: the full pipeline's statistics slot
    /// over the stream's window ([`super::stats`]).
    pub const STATS: u32 = 1;
    /// Static defect correction from a map.
    pub const DPC: u32 = 2;
    /// A motion-adaptive temporal blend with the previous output.
    pub const TEMPORAL: u32 = 4;
    /// A 3x3 unsharp mask on the luma.
    pub const SHARPEN: u32 = 8;
    /// The full ISP's S7 spatial denoise (5x5 luma bilateral, 5x5 joint
    /// bilateral chroma), on the linear values.
    pub const DENOISE: u32 = 16;
    /// The stages that need a workgroup tile with a halo.
    pub const TILED: u32 = SHARPEN | DENOISE;

    pub const ALL: [(u32, &str); 5] = [
        (STATS, "s"),
        (DPC, "d"),
        (TEMPORAL, "t"),
        (SHARPEN, "h"),
        (DENOISE, "n"),
    ];
}

/// The statistics buffer: the full pipeline's statistics slot (`HISP`
/// version 2, `hyprnux_camera_stack_isp::stats`), word for word, over the
/// stream's window ([`crate::setup::Geometry::window`]) cut into 16x12
/// zones, with no phase sums. The kernels write the clipped-sample
/// counters, each zone's channel sums, clipped quads and maximum, the
/// histogram and the row profile; the host writes the header, the
/// constant counters and each zone's quad count ([`crate::stats`]).
/// Values are levels before any gain, in 1/16 DN above black:
/// `pre = (m − BLACK)·16`.
pub mod stats {
    pub const ZONES_X: u32 = 16;
    pub const ZONES_Y: u32 = 12;
    /// The header's words; the kernels' part starts after it.
    pub const HEADER: u32 = 16;
    /// The first clipped-sample counter (R, Gr, Gb, B follow).
    pub const CLIPPED: u32 = HEADER + 2;
    /// The first zone's words.
    pub const ZONES: u32 = HEADER + 16;
    /// Per zone: ΣR, ΣGr, ΣGb, ΣB (signed), valid quads, clipped quads,
    /// max, reserved.
    pub const ZONE_WORDS: u32 = 8;
    pub const ZONE_CLIPPED: u32 = 5;
    pub const ZONE_MAX: u32 = 6;
    pub const HIST: u32 = ZONES + ZONES_X * ZONES_Y * ZONE_WORDS;
    pub const BINS: u32 = 256;
    /// The row profile: one signed word per quad row (ΣGr + ΣGb).
    pub const ROWS: u32 = HIST + BINS;
    /// A sample is clipped when its raw value reaches this (white less
    /// the clip margin).
    pub const CLIP_LEVEL: i32 = 1019;
    /// The pre-gain scale: 2^(14 − 10) per raw DN.
    pub const PRE_SHIFT: u32 = 4;
    /// A quad's histogram bin: `min(level >> 4, 1023) >> 2` (the full
    /// pipeline's shift, then its default linear table of 4 values a bin).
    pub const HIST_SHIFT: u32 = 4;
    pub const HIST_TOP: u32 = 1023;
    pub const BIN_SHIFT: u32 = 2;
    /// The offset the full pipeline adds to a level before its replacement
    /// (64 DN in 1/16 DN): a neighbour's value is `pre + PEDESTAL`.
    pub const PEDESTAL: i32 = 64 << PRE_SHIFT;
    /// The neighbours' distance of the static replacement.
    pub const DPC_DISTANCE: u32 = 2;
    /// The active columns the replacement's neighbours stay inside.
    pub const ACTIVE_X0: u32 = 2;
    pub const ACTIVE_X1: u32 = 3854;

    /// The slot's words for `row_pairs` quad rows.
    pub const fn words(row_pairs: u32) -> u32 {
        ROWS + row_pairs
    }
}

/// The defect map's pixel rows: one bit per raw column.
pub const DEFECT_ROW_WORDS: u32 = 3856_u32.div_ceil(32);
/// The temporal blend's motion slopes (the weight of the current frame is
/// `min(256, 64 + k·|cur − prev|)/256`).
pub const TEMPORAL_K_LUMA: u32 = 12;
pub const TEMPORAL_K_CHROMA: u32 = 24;
/// The sharpening amount, Q8 on the 3x3 binomial high-pass (256: 1.0).
pub const SHARP_Q: i32 = 256;
/// S7's defaults (the full ISP's `SpatialConfig`): the range k and the
/// spatial sigmas.
pub const DENOISE_RANGE_K: f32 = 2.0;
pub const DENOISE_LUMA_SIGMA: f32 = 1.2;
pub const DENOISE_CHROMA_SIGMA: f32 = 1.2;
/// The range k squared, as the kernels hold it.
pub const RANGE_K2_F32: f32 = DENOISE_RANGE_K * DENOISE_RANGE_K;
/// The smallest noise variance the denoise divides by (S7's floor).
pub const VARIANCE_FLOOR: f32 = 1.0 / 256.0;

/// S7's spatial weights for `sigma`: tap `(dx, dy)` row by row from
/// `(−2, −2)`.
pub fn spatial_weights(sigma: f32) -> [f32; 25] {
    let mut w = [0.0f32; 25];
    let s2 = 2.0 * f64::from(sigma) * f64::from(sigma);
    for (i, v) in w.iter_mut().enumerate() {
        let dx = (i % 5) as f64 - 2.0;
        let dy = (i / 5) as f64 - 2.0;
        *v = (-(dx * dx + dy * dy) / s2).exp() as f32;
    }
    w
}

/// One kernel variant the build compiles: a reduction, a workgroup shape
/// and the ladder stages it adds. Its name is the entry point's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Variant {
    pub reduce: Reduce,
    pub wg: (u32, u32),
    pub stages: u32,
}

impl Variant {
    pub const fn floor(reduce: Reduce, wg: (u32, u32)) -> Variant {
        Variant {
            reduce,
            wg,
            stages: stage::NONE,
        }
    }

    pub const fn with(self, stages: u32) -> Variant {
        Variant { stages, ..self }
    }

    /// `floor_<reduction>_w<X>x<Y>`, then `_` and the stages' letters
    /// ([`stage::ALL`]) when it has some.
    pub fn name(&self) -> String {
        let mut name = format!("floor_{}_w{}x{}", self.reduce.label(), self.wg.0, self.wg.1);
        if self.stages != stage::NONE {
            name.push('_');
            for (bit, letter) in stage::ALL {
                if self.stages & bit != 0 {
                    name.push_str(letter);
                }
            }
        }
        name
    }

    pub fn has(&self, bit: u32) -> bool {
        self.stages & bit != 0
    }

    /// The WGSL template, under `kernels/`: the plain entry, the one with
    /// the statistics' workgroup sums, or a tiled one.
    pub fn template(&self) -> &'static str {
        if self.has(stage::SHARPEN) {
            "sharpen.wgsl"
        } else if self.has(stage::DENOISE) {
            "denoise.wgsl"
        } else if self.has(stage::STATS) {
            "ladder.wgsl"
        } else {
            "floor.wgsl"
        }
    }

    /// The halo in blocks around a tiled kernel's workgroup (the blocks it
    /// computes but does not write): one block a side for the sharpening's
    /// one pixel; for the denoise one block across (2 pixels, 2 chroma
    /// cells) and two down (2 chroma rows).
    pub fn halo(&self) -> (u32, u32) {
        if self.has(stage::SHARPEN) {
            (1, 1)
        } else if self.has(stage::DENOISE) {
            (1, 2)
        } else {
            (0, 0)
        }
    }

    /// The blocks a workgroup writes.
    pub fn interior(&self) -> (u32, u32) {
        let (hx, hy) = self.halo();
        (self.wg.0 - 2 * hx, self.wg.1 - 2 * hy)
    }

    /// Whether the build zeroes the kernel's workgroup memory (the plain
    /// entry has none; the others zero what they need themselves).
    pub fn zero_workgroup_memory(&self) -> bool {
        self.template() == "floor.wgsl"
    }

    /// Whether the kernel uses subgroup operations.
    pub fn subgroups(&self) -> bool {
        false
    }

    /// The kernel constant's documentation line.
    pub fn doc(&self) -> String {
        format!(
            "Floor kernel: {} (factor {}), workgroup {}x{}, stages {:#x}.",
            self.reduce.label(),
            self.reduce.factor(),
            self.wg.0,
            self.wg.1,
            self.stages
        )
    }

    /// The variant's own constants, written ahead of its source.
    pub fn constants(&self) -> Vec<(&'static str, i64)> {
        let (hx, hy) = self.halo();
        vec![
            ("FACTOR", i64::from(self.reduce.factor())),
            ("REDUCE", i64::from(self.reduce.code())),
            ("WG_X", i64::from(self.wg.0)),
            ("WG_Y", i64::from(self.wg.1)),
            ("STAGES", i64::from(self.stages)),
            ("SUM_SCALE", i64::from(self.reduce.sum_scale())),
            ("HALO_X", i64::from(hx)),
            ("HALO_Y", i64::from(hy)),
            // The statistics' zones one workgroup can touch: a zone is at
            // least 20 blocks wide and 30 high at every size.
            ("LZX", i64::from(self.wg.0 / 16 + 2)),
            ("LZY", i64::from(self.wg.1 / 16 + 2)),
        ]
    }
}

/// The workgroup shapes every reduction's floor is built with.
pub const WORKGROUPS: [(u32, u32); 3] = [(64, 1), (16, 4), (8, 8)];

/// Each reduction's fastest floor shape (the sweep of 2026-11-19): the
/// ladder's untiled kernels use it.
pub const fn ladder_shape(reduce: Reduce) -> (u32, u32) {
    match reduce {
        Reduce::Bilinear | Reduce::Bin2Centred | Reduce::Block4 => (8, 8),
        Reduce::Bin2 | Reduce::Mean3 | Reduce::Cell3 => (64, 1),
    }
}

/// The tiled kernels' workgroup.
pub const TILE_SHAPE: (u32, u32) = (16, 16);

/// The ladder's stage sets: each stage alone, then with the statistics
/// (mandatory in a proposed level), then the levels on trial.
pub const LADDER: [u32; 15] = [
    stage::STATS,
    stage::DPC,
    stage::TEMPORAL,
    stage::SHARPEN,
    stage::DENOISE,
    stage::STATS | stage::DPC,
    stage::STATS | stage::TEMPORAL,
    stage::STATS | stage::SHARPEN,
    stage::STATS | stage::DENOISE,
    stage::STATS | stage::DPC | stage::TEMPORAL,
    stage::STATS | stage::DPC | stage::SHARPEN,
    stage::STATS | stage::DPC | stage::DENOISE,
    stage::STATS | stage::DPC | stage::TEMPORAL | stage::SHARPEN,
    stage::STATS | stage::DPC | stage::TEMPORAL | stage::DENOISE,
    stage::DPC | stage::TEMPORAL,
];

/// Every variant the build compiles: each reduction's floor in every shape,
/// its ladder sets, and the tiled kernels' plain partners (for the
/// statistics every second frame).
pub fn variants() -> Vec<Variant> {
    let mut out = Vec::new();
    for reduce in Reduce::ALL {
        for wg in WORKGROUPS {
            out.push(Variant::floor(reduce, wg));
        }
        for stages in LADDER {
            let tiled = stages & stage::TILED != 0;
            let wg = if tiled {
                TILE_SHAPE
            } else {
                ladder_shape(reduce)
            };
            let v = Variant::floor(reduce, wg).with(stages);
            out.push(v);
            // The same kernel without the statistics, for the sets that
            // take them every second frame.
            if stages & stage::STATS != 0 {
                let partner = v.with(stages & !stage::STATS);
                if !out.contains(&partner) && !LADDER.contains(&partner.stages) {
                    out.push(partner);
                }
            }
        }
    }
    out
}

/// The Y′CbCr rows (BT.709, limited range, 8-bit codes) on 10-bit R′G′B′
/// codes: Y′ in Q[`Y_SHIFT`], Cb and Cr in Q[`Y_SHIFT`] per code (applied to
/// a 2x2 cell's sum of four, hence [`C_SHIFT`]).
pub fn ycbcr_rows() -> [[i32; 3]; 3] {
    let (kr, kb) = (0.2126f64, 0.0722f64);
    let kg = 1.0 - kr - kb;
    let one = f64::from(1u32 << Y_SHIFT) / f64::from(TONE_MAX);
    let (ys, cs) = (219.0 * one, 224.0 * one);
    let (cb, cr) = (2.0 * (1.0 - kb), 2.0 * (1.0 - kr));
    let q = |v: f64| v.round() as i32;
    [
        [q(kr * ys), q(kg * ys), q(kb * ys)],
        [q(-kr / cb * cs), q(-kg / cb * cs), q((1.0 - kb) / cb * cs)],
        [q((1.0 - kr) / cr * cs), q(-kg / cr * cs), q(-kb / cr * cs)],
    ]
}

/// The rounding offsets of the Y′ row (16 + ½) and of the chroma rows
/// (128 + ½), in their fixed points.
pub const Y_OFFSET: i32 = (16 << Y_SHIFT) + (1 << (Y_SHIFT - 1));
pub const C_OFFSET: i32 = (128 << C_SHIFT) + (1 << (C_SHIFT - 1));

/// The shared constants as (name, value, signed).
pub fn wgsl_constants() -> Vec<(&'static str, i64, bool)> {
    let rows = ycbcr_rows();
    let mut out = vec![
        ("LIN_MAX", i64::from(LIN_MAX), true),
        ("MATRIX_SHIFT", i64::from(MATRIX_SHIFT), false),
        ("Y_SHIFT", i64::from(Y_SHIFT), false),
        ("C_SHIFT", i64::from(C_SHIFT), false),
        ("Y_OFFSET", i64::from(Y_OFFSET), true),
        ("C_OFFSET", i64::from(C_OFFSET), true),
        ("BLOCK_W", i64::from(BLOCK_W), false),
        ("BLOCK_H", i64::from(BLOCK_H), false),
        ("BLACK", i64::from(BLACK), true),
        ("RAW_WIDTH_PX", 3856, false),
        ("DEFECT_ROW_WORDS", i64::from(DEFECT_ROW_WORDS), false),
        ("STAGE_STATS", i64::from(stage::STATS), false),
        ("STAGE_DPC", i64::from(stage::DPC), false),
        ("STAGE_TEMPORAL", i64::from(stage::TEMPORAL), false),
        ("STAGE_SHARPEN", i64::from(stage::SHARPEN), false),
        ("STAGE_DENOISE", i64::from(stage::DENOISE), false),
        ("FLAG_HISTORY", i64::from(flag::HISTORY), false),
        ("TEMPORAL_K_LUMA", i64::from(TEMPORAL_K_LUMA), false),
        ("TEMPORAL_K_CHROMA", i64::from(TEMPORAL_K_CHROMA), false),
        ("SHARP_Q", i64::from(SHARP_Q), true),
        ("ZONES_X", i64::from(stats::ZONES_X), false),
        ("ZONES_Y", i64::from(stats::ZONES_Y), false),
        ("STATS_CLIPPED", i64::from(stats::CLIPPED), false),
        ("STATS_ZONES", i64::from(stats::ZONES), false),
        ("STATS_ZONE_WORDS", i64::from(stats::ZONE_WORDS), false),
        ("STATS_ZONE_CLIPPED", i64::from(stats::ZONE_CLIPPED), false),
        ("STATS_ZONE_MAX", i64::from(stats::ZONE_MAX), false),
        ("STATS_HIST", i64::from(stats::HIST), false),
        ("STATS_BINS", i64::from(stats::BINS), false),
        ("STATS_ROWS", i64::from(stats::ROWS), false),
        ("CLIP_LEVEL", i64::from(stats::CLIP_LEVEL), true),
        ("PRE_SHIFT", i64::from(stats::PRE_SHIFT), false),
        ("PEDESTAL", i64::from(stats::PEDESTAL), true),
        ("HIST_SHIFT", i64::from(stats::HIST_SHIFT), false),
        ("HIST_TOP", i64::from(stats::HIST_TOP), false),
        ("BIN_SHIFT", i64::from(stats::BIN_SHIFT), false),
        ("DPC_DISTANCE", i64::from(stats::DPC_DISTANCE), false),
        ("ACTIVE_X0", i64::from(stats::ACTIVE_X0), false),
        ("ACTIVE_X1", i64::from(stats::ACTIVE_X1), false),
    ];
    let names = [
        ["KY_R", "KY_G", "KY_B"],
        ["KCB_R", "KCB_G", "KCB_B"],
        ["KCR_R", "KCR_G", "KCR_B"],
    ];
    for (row, names) in rows.iter().zip(names) {
        for (&value, name) in row.iter().zip(names) {
            out.push((name, i64::from(value), true));
        }
    }
    out
}

/// The f32 constants (the denoise's): WGSL `const` lines, values in Rust's
/// shortest round-trip form, so the kernel's f32 equals the host's.
pub fn wgsl_float_text() -> String {
    let f = |v: f32| format!("{v:?}");
    let array = |name: &str, w: [f32; 25]| {
        let items: Vec<String> = w.iter().map(|&v| f(v)).collect();
        format!(
            "const {name}: array<f32, 25> = array<f32, 25>({});\n",
            items.join(", ")
        )
    };
    let mut out = String::new();
    out.push_str(&format!("const RANGE_K2: f32 = {};\n", f(RANGE_K2_F32)));
    out.push_str(&format!(
        "const VARIANCE_FLOOR: f32 = {};\n",
        f(VARIANCE_FLOOR)
    ));
    out.push_str(&array("W_LUMA", spatial_weights(DENOISE_LUMA_SIGMA)));
    out.push_str(&array("W_CHROMA", spatial_weights(DENOISE_CHROMA_SIGMA)));
    out
}

/// WGSL `const` lines for `constants` (i32 when signed, else u32).
pub fn wgsl_text(constants: &[(&str, i64, bool)]) -> String {
    let mut out = String::from("// ---- generated by build.rs from src/abi.rs ----\n");
    for (name, value, signed) in constants {
        let (ty, suffix) = if *signed { ("i32", "i") } else { ("u32", "u") };
        out.push_str(&format!("const {name}: {ty} = {value}{suffix};\n"));
    }
    out
}
