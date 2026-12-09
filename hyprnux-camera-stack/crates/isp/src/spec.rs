//! The build-time specializations of the ISP's kernels: every choice fixed
//! for a stream is a typed value here, one type per kernel ([`Kernel`]),
//! and each kernel is built once per value it is shipped or tested with.
//!
//! - The plane kernel ([`Plane`]): S1's packing, the static and dynamic
//!   defect correction, and S4's statistics (none, or the channel layout
//!   they sum by and the optional per-phase sums).
//! - The statistics sum: one kernel.
//! - S5 ([`S5`]): the entry point (resampling of sensor quads, or the
//!   demosaic) and how it makes colour (mono, Bayer, the quad blend).
//! - S6 ([`Temporal`]): off, or its motion test.
//! - The tail ([`Tail`]): S7's spatial filters, S8's output format and
//!   chroma siting.
//!
//! `build.rs` includes this file. It builds [`shipped`] in every build and
//! [`tests_only`] (every other valid combination) with the crate's
//! `test-kernels` feature, and writes each kernel's choices into it as WGSL
//! constants ([`wgsl_text`], compared with the codes of [`wgsl_codes`]), so
//! no kernel branches at run time on a word fixed for its stream: the
//! driver folds those branches away. The host picks a stream's kernels by
//! the same types (`crate::kernels::plane_spec`, `s5_spec`, `s6_spec`,
//! `tail_spec`);
//! per-frame values stay in the parameter slot and the push constants.

use crate::abi;

/// S1's unpacking of the raw frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packing {
    Raw8,
    Raw10,
    Raw12,
    U16,
}

impl Packing {
    pub const ALL: [Packing; 4] = [Self::Raw8, Self::Raw10, Self::Raw12, Self::U16];

    fn name(self) -> &'static str {
        match self {
            Self::Raw8 => "raw8",
            Self::Raw10 => "raw10",
            Self::Raw12 => "raw12",
            Self::U16 => "u16",
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Raw8 => 0,
            Self::Raw10 => 1,
            Self::Raw12 => 2,
            Self::U16 => 3,
        }
    }
}

/// The channel layout S4 sums a 2x2 quad by: mono (the four samples), or
/// the greens on the main diagonal (GRBG, GBRG) or on the other (RGGB,
/// BGGR).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cfa {
    Mono,
    GreenDiagonal,
    GreenAnti,
}

impl Cfa {
    pub const ALL: [Cfa; 3] = [Self::Mono, Self::GreenDiagonal, Self::GreenAnti];

    fn name(self) -> &'static str {
        match self {
            Self::Mono => "mono",
            Self::GreenDiagonal => "gdiag",
            Self::GreenAnti => "ganti",
        }
    }
}

/// S4 on a stream: the channel layout, and the per-zone per-phase sums
/// (the online motif estimation; a 4-cell sensor only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stats {
    pub cfa: Cfa,
    pub phase_sums: bool,
}

/// The plane kernel: S1-S4 once per sample into the sensor plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plane {
    pub packing: Packing,
    /// S2 marks the static map's samples (a map is bound).
    pub dpc_static: bool,
    /// S3's dynamic test.
    pub dpc_dynamic: bool,
    /// S4, on the primary stream only; a frame of it may still skip S4
    /// (no free slot): that bit is per frame.
    pub stats: Option<Stats>,
}

/// How S5 makes R, G and B.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colour {
    /// One channel copied to the three.
    Mono,
    /// The Bayer reconstruction (the quads' channels, or the demosaic).
    Bayer,
    /// The demosaic blended toward the quad-level reconstruction in the
    /// dark (a 4-cell sensor with the stream's blend levels): `isp_full`
    /// only.
    QuadBlend,
}

impl Colour {
    fn name(self) -> &'static str {
        match self {
            Self::Mono => "mono",
            Self::Bayer => "bayer",
            Self::QuadBlend => "quad",
        }
    }
}

/// S5 per chunk into the S5 planes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum S5 {
    /// From the sensor quads (step at least 1.5): [`Colour::Mono`] or
    /// [`Colour::Bayer`].
    Reduce(Colour),
    /// By demosaic (step below 1.5).
    Full(Colour),
}

/// S8's output format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Nv12,
    I420,
    Bgra,
    Yuy2,
    P010,
}

impl Format {
    pub const ALL: [Format; 5] = [Self::Nv12, Self::I420, Self::Bgra, Self::Yuy2, Self::P010];

    fn name(self) -> &'static str {
        match self {
            Self::Nv12 => "nv12",
            Self::I420 => "i420",
            Self::Bgra => "bgra",
            Self::Yuy2 => "yuy2",
            Self::P010 => "p010",
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Nv12 => abi::format::NV12,
            Self::I420 => abi::format::I420,
            Self::Bgra => abi::format::BGRA,
            Self::Yuy2 => abi::format::YUY2,
            Self::P010 => abi::format::P010,
        }
    }
}

/// S8's chroma siting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Siting {
    Left,
    Centre,
}

impl Siting {
    fn code(self) -> u32 {
        match self {
            Self::Left => abi::siting::LEFT,
            Self::Centre => abi::siting::CENTRE,
        }
    }
}

/// S6 on a stream: off (the state still records each good frame), or on
/// with its motion test.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Temporal {
    Off,
    Doc,
    Local3x3,
}

impl Temporal {
    pub const ALL: [Temporal; 3] = [Self::Off, Self::Doc, Self::Local3x3];

    fn name(self) -> &'static str {
        match self {
            Self::Off => "notemporal",
            Self::Doc => "doc",
            Self::Local3x3 => "local3x3",
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Doc => 1,
            Self::Local3x3 => 2,
        }
    }
}

/// The tail: S7 and S8 per output tile.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tail {
    pub format: Format,
    pub siting: Siting,
    pub spatial_luma: bool,
    pub spatial_chroma: bool,
}

/// One kernel of the ISP pass, by its specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    Plane(Plane),
    Stats,
    S5(S5),
    S6(Temporal),
    Tail(Tail),
    /// The sense pass (the front of every stream it admits, in place of the
    /// plane pass and S5): S1, S2's black and clip and reduce at load's fold
    /// straight from CSI-2 RAW10 into the S5 planes, with S4; S3 as its
    /// fix-up, which folds again the cells S3 can change (`fix_up`).
    Sense {
        fix_up: bool,
    },
}

/// A WGSL constant's value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Value {
    U32(u32),
    Bool(bool),
}

const STATS_OFF: u32 = 0;
const STATS_MONO: u32 = 1;
const STATS_GREEN_DIAGONAL: u32 = 2;
const STATS_GREEN_ANTI: u32 = 3;
const COLOUR_MONO: u32 = 0;
const COLOUR_BAYER: u32 = 1;
const COLOUR_QUAD_BLEND: u32 = 2;

/// The codes the kernels compare their constants with, by WGSL name (each
/// value is defined here and nowhere else).
pub fn wgsl_codes() -> Vec<(&'static str, u32)> {
    vec![
        ("PACKING_RAW8", Packing::Raw8.code()),
        ("PACKING_RAW10", Packing::Raw10.code()),
        ("PACKING_RAW12", Packing::Raw12.code()),
        ("PACKING_U16", Packing::U16.code()),
        ("STATS_OFF", STATS_OFF),
        ("STATS_MONO", STATS_MONO),
        ("STATS_GREEN_DIAGONAL", STATS_GREEN_DIAGONAL),
        ("STATS_GREEN_ANTI", STATS_GREEN_ANTI),
        ("COLOUR_MONO", COLOUR_MONO),
        ("COLOUR_BAYER", COLOUR_BAYER),
        ("COLOUR_QUAD_BLEND", COLOUR_QUAD_BLEND),
        ("TEMPORAL_OFF", Temporal::Off.code()),
        ("TEMPORAL_DOC", Temporal::Doc.code()),
        ("TEMPORAL_LOCAL3X3", Temporal::Local3x3.code()),
    ]
}

impl Kernel {
    /// The kernel's name: its entry point and its Rust constant.
    pub fn name(&self) -> String {
        match self {
            Self::Plane(p) => {
                let dpc = match (p.dpc_static, p.dpc_dynamic) {
                    (true, true) => "dpc",
                    (true, false) => "static",
                    (false, true) => "dynamic",
                    (false, false) => "nodpc",
                };
                let stats = match p.stats {
                    None => "nostats".to_string(),
                    Some(s) => {
                        let phase = if s.phase_sums { "_phase" } else { "" };
                        format!("{}{phase}", s.cfa.name())
                    }
                };
                format!("isp_plane_{}_{dpc}_{stats}", p.packing.name())
            }
            Self::Stats => "isp_stats".to_string(),
            Self::S5(S5::Reduce(c)) => format!("isp_s5_reduce_{}", c.name()),
            Self::S5(S5::Full(c)) => format!("isp_s5_full_{}", c.name()),
            Self::S6(t) => format!("isp_s6_{}", t.name()),
            Self::Tail(t) => {
                let spatial = match (t.spatial_luma, t.spatial_chroma) {
                    (true, true) => "spatial",
                    (true, false) => "luma",
                    (false, true) => "chroma",
                    (false, false) => "nospatial",
                };
                let siting = match t.siting {
                    Siting::Left => "",
                    Siting::Centre => "_centre",
                };
                format!("isp_tail_{}_{spatial}{siting}", t.format.name())
            }
            Self::Sense { fix_up: false } => "isp_sense_raw10".to_string(),
            Self::Sense { fix_up: true } => "isp_sense_fix_raw10".to_string(),
        }
    }

    /// The kernel's entry file under `kernels/`.
    pub fn template(&self) -> &'static str {
        match self {
            Self::Plane(_) => "isp_plane.wgsl",
            Self::Stats => "isp_stats.wgsl",
            Self::S5(S5::Reduce(_)) => "isp_s5_reduce.wgsl",
            Self::S5(S5::Full(_)) => "isp_s5_full.wgsl",
            Self::S6(_) => "isp_s6.wgsl",
            Self::Tail(_) => "isp_tail.wgsl",
            Self::Sense { .. } => "isp_sense.wgsl",
        }
    }

    /// The words of the output tile's workgroup memory, for the kernels
    /// that have it.
    pub fn fmem_words(&self) -> Option<u32> {
        match self {
            Self::Plane(_) | Self::Stats | Self::Sense { .. } => None,
            Self::S5(S5::Reduce(_)) => Some(abi::fmem::S5_REDUCE_WORDS),
            Self::S5(S5::Full(_)) => Some(abi::fmem::S5_FULL_WORDS),
            Self::S6(Temporal::Local3x3) => Some(abi::fmem::S6_LOCAL_WORDS),
            Self::S6(_) => Some(abi::fmem::S6_WORDS),
            Self::Tail(_) => Some(abi::fmem::TAIL_WORDS),
        }
    }

    /// Whether the combination exists: S5's reduction has no quad blend.
    pub fn is_valid(&self) -> bool {
        !matches!(self, Self::S5(S5::Reduce(Colour::QuadBlend)))
    }

    /// The kernel's choices as WGSL constants.
    pub fn constants(&self) -> Vec<(&'static str, Value)> {
        use Value::{Bool, U32};
        match self {
            Self::Plane(p) => {
                let stats = match p.stats.map(|s| s.cfa) {
                    None => STATS_OFF,
                    Some(Cfa::Mono) => STATS_MONO,
                    Some(Cfa::GreenDiagonal) => STATS_GREEN_DIAGONAL,
                    Some(Cfa::GreenAnti) => STATS_GREEN_ANTI,
                };
                vec![
                    ("SPEC_PACKING", U32(p.packing.code())),
                    ("SPEC_DPC_STATIC", Bool(p.dpc_static)),
                    ("SPEC_DPC_DYNAMIC", Bool(p.dpc_dynamic)),
                    ("SPEC_STATS", U32(stats)),
                    (
                        "SPEC_PHASE_SUMS",
                        Bool(p.stats.is_some_and(|s| s.phase_sums)),
                    ),
                ]
            }
            Self::Stats => Vec::new(),
            Self::Sense { fix_up } => vec![("SPEC_FIX_UP", Bool(*fix_up))],
            Self::S5(S5::Reduce(c) | S5::Full(c)) => {
                let colour = match c {
                    Colour::Mono => COLOUR_MONO,
                    Colour::Bayer => COLOUR_BAYER,
                    Colour::QuadBlend => COLOUR_QUAD_BLEND,
                };
                vec![("SPEC_COLOUR", U32(colour))]
            }
            Self::S6(t) => vec![("SPEC_TEMPORAL", U32(t.code()))],
            Self::Tail(t) => vec![
                ("SPEC_FORMAT", U32(t.format.code())),
                ("SPEC_SITING", U32(t.siting.code())),
                ("SPEC_SPATIAL_LUMA", Bool(t.spatial_luma)),
                ("SPEC_SPATIAL_CHROMA", Bool(t.spatial_chroma)),
            ],
        }
    }

    /// One sentence on what the kernel does, for its Rust constant.
    pub fn doc(&self) -> String {
        let on = |b: bool| if b { "on" } else { "off" };
        match self {
            Self::Plane(p) => {
                let stats = match p.stats {
                    None => "no statistics".to_string(),
                    Some(s) => format!(
                        "statistics on a {:?} layout, phase sums {}",
                        s.cfa,
                        on(s.phase_sums)
                    ),
                };
                format!(
                    "The plane pass (S1-S4 once per sample into the sensor plane): {:?} input, \
                     static DPC {}, dynamic DPC {}, {stats}.",
                    p.packing,
                    on(p.dpc_static),
                    on(p.dpc_dynamic)
                )
            }
            Self::Stats => {
                "The statistics pass: the band copies of the histogram and counters into the slot."
                    .to_string()
            }
            Self::S5(S5::Reduce(c)) => {
                format!("S5 per chunk from the sensor quads (step at least 1.5), {c:?} colour.")
            }
            Self::S5(S5::Full(c)) => {
                format!("S5 per chunk by demosaic (step below 1.5), {c:?} colour.")
            }
            Self::S6(t) => format!(
                "S6 per 2x2 cell into the back state copy (values and ages in the state's \
                 format), temporal {t:?}."
            ),
            Self::Tail(t) => format!(
                "The tail (S7-S8 per output tile, from S6's back copy): {:?} output, {:?} \
                 siting, spatial luma {}, spatial chroma {}.",
                t.format,
                t.siting,
                on(t.spatial_luma),
                on(t.spatial_chroma)
            ),
            Self::Sense { fix_up: false } => {
                "The sense pass: CSI-2 RAW10 unpacked, black, clip, the motif and shading gains \
                 and reduce at load's fold straight into the S5 planes, one invocation per 2x2 \
                 cell, and the statistics of the cells its fix-up leaves; no defect correction."
                    .to_string()
            }
            Self::Sense { fix_up: true } => {
                "The sense pass's fix-up: the cells on the dynamic defect band and the listed \
                 cells whose window holds a mapped defect folded again, S3 on the way, over the \
                 sense pass's records, with their statistics."
                    .to_string()
            }
        }
    }
}

/// `kernel`'s constants as WGSL: `const NAME: u32 = Nu;` or
/// `const NAME: bool = b;` per constant.
pub fn wgsl_text(kernel: &Kernel) -> String {
    let mut out = format!("// ---- generated by build.rs: {} ----\n", kernel.name());
    for (name, value) in kernel.constants() {
        let line = match value {
            Value::U32(v) => format!("const {name}: u32 = {v}u;\n"),
            Value::Bool(b) => format!("const {name}: bool = {b};\n"),
        };
        out.push_str(&line);
    }
    out
}

/// The most kernels a build may ship ([`shipped`]). The design's target is
/// 10; the honest count for the OV08X40's streams is 16, each listed with
/// what would remove it in [`shipped`], a 2x2 Bayer sensor of either
/// green order adds 5 and its 8-bit capture 3 more.
pub const SHIPPED_CAP: usize = 24;

/// What a real stream in the design's scope runs: the OV08X40 (SGRBG10, a
/// 4-cell sensor, quad blend on, the YAML's defect correction with its
/// static map) at 1280x720, 1920x1080 (S5 by reduction) and 3852x2176 (by
/// demosaic), the primary stream with statistics and the secondary ones
/// without, temporal (the design's test) on or off (the camera's
/// `temporal` key), spatial filters on, left siting, any of the five
/// negotiable output formats:
///
/// - 4 plane kernels: the capture's packing (CSI-2 RAW10, or unpacked
///   16-bit, the measured default capture) times statistics on (primary,
///   with the per-phase sums the quad gain field is measured from:
///   [`crate::quad_field::stream_plan`]) or off (secondary). The RAW10 ones
///   run the full size only (the sense
///   front takes RAW10 at 1280x720 and 1080p); the 16-bit ones every size.
///   One capture packing would remove 2; secondary streams running the
///   statistics kernel with the per-frame bit clear would remove 2 more, at
///   the cost of S4's code in their pipeline.
/// - the statistics sum;
/// - S5: by reduction (Bayer; the 16-bit capture at 1280x720 and 1080p)
///   and by demosaic (quad blend);
/// - the sense pass and its fix-up (RAW10 at 1280x720 and 1080p; statistics
///   on or off is a per-frame bit there). A sense front that takes the
///   16-bit capture would remove S5 by reduction and, with the full size,
///   the 4 plane kernels' 2 RAW10 ones.
/// - S6 with the design's test (the same for every output format), and S6
///   off (the camera's `temporal = false`, which the daemon switches live
///   by a rebuild of the pass, TREATMENT.md step 12). Dropping the key
///   from the full pipeline would remove it.
/// - 5 tails, one per output format (a negotiated format selects it).
///
/// A sensor without the 4-cell grid (the ones described from
/// their driver, and the 2x2 Bayer sensors' files) adds:
///
/// - 4 plane kernels: either packing times statistics without phase sums
///   on either green order (GRBG/GBRG, RGGB/BGGR); its secondary streams
///   run the plane kernels without statistics above.
/// - S5 by demosaic without the quad blend.
/// - 3 plane kernels for a sensor that offers 8-bit codes only (unpacked
///   RAW8; its black is scaled to 16): statistics without phase sums on
///   either green order, or none.
pub fn shipped() -> Vec<Kernel> {
    let mut kernels = Vec::new();
    for packing in [Packing::Raw10, Packing::U16] {
        for stats in [
            Some(Stats {
                cfa: Cfa::GreenDiagonal,
                phase_sums: true,
            }),
            None,
            Some(Stats {
                cfa: Cfa::GreenDiagonal,
                phase_sums: false,
            }),
            Some(Stats {
                cfa: Cfa::GreenAnti,
                phase_sums: false,
            }),
        ] {
            kernels.push(Kernel::Plane(Plane {
                packing,
                dpc_static: true,
                dpc_dynamic: true,
                stats,
            }));
        }
    }
    for stats in [
        None,
        Some(Stats {
            cfa: Cfa::GreenDiagonal,
            phase_sums: false,
        }),
        Some(Stats {
            cfa: Cfa::GreenAnti,
            phase_sums: false,
        }),
    ] {
        kernels.push(Kernel::Plane(Plane {
            packing: Packing::Raw8,
            dpc_static: true,
            dpc_dynamic: true,
            stats,
        }));
    }
    kernels.push(Kernel::Stats);
    kernels.push(Kernel::S5(S5::Reduce(Colour::Bayer)));
    kernels.push(Kernel::S5(S5::Full(Colour::QuadBlend)));
    kernels.push(Kernel::S5(S5::Full(Colour::Bayer)));
    kernels.push(Kernel::Sense { fix_up: false });
    kernels.push(Kernel::Sense { fix_up: true });
    kernels.push(Kernel::S6(Temporal::Doc));
    kernels.push(Kernel::S6(Temporal::Off));
    for format in Format::ALL {
        kernels.push(Kernel::Tail(Tail {
            format,
            siting: Siting::Left,
            spatial_luma: true,
            spatial_chroma: true,
        }));
    }
    kernels
}

/// Every valid combination, shipped or not.
pub fn every() -> Vec<Kernel> {
    let bools = [true, false];
    let mut kernels = Vec::new();
    let mut stats = vec![None];
    for cfa in Cfa::ALL {
        for phase_sums in bools {
            stats.push(Some(Stats { cfa, phase_sums }));
        }
    }
    for packing in Packing::ALL {
        for dpc_static in bools {
            for dpc_dynamic in bools {
                for &stats in &stats {
                    kernels.push(Kernel::Plane(Plane {
                        packing,
                        dpc_static,
                        dpc_dynamic,
                        stats,
                    }));
                }
            }
        }
    }
    kernels.push(Kernel::Stats);
    for colour in [Colour::Mono, Colour::Bayer, Colour::QuadBlend] {
        kernels.push(Kernel::S5(S5::Reduce(colour)));
        kernels.push(Kernel::S5(S5::Full(colour)));
    }
    for temporal in Temporal::ALL {
        kernels.push(Kernel::S6(temporal));
    }
    for format in Format::ALL {
        for siting in [Siting::Left, Siting::Centre] {
            for spatial_luma in bools {
                for spatial_chroma in bools {
                    kernels.push(Kernel::Tail(Tail {
                        format,
                        siting,
                        spatial_luma,
                        spatial_chroma,
                    }));
                }
            }
        }
    }
    kernels.push(Kernel::Sense { fix_up: false });
    kernels.push(Kernel::Sense { fix_up: true });
    kernels.retain(Kernel::is_valid);
    kernels
}

/// The bench's and the tests' kernels: every valid combination that
/// [`shipped`] leaves out (the `test-kernels` feature builds them).
pub fn tests_only() -> Vec<Kernel> {
    let shipped = shipped();
    every()
        .into_iter()
        .filter(|kernel| !shipped.contains(kernel))
        .collect()
}
