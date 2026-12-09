//! The SPIR-V of the ISP pass's kernels (`crate::isp_pass`), compiled and
//! validated by `build.rs` once per specialization ([`crate::spec`]): the
//! plane kernel (S1-S4), the statistics sum, S5 per entry point, the sense
//! pass and its fix-up, S6 and the S7-S8 tail. The sensor pass
//! (`crate::sensor_pass`) runs the first two alone ([`sensor_kernels`]).
//!
//! A stream picks its kernels here, from its front, layout, plan and
//! configuration ([`pass_specs`] of [`plane_spec`], [`s5_spec`],
//! [`s6_spec`], [`tail_spec`]), and gets a
//! pipeline for those only; a specialization this build does not carry (a
//! tests-only one without the `test-kernels` feature) is a [`NotBuilt`]
//! error before any pipeline exists.
//!
//! The tests check the generated SPIR-V with spirv-val, that the values
//! the host and the kernels share have one definition (`build.rs` writes
//! [`crate::abi`] and the specialization codes into every kernel as WGSL
//! constants, and no WGSL file declares one of them), and that no kernel
//! can read a word its stream fixes.

use hyprnux_camera_stack_gpu::Kernel;

use crate::isp_pass::Front;
use crate::layout::{Channel, Packing, RawLayout};
use crate::output::OutputFormat;
use crate::params::SensorConfig;
use crate::plan::{EntryPoint, Plan};
use crate::spec;
use crate::stream::{ChromaSiting, StreamConfig, TemporalVariant};

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

/// The sizes built into the kernels, which the host checks every plan
/// against before it creates a pipeline.
pub use crate::abi::size::{
    CHUNK_OUTPUTS, COPY_CAP, COPY_WORDS, E_MAX, MAX_TAPS, REDUCE_CELLS, ROWS_CAP, TILE_SAMPLES,
};

/// A specialization this build does not carry.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "kernel {0} is not in this build: a tests-only specialization (the isp crate's \
     test-kernels feature builds it)"
)]
pub struct NotBuilt(pub String);

/// The built kernel of `spec`.
pub fn kernel(spec: &spec::Kernel) -> Result<Kernel, NotBuilt> {
    let name = spec.name();
    ALL.iter()
        .find(|kernel| kernel.name == name)
        .copied()
        .ok_or(NotBuilt(name))
}

/// The plane kernel's specialization for a stream: its layout's packing
/// and channel layout, its defect correction (static only with a map
/// bound), and its statistics with the plan's phase sums.
pub fn plane_spec(
    layout: &RawLayout,
    plan: &Plan,
    config: &SensorConfig,
    has_map: bool,
) -> spec::Plane {
    let packing = match layout.packing() {
        Packing::Raw8 => spec::Packing::Raw8,
        Packing::Csi2Raw10 => spec::Packing::Raw10,
        Packing::Csi2Raw12 => spec::Packing::Raw12,
        Packing::Unpacked16 => spec::Packing::U16,
    };
    let cfa = layout.cfa();
    let stats_cfa = if cfa.is_mono() {
        spec::Cfa::Mono
    } else if matches!(cfa.channel(0), Some(Channel::Gr | Channel::Gb)) {
        spec::Cfa::GreenDiagonal
    } else {
        spec::Cfa::GreenAnti
    };
    spec::Plane {
        packing,
        dpc_static: config.dpc_static && has_map,
        dpc_dynamic: config.dpc_dynamic,
        stats: config.stats.then_some(spec::Stats {
            cfa: stats_cfa,
            phase_sums: plan.window.phase_sums,
        }),
    }
}

/// S5's specialization for a stream: the plan's entry point, mono for a
/// mono sensor, and by demosaic the quad blend on a 4-cell sensor whose
/// stream sets its levels.
pub fn s5_spec(layout: &RawLayout, entry: EntryPoint, config: &StreamConfig) -> spec::S5 {
    let mono = layout.cfa().is_mono();
    let colour = if mono {
        spec::Colour::Mono
    } else {
        spec::Colour::Bayer
    };
    match entry {
        EntryPoint::IspReduce => spec::S5::Reduce(colour),
        EntryPoint::IspFull => {
            let blend = layout.quad().is_some()
                && config.demosaic.quad_blend.is_some_and(|(_, hi)| hi > 0.0);
            if !mono && blend {
                spec::S5::Full(spec::Colour::QuadBlend)
            } else {
                spec::S5::Full(colour)
            }
        }
    }
}

/// S6's specialization for a stream: off, or its motion test.
pub fn s6_spec(config: &StreamConfig) -> spec::Temporal {
    match (config.temporal, config.temporal_variant) {
        (false, _) => spec::Temporal::Off,
        (true, TemporalVariant::Doc) => spec::Temporal::Doc,
        (true, TemporalVariant::Local3x3) => spec::Temporal::Local3x3,
    }
}

/// The tail's specialization for a stream: its output format and siting,
/// S7's filters.
pub fn tail_spec(config: &StreamConfig) -> spec::Tail {
    spec::Tail {
        format: match config.format {
            OutputFormat::Nv12 => spec::Format::Nv12,
            OutputFormat::I420 => spec::Format::I420,
            OutputFormat::Bgra => spec::Format::Bgra,
            OutputFormat::Yuy2 => spec::Format::Yuy2,
            OutputFormat::P010 => spec::Format::P010,
        },
        siting: match config.colorimetry.siting {
            ChromaSiting::Left => spec::Siting::Left,
            ChromaSiting::Centre => spec::Siting::Centre,
        },
        spatial_luma: config.spatial.luma,
        spatial_chroma: config.spatial.chroma,
    }
}

/// The sensor domain's kernels in the order they run (the index a
/// program's `Step::Kernel` names): the plane kernel, then the statistics
/// sum when the stream has statistics.
pub fn sensor_kernels(plane: spec::Plane) -> Result<Vec<Kernel>, NotBuilt> {
    let mut kernels = vec![kernel(&spec::Kernel::Plane(plane))?];
    if plane.stats.is_some() {
        kernels.push(kernel(&spec::Kernel::Stats)?);
    }
    Ok(kernels)
}

/// The ISP pass's kernels in the order it holds them (the index a
/// program's `Step::Kernel` names): the front's, then S6 and the tail
/// (always the pass's last two). The passes' front is the plane kernel,
/// the statistics sum when the stream has statistics, then S5; the sense
/// front is the sense pass, its fix-up, then the statistics sum when the
/// stream has statistics.
pub fn pass_specs(
    front: Front,
    plane: spec::Plane,
    s5: spec::S5,
    s6: spec::Temporal,
    tail: spec::Tail,
) -> Vec<spec::Kernel> {
    let stats = plane.stats.map(|_| spec::Kernel::Stats);
    let mut specs: Vec<spec::Kernel> = match front {
        Front::Passes => [spec::Kernel::Plane(plane)]
            .into_iter()
            .chain(stats)
            .chain([spec::Kernel::S5(s5)])
            .collect(),
        Front::Sense => [
            spec::Kernel::Sense { fix_up: false },
            spec::Kernel::Sense { fix_up: true },
        ]
        .into_iter()
        .chain(stats)
        .collect(),
    };
    specs.push(spec::Kernel::S6(s6));
    specs.push(spec::Kernel::Tail(tail));
    specs
}

/// The built kernels of `specs`, in order.
pub fn pass_kernels(specs: &[spec::Kernel]) -> Result<Vec<Kernel>, NotBuilt> {
    specs.iter().map(kernel).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use hyprnux_camera_stack_kernel_build::spirv_val;

    use super::*;
    use crate::abi;
    use crate::plan::WORKGROUP_INVOCATIONS;

    /// The kernels this build carries: the shipped set, and the tests-only
    /// set with the `test-kernels` feature.
    fn built() -> Vec<spec::Kernel> {
        let mut specs = spec::shipped();
        if cfg!(feature = "test-kernels") {
            specs.extend(spec::tests_only());
        }
        specs
    }

    #[test]
    fn every_kernel_passes_spirv_val() {
        assert_eq!(ALL.len(), built().len());
        for kernel in ALL {
            assert_eq!(kernel.words().unwrap().first(), Some(&0x0723_0203));
            match spirv_val(kernel.spirv) {
                Some(verdict) => {
                    if let Err(message) = verdict {
                        panic!("{} fails spirv-val: {message}", kernel.name);
                    }
                }
                None => {
                    eprintln!("skipped: spirv-val is not installed, no kernel was validated");
                    return;
                }
            }
        }
    }

    /// The built kernels are the specializations, one name each, in order,
    /// each found by its spec; the shipped set is within its cap and the
    /// tests-only set is every other valid combination.
    #[test]
    fn every_specialization_is_one_kernel() {
        let specs = built();
        let names: Vec<String> = specs.iter().map(spec::Kernel::name).collect();
        let unique: std::collections::BTreeSet<&String> = names.iter().collect();
        assert_eq!(
            unique.len(),
            names.len(),
            "two specializations share a name"
        );
        for (kernel, (spec, name)) in ALL.iter().zip(specs.iter().zip(&names)) {
            assert_eq!(kernel.name, name.as_str());
            assert_eq!(kernel.workgroup_size, [WORKGROUP_INVOCATIONS, 1, 1]);
            assert_eq!(super::kernel(spec).unwrap().name, kernel.name);
        }
        let shipped = spec::shipped();
        assert!(shipped.len() <= spec::SHIPPED_CAP);
        let every = spec::every();
        assert!(shipped.iter().all(|kernel| every.contains(kernel)));
        assert_eq!(spec::tests_only().len() + shipped.len(), every.len());
        if !cfg!(feature = "test-kernels") {
            let missing = spec::tests_only()[0];
            assert_eq!(
                super::kernel(&missing).err(),
                Some(NotBuilt(missing.name()))
            );
        }
    }

    /// A 2x2 Bayer sensor of 2000x1500 in `cfa`, no 4-cell grid:
    /// 10 bits, or 8 in 8-bit samples (black 64 scaled to 16, the clip
    /// margin of 4 DN to 1).
    fn bayer(packing: Packing, cfa: crate::layout::Cfa) -> RawLayout {
        use crate::layout::{LayoutSpec, Rect};
        let stride = u32::try_from(packing.line_bytes(2000).next_multiple_of(64)).unwrap();
        let (bit_depth, black, white, clip_margin) = match packing {
            Packing::Raw8 => (8, 16, 255, 1),
            _ => (10, 64, 1023, 4),
        };
        RawLayout::new(LayoutSpec {
            width: 2000,
            height: 1500,
            stride,
            packing,
            bit_depth,
            cfa,
            quad: None,
            black: [black; 4],
            white,
            clip_margin,
            active: Rect {
                x: 0,
                y: 0,
                width: 2000,
                height: 1500,
            },
        })
        .unwrap()
    }

    /// The streams of the design's scope (the OV08X40, CSI-2 RAW10 or
    /// unpacked 16-bit, at its three sizes, primary or secondary, any
    /// output format, temporal on or off, the default configuration
    /// otherwise with the YAML's map; and a 2x2 Bayer sensor of either
    /// green order, at 10 bits or, in each of the four orders,
    /// at 8) run only shipped kernels, and run each of them.
    #[test]
    fn the_sensors_streams_need_only_shipped_kernels() {
        use crate::layout::{ov08x40, Cfa};
        use crate::plan::PlanRequest;
        use crate::quad_field::stream_plan;
        let shipped = spec::shipped();
        let mut used = Vec::new();
        let mut layouts = Vec::new();
        let small = || vec![(640, 480), (1280, 960), (2000, 1500)];
        for (packing, stride) in [(Packing::Csi2Raw10, 4864), (Packing::Unpacked16, 7744)] {
            let sizes = vec![(1280, 720), (1920, 1080), (3852, 2176)];
            layouts.push((ov08x40(packing, stride).unwrap(), sizes));
            for cfa in [Cfa::Bggr, Cfa::Grbg] {
                layouts.push((bayer(packing, cfa), small()));
            }
        }
        for cfa in [Cfa::Bggr, Cfa::Gbrg, Cfa::Grbg, Cfa::Rggb] {
            layouts.push((bayer(Packing::Raw8, cfa), small()));
        }
        for (layout, sizes) in layouts {
            for (w, h) in sizes {
                for stats in [true, false] {
                    let sensor = SensorConfig {
                        stats,
                        ..SensorConfig::default()
                    };
                    let plan =
                        stream_plan(&layout, &PlanRequest::new(w, h), &sensor, true).unwrap();
                    let formats = [
                        OutputFormat::Nv12,
                        OutputFormat::I420,
                        OutputFormat::Bgra,
                        OutputFormat::Yuy2,
                        OutputFormat::P010,
                    ];
                    let configs = formats.into_iter().flat_map(|format| {
                        [true, false].map(|temporal| StreamConfig {
                            format,
                            temporal,
                            ..StreamConfig::default()
                        })
                    });
                    for config in configs {
                        let (front, _) = crate::isp_pass::front_of(&layout, &plan, &sensor, true);
                        let specs = pass_specs(
                            front,
                            plane_spec(&layout, &plan, &sensor, true),
                            s5_spec(&layout, plan.entry, &config),
                            s6_spec(&config),
                            tail_spec(&config),
                        );
                        for spec in specs {
                            assert!(shipped.contains(&spec), "{} is not shipped", spec.name());
                            if !used.contains(&spec) {
                                used.push(spec);
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(used.len(), shipped.len(), "a shipped kernel no stream runs");
    }

    /// Every `const NAME: u32 = Nu;` line of a WGSL text.
    fn constants_of(source: &str) -> BTreeMap<String, u32> {
        source
            .lines()
            .filter_map(|line| {
                let rest = line.trim().strip_prefix("const ")?;
                let (name, value) = rest.split_once(": u32 = ")?;
                let value = value.strip_suffix("u;")?.parse().ok()?;
                Some((name.to_string(), value))
            })
            .collect()
    }

    /// Every WGSL source of the crate, by path.
    fn wgsl_sources() -> Vec<(String, String)> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
        let mut dirs = vec![root.clone()];
        let mut sources = Vec::new();
        while let Some(dir) = dirs.pop() {
            for entry in std::fs::read_dir(&dir).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    dirs.push(path);
                } else if path.extension().is_some_and(|e| e == "wgsl") {
                    let text = std::fs::read_to_string(&path).unwrap();
                    let shown = path.strip_prefix(&root).unwrap().display().to_string();
                    sources.push((shown, text));
                }
            }
        }
        assert!(sources.len() > 10);
        sources
    }

    /// The constants every kernel starts with: crate::abi's and the
    /// specialization codes.
    fn shared_constants() -> Vec<(&'static str, u32)> {
        let mut shared = abi::wgsl_constants();
        shared.extend(spec::wgsl_codes());
        shared
    }

    /// The constants build.rs wrote into the kernels are crate::abi's and
    /// crate::spec's, each name once.
    #[test]
    fn the_kernels_get_the_abi_constants() {
        let generated = constants_of(include_str!(concat!(env!("OUT_DIR"), "/abi.wgsl")));
        let shared = shared_constants();
        let expected: BTreeMap<String, u32> = shared
            .iter()
            .map(|&(name, value)| (name.to_string(), value))
            .collect();
        assert_eq!(expected.len(), shared.len(), "a WGSL name is given twice");
        assert_eq!(generated, expected);
    }

    /// No WGSL file declares a value crate::abi or crate::spec defines (nor
    /// the per-kernel FMEM_WORDS and SPEC_ constants): every offset and
    /// every choice is written once, in Rust.
    #[test]
    fn no_wgsl_file_redefines_an_abi_value() {
        let mut names: Vec<&str> = shared_constants().iter().map(|&(name, _)| name).collect();
        names.push("FMEM_WORDS");
        for kernel in spec::every() {
            for (name, _) in kernel.constants() {
                if !names.contains(&name) {
                    names.push(name);
                }
            }
        }
        for (path, text) in wgsl_sources() {
            for line in text.lines() {
                let line = line.trim();
                for keyword in [
                    "const ",
                    "override ",
                    "var<private> ",
                    "var<workgroup> ",
                    "fn ",
                ] {
                    let Some(rest) = line.strip_prefix(keyword) else {
                        continue;
                    };
                    let declared: String = rest
                        .chars()
                        .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                        .collect();
                    assert!(
                        !names.contains(&declared.as_str()),
                        "{path} declares {declared}, which crate::abi defines"
                    );
                }
            }
        }
    }

    /// No kernel can read a word or a bit its stream fixes (those are
    /// build-time specializations): the WGSL code never names one, and the
    /// constants given to it do not define one.
    #[test]
    fn no_kernel_reads_a_stream_fixed_word() {
        const FIXED: [&str; 16] = [
            "P_SPATIAL",
            "P_OUTPUT_FORMAT",
            "P_SITING",
            "PF_DPC_STATIC",
            "PF_DPC_DYNAMIC",
            "PF_PHASE_SUMS",
            "PF_STATS_SKIPPED",
            "TF_ON",
            "TF_LOCAL3X3",
            "SF_LUMA",
            "SF_CHROMA",
            "T_STATIC_MAP",
            "CH_MONO",
            "CH_GREEN_DIAGONAL",
            "POS_MONO",
            "POS_QUAD",
        ];
        let shared = shared_constants();
        for name in FIXED {
            assert!(
                shared.iter().all(|&(n, _)| n != name),
                "{name} is given to the kernels"
            );
        }
        for (path, text) in wgsl_sources() {
            for line in text.lines() {
                let code = line.split("//").next().unwrap_or("");
                let words = code.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'));
                for word in words {
                    assert!(!FIXED.contains(&word), "{path} reads {word}");
                }
            }
        }
    }

    /// The workgroup memory map of the output tile: its rules hold (also a
    /// build-time assertion), every offset the WGSL reads is a region's,
    /// and the constants given to the WGSL are the map's.
    #[test]
    fn the_fmem_map_is_the_one_the_kernels_read() {
        use abi::fmem;
        assert_eq!(fmem::check(), Ok(()));
        let constants: BTreeMap<&str, u32> = abi::wgsl_constants().into_iter().collect();
        for region in fmem::REGIONS {
            let name = match region.name {
                "REDUCE_SCRATCH" | "FULL_SCRATCH" => "M_SCRATCH".to_string(),
                other => format!("M_{other}"),
            };
            assert_eq!(constants.get(name.as_str()), Some(&region.at), "{name}");
        }
        // Every M_ name a WGSL file reads is one of the map's offsets.
        let offsets: Vec<&str> = constants
            .keys()
            .copied()
            .filter(|n| n.starts_with("M_"))
            .collect();
        for (path, text) in wgsl_sources() {
            let code: String = text
                .lines()
                .map(|line| line.split("//").next().unwrap_or(""))
                .collect::<Vec<_>>()
                .join("\n");
            let mut rest = code.as_str();
            while let Some(at) = rest.find("M_") {
                let before = rest[..at].chars().last();
                let word: String = rest[at..]
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect();
                rest = &rest[at + 2..];
                if before.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_') {
                    continue;
                }
                assert!(
                    offsets.contains(&word.as_str()),
                    "{path} reads {word}, not in the map"
                );
            }
        }
        // The S5 tile the host cuts its chunks in is the one the map is
        // laid out for.
        assert_eq!(crate::isp_pass::OWN_WIDTH, fmem::OWN_W);
        assert_eq!(crate::isp_pass::OWN_HEIGHT, fmem::OWN_H);
    }

    /// The plane flags: the kernels' mark is free (no plane flag uses bit
    /// 7), the plane mask keeps every plane flag, and S3 encodes hot and
    /// cold as 1 and 2 shifted to the flag bits.
    #[test]
    fn the_plane_flags_leave_the_mark_free() {
        use abi::plane_flag as flag;
        let all_flags = flag::CORRUPT | flag::CLIPPED | flag::STATIC | flag::HOT | flag::COLD;
        assert_eq!(all_flags, flag::PLANE);
        assert_eq!(all_flags & flag::MARK, 0);
        assert_eq!(flag::HOT, 1 << 3);
        assert_eq!(flag::COLD, 2 << 3);
    }

    /// The counters' indices are their slot order, and the output header
    /// starts where the sensor header ends.
    #[test]
    fn the_slot_and_table_layouts_hold() {
        use crate::stats::Counter;
        for (i, counter) in Counter::ALL.iter().enumerate() {
            assert_eq!(counter.index(), i, "{counter:?}");
        }
        assert_eq!(abi::output_table::CHUNKS_X, abi::sensor_table::HEADER_WORDS);
        assert_eq!(
            abi::size::COPY_WORDS as usize,
            abi::slot::HISTOGRAM_WORDS + abi::slot::COUNTER_WORDS
        );
        assert_eq!(
            abi::slot::HISTOGRAM_WORDS,
            crate::tables::HISTOGRAM_BINS as usize
        );
    }
}
