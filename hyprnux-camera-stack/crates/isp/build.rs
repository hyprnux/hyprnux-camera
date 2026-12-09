//! Compiles the ISP's kernels at build time, by the stack's shared rules
//! (`hyprnux-camera-stack-kernel-build`: every naga validation flag, push
//! constants, subgroup operations, SPIR-V 1.3, Restrict bounds checks except
//! on storage buffers, which the device's robust buffer access guards, the
//! Workgroup `ArrayStride` rewrite).
//!
//! The ISP pass (`crate::isp_pass`) runs S1-S4 once per sample into a
//! sensor plane in global memory, then S5 once per output into S5 planes,
//! then S6 once per cell into the back state copy, then S7-S8 per output
//! tile: `kernels/isp_plane.wgsl` over the modules of `kernels/sensor/`
//! (band copies of the histogram and counters), `isp_stats.wgsl` the
//! copies' sum into the slot, `isp_s5_reduce.wgsl` and `isp_s5_full.wgsl`
//! S5 per chunk, `isp_s6.wgsl` S6 per tile and `isp_tail.wgsl` S7-S8, over
//! the modules of `kernels/output/` and `kernels/isp/`. The sensor pass
//! (`crate::sensor_pass`) runs the first two alone.
//!
//! Each kernel is built once per specialization (`src/spec.rs`, included
//! here): the choices fixed for a stream (packing, defect correction,
//! statistics, S5's colour, output format, siting, temporal and spatial
//! filters) reach the WGSL as constants, so the driver folds every branch
//! on them. The shipped set ([`spec::shipped`]) is always built, printed
//! and capped at [`spec::SHIPPED_CAP`]; the other combinations
//! ([`spec::tests_only`]) are built with the `test-kernels` feature only.
//!
//! Every value the host and the kernels share (parameter words, table
//! headers, the statistics slot, the sizes, the output tile's workgroup
//! memory map) is defined once in `src/abi.rs`, included here: each kernel
//! starts with those values and the specialization codes as WGSL constants,
//! then its own (its workgroup memory's words, its specialization), and no
//! WGSL file declares one ([`abi::wgsl_constants`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_kernel_build as kernel_build;

#[allow(dead_code)]
#[path = "src/abi.rs"]
mod abi;

#[allow(dead_code)]
#[path = "src/spec.rs"]
mod spec;

fn main() -> Result<(), String> {
    let manifest_dir = PathBuf::from(env("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env("OUT_DIR")?);
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=src/abi.rs");
    println!("cargo:rerun-if-changed=src/spec.rs");
    let mut shared = abi::wgsl_constants();
    shared.extend(spec::wgsl_codes());
    let prelude = abi::wgsl_text(&shared);
    let prelude_path = out_dir.join("abi.wgsl");
    std::fs::write(&prelude_path, &prelude)
        .map_err(|error| format!("cannot write {}: {error}", prelude_path.display()))?;

    let shipped = spec::shipped();
    if shipped.len() > spec::SHIPPED_CAP {
        return Err(format!(
            "{} shipped kernels exceed the cap of {} (src/spec.rs)",
            shipped.len(),
            spec::SHIPPED_CAP
        ));
    }
    println!(
        "{} shipped kernels (cap {}):",
        shipped.len(),
        spec::SHIPPED_CAP
    );
    for kernel in &shipped {
        println!("  {}", kernel.name());
    }
    let mut specs = shipped;
    if std::env::var_os("CARGO_FEATURE_TEST_KERNELS").is_some() {
        let tests_only = spec::tests_only();
        println!(
            "{} tests-only kernels (feature test-kernels)",
            tests_only.len()
        );
        specs.extend(tests_only);
    }

    let root = manifest_dir.join("kernels");
    let mut assembled = BTreeMap::new();
    let mut kernels = Vec::with_capacity(specs.len());
    for kernel in &specs {
        let template = kernel.template();
        if !assembled.contains_key(template) {
            let source = kernel_build::assemble(&root, &root.join(template))?.source;
            assembled.insert(template, source);
        }
        let source = &assembled[template];
        kernels.push(isp_kernel(&root.join(template), &prelude, source, kernel)?);
    }
    kernel_build::write_table(
        &out_dir,
        "Kernel",
        &kernels,
        kernel_build::AllKernels::Always,
    )
}

/// One kernel: the shared prelude, the kernel's own constants, then its
/// template with `{{NAME}}` set.
fn isp_kernel(
    template: &Path,
    prelude: &str,
    source: &str,
    kernel: &spec::Kernel,
) -> Result<kernel_build::Compiled, String> {
    let name = kernel.name();
    let shown = format!("{} ({name})", template.display());
    let body = kernel_build::expand(source, &shown, &[("NAME", name.clone())])?;
    let own: Vec<(&str, u32)> = kernel
        .fmem_words()
        .map(|words| ("FMEM_WORDS", words))
        .into_iter()
        .collect();
    let source = format!(
        "{prelude}{}{}{body}",
        abi::wgsl_text(&own),
        spec::wgsl_text(kernel)
    );
    let mut compiled = kernel_build::compile(
        &source,
        &shown,
        &name,
        kernel_build::Options {
            subgroups: true,
            zero_workgroup_memory: false,
        },
    )?;
    compiled.doc = kernel.doc();
    Ok(compiled)
}

fn env(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|error| format!("{name}: {error}"))
}
