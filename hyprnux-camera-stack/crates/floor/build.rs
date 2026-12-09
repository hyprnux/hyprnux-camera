//! Compiles the floor's kernels at build time, by the stack's shared rules
//! (`hyprnux-camera-stack-kernel-build`): each variant of `src/abi.rs`
//! ([`abi::variants`]) from its template under `kernels/`, with the shared
//! constants ([`abi::wgsl_constants`], [`abi::wgsl_float_text`]) and its
//! own (reduction, workgroup shape, ladder stages) written ahead of the
//! source, so the driver folds every branch on them.

use std::path::PathBuf;

use hyprnux_camera_stack_kernel_build as kernel_build;

#[allow(dead_code)]
#[path = "src/abi.rs"]
mod abi;

fn main() -> Result<(), String> {
    let manifest_dir = PathBuf::from(env("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env("OUT_DIR")?);
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-changed=src/abi.rs");
    let prelude = format!(
        "{}{}",
        abi::wgsl_text(&abi::wgsl_constants()),
        abi::wgsl_float_text()
    );
    let root = manifest_dir.join("kernels");
    let mut kernels = Vec::new();
    for variant in abi::variants() {
        let template = root.join(variant.template());
        let source = kernel_build::assemble(&root, &template)?.source;
        let name = variant.name();
        let shown = format!("{} ({name})", template.display());
        let body = kernel_build::expand(&source, &shown, &[("NAME", name.clone())])?;
        let own: Vec<(&str, i64, bool)> = variant
            .constants()
            .into_iter()
            .map(|(constant, value)| (constant, value, false))
            .collect();
        let source = format!("{prelude}{}{body}", abi::wgsl_text(&own));
        let mut compiled = kernel_build::compile(
            &source,
            &shown,
            &name,
            kernel_build::Options {
                subgroups: variant.subgroups(),
                zero_workgroup_memory: variant.zero_workgroup_memory(),
            },
        )?;
        compiled.doc = variant.doc();
        kernels.push(compiled);
    }
    kernel_build::write_table(
        &out_dir,
        "Kernel",
        &kernels,
        kernel_build::AllKernels::Always,
    )
}

fn env(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|error| format!("{name}: {error}"))
}
