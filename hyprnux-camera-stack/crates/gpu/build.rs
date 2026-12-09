//! Compiles every `kernels/*.wgsl` into validated SPIR-V at build time, by the
//! stack's shared rules (`hyprnux-camera-stack-kernel-build`: every naga
//! validation flag, push constants, SPIR-V 1.3, Restrict bounds checks except
//! on storage buffers, which the device's robust buffer access guards, the
//! Workgroup `ArrayStride` rewrite). A kernel is one file with one compute
//! entry point named after it; `OUT_DIR/kernels.rs` lists them for
//! `src/kernels.rs`, which runs spirv-val on each in its tests.

use std::path::PathBuf;

use hyprnux_camera_stack_kernel_build as kernel_build;

fn main() -> Result<(), String> {
    let manifest_dir = PathBuf::from(env("CARGO_MANIFEST_DIR")?);
    let out_dir = PathBuf::from(env("OUT_DIR")?);
    println!("cargo:rerun-if-changed=kernels");
    let mut kernels = Vec::new();
    for path in kernel_build::wgsl_files(&manifest_dir.join("kernels"))? {
        let name = kernel_build::kernel_name(&path)?;
        let shown = path.display().to_string();
        let source = std::fs::read_to_string(&path).map_err(|error| format!("{shown}: {error}"))?;
        let mut kernel =
            kernel_build::compile(&source, &shown, &name, kernel_build::Options::PLAIN)?;
        kernel.doc = format!("`kernels/{name}.wgsl`, entry point `{name}`.");
        kernels.push(kernel);
    }
    kernel_build::write_table(
        &out_dir,
        "Kernel",
        &kernels,
        kernel_build::AllKernels::TestsOnly,
    )
}

fn env(name: &str) -> Result<String, String> {
    std::env::var(name).map_err(|error| format!("{name}: {error}"))
}
