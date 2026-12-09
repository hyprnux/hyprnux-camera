//! The SPIR-V of the WGSL kernels under `kernels/`, compiled and validated by
//! `build.rs` (naga, all validation flags, Restrict bounds checks except on
//! storage buffers, which the device's robust buffer access guards).

use std::ffi::CString;

use crate::GpuError;

/// One compiled kernel.
#[derive(Debug, Clone, Copy)]
pub struct Kernel {
    /// The file stem under `kernels/`, which is also the compute entry point.
    pub name: &'static str,
    /// The SPIR-V words, as little-endian bytes.
    pub spirv: &'static [u8],
    /// The entry point's `@workgroup_size` (x, y, z), a constant in every
    /// kernel.
    pub workgroup_size: [u32; 3],
}

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));

impl Kernel {
    /// The SPIR-V words, aligned for `vkCreateShaderModule`.
    pub fn words(&self) -> Result<Vec<u32>, GpuError> {
        ash::util::read_spv(&mut std::io::Cursor::new(self.spirv)).map_err(|source| {
            GpuError::BadSpirv {
                name: self.name,
                source,
            }
        })
    }

    /// Invocations in one workgroup.
    pub fn invocations(&self) -> u64 {
        self.workgroup_size
            .iter()
            .map(|&size| u64::from(size))
            .product()
    }

    /// The entry point name for the pipeline.
    pub fn entry_point(&self) -> CString {
        // `build.rs` accepts only ASCII letters, digits and underscores in a
        // kernel name, so it holds no NUL byte.
        CString::new(self.name).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::process::{Command, Stdio};

    use super::*;

    /// Runs `spirv-val` for Vulkan 1.3 on `spirv`; `None` when the validator
    /// is not installed.
    fn spirv_val(spirv: &[u8]) -> Option<bool> {
        let mut child = Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .ok()?;
        child.stdin.take().unwrap().write_all(spirv).unwrap();
        let output = child.wait_with_output().unwrap();
        if !output.status.success() {
            eprintln!("{}", String::from_utf8_lossy(&output.stdout));
            eprintln!("{}", String::from_utf8_lossy(&output.stderr));
        }
        Some(output.status.success())
    }

    #[test]
    fn every_kernel_passes_spirv_val() {
        assert!(!ALL.is_empty());
        for kernel in ALL {
            match spirv_val(kernel.spirv) {
                Some(valid) => assert!(valid, "{} fails spirv-val", kernel.name),
                None => {
                    eprintln!("skipped: spirv-val is not installed, no kernel was validated");
                    return;
                }
            }
            assert_eq!(kernel.words().unwrap().first(), Some(&0x0723_0203));
        }
    }

    /// The validator check is live: a module whose id bound is cut to 1 must
    /// be refused.
    #[test]
    fn spirv_val_refuses_a_broken_module() {
        let mut broken = LINE_SUMS.spirv.to_vec();
        broken[12..16].copy_from_slice(&1u32.to_le_bytes());
        assert_ne!(broken.as_slice(), LINE_SUMS.spirv);
        match spirv_val(&broken) {
            Some(valid) => assert!(!valid, "spirv-val accepted a broken module"),
            None => eprintln!("skipped: spirv-val is not installed"),
        }
    }

    #[test]
    fn entry_points_carry_the_kernel_name() {
        assert_eq!(LINE_SUMS.entry_point().as_bytes(), b"line_sums");
        assert_eq!(STAMP_LINES.entry_point().as_bytes(), b"stamp_lines");
        assert_eq!(LCG_CHAIN.entry_point().as_bytes(), b"lcg_chain");
        assert_eq!(COPY_WORDS.entry_point().as_bytes(), b"copy_words");
        assert_eq!(ALL.len(), 4);
    }

    #[test]
    fn workgroup_sizes_come_from_the_wgsl() {
        assert_eq!(LINE_SUMS.workgroup_size, [256, 1, 1]);
        assert_eq!(STAMP_LINES.workgroup_size, [64, 1, 1]);
        assert_eq!(LCG_CHAIN.workgroup_size, [64, 1, 1]);
        assert_eq!(COPY_WORDS.workgroup_size, [256, 1, 1]);
        assert_eq!(LINE_SUMS.invocations(), 256);
    }
}
