//! S1: a capture buffer reaches the first GPU pass with no copy,
//! proven line by line against the CPU.
//!
//! One full-size packed RAW10 frame (3856x2176, 4820 bytes a line, the
//! capture's SGRBG10P) lives in a sealed memfd. The line-sums kernel reads
//! it through each import the daemon's lane ladder can use, and every
//! line's three sums must equal the CPU's (`frame_line_sums`):
//!
//! - **dma-buf** (L0a, and the shape of an EXPBUF'd capture buffer, L0b's
//!   import side): a udmabuf over the memfd, `import_dma_buf`;
//! - **device mapping** (L0c of the paced fake): the memfd mapped for the
//!   device, `import_host_mapping`;
//! - **read-only mapping** (L0c of the real capture): a `BufferMapping`,
//!   the capture crate's read-only mapping type, here of the udmabuf
//!   (`DmaBuf::map_read_only`), through the same generic
//!   `import_host_mapping`. When the driver refuses the import of those
//!   pages, the refusal is printed: the ladder then goes on to L1. When it
//!   accepts, every line must be equal.
//!
//! Each lane runs three rounds, each on a new frame written by the CPU
//! through its normal path (a write-back for the udmabuf), so a lane that
//! only passes its first submission after the import fails.
//!
//! Runs only on the Intel GPU: it refuses to start unless VK_ICD_FILENAMES
//! names the Intel ICD alone, and it skips (printing why) without an Intel
//! render node or /dev/udmabuf.

#[cfg(test)]
mod capture_import {
    use std::path::Path;

    use hyprnux_camera_stack_gpu::{
        frame_line_sums, pack_csi2_raw10, ComputeDevice, FrameLayout, GpuError, ImportMemoryType,
        ImportedBuffer, LineSumsPass, Packing, RenderMinor, VulkanInstance,
    };
    use hyprnux_camera_stack_uapi::{store_fence, MappedMemfd, SealedMemfd, UdmabufDevice};

    const WIDTH: u32 = 3856;
    const HEIGHT: u32 = 2176;
    const STRIDE: u32 = 4820;
    const ROUNDS: u32 = 3;

    /// The Intel render node, or why the test cannot run.
    fn intel_render_minor() -> Result<RenderMinor, String> {
        let icd = std::env::var("VK_ICD_FILENAMES").unwrap_or_default();
        if icd != "/usr/share/vulkan/icd.d/intel_icd.json" {
            return Err(format!(
                "VK_ICD_FILENAMES is {icd:?}, not the Intel ICD alone"
            ));
        }
        let entries = std::fs::read_dir("/sys/class/drm").map_err(|e| e.to_string())?;
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let Some(minor) = name.strip_prefix("renderD") else {
                continue;
            };
            let vendor =
                std::fs::read_to_string(entry.path().join("device/vendor")).unwrap_or_default();
            if vendor.trim() == "0x8086" {
                let minor: i64 = minor.parse().map_err(|_| name.clone())?;
                return RenderMinor::new(minor).map_err(|e| e.to_string());
            }
        }
        Err("no Intel render node".into())
    }

    /// Frame `round`'s samples: a different 10-bit pattern each round.
    fn samples(round: u32, line: u32) -> Vec<u16> {
        (0..WIDTH)
            .map(|x| {
                let v = x
                    .wrapping_mul(2_654_435_761)
                    .wrapping_add(line.wrapping_mul(40_503))
                    .wrapping_add(round.wrapping_mul(97_531));
                (v >> 13) as u16 & 0x3ff
            })
            .collect()
    }

    /// Writes frame `round` into the memfd through the producer's normal
    /// path (lines packed, then written back for a non-snooping reader),
    /// and returns the frame's bytes for the CPU reference.
    fn write_frame(mapped: &mut MappedMemfd, round: u32) -> Vec<u8> {
        let frame = (STRIDE * HEIGHT) as usize;
        let mut bytes = vec![0u8; frame];
        for (line, out) in (0..HEIGHT).zip(bytes.as_chunks_mut::<{ STRIDE as usize }>().0) {
            pack_csi2_raw10(&samples(round, line), out).unwrap();
        }
        mapped.as_mut_slice()[..frame].copy_from_slice(&bytes);
        mapped.write_back(0..frame);
        store_fence();
        bytes
    }

    /// Three rounds of the line-sums kernel over `import`, each against
    /// the CPU's sums of a new frame. Returns the lines compared.
    fn judge(
        device: &ComputeDevice<'_>,
        layout: FrameLayout,
        imports: &[ImportedBuffer<'_>],
        mapped: &mut MappedMemfd,
        lane: &str,
    ) -> u64 {
        let mut pass = LineSumsPass::new(device, layout, imports).unwrap();
        let mut lines = 0;
        for round in 0..ROUNDS {
            let bytes = write_frame(mapped, round);
            let cpu = frame_line_sums(&layout, &bytes).unwrap();
            let in_flight = pass.submit(0).unwrap();
            let gpu = pass.complete(in_flight).unwrap().sums;
            assert_eq!(gpu.len(), cpu.len(), "{lane} round {round}");
            let differing = gpu.iter().zip(&cpu).filter(|(g, c)| g != c).count();
            assert_eq!(differing, 0, "{lane} round {round}: lines differ");
            lines += gpu.len() as u64;
        }
        eprintln!(
            "S1 capture import {lane}: {ROUNDS} rounds, {lines} lines equal the CPU, 0 differ"
        );
        lines
    }

    #[test]
    fn a_capture_buffer_reaches_the_gpu_without_a_copy() {
        let minor = match intel_render_minor() {
            Ok(minor) => minor,
            Err(why) => {
                eprintln!("S1 capture import SKIPPED: {why}");
                return;
            }
        };
        let Ok(udmabuf) = UdmabufDevice::open(Path::new("/dev/udmabuf")) else {
            eprintln!("S1 capture import SKIPPED: /dev/udmabuf does not open");
            return;
        };
        let layout = FrameLayout::new(WIDTH, HEIGHT, STRIDE, Packing::Csi2Raw10).unwrap();
        let page = 4096u64;
        let size = (u64::from(STRIDE) * u64::from(HEIGHT)).div_ceil(page) * page;
        let memfd = SealedMemfd::create(c"s1-capture-import", size).unwrap();
        let mut mapped = memfd.into_mapped().unwrap();
        let instance = VulkanInstance::new().unwrap();
        let device = ComputeDevice::open(&instance, minor).unwrap();
        assert_eq!(device.facts().adapter.vendor_id, 0x8086);

        // The dma-buf lane: the capture buffer's dma-buf imported in place.
        let dma_buf = udmabuf.create(mapped.memfd()).unwrap();
        {
            let imports = [device
                .import_dma_buf(&dma_buf, ImportMemoryType::Lowest)
                .unwrap()];
            assert!(imports[0].facts().storage_only());
            assert!(!imports[0].read_only());
            judge(&device, layout, &imports, &mut mapped, "dma-buf");
        }

        // The device mapping of the paced fake's memfd.
        let device_mapping = mapped.memfd().map_for_device().unwrap();
        {
            let imports = [device
                .import_host_mapping(&device_mapping, ImportMemoryType::Lowest)
                .unwrap()];
            assert!(!imports[0].read_only());
            judge(&device, layout, &imports, &mut mapped, "device-mapping");
        }

        // The capture crate's read-only mapping type, through the same
        // generic import.
        let read_only = dma_buf.map_read_only().unwrap();
        match device.import_host_mapping(&read_only, ImportMemoryType::Lowest) {
            Ok(import) => {
                assert!(import.read_only());
                let imports = [import];
                judge(&device, layout, &imports, &mut mapped, "read-only-mapping");
            }
            Err(error @ (GpuError::ImportRefused(_) | GpuError::HostImportUnavailable(_))) => {
                eprintln!(
                    "S1 capture import read-only-mapping (BufferMapping of a udmabuf): \
                     REFUSED by the driver, the ladder goes on to L1: {error}"
                );
            }
            Err(error) => panic!("read-only mapping import: {error}"),
        }
        let ledger = device.ledger();
        eprintln!("S1 capture import ledger: {ledger:?}");
    }
}
