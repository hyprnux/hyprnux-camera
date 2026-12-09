//! Every floor kernel (no ladder stage: tests/gpu_ladder.rs has those)
//! against the CPU reference, bit for bit, on the Intel
//! GPU (renderD128). Ignored by default: it needs the GPU. Run it with
//! `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json cargo test -p
//! hyprnux-camera-stack-floor --test gpu_exact -- --ignored`.

use hyprnux_camera_stack_floor::abi::{variants, Reduce};
use hyprnux_camera_stack_floor::cpu::{compare, reference, Raw};
use hyprnux_camera_stack_floor::setup::{tone_lut, RAW_HEIGHT, RAW_STRIDE, RAW_WIDTH};
use hyprnux_camera_stack_floor::{ColourWords, Extras, FloorPass, Geometry, Inputs};
use hyprnux_camera_stack_gpu::{ComputeDevice, RenderMinor, VulkanInstance};

/// A frame of 10-bit noise (an LCG), packed, with clipped and black runs.
fn noise_frame(seed: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
    let mut s = seed;
    for (i, b) in bytes.iter_mut().enumerate() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let row = i / RAW_STRIDE as usize;
        *b = match row % 97 {
            0 => 0xff,
            1 => 0x00,
            _ => (s >> 24) as u8,
        };
    }
    bytes
}

/// A scene of flat 40-DN steps (16x16 samples) under a per-site gain of
/// period 4 in both axes, `1 + 0.08·(s[x mod 4] + s[y mod 4])`: the shape
/// of the sensor's pattern, much stronger, so the 4x4 block's equal weights
/// meet every phase.
fn patterned_frame() -> Vec<u8> {
    const S: [u32; 4] = [1, 2, 1, 0];
    let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
    for y in 0..RAW_HEIGHT {
        for gx in 0..RAW_WIDTH / 4 {
            let at = (y * RAW_STRIDE + 5 * gx) as usize;
            let mut lo = 0u8;
            for i in 0..4 {
                let x = 4 * gx + i;
                let level = 100 + 40 * ((x / 16 + y / 16) % 8);
                // 92, 100, 108, 116 and 124 per cent in steps of 8.
                let percent = 92 + 8 * (S[(x & 3) as usize] + S[(y & 3) as usize]);
                let v = (64 + level * percent / 100).min(1023);
                bytes[at + i as usize] = (v >> 2) as u8;
                lo |= ((v & 3) as u8) << (2 * i);
            }
            bytes[at + 4] = lo;
        }
    }
    bytes
}

/// The 4x4 block's kernels, in each workgroup shape, equal the CPU
/// reference bit for bit on a frame under a site pattern of period 4 (the
/// noise frames of the test above carry no structure).
#[test]
#[ignore = "needs the Intel GPU"]
fn the_block4_kernels_match_the_cpu_reference_on_a_patterned_frame() {
    let instance = VulkanInstance::new().unwrap();
    let device = ComputeDevice::open(&instance, RenderMinor::new(128).unwrap()).unwrap();
    let frame = patterned_frame();
    let lut = tone_lut();
    let geometry = Geometry::new(Reduce::Block4).unwrap();
    let colour = ColourWords::bench(Reduce::Block4).unwrap();
    let mut wanted = vec![0u8; geometry.output_bytes()];
    reference(
        &Raw::new(&frame).unwrap(),
        &geometry,
        &colour,
        &lut,
        &mut wanted,
    );
    let mut failures = Vec::new();
    let mut shapes = 0;
    for variant in variants()
        .into_iter()
        .filter(|v| v.reduce == Reduce::Block4 && v.stages == 0)
    {
        shapes += 1;
        let mut pass = FloorPass::new(
            &device,
            &[variant],
            Inputs::Owned { slots: 2 },
            Extras::default(),
        )
        .unwrap();
        pass.write_raw(0, &frame).unwrap();
        let in_flight = pass.submit(0, 0).unwrap();
        pass.complete(in_flight).unwrap();
        let mut got = Vec::new();
        pass.read_output(0, &mut got).unwrap();
        let m = compare(pass.geometry(), &got, &wanted);
        println!(
            "{}: {} bytes, {} differ, max {}, first {:?}",
            variant.name(),
            m.compared,
            m.differ,
            m.max_diff,
            m.first
        );
        if m.differ != 0 {
            failures.push(format!("{}: {m:?}", variant.name()));
        }
    }
    assert_eq!(shapes, 3, "one kernel a workgroup shape");
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
#[ignore = "needs the Intel GPU"]
fn every_kernel_matches_the_cpu_reference() {
    let instance = VulkanInstance::new().unwrap();
    let device = ComputeDevice::open(&instance, RenderMinor::new(128).unwrap()).unwrap();
    let frames = [noise_frame(1), noise_frame(0x5eed)];
    let lut = tone_lut();
    let mut failures = Vec::new();
    let mut checked = 0u64;
    for reduce in Reduce::ALL {
        let geometry = Geometry::new(reduce).unwrap();
        let colour = ColourWords::bench(reduce).unwrap();
        let mut wanted = Vec::new();
        for frame in &frames {
            let mut out = vec![0u8; geometry.output_bytes()];
            reference(
                &Raw::new(frame).unwrap(),
                &geometry,
                &colour,
                &lut,
                &mut out,
            );
            wanted.push(out);
        }
        for variant in variants()
            .into_iter()
            .filter(|v| v.reduce == reduce && v.stages == 0)
        {
            let mut pass = FloorPass::new(
                &device,
                &[variant],
                Inputs::Owned { slots: 2 },
                Extras::default(),
            )
            .unwrap();
            let mut got = Vec::new();
            for (slot, frame) in frames.iter().enumerate() {
                pass.write_raw(slot, frame).unwrap();
                let in_flight = pass.submit(slot, slot as u32).unwrap();
                pass.complete(in_flight).unwrap();
                pass.read_output(slot, &mut got).unwrap();
                let m = compare(pass.geometry(), &got, &wanted[slot]);
                checked += m.compared;
                println!(
                    "{} frame {slot}: {} bytes, {} differ, max {}, first {:?}",
                    variant.name(),
                    m.compared,
                    m.differ,
                    m.max_diff,
                    m.first
                );
                if m.differ != 0 {
                    failures.push(format!("{} frame {slot}: {m:?}", variant.name()));
                }
            }
        }
    }
    println!("{checked} bytes compared");
    assert!(failures.is_empty(), "{failures:#?}");
}
