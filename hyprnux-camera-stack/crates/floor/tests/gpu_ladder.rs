//! Every ladder kernel against the CPU references (src/ladder.rs,
//! src/stats.rs) on the Intel GPU (renderD128): the NV12 output bit for bit
//! (the denoise's within [`DENOISE_BOUND`] codes), the statistics word for
//! word (the full pipeline's slot, its sensor domain on the frame), three
//! frames in sequence over two slots (so the temporal blend reads a past
//! frame from each slot). Ignored by default: it needs the GPU. Run it with
//! `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json cargo test -p
//! hyprnux-camera-stack-floor --test gpu_ladder -- --ignored`.

use hyprnux_camera_stack_floor::abi::{stage, variants, Reduce};
use hyprnux_camera_stack_floor::cpu::{compare, reference, Raw};
use hyprnux_camera_stack_floor::ladder::{
    denoise_reference, luma_noise, sharpen_reference, temporal_reference,
};
use hyprnux_camera_stack_floor::setup::{tone_lut, RAW_HEIGHT, RAW_STRIDE, RAW_WIDTH};
use hyprnux_camera_stack_floor::stats::{self, stats_reference, Stamp};
use hyprnux_camera_stack_floor::{ColourWords, DefectMap, Extras, FloorPass, Geometry, Inputs};
use hyprnux_camera_stack_gpu::{ComputeDevice, RenderMinor, VulkanInstance};
use hyprnux_camera_stack_isp::{SlotComparison, StatsSlot};

/// The largest difference allowed between the denoise kernels' codes and
/// the CPU's (floating point: the GPU's division and fma may round apart).
const DENOISE_BOUND: u8 = 2;
/// A per-sample noise model of the order of the bench sensor's.
const NOISE: (f32, f32) = (2.5, 12.0);

/// A frame of 10-bit noise (an LCG), packed, with clipped and black runs;
/// a smooth ramp under it, so the denoise sees edges and flats.
fn frame(seed: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
    let mut s = seed;
    for (i, b) in bytes.iter_mut().enumerate() {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let row = i / RAW_STRIDE as usize;
        let ramp = ((i % RAW_STRIDE as usize) * 200 / RAW_STRIDE as usize) as u32;
        *b = match row % 97 {
            0 => 0xff,
            1 => 0x00,
            _ => (16 + ramp + ((s >> 24) & 31)) as u8,
        };
    }
    bytes
}

/// Defects: a scatter, a cluster, and the frame's corners and edges.
fn defects() -> DefectMap {
    let mut s = 0x0dd_ba11u32;
    let mut positions = vec![
        (0, 0),
        (RAW_WIDTH - 1, RAW_HEIGHT - 1),
        (1, 1),
        (RAW_WIDTH - 2, 0),
        (2, 8),
        (500, 500),
        (502, 500),
        (500, 502),
        (501, 501),
    ];
    for _ in 0..3000 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = (s >> 8) % RAW_WIDTH;
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let y = (s >> 8) % RAW_HEIGHT;
        positions.push((x, y));
    }
    DefectMap::new(&positions)
}

struct Expected {
    floor: Vec<u8>,
    denoise: Vec<u8>,
    stats: StatsSlot,
}

#[test]
#[ignore = "needs the Intel GPU"]
fn every_ladder_kernel_matches_the_cpu_references() {
    let instance = VulkanInstance::new().unwrap();
    let device = ComputeDevice::open(&instance, RenderMinor::new(128).unwrap()).unwrap();
    let frames = [frame(1), frame(0x5eed)];
    let map = defects();
    let lut = tone_lut();
    let mut failures = Vec::new();
    for reduce in Reduce::ALL {
        let geometry = Geometry::new(reduce).unwrap();
        let colour = ColourWords::bench(reduce).unwrap();
        let noise = luma_noise(reduce, NOISE);
        // [without, with] the defect correction, per frame.
        let expected: Vec<[Expected; 2]> = frames
            .iter()
            .map(|bytes| {
                [false, true].map(|dpc| {
                    let raw = Raw::new(bytes).unwrap();
                    let raw = if dpc { raw.with_defects(&map) } else { raw };
                    let mut floor = vec![0u8; geometry.output_bytes()];
                    reference(&raw, &geometry, &colour, &lut, &mut floor);
                    let mut denoise = vec![0u8; geometry.output_bytes()];
                    denoise_reference(&raw, &geometry, &colour, &lut, noise, &mut denoise);
                    Expected {
                        floor,
                        denoise,
                        stats: stats_reference(
                            bytes,
                            &geometry,
                            dpc.then_some(&map),
                            Stamp::default(),
                        )
                        .unwrap(),
                    }
                })
            })
            .collect();
        let (defect_words, defect_pixels) = map.buffer(&geometry);
        for variant in variants()
            .into_iter()
            .filter(|v| v.reduce == reduce && v.stages != 0)
        {
            let mut pass = FloorPass::new(
                &device,
                &[variant],
                Inputs::Owned { slots: 2 },
                Extras {
                    defect_words: defect_words.len(),
                },
            )
            .unwrap();
            pass.write_defects(&defect_words, defect_pixels).unwrap();
            pass.set_noise(noise);
            for (slot, bytes) in frames.iter().enumerate() {
                pass.write_raw(slot, bytes).unwrap();
            }
            let dpc = usize::from(variant.has(stage::DPC));
            let mut past = vec![0u8; geometry.output_bytes()];
            let mut got = Vec::new();
            let mut got_stats = pass.stats_slot();
            for f in 0..3u32 {
                let slot = f as usize % 2;
                let e = &expected[slot][dpc];
                let mut want = if variant.has(stage::DENOISE) {
                    e.denoise.clone()
                } else {
                    e.floor.clone()
                };
                if variant.has(stage::SHARPEN) {
                    sharpen_reference(&geometry, &mut want);
                }
                if variant.has(stage::TEMPORAL) {
                    temporal_reference(&geometry, &past, &mut want);
                    past.clone_from(&want);
                }
                let in_flight = pass.submit(slot, f).unwrap();
                pass.complete(in_flight).unwrap();
                pass.read_output(slot, &mut got).unwrap();
                let m = compare(&geometry, &got, &want);
                let bound = if variant.has(stage::DENOISE) {
                    DENOISE_BOUND
                } else {
                    0
                };
                let stats_check = if variant.has(stage::STATS) {
                    assert!(pass.read_stats(slot, &mut got_stats).unwrap());
                    Some(stats::compare(&got_stats, &e.stats).unwrap())
                } else {
                    None
                };
                let stats_ok = stats_check.as_ref().is_none_or(SlotComparison::passes);
                println!(
                    "{} frame {f}: {} bytes, {} differ, max {}, first {:?}; stats {}",
                    variant.name(),
                    m.compared,
                    m.differ,
                    m.max_diff,
                    m.first,
                    match &stats_check {
                        Some(c) if c.passes() => "equal".to_string(),
                        Some(c) => format!("DIFFER {c:?}"),
                        None => "-".to_string(),
                    }
                );
                if m.max_diff > bound || !stats_ok {
                    failures.push(format!(
                        "{} frame {f}: {m:?} stats {stats_check:?}",
                        variant.name()
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
