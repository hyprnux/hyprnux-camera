//! The quad gain stage (src/quad_gain.rs) on the Intel GPU (renderD128):
//! every kernel with a table of uneven gains against the CPU references
//! (the NV12 output bit for bit, the denoise's within [`DENOISE_BOUND`]),
//! the statistics equal to the ones without the gain (they are taken
//! before it), and a neutral table equal to the stage off. Ignored by
//! default: it needs the GPU. Run it with
//! `VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/intel_icd.json cargo test -p
//! hyprnux-camera-stack-floor --test gpu_quad_gain -- --ignored`.

use hyprnux_camera_stack_floor::abi::{stage, variants, Reduce};
use hyprnux_camera_stack_floor::cpu::{compare, reference, Raw};
use hyprnux_camera_stack_floor::ladder::{
    denoise_reference, luma_noise, sharpen_reference, temporal_reference,
};
use hyprnux_camera_stack_floor::quad_gain::{QuadTable, TILES_X, TILES_Y};
use hyprnux_camera_stack_floor::setup::{tone_lut, RAW_HEIGHT, RAW_STRIDE, RAW_WIDTH};
use hyprnux_camera_stack_floor::stats::{self, stats_reference, Stamp};
use hyprnux_camera_stack_floor::{ColourWords, DefectMap, Extras, FloorPass, Geometry, Inputs};
use hyprnux_camera_stack_gpu::{ComputeDevice, RenderMinor, VulkanInstance};
use hyprnux_camera_stack_isp::{
    ov08x40, Packing, QuadField, QuadTuning, SlotComparison, StatsSlot, ZoneGrid,
};

const DENOISE_BOUND: u8 = 2;
const NOISE: (f32, f32) = (2.5, 12.0);

/// 10-bit noise over a ramp, packed, with clipped and black rows, and a
/// 16-phase gain pattern that drifts over the frame.
fn frame(seed: u32) -> Vec<u8> {
    let mut bytes = vec![0u8; (RAW_STRIDE * RAW_HEIGHT) as usize];
    let mut s = seed;
    for y in 0..RAW_HEIGHT {
        for gx in 0..RAW_WIDTH / 4 {
            let at = (y * RAW_STRIDE + 5 * gx) as usize;
            let mut lo = 0u8;
            for i in 0..4 {
                let x = 4 * gx + i;
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let phase = (x & 3) + 4 * (y & 3);
                let k = 1.0 + 0.012 * (phase as f32 - 7.5) * (1.0 + x as f32 / 3856.0);
                let v = match y % 97 {
                    0 => 1023,
                    1 => 0,
                    _ => {
                        let base =
                            64.0 + 80.0 + 500.0 * x as f32 / 3856.0 + ((s >> 24) & 63) as f32;
                        (base * k).round().min(1023.0) as u16
                    }
                };
                bytes[at + i as usize] = (v >> 2) as u8;
                lo |= ((v & 3) as u8) << (2 * i);
            }
            bytes[at + 4] = lo;
        }
    }
    bytes
}

fn defects() -> DefectMap {
    let mut s = 0x0dd_ba11u32;
    let mut positions = vec![(0, 0), (RAW_WIDTH - 1, RAW_HEIGHT - 1), (1, 1), (500, 500)];
    for _ in 0..2000 {
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let x = (s >> 8) % RAW_WIDTH;
        s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let y = (s >> 8) % RAW_HEIGHT;
        positions.push((x, y));
    }
    DefectMap::new(&positions)
}

/// A table measured from `bytes` (one update), so its gains differ by
/// tile and phase.
fn measured(bytes: &[u8]) -> Result<QuadTable, String> {
    use hyprnux_camera_stack_floor::quad_gain::{
        phase_sums, UNITS_PER_DN, ZONES, ZONE_ORIGIN, ZONE_QUADS,
    };
    let text = |e: &dyn std::fmt::Display| e.to_string();
    let layout = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).map_err(|e| text(&e))?;
    let tuning = QuadTuning::new(8.0, 4, 0.25, 0.01, 0.75).map_err(|e| text(&e))?;
    let zones = ZoneGrid::new(ZONE_ORIGIN, ZONE_QUADS, ZONES).map_err(|e| text(&e))?;
    let mut field =
        QuadField::new(&layout, zones, tuning, UNITS_PER_DN as f32).map_err(|e| text(&e))?;
    let mut sums = Vec::new();
    phase_sums(&Raw::new(bytes).ok_or("a short frame")?, &mut sums);
    field.update_from_zones(&sums).map_err(|e| text(&e))?;
    Ok(QuadTable::of_field(&field))
}

/// Per frame, [without, with] the defect correction: floor, denoise,
/// statistics.
type Expected = [(Vec<u8>, Vec<u8>, StatsSlot); 2];

#[test]
#[ignore = "needs the Intel GPU"]
fn the_quad_gain_matches_the_cpu_references() {
    let instance = VulkanInstance::new().unwrap();
    let device = ComputeDevice::open(&instance, RenderMinor::new(128).unwrap()).unwrap();
    let frames = [frame(1), frame(0x5eed)];
    let table = measured(&frames[0]).unwrap();
    let tiles = (TILES_X * TILES_Y) as usize;
    let spread = (0..tiles)
        .flat_map(|t| table.gains(t))
        .fold((i32::MAX, i32::MIN), |(lo, hi), g| (lo.min(g), hi.max(g)));
    println!("table gains {}..{}", spread.0, spread.1);
    assert!(
        spread.0 < 4000 && spread.1 > 4200,
        "a flat table: {spread:?}"
    );
    let map = defects();
    let lut = tone_lut();
    let mut failures = Vec::new();
    for reduce in Reduce::ALL {
        let geometry = Geometry::new(reduce).unwrap();
        let colour = ColourWords::bench(reduce).unwrap();
        let noise = luma_noise(reduce, NOISE);
        let (defect_words, defect_pixels) = map.buffer(&geometry);
        let expected: Vec<Expected> = frames
            .iter()
            .map(|bytes| {
                [false, true].map(|dpc| {
                    let raw = Raw::new(bytes).unwrap();
                    let raw = if dpc { raw.with_defects(&map) } else { raw };
                    let raw = raw.with_quad_gain(&table);
                    let mut floor = vec![0u8; geometry.output_bytes()];
                    reference(&raw, &geometry, &colour, &lut, &mut floor);
                    let mut denoise = vec![0u8; geometry.output_bytes()];
                    denoise_reference(&raw, &geometry, &colour, &lut, noise, &mut denoise);
                    let s =
                        stats_reference(bytes, &geometry, dpc.then_some(&map), Stamp::default())
                            .unwrap();
                    (floor, denoise, s)
                })
            })
            .collect();
        for variant in variants().into_iter().filter(|v| v.reduce == reduce) {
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
            pass.set_quad_gain(Some(&table)).unwrap();
            for (slot, bytes) in frames.iter().enumerate() {
                pass.write_raw(slot, bytes).unwrap();
            }
            let dpc = usize::from(variant.has(stage::DPC));
            let mut past = vec![0u8; geometry.output_bytes()];
            let mut got = Vec::new();
            let mut got_stats = pass.stats_slot();
            for f in 0..3u32 {
                let slot = f as usize % 2;
                let (floor, denoise, want_stats) = &expected[slot][dpc];
                let mut want = if variant.has(stage::DENOISE) {
                    denoise.clone()
                } else {
                    floor.clone()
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
                    Some(stats::compare(&got_stats, want_stats).unwrap())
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

/// A neutral table runs the stage and changes no output byte.
#[test]
#[ignore = "needs the Intel GPU"]
fn a_neutral_table_equals_the_stage_off() {
    let instance = VulkanInstance::new().unwrap();
    let device = ComputeDevice::open(&instance, RenderMinor::new(128).unwrap()).unwrap();
    let bytes = frame(7);
    let neutral = QuadTable::neutral();
    let mut failures = Vec::new();
    for variant in variants().into_iter().filter(|v| v.stages == 0) {
        let mut outs: Vec<Vec<u8>> = Vec::new();
        for table in [None, Some(&neutral)] {
            let mut pass = FloorPass::new(
                &device,
                &[variant],
                Inputs::Owned { slots: 1 },
                Extras::default(),
            )
            .unwrap();
            pass.set_quad_gain(table).unwrap();
            pass.write_raw(0, &bytes).unwrap();
            let in_flight = pass.submit(0, 0).unwrap();
            pass.complete(in_flight).unwrap();
            let mut got = Vec::new();
            pass.read_output(0, &mut got).unwrap();
            outs.push(got);
        }
        let m = compare(&Geometry::new(variant.reduce).unwrap(), &outs[0], &outs[1]);
        println!(
            "{}: {} bytes, {} differ",
            variant.name(),
            m.compared,
            m.differ
        );
        if m.differ != 0 {
            failures.push(format!("{}: {m:?}", variant.name()));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
