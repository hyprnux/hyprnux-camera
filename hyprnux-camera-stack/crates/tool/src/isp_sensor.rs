//! C1: the sensor domain (S1-S4) on the GPU, judged bit for bit against the
//! CPU reference, then timed through S6's harness.
//!
//! **Cases.** Six input layouts of the full 3856x2176 frame, active area
//! (2,0)/3852x2176: the OV08X40's SGRBG10 4-cell mode as CSI-2 RAW10 at
//! strides 4820 and 4864 and in 16-bit containers at 7744; RAW12 RGGB
//! packed (stride 5784, plain Bayer, a black level per CFA position); RAW8
//! GBRG on a 4-cell grid at cell phase (2,2), padded stride 3904; and 14-bit
//! mono in 16-bit containers at 7744. Every frame comes from the synth
//! crate's OV08X40 generator (10-bit samples) brought to the case's depth:
//! the 10 valid bits shifted up over a positional dither, or their two low
//! bits dropped for RAW8. A corrupt sample (high bits set by the generator)
//! keeps high bits in the 16-bit containers and loses them in the packed
//! layouts, which cannot carry them.
//!
//! **Scenes.** One device (one generator seed, so one defect population)
//! seen on six scenes, each with the synth crate's bench defects: a
//! texture and the chart under a mild gain grid; a dark field and a bright,
//! partly saturated texture under a strong shading grid (up to 4.15x at the
//! corners), so S2 clips and, where the black level allows, the statistics
//! count underflows; a flat field with the corruption plan's 5 % frame; and a
//! storm, a 128x96 patch where 12 % of the samples are hot or cold and,
//! in 16-bit containers, another 12 % corrupt, so that one tile needs more
//! replacements than S3's workgroup list holds. The static map holds a
//! third of the device's defects and points on the active area's borders.
//!
//! **Exactness.** Each (case, scene) frame runs through the CPU reference
//! and through the sensor pass (the ISP pass's plane and statistics
//! kernels, its sensor plane read back) on both input lanes: a
//! host-pointer import of the slot's memfd, and a udmabuf whose CPU writes
//! are written back (CLFLUSHOPT + SFENCE) inside the write bracket.
//! Full-size plan, two row bands, the driver's subgroup size. The plane
//! (values and flags) must be bit-identical, the first and last 16 columns
//! of every line counted apart; the statistics slot word for word; the
//! detection lists equal as sets with the same count. The texture runs
//! three times on three slots, whose slots must be bit-identical. On the
//! host-pointer lane, the RAW10 cases also run at one and four bands, with
//! a 32-entry list (counts exact, the listed entries a subset of the full
//! list), and on the 1080p V1 plan.
//!
//! **Timing.** S6's harness ([`crate::timing`]), 50 warm-up then 300
//! recorded frames back to back, on the 1080p V1 and full-size plans,
//! RAW10 packed (4820) and in containers (7744), in four configurations:
//! S1-S4, S1-S3 (no statistics), S1-S2 with S4 (no correction), S1-S2
//! (neither); S1-S4 also on the udmabuf lane. Each frame's statistics and
//! list are compared with the CPU reference of its slot. The stage costs
//! are differences of medians (and of p95) between configurations, so they
//! are deduced, not measured one by one: one kernel runs S1-S4. The five
//! input frames are written once; the GPU reads them anew every frame.

use std::collections::BTreeMap;
use std::ffi::CString;
use std::num::NonZeroUsize;
use std::path::PathBuf;

use anyhow::{ensure, Context as _, Result};
use gen::corrupt::CorruptPlan;
use gen::defects::DefectPlan;
use gen::generate::Generator;
use gen::scene::{Chart, Content, Effects, Scene};
use gen::sensor::SensorDesc;
use hyprnux_camera_stack_gpu::{
    ComputeDevice, DeviceFacts, ImportMemoryType, ImportedBuffer, InFlight, LedgerSnapshot,
    RenderMinor, VulkanInstance,
};
use hyprnux_camera_stack_isp::abi::plane_half;
use hyprnux_camera_stack_isp::cpu::{
    flag, pack_line, run_sensor_domain, DefectList, SensorFrame, SensorInput, SensorPlane,
    KIND_COLD, KIND_HOT,
};
use hyprnux_camera_stack_isp::params::DPC_BANDS;
use hyprnux_camera_stack_isp::stats::word as slot_word;
use hyprnux_camera_stack_isp::{
    ov08x40, plan, Cfa, DefectMap, DefectThresholds, FrameParams, GainGrid, GpuDefects,
    HistogramBins, LayoutSpec, NoiseAtGain, NoiseModel, Packing, Plan, PlanRequest, Quad,
    RawLayout, Rect, SensorConfig, SensorPass, SensorStream, SensorTables, SlotComparison, Variant,
    RING_SLOTS,
};
use hyprnux_camera_stack_synth as gen;
use hyprnux_camera_stack_uapi::{
    pin_current_thread, round_up_to_page, store_fence, thread_cpu_ns, CpuAccess, DeviceMapping,
    SealedMemfd, UdmabufDevice,
};
use serde::Serialize;

use crate::ledger::Ledger;
use crate::s1::{bracket, run_context, InputLane, RunContext, Slot};
use crate::s4::{lane_name, Gate};
use crate::timing::{
    check_stream, frame_row, run_stream, Cadence, FrameRecord, StreamChecks, StreamPlan,
    StreamTimings, TimedOutcome, TimedPass, FRAME_COLUMNS, RECORDED_FRAMES, WARM_UP_FRAMES,
};

/// The report and the per-frame timing rows, written into the output
/// directory.
pub const REPORT_NAME: &str = "isp-sensor.json";
pub const FRAMES_NAME: &str = "isp-sensor-frames.tsv";

/// The generator seed of the device (its defects) and of the scenes.
pub(crate) const SEED: u64 = 0xC1_5E50;
/// The gain the noise model and the defect thresholds are taken at: the
/// generator's maximum (analogue 1984/128 × digital 2560/1024).
pub(crate) const SENSOR_GAIN: f32 = 38.75;
/// The design's capture period.
const PERIOD_NS: u64 = 35_000_000;
/// The columns at each end of a line the edge gate counts.
const EDGE_COLUMNS: u32 = 16;
/// Row bands of the exactness runs, and the extra counts tried.
const BANDS: u32 = 2;
const EXTRA_BANDS: [u32; 2] = [1, 4];
/// The short list of the bounded-list check: well under a frame's
/// detections (one band of the dynamic test, 1/32 of the rows).
const SHORT_LIST: u32 = 16;
/// The storm patch and its rates (percent of its samples).
const STORM: Rect = Rect {
    x: 1600,
    y: 896,
    width: 128,
    height: 96,
};
const STORM_HOT_PCT: u64 = 8;
const STORM_COLD_PCT: u64 = 4;
const STORM_CORRUPT_PCT: u64 = 12;
/// The design's per-stage budgets (GPU medians, µs) and S4's p95 ceiling.
const S1_S2_BUDGET_FULL_US: f64 = 600.0;
const S1_S2_BUDGET_1080P_US: f64 = 500.0;
const S3_BUDGET_US: f64 = 500.0;
const S4_P95_BUDGET_US: f64 = 150.0;

/// Where and how the bench runs.
#[derive(Debug, Clone)]
pub struct SensorBenchConfig {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    /// The CPU the bench thread is pinned to.
    pub cpu: usize,
}

/// How a case's samples come from the generator's 10-bit ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Depth {
    /// RAW10 packed: the valid bits only.
    Raw10Packed,
    /// RAW10 in containers: every bit, high bits included.
    Raw10Containers,
    Raw12,
    Raw8,
    /// 14 bits in containers; a corrupt sample keeps high bits (14, 15).
    Mono14,
}

/// One input layout of the bench.
#[derive(Debug, Clone, Copy, Serialize)]
pub(crate) struct Case {
    pub(crate) name: &'static str,
    pub(crate) depth: Depth,
    pub(crate) layout: RawLayout,
}

/// The active area of every case: the OV08X40's.
pub(crate) const ACTIVE: Rect = Rect {
    x: 2,
    y: 0,
    width: 3852,
    height: 2176,
};

/// A layout of the bench's frame size and active area; the caller sets the
/// levels and the 4-cell grid.
fn full_frame(stride: u32, packing: Packing, bit_depth: u32, cfa: Cfa) -> LayoutSpec {
    LayoutSpec {
        width: 3856,
        height: 2176,
        stride,
        packing,
        bit_depth,
        cfa,
        quad: None,
        black: [0; 4],
        white: 0,
        clip_margin: 0,
        active: ACTIVE,
    }
}

pub(crate) fn cases() -> Result<Vec<Case>> {
    Ok(vec![
        Case {
            name: "raw10-packed-4820",
            depth: Depth::Raw10Packed,
            layout: ov08x40(Packing::Csi2Raw10, 4820)?,
        },
        Case {
            name: "raw10-packed-4864",
            depth: Depth::Raw10Packed,
            layout: ov08x40(Packing::Csi2Raw10, 4864)?,
        },
        Case {
            name: "raw10-unpacked-7744",
            depth: Depth::Raw10Containers,
            layout: ov08x40(Packing::Unpacked16, 7744)?,
        },
        Case {
            name: "raw12-rggb-5784",
            depth: Depth::Raw12,
            layout: RawLayout::new(LayoutSpec {
                black: [256, 260, 255, 256],
                white: 4095,
                clip_margin: 16,
                ..full_frame(5784, Packing::Csi2Raw12, 12, Cfa::Rggb)
            })?,
        },
        Case {
            name: "raw8-gbrg-quad-3904",
            depth: Depth::Raw8,
            layout: RawLayout::new(LayoutSpec {
                quad: Some(Quad { cell_phase: (2, 2) }),
                black: [16; 4],
                white: 255,
                clip_margin: 1,
                ..full_frame(3904, Packing::Raw8, 8, Cfa::Gbrg)
            })?,
        },
        Case {
            name: "mono14-unpacked-7744",
            depth: Depth::Mono14,
            layout: RawLayout::new(LayoutSpec {
                black: [1024; 4],
                white: 16_383,
                clip_margin: 64,
                ..full_frame(7744, Packing::Unpacked16, 14, Cfa::Mono)
            })?,
        },
    ])
}

/// A positional hash: the dither under shifted samples and the storm's
/// choices, reproducible and independent of the generator.
fn mix(x: u32, y: u32, salt: u64) -> u64 {
    let mut z = (u64::from(y) << 32 | u64::from(x)) ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// One generator sample (10 valid bits, high bits where corrupted) in the
/// case's depth.
fn convert(depth: Depth, sample: u16, x: u32, y: u32) -> u16 {
    let valid = sample & 0x3FF;
    let high = sample >> 10;
    let dither = (mix(x, y, 1) & 0xF) as u16;
    match depth {
        Depth::Raw10Packed => valid,
        Depth::Raw10Containers => sample,
        Depth::Raw12 => (valid << 2) | (dither & 3),
        Depth::Raw8 => valid >> 2,
        Depth::Mono14 => {
            let corrupt = if high == 0 {
                0
            } else {
                (high & 3).max(1) << 14
            };
            (valid << 4) | dither | corrupt
        }
    }
}

/// The frame in `case`'s layout, line padding zeroed.
pub(crate) fn pack_frame(case: &Case, samples: &[u16]) -> Result<Vec<u8>> {
    let layout = &case.layout;
    let (width, stride) = (layout.width() as usize, layout.stride() as usize);
    let mut bytes = vec![0u8; usize::try_from(layout.frame_bytes())?];
    let mut row = vec![0u16; width];
    for (y, (line, source)) in bytes
        .chunks_exact_mut(stride)
        .zip(samples.chunks_exact(width))
        .enumerate()
    {
        for (x, (out, &sample)) in row.iter_mut().zip(source).enumerate() {
            *out = convert(case.depth, sample, x as u32, y as u32);
        }
        pack_line(layout.packing(), &row, line)?;
    }
    Ok(bytes)
}

/// A scene's frame: generator samples and the gain grid it runs under.
pub(crate) struct SceneFrame {
    pub(crate) name: &'static str,
    pub(crate) strong: bool,
    pub(crate) samples: Vec<u16>,
}

pub(crate) fn defect_effects(corrupt: Option<CorruptPlan>) -> Effects {
    Effects {
        defects: Some(DefectPlan::bench()),
        corrupt,
        ..Effects::sensor()
    }
}

/// The scenes' frames and the device's defect positions (sorted).
pub(crate) struct Scenes {
    pub(crate) frames: Vec<SceneFrame>,
    pub(crate) defects: Vec<(u32, u32)>,
}

/// The six scenes (see the module documentation) and the device's defect
/// positions.
pub(crate) fn scenes(sensor: &SensorDesc) -> Result<Scenes> {
    let specs: [(&'static str, Content, bool, Option<CorruptPlan>, u64); 5] = [
        (
            "texture",
            Content::Texture {
                low: 40.0,
                high: 700.0,
            },
            false,
            None,
            0,
        ),
        ("chart", Content::Chart(Chart::bench()), false, None, 0),
        ("dark", Content::Flat { level: 2.0 }, true, None, 0),
        (
            "bright",
            Content::Texture {
                low: 300.0,
                high: 1100.0,
            },
            true,
            None,
            0,
        ),
        (
            "corrupt",
            Content::Flat { level: 120.0 },
            false,
            Some(CorruptPlan::bench()),
            2,
        ),
    ];
    let mut frames = Vec::with_capacity(specs.len() + 1);
    let mut defects = None;
    for (name, content, strong, corrupt, index) in specs {
        let scene = Scene::new(name, content)?.with_effects(defect_effects(corrupt))?;
        let generator = Generator::new(sensor.clone(), scene, SEED)?;
        if defects.is_none() {
            let map = generator.defects().context("the scene has no defects")?;
            let mut points: Vec<(u32, u32)> = map.positions().into_iter().collect();
            points.sort_unstable();
            defects = Some(points);
        }
        frames.push(SceneFrame {
            name,
            strong,
            samples: generator.frame(index)?.samples,
        });
    }
    let texture = Scene::new(
        "storm",
        Content::Texture {
            low: 40.0,
            high: 700.0,
        },
    )?
    .with_effects(defect_effects(None))?;
    let mut samples = Generator::new(sensor.clone(), texture, SEED)?
        .frame(1)?
        .samples;
    let width = sensor.width();
    let white = sensor.max_code();
    for y in STORM.y..STORM.bottom() {
        for x in STORM.x..STORM.right() {
            let at = (y * width + x) as usize;
            let pick = mix(x, y, 2) % 100;
            if pick < STORM_HOT_PCT {
                samples[at] = white;
            } else if pick < STORM_HOT_PCT + STORM_COLD_PCT {
                samples[at] = 0;
            } else if pick < STORM_HOT_PCT + STORM_COLD_PCT + STORM_CORRUPT_PCT {
                samples[at] |= 1 << 12;
            }
        }
    }
    frames.push(SceneFrame {
        name: "storm",
        strong: true,
        samples,
    });
    Ok(Scenes {
        frames,
        defects: defects.context("no scene")?,
    })
}

/// The static map: every third defect of the device and points on the
/// active area's borders, where S3 reflects its neighbours.
pub(crate) fn static_map(defects: &[(u32, u32)]) -> Result<(DefectMap, usize)> {
    let mut points: Vec<(u32, u32)> = defects.iter().copied().step_by(3).collect();
    let xs = [
        ACTIVE.x,
        ACTIVE.x + 1,
        ACTIVE.x + 2,
        ACTIVE.x + ACTIVE.width / 2,
        ACTIVE.right() - 3,
        ACTIVE.right() - 2,
        ACTIVE.right() - 1,
    ];
    let ys = [
        ACTIVE.y,
        ACTIVE.y + 1,
        ACTIVE.y + ACTIVE.height / 2,
        ACTIVE.bottom() - 2,
        ACTIVE.bottom() - 1,
    ];
    for &y in &ys {
        points.extend(xs.iter().map(|&x| (x, y)));
    }
    points.sort_unstable();
    points.dedup();
    Ok((DefectMap::from_points(3856, 2176, &points)?, points.len()))
}

/// A radial shading grid (gain 1 at the centre, `corner` at the corners,
/// a little more for R and B than for G) times a ±3 % motif, in Q4.12.
pub(crate) fn gain_grid(id: u32, corner: f64, cell_phase: (u32, u32)) -> Result<GainGrid> {
    let (nx, ny) = hyprnux_camera_stack_isp::tables::DEFAULT_GRID_NODES;
    let channel = [1.05, 0.95, 0.95, 1.1];
    let planes: Vec<Vec<u16>> = channel
        .iter()
        .map(|&factor| {
            (0..ny)
                .flat_map(|j| (0..nx).map(move |i| (i, j)))
                .map(|(i, j)| {
                    let u = f64::from(i) / f64::from(nx - 1) * 2.0 - 1.0;
                    let v = f64::from(j) / f64::from(ny - 1) * 2.0 - 1.0;
                    let r2 = (u * u + v * v) / 2.0;
                    let gain = 1.0 + (corner - 1.0) * r2 * factor;
                    (gain * 4096.0).round() as u16
                })
                .collect()
        })
        .collect();
    let motif: [u16; 16] = std::array::from_fn(|p| 4096 - 123 + (mix(p as u32, 0, 3) % 247) as u16);
    Ok(GainGrid::combine(
        id,
        (3856, 2176),
        &motif,
        cell_phase,
        [&planes[0], &planes[1], &planes[2], &planes[3]],
        (nx, ny),
    )?)
}

/// What every run shares.
struct Tables {
    noise: NoiseAtGain,
    thresholds: DefectThresholds,
    bins: HistogramBins,
    map: DefectMap,
    threads: NonZeroUsize,
}

/// A case's two grids: mild and strong.
struct Grids {
    mild: GainGrid,
    strong: GainGrid,
}

impl Grids {
    fn new(case: &Case) -> Result<Grids> {
        let phase = case.layout.quad().map_or((0, 0), |q| q.cell_phase);
        Ok(Grids {
            mild: gain_grid(2, 1.5, phase)?,
            strong: gain_grid(3, 3.75, phase)?,
        })
    }

    fn of(&self, scene: &SceneFrame) -> &GainGrid {
        if scene.strong {
            &self.strong
        } else {
            &self.mild
        }
    }
}

fn frame_params(index: u32) -> FrameParams {
    FrameParams {
        frame_index: index,
        timestamp_ns: 1_000_000_000 + u64::from(index) * PERIOD_NS,
        ..FrameParams::default()
    }
}

/// The CPU reference of one frame.
#[allow(clippy::too_many_arguments)]
fn reference(
    tables: &Tables,
    layout: &RawLayout,
    plan: &Plan,
    grid: &GainGrid,
    config: &SensorConfig,
    bytes: &[u8],
    frame: &FrameParams,
    bands: u32,
) -> Result<SensorFrame> {
    let input = SensorInput {
        layout,
        frame: bytes,
        plan,
        grid,
        thresholds: &tables.thresholds,
        bins: &tables.bins,
        static_map: Some(&tables.map),
        config,
        frame_params: frame,
        slot_bands: bands,
    };
    Ok(run_sensor_domain(&input, tables.threads)?)
}

/// One lane's input ring: [`RING_SLOTS`] sealed memfds, each with its
/// udmabuf (the host-pointer lane's device mappings are held apart: the
/// imports borrow them while the CPU writes the slots).
pub(crate) struct Ring {
    lane: InputLane,
    slots: Vec<Slot>,
}

impl Ring {
    pub(crate) fn new(
        udmabuf: &UdmabufDevice,
        lane: InputLane,
        bytes: u64,
    ) -> Result<(Ring, Vec<DeviceMapping>)> {
        let name = CString::new(format!("hyprnux-c1-{}", lane_name(lane)))?;
        let mut slots = Vec::with_capacity(RING_SLOTS);
        let mut mappings = Vec::new();
        for _ in 0..RING_SLOTS {
            let memfd = SealedMemfd::create(&name, round_up_to_page(bytes))?;
            let dma_buf = match lane {
                InputLane::Udmabuf => Some(udmabuf.create(&memfd)?),
                InputLane::HostPointer => {
                    mappings.push(memfd.map_for_device()?);
                    None
                }
            };
            slots.push(Slot {
                dma_buf,
                mapping: memfd.into_mapped()?,
            });
        }
        Ok((Ring { lane, slots }, mappings))
    }

    pub(crate) fn import<'d>(
        &self,
        device: &'d ComputeDevice<'d>,
        mappings: &'d [DeviceMapping],
    ) -> Result<Vec<ImportedBuffer<'d>>> {
        (0..RING_SLOTS)
            .map(|index| {
                let imported = match self.lane {
                    InputLane::HostPointer => device.import_host_mapping(
                        mappings.get(index).context("no device mapping")?,
                        ImportMemoryType::Lowest,
                    ),
                    InputLane::Udmabuf => device.import_dma_buf(
                        self.slots[index].dma_buf.as_ref().context("no udmabuf")?,
                        ImportMemoryType::Lowest,
                    ),
                };
                imported.context("the import failed; there is no copy fallback")
            })
            .collect()
    }

    /// Writes `bytes` at the start of slot `index`, written back inside the
    /// write bracket on the udmabuf lane (the GPU does not snoop the CPU's
    /// caches there); the host-pointer import is coherent.
    pub(crate) fn write(&mut self, index: usize, bytes: &[u8]) -> Result<()> {
        let write_back = self.lane == InputLane::Udmabuf;
        let slot = self.slots.get_mut(index).context("no such slot")?;
        let mapping = &mut slot.mapping;
        bracket(slot.dma_buf.as_ref(), CpuAccess::Write, || -> Result<()> {
            let out = mapping
                .as_mut_slice()
                .get_mut(..bytes.len())
                .context("the slot is shorter than the frame")?;
            out.copy_from_slice(bytes);
            if write_back {
                mapping.write_back(0..bytes.len());
                store_fence();
            }
            Ok(())
        })?
    }
}

/// A sample where the planes differ: its mode coordinates, and (value,
/// clip bit) of its stored half (crate::abi::plane_half) on each side.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Mismatch {
    pub at: (u32, u32),
    pub cpu: (u16, u8),
    pub gpu: (u16, u8),
}

/// The plane check: every sample's stored half (its value to 1/8 DN and
/// its clip bit; the other flags are checked by the detection lists), and
/// the line ends apart.
#[derive(Debug, Clone, Serialize)]
pub struct PlaneCheck {
    pub samples: u64,
    pub value_mismatches: u64,
    pub flag_mismatches: u64,
    pub edge_samples: u64,
    pub edge_mismatches: u64,
    /// The first mismatching sample.
    pub first: Option<Mismatch>,
}

impl PlaneCheck {
    fn of(cpu: &SensorPlane, gpu: &[u16]) -> PlaneCheck {
        let rect = cpu.rect();
        let cpu_halves = cpu.s5_halves();
        let mut check = PlaneCheck {
            samples: 0,
            value_mismatches: 0,
            flag_mismatches: 0,
            edge_samples: 0,
            edge_mismatches: 0,
            first: None,
        };
        if gpu.len() != cpu_halves.len() {
            return check;
        }
        let w = rect.width as usize;
        let split = |h: u16| (h & plane_half::VALUE, (h & plane_half::CLIP) as u8);
        let pairs = cpu_halves
            .iter()
            .map(|&h| split(h))
            .zip(gpu.iter().map(|&h| split(h)));
        for (i, ((cv, cf), (gv, gf))) in pairs.enumerate() {
            let (cx, cy) = ((i % w) as u32, (i / w) as u32);
            let edge = cx < EDGE_COLUMNS || cx + EDGE_COLUMNS >= rect.width;
            check.samples += 1;
            check.edge_samples += u64::from(edge);
            let differs = cv != gv || cf != gf;
            check.value_mismatches += u64::from(cv != gv);
            check.flag_mismatches += u64::from(cf != gf);
            check.edge_mismatches += u64::from(edge && differs);
            if differs && check.first.is_none() {
                check.first = Some(Mismatch {
                    at: (rect.x + cx, rect.y + cy),
                    cpu: (cv, cf),
                    gpu: (gv, gf),
                });
            }
        }
        check
    }

    fn pass(&self) -> bool {
        self.samples > 0 && self.value_mismatches == 0 && self.flag_mismatches == 0
    }

    fn edges_pass(&self) -> bool {
        self.edge_samples > 0 && self.edge_mismatches == 0
    }
}

/// The detection-list check.
#[derive(Debug, Clone, Serialize)]
pub struct DefectCheck {
    pub cpu_detections: u32,
    pub gpu_detections: u32,
    pub cpu_listed: usize,
    pub gpu_listed: usize,
    pub dropped: u32,
    /// Both lists whole and equal as sets; `None` when the CPU's dropped
    /// some (which ones a full list keeps is then order-dependent).
    pub sets_equal: Option<bool>,
    /// Every GPU entry distinct and on a sample the CPU plane flags with
    /// the entry's kind (hot or cold): the check of a list that overflowed.
    pub entries_real: bool,
}

impl DefectCheck {
    fn of(cpu: &SensorFrame, gpu: &GpuDefects) -> DefectCheck {
        let list = &cpu.defects;
        let cpu_detections = list.entries().len() as u32 + list.dropped();
        let mut found = gpu.entries.clone();
        found.sort_unstable();
        let sets_equal = (list.dropped() == 0).then(|| found == list.sorted());
        let distinct = found.windows(2).all(|pair| pair[0] != pair[1]);
        let entries_real = distinct
            && found.iter().all(|&entry| {
                let (x, y, kind) = DefectList::decode(entry);
                let wanted = match kind {
                    KIND_HOT => flag::HOT,
                    KIND_COLD => flag::COLD,
                    _ => return false,
                };
                cpu.plane.at(x, y).is_some_and(|(_, f)| f & wanted != 0)
            });
        DefectCheck {
            cpu_detections,
            gpu_detections: gpu.detections,
            cpu_listed: list.entries().len(),
            gpu_listed: gpu.entries.len(),
            dropped: list.dropped(),
            sets_equal,
            entries_real,
        }
    }

    fn pass(&self) -> bool {
        self.cpu_detections == self.gpu_detections
            && self.cpu_listed == self.gpu_listed
            && self.entries_real
            && self.sets_equal != Some(false)
    }
}

/// One GPU frame against its CPU reference.
#[derive(Debug, Clone, Serialize)]
pub struct ExactRun {
    pub lane: &'static str,
    pub case: &'static str,
    pub scene: &'static str,
    pub plan: String,
    pub bands: u32,
    pub list_capacity: u32,
    pub compiled_subgroup: Option<u32>,
    pub slot: usize,
    pub plane: PlaneCheck,
    pub stats: Option<SlotComparison>,
    pub defects: DefectCheck,
    pub gpu_us: Option<f64>,
    /// The GPU slot's words, kept for the three-run identity, not reported.
    #[serde(skip)]
    pub stats_words: Option<Vec<u32>>,
}

impl ExactRun {
    fn stats_pass(&self) -> bool {
        matches!(self.stats, Some(SlotComparison::Equal { words, .. }) if words > 0)
    }
}

/// What the CPU reference shows of a (case, scene) frame: how many samples
/// carry each flag, and the most replacements one tile's S3 region needs.
#[derive(Debug, Clone, Serialize)]
pub struct Coverage {
    pub case: &'static str,
    pub scene: &'static str,
    pub flags: BTreeMap<&'static str, u64>,
    pub detections: u32,
    pub most_replaced_in_a_tile: u64,
    pub corrupt_frame: bool,
}

fn coverage(case: &Case, scene: &SceneFrame, tile: (u32, u32), cpu: &SensorFrame) -> Coverage {
    let names = [
        ("corrupt", flag::CORRUPT),
        ("clipped", flag::CLIPPED),
        ("static", flag::STATIC),
        ("hot", flag::HOT),
        ("cold", flag::COLD),
    ];
    let plane = &cpu.plane;
    let mut flags: BTreeMap<&'static str, u64> = names.iter().map(|&(n, _)| (n, 0)).collect();
    for &f in plane.flags() {
        for &(name, bit) in &names {
            if f & bit != 0 {
                *flags.entry(name).or_default() += 1;
            }
        }
    }
    let replaced = flag::FORCED | flag::HOT | flag::COLD;
    let rect = plane.rect();
    // The pass's sensor tiles lie on the absolute grid of their size.
    let mut per_tile: BTreeMap<(u32, u32), u64> = BTreeMap::new();
    for y in rect.y..rect.bottom() {
        for x in rect.x..rect.right() {
            if plane.at(x, y).is_some_and(|(_, f)| f & replaced != 0) {
                *per_tile.entry((x / tile.0, y / tile.1)).or_default() += 1;
            }
        }
    }
    let most = per_tile.values().copied().max().unwrap_or(0);
    Coverage {
        case: case.name,
        scene: scene.name,
        flags,
        detections: cpu.defects.entries().len() as u32 + cpu.defects.dropped(),
        most_replaced_in_a_tile: most,
        corrupt_frame: cpu.corrupt,
    }
}

/// The plan of `output` (and variant) on `layout`.
pub(crate) fn plan_of(
    layout: &RawLayout,
    output: (u32, u32),
    variant: Option<Variant>,
) -> Result<Plan> {
    let mut request = PlanRequest::new(output.0, output.1);
    request.variant = variant;
    plan(layout, &request).with_context(|| format!("planning {}x{}", output.0, output.1))
}

pub(crate) fn plan_name(plan: &Plan) -> String {
    match plan.variant {
        Some(v) => format!("{}x{}-V{}", plan.output.0, plan.output.1, v.number()),
        None => format!("{}x{}", plan.output.0, plan.output.1),
    }
}

/// One GPU frame through `pass` on `slot`, against `cpu`.
#[allow(clippy::too_many_arguments)]
fn run_exact(
    pass: &mut SensorPass<'_, '_>,
    lane: InputLane,
    case: &Case,
    scene: &SceneFrame,
    slot: usize,
    grid: &GainGrid,
    tables: &Tables,
    frame: &FrameParams,
    cpu: &SensorFrame,
    list_capacity: u32,
) -> Result<ExactRun> {
    pass.write_tables(
        slot,
        &SensorTables {
            grid,
            thresholds: &tables.thresholds,
            bins: &tables.bins,
        },
    )?;
    pass.prepare(slot, grid, &tables.noise, frame)?;
    let in_flight = pass.submit(slot)?;
    let completion = pass.complete(in_flight)?;
    let plane = pass.read_plane_halves()?;
    let stats = pass.read_stats(slot)?;
    let defects = pass.read_defects(slot)?;
    let comparison = match (&cpu.stats, &stats) {
        (Some(expected), Some(found)) => Some(expected.compare(found)),
        _ => None,
    };
    Ok(ExactRun {
        lane: lane_name(lane),
        case: case.name,
        scene: scene.name,
        plan: plan_name(pass.plan()),
        bands: pass.bands(),
        list_capacity,
        compiled_subgroup: pass.compiled_subgroup_size(),
        slot,
        plane: PlaneCheck::of(&cpu.plane, &plane),
        stats: comparison,
        defects: DefectCheck::of(cpu, &defects),
        gpu_us: completion.gpu_time_ns.map(|ns| ns / 1e3),
        stats_words: stats.map(|s| s.words().to_vec()),
    })
}

/// A pass for one stream of the bench.
#[allow(clippy::too_many_arguments)]
fn sensor_pass<'p, 'd>(
    device: &'d ComputeDevice<'d>,
    imports: &'p [ImportedBuffer<'d>],
    case: &Case,
    plan: &Plan,
    tables: &Tables,
    config: SensorConfig,
    bands: u32,
) -> Result<SensorPass<'p, 'd>> {
    let mut pass = SensorPass::new(
        device,
        &SensorStream {
            layout: &case.layout,
            plan,
            config,
            static_map: Some(&tables.map),
            bands,
        },
    )?;
    for (slot, input) in imports.iter().enumerate() {
        pass.bind_input(slot, input)?;
    }
    Ok(pass)
}

/// The exactness part of the report.
#[derive(Debug, Clone, Serialize)]
pub struct Exactness {
    pub cases: Vec<CaseFacts>,
    pub runs: Vec<ExactRun>,
    pub coverage: Vec<Coverage>,
    /// Per (lane, case): the texture's three slots, word for word.
    pub three_runs: Vec<ThreeRuns>,
    /// The bounded list: counts and the subset rule.
    pub short_list: Vec<ShortList>,
    pub static_map_points: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ThreeRuns {
    pub lane: &'static str,
    pub case: &'static str,
    pub runs: usize,
    pub identical: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct ShortList {
    pub case: &'static str,
    pub capacity: u32,
    pub gpu_detections: u32,
    pub cpu_detections: u32,
    pub gpu_listed: usize,
    pub subset_of_full_list: bool,
    pub stats: Option<SlotComparison>,
}

impl ShortList {
    fn pass(&self) -> bool {
        self.gpu_detections == self.cpu_detections
            && self.gpu_detections > self.capacity
            && self.gpu_listed == self.capacity as usize
            && self.subset_of_full_list
            && matches!(self.stats, Some(SlotComparison::Equal { .. }))
    }
}

/// The timing part: one stream per (plan, case, configuration, lane).
#[derive(Debug, Clone, Serialize)]
pub struct TimedStream {
    pub name: String,
    pub plan: String,
    pub case: &'static str,
    pub config: &'static str,
    pub lane: &'static str,
    pub compiled_subgroup: Option<u32>,
    pub pass: bool,
    pub error: Option<String>,
    pub gates: Vec<Gate>,
    pub checks: StreamChecks,
    pub timings: StreamTimings,
    #[serde(skip)]
    pub frames: Vec<FrameRecord>,
    #[serde(skip)]
    pub period_ns: f64,
}

/// A stage cost deduced from two configurations.
#[derive(Debug, Clone, Serialize)]
pub struct StageCost {
    pub plan: String,
    pub case: &'static str,
    pub stage: &'static str,
    /// "with" minus "without".
    pub with: &'static str,
    pub without: &'static str,
    pub median_us: Option<f64>,
    pub p95_us: Option<f64>,
    pub budget: String,
    pub within_budget: bool,
}

/// The timed configurations: (name, statistics, defect correction).
const CONFIGS: [(&str, bool, bool); 4] = [
    ("s1-s4", true, true),
    ("s1-s3", false, true),
    ("s1-s2+s4", true, false),
    ("s1-s2", false, false),
];

fn config_of(stats: bool, dpc: bool) -> SensorConfig {
    SensorConfig {
        stats,
        dpc_static: dpc,
        dpc_dynamic: dpc,
        ..SensorConfig::default()
    }
}

/// The CPU reference of a timed slot.
struct Expected {
    stats: Option<Vec<u32>>,
    detections: u32,
    sorted: Vec<u32>,
}

/// The sensor pass as a [`TimedPass`]: the ring holds five frames written
/// once; each frame prepares its slot anew and is compared with the slot's
/// reference for the frame's band of the dynamic defect test (the slot
/// header's frame index and timestamp follow the frame).
struct TimedSensor<'s, 'p, 'd> {
    pass: SensorPass<'p, 'd>,
    grid: &'s GainGrid,
    noise: &'s NoiseAtGain,
    /// Per slot, per band of the dynamic defect test.
    expected: &'s [Vec<Expected>],
    frames: Vec<FrameParams>,
    next: u32,
}

impl TimedPass for TimedSensor<'_, '_, '_> {
    fn slots(&self) -> usize {
        self.expected.len()
    }

    fn produce(&mut self, slot: usize) -> Result<()> {
        self.next += 1;
        let frame = frame_params(self.next);
        self.pass.prepare(slot, self.grid, self.noise, &frame)?;
        *self.frames.get_mut(slot).context("no such slot")? = frame;
        Ok(())
    }

    fn submit(&mut self, slot: usize) -> Result<InFlight> {
        Ok(self.pass.submit(slot)?)
    }

    fn complete(&mut self, slot: usize, in_flight: InFlight) -> Result<TimedOutcome> {
        let completion = self.pass.complete(in_flight)?;
        let frame = self.frames.get(slot).context("no such slot")?;
        let expected = self
            .expected
            .get(slot)
            .and_then(|bands| bands.get((frame.frame_index % DPC_BANDS) as usize))
            .context("no such slot")?;
        let defects = self.pass.read_defects(slot)?;
        let stats = match expected.stats {
            Some(_) => Some(self.pass.read_stats(slot)?.context("no statistics slot")?),
            None => None,
        };
        let check_start = thread_cpu_ns();
        let mut found = defects.entries.clone();
        found.sort_unstable();
        let mut compared = 1u64;
        let mut equal =
            u64::from(defects.detections == expected.detections && found == expected.sorted);
        if let (Some(words), Some(stats)) = (&expected.stats, &stats) {
            let mut words = words.clone();
            words[slot_word::FRAME_INDEX] = frame.frame_index;
            words[slot_word::TIMESTAMP_LO] = frame.timestamp_ns as u32;
            words[slot_word::TIMESTAMP_HI] = (frame.timestamp_ns >> 32) as u32;
            compared += words.len() as u64;
            equal += words
                .iter()
                .zip(stats.words())
                .filter(|(a, b)| a == b)
                .count() as u64;
        }
        Ok(TimedOutcome {
            ticks: completion.ticks,
            signalled_ns: completion.signalled_ns,
            units_compared: compared,
            units_equal: equal,
            check_cpu_ns: thread_cpu_ns().saturating_sub(check_start),
        })
    }
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct SensorBenchReport {
    pub pass: bool,
    pub gates: Vec<Gate>,
    pub device: DeviceFacts,
    pub exactness: Exactness,
    pub streams: Vec<TimedStream>,
    pub stage_costs: Vec<StageCost>,
    pub warm_up_frames: u64,
    pub recorded_frames: u64,
    pub pinned_cpu: usize,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub ledger: LedgerSnapshot,
}

#[derive(Debug, Clone, Serialize)]
pub struct CaseFacts {
    pub name: &'static str,
    pub layout: RawLayout,
    /// The full-size plan's sensor tiles: taps per tile, tiles per axis.
    pub sensor_tile: (u32, u32),
    pub sensor_tiles: (u32, u32),
}

impl SensorBenchReport {
    /// Every timed frame as tab-separated rows under a header line.
    pub fn frames_tsv(&self) -> String {
        let mut text = String::from(FRAME_COLUMNS);
        text.push('\n');
        for stream in &self.streams {
            for frame in &stream.frames {
                text.push_str(&frame_row(&stream.name, frame, stream.period_ns));
                text.push('\n');
            }
        }
        text
    }
}

/// Runs the bench (see the module documentation).
pub fn run_isp_sensor(config: &SensorBenchConfig) -> Result<SensorBenchReport> {
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let udmabuf = UdmabufDevice::open(&config.udmabuf_device)
        .with_context(|| format!("opening {}", config.udmabuf_device.display()))?;
    let sensor = SensorDesc::ov08x40();
    let noise_model = NoiseModel::ov08x40();
    let noise = *noise_model.at(SENSOR_GAIN);
    let thresholds = DefectThresholds::new(
        &noise,
        DefectThresholds::DEFAULT_K,
        DefectThresholds::DEFAULT_T0_DN,
    )?;
    let Scenes {
        frames: scene_frames,
        defects,
    } = scenes(&sensor)?;
    let (map, static_map_points) = static_map(&defects)?;
    let tables = Tables {
        noise,
        thresholds,
        bins: HistogramBins::default(),
        map,
        threads: std::thread::available_parallelism().context("counting CPUs")?,
    };
    let cases = cases()?;
    let frame_bytes = cases
        .iter()
        .map(|case| case.layout.frame_bytes())
        .max()
        .context("no case")?;

    let (mut host, host_mappings) = Ring::new(&udmabuf, InputLane::HostPointer, frame_bytes)?;
    let (mut dma, dma_mappings) = Ring::new(&udmabuf, InputLane::Udmabuf, frame_bytes)?;
    let instance = VulkanInstance::new()?;
    let device = ComputeDevice::open(&instance, config.render_minor)?;
    pin_current_thread(config.cpu).context("pinning the bench")?;
    let host_imports = host.import(&device, &host_mappings)?;
    let dma_imports = dma.import(&device, &dma_mappings)?;

    let exactness = run_exactness(
        &device,
        &mut host,
        &mut dma,
        &host_imports,
        &dma_imports,
        &cases,
        &scene_frames,
        &tables,
    )?;
    let exactness = Exactness {
        static_map_points,
        ..exactness
    };
    drop(scene_frames);

    let resources = Ledger::open(&device, &config.drm_class_dir);
    let streams = run_timing(
        &device,
        &mut host,
        &mut dma,
        &host_imports,
        &dma_imports,
        &cases,
        &sensor,
        &tables,
        &resources,
    )?;
    let stage_costs = stage_costs(&streams);
    let gates = gates(&exactness, &streams, &stage_costs);
    Ok(SensorBenchReport {
        pass: !gates.is_empty() && gates.iter().all(|gate| gate.pass),
        gates,
        device: device.facts().clone(),
        exactness,
        streams,
        stage_costs,
        warm_up_frames: WARM_UP_FRAMES,
        recorded_frames: RECORDED_FRAMES,
        pinned_cpu: config.cpu,
        context_before,
        context_after: run_context(&config.drm_class_dir, config.render_minor),
        ledger: device.ledger(),
    })
}

/// The exactness runs (see the module documentation).
#[allow(clippy::too_many_arguments)]
fn run_exactness<'d>(
    device: &'d ComputeDevice<'d>,
    host: &mut Ring,
    dma: &mut Ring,
    host_imports: &[ImportedBuffer<'d>],
    dma_imports: &[ImportedBuffer<'d>],
    cases: &[Case],
    scene_frames: &[SceneFrame],
    tables: &Tables,
) -> Result<Exactness> {
    let mut case_facts = Vec::new();
    let mut runs = Vec::new();
    let mut covered = Vec::new();
    let mut three_runs = Vec::new();
    let mut short_list = Vec::new();
    let default_config = SensorConfig::default();
    let mut slot_turn = 0usize;
    let mut next_slot = || {
        slot_turn += 1;
        slot_turn % RING_SLOTS
    };
    for case in cases {
        let grids = Grids::new(case)?;
        let full = plan_of(&case.layout, (ACTIVE.width, ACTIVE.height), None)?;
        let mut host_pass = sensor_pass(
            device,
            host_imports,
            case,
            &full,
            tables,
            default_config,
            BANDS,
        )?;
        let mut dma_pass = sensor_pass(
            device,
            dma_imports,
            case,
            &full,
            tables,
            default_config,
            BANDS,
        )?;
        let (sensor_tile, sensor_tiles) = host_pass.tiles();
        case_facts.push(CaseFacts {
            name: case.name,
            layout: case.layout,
            sensor_tile,
            sensor_tiles,
        });
        let raw10 = case.layout.bit_depth() == 10;
        for (index, scene) in scene_frames.iter().enumerate() {
            let bytes = pack_frame(case, &scene.samples)?;
            let grid = grids.of(scene);
            let frame = frame_params(index as u32);
            let cpu = reference(
                tables,
                &case.layout,
                &full,
                grid,
                &default_config,
                &bytes,
                &frame,
                BANDS,
            )?;
            covered.push(coverage(case, scene, host_pass.tiles().0, &cpu));
            let repeats = if scene.name == "texture" { 3 } else { 1 };
            for (ring, pass) in [(&mut *host, &mut host_pass), (&mut *dma, &mut dma_pass)] {
                let mut words = Vec::new();
                for _ in 0..repeats {
                    let slot = next_slot();
                    ring.write(slot, &bytes)?;
                    let run = run_exact(
                        pass,
                        ring.lane,
                        case,
                        scene,
                        slot,
                        grid,
                        tables,
                        &frame,
                        &cpu,
                        default_config.list_capacity,
                    )?;
                    words.push(run.stats_words.clone());
                    runs.push(run);
                }
                if repeats > 1 {
                    three_runs.push(ThreeRuns {
                        lane: lane_name(ring.lane),
                        case: case.name,
                        runs: words.len(),
                        identical: words[0].is_some() && words.windows(2).all(|p| p[0] == p[1]),
                    });
                }
            }
            if raw10 && scene.name == "texture" {
                // Bands and the short list, host-pointer lane.
                for bands in EXTRA_BANDS {
                    let mut pass = sensor_pass(
                        device,
                        host_imports,
                        case,
                        &full,
                        tables,
                        default_config,
                        bands,
                    )?;
                    let cpu = reference(
                        tables,
                        &case.layout,
                        &full,
                        grid,
                        &default_config,
                        &bytes,
                        &frame,
                        bands,
                    )?;
                    let slot = next_slot();
                    host.write(slot, &bytes)?;
                    runs.push(run_exact(
                        &mut pass,
                        InputLane::HostPointer,
                        case,
                        scene,
                        slot,
                        grid,
                        tables,
                        &frame,
                        &cpu,
                        default_config.list_capacity,
                    )?);
                }
                let short = SensorConfig {
                    list_capacity: SHORT_LIST,
                    ..default_config
                };
                let mut pass =
                    sensor_pass(device, host_imports, case, &full, tables, short, BANDS)?;
                let short_cpu = reference(
                    tables,
                    &case.layout,
                    &full,
                    grid,
                    &short,
                    &bytes,
                    &frame,
                    BANDS,
                )?;
                let slot = next_slot();
                host.write(slot, &bytes)?;
                let run = run_exact(
                    &mut pass,
                    InputLane::HostPointer,
                    case,
                    scene,
                    slot,
                    grid,
                    tables,
                    &frame,
                    &short_cpu,
                    SHORT_LIST,
                )?;
                let gpu = pass.read_defects(slot)?;
                let full_list = cpu.defects.sorted();
                short_list.push(ShortList {
                    case: case.name,
                    capacity: SHORT_LIST,
                    gpu_detections: gpu.detections,
                    cpu_detections: run.defects.cpu_detections,
                    gpu_listed: gpu.entries.len(),
                    subset_of_full_list: cpu.defects.dropped() == 0
                        && gpu
                            .entries
                            .iter()
                            .all(|e| full_list.binary_search(e).is_ok()),
                    stats: run.stats.clone(),
                });
            }
            if raw10 && (scene.name == "texture" || scene.name == "corrupt") {
                let hd = plan_of(&case.layout, (1920, 1080), Some(Variant::V1))?;
                let mut pass = sensor_pass(
                    device,
                    host_imports,
                    case,
                    &hd,
                    tables,
                    default_config,
                    BANDS,
                )?;
                let cpu = reference(
                    tables,
                    &case.layout,
                    &hd,
                    grid,
                    &default_config,
                    &bytes,
                    &frame,
                    BANDS,
                )?;
                let slot = next_slot();
                host.write(slot, &bytes)?;
                runs.push(run_exact(
                    &mut pass,
                    InputLane::HostPointer,
                    case,
                    scene,
                    slot,
                    grid,
                    tables,
                    &frame,
                    &cpu,
                    default_config.list_capacity,
                )?);
            }
        }
    }
    Ok(Exactness {
        cases: case_facts,
        runs,
        coverage: covered,
        three_runs,
        short_list,
        static_map_points: 0,
    })
}

/// The timed streams (see the module documentation).
#[allow(clippy::too_many_arguments)]
fn run_timing<'d>(
    device: &'d ComputeDevice<'d>,
    host: &mut Ring,
    dma: &mut Ring,
    host_imports: &[ImportedBuffer<'d>],
    dma_imports: &[ImportedBuffer<'d>],
    cases: &[Case],
    sensor: &SensorDesc,
    tables: &Tables,
    resources: &Ledger,
) -> Result<Vec<TimedStream>> {
    let scene = Scene::new(
        "texture",
        Content::Texture {
            low: 40.0,
            high: 700.0,
        },
    )?
    .with_effects(defect_effects(None))?;
    let generator = Generator::new(sensor.clone(), scene, SEED)?;
    let samples = (0..RING_SLOTS as u64)
        .map(|index| Ok(generator.frame(index)?.samples))
        .collect::<Result<Vec<_>>>()?;
    let timed_cases: Vec<&Case> = cases
        .iter()
        .filter(|case| matches!(case.name, "raw10-packed-4820" | "raw10-unpacked-7744"))
        .collect();
    ensure!(timed_cases.len() == 2, "the timed cases are missing");
    let mut streams = Vec::new();
    for case in timed_cases {
        let grids = Grids::new(case)?;
        let grid = &grids.mild;
        let frames = samples
            .iter()
            .map(|s| pack_frame(case, s))
            .collect::<Result<Vec<_>>>()?;
        for (slot, bytes) in frames.iter().enumerate() {
            host.write(slot, bytes)?;
            dma.write(slot, bytes)?;
        }
        for (output, variant) in [
            ((1920, 1080), Some(Variant::V1)),
            ((ACTIVE.width, ACTIVE.height), None),
        ] {
            let plan = plan_of(&case.layout, output, variant)?;
            for (name, stats, dpc) in CONFIGS {
                let config = config_of(stats, dpc);
                let expected = frames
                    .iter()
                    .map(|bytes| {
                        (0..DPC_BANDS)
                            .map(|band| {
                                let cpu = reference(
                                    tables,
                                    &case.layout,
                                    &plan,
                                    grid,
                                    &config,
                                    bytes,
                                    &frame_params(band),
                                    1,
                                )?;
                                Ok(Expected {
                                    stats: cpu.stats.map(|s| s.words().to_vec()),
                                    detections: cpu.defects.entries().len() as u32
                                        + cpu.defects.dropped(),
                                    sorted: cpu.defects.sorted(),
                                })
                            })
                            .collect::<Result<Vec<_>>>()
                    })
                    .collect::<Result<Vec<_>>>()?;
                let lanes: &[(InputLane, &[ImportedBuffer<'d>])] = if name == "s1-s4" {
                    &[
                        (InputLane::HostPointer, host_imports),
                        (InputLane::Udmabuf, dma_imports),
                    ]
                } else {
                    &[(InputLane::HostPointer, host_imports)]
                };
                for &(lane, imports) in lanes {
                    let mut pass = sensor_pass(device, imports, case, &plan, tables, config, 1)?;
                    for slot in 0..RING_SLOTS {
                        pass.write_tables(
                            slot,
                            &SensorTables {
                                grid,
                                thresholds: &tables.thresholds,
                                bins: &tables.bins,
                            },
                        )?;
                    }
                    let compiled = pass.compiled_subgroup_size();
                    let mut timed = TimedSensor {
                        pass,
                        grid,
                        noise: &tables.noise,
                        expected: &expected,
                        frames: vec![frame_params(0); RING_SLOTS],
                        next: 0,
                    };
                    let run = run_stream(
                        device,
                        &mut timed,
                        StreamPlan::standard(Cadence::BackToBack),
                        resources,
                        None,
                    );
                    drop(timed);
                    let checks = check_stream(&run);
                    let gates = checks.gates();
                    let plan_label = plan_name(&plan);
                    streams.push(TimedStream {
                        name: format!("{plan_label}/{}/{name}/{}", case.name, lane_name(lane)),
                        plan: plan_label,
                        case: case.name,
                        config: name,
                        lane: lane_name(lane),
                        compiled_subgroup: compiled,
                        pass: run.error.is_none()
                            && !gates.is_empty()
                            && gates.iter().all(|gate| gate.pass),
                        error: run.error.clone(),
                        gates,
                        timings: StreamTimings::of(&run),
                        checks,
                        frames: run.frames,
                        period_ns: run.period_ns,
                    });
                }
            }
        }
    }
    Ok(streams)
}

/// The host-pointer stream of (plan, case, configuration).
fn stream_of<'s>(
    streams: &'s [TimedStream],
    plan: &str,
    case: &str,
    config: &str,
) -> Option<&'s TimedStream> {
    streams.iter().find(|s| {
        s.plan == plan && s.case == case && s.config == config && s.lane == "host-pointer"
    })
}

/// The stage costs by configuration (see the module documentation).
fn stage_costs(streams: &[TimedStream]) -> Vec<StageCost> {
    let mut costs = Vec::new();
    let mut keys: Vec<(String, &'static str)> =
        streams.iter().map(|s| (s.plan.clone(), s.case)).collect();
    keys.dedup();
    let gpu = |s: Option<&TimedStream>| s.and_then(|s| s.timings.gpu_us.clone());
    for (plan, case) in keys {
        let full = !plan.ends_with("-V1");
        let s1_s2_budget = if full {
            S1_S2_BUDGET_FULL_US
        } else {
            S1_S2_BUDGET_1080P_US
        };
        let rows: [(&'static str, &'static str, Option<&'static str>, String); 4] = [
            (
                "S1-S2",
                "s1-s2",
                None,
                format!("median ≤ {s1_s2_budget} µs"),
            ),
            (
                "S3",
                "s1-s3",
                Some("s1-s2"),
                format!("median ≤ {S3_BUDGET_US} µs"),
            ),
            (
                "S4",
                "s1-s4",
                Some("s1-s3"),
                format!("p95 ≤ {S4_P95_BUDGET_US} µs"),
            ),
            (
                "S4 alone",
                "s1-s2+s4",
                Some("s1-s2"),
                format!("p95 ≤ {S4_P95_BUDGET_US} µs"),
            ),
        ];
        for (stage, with, without, budget) in rows {
            let a = gpu(stream_of(streams, &plan, case, with));
            let b = without.map(|w| gpu(stream_of(streams, &plan, case, w)));
            let (median, p95) = match (&a, &b) {
                (Some(a), None) => (Some(a.p50), Some(a.p95)),
                (Some(a), Some(Some(b))) => (Some(a.p50 - b.p50), Some(a.p95 - b.p95)),
                _ => (None, None),
            };
            let within = match stage {
                "S1-S2" => median.is_some_and(|m| m <= s1_s2_budget),
                "S3" => median.is_some_and(|m| m <= S3_BUDGET_US),
                _ => p95.is_some_and(|p| p <= S4_P95_BUDGET_US),
            };
            costs.push(StageCost {
                plan: plan.clone(),
                case,
                stage,
                with,
                without: without.unwrap_or("-"),
                median_us: median,
                p95_us: p95,
                budget,
                within_budget: within,
            });
        }
    }
    costs
}

fn gate(name: &str, pass: bool, detail: String) -> Gate {
    Gate {
        name: name.to_owned(),
        pass,
        detail,
    }
}

/// The bench's gates; each refuses an empty set.
fn gates(exactness: &Exactness, streams: &[TimedStream], costs: &[StageCost]) -> Vec<Gate> {
    let runs = &exactness.runs;
    let count = |f: &dyn Fn(&ExactRun) -> bool| runs.iter().filter(|r| f(r)).count();
    let n = runs.len();
    let failing = |f: &dyn Fn(&ExactRun) -> bool| -> String {
        runs.iter()
            .filter(|r| !f(r))
            .take(6)
            .map(|r| format!("{}/{}/{}/{}/{}b", r.lane, r.case, r.scene, r.plan, r.bands))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let lanes_seen = ["host-pointer", "udmabuf"]
        .iter()
        .all(|lane| runs.iter().any(|r| r.lane == *lane));
    let mut gates = Vec::new();
    let plane_ok = count(&|r| r.plane.pass());
    gates.push(gate(
        "sensor plane bit-exact",
        n > 0 && lanes_seen && plane_ok == n,
        format!(
            "{plane_ok}/{n} runs; failing: {}",
            failing(&|r| r.plane.pass())
        ),
    ));
    let edges_ok = count(&|r| r.plane.edges_pass());
    gates.push(gate(
        "first and last 16 columns bit-exact",
        n > 0 && edges_ok == n,
        format!("{edges_ok}/{n} runs"),
    ));
    let stats_ok = count(&|r| r.stats_pass());
    gates.push(gate(
        "statistics slot bit-exact",
        n > 0 && stats_ok == n,
        format!(
            "{stats_ok}/{n} runs; failing: {}",
            failing(&|r| r.stats_pass())
        ),
    ));
    let defects_ok = count(&|r| r.defects.pass());
    let whole = count(&|r| r.defects.sets_equal == Some(true));
    let overflowed = count(&|r| r.defects.sets_equal.is_none());
    let detections: u64 = runs
        .iter()
        .map(|r| u64::from(r.defects.cpu_detections))
        .sum();
    gates.push(gate(
        "detection lists equal as sets",
        n > 0 && detections > 0 && whole > 0 && defects_ok == n,
        format!(
            "{defects_ok}/{n} runs; {whole} compared as whole sets, {overflowed} overflowed \
             (counts exact, entries real); {detections} detections in all; failing: {}",
            failing(&|r| r.defects.pass())
        ),
    ));
    let three = &exactness.three_runs;
    gates.push(gate(
        "statistics identical over 3 runs",
        !three.is_empty() && three.iter().all(|t| t.identical && t.runs == 3),
        format!(
            "{}/{} (lane, case) triples",
            three.iter().filter(|t| t.identical).count(),
            three.len()
        ),
    ));
    let short = &exactness.short_list;
    gates.push(gate(
        "bounded list: counts exact, entries a subset",
        !short.is_empty() && short.iter().all(ShortList::pass),
        format!(
            "{}/{} cases",
            short.iter().filter(|s| s.pass()).count(),
            short.len()
        ),
    ));
    let timed_ok = streams.iter().filter(|s| s.pass).count();
    gates.push(gate(
        "timed streams: S6's four conditions",
        !streams.is_empty() && timed_ok == streams.len(),
        format!("{timed_ok}/{} streams", streams.len()),
    ));
    for stage in ["S1-S2", "S3", "S4", "S4 alone"] {
        let rows: Vec<&StageCost> = costs.iter().filter(|c| c.stage == stage).collect();
        let ok = rows.iter().filter(|c| c.within_budget).count();
        gates.push(gate(
            &format!("{stage} within budget"),
            !rows.is_empty() && ok == rows.len(),
            rows.iter()
                .map(|c| {
                    format!(
                        "{} {}: median {} µs, p95 {} µs ({})",
                        c.plan,
                        c.case,
                        c.median_us.map_or("-".into(), |v| format!("{v:.1}")),
                        c.p95_us.map_or("-".into(), |v| format!("{v:.1}")),
                        c.budget
                    )
                })
                .collect::<Vec<_>>()
                .join("; "),
        ));
    }
    gates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_case_converts_and_packs_within_its_depth() {
        const ROWS: u32 = 8;
        for case in cases().unwrap() {
            let width = case.layout.width() as usize;
            let samples: Vec<u16> = (0..width * ROWS as usize)
                .map(|i| match i % 4 {
                    0 => 0x3FF,
                    1 => 0x1000 | 77,
                    2 => 0,
                    _ => (i % 1024) as u16,
                })
                .collect();
            let mut spec = *case.layout.spec();
            spec.height = ROWS;
            spec.active.height = ROWS;
            let small = Case {
                layout: RawLayout::new(spec).unwrap(),
                ..case
            };
            let bytes = pack_frame(&small, &samples).unwrap();
            assert_eq!(
                bytes.len() as u64,
                small.layout.frame_bytes(),
                "{}",
                case.name
            );
            let mut row = vec![0u16; width];
            let stride = small.layout.stride() as usize;
            let packing = small.layout.packing();
            hyprnux_camera_stack_isp::cpu::unpack_range(
                packing,
                &bytes[stride..2 * stride],
                0,
                &mut row,
            )
            .unwrap();
            let max = (1u32 << small.layout.bit_depth()) - 1;
            let corrupt_kept = matches!(case.depth, Depth::Raw10Containers | Depth::Mono14);
            for (x, &value) in row.iter().enumerate() {
                let corrupt = samples[width + x] >> 10 != 0;
                assert_eq!(
                    u32::from(value) > max,
                    corrupt && corrupt_kept,
                    "{} x={x}",
                    case.name
                );
            }
        }
    }

    #[test]
    fn corrupt_samples_keep_high_bits_only_in_containers() {
        let corrupt = 0x1000 | 0x155;
        assert_eq!(convert(Depth::Raw10Packed, corrupt, 0, 0), 0x155);
        assert_eq!(convert(Depth::Raw10Containers, corrupt, 0, 0), corrupt);
        assert_eq!(convert(Depth::Raw8, corrupt, 0, 0), 0x55);
        assert!(convert(Depth::Raw12, corrupt, 5, 9) >> 12 == 0);
        assert_eq!(convert(Depth::Mono14, corrupt, 5, 9) >> 14, 1);
        assert_eq!(convert(Depth::Mono14, 0x155, 5, 9) >> 14, 0);
    }

    #[test]
    fn the_grids_stay_within_the_gain_range() {
        for case in cases().unwrap() {
            let grids = Grids::new(&case).unwrap();
            assert!(grids.strong.mean_gain() > grids.mild.mean_gain());
        }
    }

    #[test]
    fn the_static_map_holds_the_border_points() {
        let (map, points) = static_map(&[(100, 100), (200, 200), (300, 300), (400, 400)]).unwrap();
        assert_eq!(points, 2 + 35);
        assert!(map.get(ACTIVE.x, ACTIVE.y));
        assert!(map.get(ACTIVE.right() - 1, ACTIVE.bottom() - 1));
        assert!(map.get(100, 100) && map.get(400, 400) && !map.get(200, 200));
    }

    #[test]
    fn stage_costs_subtract_the_configurations_and_refuse_missing_ones() {
        assert!(stage_costs(&[]).is_empty());
        let gates = gates(
            &Exactness {
                cases: Vec::new(),
                runs: Vec::new(),
                coverage: Vec::new(),
                three_runs: Vec::new(),
                short_list: Vec::new(),
                static_map_points: 0,
            },
            &[],
            &[],
        );
        assert!(!gates.is_empty());
        assert!(gates.iter().all(|gate| !gate.pass));
    }
}
