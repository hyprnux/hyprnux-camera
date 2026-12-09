//! S1: the ISP seams the daemon's real pipeline needs.
//!
//! - **bind_output.** An NV12 stream (1280x720 and 1920x1080 on the sense
//!   front, 3852x2176 on the passes front) runs on two passes over the same
//!   frames: one with the pass's own outputs (`IspPass::new`, read back by
//!   `read_output`), one made for bound outputs
//!   (`IspPass::with_bound_outputs`) whose slot 0 writes a udmabuf over a
//!   memfd (lane O0a) and slot 1 the memfd's device mapping (lane O0b). Per
//!   frame, the bound pass's S5 records equal the owned pass's, and on the
//!   sense front `cpu::fold`'s (after the CPU's sensor domain) record for
//!   record; the bound output's samples equal the owned output's byte for
//!   byte; and the owned output passes P1 against the CPU lane (L2).
//!   Whether the consumer's plain read of a bound output, before it evicts
//!   its cached lines, already sees the GPU's bytes is printed.
//! - **Statistics with no allocation.** `read_stats_into` into buffers made
//!   once (`stats_buffers`) makes 0 heap allocations on this thread (a
//!   counting allocator), and gives the same slot and defect list as the
//!   allocating `read_stats` and `read_defects`. The allocations of the rest
//!   of the frame path are printed.
//! - **Admission.** `admission_table` for the packed (4820 bytes a line) and
//!   unpacked (7712) layouts, printed whole: 1280x720, 1920x1080,
//!   3840x2160 and 3852x2176 are admitted in NV12 on both.
//!
//! The GPU part runs only on the Intel GPU: it refuses to start unless
//! VK_ICD_FILENAMES names the Intel ICD alone, and skips (printing why)
//! without an Intel render node or /dev/udmabuf.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

thread_local! {
    static ALLOCATIONS: Cell<u64> = const { Cell::new(0) };
}

struct Counting;

// SAFETY: every call forwards to the system allocator with the caller's
// arguments; the count is a const-initialised thread-local `Cell`, which
// neither allocates nor runs a destructor.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: the caller upholds `GlobalAlloc::alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from `System` through `alloc` or `realloc`.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        // SAFETY: the caller upholds `GlobalAlloc::realloc`'s contract.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

fn allocations() -> u64 {
    ALLOCATIONS.with(Cell::get)
}

#[cfg(test)]
mod seams {
    use std::num::NonZeroUsize;
    use std::path::Path;

    use hyprnux_camera_stack_gpu::{ComputeDevice, ImportMemoryType, RenderMinor, VulkanInstance};
    use hyprnux_camera_stack_isp::abi::s5;
    use hyprnux_camera_stack_isp::cpu::{
        pack_line, run_fold, run_sensor_domain, FoldInput, L2Lane, OpponentPlanes, SensorInput,
    };
    use hyprnux_camera_stack_isp::{
        admission_table, ov08x40, stream_plan, DefectMap, DefectThresholds, Finish, FoldTables,
        FrameParams, Front, GainGrid, HistogramBins, IspPass, IspStream, NoiseAtGain, NoiseModel,
        OutputFormat, OutputLayout, Packing, PlanRequest, RawLayout, Rect, SensorConfig,
        SensorTables, StreamConfig, StreamTables,
    };
    use hyprnux_camera_stack_uapi::{store_fence, MappedMemfd, SealedMemfd, UdmabufDevice};

    use super::allocations;

    const PACKED_STRIDE: u32 = 4820;
    const UNPACKED_STRIDE: u32 = 7712;
    const FRAMES: u32 = 6;
    const PAGE: u64 = 4096;

    fn print_table(name: &str, layout: &RawLayout) {
        let rows = admission_table(layout);
        eprintln!(
            "S1 admission table, {name} layout ({} bytes a line):",
            layout.stride()
        );
        for row in &rows {
            eprintln!(
                "S1 admission {name} {}x{} {:?}: {} {}",
                row.size.0,
                row.size.1,
                row.format,
                match row.front {
                    Some(Front::Sense) => "admitted, sense front",
                    Some(Front::Passes) => "admitted, passes front; the sense front refuses it:",
                    None => "REFUSED:",
                },
                row.reason.as_deref().unwrap_or("")
            );
        }
        for size in [(1280, 720), (1920, 1080), (3840, 2160), (3852, 2176)] {
            let row = rows
                .iter()
                .find(|r| r.size == size && r.format == OutputFormat::Nv12)
                .unwrap();
            assert!(
                row.front.is_some(),
                "{name} {size:?} NV12 refused: {:?}",
                row.reason
            );
        }
        let admitted = rows.iter().filter(|r| r.front.is_some()).count();
        let sense = rows
            .iter()
            .filter(|r| r.front == Some(Front::Sense))
            .count();
        eprintln!(
            "S1 admission {name}: {admitted} of {} admitted, {sense} on the sense front",
            rows.len()
        );
    }

    /// The admission table of both layouts, printed whole.
    #[test]
    fn the_admission_table_admits_the_measured_sizes() {
        print_table(
            "packed",
            &ov08x40(Packing::Csi2Raw10, PACKED_STRIDE).unwrap(),
        );
        print_table(
            "unpacked",
            &ov08x40(Packing::Unpacked16, UNPACKED_STRIDE).unwrap(),
        );
    }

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

    /// Frame `k`: a smooth scene with a saturated patch, moving with `k`.
    fn frame(layout: &RawLayout, k: u32) -> Vec<u8> {
        let (w, h) = (layout.width(), layout.height());
        let stride = layout.stride() as usize;
        let mut bytes = vec![0u8; layout.frame_bytes() as usize];
        let mut row = vec![0u16; w as usize];
        let patch = Rect {
            x: 1400 + 8 * k,
            y: 1000,
            width: 9,
            height: 7,
        };
        for (y, line) in (0..h).zip(bytes.chunks_exact_mut(stride)) {
            for (x, v) in (0..w).zip(row.iter_mut()) {
                let inside =
                    x >= patch.x && x < patch.right() && y >= patch.y && y < patch.bottom();
                let level = 300.0
                    + 180.0 * (f64::from(x + 5 * k) / 37.0).sin()
                    + 120.0 * (f64::from(y) / 53.0).cos();
                *v = if inside { 1023 } else { level.round() as u16 };
            }
            pack_line(layout.packing(), &row, line).unwrap();
        }
        bytes
    }

    /// A shading that rises toward the corners (gain 1 to 1.5) and a motif
    /// within ±3 % per phase.
    fn grid(layout: &RawLayout) -> GainGrid {
        let (nx, ny) = hyprnux_camera_stack_isp::tables::DEFAULT_GRID_NODES;
        let plane: Vec<u16> = (0..ny)
            .flat_map(|j| (0..nx).map(move |i| (i, j)))
            .map(|(i, j)| {
                let u = f64::from(i) / f64::from(nx - 1) * 2.0 - 1.0;
                let v = f64::from(j) / f64::from(ny - 1) * 2.0 - 1.0;
                (4096.0 * (1.0 + 0.25 * (u * u + v * v))).round() as u16
            })
            .collect();
        let motif: [u16; 16] = std::array::from_fn(|p| 3973 + ((p as u16 * 89) % 247));
        GainGrid::combine(
            7,
            (layout.width(), layout.height()),
            &motif,
            (0, 0),
            [&plane, &plane, &plane, &plane],
            (nx, ny),
        )
        .unwrap()
    }

    /// `cpu::fold`'s output as S5 records (`abi::s5`'s layout).
    fn fold_records(out: &OpponentPlanes, clip: &[f32]) -> Vec<u32> {
        let (w, h) = (out.width() as usize, out.height() as usize);
        let (y, c1, c2) = (out.y(), out.c1(), out.c2());
        let mut words = Vec::with_capacity(w * h);
        for cy in 0..h / 2 {
            for cx in 0..w / 2 {
                let at = |dx: usize, dy: usize| (2 * cy + dy) * w + 2 * cx + dx;
                let yc = |dx, dy| s5::y_code(y[at(dx, dy)]);
                let kc = |dx, dy| s5::k_code(clip[at(dx, dy)]);
                let c = cy * (w / 2) + cx;
                words.extend([
                    yc(0, 0) | (yc(1, 0) << 16),
                    yc(0, 1) | (yc(1, 1) << 16),
                    s5::c_code(c1[c]) | (s5::c_code(c2[c]) << 16),
                    kc(0, 0) | (kc(1, 0) << 8) | (kc(0, 1) << 16) | (kc(1, 1) << 24),
                ]);
            }
        }
        words
    }

    /// A page-rounded memfd of at least `bytes`, mapped for the CPU.
    fn memfd(name: &std::ffi::CStr, bytes: u64) -> MappedMemfd {
        let size = bytes.div_ceil(PAGE) * PAGE;
        SealedMemfd::create(name, size)
            .unwrap()
            .into_mapped()
            .unwrap()
    }

    /// The first `len` bytes of `mapped`, read as a consumer reads them.
    fn read_bytes(mapped: &MappedMemfd, len: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(len.div_ceil(8) * 8);
        for offset in (0..len).step_by(8) {
            out.extend_from_slice(&mapped.load_u64(offset).unwrap().to_le_bytes());
        }
        out.truncate(len);
        out
    }

    /// The sample bytes (every plane's rows, `row_bytes` of each) that
    /// differ between `a` and `b`. A row's padding and the layout's tail
    /// are not part of the frame: the kernels leave them alone, so a bound
    /// output keeps there whatever its owner put.
    fn sample_diffs(layout: &OutputLayout, a: &[u8], b: &[u8]) -> u64 {
        let mut far = 0;
        for plane in layout.planes() {
            for row in 0..u64::from(plane.rows) {
                let at = usize::try_from(plane.offset + row * u64::from(plane.stride)).unwrap();
                let end = at + plane.row_bytes as usize;
                far += a[at..end]
                    .iter()
                    .zip(&b[at..end])
                    .filter(|(x, y)| x != y)
                    .count() as u64;
            }
        }
        far
    }

    /// Runs `slot`'s prepared frame to its end (one rerun at most).
    fn run(pass: &mut IspPass<'_, '_>, slot: usize) {
        for _ in 0..2 {
            let in_flight = pass.submit(slot).unwrap();
            pass.complete(in_flight).unwrap();
            if let Finish::Done(_) = pass.finish(slot, false).unwrap() {
                return;
            }
        }
        panic!("slot {slot}: a second rerun");
    }

    /// What every case shares: the sensor's tables, the device, udmabuf.
    struct Bench<'i> {
        layout: RawLayout,
        grid: GainGrid,
        noise: NoiseAtGain,
        thresholds: DefectThresholds,
        bins: HistogramBins,
        map: DefectMap,
        threads: NonZeroUsize,
        device: ComputeDevice<'i>,
        udmabuf: UdmabufDevice,
    }

    #[test]
    fn bound_outputs_are_exact_and_statistics_read_without_allocation() {
        let minor = match intel_render_minor() {
            Ok(minor) => minor,
            Err(why) => {
                eprintln!("S1 bind_output SKIPPED: {why}");
                return;
            }
        };
        let Ok(udmabuf) = UdmabufDevice::open(Path::new("/dev/udmabuf")) else {
            eprintln!("S1 bind_output SKIPPED: /dev/udmabuf does not open");
            return;
        };
        let layout = ov08x40(Packing::Csi2Raw10, PACKED_STRIDE).unwrap();
        let noise = *NoiseModel::ov08x40().at(4.0);
        let thresholds = DefectThresholds::new(
            &noise,
            DefectThresholds::DEFAULT_K,
            DefectThresholds::DEFAULT_T0_DN,
        )
        .unwrap();
        let points = [(1000, 600), (1801, 901), (2502, 1203), (3001, 1700)];
        let map = DefectMap::from_points(layout.width(), layout.height(), &points).unwrap();
        let instance = VulkanInstance::new().unwrap();
        let device = ComputeDevice::open(&instance, minor).unwrap();
        assert_eq!(device.facts().adapter.vendor_id, 0x8086);
        let bench = Bench {
            grid: grid(&layout),
            layout,
            noise,
            thresholds,
            bins: HistogramBins::default(),
            map,
            threads: NonZeroUsize::new(4).unwrap(),
            device,
            udmabuf,
        };
        bind_case(&bench, (1280, 720), Front::Sense, FRAMES);
        bind_case(&bench, (1920, 1080), Front::Sense, 2);
        bind_case(&bench, (3852, 2176), Front::Passes, 2);
        let ledger = bench.device.ledger();
        assert_eq!(ledger.frame_copies, 0);
        eprintln!(
            "S1 bind_output ledger: {} dma-buf imports, {} host imports, {} live, {} owned \
             allocations ({} live), {} frame copies",
            ledger.imported_dma_buf_allocations,
            ledger.imported_host_allocations,
            ledger.imported_live,
            ledger.owned_allocation_bytes.len(),
            ledger.owned_live,
            ledger.frame_copies
        );
    }

    /// One size: `frames` frames through the owned-output pass and the
    /// bound one, judged as the module documentation says. On the sense
    /// front the S5 records are judged against `cpu::fold`; on the passes
    /// front (no reduce plan, so no fold) the output is judged by P1
    /// against the CPU lane and by the owned output.
    fn bind_case(bench: &Bench<'_>, size: (u32, u32), want: Front, frames: u32) {
        let Bench {
            layout,
            grid,
            noise,
            thresholds,
            bins,
            map,
            threads,
            device,
            udmabuf,
        } = bench;
        let (layout, threads) = (layout, *threads);
        let name = format!("{}x{}", size.0, size.1);
        let sensor = SensorConfig::default();
        // The daemon's plan: per-phase sums on the passes front.
        let plan = stream_plan(layout, &PlanRequest::new(size.0, size.1), &sensor, true).unwrap();
        let config = StreamConfig::default();
        assert_eq!(config.format, OutputFormat::Nv12);
        let tables = StreamTables::new(layout, &plan, config.clone()).unwrap();
        let fold = (want == Front::Sense)
            .then(|| FoldTables::new(plan.tables.as_ref().unwrap(), grid).unwrap());

        // The input: a memfd holding the raw frame, imported as a dma-buf.
        let mut input = memfd(c"s1-input", layout.frame_bytes());
        let input_dma = udmabuf.create(input.memfd()).unwrap();
        let input_import = device
            .import_dma_buf(&input_dma, ImportMemoryType::Lowest)
            .unwrap();

        // The consumer's outputs: O0a (udmabuf) and O0b (host mapping).
        let out_bytes = tables.output.size();
        let len = usize::try_from(out_bytes).unwrap();
        let out_a = memfd(c"s1-out-udmabuf", out_bytes.div_ceil(4) * 4);
        let out_b = memfd(c"s1-out-host", out_bytes.div_ceil(4) * 4);
        // A sentinel the GPU must overwrite, written back so no dirty line
        // of it can land over the GPU's bytes later.
        for mapped in [&out_a, &out_b] {
            for offset in (0..mapped.len()).step_by(8) {
                mapped.store_u64(offset, 0xa5a5_a5a5_a5a5_a5a5);
            }
            mapped.write_back(0..mapped.len());
        }
        store_fence();
        let out_a_dma = udmabuf.create(out_a.memfd()).unwrap();
        let out_a_import = device
            .import_dma_buf(&out_a_dma, ImportMemoryType::Lowest)
            .unwrap();
        let out_b_mapping = out_b.memfd().map_for_device().unwrap();
        let out_b_import = device
            .import_host_mapping(&out_b_mapping, ImportMemoryType::Lowest)
            .unwrap();

        let stream = IspStream {
            layout,
            plan: &plan,
            tables: &tables,
            sensor,
            static_map: Some(map),
            bands: 1,
            host_state: true,
        };
        let sensor_tables = SensorTables {
            grid,
            thresholds,
            bins,
        };
        let mut owned = IspPass::new(device, &stream).unwrap();
        let before_bound = device.ledger();
        let mut bound = IspPass::with_bound_outputs(device, &stream).unwrap();
        let after_bound = device.ledger();
        assert_eq!(owned.front(), want, "{name}: front");
        assert_eq!(bound.front(), want);
        eprintln!(
            "S1 bind_output {name} ({:?} front): the owned-output pass holds {} B of buffers, \
             the bound one {} B ({} allocations)",
            want,
            owned.owned_bytes().total(),
            bound.owned_bytes().total(),
            after_bound.owned_since(&before_bound).len()
        );
        for slot in 0..2 {
            owned.bind_input(slot, &input_import).unwrap();
            owned.write_tables(slot, &sensor_tables).unwrap();
            bound.bind_input(slot, &input_import).unwrap();
            bound.write_tables(slot, &sensor_tables).unwrap();
        }
        // An input alone is not enough on the bound pass.
        let probe = FrameParams::default();
        bound.prepare(0, grid, noise, &probe, Some(false)).unwrap();
        assert!(bound.submit(0).is_err(), "a slot with no output runs");
        bound.finish(0, false).unwrap_err();
        drop(bound);
        let mut bound = IspPass::with_bound_outputs(device, &stream).unwrap();
        for slot in 0..2 {
            bound.bind_input(slot, &input_import).unwrap();
            bound.write_tables(slot, &sensor_tables).unwrap();
        }
        bound.bind_output(0, &out_a_import).unwrap();
        bound.bind_output(1, &out_b_import).unwrap();
        let mut scratch = vec![0u8; len];
        assert!(bound.read_output(0, &mut scratch).is_err());

        let mut cpu = L2Lane::new(*layout, plan.clone(), config, threads).unwrap();
        let (mut stats, mut defects) = bound.stats_buffers();
        let mut owned_out = vec![0u8; len];
        let mut cpu_out = vec![0u8; len];
        let mut stale_reads = [0u32; 2];
        let mut frame_allocations = Vec::new();
        for k in 0..frames {
            let slot = (k % 2) as usize;
            let bytes = frame(layout, k);
            input.as_mut_slice()[..bytes.len()].copy_from_slice(&bytes);
            input.write_back(0..bytes.len());
            store_fence();
            let params = FrameParams {
                frame_index: k,
                timestamp_ns: 1_000_000_000 + u64::from(k) * 35_000_000,
                ..FrameParams::default()
            };

            owned
                .prepare(slot, grid, noise, &params, Some(false))
                .unwrap();
            run(&mut owned, slot);
            owned.read_output(slot, &mut owned_out).unwrap();
            let owned_s5 = owned.read_s5_records().unwrap();
            let owned_stats = owned.read_stats(slot).unwrap().unwrap();
            let mut owned_defects = owned.read_defects(slot).unwrap().entries;
            owned_defects.sort_unstable();

            let start = allocations();
            bound
                .prepare(slot, grid, noise, &params, Some(false))
                .unwrap();
            run(&mut bound, slot);
            let frame_path = allocations() - start;
            let start = allocations();
            let has_stats = bound
                .read_stats_into(slot, &mut stats, &mut defects)
                .unwrap();
            let read = allocations() - start;
            assert!(has_stats);
            assert_eq!(read, 0, "{name} frame {k}: the statistics read allocated");
            frame_allocations.push(frame_path);
            assert_eq!(
                stats.words(),
                owned_stats.words(),
                "{name} frame {k}: statistics"
            );
            let mut listed = defects.entries.clone();
            listed.sort_unstable();
            assert_eq!(listed, owned_defects, "{name} frame {k}: defect list");
            let bound_s5 = bound.read_s5_records().unwrap();
            assert_eq!(bound_s5, owned_s5, "{name} frame {k}: bound S5 vs owned S5");

            // The CPU reference: the sensor domain, then (sense front)
            // cpu::fold.
            let input_cpu = SensorInput {
                layout,
                frame: &bytes,
                plan: &plan,
                grid,
                thresholds,
                bins,
                static_map: Some(map),
                config: &sensor,
                frame_params: &params,
                slot_bands: owned.bands().len() as u32,
            };
            let domain = run_sensor_domain(&input_cpu, threads).unwrap();
            let s5 = match &fold {
                Some(fold) => {
                    let (w, h) = plan.output;
                    let mut planes = OpponentPlanes::new(w, h);
                    let mut clip = vec![0.0f32; (w * h) as usize];
                    run_fold(
                        &FoldInput {
                            layout,
                            frame: &bytes,
                            plane: &domain.plane,
                            grid,
                            tables: fold,
                        },
                        &mut planes,
                        &mut clip,
                    )
                    .unwrap();
                    let records = fold_records(&planes, &clip);
                    assert_eq!(owned_s5.len(), records.len());
                    let differing = owned_s5
                        .chunks(4)
                        .zip(records.chunks(4))
                        .filter(|(g, c)| g != c)
                        .count();
                    assert_eq!(differing, 0, "{name} frame {k}: S5 vs cpu::fold");
                    format!(
                        "S5 records {} equal cpu::fold (owned and bound)",
                        records.len() / 4
                    )
                }
                None => format!(
                    "S5 records {} of the bound pass equal the owned pass's (no fold on \
                     this front)",
                    owned_s5.len() / 4
                ),
            };

            // The bound output, as the consumer reads it: first plainly,
            // then after evicting its cached lines.
            let mapped = if slot == 0 { &out_a } else { &out_b };
            let plain = read_bytes(mapped, len);
            let plain_far = sample_diffs(&tables.output, &plain, &owned_out);
            stale_reads[slot] += u32::from(plain_far != 0);
            mapped.write_back(0..mapped.len());
            store_fence();
            let evicted = read_bytes(mapped, len);
            let far = sample_diffs(&tables.output, &evicted, &owned_out);
            assert_eq!(
                far, 0,
                "{name} frame {k} slot {slot}: bound output vs owned output (plain read \
                 {plain_far})"
            );

            let cpu_frame = cpu
                .process_plane(
                    &domain.plane,
                    domain.corrupt,
                    &params,
                    noise,
                    grid.mean_gain(),
                    &mut cpu_out,
                )
                .unwrap();
            let p1 = cpu.output_layout().compare(&cpu_out, &owned_out).unwrap();
            eprintln!(
                "S1 bind_output {name} frame {k} slot {slot} ({}): {s5}, bound output samples \
                 = owned output's, P1 vs L2 far {}/{} max {}, outcome {:?}, frame-path \
                 allocations {frame_path}, statistics read allocations {read}",
                if slot == 0 {
                    "O0a udmabuf"
                } else {
                    "O0b host mapping"
                },
                p1.far,
                p1.pixels,
                p1.max_diff,
                cpu_frame.outcome,
            );
            assert!(p1.passes(), "{name} frame {k}: P1 against the CPU lane");
        }
        eprintln!(
            "S1 bind_output {name}: {frames} frames exact; plain reads that differed before \
             the eviction: O0a {}, O0b {}; frame-path allocations per frame {:?}",
            stale_reads[0], stale_reads[1], frame_allocations
        );
    }
}
