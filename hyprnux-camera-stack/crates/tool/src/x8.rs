//! The X8 reverse bench: the GPU writes, a CPU reader on another core reads,
//! and every 64-byte line it sees stale is counted.
//!
//! For each size and arm, a ring of [`SLOTS`] udmabuf-over-memfd slots is
//! imported once; every slot is written back once after creation, so the
//! pages' first contents (zeroed by the kernel with cached stores) are not
//! dirty in a CPU cache when the GPU first writes. Per frame k, slot
//! k % [`SLOTS`]:
//! 1. (arm `dirty-lines`) the writer thread stores a sentinel in words 0 and 7
//!    of every 64th line, inside a WRITE bracket, and writes nothing back;
//! 2. the GPU stamps every line with (k, line) and 14 words derived from them
//!    (`stamp_lines.wgsl`), and the writer waits on the exported sync_file;
//! 3. (arms `write-back-after` and `dirty-lines`) the writer writes back, and
//!    evicts, every cache line of the slot (CLFLUSHOPT), then SFENCE;
//! 4. the reader thread, pinned to another core, loads words 0-1 and 14-15
//!    of every line inside a READ bracket and counts the lines that differ
//!    from the stamp.
//!
//! The writer and the reader run in lockstep over channels (blocking
//! receives, no polling). Arm `none` must see stale lines for the bench to
//! be able to see them at all; arm `write-back-after` must see none; arm
//! `dirty-lines` shows what a CPU line left dirty before a GPU write does.

use std::ffi::CString;
use std::path::PathBuf;
use std::sync::mpsc;
use std::time::Instant;

use anyhow::{bail, ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    stamp_word, CompletionPath, ComputeDevice, DeviceFacts, ImportFacts, ImportMemoryType,
    LedgerSnapshot, RenderMinor, StampPass, VulkanInstance, STAMP_LINE_BYTES,
};
use hyprnux_camera_stack_uapi::{
    cache_line_bytes, pin_current_thread, round_up_to_page, store_fence, CpuAccess, DmaBuf,
    MappedMemfd, SealedMemfd, UdmabufDevice,
};
use serde::Serialize;

use crate::s1::{run_context, Percentiles, RunContext, SLOTS};

/// Frames per arm unless told otherwise.
pub const DEFAULT_FRAMES: u64 = 300;
/// The fewest frames an arm accepts: two whole rounds of the ring, so every
/// slot is stamped after the reader has read it once.
pub const MIN_FRAMES: u64 = 2 * SLOTS as u64;
/// The core of the writer (submissions, sentinels, write-backs): a P-core.
pub const WRITER_CPU: usize = 1;
/// The core of the reader: another P-core, with its own L1 and L2.
pub const READER_CPU: usize = 2;
/// Every SENTINEL_EVERY-th line gets the sentinel in arm `dirty-lines`.
pub const SENTINEL_EVERY: u32 = 64;
/// A value no stamp has: word 1 of a stamp is a line index, far below it.
pub const SENTINEL: u64 = 0xDEAD_BEEF_DEAD_BEEF;
/// Byte offset of words 14 and 15 in a stamped line.
const LAST_WORDS: usize = 56;
/// Stale lines kept as samples, per run.
const SAMPLES_KEPT: usize = 16;

/// An NV12 frame size the bench stamps.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct X8Size {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    /// Bytes of one NV12 frame: width × height × 3 / 2.
    pub bytes: u64,
}

impl X8Size {
    /// 64-byte lines of one frame.
    pub fn lines(&self) -> u32 {
        // At most 12 585 984 / 64 lines.
        (self.bytes / STAMP_LINE_BYTES) as u32
    }
}

/// 640x480 (a preview: the whole ring fits a P-core's L2) and the sensor's
/// full 3856x2176.
pub const SIZES: [X8Size; 2] = [
    X8Size {
        name: "nv12-640x480",
        width: 640,
        height: 480,
        bytes: 640 * 480 * 3 / 2,
    },
    X8Size {
        name: "nv12-3856x2176",
        width: 3856,
        height: 2176,
        bytes: 3856 * 2176 * 3 / 2,
    },
];

/// What the CPU does around the GPU's writes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum X8Arm {
    /// Nothing: the READ bracket alone.
    None,
    /// CLFLUSHOPT over the slot, then SFENCE, after the completion.
    WriteBackAfter,
    /// Sentinels stored before the submission and left dirty; CLFLUSHOPT
    /// and SFENCE after the completion.
    DirtyLines,
}

pub const ARMS: [X8Arm; 3] = [X8Arm::None, X8Arm::WriteBackAfter, X8Arm::DirtyLines];

/// Where and how the bench runs.
#[derive(Debug, Clone)]
pub struct X8Config {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    pub frames: u64,
    pub import_memory_type: ImportMemoryType,
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct X8Report {
    /// Arm `none` saw stale lines and arm `write-back-after` none, at every
    /// size: the bench can see staleness, and the write-back removes it.
    pub valid: bool,
    /// Arm `dirty-lines` saw sentinels where the GPU had written: a CPU line
    /// left dirty before a GPU write overwrites it when written back.
    pub dirty_line_hazard_seen: bool,
    pub frames_per_arm: u64,
    pub slots: usize,
    pub writer_cpu: usize,
    pub reader_cpu: usize,
    pub import_memory_type: ImportMemoryType,
    pub cache_line_bytes: usize,
    pub device: DeviceFacts,
    pub timing_note: &'static str,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub runs: Vec<X8Run>,
    pub ledger: LedgerSnapshot,
}

/// One size in one arm.
#[derive(Debug, Clone, Serialize)]
pub struct X8Run {
    pub size: X8Size,
    pub lines: u32,
    pub arm: X8Arm,
    pub error: Option<String>,
    pub imports: Vec<ImportFacts>,
    pub frames: u64,
    pub frames_with_stale: u64,
    /// Lines whose words differ from the stamp, sentinels excepted.
    pub stale_lines_total: u64,
    /// Of those, the lines holding an older stamp of the same line: the CPU
    /// served a cached copy.
    pub stale_older_stamp: u64,
    /// Lines where one of the two words read is right and the other wrong.
    pub torn_lines: u64,
    /// The same counts from frame SLOTS on (every slot read once before).
    pub steady_frames_with_stale: u64,
    pub steady_stale_lines: u64,
    /// Lines that read back a sentinel.
    pub sentinel_lines_total: u64,
    /// Sentinels stored per frame (arm `dirty-lines`).
    pub sentinels_per_frame: u32,
    pub samples: Vec<StaleSample>,
    pub completions: CompletionCounts,
    pub wall_us: Option<Percentiles>,
    pub gpu_us: Option<Percentiles>,
    pub write_back_us: Option<Percentiles>,
    pub read_us: Option<Percentiles>,
    pub per_frame: Vec<X8Frame>,
    pub run_seconds: f64,
}

/// How each stamp's completion was learnt.
#[derive(Debug, Clone, Default, Serialize)]
pub struct CompletionCounts {
    pub sync_file_poll: u64,
    pub already_signalled: u64,
    pub wait_for_fences: u64,
}

/// A line the reader saw stale.
#[derive(Debug, Clone, Serialize)]
pub struct StaleSample {
    pub frame: u64,
    pub line: u32,
    pub word01: String,
    pub expected01: String,
    pub word1415: String,
    pub expected1415: String,
}

/// One frame, as measured.
#[derive(Debug, Clone, Serialize)]
pub struct X8Frame {
    pub frame: u64,
    pub slot: usize,
    pub stale_lines: u32,
    pub sentinel_lines: u32,
    pub wall_us: f64,
    pub gpu_us: Option<f64>,
    pub write_back_us: Option<f64>,
    pub read_us: f64,
}

/// What the reader found in one slot.
#[derive(Debug, Default)]
struct ReadCounts {
    stale: u32,
    older_stamp: u32,
    torn: u32,
    sentinel: u32,
    samples: Vec<StaleSample>,
    read_us: f64,
}

/// One slot: the udmabuf and the CPU's mapping of the memfd behind it.
struct Slot {
    dma_buf: DmaBuf,
    mapping: MappedMemfd,
}

/// Runs every size in every arm on the device of `config.render_minor`.
/// The calling thread is pinned to [`WRITER_CPU`] once the device is open
/// (the driver's own threads, made before, keep their affinity).
pub fn run_x8(config: &X8Config) -> Result<X8Report> {
    ensure!(
        config.frames >= MIN_FRAMES,
        "an arm needs at least {MIN_FRAMES} frames (two rounds of the ring); {} asked",
        config.frames
    );
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let (device, runs, ledger) = {
        let instance = VulkanInstance::new()?;
        let device = ComputeDevice::open(&instance, config.render_minor)?;
        let udmabuf = UdmabufDevice::open(&config.udmabuf_device)?;
        pin_current_thread(WRITER_CPU).context("pinning the writer")?;
        let mut runs = Vec::new();
        for size in &SIZES {
            for arm in ARMS {
                runs.push(run_one(&device, &udmabuf, size, arm, config));
            }
        }
        (device.facts().clone(), runs, device.ledger())
    };
    let context_after = run_context(&config.drm_class_dir, config.render_minor);
    let arm = |size: &X8Size, arm: X8Arm| {
        runs.iter()
            .find(|run| run.size.name == size.name && run.arm == arm)
    };
    let valid = runs.iter().all(|run| run.error.is_none())
        && SIZES.iter().all(|size| {
            arm(size, X8Arm::None).is_some_and(|run| run.stale_lines_total > 0)
                && arm(size, X8Arm::WriteBackAfter)
                    .is_some_and(|run| run.stale_lines_total == 0 && run.sentinel_lines_total == 0)
        });
    let dirty_line_hazard_seen = runs
        .iter()
        .any(|run| run.arm == X8Arm::DirtyLines && run.sentinel_lines_total > 0);
    Ok(X8Report {
        valid,
        dirty_line_hazard_seen,
        frames_per_arm: config.frames,
        slots: SLOTS,
        writer_cpu: WRITER_CPU,
        reader_cpu: READER_CPU,
        import_memory_type: config.import_memory_type,
        cache_line_bytes: cache_line_bytes(),
        device,
        timing_note: crate::s1::TIMING_NOTE,
        context_before,
        context_after,
        runs,
        ledger,
    })
}

fn run_one(
    device: &ComputeDevice<'_>,
    udmabuf: &UdmabufDevice,
    size: &X8Size,
    arm: X8Arm,
    config: &X8Config,
) -> X8Run {
    let mut run = X8Run {
        size: *size,
        lines: size.lines(),
        arm,
        error: None,
        imports: Vec::new(),
        frames: config.frames,
        frames_with_stale: 0,
        stale_lines_total: 0,
        stale_older_stamp: 0,
        torn_lines: 0,
        steady_frames_with_stale: 0,
        steady_stale_lines: 0,
        sentinel_lines_total: 0,
        sentinels_per_frame: if arm == X8Arm::DirtyLines {
            size.lines().div_ceil(SENTINEL_EVERY)
        } else {
            0
        },
        samples: Vec::new(),
        completions: CompletionCounts::default(),
        wall_us: None,
        gpu_us: None,
        write_back_us: None,
        read_us: None,
        per_frame: Vec::new(),
        run_seconds: 0.0,
    };
    let started = Instant::now();
    if let Err(error) = measure(device, udmabuf, config, &mut run) {
        run.error = Some(format!("{error:#}"));
    }
    run.run_seconds = started.elapsed().as_secs_f64();
    let steady = || run.per_frame.iter().skip(SLOTS);
    run.wall_us = Percentiles::of(steady().map(|frame| frame.wall_us).collect());
    run.gpu_us = Percentiles::of(steady().filter_map(|frame| frame.gpu_us).collect());
    run.write_back_us = Percentiles::of(steady().filter_map(|frame| frame.write_back_us).collect());
    run.read_us = Percentiles::of(steady().map(|frame| frame.read_us).collect());
    run
}

fn measure(
    device: &ComputeDevice<'_>,
    udmabuf: &UdmabufDevice,
    config: &X8Config,
    run: &mut X8Run,
) -> Result<()> {
    let lines = run.lines;
    let bytes = usize::try_from(run.size.bytes)?;
    let memfd_bytes = round_up_to_page(run.size.bytes);
    let name = CString::new(format!("hyprnux-x8-{}", run.size.name))?;
    let mut slots = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        let memfd = SealedMemfd::create(&name, memfd_bytes)?;
        let dma_buf = udmabuf.create(&memfd)?;
        let mapping = memfd.into_mapped()?;
        mapping.write_back(0..mapping.len());
        slots.push(Slot { dma_buf, mapping });
    }
    store_fence();
    let imports = slots
        .iter()
        .map(|slot| device.import_dma_buf(&slot.dma_buf, config.import_memory_type))
        .collect::<Result<Vec<_>, _>>()
        .context("the import failed")?;
    run.imports = imports.iter().map(|input| input.facts().clone()).collect();
    let mut pass = StampPass::new(device, &imports, lines)?;
    let completion = pass.completion();
    let arm = run.arm;
    let slots = &slots;

    std::thread::scope(|scope| -> Result<()> {
        let (request_tx, request_rx) = mpsc::channel::<(usize, u64)>();
        let (result_tx, result_rx) = mpsc::channel::<Result<ReadCounts>>();
        let reader = scope.spawn(move || {
            if let Err(error) = pin_current_thread(READER_CPU) {
                // The writer learns of it at its first receive.
                let _ = result_tx.send(Err(error).context("pinning the reader"));
                return;
            }
            for (slot, frame) in request_rx {
                let counts = read_slot(&slots[slot], frame, lines);
                if result_tx.send(counts).is_err() {
                    return;
                }
            }
        });
        let outcome = (|| -> Result<()> {
            for k in 0..run.frames {
                let slot_index = usize::try_from(k % SLOTS as u64)?;
                let slot = &slots[slot_index];
                if arm == X8Arm::DirtyLines {
                    store_sentinels(slot, lines)?;
                }
                let in_flight = pass.submit(slot_index, u32::try_from(k)?)?;
                let outcome = pass.complete(in_flight)?;
                match (completion, outcome.already_signalled) {
                    (CompletionPath::SyncFilePoll, false) => run.completions.sync_file_poll += 1,
                    (CompletionPath::SyncFilePoll, true) => run.completions.already_signalled += 1,
                    (CompletionPath::WaitForFences, _) => run.completions.wait_for_fences += 1,
                }
                let write_back_us = match arm {
                    X8Arm::None => None,
                    X8Arm::WriteBackAfter | X8Arm::DirtyLines => {
                        let started = Instant::now();
                        slot.dma_buf.with_cpu_access(CpuAccess::Read, || {
                            slot.mapping.write_back(0..bytes);
                            store_fence();
                        })?;
                        Some(started.elapsed().as_secs_f64() * 1e6)
                    }
                };
                request_tx
                    .send((slot_index, k))
                    .context("the reader stopped")?;
                let counts = result_rx.recv().context("the reader stopped")??;
                run.frames_with_stale += u64::from(counts.stale > 0);
                run.stale_lines_total += u64::from(counts.stale);
                run.stale_older_stamp += u64::from(counts.older_stamp);
                run.torn_lines += u64::from(counts.torn);
                run.sentinel_lines_total += u64::from(counts.sentinel);
                if k >= SLOTS as u64 {
                    run.steady_frames_with_stale += u64::from(counts.stale > 0);
                    run.steady_stale_lines += u64::from(counts.stale);
                }
                let room = SAMPLES_KEPT.saturating_sub(run.samples.len());
                run.samples.extend(counts.samples.into_iter().take(room));
                run.per_frame.push(X8Frame {
                    frame: k,
                    slot: slot_index,
                    stale_lines: counts.stale,
                    sentinel_lines: counts.sentinel,
                    wall_us: outcome.submit_to_complete.as_secs_f64() * 1e6,
                    gpu_us: outcome.gpu_time_ns.map(|nanoseconds| nanoseconds / 1e3),
                    write_back_us,
                    read_us: counts.read_us,
                });
            }
            Ok(())
        })();
        drop(request_tx);
        if reader.join().is_err() {
            bail!("the reader panicked");
        }
        outcome
    })
}

/// Stores the sentinel in words 0-1 and 14-15 of every
/// [`SENTINEL_EVERY`]-th line, inside a WRITE bracket, writing nothing back.
fn store_sentinels(slot: &Slot, lines: u32) -> Result<()> {
    let stored = slot.dma_buf.with_cpu_access(CpuAccess::Write, || {
        (0..lines).step_by(SENTINEL_EVERY as usize).all(|line| {
            let base = line as usize * STAMP_LINE_BYTES as usize;
            slot.mapping.store_u64(base, SENTINEL)
                && slot.mapping.store_u64(base + LAST_WORDS, SENTINEL)
        })
    })?;
    ensure!(stored, "a sentinel fell outside the slot");
    Ok(())
}

/// The words 0-1 and 14-15 the GPU stamps on `line` of `frame`.
pub fn expected_words(frame: u64, line: u32) -> (u64, u64) {
    // The kernel takes the frame index as a u32; so does the expectation.
    let frame = frame as u32;
    (
        u64::from(frame) | u64::from(line) << 32,
        u64::from(stamp_word(frame, line, 14)) | u64::from(stamp_word(frame, line, 15)) << 32,
    )
}

/// Reads words 0-1 and 14-15 of every line of `slot` inside a READ bracket
/// and counts the lines that differ from frame `frame`'s stamp.
fn read_slot(slot: &Slot, frame: u64, lines: u32) -> Result<ReadCounts> {
    let started = Instant::now();
    let mut counts = slot.dma_buf.with_cpu_access(CpuAccess::Read, || {
        let mut counts = ReadCounts::default();
        for line in 0..lines {
            let base = line as usize * STAMP_LINE_BYTES as usize;
            let (Some(first), Some(last)) = (
                slot.mapping.load_u64(base),
                slot.mapping.load_u64(base + LAST_WORDS),
            ) else {
                return Err(anyhow::anyhow!("line {line} is outside the slot"));
            };
            let (expected_first, expected_last) = expected_words(frame, line);
            if first == expected_first && last == expected_last {
                continue;
            }
            if first == SENTINEL || last == SENTINEL {
                counts.sentinel += 1;
                continue;
            }
            counts.stale += 1;
            counts.torn += u32::from((first == expected_first) != (last == expected_last));
            let older = first >> 32 == u64::from(line) && (first as u32) < frame as u32;
            counts.older_stamp += u32::from(older);
            if counts.samples.len() < SAMPLES_KEPT {
                counts.samples.push(StaleSample {
                    frame,
                    line,
                    word01: format!("{first:#018x}"),
                    expected01: format!("{expected_first:#018x}"),
                    word1415: format!("{last:#018x}"),
                    expected1415: format!("{expected_last:#018x}"),
                });
            }
        }
        Ok(counts)
    })??;
    counts.read_us = started.elapsed().as_secs_f64() * 1e6;
    Ok(counts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_are_whole_lines() {
        assert_eq!(SIZES[0].bytes, 460_800);
        assert_eq!(SIZES[0].lines(), 7200);
        assert_eq!(SIZES[1].bytes, 12_585_984);
        assert_eq!(SIZES[1].lines(), 196_656);
        for size in &SIZES {
            assert_eq!(size.bytes % STAMP_LINE_BYTES, 0, "{}", size.name);
        }
    }

    #[test]
    fn expected_words_follow_the_kernel() {
        let (first, last) = expected_words(5, 7);
        assert_eq!(first, 5 | 7 << 32);
        assert_eq!(last as u32, stamp_word(5, 7, 14));
        assert_eq!((last >> 32) as u32, stamp_word(5, 7, 15));
        // No stamp equals the sentinel: word 1 is a line index.
        assert_ne!(first, SENTINEL);
        assert!(SENTINEL >> 32 > u64::from(SIZES[1].lines()));
    }
}
