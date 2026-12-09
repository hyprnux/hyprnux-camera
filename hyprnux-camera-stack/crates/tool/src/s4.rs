//! S4: the synchronisation contract of the design (section 2 of
//! `docs/design/camera-rust-stack.md`), measured on the render node. Every
//! check runs `iterations` times (at least [`MIN_ITERATIONS`]) and every
//! iteration must pass.
//!
//! The load is the LCG chain (`hyprnux_camera_stack_gpu::ChainPass`): a long
//! submission (about [`TARGET_LONG_MS`] of GPU time, its rounds calibrated at
//! the start) whose every output word is checked against the CPU reference.
//!
//! 1. Readiness. A long chain is submitted. A one-shot readiness probe of its
//!    sync_file (`poll(POLLIN, 0)`, one call, never repeated) right after the
//!    submission returns must find it not readable; `poll(POLLIN, -1)` then
//!    returns readable, and the results are correct.
//! 2. Ordering. A reader R, on a second VkDevice of the same render node (so a
//!    second GPU context, which the scheduler time-slices with ours), runs a
//!    long chain over slot j. Its completion sync_file is attached to slot j's
//!    udmabuf as a read fence (`IMPORT_SYNC_FILE(READ)`). The writer W, our
//!    side, takes `EXPORT_SYNC_FILE(WRITE)` of the slot, imports it as the
//!    temporary SYNC_FD payload of a binary semaphore, and is submitted
//!    waiting on it at the compute stage. W's first timestamp (TOP_OF_PIPE)
//!    must not be before R's last (after its compute work), in every
//!    iteration, and R must still be running when W's submission returns: the
//!    CPU never waited on R. The control arm, alternated with it, does the
//!    same without the semaphore and must show W starting before R ends in
//!    most iterations. The two devices' timestamps are shown to count in one
//!    domain by calibrated timestamps against CLOCK_MONOTONIC. R imports slot
//!    j in two lanes, each run on its own: host pointer (R's own submissions
//!    put no fence on the udmabuf, so only our import orders W) and udmabuf.
//! 3. POLLOUT follows our fence. A long chain writes slot C, and our completion
//!    sync_file is attached as the slot's write fence
//!    (`IMPORT_SYNC_FILE(WRITE)`). A one-shot probe `poll(POLLOUT, 0)` must
//!    find the slot not ready; `poll(POLLOUT, -1)` then returns, by which time
//!    our sync_file has signalled (probed, and its signal time from
//!    `SYNC_IOC_FILE_INFO` is not after the return).
//!
//! What the contract does not gate is recorded: whether a fence was already on
//! the slot before our import (the driver's own implicit fences), POLLIN around
//! the imports, R's results (an input overwritten under R shows up there), and
//! how long W's submit call took.
//!
//! Waits are `poll()` with no timeout; the probes are single zero-timeout
//! calls. No timer, no sleep, no polling loop.

use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{fence, Ordering};
use std::time::Instant;

use anyhow::{ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    chain_reference, tick_difference, Calibration, ChainOutput, ChainPass, ChainShape,
    CompletionPath, ComputeDevice, DeviceFacts, ImportFacts, ImportMemoryType, ImportedBuffer,
    InFlight, LedgerSnapshot, RenderMinor, VulkanInstance, MAX_CHAIN_ROUNDS,
};
use hyprnux_camera_stack_uapi::{
    monotonic_ns, round_up_to_page, store_fence, CpuAccess, DeviceMapping, DmaBuf, MappedMemfd,
    SealedMemfd, SyncFile, UdmabufDevice,
};
use serde::Serialize;

use crate::s1::{run_context, InputLane, Percentiles, RunContext};
use crate::synth::SplitMix64;

/// Iterations per check unless told otherwise.
pub const DEFAULT_ITERATIONS: u64 = 100;
/// The fewest iterations a check accepts.
pub const MIN_ITERATIONS: u64 = 100;
/// State words of a chain, and words of a slot: 256 KiB.
pub const WORDS: u32 = 64 * 1024;
/// Dispatches of a long chain.
pub const LONG_DISPATCHES: u32 = 64;
/// The rounds the shape calibration starts from.
pub const START_ROUNDS: u32 = 64;
/// The GPU time the calibration aims a long chain at.
pub const TARGET_LONG_MS: f64 = 10.0;
/// The shortest GPU time a readiness iteration accepts: "in flight for
/// several ms".
pub const MIN_LONG_MS: f64 = 3.0;
/// Calibration steps (each re-aims the rounds at the target), and
/// submissions measured per step.
const CALIBRATION_STEPS: usize = 3;
const CALIBRATION_SUBMISSIONS: usize = 3;
/// Pairs of (writer, reader) calibrated samples, at the start and again at
/// the end.
const DOMAIN_SAMPLES: usize = 4;
/// The seed of the pattern and of every chain seed.
const SEED: u64 = 0x5334_5359_4E43;

/// What the timings are.
pub const TIMING_NOTE: &str = "the counts are the results; times are context: GPU times from \
     the queue's timestamps, CPU times from CLOCK_MONOTONIC, on one machine with a desktop \
     session running (see loadavg)";

/// What S4 runs on.
#[derive(Debug, Clone)]
pub struct S4Config {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    pub iterations: u64,
}

/// One gate of the verdict.
#[derive(Debug, Clone, Serialize)]
pub struct Gate {
    pub name: String,
    pub pass: bool,
    pub detail: String,
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct S4Report {
    pub pass: bool,
    pub gates: Vec<Gate>,
    pub iterations: u64,
    pub writer: DeviceFacts,
    pub reader: DeviceFacts,
    pub completion_path: CompletionPath,
    pub shape: ShapeCalibration,
    pub domain: DomainCheck,
    pub readiness: ReadinessReport,
    pub pollout: PolloutReport,
    pub ordering: Vec<OrderingLane>,
    pub writer_ledger: LedgerSnapshot,
    pub reader_ledger: LedgerSnapshot,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub timing_note: &'static str,
}

/// One step of the shape calibration.
#[derive(Debug, Clone, Serialize)]
pub struct ShapeStep {
    pub rounds: u32,
    pub gpu_ms: Vec<f64>,
}

/// How the long chain's rounds were chosen.
#[derive(Debug, Clone, Serialize)]
pub struct ShapeCalibration {
    pub target_ms: f64,
    pub steps: Vec<ShapeStep>,
    /// The long chain: readiness, R, and the write to slot C.
    pub long: ChainShape,
    /// W's chain: one round, one dispatch over slot j.
    pub writer: ChainShape,
}

/// One pair of calibrated samples, writer then reader.
#[derive(Debug, Clone, Serialize)]
pub struct DomainSample {
    pub when: &'static str,
    pub writer: Calibration,
    pub reader: Calibration,
    /// The reader's counter minus the writer's, in ns, less the
    /// CLOCK_MONOTONIC time between the two samples.
    pub offset_ns: f64,
    /// Both maximum deviations plus two counter periods.
    pub bound_ns: f64,
    pub within: bool,
}

/// Whether the two devices' GPU timestamps count in one domain.
#[derive(Debug, Clone, Serialize)]
pub struct DomainCheck {
    pub same_domain: bool,
    pub period_ns: f64,
    pub valid_bits: u32,
    /// Both devices report the same period and valid bits.
    pub same_counter_shape: bool,
    pub max_abs_offset_ns: f64,
    pub samples: Vec<DomainSample>,
}

/// One iteration of check 1.
#[derive(Debug, Clone, Serialize)]
pub struct ReadinessIteration {
    pub iteration: u64,
    /// The one-shot probe right after the submission found the sync_file
    /// readable (or the fence export reported it already signalled).
    pub readable_at_submit: bool,
    pub gpu_ms: Option<f64>,
    pub results_correct: bool,
    /// From the sync_file's signal time to the return of `poll(POLLIN, -1)`.
    pub signal_to_wake_us: Option<f64>,
    pub pass: bool,
}

/// Check 1.
#[derive(Debug, Clone, Serialize)]
pub struct ReadinessReport {
    pub pass: bool,
    pub iterations: u64,
    pub not_readable_at_submit: u64,
    pub results_correct: u64,
    pub long_enough: u64,
    pub min_gpu_ms: Option<f64>,
    pub gpu_ms: Option<Percentiles>,
    pub signal_to_wake_us: Option<Percentiles>,
    pub records: Vec<ReadinessIteration>,
}

/// One iteration of check 3.
#[derive(Debug, Clone, Serialize)]
pub struct PolloutIteration {
    pub iteration: u64,
    /// One-shot probes after the submission, before our import.
    pub pollout_ready_before_import: bool,
    pub pollin_ready_before_import: bool,
    /// One-shot probes right after our IMPORT_SYNC_FILE(WRITE).
    pub pollout_ready_after_import: bool,
    pub pollin_ready_after_import: bool,
    pub own_signalled_at_import: bool,
    /// Our sync_file, probed once `poll(POLLOUT, -1)` returned.
    pub own_signalled_when_pollout_returned: bool,
    /// From our sync_file's signal time to the return of POLLOUT; negative
    /// would mean POLLOUT returned first.
    pub pollout_after_signal_us: Option<f64>,
    pub gpu_ms: Option<f64>,
    pub results_correct: bool,
    pub pass: bool,
}

/// Check 3.
#[derive(Debug, Clone, Serialize)]
pub struct PolloutReport {
    pub pass: bool,
    pub iterations: u64,
    pub slot_import: ImportFacts,
    pub pollout_ready_before_import: u64,
    pub pollin_ready_before_import: u64,
    pub pollout_not_ready_after_import: u64,
    pub pollin_ready_after_import: u64,
    pub own_signalled_at_import: u64,
    pub own_signalled_when_pollout_returned: u64,
    pub signal_not_after_pollout: u64,
    pub results_correct: u64,
    pub pollout_after_signal_us: Option<Percentiles>,
    pub records: Vec<PolloutIteration>,
}

/// The two arms of check 2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Arm {
    /// W waits on the semaphore holding the slot's write export.
    Semaphore,
    /// W is submitted with no wait.
    Control,
}

/// One iteration of check 2.
#[derive(Debug, Clone, Serialize)]
pub struct OrderingIteration {
    pub iteration: u64,
    pub arm: Arm,
    /// One-shot probe of R's sync_file right after R's submission.
    pub reader_pending_at_submit: bool,
    /// A fresh EXPORT_SYNC_FILE(WRITE), probed once before our import: a
    /// fence was already on the slot.
    pub fence_on_slot_before_import: bool,
    /// The export W waits on (taken after our import), probed once.
    pub export_pending: bool,
    /// R's sync_file probed once right after W's submission returned.
    pub reader_pending_after_writer_submit: bool,
    pub writer_submit_us: f64,
    /// W's first timestamp minus R's last.
    pub writer_start_after_reader_end_us: Option<f64>,
    /// W's first timestamp minus R's first.
    pub writer_start_after_reader_start_us: Option<f64>,
    pub ordered: bool,
    pub reader_gpu_ms: Option<f64>,
    pub writer_gpu_ms: Option<f64>,
    /// R's results equal the reference over the slot as it was before W.
    pub reader_results_correct: bool,
    pub writer_results_correct: bool,
}

/// One arm of one lane of check 2.
#[derive(Debug, Clone, Serialize)]
pub struct ArmSummary {
    pub arm: Arm,
    pub iterations: u64,
    pub ordered: u64,
    pub overlapped: u64,
    pub reader_pending_at_submit: u64,
    pub fence_on_slot_before_import: u64,
    pub export_pending: u64,
    pub reader_pending_after_writer_submit: u64,
    pub reader_results_correct: u64,
    pub writer_results_correct: u64,
    pub writer_start_after_reader_end_us: Option<Percentiles>,
    pub min_writer_start_after_reader_end_us: Option<f64>,
    pub writer_submit_us: Option<Percentiles>,
}

impl ArmSummary {
    fn of(arm: Arm, records: &[OrderingIteration]) -> Self {
        let mine: Vec<&OrderingIteration> =
            records.iter().filter(|record| record.arm == arm).collect();
        let count = |test: &dyn Fn(&OrderingIteration) -> bool| {
            mine.iter().filter(|record| test(record)).count() as u64
        };
        let gaps: Vec<f64> = mine
            .iter()
            .filter_map(|record| record.writer_start_after_reader_end_us)
            .collect();
        Self {
            arm,
            iterations: mine.len() as u64,
            ordered: count(&|record| record.ordered),
            overlapped: count(&|record| {
                record
                    .writer_start_after_reader_end_us
                    .is_some_and(|gap| gap < 0.0)
            }),
            reader_pending_at_submit: count(&|record| record.reader_pending_at_submit),
            fence_on_slot_before_import: count(&|record| record.fence_on_slot_before_import),
            export_pending: count(&|record| record.export_pending),
            reader_pending_after_writer_submit: count(&|record| {
                record.reader_pending_after_writer_submit
            }),
            reader_results_correct: count(&|record| record.reader_results_correct),
            writer_results_correct: count(&|record| record.writer_results_correct),
            min_writer_start_after_reader_end_us: gaps.iter().copied().reduce(f64::min),
            writer_start_after_reader_end_us: Percentiles::of(gaps),
            writer_submit_us: Percentiles::of(
                mine.iter().map(|record| record.writer_submit_us).collect(),
            ),
        }
    }

    /// The semaphore arm's gate: at least `iterations` iterations, each one
    /// ordered, with R in flight at W's submission and the export pending,
    /// and W's results correct.
    pub fn semaphore_passes(&self, iterations: u64) -> bool {
        let all = self.iterations;
        all > 0
            && all >= iterations
            && self.ordered == all
            && self.reader_pending_at_submit == all
            && self.export_pending == all
            && self.reader_pending_after_writer_submit == all
            && self.writer_results_correct == all
    }

    /// The control arm's gate: at least `iterations` iterations, overlapping
    /// in most.
    pub fn control_shows_overlap(&self, iterations: u64) -> bool {
        self.iterations > 0
            && self.iterations >= iterations
            && self.overlapped * 2 > self.iterations
    }
}

/// One lane of check 2.
#[derive(Debug, Clone, Serialize)]
pub struct OrderingLane {
    pub lane: InputLane,
    pub reader_import: ImportFacts,
    pub semaphore_pass: bool,
    pub control_shows_overlap: bool,
    pub semaphore: ArmSummary,
    pub control: ArmSummary,
    pub records: Vec<OrderingIteration>,
}

/// A slot: a sealed memfd, its udmabuf, the CPU's mapping and, for the
/// host-pointer lane, a second mapping for the device.
struct Slot {
    dma_buf: DmaBuf,
    mapping: MappedMemfd,
    device_mapping: Option<DeviceMapping>,
}

impl Slot {
    fn new(udmabuf: &UdmabufDevice, name: &str, with_device_mapping: bool) -> Result<Self> {
        let memfd =
            SealedMemfd::create(&CString::new(name)?, round_up_to_page(u64::from(WORDS) * 4))?;
        let dma_buf = udmabuf.create(&memfd)?;
        let device_mapping = if with_device_mapping {
            Some(memfd.map_for_device()?)
        } else {
            None
        };
        let mapping = memfd.into_mapped()?;
        // The kernel zeroed the pages with cached stores: write them back
        // once, so that no dirty line lands over a later GPU write.
        mapping.write_back(0..mapping.len());
        store_fence();
        Ok(Self {
            dma_buf,
            mapping,
            device_mapping,
        })
    }

    /// Writes `words` from the start of the slot, inside a WRITE bracket,
    /// and writes the lines back for a device that does not snoop.
    fn write_words(&mut self, words: &[u32]) -> Result<()> {
        let bytes = words.len() * 4;
        let Self {
            dma_buf, mapping, ..
        } = self;
        let fitted = dma_buf.with_cpu_access(CpuAccess::Write, || {
            let Some(target) = mapping.as_mut_slice().get_mut(..bytes) else {
                return false;
            };
            for (chunk, word) in target.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                *chunk = word.to_le_bytes();
            }
            mapping.write_back(0..bytes);
            store_fence();
            true
        })?;
        ensure!(fitted, "{} words do not fit the slot", words.len());
        Ok(())
    }

    /// Reads the first [`WORDS`] words the GPU wrote: evicts the CPU's copies
    /// first (the GPU's writes did not snoop them), orders the evictions
    /// before the loads (a full fence), reads inside a READ bracket, then
    /// evicts again so that a snooping reader (the host-pointer lane) never
    /// finds a copy older than memory.
    fn read_words(&self) -> Result<Vec<u32>> {
        let bytes = WORDS as usize * 4;
        self.mapping.write_back(0..bytes);
        fence(Ordering::SeqCst);
        let words = self.dma_buf.with_cpu_access(CpuAccess::Read, || {
            let mut words = Vec::with_capacity(WORDS as usize);
            for offset in (0..bytes).step_by(8) {
                let pair = self.mapping.load_u64(offset)?;
                words.extend(split_pair(pair));
            }
            Some(words)
        })?;
        self.mapping.write_back(0..bytes);
        store_fence();
        words.context("the slot is shorter than its words")
    }
}

/// The two little-endian u32 words of a u64 load.
fn split_pair(pair: u64) -> [u32; 2] {
    [pair as u32, (pair >> 32) as u32]
}

/// The rounds that bring a chain measured at `fastest_ms` with `rounds`
/// to [`TARGET_LONG_MS`], within 1..=[`MAX_CHAIN_ROUNDS`]. A chain too fast
/// to time is lengthened sixteen-fold.
pub fn aim_rounds(rounds: u32, fastest_ms: f64) -> u32 {
    let aimed = if fastest_ms > 0.0 {
        (f64::from(rounds) * TARGET_LONG_MS / fastest_ms).round()
    } else {
        f64::from(rounds) * 16.0
    };
    aimed.clamp(1.0, f64::from(MAX_CHAIN_ROUNDS)) as u32
}

/// The reader's counter minus the writer's, in ns, less the CLOCK_MONOTONIC
/// time between the two samples: near zero when the counters are one.
pub fn domain_offset_ns(
    writer: &Calibration,
    reader: &Calibration,
    valid_bits: u32,
    period_ns: f64,
) -> f64 {
    let counter_ns =
        tick_difference(reader.device_ticks, writer.device_ticks, valid_bits) as f64 * period_ns;
    let monotonic = (i128::from(reader.monotonic_ns) - i128::from(writer.monotonic_ns)) as f64;
    counter_ns - monotonic
}

fn sample_domain(
    writer: &ComputeDevice<'_>,
    reader: &ComputeDevice<'_>,
    when: &'static str,
    valid_bits: u32,
    period_ns: f64,
) -> Result<Vec<DomainSample>> {
    (0..DOMAIN_SAMPLES)
        .map(|_| {
            let writer = writer.calibrate()?;
            let reader = reader.calibrate()?;
            let offset_ns = domain_offset_ns(&writer, &reader, valid_bits, period_ns);
            let bound_ns =
                (writer.max_deviation_ns + reader.max_deviation_ns) as f64 + 2.0 * period_ns;
            Ok(DomainSample {
                when,
                writer,
                reader,
                offset_ns,
                bound_ns,
                within: offset_ns.abs() <= bound_ns,
            })
        })
        .collect()
}

/// The ns between two CLOCK_MONOTONIC readings, as µs.
fn monotonic_us(later: u64, earlier: u64) -> f64 {
    (i128::from(later) - i128::from(earlier)) as f64 / 1e3
}

/// What every check shares.
struct Bench<'d> {
    writer: &'d ComputeDevice<'d>,
    reader: &'d ComputeDevice<'d>,
    pattern: &'d [u32],
    pattern_import: &'d ImportedBuffer<'d>,
    iterations: u64,
    valid_bits: u32,
    period_ns: f64,
}

impl<'d> Bench<'d> {
    fn calibrate_shape(&self, rng: &mut SplitMix64) -> Result<ShapeCalibration> {
        let mut rounds = START_ROUNDS;
        let mut steps = Vec::with_capacity(CALIBRATION_STEPS);
        for _ in 0..CALIBRATION_STEPS {
            let shape = ChainShape::new(WORDS, rounds, LONG_DISPATCHES)?;
            let mut pass = ChainPass::new(
                self.writer,
                self.pattern_import,
                WORDS,
                ChainOutput::Owned,
                shape,
            )?;
            let mut gpu_ms = Vec::with_capacity(CALIBRATION_SUBMISSIONS);
            for _ in 0..CALIBRATION_SUBMISSIONS {
                let seed = rng.next_u64() as u32;
                let in_flight = pass.submit(seed, None)?;
                let outcome = pass.complete(in_flight)?;
                ensure!(
                    outcome.words == Some(chain_reference(self.pattern, seed, shape)?),
                    "the chain of {rounds} rounds differs from its CPU reference"
                );
                gpu_ms.push(outcome.gpu_time_ns.context("the queue has no timestamps")? / 1e6);
            }
            let fastest = gpu_ms.iter().copied().fold(f64::INFINITY, f64::min);
            steps.push(ShapeStep { rounds, gpu_ms });
            rounds = aim_rounds(rounds, fastest);
        }
        Ok(ShapeCalibration {
            target_ms: TARGET_LONG_MS,
            steps,
            long: ChainShape::new(WORDS, rounds, LONG_DISPATCHES)?,
            writer: ChainShape::new(WORDS, 1, 1)?,
        })
    }

    /// Check 1, and the completion path its pass ran with (every pass of a
    /// device has the same).
    fn readiness(
        &self,
        shape: ChainShape,
        rng: &mut SplitMix64,
    ) -> Result<(ReadinessReport, CompletionPath)> {
        let mut pass = ChainPass::new(
            self.writer,
            self.pattern_import,
            WORDS,
            ChainOutput::Owned,
            shape,
        )?;
        let mut records = Vec::new();
        for iteration in 0..self.iterations {
            let seed = rng.next_u64() as u32;
            let expected = chain_reference(self.pattern, seed, shape)?;
            let in_flight = pass.submit(seed, None)?;
            // One-shot readiness probe (poll(POLLIN, 0), one call), right
            // after the submission returned.
            let readable_at_submit = match in_flight.sync_file() {
                Some(sync_file) => sync_file.probe()?,
                None => true,
            };
            let signal_to_wake_us = match in_flight.sync_file() {
                Some(sync_file) => {
                    sync_file.wait()?;
                    let woke = monotonic_ns();
                    sync_file
                        .info()?
                        .signalled_at_ns()
                        .map(|signalled| monotonic_us(woke, signalled))
                }
                None => None,
            };
            let outcome = pass.complete(in_flight)?;
            let gpu_ms = outcome.gpu_time_ns.map(|ns| ns / 1e6);
            let results_correct = outcome.words.as_ref() == Some(&expected);
            records.push(ReadinessIteration {
                iteration,
                readable_at_submit,
                gpu_ms,
                results_correct,
                signal_to_wake_us,
                pass: !readable_at_submit
                    && results_correct
                    && gpu_ms.is_some_and(|ms| ms >= MIN_LONG_MS),
            });
        }
        let count = |test: &dyn Fn(&ReadinessIteration) -> bool| {
            records.iter().filter(|record| test(record)).count() as u64
        };
        let gpu: Vec<f64> = records.iter().filter_map(|record| record.gpu_ms).collect();
        let report = ReadinessReport {
            pass: !records.is_empty() && records.iter().all(|record| record.pass),
            iterations: records.len() as u64,
            not_readable_at_submit: count(&|record| !record.readable_at_submit),
            results_correct: count(&|record| record.results_correct),
            long_enough: count(&|record| record.gpu_ms.is_some_and(|ms| ms >= MIN_LONG_MS)),
            min_gpu_ms: gpu.iter().copied().reduce(f64::min),
            gpu_ms: Percentiles::of(gpu),
            signal_to_wake_us: Percentiles::of(
                records
                    .iter()
                    .filter_map(|record| record.signal_to_wake_us)
                    .collect(),
            ),
            records,
        };
        Ok((report, pass.completion()))
    }

    /// Check 3, on `slot` imported as `import` on the writer.
    fn pollout(
        &self,
        shape: ChainShape,
        slot: &Slot,
        import: &'d ImportedBuffer<'d>,
        rng: &mut SplitMix64,
    ) -> Result<PolloutReport> {
        let mut pass = ChainPass::new(
            self.writer,
            self.pattern_import,
            WORDS,
            ChainOutput::Slot(import),
            shape,
        )?;
        let dma_buf = &slot.dma_buf;
        let mut records = Vec::new();
        for iteration in 0..self.iterations {
            let seed = rng.next_u64() as u32;
            let expected = chain_reference(self.pattern, seed, shape)?;
            let in_flight = pass.submit(seed, None)?;
            let own = in_flight
                .sync_file()
                .context("the fence export of a long chain gave no sync_file")?;
            // One-shot readiness probes (zero timeout, one call each).
            let pollout_ready_before_import = dma_buf.probe(CpuAccess::Write)?;
            let pollin_ready_before_import = dma_buf.probe(CpuAccess::Read)?;
            dma_buf.import_sync_file(CpuAccess::Write, own)?;
            let pollout_ready_after_import = dma_buf.probe(CpuAccess::Write)?;
            let pollin_ready_after_import = dma_buf.probe(CpuAccess::Read)?;
            let own_signalled_at_import = own.probe()?;
            // The wait: poll(POLLOUT, -1).
            dma_buf.wait(CpuAccess::Write)?;
            let returned = monotonic_ns();
            let own_signalled_when_pollout_returned = own.probe()?;
            let pollout_after_signal_us = own
                .info()?
                .signalled_at_ns()
                .map(|signalled| monotonic_us(returned, signalled));
            let outcome = pass.complete(in_flight)?;
            let results_correct = slot.read_words()? == expected;
            records.push(PolloutIteration {
                iteration,
                pollout_ready_before_import,
                pollin_ready_before_import,
                pollout_ready_after_import,
                pollin_ready_after_import,
                own_signalled_at_import,
                own_signalled_when_pollout_returned,
                pollout_after_signal_us,
                gpu_ms: outcome.gpu_time_ns.map(|ns| ns / 1e6),
                results_correct,
                pass: !pollout_ready_after_import
                    && own_signalled_when_pollout_returned
                    && pollout_after_signal_us.is_some_and(|us| us >= 0.0)
                    && results_correct,
            });
        }
        let count = |test: &dyn Fn(&PolloutIteration) -> bool| {
            records.iter().filter(|record| test(record)).count() as u64
        };
        Ok(PolloutReport {
            pass: !records.is_empty() && records.iter().all(|record| record.pass),
            iterations: records.len() as u64,
            slot_import: import.facts().clone(),
            pollout_ready_before_import: count(&|record| record.pollout_ready_before_import),
            pollin_ready_before_import: count(&|record| record.pollin_ready_before_import),
            pollout_not_ready_after_import: count(&|record| !record.pollout_ready_after_import),
            pollin_ready_after_import: count(&|record| record.pollin_ready_after_import),
            own_signalled_at_import: count(&|record| record.own_signalled_at_import),
            own_signalled_when_pollout_returned: count(&|record| {
                record.own_signalled_when_pollout_returned
            }),
            signal_not_after_pollout: count(&|record| {
                record.pollout_after_signal_us.is_some_and(|us| us >= 0.0)
            }),
            results_correct: count(&|record| record.results_correct),
            pollout_after_signal_us: Percentiles::of(
                records
                    .iter()
                    .filter_map(|record| record.pollout_after_signal_us)
                    .collect(),
            ),
            records,
        })
    }

    /// Check 2 for one lane of R's import of slot j: `iterations` iterations
    /// of each arm, alternated. `model` holds slot j's words as the CPU last
    /// read them.
    fn ordering_lane(
        &self,
        shapes: &ShapeCalibration,
        lane: InputLane,
        slot: &Slot,
        writer_pass: &mut ChainPass<'_>,
        model: &mut Vec<u32>,
        rng: &mut SplitMix64,
    ) -> Result<OrderingLane> {
        let import = match lane {
            InputLane::HostPointer => self.reader.import_host_mapping(
                slot.device_mapping
                    .as_ref()
                    .context("slot j has no device mapping")?,
                ImportMemoryType::Lowest,
            )?,
            InputLane::Udmabuf => self
                .reader
                .import_dma_buf(&slot.dma_buf, ImportMemoryType::Lowest)?,
        };
        let mut reader_pass =
            ChainPass::new(self.reader, &import, WORDS, ChainOutput::Owned, shapes.long)?;
        let mut records = Vec::new();
        for iteration in 0..2 * self.iterations {
            let arm = if iteration % 2 == 0 {
                Arm::Semaphore
            } else {
                Arm::Control
            };
            let reader_seed = rng.next_u64() as u32;
            let writer_seed = rng.next_u64() as u32;
            let reader_expected = chain_reference(model, reader_seed, shapes.long)?;
            let writer_expected = chain_reference(self.pattern, writer_seed, shapes.writer)?;
            let reader_flight = reader_pass.submit(reader_seed, None)?;
            let reader_sync = reader_flight
                .sync_file()
                .context("the reader's fence export gave no sync_file")?;
            let probes =
                self.attach_and_submit(arm, slot, reader_sync, writer_pass, writer_seed)?;
            let writer_out = writer_pass.complete(probes.writer_flight)?;
            let reader_out = reader_pass.complete(reader_flight)?;
            let ticks = writer_out.ticks.zip(reader_out.ticks);
            let to_us = |ticks: i64| ticks as f64 * self.period_ns / 1e3;
            let after_end = ticks
                .map(|(writer, reader)| tick_difference(writer.begin, reader.end, self.valid_bits));
            let after_start = ticks.map(|(writer, reader)| {
                tick_difference(writer.begin, reader.begin, self.valid_bits)
            });
            *model = slot.read_words()?;
            records.push(OrderingIteration {
                iteration,
                arm,
                reader_pending_at_submit: probes.reader_pending_at_submit,
                fence_on_slot_before_import: probes.fence_on_slot_before_import,
                export_pending: probes.export_pending,
                reader_pending_after_writer_submit: probes.reader_pending_after_writer_submit,
                writer_submit_us: probes.writer_submit_us,
                writer_start_after_reader_end_us: after_end.map(to_us),
                writer_start_after_reader_start_us: after_start.map(to_us),
                ordered: after_end.is_some_and(|gap| gap >= 0),
                reader_gpu_ms: reader_out.gpu_time_ns.map(|ns| ns / 1e6),
                writer_gpu_ms: writer_out.gpu_time_ns.map(|ns| ns / 1e6),
                reader_results_correct: reader_out.words.as_ref() == Some(&reader_expected),
                writer_results_correct: *model == writer_expected,
            });
        }
        let semaphore = ArmSummary::of(Arm::Semaphore, &records);
        let control = ArmSummary::of(Arm::Control, &records);
        Ok(OrderingLane {
            lane,
            reader_import: import.facts().clone(),
            semaphore_pass: semaphore.semaphore_passes(self.iterations),
            control_shows_overlap: control.control_shows_overlap(self.iterations),
            semaphore,
            control,
            records,
        })
    }

    /// The CPU side of one ordering iteration, R already submitted: attach
    /// R's sync_file to the slot as a read fence, export the slot's write
    /// fences, and submit W waiting on them (or, in the control arm, not).
    fn attach_and_submit(
        &self,
        arm: Arm,
        slot: &Slot,
        reader_sync: &SyncFile,
        writer_pass: &mut ChainPass<'_>,
        writer_seed: u32,
    ) -> Result<WriterSubmitted> {
        // One-shot readiness probes throughout (zero timeout, one call each).
        let reader_pending_at_submit = !reader_sync.probe()?;
        let fence_on_slot_before_import =
            !slot.dma_buf.export_sync_file(CpuAccess::Write)?.probe()?;
        slot.dma_buf
            .import_sync_file(CpuAccess::Read, reader_sync)?;
        let export = slot.dma_buf.export_sync_file(CpuAccess::Write)?;
        let export_pending = !export.probe()?;
        let wait = match arm {
            Arm::Semaphore => Some(export),
            Arm::Control => None,
        };
        let started = Instant::now();
        let writer_flight = writer_pass.submit(writer_seed, wait)?;
        let writer_submit_us = started.elapsed().as_secs_f64() * 1e6;
        let reader_pending_after_writer_submit = !reader_sync.probe()?;
        Ok(WriterSubmitted {
            writer_flight,
            reader_pending_at_submit,
            fence_on_slot_before_import,
            export_pending,
            reader_pending_after_writer_submit,
            writer_submit_us,
        })
    }
}

/// W's token and what was probed around its submission.
struct WriterSubmitted {
    writer_flight: InFlight,
    reader_pending_at_submit: bool,
    fence_on_slot_before_import: bool,
    export_pending: bool,
    reader_pending_after_writer_submit: bool,
    writer_submit_us: f64,
}

/// Runs S4 on the device of `config.render_minor`.
pub fn run_s4(config: &S4Config) -> Result<S4Report> {
    ensure!(
        config.iterations >= MIN_ITERATIONS,
        "a check needs at least {MIN_ITERATIONS} iterations; {} asked",
        config.iterations
    );
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let instance = VulkanInstance::new()?;
    // Two devices on one render node: two GPU contexts, which the scheduler
    // can run interleaved, as a camera reader and our writer would be.
    let writer = ComputeDevice::open(&instance, config.render_minor)?;
    let reader = ComputeDevice::open(&instance, config.render_minor)?;
    let facts = writer.facts().clone();
    ensure!(
        facts.fence_sync_fd_export,
        "the device cannot export a fence as a sync_file"
    );
    ensure!(
        facts.timestamp_valid_bits > 0,
        "the queue has no timestamps"
    );
    let valid_bits = facts.timestamp_valid_bits;
    let period_ns = f64::from(facts.timestamp_period_ns);
    let same_counter_shape = reader.facts().timestamp_valid_bits == valid_bits
        && reader.facts().timestamp_period_ns == facts.timestamp_period_ns;

    let udmabuf = UdmabufDevice::open(&config.udmabuf_device)?;
    let mut rng = SplitMix64::new(SEED);
    let pattern: Vec<u32> = (0..WORDS).map(|_| rng.next_u64() as u32).collect();
    let mut pattern_slot = Slot::new(&udmabuf, "hyprnux-s4-pattern", false)?;
    pattern_slot.write_words(&pattern)?;
    let slot_c = Slot::new(&udmabuf, "hyprnux-s4-slot-c", false)?;
    let slot_j = Slot::new(&udmabuf, "hyprnux-s4-slot-j", true)?;
    let mut model = slot_j.read_words()?;

    let mut samples = sample_domain(&writer, &reader, "start", valid_bits, period_ns)?;
    let pattern_import = writer.import_dma_buf(&pattern_slot.dma_buf, ImportMemoryType::Lowest)?;
    let c_import = writer.import_dma_buf(&slot_c.dma_buf, ImportMemoryType::Lowest)?;
    let j_import = writer.import_dma_buf(&slot_j.dma_buf, ImportMemoryType::Lowest)?;
    let bench = Bench {
        writer: &writer,
        reader: &reader,
        pattern: &pattern,
        pattern_import: &pattern_import,
        iterations: config.iterations,
        valid_bits,
        period_ns,
    };
    let shape = bench.calibrate_shape(&mut rng)?;
    let (readiness, completion_path) = bench.readiness(shape.long, &mut rng)?;
    let pollout = bench.pollout(shape.long, &slot_c, &c_import, &mut rng)?;
    let mut ordering = Vec::new();
    {
        let mut writer_pass = ChainPass::new(
            &writer,
            &pattern_import,
            WORDS,
            ChainOutput::Slot(&j_import),
            shape.writer,
        )?;
        for lane in [InputLane::HostPointer, InputLane::Udmabuf] {
            ordering.push(bench.ordering_lane(
                &shape,
                lane,
                &slot_j,
                &mut writer_pass,
                &mut model,
                &mut rng,
            )?);
        }
    }
    samples.extend(sample_domain(
        &writer, &reader, "end", valid_bits, period_ns,
    )?);
    let domain = DomainCheck {
        same_domain: same_counter_shape
            && !samples.is_empty()
            && samples.iter().all(|sample| sample.within),
        period_ns,
        valid_bits,
        same_counter_shape,
        max_abs_offset_ns: samples
            .iter()
            .map(|sample| sample.offset_ns.abs())
            .fold(0.0, f64::max),
        samples,
    };
    let writer_ledger = writer.ledger();
    let reader_ledger = reader.ledger();
    let reader_facts = reader.facts().clone();
    let gates = gates(config.iterations, &domain, &readiness, &pollout, &ordering);
    Ok(S4Report {
        pass: !gates.is_empty() && gates.iter().all(|gate| gate.pass),
        gates,
        iterations: config.iterations,
        writer: facts,
        reader: reader_facts,
        completion_path,
        shape,
        domain,
        readiness,
        pollout,
        ordering,
        writer_ledger,
        reader_ledger,
        context_before,
        context_after: run_context(&config.drm_class_dir, config.render_minor),
        timing_note: TIMING_NOTE,
    })
}

/// The verdict's gates.
fn gates(
    iterations: u64,
    domain: &DomainCheck,
    readiness: &ReadinessReport,
    pollout: &PolloutReport,
    ordering: &[OrderingLane],
) -> Vec<Gate> {
    let mut gates = vec![
        Gate {
            name: "iterations".into(),
            pass: iterations >= MIN_ITERATIONS,
            detail: format!("{iterations} per check and arm (at least {MIN_ITERATIONS})"),
        },
        Gate {
            name: "one-timestamp-domain".into(),
            pass: domain.same_domain,
            detail: format!(
                "{} calibrated pairs, largest |offset| {:.0} ns",
                domain.samples.len(),
                domain.max_abs_offset_ns
            ),
        },
        Gate {
            name: "readiness".into(),
            pass: readiness.pass && readiness.iterations >= iterations,
            detail: format!(
                "not readable at submit {}/{}, results correct {}, GPU time at least \
                 {MIN_LONG_MS} ms {}",
                readiness.not_readable_at_submit,
                readiness.iterations,
                readiness.results_correct,
                readiness.long_enough
            ),
        },
        Gate {
            name: "pollout-follows-our-fence".into(),
            pass: pollout.pass && pollout.iterations >= iterations,
            detail: format!(
                "POLLOUT not ready after import {}/{}, own fence signalled at POLLOUT return {}, \
                 signal not after the return {}, results correct {}",
                pollout.pollout_not_ready_after_import,
                pollout.iterations,
                pollout.own_signalled_when_pollout_returned,
                pollout.signal_not_after_pollout,
                pollout.results_correct
            ),
        },
    ];
    if ordering.is_empty() {
        gates.push(Gate {
            name: "ordering".into(),
            pass: false,
            detail: "no lane ran".into(),
        });
    }
    for lane in ordering {
        let semaphore = &lane.semaphore;
        let control = &lane.control;
        gates.push(Gate {
            name: format!("ordering-{}", lane_name(lane.lane)),
            pass: lane.semaphore_pass,
            detail: format!(
                "W after R {}/{}, R in flight at W's submit return {}, export pending {}, W \
                 results correct {}",
                semaphore.ordered,
                semaphore.iterations,
                semaphore.reader_pending_after_writer_submit,
                semaphore.export_pending,
                semaphore.writer_results_correct
            ),
        });
        gates.push(Gate {
            name: format!("control-overlaps-{}", lane_name(lane.lane)),
            pass: lane.control_shows_overlap,
            detail: format!(
                "W started before R ended in {}/{} control iterations",
                control.overlapped, control.iterations
            ),
        });
    }
    gates
}

/// The lane's name as the reports spell it.
pub fn lane_name(lane: InputLane) -> &'static str {
    match lane {
        InputLane::Udmabuf => "udmabuf",
        InputLane::HostPointer => "host-pointer",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(arm: Arm, gap_us: Option<f64>) -> OrderingIteration {
        OrderingIteration {
            iteration: 0,
            arm,
            reader_pending_at_submit: true,
            fence_on_slot_before_import: false,
            export_pending: true,
            reader_pending_after_writer_submit: true,
            writer_submit_us: 50.0,
            writer_start_after_reader_end_us: gap_us,
            writer_start_after_reader_start_us: None,
            ordered: gap_us.is_some_and(|gap| gap >= 0.0),
            reader_gpu_ms: Some(10.0),
            writer_gpu_ms: Some(0.1),
            reader_results_correct: true,
            writer_results_correct: true,
        }
    }

    #[test]
    fn the_arm_verdicts_refuse_empty_and_short_sets() {
        let none = ArmSummary::of(Arm::Semaphore, &[]);
        assert!(!none.semaphore_passes(0));
        assert!(!none.control_shows_overlap(0));
        let records: Vec<_> = (0..4).map(|_| record(Arm::Semaphore, Some(3.0))).collect();
        let summary = ArmSummary::of(Arm::Semaphore, &records);
        assert!(summary.semaphore_passes(4));
        assert!(!summary.semaphore_passes(5), "fewer iterations than asked");
    }

    #[test]
    fn one_unordered_iteration_fails_the_semaphore_arm() {
        let mut records: Vec<_> = (0..4).map(|_| record(Arm::Semaphore, Some(3.0))).collect();
        records.push(record(Arm::Semaphore, Some(-1.0)));
        records.push(record(Arm::Control, Some(-1.0)));
        let summary = ArmSummary::of(Arm::Semaphore, &records);
        assert_eq!((summary.iterations, summary.ordered), (5, 4));
        assert!(!summary.semaphore_passes(5));
        let mut blocked = record(Arm::Semaphore, Some(3.0));
        blocked.reader_pending_after_writer_submit = false;
        assert!(!ArmSummary::of(Arm::Semaphore, &[blocked]).semaphore_passes(1));
    }

    #[test]
    fn the_control_needs_overlap_in_most_iterations() {
        let half = [
            record(Arm::Control, Some(-2.0)),
            record(Arm::Control, Some(1.0)),
        ];
        assert!(!ArmSummary::of(Arm::Control, &half).control_shows_overlap(2));
        let most = [
            record(Arm::Control, Some(-2.0)),
            record(Arm::Control, Some(-1.0)),
            record(Arm::Control, Some(1.0)),
        ];
        let summary = ArmSummary::of(Arm::Control, &most);
        assert_eq!(summary.overlapped, 2);
        assert!(summary.control_shows_overlap(3));
        assert_eq!(summary.min_writer_start_after_reader_end_us, Some(-2.0));
    }

    #[test]
    fn rounds_are_aimed_at_the_target_and_clamped() {
        assert_eq!(aim_rounds(64, TARGET_LONG_MS), 64);
        assert_eq!(aim_rounds(64, TARGET_LONG_MS / 4.0), 256);
        assert_eq!(aim_rounds(64, 0.0), 1024);
        assert_eq!(aim_rounds(MAX_CHAIN_ROUNDS, 1e-3), MAX_CHAIN_ROUNDS);
        assert_eq!(aim_rounds(1, 1e9), 1);
    }

    #[test]
    fn one_counter_has_no_offset_and_another_is_caught() {
        let period = 52.083_332;
        let bits = 36;
        let writer = Calibration {
            device_ticks: (1 << 36) - 10,
            monotonic_ns: 5_000_000_000,
            max_deviation_ns: 100,
        };
        // 1 000 ticks later on the same counter (wrapped), 1 000 periods of
        // monotonic time later.
        let reader = Calibration {
            device_ticks: 990,
            monotonic_ns: 5_000_000_000 + (1000.0 * period) as u64,
            max_deviation_ns: 100,
        };
        assert!(domain_offset_ns(&writer, &reader, bits, period).abs() < 1.0);
        let elsewhere = Calibration {
            device_ticks: 990 + 1_000_000,
            ..reader
        };
        assert!(domain_offset_ns(&writer, &elsewhere, bits, period) > 1e7);
    }

    #[test]
    fn a_u64_load_splits_into_little_endian_words() {
        assert_eq!(
            split_pair(0x1122_3344_5566_7788),
            [0x5566_7788, 0x1122_3344]
        );
    }
}
