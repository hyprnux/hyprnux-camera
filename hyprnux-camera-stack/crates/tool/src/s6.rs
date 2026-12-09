//! S6: timing. The line-sums pass stands in for the ISP and runs through the
//! timing harness ([`crate::timing`]) at four sizes, two packings, two input
//! lanes and two cadences, then at each requested subgroup size.
//!
//! An input set is one lane, one size and one packing: a ring of [`SLOTS`]
//! sealed memfds, each imported once (by host pointer, S3's pick, at every
//! size; as a udmabuf at 1920x1080 and full size), and the line-sums pass over
//! them. Each slot's content is generated, encoded and written back
//! (CLFLUSHOPT, SFENCE) once, when the set is made. Per frame the producer
//! re-stamps line 0 alone with a counter that never repeats, re-encodes that
//! line into the slot (written back inside the WRITE bracket on a udmabuf;
//! the host-pointer import is coherent, so not on that lane) and updates the
//! line's reference: the frame is new to the GPU, and the producer's cost
//! stays out of the cadence, so back to back means back to back. Every line
//! of every frame is compared with the CPU reference.
//!
//! Each input set runs a back-to-back stream and a stream paced at
//! [`SENSOR_PERIOD_NS`] by a timerfd. At 1920x1080 and full size on the
//! host-pointer lane, it then runs back-to-back streams with the compiler's
//! subgroup size and with each size of [`SUBGROUP_SIZES`] the device accepts,
//! alternated over [`S6Config::rounds`] rounds (reversed every other round);
//! the fastest fixed size wins only if its pooled GPU median is more than
//! [`SUBGROUP_MARGIN`] below the compiler's choice.
//!
//! P5 and P16 are about the ISP's passes, not this stand-in: their rows carry
//! the stand-in's numbers next to the thresholds, marked NOT EVALUATED, and
//! the ISP reruns the same harness with its own [`TimedPass`].
//!
//! The thread is pinned to one CPU ([`S6Config::cpu`]) once the device is
//! open. The GT frequency and the load average are recorded around every
//! stream, and the actual GT frequency just after every frame's submission
//! (with the rest of the resource ledger, [`crate::ledger`]).
//!
//! S6's verdict is its four conditions ([`CONDITIONS`]) in every planned
//! stream. Recorded beside it, not judged: each stream's bracket measure and
//! their sum ([`BracketSummary`]); the calibration points against their
//! in-flight twins ([`CalibrationSummary`]); and whether the subgroup
//! comparison is complete.

use std::ffi::CString;
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    line_sums, pack_csi2_raw10, pack_unpacked16, render_node_power, Anchor, CalibrationSet,
    ComputeDevice, DeviceFacts, FrameLayout, ImportMemoryType, ImportedBuffer, InFlight,
    LedgerSnapshot, LineSums, LineSumsPass, Packing, PassFacts, RenderMinor, RenderNodePower,
    SubgroupFacts, VulkanInstance, CALIBRATION_INTERVAL_FRAMES, CALIBRATION_SAMPLES,
};
use hyprnux_camera_stack_uapi::{
    pin_current_thread, round_up_to_page, store_fence, thread_cpu_ns, CpuAccess, DeviceMapping,
    UdmabufDevice,
};
use serde::Serialize;

use crate::ledger::Ledger;
use crate::s1::{
    bracket, create_slots, import_slot, run_context, InputLane, Percentiles, RunContext, Slot,
    SLOTS,
};
use crate::s4::{lane_name, Gate};
use crate::s5::{cpu_frequency, CpuFrequency};
use crate::synth::{Content, SyntheticFrame};
use crate::timing::{
    check_stream, frame_row, run_stream, BracketMeasure, Cadence, FrameRecord, InFlightProbe,
    Margins, StreamChecks, StreamPlan, StreamTimings, TimedOutcome, TimedPass, CONDITIONS,
    FRAME_COLUMNS, RECORDED_FRAMES, RECORDS, REPLAY_WRAP_FRAME, SENSOR_PERIOD_NS, TIMING_NOTE,
    WARM_UP_FRAMES,
};

/// One frame size of the bench, with its strides.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Size {
    pub name: &'static str,
    pub width: u32,
    pub height: u32,
    /// 16-bit containers: twice the width, except at full size, where S1's
    /// 64-byte aligned stride is kept.
    pub unpacked_stride: u32,
    /// CSI-2 RAW10 at its tight stride (width / 4 × 5).
    pub packed_stride: u32,
}

impl Size {
    pub fn stride(&self, packing: Packing) -> u32 {
        match packing {
            Packing::Unpacked16 => self.unpacked_stride,
            Packing::Csi2Raw10 => self.packed_stride,
        }
    }
}

/// The four sizes, smallest first; the last is the sensor's full mode.
pub const SIZES: [Size; 4] = [
    Size {
        name: "640x480",
        width: 640,
        height: 480,
        unpacked_stride: 1280,
        packed_stride: 800,
    },
    Size {
        name: "1280x720",
        width: 1280,
        height: 720,
        unpacked_stride: 2560,
        packed_stride: 1600,
    },
    Size {
        name: "1920x1080",
        width: 1920,
        height: 1080,
        unpacked_stride: 3840,
        packed_stride: 2400,
    },
    Size {
        name: "3856x2176",
        width: 3856,
        height: 2176,
        unpacked_stride: 7744,
        packed_stride: 4820,
    },
];

/// Indices into [`SIZES`] of the sizes the udmabuf lane and the subgroup
/// comparison run at: 1920x1080 and full size.
pub const LARGE_SIZES: [usize; 2] = [2, 3];
pub const PACKINGS: [Packing; 2] = [Packing::Csi2Raw10, Packing::Unpacked16];
/// The subgroup sizes S6 requests, when the device accepts them.
pub const SUBGROUP_SIZES: [u32; 3] = [8, 16, 32];
/// Relative GPU median gain a fixed subgroup size needs over the compiler's
/// choice to win.
pub const SUBGROUP_MARGIN: f64 = 0.05;
/// Alternated rounds of the subgroup comparison unless told otherwise.
pub const DEFAULT_ROUNDS: u64 = 2;
/// The fewest rounds: each order once (forward, then reversed).
pub const MIN_ROUNDS: u64 = 2;
/// What P5 and P16 rows say until the ISP's passes run.
pub const NOT_EVALUATED: &str = "NOT EVALUATED";

/// Where and how S6 runs.
#[derive(Debug, Clone)]
pub struct S6Config {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
    pub cpu_sys_dir: PathBuf,
    /// The CPU the bench thread is pinned to.
    pub cpu: usize,
    /// Rounds of the alternated subgroup comparison.
    pub rounds: u64,
}

impl S6Config {
    /// Refuses fewer than [`MIN_ROUNDS`] rounds.
    pub fn check(&self) -> Result<()> {
        ensure!(
            self.rounds >= MIN_ROUNDS,
            "the subgroup comparison needs at least {MIN_ROUNDS} rounds (each order once); {} \
             asked",
            self.rounds
        );
        Ok(())
    }
}

/// The subgroup size a pipeline is built with.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SubgroupChoice {
    /// None requested: the compiler's choice.
    Default,
    /// `requiredSubgroupSize`.
    Fixed(u32),
}

impl SubgroupChoice {
    /// `default`, or the size.
    pub fn label(self) -> String {
        match self {
            Self::Default => "default".to_owned(),
            Self::Fixed(size) => size.to_string(),
        }
    }
}

/// Why a stream runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Purpose {
    /// The size × packing × lane × cadence matrix.
    Matrix,
    /// One arm of the subgroup comparison, in round `round` (from 0).
    SubgroupArm { round: u64 },
}

/// One planned stream.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct StreamSpec {
    pub lane: InputLane,
    pub size: Size,
    pub packing: Packing,
    pub cadence: Cadence,
    pub subgroup: SubgroupChoice,
    pub purpose: Purpose,
}

impl StreamSpec {
    /// `<lane>/<size>/<packing>/<cadence>` for the matrix,
    /// `<lane>/<size>/<packing>/subgroup-<size>/round-<n>` for the arms.
    pub fn name(&self) -> String {
        let base = format!(
            "{}/{}/{}",
            lane_name(self.lane),
            self.size.name,
            packing_name(self.packing)
        );
        match self.purpose {
            Purpose::Matrix => format!("{base}/{}", self.cadence.name()),
            Purpose::SubgroupArm { round } => {
                format!("{base}/subgroup-{}/round-{round}", self.subgroup.label())
            }
        }
    }
}

pub fn packing_name(packing: Packing) -> &'static str {
    match packing {
        Packing::Unpacked16 => "unpacked16",
        Packing::Csi2Raw10 => "csi2-raw10",
    }
}

/// The input sets of the bench, in run order, each with its streams:
/// every size on the host-pointer lane, then the large sizes on udmabuf;
/// `subgroups` are the fixed sizes the device accepts (empty without
/// subgroup size control).
pub fn plan(subgroups: &[u32], rounds: u64) -> Vec<Vec<StreamSpec>> {
    let mut sets = Vec::new();
    let lanes = [
        (InputLane::HostPointer, (0..SIZES.len()).collect::<Vec<_>>()),
        (InputLane::Udmabuf, LARGE_SIZES.to_vec()),
    ];
    for (lane, sizes) in lanes {
        for &size_index in &sizes {
            for packing in PACKINGS {
                let size = SIZES[size_index];
                let spec = |cadence, subgroup, purpose| StreamSpec {
                    lane,
                    size,
                    packing,
                    cadence,
                    subgroup,
                    purpose,
                };
                let mut streams = vec![
                    spec(
                        Cadence::BackToBack,
                        SubgroupChoice::Default,
                        Purpose::Matrix,
                    ),
                    spec(
                        Cadence::Paced {
                            period_ns: SENSOR_PERIOD_NS,
                        },
                        SubgroupChoice::Default,
                        Purpose::Matrix,
                    ),
                ];
                let compared = lane == InputLane::HostPointer
                    && LARGE_SIZES.contains(&size_index)
                    && !subgroups.is_empty();
                if compared {
                    let choices: Vec<SubgroupChoice> = [SubgroupChoice::Default]
                        .into_iter()
                        .chain(subgroups.iter().map(|&size| SubgroupChoice::Fixed(size)))
                        .collect();
                    for round in 0..rounds {
                        let ordered: Vec<SubgroupChoice> = if round % 2 == 0 {
                            choices.clone()
                        } else {
                            choices.iter().rev().copied().collect()
                        };
                        for choice in ordered {
                            streams.push(spec(
                                Cadence::BackToBack,
                                choice,
                                Purpose::SubgroupArm { round },
                            ));
                        }
                    }
                }
                sets.push(streams);
            }
        }
    }
    sets
}

/// One stream of the report.
#[derive(Debug, Clone, Serialize)]
pub struct StreamReport {
    pub name: String,
    pub spec: StreamSpec,
    pub stride: u32,
    /// The four conditions held and the stream ran without an error.
    pub pass: bool,
    pub error: Option<String>,
    pub gates: Vec<Gate>,
    pub pass_facts: Option<PassFacts>,
    pub checks: Option<StreamChecks>,
    pub timings: Option<StreamTimings>,
    pub calibrations: Vec<Anchor>,
    /// The calibration points' in-flight twins.
    pub probes: Vec<InFlightProbe>,
    pub context_before: RunContext,
    pub context_after: RunContext,
    /// The per-frame records, written to the frames file, not the report.
    #[serde(skip)]
    pub frames: Vec<FrameRecord>,
    #[serde(skip)]
    pub period_ns: f64,
}

impl StreamReport {
    fn failed(spec: StreamSpec, error: String, context: RunContext) -> Self {
        Self {
            name: spec.name(),
            spec,
            stride: spec.size.stride(spec.packing),
            pass: false,
            error: Some(error),
            gates: Vec::new(),
            pass_facts: None,
            checks: None,
            timings: None,
            calibrations: Vec::new(),
            probes: Vec::new(),
            context_before: context.clone(),
            context_after: context,
            frames: Vec::new(),
            period_ns: 0.0,
        }
    }

    /// The GPU times of its recorded frames, in µs.
    fn recorded_gpu_us(&self) -> Vec<f64> {
        self.frames
            .iter()
            .filter(|frame| frame.recorded)
            .filter_map(|frame| frame.gpu_us(self.period_ns))
            .collect()
    }
}

/// The line-sums pass over one input set, as a [`TimedPass`].
struct LineSumsStandIn<'p, 'd> {
    pass: LineSumsPass<'d>,
    lane: InputLane,
    layout: FrameLayout,
    slots: &'p mut [Slot],
    frames: &'p mut [SyntheticFrame],
    references: &'p mut [Vec<LineSums>],
    /// The last stamp written; frames are stamped from 1 after the slots'
    /// own content, and a stamp never repeats within the bench.
    stamp: &'p mut u64,
}

impl TimedPass for LineSumsStandIn<'_, '_> {
    fn slots(&self) -> usize {
        self.slots.len()
    }

    fn produce(&mut self, slot: usize) -> Result<()> {
        *self.stamp += 1;
        let stamp = *self.stamp;
        let frame = self.frames.get_mut(slot).context("no such slot")?;
        frame.restamp(stamp);
        let memory = self.slots.get_mut(slot).context("no such slot")?;
        let line_bytes = usize::try_from(self.layout.packing().line_bytes(self.layout.width()))?;
        let packing = self.layout.packing();
        let write_back = self.lane == InputLane::Udmabuf;
        let line = frame.line(0);
        let mapping = &mut memory.mapping;
        bracket(
            memory.dma_buf.as_ref(),
            CpuAccess::Write,
            || -> Result<()> {
                let out = mapping
                    .as_mut_slice()
                    .get_mut(..line_bytes)
                    .context("the slot is shorter than one line")?;
                match packing {
                    Packing::Unpacked16 => pack_unpacked16(line, out)?,
                    Packing::Csi2Raw10 => pack_csi2_raw10(line, out)?,
                }
                if write_back {
                    mapping.write_back(0..line_bytes);
                    store_fence();
                }
                Ok(())
            },
        )??;
        let reference = self.references.get_mut(slot).context("no such slot")?;
        let first = reference.first_mut().context("an empty reference")?;
        *first = line_sums(frame.line(0));
        Ok(())
    }

    fn submit(&mut self, slot: usize) -> Result<InFlight> {
        Ok(self.pass.submit(slot)?)
    }

    fn complete(&mut self, slot: usize, in_flight: InFlight) -> Result<TimedOutcome> {
        let outcome = self.pass.complete(in_flight)?;
        let check_start = thread_cpu_ns();
        let reference = self.references.get(slot).context("no such slot")?;
        let compared = reference.len().max(outcome.sums.len());
        let equal = outcome
            .sums
            .iter()
            .zip(reference)
            .filter(|(found, expected)| found == expected)
            .count();
        Ok(TimedOutcome {
            ticks: outcome.ticks,
            signalled_ns: outcome.signalled_ns,
            units_compared: compared as u64,
            units_equal: equal as u64,
            check_cpu_ns: thread_cpu_ns().saturating_sub(check_start),
        })
    }
}

/// An input set's slots, their content and references.
struct InputSet {
    layout: FrameLayout,
    slots: Vec<Slot>,
    frames: Vec<SyntheticFrame>,
    references: Vec<Vec<LineSums>>,
}

/// Makes the slots of `spec`'s lane, size and packing and writes each one's
/// content once, written back whole.
fn make_input_set(
    udmabuf: &UdmabufDevice,
    spec: &StreamSpec,
    seed: u64,
) -> Result<(InputSet, Vec<DeviceMapping>)> {
    let stride = spec.size.stride(spec.packing);
    let layout = FrameLayout::new(spec.size.width, spec.size.height, stride, spec.packing)?;
    let name = CString::new(format!(
        "hyprnux-s6-{}-{}-{}",
        lane_name(spec.lane),
        spec.size.name,
        packing_name(spec.packing)
    ))?;
    let (mut slots, device_mappings) = create_slots(
        Some(udmabuf),
        &name,
        round_up_to_page(layout.frame_bytes()),
        spec.lane,
    )?;
    let content = Content {
        high_bits: spec.packing == Packing::Unpacked16,
    };
    let mut frames = Vec::with_capacity(SLOTS);
    let mut references = Vec::with_capacity(SLOTS);
    for (index, slot) in (0u64..).zip(slots.iter_mut()) {
        let mut frame = SyntheticFrame::new(layout, content);
        frame.generate(seed, index);
        let mapping = &mut slot.mapping;
        bracket(slot.dma_buf.as_ref(), CpuAccess::Write, || -> Result<()> {
            frame.encode_into(seed, mapping.as_mut_slice())?;
            mapping.write_back(0..mapping.len());
            store_fence();
            Ok(())
        })??;
        references.push(frame.reference());
        frames.push(frame);
    }
    Ok((
        InputSet {
            layout,
            slots,
            frames,
            references,
        },
        device_mappings,
    ))
}

/// What the streams of the bench share.
struct Bench<'a, 'd> {
    device: &'a ComputeDevice<'d>,
    udmabuf: &'a UdmabufDevice,
    ledger: &'a Ledger,
    config: &'a S6Config,
    stamp: u64,
}

impl Bench<'_, '_> {
    fn context(&self) -> RunContext {
        run_context(&self.config.drm_class_dir, self.config.render_minor)
    }

    /// Runs every stream of one input set; a set that cannot be made fails
    /// each of its streams with the reason.
    fn run_set(&mut self, specs: &[StreamSpec], seed: u64) -> Vec<StreamReport> {
        let Some(first) = specs.first() else {
            return Vec::new();
        };
        let made = make_input_set(self.udmabuf, first, seed);
        let (mut set, device_mappings) = match made {
            Ok(made) => made,
            Err(error) => {
                let error = format!("making the input set: {error:#}");
                return specs
                    .iter()
                    .map(|spec| StreamReport::failed(*spec, error.clone(), self.context()))
                    .collect();
            }
        };
        let imports = (0..SLOTS)
            .map(|index| {
                import_slot(
                    self.device,
                    &set.slots,
                    &device_mappings,
                    index,
                    first.lane,
                    ImportMemoryType::Lowest,
                )
            })
            .collect::<Result<Vec<_>>>();
        let imports = match imports {
            Ok(imports) => imports,
            Err(error) => {
                let error = format!("importing the input set: {error:#}");
                return specs
                    .iter()
                    .map(|spec| StreamReport::failed(*spec, error.clone(), self.context()))
                    .collect();
            }
        };
        specs
            .iter()
            .map(|spec| self.run_one(spec, &mut set, &imports))
            .collect()
    }

    /// Runs one stream: a new pipeline over the set's imports, the harness,
    /// the checks.
    fn run_one(
        &mut self,
        spec: &StreamSpec,
        set: &mut InputSet,
        imports: &[ImportedBuffer<'_>],
    ) -> StreamReport {
        let context_before = self.context();
        let built = match spec.subgroup {
            SubgroupChoice::Default => LineSumsPass::new(self.device, set.layout, imports),
            SubgroupChoice::Fixed(size) => self.device.subgroup_size(size).and_then(|size| {
                LineSumsPass::with_subgroup_size(self.device, set.layout, imports, size)
            }),
        };
        let pass = match built {
            Ok(pass) => pass,
            Err(error) => {
                return StreamReport::failed(
                    *spec,
                    format!("building the pass: {error}"),
                    context_before,
                )
            }
        };
        let pass_facts = pass.facts();
        let mut stand_in = LineSumsStandIn {
            pass,
            lane: spec.lane,
            layout: set.layout,
            slots: &mut set.slots,
            frames: &mut set.frames,
            references: &mut set.references,
            stamp: &mut self.stamp,
        };
        let run = run_stream(
            self.device,
            &mut stand_in,
            StreamPlan::standard(spec.cadence),
            self.ledger,
            None,
        );
        drop(stand_in);
        let checks = check_stream(&run);
        let gates = checks.gates();
        let pass = run.error.is_none() && !gates.is_empty() && gates.iter().all(|gate| gate.pass);
        let timings = StreamTimings::of(&run);
        StreamReport {
            name: spec.name(),
            spec: *spec,
            stride: set.layout.stride(),
            pass,
            error: run.error.clone(),
            gates,
            pass_facts: Some(pass_facts),
            timings: Some(timings),
            checks: Some(checks),
            calibrations: run.anchors,
            probes: run.probes,
            context_before,
            context_after: self.context(),
            frames: run.frames,
            period_ns: run.period_ns,
        }
    }
}

/// A subgroup size the device refused, and why.
#[derive(Debug, Clone, Serialize)]
pub struct RefusedSize {
    pub size: u32,
    pub reason: String,
}

/// One arm of a subgroup comparison, pooled over its rounds.
#[derive(Debug, Clone, Serialize)]
pub struct SubgroupArm {
    pub choice: SubgroupChoice,
    pub streams: usize,
    pub streams_passed: usize,
    /// The subgroup size each of its pipelines was compiled at, in round
    /// order; `None` where the driver does not tell.
    pub compiled_sizes: Vec<Option<u32>>,
    /// The recorded frames' GPU times, pooled over the rounds.
    pub gpu_us: Option<Percentiles>,
    /// Each round's GPU median, in round order.
    pub round_p50_us: Vec<Option<f64>>,
}

/// The subgroup comparison at one size and packing.
#[derive(Debug, Clone, Serialize)]
pub struct SubgroupComparison {
    pub size: &'static str,
    pub packing: Packing,
    pub arms: Vec<SubgroupArm>,
    /// The verdict of [`pick_winner`] on the pooled medians.
    pub verdict: WinnerVerdict,
}

/// Which subgroup size wins a comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct WinnerVerdict {
    /// The fixed size with the lowest GPU median.
    pub fastest_fixed: Option<u32>,
    /// How far that median is below the default's, as a fraction of the
    /// default's (negative when slower).
    pub gain_over_default: Option<f64>,
    /// The fastest fixed size when its gain is above [`SUBGROUP_MARGIN`],
    /// else the default; `None` without the medians to decide.
    pub winner: Option<SubgroupChoice>,
}

/// Picks the winner from the default's GPU median and each fixed size's.
pub fn pick_winner(default_p50: Option<f64>, fixed_p50: &[(u32, Option<f64>)]) -> WinnerVerdict {
    let fastest = fixed_p50
        .iter()
        .filter_map(|&(size, p50)| p50.map(|p50| (size, p50)))
        .min_by(|a, b| a.1.total_cmp(&b.1));
    let gain = match (default_p50, fastest) {
        (Some(default), Some((_, p50))) if default > 0.0 => Some((default - p50) / default),
        _ => None,
    };
    let winner = match (gain, fastest) {
        (Some(gain), Some((size, _))) if gain > SUBGROUP_MARGIN => {
            Some(SubgroupChoice::Fixed(size))
        }
        (Some(_), _) => Some(SubgroupChoice::Default),
        _ => None,
    };
    WinnerVerdict {
        fastest_fixed: fastest.map(|(size, _)| size),
        gain_over_default: gain,
        winner,
    }
}

/// The subgroup half of the report.
#[derive(Debug, Clone, Serialize)]
pub struct SubgroupReport {
    pub facts: SubgroupFacts,
    pub requested: Vec<u32>,
    pub accepted: Vec<u32>,
    pub refused: Vec<RefusedSize>,
    pub rounds: u64,
    pub margin: f64,
    /// The sizes the compiler picked when none was requested, over every
    /// stream built so (sorted, each once); empty when the driver does not
    /// tell.
    pub default_compiled_sizes: Vec<u32>,
    pub comparisons: Vec<SubgroupComparison>,
}

/// The comparisons of `streams`' subgroup arms, one per large size and
/// packing that has arms.
pub fn compare_subgroups(streams: &[StreamReport], accepted: &[u32]) -> Vec<SubgroupComparison> {
    let choices: Vec<SubgroupChoice> = [SubgroupChoice::Default]
        .into_iter()
        .chain(accepted.iter().map(|&size| SubgroupChoice::Fixed(size)))
        .collect();
    let mut comparisons = Vec::new();
    for size_index in LARGE_SIZES {
        let size = SIZES[size_index];
        for packing in PACKINGS {
            let arm_streams: Vec<&StreamReport> = streams
                .iter()
                .filter(|stream| {
                    matches!(stream.spec.purpose, Purpose::SubgroupArm { .. })
                        && stream.spec.size.name == size.name
                        && stream.spec.packing == packing
                })
                .collect();
            if arm_streams.is_empty() {
                continue;
            }
            let arms: Vec<SubgroupArm> = choices
                .iter()
                .map(|&choice| {
                    let mut of_choice: Vec<&StreamReport> = arm_streams
                        .iter()
                        .copied()
                        .filter(|stream| stream.spec.subgroup == choice)
                        .collect();
                    of_choice.sort_by_key(|stream| match stream.spec.purpose {
                        Purpose::SubgroupArm { round } => round,
                        Purpose::Matrix => 0,
                    });
                    SubgroupArm {
                        choice,
                        streams: of_choice.len(),
                        streams_passed: of_choice.iter().filter(|stream| stream.pass).count(),
                        compiled_sizes: of_choice
                            .iter()
                            .map(|stream| {
                                stream
                                    .pass_facts
                                    .as_ref()
                                    .and_then(|facts| facts.compiled_subgroup_size)
                            })
                            .collect(),
                        gpu_us: Percentiles::of(
                            of_choice
                                .iter()
                                .flat_map(|stream| stream.recorded_gpu_us())
                                .collect(),
                        ),
                        round_p50_us: of_choice
                            .iter()
                            .map(|stream| {
                                Percentiles::of(stream.recorded_gpu_us()).map(|gpu| gpu.p50)
                            })
                            .collect(),
                    }
                })
                .collect();
            let p50 = |arm: &SubgroupArm| arm.gpu_us.as_ref().map(|gpu| gpu.p50);
            let default_p50 = arms
                .iter()
                .find(|arm| arm.choice == SubgroupChoice::Default)
                .and_then(p50);
            let fixed: Vec<(u32, Option<f64>)> = arms
                .iter()
                .filter_map(|arm| match arm.choice {
                    SubgroupChoice::Fixed(size) => Some((size, p50(arm))),
                    SubgroupChoice::Default => None,
                })
                .collect();
            comparisons.push(SubgroupComparison {
                size: size.name,
                packing,
                verdict: pick_winner(default_p50, &fixed),
                arms,
            });
        }
    }
    comparisons
}

/// The statistic a threshold reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Statistic {
    GpuP50,
    GpuP95,
    SubmitPathP95,
}

impl Statistic {
    fn of(self, timings: &StreamTimings) -> Option<f64> {
        match self {
            Self::GpuP50 => timings.gpu_us.as_ref().map(|gpu| gpu.p50),
            Self::GpuP95 => timings.gpu_us.as_ref().map(|gpu| gpu.p95),
            Self::SubmitPathP95 => timings.submit_path_us.as_ref().map(|submit| submit.p95),
        }
    }
}

/// One stream's value of a threshold's statistic.
#[derive(Debug, Clone, Serialize)]
pub struct StandInValue {
    pub stream: String,
    pub value_us: Option<f64>,
}

/// A P5 or P16 threshold with the stand-in's numbers beside it. The status
/// is always [`NOT_EVALUATED`]: the thresholds are about the ISP's passes.
#[derive(Debug, Clone, Serialize)]
pub struct ThresholdRow {
    pub criterion: &'static str,
    pub measure: &'static str,
    pub statistic: Statistic,
    pub limit_us: f64,
    /// The value past which the criterion says stop.
    pub stop_us: Option<f64>,
    pub status: &'static str,
    /// The line-sums stand-in's values, for scale.
    pub stand_in: Vec<StandInValue>,
    pub stand_in_worst_us: Option<f64>,
}

/// A threshold and the matrix streams whose numbers stand beside it.
struct RowSpec {
    criterion: &'static str,
    measure: &'static str,
    statistic: Statistic,
    limit_us: f64,
    stop_us: Option<f64>,
    selects: fn(&StreamSpec) -> bool,
}

fn host_matrix(spec: &StreamSpec, size: &str) -> bool {
    spec.purpose == Purpose::Matrix && spec.lane == InputLane::HostPointer && spec.size.name == size
}

const ROWS: [RowSpec; 7] = [
    RowSpec {
        criterion: "P5",
        measure: "full size, all stages: GPU p95 <= 17.5 ms; stop if > 35.0 ms",
        statistic: Statistic::GpuP95,
        limit_us: 17_500.0,
        stop_us: Some(35_000.0),
        selects: |spec| host_matrix(spec, "3856x2176"),
    },
    RowSpec {
        criterion: "P16",
        measure: "fused pass with statistics and NV12 at 1920x1080: GPU p95 <= A's median \
                  (planning target 1650 us)",
        statistic: Statistic::GpuP95,
        limit_us: 1_650.0,
        stop_us: None,
        selects: |spec| host_matrix(spec, "1920x1080"),
    },
    RowSpec {
        criterion: "P16",
        measure: "fused pass with statistics and NV12 at full size: GPU p95 <= A's median \
                  (planning target 4800 us)",
        statistic: Statistic::GpuP95,
        limit_us: 4_800.0,
        stop_us: None,
        selects: |spec| host_matrix(spec, "3856x2176"),
    },
    RowSpec {
        criterion: "P16",
        measure: "core GPU median <= 1.0 ms at packed 640x480",
        statistic: Statistic::GpuP50,
        limit_us: 1_000.0,
        stop_us: None,
        selects: |spec| host_matrix(spec, "640x480") && spec.packing == Packing::Csi2Raw10,
    },
    RowSpec {
        criterion: "P16",
        measure: "core GPU median <= 1.35 ms at 1920x1080",
        statistic: Statistic::GpuP50,
        limit_us: 1_350.0,
        stop_us: None,
        selects: |spec| host_matrix(spec, "1920x1080"),
    },
    RowSpec {
        criterion: "P16",
        measure: "core GPU median <= 4.4 ms at full size",
        statistic: Statistic::GpuP50,
        limit_us: 4_400.0,
        stop_us: None,
        selects: |spec| host_matrix(spec, "3856x2176"),
    },
    RowSpec {
        criterion: "P16",
        measure: "submit-path CPU p95 <= 300 us",
        statistic: Statistic::SubmitPathP95,
        limit_us: 300.0,
        stop_us: None,
        selects: |spec| spec.purpose == Purpose::Matrix,
    },
];

/// The P5 and P16 rows with the stand-in's values of `streams`.
pub fn threshold_rows(streams: &[StreamReport]) -> Vec<ThresholdRow> {
    ROWS.iter()
        .map(|row| {
            let stand_in: Vec<StandInValue> = streams
                .iter()
                .filter(|stream| (row.selects)(&stream.spec))
                .map(|stream| StandInValue {
                    stream: stream.name.clone(),
                    value_us: stream
                        .timings
                        .as_ref()
                        .and_then(|timings| row.statistic.of(timings)),
                })
                .collect();
            ThresholdRow {
                criterion: row.criterion,
                measure: row.measure,
                statistic: row.statistic,
                limit_us: row.limit_us,
                stop_us: row.stop_us,
                status: NOT_EVALUATED,
                stand_in_worst_us: stand_in
                    .iter()
                    .filter_map(|value| value.value_us)
                    .max_by(f64::total_cmp),
                stand_in,
            }
        })
        .collect()
}

/// The bench's plan, for the report.
#[derive(Debug, Clone, Serialize)]
pub struct PlanFacts {
    pub warm_up_frames: u64,
    pub recorded_frames: u64,
    pub calibration_interval_frames: u64,
    /// The frames a complete stream calibrates before (the last: after its
    /// last frame).
    pub calibrations_before_frames: Vec<u64>,
    pub sensor_period_ns: u64,
    pub replay_wrap_frame: u64,
    pub slots: usize,
    pub sizes: Vec<Size>,
    pub input_sets: usize,
    pub streams_planned: usize,
}

/// A Vulkan loader variable as the bench saw it.
#[derive(Debug, Clone, Serialize)]
pub struct EnvVar {
    pub name: &'static str,
    pub value: Option<String>,
}

/// The variables that choose the Vulkan drivers.
const VULKAN_ENV: [&str; 2] = ["VK_ICD_FILENAMES", "VK_DRIVER_FILES"];

/// The seed of the first input set's content; set `n` uses this plus `n`.
const FIRST_SEED: u64 = 600;

/// The bench's bracket measures, summed over its streams: recorded, not
/// judged.
#[derive(Debug, Clone, Serialize)]
pub struct BracketSummary {
    pub streams_measured: usize,
    pub streams_with_frames_outside: usize,
    pub streams_with_frames_outside_allowance: usize,
    pub frames_checked: u64,
    pub frames_outside: u64,
    pub frames_outside_allowance: u64,
    /// The farthest a frame lay outside its bracket, in µs, its stream and
    /// its allowance.
    pub worst_excursion_us: Option<f64>,
    pub worst_stream: Option<String>,
    pub worst_allowance_us: Option<f64>,
    pub allowance_us_min: Option<f64>,
    pub allowance_us_max: Option<f64>,
}

/// Sums the bracket measures of `streams`.
pub fn bracket_summary(streams: &[StreamReport]) -> BracketSummary {
    let measures: Vec<(&str, &BracketMeasure)> = streams
        .iter()
        .filter_map(|stream| Some((stream.name.as_str(), &stream.checks.as_ref()?.bracket)))
        .collect();
    let worst = measures
        .iter()
        .filter(|(_, measure)| measure.worst_frame.is_some())
        .filter_map(|(name, measure)| Some((*name, measure.worst_excursion_us?, *measure)))
        .max_by(|a, b| a.1.total_cmp(&b.1));
    let fold = |pick: fn(&BracketMeasure) -> Option<f64>, max: bool| {
        measures
            .iter()
            .filter_map(|(_, measure)| pick(measure))
            .reduce(|a, b| if (b > a) == max { b } else { a })
    };
    BracketSummary {
        streams_measured: measures.len(),
        streams_with_frames_outside: measures
            .iter()
            .filter(|(_, measure)| measure.frames_outside > 0)
            .count(),
        streams_with_frames_outside_allowance: measures
            .iter()
            .filter(|(_, measure)| measure.frames_outside_allowance > 0)
            .count(),
        frames_checked: measures
            .iter()
            .map(|(_, measure)| measure.frames_checked)
            .sum(),
        frames_outside: measures
            .iter()
            .map(|(_, measure)| measure.frames_outside)
            .sum(),
        frames_outside_allowance: measures
            .iter()
            .map(|(_, measure)| measure.frames_outside_allowance)
            .sum(),
        worst_excursion_us: (!measures.is_empty())
            .then_some(worst.map_or(0.0, |(_, excursion, _)| excursion)),
        worst_stream: worst.map(|(name, _, _)| name.to_owned()),
        worst_allowance_us: worst.and_then(|(_, _, measure)| measure.worst_allowance_us),
        allowance_us_min: fold(|measure| measure.allowance_us_min, false),
        allowance_us_max: fold(|measure| measure.allowance_us_max, true),
    }
}

/// One kind of calibration set (idle points or their in-flight twins) over
/// the bench, in µs.
#[derive(Debug, Clone, Serialize)]
pub struct SetStatistics {
    pub sets: usize,
    /// The kept sample's maxDeviation.
    pub kept_max_deviation_us: Option<Percentiles>,
    /// Every sample's maxDeviation.
    pub sample_max_deviation_us: Option<Percentiles>,
    /// Within one set: the largest maxDeviation minus the smallest.
    pub max_deviation_spread_us: Option<Percentiles>,
    /// Within one set: how far apart the samples place the counter.
    pub offset_spread_us: Option<Percentiles>,
    /// Each in-flight probe's frame, mapped through this kind's kept sample
    /// (the probe's own, or its idle point's): the frames compared, those
    /// outside their CPU bracket, and the farthest outside, in µs.
    pub probe_frames: usize,
    pub probe_frames_outside: usize,
    pub probe_frame_worst_excursion_us: Option<f64>,
}

impl SetStatistics {
    fn of<'a>(sets: impl Iterator<Item = &'a CalibrationSet>, margins: &[Margins]) -> Self {
        let sets: Vec<&CalibrationSet> = sets.collect();
        let us = |ns: f64| ns / 1e3;
        let excursions: Vec<i64> = margins.iter().map(Margins::excursion_ns).collect();
        Self {
            sets: sets.len(),
            kept_max_deviation_us: Percentiles::of(
                sets.iter()
                    .map(|set| us(set.kept().max_deviation_ns as f64))
                    .collect(),
            ),
            sample_max_deviation_us: Percentiles::of(
                sets.iter()
                    .flat_map(|set| &set.samples)
                    .map(|sample| us(sample.max_deviation_ns as f64))
                    .collect(),
            ),
            max_deviation_spread_us: Percentiles::of(
                sets.iter()
                    .map(|set| us(set.max_deviation_spread_ns as f64))
                    .collect(),
            ),
            offset_spread_us: Percentiles::of(
                sets.iter()
                    .map(|set| us(set.offset_spread_ns as f64))
                    .collect(),
            ),
            probe_frames: margins.len(),
            probe_frames_outside: excursions.iter().filter(|&&ns| ns > 0).count(),
            probe_frame_worst_excursion_us: excursions.iter().max().map(|&ns| us(ns as f64)),
        }
    }
}

/// The calibration points of the bench against their in-flight twins:
/// recorded, not judged.
#[derive(Debug, Clone, Serialize)]
pub struct CalibrationSummary {
    pub samples_per_point: usize,
    /// The scheduled points, taken between frames with the queue idle: the
    /// anchors frames are placed through.
    pub idle: SetStatistics,
    /// Their in-flight twins, never used to place a frame.
    pub in_flight: SetStatistics,
    /// |in-flight kept − idle kept| offset of each pair, in µs.
    pub pair_disagreement_us: Option<Percentiles>,
    /// |drift| between consecutive points of the back-to-back streams, in
    /// µs (42 to 503 ms apart in the first run): how far two calibrations of
    /// the same counter disagree.
    pub consecutive_back_to_back_us: Option<Percentiles>,
    /// The drift between consecutive points of the paced streams, in ppm
    /// (seconds apart).
    pub paced_drift_ppm: Option<Percentiles>,
    /// The idle points have both a lower median kept maxDeviation and a
    /// lower median offset spread than their in-flight twins; `None`
    /// without both kinds.
    pub idle_tighter: Option<bool>,
    /// Through the idle points, no more probe frames lie outside their CPU
    /// bracket than through the in-flight sets.
    pub idle_as_accurate: Option<bool>,
}

/// The calibration summary of `streams`.
pub fn calibration_summary(streams: &[StreamReport]) -> CalibrationSummary {
    let probes = || streams.iter().flat_map(|stream| &stream.probes);
    let paired: Vec<&InFlightProbe> = probes()
        .filter(|probe| probe.margins_in_flight.is_some() && probe.margins_idle.is_some())
        .collect();
    let idle = SetStatistics::of(
        streams
            .iter()
            .flat_map(|stream| &stream.calibrations)
            .map(|anchor| &anchor.sampling),
        &paired
            .iter()
            .filter_map(|probe| probe.margins_idle)
            .collect::<Vec<_>>(),
    );
    let in_flight = SetStatistics::of(
        probes().map(|probe| &probe.set),
        &paired
            .iter()
            .filter_map(|probe| probe.margins_in_flight)
            .collect::<Vec<_>>(),
    );
    let consecutive = |cadence: fn(&Cadence) -> bool| {
        streams
            .iter()
            .filter(move |stream| cadence(&stream.spec.cadence))
            .flat_map(|stream| &stream.calibrations)
    };
    let p50 = |percentiles: &Option<Percentiles>| percentiles.as_ref().map(|p| p.p50);
    let idle_tighter = match (
        p50(&idle.kept_max_deviation_us),
        p50(&in_flight.kept_max_deviation_us),
        p50(&idle.offset_spread_us),
        p50(&in_flight.offset_spread_us),
    ) {
        (Some(idle_dev), Some(flight_dev), Some(idle_spread), Some(flight_spread)) => {
            Some(idle_dev < flight_dev && idle_spread < flight_spread)
        }
        _ => None,
    };
    let idle_as_accurate =
        (!paired.is_empty()).then_some(idle.probe_frames_outside <= in_flight.probe_frames_outside);
    CalibrationSummary {
        samples_per_point: CALIBRATION_SAMPLES,
        pair_disagreement_us: Percentiles::of(
            probes()
                .filter_map(|probe| probe.offset_from_idle_ns)
                .map(|ns| ns.unsigned_abs() as f64 / 1e3)
                .collect(),
        ),
        consecutive_back_to_back_us: Percentiles::of(
            consecutive(|cadence| *cadence == Cadence::BackToBack)
                .filter_map(|anchor| anchor.drift_ns)
                .map(|ns| ns.unsigned_abs() as f64 / 1e3)
                .collect(),
        ),
        paced_drift_ppm: Percentiles::of(
            consecutive(|cadence| matches!(cadence, Cadence::Paced { .. }))
                .filter_map(|anchor| anchor.drift_ppm)
                .collect(),
        ),
        idle,
        in_flight,
        idle_tighter,
        idle_as_accurate,
    }
}

/// The whole bench.
#[derive(Debug, Clone, Serialize)]
pub struct S6Report {
    /// S6's verdict: its four conditions held in every planned stream. P5
    /// and P16 are not among them, nor is anything recorded below.
    pub pass: bool,
    pub gates: Vec<Gate>,
    /// Recorded, not judged.
    pub bracket: BracketSummary,
    pub calibration: CalibrationSummary,
    /// Whether the subgroup comparison is complete: recorded, not judged.
    pub subgroup_check: Gate,
    pub thresholds: Vec<ThresholdRow>,
    pub subgroups: SubgroupReport,
    pub plan: PlanFacts,
    pub device: DeviceFacts,
    pub vulkan_env: Vec<EnvVar>,
    pub pinned_cpu: usize,
    /// The GT's actual frequency was read after every frame.
    pub frequency_per_frame: bool,
    pub timing_note: &'static str,
    pub context_before: RunContext,
    pub context_after: RunContext,
    pub cpu_before: CpuFrequency,
    pub cpu_after: CpuFrequency,
    pub power_before: Vec<RenderNodePower>,
    pub power_after: Vec<RenderNodePower>,
    pub streams: Vec<StreamReport>,
    /// Every device allocation and frame copy of the process.
    pub ledger: LedgerSnapshot,
}

/// Runs the bench (see the module documentation).
pub fn run_s6(config: &S6Config) -> Result<S6Report> {
    config.check()?;
    let context_before = run_context(&config.drm_class_dir, config.render_minor);
    let power_before = render_node_power(&config.drm_class_dir)
        .with_context(|| format!("reading {}", config.drm_class_dir.display()))?;
    let udmabuf = UdmabufDevice::open(&config.udmabuf_device)
        .with_context(|| format!("opening {}", config.udmabuf_device.display()))?;
    let instance = VulkanInstance::new()?;
    let device = ComputeDevice::open(&instance, config.render_minor)?;
    pin_current_thread(config.cpu).context("pinning the bench")?;
    let cpu_before = cpu_frequency(&config.cpu_sys_dir, config.cpu);
    let facts = device.facts().clone();
    let mut accepted = Vec::new();
    let mut refused = Vec::new();
    for size in SUBGROUP_SIZES {
        match device.subgroup_size(size) {
            Ok(_) => accepted.push(size),
            Err(error) => refused.push(RefusedSize {
                size,
                reason: error.to_string(),
            }),
        }
    }
    let sets = plan(&accepted, config.rounds);
    let streams_planned = sets.iter().map(Vec::len).sum();
    let resources = Ledger::open(&device, &config.drm_class_dir);
    let mut bench = Bench {
        device: &device,
        udmabuf: &udmabuf,
        ledger: &resources,
        config,
        stamp: 0,
    };
    let mut streams = Vec::with_capacity(streams_planned);
    for (seed, set) in (FIRST_SEED..).zip(&sets) {
        streams.extend(bench.run_set(set, seed));
    }
    let ledger = device.ledger();
    let mut default_compiled_sizes: Vec<u32> = streams
        .iter()
        .filter(|stream| stream.spec.subgroup == SubgroupChoice::Default)
        .filter_map(|stream| stream.pass_facts.as_ref()?.compiled_subgroup_size)
        .collect();
    default_compiled_sizes.sort_unstable();
    default_compiled_sizes.dedup();
    let subgroups = SubgroupReport {
        facts: facts.subgroups,
        requested: SUBGROUP_SIZES.to_vec(),
        comparisons: compare_subgroups(&streams, &accepted),
        accepted,
        refused,
        rounds: config.rounds,
        margin: SUBGROUP_MARGIN,
        default_compiled_sizes,
    };
    let gates = bench_gates(&streams, streams_planned);
    Ok(S6Report {
        pass: !gates.is_empty() && gates.iter().all(|gate| gate.pass),
        gates,
        bracket: bracket_summary(&streams),
        calibration: calibration_summary(&streams),
        subgroup_check: subgroup_check(&subgroups),
        thresholds: threshold_rows(&streams),
        subgroups,
        plan: PlanFacts {
            warm_up_frames: WARM_UP_FRAMES,
            recorded_frames: RECORDED_FRAMES,
            calibration_interval_frames: CALIBRATION_INTERVAL_FRAMES,
            calibrations_before_frames: StreamPlan::standard(Cadence::BackToBack)
                .calibration_frames(),
            sensor_period_ns: SENSOR_PERIOD_NS,
            replay_wrap_frame: REPLAY_WRAP_FRAME,
            slots: SLOTS,
            sizes: SIZES.to_vec(),
            input_sets: sets.len(),
            streams_planned,
        },
        device: facts,
        vulkan_env: VULKAN_ENV
            .iter()
            .map(|&name| EnvVar {
                name,
                value: std::env::var(name).ok(),
            })
            .collect(),
        pinned_cpu: config.cpu,
        frequency_per_frame: resources.act_mhz().is_some(),
        timing_note: TIMING_NOTE,
        context_before,
        context_after: run_context(&config.drm_class_dir, config.render_minor),
        cpu_before,
        cpu_after: cpu_frequency(&config.cpu_sys_dir, config.cpu),
        power_before,
        power_after: render_node_power(&config.drm_class_dir)
            .with_context(|| format!("reading {}", config.drm_class_dir.display()))?,
        streams,
        ledger,
    })
}

/// S6's verdict: each of its four conditions ([`CONDITIONS`]) held in every
/// planned stream; "records" also needs every planned stream to have run
/// without an error.
pub fn bench_gates(streams: &[StreamReport], planned: usize) -> Vec<Gate> {
    let failed_names = |failing: &[&StreamReport]| -> String {
        let names: Vec<&str> = failing
            .iter()
            .take(4)
            .map(|stream| stream.name.as_str())
            .collect();
        if failing.is_empty() {
            String::new()
        } else {
            format!(
                "; failing: {}{}",
                names.join(", "),
                if failing.len() > names.len() {
                    ", ..."
                } else {
                    ""
                }
            )
        }
    };
    let errored: Vec<&StreamReport> = streams
        .iter()
        .filter(|stream| stream.error.is_some())
        .collect();
    let all_ran = planned > 0 && streams.len() == planned;
    CONDITIONS
        .iter()
        .map(|&name| {
            let failing: Vec<&StreamReport> = streams
                .iter()
                .filter(|stream| {
                    !stream
                        .gates
                        .iter()
                        .any(|gate| gate.name == name && gate.pass)
                })
                .collect();
            let held = format!(
                "held in {}/{} streams{}",
                streams.len() - failing.len(),
                streams.len(),
                failed_names(&failing)
            );
            let (pass, detail) = if name == RECORDS {
                (
                    all_ran && errored.is_empty() && failing.is_empty(),
                    format!(
                        "{}/{planned} planned streams ran, {} with an error{}; {held}",
                        streams.len(),
                        errored.len(),
                        failed_names(&errored)
                    ),
                )
            } else {
                (all_ran && failing.is_empty(), held)
            };
            Gate {
                name: name.to_owned(),
                pass,
                detail,
            }
        })
        .collect()
}

/// Every comparison is complete: each accepted size and the default ran in
/// every round and passed, each fixed size compiled at the size requested
/// (where the driver tells), and a winner was named. Recorded beside the
/// verdict, not part of it.
pub fn subgroup_check(subgroups: &SubgroupReport) -> Gate {
    let name = "subgroup sizes compared".to_owned();
    if !subgroups.facts.size_control {
        return Gate {
            name,
            pass: true,
            detail: "the device offers no subgroup size control: nothing to compare".into(),
        };
    }
    let expected = LARGE_SIZES.len() * PACKINGS.len();
    let mut problems = Vec::new();
    if subgroups.accepted.is_empty() {
        problems.push("no size accepted".to_owned());
    }
    if subgroups.comparisons.len() != expected {
        problems.push(format!(
            "{}/{expected} comparisons",
            subgroups.comparisons.len()
        ));
    }
    let rounds = usize::try_from(subgroups.rounds).unwrap_or(usize::MAX);
    for comparison in &subgroups.comparisons {
        let label = format!("{} {}", comparison.size, packing_name(comparison.packing));
        if comparison.arms.len() != subgroups.accepted.len() + 1 {
            problems.push(format!("{label}: {} arms", comparison.arms.len()));
        }
        for arm in &comparison.arms {
            if arm.streams != rounds || arm.streams_passed != arm.streams {
                problems.push(format!(
                    "{label} {}: {}/{} streams passed, {rounds} planned",
                    arm.choice.label(),
                    arm.streams_passed,
                    arm.streams
                ));
            }
            if let SubgroupChoice::Fixed(size) = arm.choice {
                if arm
                    .compiled_sizes
                    .iter()
                    .any(|compiled| compiled.is_some_and(|compiled| compiled != size))
                {
                    problems.push(format!(
                        "{label} {size}: compiled at {:?}",
                        arm.compiled_sizes
                    ));
                }
            }
        }
        if comparison.verdict.winner.is_none() {
            problems.push(format!("{label}: no winner"));
        }
    }
    let winners: Vec<String> = subgroups
        .comparisons
        .iter()
        .map(|comparison| {
            format!(
                "{} {}: {}",
                comparison.size,
                packing_name(comparison.packing),
                comparison
                    .verdict
                    .winner
                    .map_or("-".to_owned(), SubgroupChoice::label)
            )
        })
        .collect();
    Gate {
        name,
        pass: problems.is_empty(),
        detail: if problems.is_empty() {
            format!(
                "sizes {:?} against the default over {} rounds; winners {}",
                subgroups.accepted,
                subgroups.rounds,
                winners.join(", ")
            )
        } else {
            problems.join("; ")
        },
    }
}

/// The frames file beside report `out`: `<stem>-frames.tsv`.
pub fn frames_path(out: &Path) -> Result<PathBuf> {
    let stem = out
        .file_stem()
        .and_then(|stem| stem.to_str())
        .with_context(|| format!("{} has no file name", out.display()))?;
    Ok(out.with_file_name(format!("{stem}-frames.tsv")))
}

/// Every frame of every stream as tab-separated rows under a header line.
pub fn frames_tsv(streams: &[StreamReport]) -> String {
    let mut text = String::from(FRAME_COLUMNS);
    text.push('\n');
    for stream in streams {
        for frame in &stream.frames {
            text.push_str(&frame_row(&stream.name, frame, stream.period_ns));
            text.push('\n');
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sizes_have_valid_strides() {
        for size in SIZES {
            for packing in PACKINGS {
                let stride = size.stride(packing);
                let layout = FrameLayout::new(size.width, size.height, stride, packing).unwrap();
                assert_eq!(layout.stride(), stride);
                assert!(u64::from(stride) >= packing.line_bytes(size.width));
            }
            assert_eq!(
                u64::from(size.packed_stride),
                Packing::Csi2Raw10.line_bytes(size.width),
                "packed lines are tight"
            );
        }
        assert_eq!(SIZES[3].unpacked_stride, 7744, "S1's full-size stride");
        assert_eq!(SIZES[LARGE_SIZES[0]].name, "1920x1080");
        assert_eq!(SIZES[LARGE_SIZES[1]].name, "3856x2176");
    }

    #[test]
    fn the_plan_covers_every_configuration_once() {
        let sets = plan(&SUBGROUP_SIZES, 2);
        assert_eq!(sets.len(), 4 * 2 + 2 * 2, "host-pointer sets, then udmabuf");
        let streams: Vec<StreamSpec> = sets.iter().flatten().copied().collect();
        let matrix = streams
            .iter()
            .filter(|spec| spec.purpose == Purpose::Matrix)
            .count();
        assert_eq!(matrix, 12 * 2, "both cadences per set");
        assert_eq!(streams.len(), matrix + 2 * 2 * 2 * 4, "four arms per round");
        let mut names: Vec<String> = streams.iter().map(StreamSpec::name).collect();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), streams.len(), "names are unique");
        for set in &sets {
            let first = set[0];
            assert!(set.iter().all(|spec| spec.lane == first.lane
                && spec.size.name == first.size.name
                && spec.packing == first.packing));
            assert!(set
                .iter()
                .any(|spec| matches!(spec.cadence, Cadence::Paced { period_ns } if period_ns == SENSOR_PERIOD_NS)));
        }
        let udmabuf: Vec<&StreamSpec> = streams
            .iter()
            .filter(|spec| spec.lane == InputLane::Udmabuf)
            .collect();
        assert_eq!(udmabuf.len(), 2 * 2 * 2);
        assert!(udmabuf.iter().all(|spec| spec.purpose == Purpose::Matrix));
        let arms: Vec<SubgroupChoice> = sets[4]
            .iter()
            .filter(|spec| matches!(spec.purpose, Purpose::SubgroupArm { .. }))
            .map(|spec| spec.subgroup)
            .collect();
        use SubgroupChoice::{Default, Fixed};
        assert_eq!(
            arms,
            [
                Default,
                Fixed(8),
                Fixed(16),
                Fixed(32),
                Fixed(32),
                Fixed(16),
                Fixed(8),
                Default
            ],
            "round 1 runs in reverse"
        );
        assert_eq!(
            plan(&[], 2).iter().map(Vec::len).sum::<usize>(),
            matrix,
            "no arms without size control"
        );
    }

    #[test]
    fn the_winner_needs_the_margin() {
        let verdict = pick_winner(
            Some(100.0),
            &[(8, Some(97.0)), (16, Some(90.0)), (32, None)],
        );
        assert_eq!(verdict.fastest_fixed, Some(16));
        assert!((verdict.gain_over_default.unwrap() - 0.10).abs() < 1e-12);
        assert_eq!(verdict.winner, Some(SubgroupChoice::Fixed(16)));
        let close = pick_winner(Some(100.0), &[(8, Some(96.0))]);
        assert_eq!(close.winner, Some(SubgroupChoice::Default), "4% is noise");
        let slower = pick_winner(Some(100.0), &[(32, Some(120.0))]);
        assert_eq!(slower.winner, Some(SubgroupChoice::Default));
        assert!(slower.gain_over_default.unwrap() < 0.0);
        assert_eq!(pick_winner(None, &[(8, Some(1.0))]).winner, None);
        assert_eq!(pick_winner(Some(1.0), &[]).winner, None);
    }

    fn failed(spec: StreamSpec) -> StreamReport {
        let context = RunContext {
            gpu_frequency_mhz: Default::default(),
            loadavg: None,
        };
        StreamReport::failed(spec, "not run".into(), context)
    }

    #[test]
    fn thresholds_are_never_evaluated_and_each_reads_streams() {
        let streams: Vec<StreamReport> = plan(&SUBGROUP_SIZES, 2)
            .into_iter()
            .flatten()
            .map(failed)
            .collect();
        let rows = threshold_rows(&streams);
        assert_eq!(rows.len(), ROWS.len());
        for row in &rows {
            assert_eq!(row.status, NOT_EVALUATED);
            assert!(!row.stand_in.is_empty(), "{} reads no stream", row.measure);
            assert!(row.stand_in.iter().all(|value| value.value_us.is_none()));
            assert_eq!(row.stand_in_worst_us, None);
        }
        assert_eq!(
            rows[0].stand_in.len(),
            4,
            "full size: two packings, two cadences"
        );
        assert_eq!(rows[3].stand_in.len(), 2, "packed 640x480: two cadences");
        assert_eq!(rows[6].stand_in.len(), 24, "every matrix stream");
    }

    #[test]
    fn failed_streams_fail_the_bench() {
        let specs: Vec<StreamSpec> = plan(&SUBGROUP_SIZES, 2).into_iter().flatten().collect();
        let streams: Vec<StreamReport> = specs.iter().copied().map(failed).collect();
        let subgroups = SubgroupReport {
            facts: SubgroupFacts {
                reported_size: 32,
                min_size: 8,
                max_size: 32,
                max_compute_workgroup_subgroups: 64,
                size_control: true,
                full_subgroups: true,
                executable_properties: true,
                arithmetic: true,
                shuffle: true,
            },
            requested: SUBGROUP_SIZES.to_vec(),
            accepted: SUBGROUP_SIZES.to_vec(),
            refused: Vec::new(),
            rounds: 2,
            margin: SUBGROUP_MARGIN,
            default_compiled_sizes: Vec::new(),
            comparisons: compare_subgroups(&streams, &SUBGROUP_SIZES),
        };
        assert_eq!(subgroups.comparisons.len(), 4);
        let gates = bench_gates(&streams, specs.len());
        let names: Vec<&str> = gates.iter().map(|gate| gate.name.as_str()).collect();
        assert_eq!(names, CONDITIONS, "the four conditions, whatever ran");
        assert!(gates.iter().all(|gate| !gate.pass));
        assert!(!subgroup_check(&subgroups).pass);
        let none = bench_gates(&[], 0);
        assert!(
            none.iter().all(|gate| !gate.pass),
            "an empty bench never passes"
        );
        assert!(S6Config {
            render_minor: crate::DEFAULT_RENDER_MINOR,
            udmabuf_device: PathBuf::new(),
            drm_class_dir: PathBuf::new(),
            cpu_sys_dir: PathBuf::new(),
            cpu: 2,
            rounds: 1,
        }
        .check()
        .is_err());
    }

    fn subgroup_report(streams: &[StreamReport]) -> SubgroupReport {
        SubgroupReport {
            facts: SubgroupFacts {
                reported_size: 32,
                min_size: 8,
                max_size: 32,
                max_compute_workgroup_subgroups: 64,
                size_control: true,
                full_subgroups: true,
                executable_properties: true,
                arithmetic: true,
                shuffle: true,
            },
            requested: SUBGROUP_SIZES.to_vec(),
            accepted: SUBGROUP_SIZES.to_vec(),
            refused: Vec::new(),
            rounds: 2,
            margin: SUBGROUP_MARGIN,
            default_compiled_sizes: Vec::new(),
            comparisons: compare_subgroups(streams, &SUBGROUP_SIZES),
        }
    }

    /// `spec` run as the simulated stream of the harness's tests.
    fn simulated(spec: StreamSpec) -> StreamReport {
        let run = crate::timing::tests::simulated(StreamPlan::standard(spec.cadence), 1 << 30);
        let checks = check_stream(&run);
        let context = RunContext {
            gpu_frequency_mhz: Default::default(),
            loadavg: None,
        };
        StreamReport {
            name: spec.name(),
            spec,
            stride: spec.size.stride(spec.packing),
            pass: run.error.is_none() && checks.pass(),
            error: run.error.clone(),
            gates: checks.gates(),
            pass_facts: None,
            timings: Some(StreamTimings::of(&run)),
            checks: Some(checks),
            calibrations: run.anchors,
            probes: run.probes,
            context_before: context.clone(),
            context_after: context,
            frames: run.frames,
            period_ns: run.period_ns,
        }
    }

    fn rejudge(stream: &mut StreamReport, run_frames: impl FnOnce(&mut Vec<FrameRecord>)) {
        run_frames(&mut stream.frames);
        let run = crate::timing::StreamRun {
            plan: StreamPlan::standard(stream.spec.cadence),
            valid_bits: 36,
            period_ns: stream.period_ns,
            frames: stream.frames.clone(),
            anchors: stream.calibrations.clone(),
            probes: stream.probes.clone(),
            error: stream.error.clone(),
            ledger: Default::default(),
            clock: None,
        };
        let checks = check_stream(&run);
        stream.pass = checks.pass();
        stream.gates = checks.gates();
        stream.checks = Some(checks);
    }

    #[test]
    fn the_verdict_is_the_four_conditions_and_the_bracket_is_recorded() {
        let specs: Vec<StreamSpec> = plan(&SUBGROUP_SIZES, 2).into_iter().flatten().collect();
        let mut streams: Vec<StreamReport> = specs.iter().copied().map(simulated).collect();
        // One frame's GPU begin 970 µs before its ready time.
        rejudge(&mut streams[3], |frames| {
            frames[100].ready_ns += 1_000_000;
        });
        assert!(streams.iter().all(|stream| stream.pass));
        let gates = bench_gates(&streams, specs.len());
        assert!(gates.iter().all(|gate| gate.pass), "{gates:?}");
        assert!(subgroup_check(&subgroup_report(&streams)).pass);
        let bracket = bracket_summary(&streams);
        assert_eq!(bracket.streams_measured, specs.len());
        assert_eq!(bracket.streams_with_frames_outside, 1);
        assert_eq!(bracket.streams_with_frames_outside_allowance, 1);
        assert_eq!(bracket.frames_outside, 1);
        assert_eq!(bracket.frames_checked, 350 * specs.len() as u64);
        assert_eq!(
            bracket.worst_stream.as_deref(),
            Some(streams[3].name.as_str())
        );
        let worst = bracket.worst_excursion_us.unwrap();
        assert!((worst - 970.0).abs() <= 0.1, "{worst}");
        assert!(bracket.worst_allowance_us.unwrap() > 2.0);
        assert!(bracket.allowance_us_min <= bracket.allowance_us_max);
        // A missing record still fails the verdict.
        rejudge(&mut streams[5], |frames| {
            frames.truncate(349);
        });
        let gates = bench_gates(&streams, specs.len());
        let failed: Vec<&str> = gates
            .iter()
            .filter(|gate| !gate.pass)
            .map(|gate| gate.name.as_str())
            .collect();
        assert_eq!(failed, [RECORDS]);
        assert!(
            !bench_gates(&streams[1..], specs.len())[0].pass,
            "a stream short"
        );
    }

    #[test]
    fn the_calibration_summary_compares_idle_and_in_flight_sets() {
        let specs: Vec<StreamSpec> = plan(&SUBGROUP_SIZES, 2).into_iter().flatten().collect();
        let mut streams: Vec<StreamReport> = specs.iter().copied().map(simulated).collect();
        let summary = calibration_summary(&streams);
        let points = 3 * specs.len();
        assert_eq!(summary.samples_per_point, CALIBRATION_SAMPLES);
        assert_eq!(summary.idle.sets, points);
        assert_eq!(summary.in_flight.sets, points);
        assert_eq!(summary.idle.probe_frames, points);
        assert_eq!(
            summary
                .idle
                .sample_max_deviation_us
                .as_ref()
                .unwrap()
                .samples,
            points * 5
        );
        assert!((summary.idle.kept_max_deviation_us.as_ref().unwrap().p50 - 0.5).abs() < 1e-9);
        assert_eq!(summary.idle_tighter, Some(false), "equal is not tighter");
        assert_eq!(summary.idle_as_accurate, Some(true));
        assert!(summary.pair_disagreement_us.unwrap().max <= 0.11);
        // 2 back-to-back drifts per stream, under a tick each.
        let back_to_back = summary.consecutive_back_to_back_us.unwrap();
        assert_eq!(
            back_to_back.samples,
            2 * specs
                .iter()
                .filter(|spec| spec.cadence == Cadence::BackToBack)
                .count()
        );
        assert!(back_to_back.max <= 0.06);
        assert!(summary.paced_drift_ppm.is_some());
        // An in-flight set that puts its frame 30 µs outside.
        streams[0].probes[1].margins_in_flight = Some(Margins {
            begin_ns: 80_000,
            end_ns: -30_000,
        });
        let summary = calibration_summary(&streams);
        assert_eq!(summary.in_flight.probe_frames_outside, 1);
        assert_eq!(summary.in_flight.probe_frame_worst_excursion_us, Some(30.0));
        assert_eq!(summary.idle.probe_frames_outside, 0);
        assert_eq!(summary.idle_as_accurate, Some(true));
        streams[0].probes[1].margins_idle = Some(Margins {
            begin_ns: 80_000,
            end_ns: -40_000,
        });
        streams[0].probes[2].margins_idle = Some(Margins {
            begin_ns: -1,
            end_ns: 5,
        });
        let summary = calibration_summary(&streams);
        assert_eq!(summary.idle.probe_frames_outside, 2);
        assert_eq!(summary.idle_as_accurate, Some(false));
    }

    #[test]
    fn the_frames_file_sits_beside_the_report() {
        assert_eq!(
            frames_path(Path::new("bench/s6/s6-report.json")).unwrap(),
            PathBuf::from("bench/s6/s6-report-frames.tsv")
        );
        assert!(frames_path(Path::new("/")).is_err());
        let text = frames_tsv(&[]);
        assert_eq!(text.lines().count(), 1, "the header alone");
        assert_eq!(
            text.trim_end().split('\t').count(),
            FRAME_COLUMNS.split('\t').count()
        );
    }
}
