//! The GPU lane of the `isp-quality` bench: every rig's streams also run
//! through the ISP pass (S1-S8) on the render node, and the indicators
//! read the GPU's output.
//!
//! The CPU reference still runs every frame: its output is P1's reference,
//! its sensor plane is what P4's truth table and the packing parity read
//! (the ISP pass keeps its sensor plane in device memory and never reads
//! it back; the `isp-sensor` bench proved that plane bit-exact), and its
//! S5 planes are what P2 and the noise fit measure (S5 is internal to the
//! ISP pass; its effect on the output is under P1). Everything a rig hands to the
//! sections after a frame is the GPU's otherwise: the output buffers (P3,
//! P7, P9, P11, P12, P13) and the primary stream's statistics slot
//! (P10).
//!
//! Each GPU frame is judged against the CPU's as `isp-output` judges it:
//! the output within P1's tolerance, the statistics slot equal word for
//! word except S8's ClippedOutputs counter (within P1's share of far
//! pixels), the defect list in agreement, and the same S6 outcome. The
//! lane keeps one record per frame, under the section that ran it; the
//! bench turns them into P1's checks.
//!
//! With the seeded option (`--p1-seed-state`), each temporal stream's GPU
//! frame starts from the CPU's state as it was before the frame (the
//! state, its ages and its clock copied into the ISP pass): P1 then
//! judges one frame's arithmetic, not the stream's history, where one
//! cell whose age once differed would carry its difference into every
//! later frame. The default check runs the GPU's own state throughout.
//!
//! Every frame goes through ring slot 0 of a host-pointer ring (coherent,
//! so the CPU's write needs no write-back), at one tile row per band and
//! in parts of eight bands, so no dispatch and no submission runs long.
//! The primary stream (the rig's first) computes the statistics; the
//! others get its corrupt flag before they run, as the design's secondary
//! streams do.

use std::cell::RefCell;
use std::fmt;

use anyhow::{bail, Result};
use hyprnux_camera_stack_gpu::{ComputeDevice, ImportedBuffer};
use hyprnux_camera_stack_isp::cpu::{OutputFrame, SensorFrame, TemporalOutcome, TemporalState};
use hyprnux_camera_stack_isp::stats::{slot_flag, word as slot_word};
use hyprnux_camera_stack_isp::{
    Counter, DefectMap, Finish, FrameParams, GainGrid, IspPass, IspStream, OutputComparison, Plan,
    RawLayout, SensorConfig, SensorTables, SlotComparison, StreamTables,
};
use serde::Serialize;

use crate::isp_output::{outcome_name, submit_in_parts, DefectCounts};
use crate::isp_sensor::Ring;

use super::rig::Bench;

/// The ring slot every GPU frame of the quality bench uses.
const SLOT: usize = 0;

/// One GPU frame against the CPU's.
#[derive(Debug, Clone, Serialize)]
pub struct P1Frame {
    pub section: String,
    pub stream: String,
    pub frame: u32,
    pub pass: bool,
    pub output: OutputComparison,
    /// The primary stream's slot, ClippedOutputs zeroed on both sides.
    pub stats: Option<SlotComparison>,
    /// ClippedOutputs, CPU and GPU (primary stream).
    pub clipped_outputs: Option<(u32, u32)>,
    pub defects: Option<DefectCounts>,
    pub cpu_outcome: &'static str,
    pub gpu_outcome: &'static str,
    pub reruns: u32,
    /// The GPU frame started from the CPU's temporal state.
    pub seeded: bool,
}

/// The device, the input ring and the frame records.
pub struct GpuLane<'g> {
    device: &'g ComputeDevice<'g>,
    input: &'g ImportedBuffer<'g>,
    ring: RefCell<Ring>,
    section: RefCell<String>,
    frames: RefCell<Vec<P1Frame>>,
    /// Temporal streams start each GPU frame from the CPU's state.
    seed_state: bool,
}

impl fmt::Debug for GpuLane<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuLane")
            .field("adapter", &self.device.facts().adapter.name)
            .field("section", &self.section.borrow())
            .field("frames", &self.frames.borrow().len())
            .finish()
    }
}

impl<'g> GpuLane<'g> {
    /// The lane on `device`, its frames written into `ring`'s slot 0,
    /// which `input` imports; `seed_state` starts each temporal stream's
    /// GPU frame from the CPU's state.
    pub(crate) fn new(
        device: &'g ComputeDevice<'g>,
        input: &'g ImportedBuffer<'g>,
        ring: Ring,
        seed_state: bool,
    ) -> GpuLane<'g> {
        GpuLane {
            device,
            input,
            ring: RefCell::new(ring),
            section: RefCell::new(String::new()),
            frames: RefCell::new(Vec::new()),
            seed_state,
        }
    }

    /// Files the frames that follow under `section`.
    pub fn begin(&self, section: &str) {
        *self.section.borrow_mut() = section.to_owned();
    }

    /// Every frame recorded so far, in order.
    pub fn frames(&self) -> Vec<P1Frame> {
        self.frames.borrow().clone()
    }

    pub fn device(&self) -> &'g ComputeDevice<'g> {
        self.device
    }
}

/// One stream's ISP pass and its CPU output buffer.
pub struct GpuStream<'b> {
    pass: IspPass<'b, 'b>,
    pub cpu_buffer: Vec<u8>,
    name: String,
    /// Each frame starts from the CPU's temporal state ([`GpuStream::seed`]).
    seeded: bool,
}

impl fmt::Debug for GpuStream<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuStream")
            .field("name", &self.name)
            .finish()
    }
}

/// What [`GpuStream::new`] needs about the rig.
pub struct StreamSetup<'a> {
    pub layout: &'a RawLayout,
    pub plan: &'a Plan,
    pub tables: &'a StreamTables,
    pub grid: &'a GainGrid,
    pub static_map: Option<&'a DefectMap>,
    pub primary: bool,
    pub name: String,
    pub output_bytes: usize,
}

impl<'b> GpuStream<'b> {
    /// The ISP pass of one stream: statistics on the primary stream
    /// only, one tile row per band, slot 0 bound to the lane's input with
    /// the rig's sensor tables.
    pub fn new(
        bench: &'b Bench<'b>,
        lane: &'b GpuLane<'b>,
        setup: &StreamSetup<'_>,
    ) -> Result<Self> {
        let seeded = lane.seed_state && setup.tables.config.temporal;
        let mut pass = IspPass::new(
            lane.device,
            &IspStream {
                layout: setup.layout,
                plan: setup.plan,
                tables: setup.tables,
                sensor: SensorConfig {
                    stats: setup.primary && bench.config.stats,
                    ..bench.config
                },
                static_map: setup.static_map,
                bands: 1,
                host_state: seeded,
            },
        )?;
        let rows = pass.tiles().1;
        pass.set_bands(rows)?;
        pass.bind_input(SLOT, lane.input)?;
        pass.write_tables(
            SLOT,
            &SensorTables {
                grid: setup.grid,
                thresholds: &bench.thresholds,
                bins: &bench.bins,
            },
        )?;
        Ok(GpuStream {
            pass,
            cpu_buffer: vec![0; setup.output_bytes],
            name: setup.name.clone(),
            seeded,
        })
    }

    /// On a seeded stream, copies `cpu` (the CPU lane's state before the
    /// frame) into the ISP pass; nothing otherwise.
    pub fn seed(&mut self, cpu: &TemporalState) -> Result<()> {
        if self.seeded {
            self.pass.seed_state(cpu)?;
        }
        Ok(())
    }

    /// Row bands per frame (the CPU slot's band count must match it).
    pub fn bands(&self) -> u32 {
        self.pass.bands().len() as u32
    }
}

/// Writes `bytes` into the lane's input slot.
pub fn load(lane: &GpuLane<'_>, bytes: &[u8]) -> Result<()> {
    lane.ring.borrow_mut().write(SLOT, bytes)
}

/// What one stream's GPU frame gave.
pub struct GpuFrame {
    pub outcome: TemporalOutcome,
    pub reruns: u32,
    /// The primary stream's statistics flagged the frame corrupt.
    pub corrupt: bool,
}

/// Runs the frame already in the input slot through `stream` into `out`.
/// `corrupt` is the primary's flag for a secondary stream, `None` for the
/// primary (which runs the frame as good and reruns it when its own
/// statistics say corrupt).
pub fn run_frame(
    bench: &Bench<'_>,
    stream: &mut GpuStream<'_>,
    grid: &GainGrid,
    params: &FrameParams,
    corrupt: Option<bool>,
    out: &mut [u8],
) -> Result<GpuFrame> {
    let pass = &mut stream.pass;
    pass.prepare(SLOT, grid, bench.noise_at(), params, corrupt)?;
    let mut reruns = 0u32;
    let mut flagged = corrupt.unwrap_or(false);
    let outcome = loop {
        submit_in_parts(pass, SLOT)?;
        if corrupt.is_none() {
            flagged = pass
                .read_stats(SLOT)?
                .is_some_and(|s| s.words()[slot_word::FLAGS] & slot_flag::CORRUPT != 0);
        }
        match pass.finish(SLOT, flagged)? {
            Finish::Rerun if reruns == 0 => reruns += 1,
            Finish::Rerun => bail!("{}: a second rerun", stream.name),
            Finish::Done(outcome) => break outcome,
        }
    };
    pass.read_output(SLOT, out)?;
    Ok(GpuFrame {
        outcome,
        reruns,
        corrupt: flagged,
    })
}

/// Judges the primary stream's frame: compares and records it, and puts
/// the GPU's statistics slot into `sensor` (the CPU's, its ClippedOutputs
/// filled from `cpu_output`, is the reference).
#[allow(clippy::too_many_arguments)]
pub fn judge_primary(
    lane: &GpuLane<'_>,
    stream: &GpuStream<'_>,
    output: OutputComparison,
    cpu_output: &OutputFrame,
    gpu: &GpuFrame,
    sensor: &mut SensorFrame,
    plan: &Plan,
    frame: u32,
) -> Result<()> {
    let gpu_stats = stream.pass.read_stats(SLOT)?;
    let gpu_defects = stream.pass.read_defects(SLOT)?;
    if let Some(stats) = sensor.stats.as_mut() {
        stats.counters_mut()[Counter::ClippedOutputs.index()] = cpu_output.clipped_outputs;
    }
    let (stats, clipped) = match (&sensor.stats, &gpu_stats) {
        (Some(cpu), Some(gpu)) => {
            let (mut cpu, mut gpu) = (cpu.clone(), gpu.clone());
            let i = Counter::ClippedOutputs.index();
            let clipped = (cpu.counters_mut()[i], gpu.counters_mut()[i]);
            cpu.counters_mut()[i] = 0;
            gpu.counters_mut()[i] = 0;
            (Some(cpu.compare(&gpu)), Some(clipped))
        }
        (None, None) => (None, None),
        _ => bail!("{}: one side has a statistics slot", stream.name),
    };
    let defects = DefectCounts::of(
        &sensor.defects,
        &gpu_defects,
        &sensor.plane,
        plan.window.rect,
    );
    let clipped_pass =
        clipped.is_none_or(|(cpu, gpu)| u64::from(cpu.abs_diff(gpu)) * 1000 <= output.pixels);
    let stats_pass = match &stats {
        Some(comparison) => matches!(comparison, SlotComparison::Equal { .. }),
        None => true,
    };
    let pass = output.passes()
        && stats_pass
        && clipped_pass
        && defects.pass()
        && gpu.outcome == cpu_output.outcome
        && gpu.corrupt == sensor.corrupt;
    record(
        lane,
        P1Frame {
            section: lane.section.borrow().clone(),
            stream: stream.name.clone(),
            frame,
            pass,
            output,
            stats,
            clipped_outputs: clipped,
            defects: Some(defects),
            cpu_outcome: outcome_name(cpu_output.outcome),
            gpu_outcome: outcome_name(gpu.outcome),
            reruns: gpu.reruns,
            seeded: stream.seeded,
        },
    );
    sensor.stats = gpu_stats;
    Ok(())
}

/// Judges a secondary stream's frame (its output and S6 outcome).
pub fn judge_secondary(
    lane: &GpuLane<'_>,
    stream: &GpuStream<'_>,
    output: OutputComparison,
    cpu_output: &OutputFrame,
    gpu: &GpuFrame,
    frame: u32,
) {
    let pass = output.passes() && gpu.outcome == cpu_output.outcome;
    record(
        lane,
        P1Frame {
            section: lane.section.borrow().clone(),
            stream: stream.name.clone(),
            frame,
            pass,
            output,
            stats: None,
            clipped_outputs: None,
            defects: None,
            cpu_outcome: outcome_name(cpu_output.outcome),
            gpu_outcome: outcome_name(gpu.outcome),
            reruns: gpu.reruns,
            seeded: stream.seeded,
        },
    );
}

fn record(lane: &GpuLane<'_>, frame: P1Frame) {
    if !frame.pass {
        eprintln!(
            "FAIL P1 {} {} f{}: far {}/{} max {} stats {:?} outcomes {}/{}",
            frame.section,
            frame.stream,
            frame.frame,
            frame.output.far,
            frame.output.pixels,
            frame.output.max_diff,
            frame.stats,
            frame.cpu_outcome,
            frame.gpu_outcome
        );
    }
    lane.frames.borrow_mut().push(frame);
}

/// P1's verdict over a set of frames: the frame count, the failures, the
/// largest difference and the worst far fraction. An empty set fails.
#[derive(Debug, Clone, Serialize)]
pub struct P1Summary {
    pub frames: usize,
    pub failing: usize,
    pub failing_frames: Vec<String>,
    pub max_diff: u32,
    pub worst_far_fraction: f64,
    pub pass: bool,
}

impl P1Summary {
    pub fn of<'a>(frames: impl Iterator<Item = &'a P1Frame>) -> P1Summary {
        let mut s = P1Summary {
            frames: 0,
            failing: 0,
            failing_frames: Vec::new(),
            max_diff: 0,
            worst_far_fraction: 0.0,
            pass: false,
        };
        for f in frames {
            s.frames += 1;
            if !f.pass {
                s.failing += 1;
                if s.failing_frames.len() < 16 {
                    s.failing_frames.push(format!("{} f{}", f.stream, f.frame));
                }
            }
            s.max_diff = s.max_diff.max(f.output.max_diff);
            s.worst_far_fraction = s
                .worst_far_fraction
                .max(f.output.far as f64 / f.output.pixels.max(1) as f64);
        }
        s.pass = s.frames > 0 && s.failing == 0;
        s
    }
}
