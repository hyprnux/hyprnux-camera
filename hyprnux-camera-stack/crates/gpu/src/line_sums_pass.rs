//! The line-sums dispatch over a ring of input buffers: imported ones (the
//! L0 lanes, [`LineSumsPass::new`]) or the L1 lane's frame copies
//! ([`LineSumsPass::over_copies`]).
//!
//! One command buffer per input slot is recorded once and resubmitted for
//! every frame of that slot:
//! 1. an imported input is acquired from VK_QUEUE_FAMILY_FOREIGN_EXT (the
//!    producer's writes become visible to the compute stage); an L1 input
//!    needs no barrier, since the CPU's writes to mapped memory made before a
//!    submission are visible to it (Vulkan's host write ordering guarantee,
//!    once flushed on a type that is not coherent);
//! 2. dispatch `kernels/line_sums.wgsl`, one workgroup per line;
//! 3. an imported input is released back to FOREIGN; the result buffer's
//!    shader writes are made visible to the host (COMPUTE_SHADER/SHADER_WRITE
//!    to HOST/HOST_READ).
//!
//! Completion and the in-flight token are the [`Submitter`]'s (see `compute`).
//!
//! The pipeline may request a subgroup size
//! ([`LineSumsPass::with_subgroup_size`]), for the S6 comparison of 8, 16 and
//! 32 against the compiler's own choice; the kernel does not depend on it.

use std::time::Duration;

use ash::vk;
use serde::Serialize;

use crate::compute::{
    acquire_from_foreign, check_limit, release_to_foreign, ComputePipeline, Submitter,
};
use crate::host_buffer::HostReadBuffer;
use crate::kernels::LINE_SUMS;
use crate::{
    CompletionPath, ComputeDevice, FrameCopyBuffer, FrameLayout, GpuError, GpuTicks,
    ImportedBuffer, InFlight, LineSums, SubgroupSize,
};

/// Result words per line: S, W, C and the line index.
const WORDS_PER_LINE: usize = 4;
/// What the result buffer holds before each dispatch: a line index no
/// frame has, so a row the GPU did not write is caught.
const POISON: u32 = u32::MAX;
/// Bytes of the push constants: width, height, stride, packing.
const PUSH_CONSTANT_BYTES: u32 = 16;

/// The outcome of one dispatch.
#[derive(Debug)]
pub struct PassOutcome {
    pub sums: Vec<LineSums>,
    /// From submit to the completion wait returning.
    pub submit_to_complete: Duration,
    /// Between the timestamps around the recorded work, when the queue has
    /// them.
    pub gpu_time_ns: Option<f64>,
    /// The fence export reported an already signalled fence.
    pub already_signalled: bool,
    /// The raw timestamps around the dispatch, when the queue has them.
    pub ticks: Option<GpuTicks>,
    /// When the completion sync_file signalled (CLOCK_MONOTONIC), when the
    /// completion went through one.
    pub signalled_ns: Option<u64>,
}

/// What the pass runs with, for reports.
#[derive(Debug, Clone, Serialize)]
pub struct PassFacts {
    pub pass_id: u64,
    pub completion_path: CompletionPath,
    pub result_memory_type_index: u32,
    pub result_memory_coherent: bool,
    pub gpu_timestamps: bool,
    pub slots: usize,
    /// The VkBuffer bound to the kernel's input binding (0) for each slot,
    /// as numbers: each equals the `buffer_handle` of that slot's import (or
    /// L1 buffer), so the kernel reads that buffer and nothing else.
    pub input_binding_handles: Vec<u64>,
    /// The subgroup size the pipeline requested; `None`: the compiler's
    /// choice.
    pub requested_subgroup_size: Option<SubgroupSize>,
    /// The subgroup size the compiler used, when the device can tell.
    pub compiled_subgroup_size: Option<u32>,
}

/// One input of the ring, as the recording needs it.
struct Input {
    buffer: vk::Buffer,
    size: u64,
    /// Imported memory, owned by the FOREIGN queue family between frames.
    foreign: bool,
}

/// The line-sums pipeline bound to a ring of input slots.
pub struct LineSumsPass<'d> {
    layout: FrameLayout,
    // Field order is drop order: the submitter drains the queue first.
    submitter: Submitter<'d>,
    pipeline: ComputePipeline<'d>,
    results: HostReadBuffer<'d>,
    input_binding_handles: Vec<u64>,
    requested_subgroup_size: Option<SubgroupSize>,
    scratch: Vec<u32>,
}

impl<'d> LineSumsPass<'d> {
    /// Builds the pipeline and records one command buffer per import. There
    /// is at least one input, and each holds a whole frame of `layout`; the
    /// inputs stay borrowed for the life of the pass, so none is destroyed
    /// while it is recorded.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        layout: FrameLayout,
        inputs: &'d [ImportedBuffer<'d>],
    ) -> Result<Self, GpuError> {
        Self::with_inputs(device, layout, imported(inputs), None)
    }

    /// [`Self::new`] with the pipeline compiled at subgroup size `size`.
    pub fn with_subgroup_size(
        device: &'d ComputeDevice<'d>,
        layout: FrameLayout,
        inputs: &'d [ImportedBuffer<'d>],
        size: SubgroupSize,
    ) -> Result<Self, GpuError> {
        Self::with_inputs(device, layout, imported(inputs), Some(size))
    }

    /// The same pass over the L1 lane's frame buffers, which the CPU fills
    /// by copy before each submission; borrowed for the life of the pass.
    pub fn over_copies(
        device: &'d ComputeDevice<'d>,
        layout: FrameLayout,
        inputs: &'d [FrameCopyBuffer<'d>],
    ) -> Result<Self, GpuError> {
        let inputs = inputs
            .iter()
            .map(|input| Input {
                buffer: input.buffer(),
                size: input.size(),
                foreign: false,
            })
            .collect();
        Self::with_inputs(device, layout, inputs, None)
    }

    fn with_inputs(
        device: &'d ComputeDevice<'d>,
        layout: FrameLayout,
        inputs: Vec<Input>,
        subgroup: Option<SubgroupSize>,
    ) -> Result<Self, GpuError> {
        if inputs.is_empty() {
            return Err(GpuError::NoInputs);
        }
        for input in &inputs {
            layout.check_buffer(input.size)?;
            check_limit(
                "a storage buffer range",
                input.size,
                device.limits().max_storage_buffer_range,
            )?;
        }
        check_limit(
            "a dispatch of lines",
            u64::from(layout.height()),
            device.limits().max_compute_work_group_count[0],
        )?;
        let lines = layout.height() as usize;
        let results = HostReadBuffer::new(device, lines * WORDS_PER_LINE)?;
        let pipeline = ComputePipeline::new(
            device,
            LINE_SUMS,
            2,
            PUSH_CONSTANT_BYTES,
            inputs.len(),
            subgroup,
        )?;
        let submitter = Submitter::new(device, inputs.len())?;
        let mut pass = Self {
            layout,
            submitter,
            pipeline,
            results,
            input_binding_handles: Vec::with_capacity(inputs.len()),
            requested_subgroup_size: subgroup,
            scratch: Vec::with_capacity(lines * WORDS_PER_LINE),
        };
        let family = device.facts().queue_family;
        for (slot, input) in inputs.iter().enumerate() {
            pass.record_slot(slot, input, family)?;
        }
        Ok(pass)
    }

    fn record_slot(&mut self, slot: usize, input: &Input, family: u32) -> Result<(), GpuError> {
        let results = self.results.buffer();
        self.pipeline.bind(slot, &[input.buffer, results]);
        self.input_binding_handles
            .push(vk::Handle::as_raw(input.buffer));
        let push_constants: Vec<u8> = self
            .layout
            .push_constants()
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect();
        let acquire: Vec<_> = input
            .foreign
            .then(|| {
                acquire_from_foreign(input.buffer, family, vk::AccessFlags2::SHADER_STORAGE_READ)
            })
            .into_iter()
            .collect();
        let readback = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(results)
            .offset(0)
            .size(vk::WHOLE_SIZE);
        let release_and_readback: Vec<_> = input
            .foreign
            .then(|| release_to_foreign(input.buffer, family, vk::AccessFlags2::NONE))
            .into_iter()
            .chain([readback])
            .collect();
        let lines = self.layout.height();
        let pipeline = &self.pipeline;
        let body = |raw: &ash::Device, command_buffer: vk::CommandBuffer| {
            // SAFETY: `record` calls this while the command buffer records;
            // every handle below was created on this device and outlives the
            // command buffer (the inputs are borrowed for the life of the
            // pass, the result buffer and pipeline are owned by it), and the
            // barriers and push constants match the pipeline layout.
            unsafe {
                if !acquire.is_empty() {
                    raw.cmd_pipeline_barrier2(
                        command_buffer,
                        &vk::DependencyInfo::default().buffer_memory_barriers(&acquire),
                    );
                }
                pipeline.record_bind(command_buffer, slot, &push_constants);
                raw.cmd_dispatch(command_buffer, lines, 1, 1);
                raw.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&release_and_readback),
                );
            }
        };
        // SAFETY: the body records only commands on handles that outlive the
        // command buffer (above).
        unsafe { self.submitter.record(slot, body) }
    }

    pub fn facts(&self) -> PassFacts {
        PassFacts {
            pass_id: self.submitter.pass_id(),
            completion_path: self.submitter.completion(),
            result_memory_type_index: self.results.memory_type_index(),
            result_memory_coherent: self.results.coherent(),
            gpu_timestamps: self.submitter.has_timestamps(),
            slots: self.submitter.slots(),
            input_binding_handles: self.input_binding_handles.clone(),
            requested_subgroup_size: self.requested_subgroup_size,
            compiled_subgroup_size: self.pipeline.compiled_subgroup_size(),
        }
    }

    /// Submits the command buffer of `slot`. The producer must be done
    /// writing the slot (its CPU-access bracket closed).
    pub fn submit(&mut self, slot: usize) -> Result<InFlight, GpuError> {
        if slot >= self.submitter.slots() {
            return Err(GpuError::NoSuchSlot {
                slot,
                slots: self.submitter.slots(),
            });
        }
        self.results.fill(POISON)?;
        self.submitter.submit(slot)
    }

    /// Waits for `in_flight`, a token of this pass, and reads its results.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<PassOutcome, GpuError> {
        let completed = self.submitter.complete(in_flight)?;
        self.results.read_into(&mut self.scratch)?;
        let sums = self
            .scratch
            .as_chunks::<WORDS_PER_LINE>()
            .0
            .iter()
            .zip(0u32..)
            .map(|(&[s, w, c, found], line)| {
                if found == line {
                    Ok(LineSums { s, w, c })
                } else {
                    Err(GpuError::StaleResult { line, found })
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(PassOutcome {
            sums,
            submit_to_complete: completed.submit_to_complete,
            gpu_time_ns: completed.gpu_time_ns,
            already_signalled: completed.already_signalled,
            ticks: completed.ticks,
            signalled_ns: completed.signalled_ns,
        })
    }
}

/// The ring inputs of imported buffers, owned by FOREIGN between frames.
fn imported(inputs: &[ImportedBuffer<'_>]) -> Vec<Input> {
    inputs
        .iter()
        .map(|input| Input {
            buffer: input.buffer(),
            size: input.size(),
            foreign: true,
        })
        .collect()
}
