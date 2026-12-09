//! The S4 bench's pass: an LCG chain ([`crate::chain`]) over an imported
//! source, into a host-visible buffer of its own or in place into an imported
//! slot.
//!
//! Per submission the one command buffer is recorded again (the seed is a
//! push constant):
//! 1. acquire the source from VK_QUEUE_FAMILY_FOREIGN_EXT for shader reads,
//!    and an imported output slot for shader reads and writes;
//! 2. the chain's dispatches, each `kernels/lcg_chain.wgsl` over every state
//!    word, with a compute-to-compute barrier on the state between two;
//! 3. release the source (and an output slot, making its shader writes
//!    available) back to FOREIGN; an owned output's writes are made visible
//!    to the host.
//!
//! A submission may wait on the GPU for a sync_file (the writer side of the S4
//! contract, see `compute`). Completion and the in-flight token are the
//! [`Submitter`]'s.

use std::time::Duration;

use ash::vk;
use hyprnux_camera_stack_uapi::SyncFile;

use crate::chain::ChainShape;
use crate::compute::{
    acquire_from_foreign, check_limit, release_to_foreign, ComputePipeline, GpuTicks, Submitter,
};
use crate::host_buffer::HostReadBuffer;
use crate::kernels::LCG_CHAIN;
use crate::{CompletionPath, ComputeDevice, GpuError, ImportedBuffer, InFlight};

/// Bytes of the push constants: rounds, first, count, source words, seed.
const PUSH_CONSTANT_BYTES: u32 = 20;
/// What an owned output holds before each submission, so a word the GPU did
/// not write is caught by the reference check.
const POISON: u32 = 0xDEAD_BEEF;

/// Where a chain leaves its state.
#[derive(Clone, Copy)]
pub enum ChainOutput<'d> {
    /// A host-visible buffer the pass owns; [`ChainOutcome::words`] carries
    /// its words.
    Owned,
    /// An imported slot, written in place; the caller reads it back.
    Slot(&'d ImportedBuffer<'d>),
}

/// The outcome of one chain.
#[derive(Debug)]
pub struct ChainOutcome {
    /// The state words of an owned output; `None` for a slot output.
    pub words: Option<Vec<u32>>,
    /// From submit to the completion wait returning.
    pub submit_to_complete: Duration,
    /// Between the timestamps around the chain, when the queue has them.
    pub gpu_time_ns: Option<f64>,
    /// The raw timestamps around the chain, when the queue has them.
    pub ticks: Option<GpuTicks>,
    /// The fence export reported an already signalled fence.
    pub already_signalled: bool,
}

/// The chain pipeline bound to one source and one output.
pub struct ChainPass<'d> {
    // Field order is drop order: the submitter drains the queue first.
    submitter: Submitter<'d>,
    pipeline: ComputePipeline<'d>,
    owned: Option<HostReadBuffer<'d>>,
    source: vk::Buffer,
    output: vk::Buffer,
    source_words: u32,
    shape: ChainShape,
    family: u32,
}

impl<'d> ChainPass<'d> {
    /// A pass running chains of `shape` over the first `source_words` words
    /// of `source`, into `output`. The source and an output slot stay
    /// borrowed for the life of the pass.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        source: &'d ImportedBuffer<'d>,
        source_words: u32,
        output: ChainOutput<'d>,
        shape: ChainShape,
    ) -> Result<Self, GpuError> {
        if source_words == 0 {
            return Err(GpuError::ChainShape {
                count: shape.count(),
                rounds: shape.rounds(),
                dispatches: shape.dispatches(),
                reason: "no source word",
            });
        }
        let range_limit = device.limits().max_storage_buffer_range;
        let source_needed = u64::from(source_words) * 4;
        if source.size() < source_needed {
            return Err(GpuError::Layout(crate::LayoutError::BufferTooSmall {
                size: source.size(),
                needed: source_needed,
            }));
        }
        check_limit("a storage buffer range", source.size(), range_limit)?;
        let state_needed = u64::from(shape.count()) * 4;
        if let ChainOutput::Slot(slot) = output {
            if slot.size() < state_needed {
                return Err(GpuError::Layout(crate::LayoutError::BufferTooSmall {
                    size: slot.size(),
                    needed: state_needed,
                }));
            }
            check_limit("a storage buffer range", slot.size(), range_limit)?;
        } else {
            check_limit("a storage buffer range", state_needed, range_limit)?;
        }
        check_limit(
            "a dispatch of chain workgroups",
            u64::from(shape.workgroups()),
            device.limits().max_compute_work_group_count[0],
        )?;
        let pipeline = ComputePipeline::new(device, LCG_CHAIN, 2, PUSH_CONSTANT_BYTES, 1, None)?;
        let (owned, output) = match output {
            ChainOutput::Owned => {
                let buffer = HostReadBuffer::new(device, shape.count() as usize)?;
                let handle = buffer.buffer();
                (Some(buffer), handle)
            }
            ChainOutput::Slot(slot) => (None, slot.buffer()),
        };
        pipeline.bind(0, &[source.buffer(), output]);
        Ok(Self {
            submitter: Submitter::new(device, 1)?,
            pipeline,
            owned,
            source: source.buffer(),
            output,
            source_words,
            shape,
            family: device.facts().queue_family,
        })
    }

    /// The shape of the pass's chains.
    pub fn shape(&self) -> ChainShape {
        self.shape
    }

    pub fn completion(&self) -> CompletionPath {
        self.submitter.completion()
    }

    /// Records and submits a chain from `seed`. With `wait`, the chain waits
    /// on the GPU, at the compute stage, for that sync_file to signal; the
    /// CPU does not wait. The CPU must not be writing the source or an
    /// output slot.
    pub fn submit(&mut self, seed: u32, wait: Option<SyncFile>) -> Result<InFlight, GpuError> {
        if self.submitter.in_flight() {
            return Err(GpuError::FrameInFlight);
        }
        if let Some(owned) = &mut self.owned {
            owned.fill(POISON)?;
        }
        let constants = |first: u32| -> Vec<u8> {
            [
                self.shape.rounds(),
                first,
                self.shape.count(),
                self.source_words,
                seed,
            ]
            .iter()
            .flat_map(|word| word.to_ne_bytes())
            .collect()
        };
        let first_constants = constants(1);
        let next_constants = constants(0);
        let slot_output = self.owned.is_none();
        let state_access =
            vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
        let mut acquire = vec![acquire_from_foreign(
            self.source,
            self.family,
            vk::AccessFlags2::SHADER_STORAGE_READ,
        )];
        let mut release = vec![release_to_foreign(
            self.source,
            self.family,
            vk::AccessFlags2::NONE,
        )];
        if slot_output {
            acquire.push(acquire_from_foreign(self.output, self.family, state_access));
            release.push(release_to_foreign(
                self.output,
                self.family,
                vk::AccessFlags2::SHADER_STORAGE_WRITE,
            ));
        } else {
            release.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                    .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
                    .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                    .dst_access_mask(vk::AccessFlags2::HOST_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(self.output)
                    .offset(0)
                    .size(vk::WHOLE_SIZE),
            );
        }
        // Each dispatch reads the state word the previous one wrote.
        let between = [vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(state_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(self.output)
            .offset(0)
            .size(vk::WHOLE_SIZE)];
        let groups = self.shape.workgroups();
        let dispatches = self.shape.dispatches();
        let pipeline = &self.pipeline;
        let body = |raw: &ash::Device, command_buffer: vk::CommandBuffer| {
            // SAFETY: `record` calls this while the command buffer records;
            // the source and an output slot are borrowed for the life of the
            // pass, the owned output and the pipeline are owned by it; the
            // barriers and push constants match the pipeline layout.
            unsafe {
                raw.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&acquire),
                );
                for dispatch in 0..dispatches {
                    if dispatch > 0 {
                        raw.cmd_pipeline_barrier2(
                            command_buffer,
                            &vk::DependencyInfo::default().buffer_memory_barriers(&between),
                        );
                    }
                    let push = if dispatch == 0 {
                        &first_constants
                    } else {
                        &next_constants
                    };
                    pipeline.record_bind(command_buffer, 0, push);
                    raw.cmd_dispatch(command_buffer, groups, 1, 1);
                }
                raw.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&release),
                );
            }
        };
        // SAFETY: the body records only commands on handles that outlive the
        // command buffer (above).
        unsafe { self.submitter.record(0, body) }?;
        if let Some(sync_file) = wait {
            self.submitter.arm_wait(sync_file)?;
        }
        self.submitter.submit(0)
    }

    /// Waits for `in_flight`, a token of this pass, and reads an owned
    /// output.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<ChainOutcome, GpuError> {
        let completed = self.submitter.complete(in_flight)?;
        let words = match &self.owned {
            Some(owned) => {
                let mut words = Vec::with_capacity(self.shape.count() as usize);
                owned.read_into(&mut words)?;
                Some(words)
            }
            None => None,
        };
        Ok(ChainOutcome {
            words,
            submit_to_complete: completed.submit_to_complete,
            gpu_time_ns: completed.gpu_time_ns,
            ticks: completed.ticks,
            already_signalled: completed.already_signalled,
        })
    }
}
