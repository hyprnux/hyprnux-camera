//! A generic compute pass for kernels compiled outside this crate, with a
//! safe API: the ISP crate, which forbids unsafe code, drives its fused pass
//! through it.
//!
//! A [`KernelPass`] is one compute pipeline (SPIR-V words with a declared
//! number of storage-buffer bindings, push constants and, when asked, a
//! subgroup size), a ring of slots, and the buffers it owns. A pass made by
//! [`KernelPass::with_kernels`] holds several pipelines over the same
//! bindings and push constants, and a program picks the one its next
//! dispatches run ([`Step::Kernel`]): a multi-pass variant is one ring, one
//! set of buffers and one submission per frame.
//!
//! - **Buffers.** [`KernelPass::add_buffer`] creates a buffer the pass owns
//!   ([`BufferMemory`]: device-local, written by the CPU, or read back by
//!   it); every allocation goes through the device's memory ledger as owned.
//!   Imported inputs (dma-buf or host-pointer [`ImportedBuffer`]s) are
//!   borrowed for the life of the pass, so none can be dropped while a
//!   descriptor names it. The pass owns its own buffers for the same reason.
//! - **Slots.** Each slot has a descriptor set; [`KernelPass::bind`] names
//!   the buffer of every binding of a slot ([`Binding`]).
//! - **Programs.** [`KernelPass::submit`] records a slot's command buffer
//!   from a list of [`Step`]s and submits it: clears (`vkCmdFillBuffer`, the
//!   statistics slot's zeroing; a clear writes a constant and moves no frame
//!   bytes), dispatches with their push constants (row bands are several
//!   dispatches of one submission), barriers between dependent dispatches,
//!   and stage timestamps. Imported buffers are acquired from the FOREIGN
//!   queue family before the work and released after it; a final barrier
//!   makes the GPU's writes visible to the host.
//! - **Completion** goes through the device's sync_file path
//!   ([`KernelPass::complete`]), with the two timestamps around the work and
//!   the stage stamps.
//!
//! One submission is in flight at most (the submitter's rule). While it is,
//! the host may not touch the buffers its slot binds, and nothing may be
//! re-bound; another slot's buffers stay free, so the CPU reads slot k's
//! statistics while slot k+1 runs.

use std::time::Duration;

use ash::vk;

use crate::compute::{
    acquire_from_foreign, check_limit, release_to_foreign, ComputePipeline, PipelineCode, Submitter,
};
use crate::host_buffer::{BufferMemory, PassBuffer};
use crate::{ComputeDevice, GpuError, GpuTicks, ImportedBuffer, InFlight, Kernel, SubgroupSize};

/// Push constants a pass may declare, in words (Vulkan guarantees 128 bytes).
pub const MAX_PUSH_CONSTANT_WORDS: u32 = 32;
/// Stage timestamps a pass may write per submission.
pub const MAX_STAGE_STAMPS: u32 = 16;

/// What a pass's pipeline and ring look like.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PassLayout {
    /// Storage-buffer bindings 0..bindings of set 0.
    pub bindings: u32,
    /// Push-constant words every dispatch passes.
    pub push_constant_words: u32,
    /// Slots in the ring, each with its descriptor set and command buffer.
    pub slots: usize,
    /// The subgroup size the pipeline requests, or the driver's choice.
    pub subgroup_size: Option<SubgroupSize>,
    /// The kernel uses subgroup arithmetic: a device without it in compute
    /// shaders is refused.
    pub subgroup_arithmetic: bool,
    /// A kernel uses subgroup shuffles: a device without them in compute
    /// shaders is refused.
    pub subgroup_shuffle: bool,
    /// Stage timestamps a program may write ([`Step::Stamp`]).
    pub stage_stamps: u32,
}

/// What a pass's own buffer is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferSpec {
    pub words: usize,
    pub memory: BufferMemory,
    /// A [`Step::Clear`] may zero (or fill) it.
    pub clearable: bool,
}

/// The bytes of the buffers a pass owns (imports excluded), by memory:
/// what it asks of the device's memory heaps.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize)]
pub struct OwnedBytes {
    pub buffers: u64,
    pub device: u64,
    pub host_write: u64,
    pub host_read: u64,
}

impl OwnedBytes {
    pub fn total(&self) -> u64 {
        self.device + self.host_write + self.host_read
    }
}

/// A buffer the pass owns, by the order it was added.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BufferId(usize);

/// What one binding of a slot names.
#[derive(Clone, Copy)]
pub enum Binding<'p, 'd> {
    Owned(BufferId),
    /// A dma-buf or host-pointer import, acquired from FOREIGN for each
    /// submission and released after it.
    Imported(&'p ImportedBuffer<'d>),
}

/// One step of a submission's program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Step {
    /// Fills words `first..first + words` of a clearable buffer with
    /// `value`. A barrier orders it before the next dispatch.
    Clear {
        buffer: BufferId,
        first: u64,
        words: u64,
        value: u32,
    },
    /// One dispatch of `groups` workgroups with these push constants.
    Dispatch { push: Vec<u32>, groups: [u32; 3] },
    /// Orders every earlier dispatch's writes before every later dispatch's
    /// reads and writes.
    Barrier,
    /// Writes the next stage timestamp once the earlier work has completed.
    Stamp,
    /// The later dispatches run the pass's kernel of this index (the order
    /// [`KernelPass::with_kernels`] got them in); a program starts on 0.
    Kernel(usize),
}

/// When a submission completed, and what it took on the GPU.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelCompletion {
    /// The timestamps around the whole program, when the queue has them.
    pub ticks: Option<GpuTicks>,
    /// The program's stage stamps, in order, masked to the valid bits.
    pub stage_ticks: Vec<u64>,
    pub gpu_time_ns: Option<f64>,
    /// When the completion sync_file signalled (CLOCK_MONOTONIC).
    pub signalled_ns: Option<u64>,
    pub submit_to_complete: Duration,
}

/// The usage of a clearable buffer: storage, and the transfer destination
/// `vkCmdFillBuffer` requires. No buffer has a transfer source usage.
const CLEAR_USAGE: vk::BufferUsageFlags = vk::BufferUsageFlags::from_raw(
    vk::BufferUsageFlags::STORAGE_BUFFER.as_raw() | vk::BufferUsageFlags::TRANSFER_DST.as_raw(),
);

/// A compute pipeline, its ring and its buffers (see the module
/// documentation).
pub struct KernelPass<'p, 'd> {
    device: &'d ComputeDevice<'d>,
    layout: PassLayout,
    // Field order is drop order: the submitter and pipeline go before the
    // buffers they name (and `Drop` waits for the queue first).
    submitter: Submitter<'d>,
    pipelines: Vec<ComputePipeline<'d>>,
    buffers: Vec<PassBuffer<'d>>,
    clearable: Vec<bool>,
    bindings: Vec<Option<Vec<Binding<'p, 'd>>>>,
    in_flight_slot: Option<usize>,
    stamps_written: u32,
}

/// A pass of `kernels` with `layout` this device can run: at least one
/// kernel, slot and binding, the subgroup operations it asks for, and its
/// counts within the limits.
fn check_pass(
    device: &ComputeDevice<'_>,
    kernels: &[Kernel],
    layout: &PassLayout,
) -> Result<(), GpuError> {
    if kernels.is_empty() {
        return Err(GpuError::PassRefused("a pass without a kernel"));
    }
    if layout.slots == 0 {
        return Err(GpuError::NoInputs);
    }
    if layout.bindings == 0 {
        return Err(GpuError::PassRefused("a pipeline without bindings"));
    }
    if layout.subgroup_arithmetic && !device.facts().subgroups.arithmetic {
        return Err(GpuError::MissingFeature {
            device: device.facts().adapter.name.clone(),
            feature: "subgroup arithmetic in compute shaders",
        });
    }
    if layout.subgroup_shuffle && !device.facts().subgroups.shuffle {
        return Err(GpuError::MissingFeature {
            device: device.facts().adapter.name.clone(),
            feature: "subgroup shuffles in compute shaders",
        });
    }
    check_limit(
        "push constants (words)",
        u64::from(layout.push_constant_words),
        MAX_PUSH_CONSTANT_WORDS,
    )?;
    check_limit(
        "stage stamps",
        u64::from(layout.stage_stamps),
        MAX_STAGE_STAMPS,
    )?;
    check_limit(
        "storage-buffer bindings",
        u64::from(layout.bindings),
        device.limits().max_per_stage_descriptor_storage_buffers,
    )
}

impl<'p, 'd> KernelPass<'p, 'd> {
    /// The pipeline of `kernel` with `layout`'s bindings, push constants,
    /// subgroup size and ring; refused on a device without subgroup
    /// arithmetic when the kernel needs it, or beyond the device's limits.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        kernel: Kernel,
        layout: PassLayout,
    ) -> Result<Self, GpuError> {
        Self::with_kernels(device, &[kernel], layout)
    }

    /// One pipeline per kernel of `kernels`, all with `layout`'s bindings,
    /// push constants and subgroup size, sharing the ring and the buffers:
    /// [`Step::Kernel`] picks the pipeline of the dispatches that follow
    /// it. Each kernel declares at most the layout's bindings and push
    /// constants (a kernel may leave some of them unused).
    pub fn with_kernels(
        device: &'d ComputeDevice<'d>,
        kernels: &[Kernel],
        layout: PassLayout,
    ) -> Result<Self, GpuError> {
        check_pass(device, kernels, &layout)?;
        let mut pipelines = Vec::with_capacity(kernels.len());
        for &kernel in kernels {
            pipelines.push(ComputePipeline::new(
                device,
                kernel,
                layout.bindings,
                layout.push_constant_words * 4,
                layout.slots,
                layout.subgroup_size,
            )?);
        }
        let submitter = Submitter::with_stage_stamps(device, layout.slots, layout.stage_stamps)?;
        Ok(Self {
            device,
            layout,
            submitter,
            pipelines,
            buffers: Vec::new(),
            clearable: Vec::new(),
            bindings: vec![None; layout.slots],
            in_flight_slot: None,
            stamps_written: 0,
        })
    }

    /// Compiles the pipelines [`Self::with_kernels`] would create for
    /// `kernels` and `layout` into the device's pipeline cache, and nothing
    /// more: no buffer, no command buffer, nothing on the queue. Run on
    /// another thread while a pass runs (the device is shared), it moves the
    /// driver's compilation off the thread that then builds the pass, which
    /// finds the code in the cache. Refused as [`Self::with_kernels`] would
    /// refuse the pass.
    pub fn prepare(
        device: &'d ComputeDevice<'d>,
        kernels: &[Kernel],
        layout: PassLayout,
    ) -> Result<(), GpuError> {
        check_pass(device, kernels, &layout)?;
        for &kernel in kernels {
            ComputePipeline::prepare(
                device,
                kernel,
                layout.bindings,
                layout.push_constant_words * 4,
                layout.subgroup_size,
            )?;
        }
        Ok(())
    }

    pub fn layout(&self) -> &PassLayout {
        &self.layout
    }

    /// The subgroup size the driver compiled the (first) kernel with, when
    /// the device can tell.
    pub fn compiled_subgroup_size(&self) -> Option<u32> {
        self.pipelines
            .first()
            .and_then(ComputePipeline::compiled_subgroup_size)
    }

    /// The subgroup size of every kernel's pipeline, in kernel order.
    pub fn compiled_subgroup_sizes(&self) -> Vec<Option<u32>> {
        self.pipelines
            .iter()
            .map(ComputePipeline::compiled_subgroup_size)
            .collect()
    }

    /// What the compiler made of every kernel's pipeline, in kernel order
    /// (`None` where the device cannot tell).
    pub fn pipeline_code(&self) -> Vec<Option<PipelineCode>> {
        self.pipelines
            .iter()
            .map(|pipeline| pipeline.code().cloned())
            .collect()
    }

    /// The pass's kernels (pipelines).
    pub fn kernels(&self) -> usize {
        self.pipelines.len()
    }

    /// The submissions' timestamps exist (the queue family has valid bits).
    pub fn has_timestamps(&self) -> bool {
        self.submitter.has_timestamps()
    }

    /// Creates a buffer the pass owns. Refused while a submission is in
    /// flight, so a new buffer never races the queue.
    pub fn add_buffer(&mut self, spec: BufferSpec) -> Result<BufferId, GpuError> {
        if self.in_flight_slot.is_some() {
            return Err(GpuError::FrameInFlight);
        }
        let usage = if spec.clearable {
            CLEAR_USAGE
        } else {
            vk::BufferUsageFlags::STORAGE_BUFFER
        };
        let buffer = PassBuffer::new(self.device, spec.words, spec.memory, usage)?;
        self.buffers.push(buffer);
        self.clearable.push(spec.clearable);
        Ok(BufferId(self.buffers.len() - 1))
    }

    fn buffer(&self, id: BufferId) -> Result<&PassBuffer<'d>, GpuError> {
        self.buffers
            .get(id.0)
            .ok_or(GpuError::PassRefused("a buffer of another pass"))
    }

    /// Words in buffer `id`.
    pub fn buffer_words(&self, id: BufferId) -> Result<usize, GpuError> {
        Ok(self.buffer(id)?.words())
    }

    /// The bytes of every buffer the pass created, by memory (4 bytes a
    /// word, as each buffer was asked for).
    pub fn owned_bytes(&self) -> OwnedBytes {
        let mut bytes = OwnedBytes {
            buffers: self.buffers.len() as u64,
            ..OwnedBytes::default()
        };
        for buffer in &self.buffers {
            let size = 4 * buffer.words() as u64;
            match buffer.memory() {
                BufferMemory::Device => bytes.device += size,
                BufferMemory::HostWrite => bytes.host_write += size,
                BufferMemory::HostRead => bytes.host_read += size,
            }
        }
        bytes
    }

    /// Names the buffers of `slot`'s bindings, in binding order. Refused
    /// while a submission is in flight, or when the count differs from the
    /// layout's.
    pub fn bind(&mut self, slot: usize, bindings: &[Binding<'p, 'd>]) -> Result<(), GpuError> {
        if self.in_flight_slot.is_some() {
            return Err(GpuError::FrameInFlight);
        }
        if slot >= self.layout.slots {
            return Err(GpuError::NoSuchSlot {
                slot,
                slots: self.layout.slots,
            });
        }
        if bindings.len() != self.layout.bindings as usize {
            return Err(GpuError::PassRefused(
                "a binding list whose length is not the layout's",
            ));
        }
        let mut handles = Vec::with_capacity(bindings.len());
        for binding in bindings {
            handles.push(match binding {
                Binding::Owned(id) => self.buffer(*id)?.buffer(),
                Binding::Imported(imported) => imported.buffer(),
            });
        }
        for pipeline in &self.pipelines {
            pipeline.bind(slot, &handles);
        }
        if let Some(entry) = self.bindings.get_mut(slot) {
            *entry = Some(bindings.to_vec());
        }
        Ok(())
    }

    /// Whether the in-flight submission's slot binds buffer `id`.
    fn busy(&self, id: BufferId) -> bool {
        let Some(slot) = self.in_flight_slot else {
            return false;
        };
        self.bindings
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|bound| {
                bound
                    .iter()
                    .any(|binding| matches!(binding, Binding::Owned(owned) if *owned == id))
            })
    }

    /// Writes `words` into buffer `id` from word `first` on. Refused on a
    /// device-local buffer, beyond the buffer, or while the in-flight
    /// submission's slot binds it.
    pub fn write(&self, id: BufferId, first: usize, words: &[u32]) -> Result<(), GpuError> {
        let buffer = self.buffer(id)?;
        if buffer.memory() == BufferMemory::Device {
            return Err(GpuError::PassRefused(
                "host access to a device-local buffer",
            ));
        }
        if self.busy(id) {
            return Err(GpuError::FrameInFlight);
        }
        buffer.write(first, words)
    }

    /// Reads buffer `id` from word `first` on into `out`. Refused unless
    /// the buffer is read back by the host, beyond it, or while the
    /// in-flight submission's slot binds it.
    pub fn read(&self, id: BufferId, first: usize, out: &mut [u32]) -> Result<(), GpuError> {
        let buffer = self.buffer(id)?;
        if buffer.memory() != BufferMemory::HostRead {
            return Err(GpuError::PassRefused(
                "a host read of a buffer that is not read back",
            ));
        }
        if self.busy(id) {
            return Err(GpuError::FrameInFlight);
        }
        buffer.read(first, out)
    }

    /// Checks `program` against the pass and the device before recording.
    fn check(&self, program: &[Step]) -> Result<u32, GpuError> {
        let limits = self.device.limits();
        let mut stamps = 0u32;
        let mut dispatches = 0usize;
        for step in program {
            match step {
                Step::Clear {
                    buffer,
                    first,
                    words,
                    ..
                } => {
                    let target = self.buffer(*buffer)?;
                    if !self.clearable.get(buffer.0).copied().unwrap_or(false) {
                        return Err(GpuError::PassRefused(
                            "a clear of a buffer made unclearable",
                        ));
                    }
                    let fits = first
                        .checked_add(*words)
                        .is_some_and(|end| *words > 0 && end <= target.words() as u64);
                    if !fits {
                        return Err(GpuError::PassRefused("a clear beyond its buffer"));
                    }
                }
                Step::Dispatch { push, groups } => {
                    if push.len() != self.layout.push_constant_words as usize {
                        return Err(GpuError::PassRefused(
                            "push constants whose length is not the layout's",
                        ));
                    }
                    if groups.contains(&0) {
                        return Err(GpuError::PassRefused("an empty dispatch"));
                    }
                    for (axis, (&count, &limit)) in groups
                        .iter()
                        .zip(&limits.max_compute_work_group_count)
                        .enumerate()
                    {
                        let what = ["workgroups (x)", "workgroups (y)", "workgroups (z)"];
                        check_limit(what[axis], u64::from(count), limit)?;
                    }
                    dispatches += 1;
                }
                Step::Barrier => {}
                Step::Stamp => stamps += 1,
                Step::Kernel(index) => {
                    if *index >= self.pipelines.len() {
                        return Err(GpuError::PassRefused("a kernel the pass does not hold"));
                    }
                }
            }
        }
        if dispatches == 0 {
            return Err(GpuError::PassRefused("a program without a dispatch"));
        }
        if stamps > self.layout.stage_stamps {
            return Err(GpuError::BeyondLimit {
                what: "stage stamps in a program",
                value: u64::from(stamps),
                limit: u64::from(self.layout.stage_stamps),
            });
        }
        Ok(stamps)
    }

    /// Records `program` into `slot`'s command buffer and submits it.
    /// Refused while a submission is in flight, for a slot never bound, or
    /// for a program the pass or the device cannot run.
    pub fn submit(&mut self, slot: usize, program: &[Step]) -> Result<InFlight, GpuError> {
        if self.in_flight_slot.is_some() {
            return Err(GpuError::FrameInFlight);
        }
        let stamps = self.check(program)?;
        let bound = self
            .bindings
            .get(slot)
            .ok_or(GpuError::NoSuchSlot {
                slot,
                slots: self.layout.slots,
            })?
            .as_ref()
            .ok_or(GpuError::PassRefused("a submission on a slot never bound"))?;
        let family = self.device.facts().queue_family;
        let access = vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE;
        let mut imported: Vec<vk::Buffer> = Vec::new();
        for binding in bound {
            if let Binding::Imported(buffer) = binding {
                if !imported.contains(&buffer.buffer()) {
                    imported.push(buffer.buffer());
                }
            }
        }
        let acquire: Vec<_> = imported
            .iter()
            .map(|&buffer| acquire_from_foreign(buffer, family, access))
            .collect();
        let release: Vec<_> = imported
            .iter()
            .map(|&buffer| {
                release_to_foreign(buffer, family, vk::AccessFlags2::SHADER_STORAGE_WRITE)
            })
            .collect();
        // Each clear's handle, resolved before recording.
        let mut clears = Vec::new();
        for step in program {
            if let Step::Clear {
                buffer,
                first,
                words,
                value,
            } = step
            {
                clears.push((self.buffer(*buffer)?.buffer(), first * 4, words * 4, *value));
            }
        }
        let after_clear = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(access)];
        let between = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(access)];
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::ALL_TRANSFER,
            )
            .src_access_mask(
                vk::AccessFlags2::SHADER_STORAGE_WRITE | vk::AccessFlags2::TRANSFER_WRITE,
            )
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        let stamp_queries: Vec<_> = (0..stamps)
            .map(|index| self.submitter.stage_query(index))
            .collect();
        let pipelines = &self.pipelines;
        let body = |raw: &ash::Device, command_buffer: vk::CommandBuffer| {
            // SAFETY: `record` calls this while the command buffer records;
            // every handle below was created on this device and outlives the
            // command buffer's use: the pass owns its buffers and pipeline,
            // and borrows the imports for its whole life. The clears were
            // checked inside clearable buffers (TRANSFER_DST usage) at
            // multiples of 4 bytes; the push constants match the layout's
            // range; the group counts are within the device's limits; the
            // stage queries exist and were reset by `record`; every kernel
            // index was checked against the pipelines.
            unsafe {
                if !acquire.is_empty() {
                    raw.cmd_pipeline_barrier2(
                        command_buffer,
                        &vk::DependencyInfo::default().buffer_memory_barriers(&acquire),
                    );
                }
                let mut clears = clears.iter();
                let mut stamps = stamp_queries.iter();
                let mut cleared = false;
                let mut kernel = 0usize;
                for step in program {
                    match step {
                        Step::Clear { .. } => {
                            if let Some(&(buffer, offset, size, value)) = clears.next() {
                                raw.cmd_fill_buffer(command_buffer, buffer, offset, size, value);
                                cleared = true;
                            }
                        }
                        Step::Dispatch { push, groups } => {
                            if cleared {
                                raw.cmd_pipeline_barrier2(
                                    command_buffer,
                                    &vk::DependencyInfo::default().memory_barriers(&after_clear),
                                );
                                cleared = false;
                            }
                            let bytes: Vec<u8> =
                                push.iter().flat_map(|word| word.to_ne_bytes()).collect();
                            if let Some(pipeline) = pipelines.get(kernel) {
                                pipeline.record_bind(command_buffer, slot, &bytes);
                                raw.cmd_dispatch(command_buffer, groups[0], groups[1], groups[2]);
                            }
                        }
                        Step::Kernel(index) => kernel = *index,
                        Step::Barrier => raw.cmd_pipeline_barrier2(
                            command_buffer,
                            &vk::DependencyInfo::default().memory_barriers(&between),
                        ),
                        Step::Stamp => {
                            if let Some(Some((pool, query))) = stamps.next() {
                                raw.cmd_write_timestamp2(
                                    command_buffer,
                                    vk::PipelineStageFlags2::ALL_COMMANDS,
                                    *pool,
                                    *query,
                                );
                            }
                        }
                    }
                }
                raw.cmd_pipeline_barrier2(
                    command_buffer,
                    &vk::DependencyInfo::default()
                        .memory_barriers(&to_host)
                        .buffer_memory_barriers(&release),
                );
            }
        };
        // SAFETY: what `body` records is valid on this device (see its own
        // SAFETY comment), and every object it names outlives the pass's last
        // submission of this slot: owned by the pass or borrowed for 'p, and
        // the pass waits for the queue before dropping them.
        unsafe { self.submitter.record(slot, body) }?;
        let in_flight = self.submitter.submit(slot)?;
        self.in_flight_slot = Some(slot);
        self.stamps_written = stamps;
        Ok(in_flight)
    }

    /// Waits for `in_flight` (a token of this pass) on its sync_file, then
    /// reads its timestamps.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<KernelCompletion, GpuError> {
        let completed = self.submitter.complete(in_flight)?;
        self.in_flight_slot = None;
        let stage_ticks = self.submitter.stage_ticks(self.stamps_written)?;
        Ok(KernelCompletion {
            ticks: completed.ticks,
            stage_ticks,
            gpu_time_ns: completed.gpu_time_ns,
            signalled_ns: completed.signalled_ns,
            submit_to_complete: completed.submit_to_complete,
        })
    }
}

impl Drop for KernelPass<'_, '_> {
    fn drop(&mut self) {
        // The buffers, descriptor sets and command buffers may still be used
        // by a submission that was never completed.
        if self.in_flight_slot.is_some() {
            self.device.wait_queue_idle();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearable_buffers_have_a_transfer_destination_and_no_source() {
        // Exactly these two bits: no source usage, so no copy can read a
        // clearable buffer.
        assert_eq!(
            CLEAR_USAGE,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST
        );
    }
}
