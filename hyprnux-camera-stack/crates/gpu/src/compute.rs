//! What every compute pass shares: a pipeline over storage-buffer bindings
//! with push constants ([`ComputePipeline`]), and the command buffers, fence
//! and timestamps that submit it and learn its completion ([`Submitter`]).
//!
//! Completion is event-driven, never a timer: a fence created for SYNC_FD
//! export is exported after the submission and the sync_file is waited with
//! `poll(POLLIN)` and no timeout. Where the device cannot export it, the
//! fence is waited with `vkWaitForFences` and an infinite timeout. The path in
//! use is reported.
//!
//! One frame is in flight per pass at most. A submission hands back an
//! [`InFlight`] token naming its pass; completing it on another pass is
//! refused, so a token cannot reset a fence it does not own.
//!
//! A submission can also wait on the GPU for a sync_file (the S4 contract: a
//! writer waits for the readers' fences of a dma-buf): [`Submitter::arm_wait`]
//! imports it as the temporary SYNC_FD payload of a binary semaphore, which
//! the next submission waits on at the compute stage. The CPU does not wait.
//!
//! The two timestamps around the recorded work are also handed back raw
//! ([`GpuTicks`]), so that two submissions, even on two devices of one GPU,
//! can be ordered by [`tick_difference`] once their counters are shown to be
//! one ([`ComputeDevice::calibrate`]), and a frame's GPU work can be placed on
//! CLOCK_MONOTONIC (`timeline`). Two CPU-side times go with them: when
//! `vkQueueSubmit2` returned ([`InFlight::queue_submitted_ns`]) and when the
//! completion sync_file signalled, as the kernel dated it (`SYNC_IOC_FILE_INFO`).
//!
//! A pipeline may request its subgroup size ([`SubgroupSize`]); what the
//! compiler made of it (the subgroup size it used, its statistics:
//! instructions, spills, fills, ...) is read back when the device can tell
//! ([`ComputePipeline::code`], [`PipelineCode`]).
//!
//! A lost device shows at a submission (`vkQueueSubmit2` returns
//! VK_ERROR_DEVICE_LOST) or at a completion: the completion sync_file
//! signals in error, or vkWaitForFences returns the loss. Either is
//! [`GpuError::DeviceLost`]; the pass is then free (nothing in flight) and
//! must be dropped with the device (`recovery`).

use std::os::fd::{AsRawFd, FromRawFd, IntoRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use ash::vk;
use hyprnux_camera_stack_uapi::{monotonic_ns, FenceStatus, SyncFile};
use serde::Serialize;

use crate::error::{failed, Stage};
use crate::fault::LossPoint;
use crate::kernels::Kernel;
use crate::{ComputeDevice, GpuError, SubgroupSize};

/// How the CPU learns that a dispatch is complete.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum CompletionPath {
    /// The fence exported as a sync_file, waited with `poll(POLLIN, -1)`.
    SyncFilePoll,
    /// `vkWaitForFences` with an infinite timeout.
    WaitForFences,
}

/// A submitted frame, to hand back to the pass that submitted it.
#[derive(Debug)]
#[must_use = "a submitted frame must be completed, or the pass stays busy"]
pub struct InFlight {
    pass_id: u64,
    wait: Wait,
    submitted_at: Instant,
    queue_submitted_ns: u64,
}

impl InFlight {
    /// CLOCK_MONOTONIC when `vkQueueSubmit2` returned, before the fence was
    /// exported.
    pub fn queue_submitted_ns(&self) -> u64 {
        self.queue_submitted_ns
    }

    /// The sync_file that signals when this submission completes: `None`
    /// when the fence is waited with vkWaitForFences, or had already
    /// signalled when it was exported.
    pub fn sync_file(&self) -> Option<&SyncFile> {
        match &self.wait {
            Wait::SyncFile(sync_file) => Some(sync_file),
            Wait::AlreadySignalled | Wait::Fence => None,
        }
    }
}

#[derive(Debug)]
enum Wait {
    SyncFile(SyncFile),
    /// The export returned -1: the fence had already signalled.
    AlreadySignalled,
    Fence,
}

impl Wait {
    /// What reports this completion, and so a loss at it.
    fn call(&self) -> &'static str {
        match self {
            Self::SyncFile(_) => "the completion sync_file",
            Self::AlreadySignalled => "the completion fence",
            Self::Fence => "vkWaitForFences",
        }
    }
}

/// When one submission completed.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Completed {
    /// From submit to the completion wait returning.
    pub submit_to_complete: Duration,
    /// Between the timestamps around the recorded work, when the queue has them.
    pub gpu_time_ns: Option<f64>,
    /// The fence export reported an already signalled fence.
    pub already_signalled: bool,
    /// The raw timestamps around the recorded work, when the queue has them.
    pub ticks: Option<GpuTicks>,
    /// When the completion sync_file signalled (CLOCK_MONOTONIC, as the
    /// kernel dated the fence); `None` on the vkWaitForFences path or when
    /// the fence had signalled before it was exported.
    pub signalled_ns: Option<u64>,
}

/// The two timestamps of a completed submission, in device ticks masked to
/// the queue family's valid bits: `begin` written at TOP_OF_PIPE before the
/// recorded work, `end` at COMPUTE_SHADER after it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GpuTicks {
    pub begin: u64,
    pub end: u64,
}

/// `later - earlier` for a counter of `valid_bits` bits that wraps, as a
/// signed number of ticks: exact while the two are less than half a wrap
/// apart. With no valid bits (no timestamps) there is nothing to compare: 0.
pub fn tick_difference(later: u64, earlier: u64, valid_bits: u32) -> i64 {
    if valid_bits == 0 {
        return 0;
    }
    let unused = 64 - valid_bits.min(64);
    // Shift the wrapped difference to the top and back down arithmetically:
    // the sign extension of a `valid_bits`-bit two's complement number.
    (later.wrapping_sub(earlier) << unused).cast_signed() >> unused
}

/// Identifies passes, so that a token is completed on its own pass only.
static NEXT_PASS_ID: AtomicU64 = AtomicU64::new(1);

/// A compute pipeline of `bindings` storage buffers (bindings 0..n of set 0)
/// and push constants, with one descriptor set per slot.
pub(crate) struct ComputePipeline<'d> {
    device: &'d ComputeDevice<'d>,
    shader: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    descriptor_pool: vk::DescriptorPool,
    sets: Vec<vk::DescriptorSet>,
    bindings: u32,
    code: Option<PipelineCode>,
    /// A pipeline a command buffer may have used: its drop waits for the
    /// queue. One only prepared ([`Self::prepare`]) never was.
    drain_on_drop: bool,
}

/// What the compiler made of a compute pipeline, as
/// VK_KHR_pipeline_executable_properties reports it: the subgroup size it
/// used, and the executable's integer statistics under the driver's names
/// (booleans as 0 or 1; floating-point ones are left out).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PipelineCode {
    pub subgroup_size: u32,
    pub statistics: Vec<(String, u64)>,
}

impl PipelineCode {
    /// The statistic named `name`, if the driver reports it.
    pub fn statistic(&self, name: &str) -> Option<u64> {
        self.statistics
            .iter()
            .find(|(n, _)| n == name)
            .map(|&(_, value)| value)
    }
}

impl<'d> ComputePipeline<'d> {
    /// `subgroup`, when given, is required of the compiler; every subgroup
    /// is then also required full when the device can (computeFullSubgroups).
    /// A kernel whose workgroup does not fit that size is refused.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        kernel: Kernel,
        bindings: u32,
        push_constant_bytes: u32,
        slots: usize,
        subgroup: Option<SubgroupSize>,
    ) -> Result<Self, GpuError> {
        if let Some(size) = subgroup {
            check_subgroup_fit(kernel, size.get(), device.facts().subgroups)?;
        }
        let mut this = Self {
            device,
            shader: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            sets: Vec::new(),
            bindings,
            code: None,
            drain_on_drop: true,
        };
        // A failure part-way drops `this`, which destroys what was created
        // (Vulkan ignores the null handles of what was not).
        this.create(kernel, push_constant_bytes, subgroup)?;
        this.allocate_sets(slots)?;
        this.code = this.read_code()?;
        Ok(this)
    }

    /// Compiles the pipeline [`Self::new`] would create for the same
    /// arguments through the device's pipeline cache, then destroys it: a
    /// later [`Self::new`] on this device finds its code there instead of
    /// compiling it. No descriptor set, nothing recorded, so nothing waits
    /// for the queue: another thread may run it while passes run.
    pub fn prepare(
        device: &'d ComputeDevice<'d>,
        kernel: Kernel,
        bindings: u32,
        push_constant_bytes: u32,
        subgroup: Option<SubgroupSize>,
    ) -> Result<(), GpuError> {
        if let Some(size) = subgroup {
            check_subgroup_fit(kernel, size.get(), device.facts().subgroups)?;
        }
        let mut this = Self {
            device,
            shader: vk::ShaderModule::null(),
            set_layout: vk::DescriptorSetLayout::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            descriptor_pool: vk::DescriptorPool::null(),
            sets: Vec::new(),
            bindings,
            code: None,
            drain_on_drop: false,
        };
        // Dropped here either way: what was created is destroyed.
        this.create(kernel, push_constant_bytes, subgroup)
    }

    /// What the compiler made of the pipeline; `None` when the device
    /// cannot tell.
    pub fn code(&self) -> Option<&PipelineCode> {
        self.code.as_ref()
    }

    /// The subgroup size the compiler used for the pipeline.
    pub fn compiled_subgroup_size(&self) -> Option<u32> {
        self.code.as_ref().map(|code| code.subgroup_size)
    }

    fn read_code(&self) -> Result<Option<PipelineCode>, GpuError> {
        let Some(loader) = self.device.executable_properties() else {
            return Ok(None);
        };
        let info = vk::PipelineInfoKHR::default().pipeline(self.pipeline);
        // SAFETY: the loader belongs to this device, which enabled the
        // extension and its pipelineExecutableInfo feature (the loader exists
        // only then); the pipeline was created on this device and `info`
        // lives across the call.
        let executables = unsafe { loader.get_pipeline_executable_properties(&info) }.map_err(
            failed(Stage::DeviceQuery, "vkGetPipelineExecutablePropertiesKHR"),
        )?;
        let Some((index, executable)) = (0u32..)
            .zip(&executables)
            .find(|(_, executable)| executable.stages.contains(vk::ShaderStageFlags::COMPUTE))
        else {
            return Ok(None);
        };
        let info = vk::PipelineExecutableInfoKHR::default()
            .pipeline(self.pipeline)
            .executable_index(index);
        // SAFETY: as above; the pipeline was created with
        // CAPTURE_STATISTICS (whenever the loader exists) and `index` is one
        // of its executables.
        let found = unsafe { loader.get_pipeline_executable_statistics(&info) }.map_err(failed(
            Stage::DeviceQuery,
            "vkGetPipelineExecutableStatisticsKHR",
        ))?;
        let statistics = found
            .iter()
            .filter_map(|statistic| {
                let name = statistic
                    .name_as_c_str()
                    .ok()?
                    .to_string_lossy()
                    .into_owned();
                // SAFETY: `format` names the union's member the driver wrote.
                let value = unsafe {
                    match statistic.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                            u64::from(statistic.value.b32)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                            u64::try_from(statistic.value.i64).ok()?
                        }
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => statistic.value.u64,
                        _ => return None,
                    }
                };
                Some((name, value))
            })
            .collect();
        Ok(Some(PipelineCode {
            subgroup_size: executable.subgroup_size,
            statistics,
        }))
    }

    fn raw(&self) -> &'d ash::Device {
        self.device.raw()
    }

    fn create(
        &mut self,
        kernel: Kernel,
        push_constant_bytes: u32,
        subgroup: Option<SubgroupSize>,
    ) -> Result<(), GpuError> {
        let words = kernel.words()?;
        let shader_info = vk::ShaderModuleCreateInfo::default().code(&words);
        // SAFETY: the words are SPIR-V that naga validated at build time and
        // spirv-val accepts (tests); `shader_info` lives across the call.
        self.shader = unsafe { self.raw().create_shader_module(&shader_info, None) }
            .map_err(failed(Stage::PassSetup, "vkCreateShaderModule"))?;

        let bindings: Vec<_> = (0..self.bindings)
            .map(|binding| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: the device is alive and the info lives across the call.
        self.set_layout = unsafe {
            self.raw()
                .create_descriptor_set_layout(&set_layout_info, None)
        }
        .map_err(failed(Stage::PassSetup, "vkCreateDescriptorSetLayout"))?;

        let push_range = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(push_constant_bytes)];
        let set_layouts = [self.set_layout];
        let layout_info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_range);
        // SAFETY: the set layout was created above on this device.
        self.layout = unsafe { self.raw().create_pipeline_layout(&layout_info, None) }
            .map_err(failed(Stage::PassSetup, "vkCreatePipelineLayout"))?;

        let entry = kernel.entry_point();
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(subgroup.map(SubgroupSize::get).unwrap_or_default());
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(self.shader)
            .name(&entry);
        if subgroup.is_some() {
            stage = stage.push_next(&mut required);
            if self.device.facts().subgroups.full_subgroups {
                stage = stage.flags(vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
            }
        }
        // The compiler's statistics are kept whenever the device can report
        // them (read by `read_code`).
        let flags = if self.device.executable_properties().is_some() {
            vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
        } else {
            vk::PipelineCreateFlags::empty()
        };
        let pipeline_info = [vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(self.layout)];
        // SAFETY: module and layout were created above on this device; the
        // entry point is the kernel's compute entry point (checked by
        // build.rs). A required subgroup size is chained only as a
        // `SubgroupSize` of this device (subgroup size control enabled, a
        // power of two within its range) whose fit with the kernel's
        // workgroup `check_subgroup_fit` accepted, and full subgroups are
        // required only with computeFullSubgroups enabled.
        // The device's cache (or null) is internally synchronised.
        let pipelines = unsafe {
            self.raw()
                .create_compute_pipelines(self.device.pipeline_cache(), &pipeline_info, None)
        }
        .map_err(|(_, result)| GpuError::PassSetup {
            call: "vkCreateComputePipelines",
            result,
        })?;
        self.pipeline = pipelines.first().copied().unwrap_or_default();
        Ok(())
    }

    fn allocate_sets(&mut self, slots: usize) -> Result<(), GpuError> {
        let count = u32::try_from(slots).map_err(|_| GpuError::BeyondLimit {
            what: "a ring of slots",
            value: slots as u64,
            limit: u64::from(u32::MAX),
        })?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(count * self.bindings)];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count)
            .pool_sizes(&sizes);
        // SAFETY: the device is alive and the info lives across the call.
        self.descriptor_pool = unsafe { self.raw().create_descriptor_pool(&pool_info, None) }
            .map_err(failed(Stage::PassSetup, "vkCreateDescriptorPool"))?;
        let layouts = vec![self.set_layout; slots];
        let allocate_info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        // SAFETY: pool and layout were created on this device; the pool holds
        // exactly the sets and descriptors asked for.
        self.sets = unsafe { self.raw().allocate_descriptor_sets(&allocate_info) }
            .map_err(failed(Stage::PassSetup, "vkAllocateDescriptorSets"))?;
        Ok(())
    }

    /// Points binding i of the set of `slot` at `buffers[i]` (whole range).
    /// Called before any command buffer using the set is recorded.
    pub fn bind(&self, slot: usize, buffers: &[vk::Buffer]) {
        let Some(&set) = self.sets.get(slot) else {
            return;
        };
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
            .iter()
            .map(|&buffer| {
                [vk::DescriptorBufferInfo::default()
                    .buffer(buffer)
                    .offset(0)
                    .range(vk::WHOLE_SIZE)]
            })
            .collect();
        let writes: Vec<_> = (0u32..)
            .zip(&infos)
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        // SAFETY: the set and every buffer are alive (the caller's buffers
        // outlive the pass); no command buffer using the set is pending.
        unsafe { self.raw().update_descriptor_sets(&writes, &[]) };
    }

    /// Records binding the pipeline, the set of `slot` and `push_constants`.
    ///
    /// # Safety
    ///
    /// `command_buffer` is in the recording state, on this device.
    pub unsafe fn record_bind(
        &self,
        command_buffer: vk::CommandBuffer,
        slot: usize,
        push_constants: &[u8],
    ) {
        let raw = self.raw();
        let set = self.sets.get(slot).copied().unwrap_or_default();
        // SAFETY: the caller's contract; pipeline, layout and set were created
        // on this device, and the push constants fit the layout's range.
        unsafe {
            raw.cmd_bind_pipeline(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            raw.cmd_bind_descriptor_sets(
                command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.layout,
                0,
                &[set],
                &[],
            );
            raw.cmd_push_constants(
                command_buffer,
                self.layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_constants,
            );
        }
    }
}

impl Drop for ComputePipeline<'_> {
    fn drop(&mut self) {
        if self.drain_on_drop {
            self.device.wait_queue_idle();
        }
        let raw = self.device.raw();
        // SAFETY: the queue is drained, or (prepared) no command buffer ever
        // used these objects, so none using them is pending; each is
        // destroyed once, and Vulkan ignores the null handles of objects a
        // failed construction never created.
        unsafe {
            raw.destroy_descriptor_pool(self.descriptor_pool, None);
            raw.destroy_pipeline(self.pipeline, None);
            raw.destroy_pipeline_layout(self.layout, None);
            raw.destroy_descriptor_set_layout(self.set_layout, None);
            raw.destroy_shader_module(self.shader, None);
        }
    }
}

struct Timestamps {
    pool: vk::QueryPool,
    valid_mask: u64,
    period_ns: f64,
}

/// One command buffer per slot, a fence, optional timestamps, and the
/// submit / complete cycle of one frame in flight.
pub(crate) struct Submitter<'d> {
    device: &'d ComputeDevice<'d>,
    pass_id: u64,
    command_pool: vk::CommandPool,
    command_buffers: Vec<vk::CommandBuffer>,
    fence: vk::Fence,
    timestamps: Option<Timestamps>,
    /// Timestamps the recorded work writes between the two around it.
    stage_stamps: u32,
    completion: CompletionPath,
    in_flight: bool,
    /// The binary semaphore the next submission waits on, created on the
    /// first [`Self::arm_wait`].
    wait_semaphore: vk::Semaphore,
    /// A sync_file was imported into `wait_semaphore` and the next
    /// submission waits on it.
    wait_armed: bool,
}

impl<'d> Submitter<'d> {
    pub fn new(device: &'d ComputeDevice<'d>, slots: usize) -> Result<Self, GpuError> {
        Self::with_stage_stamps(device, slots, 0)
    }

    /// A submitter whose recorded work may also write `stage_stamps`
    /// timestamps of its own, through [`Self::stage_query`].
    pub fn with_stage_stamps(
        device: &'d ComputeDevice<'d>,
        slots: usize,
        stage_stamps: u32,
    ) -> Result<Self, GpuError> {
        let completion = if device.facts().fence_sync_fd_export {
            CompletionPath::SyncFilePoll
        } else {
            CompletionPath::WaitForFences
        };
        let mut this = Self {
            device,
            pass_id: NEXT_PASS_ID.fetch_add(1, Ordering::Relaxed),
            command_pool: vk::CommandPool::null(),
            command_buffers: Vec::new(),
            fence: vk::Fence::null(),
            timestamps: None,
            stage_stamps,
            completion,
            in_flight: false,
            wait_semaphore: vk::Semaphore::null(),
            wait_armed: false,
        };
        this.create(slots)?;
        Ok(this)
    }

    fn raw(&self) -> &'d ash::Device {
        self.device.raw()
    }

    fn create(&mut self, slots: usize) -> Result<(), GpuError> {
        let facts = self.device.facts();
        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(facts.queue_family);
        // SAFETY: the device is alive and the info lives across the call.
        self.command_pool = unsafe { self.raw().create_command_pool(&pool_info, None) }
            .map_err(failed(Stage::PassSetup, "vkCreateCommandPool"))?;
        let count = u32::try_from(slots).map_err(|_| GpuError::BeyondLimit {
            what: "a ring of slots",
            value: slots as u64,
            limit: u64::from(u32::MAX),
        })?;
        let allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(count);
        // SAFETY: the pool was created on this device.
        self.command_buffers = unsafe { self.raw().allocate_command_buffers(&allocate_info) }
            .map_err(failed(Stage::PassSetup, "vkAllocateCommandBuffers"))?;

        let mut export = vk::ExportFenceCreateInfo::default()
            .handle_types(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
        let mut fence_info = vk::FenceCreateInfo::default();
        if self.completion == CompletionPath::SyncFilePoll {
            fence_info = fence_info.push_next(&mut export);
        }
        // SAFETY: the device is alive; SYNC_FD export was reported supported
        // whenever it is requested.
        self.fence = unsafe { self.raw().create_fence(&fence_info, None) }
            .map_err(failed(Stage::PassSetup, "vkCreateFence"))?;

        if facts.timestamp_valid_bits > 0 {
            let query_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2 + self.stage_stamps);
            // SAFETY: the device is alive and the info lives across the call.
            let pool = unsafe { self.raw().create_query_pool(&query_info, None) }
                .map_err(failed(Stage::PassSetup, "vkCreateQueryPool"))?;
            let valid_mask = if facts.timestamp_valid_bits >= 64 {
                u64::MAX
            } else {
                (1u64 << facts.timestamp_valid_bits) - 1
            };
            self.timestamps = Some(Timestamps {
                pool,
                valid_mask,
                period_ns: f64::from(facts.timestamp_period_ns),
            });
        }
        Ok(())
    }

    pub fn pass_id(&self) -> u64 {
        self.pass_id
    }

    /// The query pool and query that stage stamp `index` is written to by
    /// the recorded work; `None` when the queue has no timestamps or the
    /// index is beyond the submitter's stage stamps.
    pub fn stage_query(&self, index: u32) -> Option<(vk::QueryPool, u32)> {
        let timestamps = self.timestamps.as_ref()?;
        (index < self.stage_stamps).then_some((timestamps.pool, 2 + index))
    }

    /// The first `written` stage stamps of the last completed submission
    /// (at most the submitter's), masked to the valid bits; empty without
    /// timestamps. Called after [`Self::complete`] and before the next
    /// submission, on work that wrote stage stamps 0..`written`.
    pub fn stage_ticks(&self, written: u32) -> Result<Vec<u64>, GpuError> {
        let Some(timestamps) = &self.timestamps else {
            return Ok(Vec::new());
        };
        if self.in_flight {
            return Err(GpuError::FrameInFlight);
        }
        let mut ticks = vec![0u64; written.min(self.stage_stamps) as usize];
        if ticks.is_empty() {
            return Ok(ticks);
        }
        // SAFETY: the queries 2..2 + ticks.len() were written by the
        // completed submission (the recorded work writes stage stamps
        // 0..`written`, the caller's contract) and none is pending (no frame
        // in flight); the slice matches the query count and the 64-bit
        // result flag.
        unsafe {
            self.raw().get_query_pool_results(
                timestamps.pool,
                2,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .map_err(failed(Stage::Dispatch, "vkGetQueryPoolResults"))?;
        for tick in &mut ticks {
            *tick &= timestamps.valid_mask;
        }
        Ok(ticks)
    }

    pub fn completion(&self) -> CompletionPath {
        self.completion
    }

    pub fn has_timestamps(&self) -> bool {
        self.timestamps.is_some()
    }

    pub fn slots(&self) -> usize {
        self.command_buffers.len()
    }

    /// A submission of this pass has not been completed yet.
    pub fn in_flight(&self) -> bool {
        self.in_flight
    }

    /// Makes the next submission wait, on the GPU at the compute stage, for
    /// `sync_file` to signal: the sync_file becomes the temporary SYNC_FD
    /// payload of a binary semaphore, consumed by that wait. Vulkan takes
    /// the fd. Refused while a frame is in flight (its wait may still be
    /// pending on the semaphore) or a wait is already armed.
    pub fn arm_wait(&mut self, sync_file: SyncFile) -> Result<(), GpuError> {
        if self.in_flight {
            return Err(GpuError::FrameInFlight);
        }
        if self.wait_armed {
            return Err(GpuError::WaitArmed);
        }
        if self.wait_semaphore == vk::Semaphore::null() {
            let info = vk::SemaphoreCreateInfo::default();
            // SAFETY: the device is alive and the info lives across the call.
            self.wait_semaphore = unsafe { self.raw().create_semaphore(&info, None) }
                .map_err(failed(Stage::PassSetup, "vkCreateSemaphore"))?;
        }
        let fd = sync_file.into_fd();
        let import = vk::ImportSemaphoreFdInfoKHR::default()
            .semaphore(self.wait_semaphore)
            .flags(vk::SemaphoreImportFlags::TEMPORARY)
            .handle_type(vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD)
            .fd(fd.as_raw_fd());
        // SAFETY: the semaphore belongs to this device and no wait on it is
        // pending (no frame in flight, nothing armed); the fd is an open
        // sync_file, as a SYNC_FD import requires. A failed import leaves the
        // fd ours, closed when `fd` drops.
        unsafe { self.device.semaphore_fd().import_semaphore_fd(&import) }
            .map_err(failed(Stage::Dispatch, "vkImportSemaphoreFdKHR"))?;
        // A successful import owns the fd: it must not be closed here.
        let _ = fd.into_raw_fd();
        self.wait_armed = true;
        Ok(())
    }

    /// (Re-)records the command buffer of `slot`: a timestamp, what `body`
    /// records, a second timestamp. Refused while a frame is in flight.
    ///
    /// # Safety
    ///
    /// What `body` records is valid on this device, and every object it
    /// names outlives the pass's last submission of this slot.
    pub unsafe fn record(
        &mut self,
        slot: usize,
        body: impl FnOnce(&ash::Device, vk::CommandBuffer),
    ) -> Result<(), GpuError> {
        if self.in_flight {
            return Err(GpuError::FrameInFlight);
        }
        let command_buffer = self.command_buffer(slot)?;
        let raw = self.raw();
        let begin_info = vk::CommandBufferBeginInfo::default();
        // SAFETY: the command buffer comes from a pool created with
        // RESET_COMMAND_BUFFER, so beginning it resets it; it is not pending
        // (no frame in flight); the queries are reset before being written.
        unsafe {
            raw.begin_command_buffer(command_buffer, &begin_info)
                .map_err(failed(Stage::PassSetup, "vkBeginCommandBuffer"))?;
            if let Some(timestamps) = &self.timestamps {
                raw.cmd_reset_query_pool(command_buffer, timestamps.pool, 0, 2 + self.stage_stamps);
                raw.cmd_write_timestamp2(
                    command_buffer,
                    vk::PipelineStageFlags2::TOP_OF_PIPE,
                    timestamps.pool,
                    0,
                );
            }
        }
        body(raw, command_buffer);
        // SAFETY: as above; the command buffer is still recording.
        unsafe {
            if let Some(timestamps) = &self.timestamps {
                raw.cmd_write_timestamp2(
                    command_buffer,
                    vk::PipelineStageFlags2::COMPUTE_SHADER,
                    timestamps.pool,
                    1,
                );
            }
            raw.end_command_buffer(command_buffer)
                .map_err(failed(Stage::PassSetup, "vkEndCommandBuffer"))?;
        }
        Ok(())
    }

    fn command_buffer(&self, slot: usize) -> Result<vk::CommandBuffer, GpuError> {
        self.command_buffers
            .get(slot)
            .copied()
            .ok_or(GpuError::NoSuchSlot {
                slot,
                slots: self.command_buffers.len(),
            })
    }

    /// Submits the command buffer of `slot`, recorded beforehand.
    pub fn submit(&mut self, slot: usize) -> Result<InFlight, GpuError> {
        if self.in_flight {
            return Err(GpuError::FrameInFlight);
        }
        let command_buffer = self.command_buffer(slot)?;
        let command_buffers =
            [vk::CommandBufferSubmitInfo::default().command_buffer(command_buffer)];
        let waits = [vk::SemaphoreSubmitInfo::default()
            .semaphore(self.wait_semaphore)
            .stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)];
        let armed = if self.wait_armed { &waits[..] } else { &[] };
        let submit = [vk::SubmitInfo2::default()
            .wait_semaphore_infos(armed)
            .command_buffer_infos(&command_buffers)];
        let submitted_at = Instant::now();
        // SAFETY: the command buffer is recorded and not pending (one frame in
        // flight at most), and the fence is unsignalled (created so, then
        // reset by each export or wait). A wait is listed only when armed,
        // that is when the semaphore holds an imported payload.
        unsafe { self.device.submit(&submit, self.fence) }?;
        let queue_submitted_ns = monotonic_ns();
        self.in_flight = true;
        // The wait consumes the temporary payload.
        self.wait_armed = false;

        let wait = match self.completion {
            CompletionPath::WaitForFences => Wait::Fence,
            CompletionPath::SyncFilePoll => {
                let info = vk::FenceGetFdInfoKHR::default()
                    .fence(self.fence)
                    .handle_type(vk::ExternalFenceHandleTypeFlags::SYNC_FD);
                // SAFETY: the fence was created exportable as SYNC_FD and has
                // a signal operation pending. The export resets the fence, so
                // it is ready for the next submission once the fd signals.
                let fd = unsafe { self.device.fence_fd().get_fence_fd(&info) }
                    .map_err(failed(Stage::Dispatch, "vkGetFenceFdKHR"))?;
                if fd < 0 {
                    Wait::AlreadySignalled
                } else {
                    // SAFETY: a successful export returns a new sync_file fd
                    // that the caller owns.
                    Wait::SyncFile(SyncFile::from_fd(unsafe { OwnedFd::from_raw_fd(fd) }))
                }
            }
        };
        Ok(InFlight {
            pass_id: self.pass_id,
            wait,
            submitted_at,
            queue_submitted_ns,
        })
    }

    /// Waits for `in_flight`, a token of this pass, to complete.
    pub fn complete(&mut self, in_flight: InFlight) -> Result<Completed, GpuError> {
        if in_flight.pass_id != self.pass_id {
            return Err(GpuError::ForeignToken);
        }
        let already_signalled = matches!(in_flight.wait, Wait::AlreadySignalled);
        match &in_flight.wait {
            Wait::SyncFile(sync_file) => sync_file.wait()?,
            Wait::AlreadySignalled => {}
            Wait::Fence => {
                let fences = [self.fence];
                // SAFETY: the fence belongs to this device and has a pending
                // signal; u64::MAX waits without a timeout.
                unsafe { self.raw().wait_for_fences(&fences, true, u64::MAX) }
                    .map_err(failed(Stage::Dispatch, "vkWaitForFences"))?;
                // SAFETY: the fence is signalled and no longer in use.
                unsafe { self.raw().reset_fences(&fences) }
                    .map_err(failed(Stage::Dispatch, "vkResetFences"))?;
            }
        }
        let submit_to_complete = in_flight.submitted_at.elapsed();
        self.in_flight = false;
        // Read after the wait, so the dating stays out of `submit_to_complete`.
        let signalled_ns = match &in_flight.wait {
            Wait::SyncFile(sync_file) => {
                let info = sync_file.info()?;
                // The kernel signals the fence of a job the GPU lost in error.
                if let FenceStatus::Error(_) = info.status {
                    return Err(GpuError::DeviceLost {
                        call: in_flight.wait.call(),
                    });
                }
                info.signalled_at_ns()
            }
            Wait::AlreadySignalled | Wait::Fence => None,
        };
        // An injected loss stands for the result of the completion's wait.
        self.device
            .injection_point(LossPoint::Completion)
            .map_err(failed(Stage::Dispatch, in_flight.wait.call()))?;

        let (gpu_time_ns, ticks) = match &self.timestamps {
            Some(timestamps) => {
                let mut ticks = [0u64; 2];
                // SAFETY: both queries were written by the completed
                // submission; the slice matches the query count and the
                // 64-bit result flag.
                unsafe {
                    self.raw().get_query_pool_results(
                        timestamps.pool,
                        0,
                        &mut ticks,
                        vk::QueryResultFlags::TYPE_64,
                    )
                }
                .map_err(failed(Stage::Dispatch, "vkGetQueryPoolResults"))?;
                let elapsed = ticks[1].wrapping_sub(ticks[0]) & timestamps.valid_mask;
                (
                    Some(elapsed as f64 * timestamps.period_ns),
                    Some(GpuTicks {
                        begin: ticks[0] & timestamps.valid_mask,
                        end: ticks[1] & timestamps.valid_mask,
                    }),
                )
            }
            None => (None, None),
        };
        Ok(Completed {
            submit_to_complete,
            gpu_time_ns,
            already_signalled,
            ticks,
            signalled_ns,
        })
    }
}

impl Drop for Submitter<'_> {
    fn drop(&mut self) {
        self.device.wait_queue_idle();
        let raw = self.device.raw();
        // SAFETY: the queue is drained, so none of these objects is in use;
        // each is destroyed once, and Vulkan ignores the null handles of
        // objects a failed construction never created.
        unsafe {
            if !self.command_buffers.is_empty() {
                raw.free_command_buffers(self.command_pool, &self.command_buffers);
            }
            raw.destroy_command_pool(self.command_pool, None);
            raw.destroy_fence(self.fence, None);
            raw.destroy_semaphore(self.wait_semaphore, None);
            if let Some(timestamps) = &self.timestamps {
                raw.destroy_query_pool(timestamps.pool, None);
            }
        }
    }
}

/// Refuses a required subgroup `size` the workgroup of `kernel` does not fit:
/// more subgroups than the device allows in one workgroup, or, when full
/// subgroups will be required, a workgroup width that is not a multiple of
/// the size.
fn check_subgroup_fit(
    kernel: Kernel,
    size: u32,
    facts: crate::SubgroupFacts,
) -> Result<(), GpuError> {
    let refused = |reason| GpuError::SubgroupSize {
        size: u64::from(size),
        reason,
    };
    let capacity = u64::from(size) * u64::from(facts.max_compute_workgroup_subgroups);
    if kernel.invocations() > capacity {
        return Err(refused(
            "the kernel's workgroup needs more subgroups than the device allows",
        ));
    }
    if facts.full_subgroups && !kernel.workgroup_size[0].is_multiple_of(size) {
        return Err(refused(
            "full subgroups need a workgroup width that is a multiple of the size",
        ));
    }
    Ok(())
}

/// Refuses `value` above the device limit `limit`.
pub(crate) fn check_limit(what: &'static str, value: u64, limit: u32) -> Result<(), GpuError> {
    if value > u64::from(limit) {
        return Err(GpuError::BeyondLimit {
            what,
            value,
            limit: u64::from(limit),
        });
    }
    Ok(())
}

/// A buffer barrier moving `buffer` from the FOREIGN queue family to
/// `family` (acquire), for compute accesses `access`.
pub(crate) fn acquire_from_foreign(
    buffer: vk::Buffer,
    family: u32,
    access: vk::AccessFlags2,
) -> vk::BufferMemoryBarrier2<'static> {
    vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::NONE)
        .src_access_mask(vk::AccessFlags2::NONE)
        .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .dst_access_mask(access)
        .src_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
        .dst_queue_family_index(family)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE)
}

/// A buffer barrier moving `buffer` from `family` back to FOREIGN (release),
/// making the compute accesses `access` available.
pub(crate) fn release_to_foreign(
    buffer: vk::Buffer,
    family: u32,
    access: vk::AccessFlags2,
) -> vk::BufferMemoryBarrier2<'static> {
    vk::BufferMemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(access)
        .dst_stage_mask(vk::PipelineStageFlags2::NONE)
        .dst_access_mask(vk::AccessFlags2::NONE)
        .src_queue_family_index(family)
        .dst_queue_family_index(vk::QUEUE_FAMILY_FOREIGN_EXT)
        .buffer(buffer)
        .offset(0)
        .size(vk::WHOLE_SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tick_differences_survive_the_wrap() {
        let bits = 36;
        let wrap = 1u64 << bits;
        assert_eq!(tick_difference(10, 4, bits), 6);
        assert_eq!(tick_difference(4, 10, bits), -6);
        // `later` has wrapped past zero: still 8 ticks after `earlier`.
        assert_eq!(tick_difference(3, wrap - 5, bits), 8);
        assert_eq!(tick_difference(wrap - 5, 3, bits), -8);
        assert_eq!(tick_difference(7, 7, bits), 0);
        assert_eq!(tick_difference(u64::MAX, 0, 64), -1);
        assert_eq!(tick_difference(5, 1, 0), 0);
    }

    #[test]
    fn a_subgroup_size_must_fit_the_workgroup() {
        let facts = crate::SubgroupFacts {
            reported_size: 32,
            min_size: 8,
            max_size: 32,
            max_compute_workgroup_subgroups: 32,
            size_control: true,
            full_subgroups: true,
            executable_properties: true,
            arithmetic: true,
            shuffle: true,
        };
        let line_sums = crate::LINE_SUMS;
        for size in [8, 16, 32] {
            assert!(check_subgroup_fit(line_sums, size, facts).is_ok());
        }
        // 256 invocations in subgroups of 4 would need 64 subgroups.
        assert!(matches!(
            check_subgroup_fit(line_sums, 4, facts),
            Err(GpuError::SubgroupSize { size: 4, .. })
        ));
        let narrow = Kernel {
            workgroup_size: [24, 1, 1],
            ..line_sums
        };
        assert!(check_subgroup_fit(narrow, 16, facts).is_err());
        let partial = crate::SubgroupFacts {
            full_subgroups: false,
            ..facts
        };
        assert!(check_subgroup_fit(narrow, 16, partial).is_ok());
    }
}
