//! The compute device: the logical device on the physical device the adapter
//! rule chose (`adapter::choose_adapter`) or a bench named by its render
//! node ([`ComputeDevice::open`]), with the extensions the zero-copy frame
//! path needs.
//!
//! No device is ever created on an NVIDIA GPU: [`ComputeDevice::open_adapter`],
//! the one way to a device, refuses one before any device call.
//!
//! The device owns the two things every pass shares: its one queue, behind a
//! mutex because Vulkan requires queue access to be externally synchronised,
//! and the memory ledger, through which every allocation and every CPU frame
//! copy into device memory goes.
//!
//! [`ComputeDevice::calibrate`] samples the device's timestamp counter and
//! CLOCK_MONOTONIC together (VK_KHR/EXT_calibrated_timestamps), so that two
//! devices' GPU timestamps can be shown to count in one domain, and a frame's
//! GPU timestamps can be placed on the CPU's clock (`timeline`).
//!
//! Subgroup size control (core 1.3, optional) is enabled when the device has
//! it: a pipeline may then request its subgroup size
//! ([`ComputeDevice::subgroup_size`]). With VK_KHR_pipeline_executable_properties
//! the size the compiler actually chose for a pipeline can be read back.
//!
//! With the `fault-injection` feature (the S9 bench), a device loss can be
//! armed on the device ([`ComputeDevice::inject_device_loss`]); the frame
//! path then reports it at the next submission or completion as a real one
//! (`fault`). Without the feature there is no injection point.

use std::ffi::CStr;
use std::marker::PhantomData;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::sync::{Mutex, MutexGuard, PoisonError};

use ash::vk;
use serde::Serialize;

use crate::error::{failed, Stage};
#[cfg(feature = "fault-injection")]
use crate::fault::FaultInjector;
use crate::fault::LossPoint;
use crate::instance::{version_string, Adapter};
use crate::ledger::{AllocationKind, LedgerSnapshot, MemoryLedger};
use crate::{AdapterSummary, GpuError, RenderMinor, VulkanInstance, VENDOR_NVIDIA};

/// Extensions the frame path cannot run without; the adapter rule refuses a
/// device that lacks one.
pub(crate) const REQUIRED_EXTENSIONS: [&CStr; 5] = [
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::queue_family_foreign::NAME,
    ash::khr::external_fence_fd::NAME,
    ash::khr::external_semaphore_fd::NAME,
];

/// Extensions enabled when the device has them. VK_EXT_external_memory_host
/// serves the host-pointer lane (`import_host_mapping`); without it that lane
/// is refused with a typed error and the dma-buf lane remains.
/// VK_KHR_pipeline_executable_properties reads back a pipeline's subgroup
/// size; without it that size is reported unknown.
const OPTIONAL_EXTENSIONS: [&CStr; 5] = [
    ash::khr::push_descriptor::NAME,
    ash::khr::calibrated_timestamps::NAME,
    ash::ext::calibrated_timestamps::NAME,
    ash::ext::external_memory_host::NAME,
    ash::khr::pipeline_executable_properties::NAME,
];

/// A logical device with one compute queue.
pub struct ComputeDevice<'i> {
    /// The device must not outlive the instance it was created from.
    _instance: PhantomData<&'i VulkanInstance>,
    device: ash::Device,
    queue: Mutex<vk::Queue>,
    /// Every compute pipeline of the device is created through it, so a
    /// pipeline compiled once ([`crate::KernelPass::prepare`]) is not
    /// compiled again while the device lives; null when the driver refused
    /// one (each pipeline then compiled at its creation). Internally
    /// synchronised: threads may create pipelines through it at once.
    pipeline_cache: vk::PipelineCache,
    memory_fd: ash::khr::external_memory_fd::Device,
    fence_fd: ash::khr::external_fence_fd::Device,
    semaphore_fd: ash::khr::external_semaphore_fd::Device,
    memory_host: Option<ash::ext::external_memory_host::Device>,
    executable_properties: Option<ash::khr::pipeline_executable_properties::Device>,
    calibrator: Option<Calibrator>,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    ledger: MemoryLedger,
    facts: DeviceFacts,
    #[cfg(feature = "fault-injection")]
    faults: FaultInjector,
}

/// The calibrated-timestamps loader, whichever extension the device has.
enum Calibrator {
    Khr(ash::khr::calibrated_timestamps::Device),
    Ext(ash::ext::calibrated_timestamps::Device),
}

/// The device's timestamp counter and CLOCK_MONOTONIC, sampled together.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Calibration {
    /// The device counter, masked to the queue family's valid bits.
    pub device_ticks: u64,
    /// CLOCK_MONOTONIC, in nanoseconds.
    pub monotonic_ns: u64,
    /// The driver's bound on how far apart the two samples were taken, in
    /// nanoseconds.
    pub max_deviation_ns: u64,
}

/// What the device was opened with, for reports.
#[derive(Debug, Clone, Serialize)]
pub struct DeviceFacts {
    pub adapter: AdapterSummary,
    pub driver_version: u32,
    pub queue_family: u32,
    pub queue_family_flags: Vec<String>,
    pub enabled_extensions: Vec<String>,
    /// A fence created with VkExportFenceCreateInfo(SYNC_FD) can be exported.
    pub fence_sync_fd_export: bool,
    /// Valid bits of the queue family's timestamps; 0 means no timestamps.
    pub timestamp_valid_bits: u32,
    pub timestamp_period_ns: f32,
    /// minImportedHostPointerAlignment, when VK_EXT_external_memory_host is
    /// enabled.
    pub host_pointer_alignment: Option<u64>,
    pub subgroups: SubgroupFacts,
}

/// What the device offers for a compute pipeline's subgroup size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct SubgroupFacts {
    /// `subgroupSize` (VkPhysicalDeviceVulkan11Properties): the size the
    /// device reports. A pipeline that requests none may still be compiled
    /// at another size; [`SubgroupFacts::executable_properties`] tells
    /// whether that size can be read back.
    pub reported_size: u32,
    pub min_size: u32,
    pub max_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    /// subgroupSizeControl is enabled and COMPUTE is among the
    /// requiredSubgroupSizeStages: a compute pipeline can request its size.
    pub size_control: bool,
    /// computeFullSubgroups is enabled: a compute pipeline can require
    /// every subgroup to be full.
    pub full_subgroups: bool,
    /// VK_KHR_pipeline_executable_properties is enabled with its
    /// pipelineExecutableInfo feature: a pipeline's compiled subgroup size
    /// can be read.
    pub executable_properties: bool,
    /// Compute shaders have the basic and arithmetic subgroup operations
    /// (subgroupSupportedStages and subgroupSupportedOperations of
    /// VkPhysicalDeviceVulkan11Properties): `subgroupAdd`, `subgroupMax`
    /// and the subgroup built-ins.
    pub arithmetic: bool,
    /// Compute shaders have the subgroup shuffle operations (SHUFFLE in
    /// subgroupSupportedOperations): `subgroupShuffleXor`.
    pub shuffle: bool,
}

/// A subgroup size a compute pipeline of this device may request: a power of
/// two between the device's minimum and maximum, on a device with subgroup
/// size control. Made by [`ComputeDevice::subgroup_size`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct SubgroupSize(u32);

impl SubgroupSize {
    pub fn get(self) -> u32 {
        self.0
    }
}

impl<'i> ComputeDevice<'i> {
    /// Opens the device whose DRM render minor is `render_minor`, with no
    /// trial: the benches' way, which names its node. An NVIDIA device is
    /// refused before any device is created on it.
    pub fn open(instance: &'i VulkanInstance, render_minor: RenderMinor) -> Result<Self, GpuError> {
        Self::open_adapter(instance, instance.find_adapter(render_minor)?)
    }

    /// Creates the logical device on `adapter`; the one call that does. An
    /// NVIDIA device is refused first, before any call on it.
    pub(crate) fn open_adapter(
        instance: &'i VulkanInstance,
        adapter: Adapter,
    ) -> Result<Self, GpuError> {
        if adapter.summary.vendor_id == VENDOR_NVIDIA {
            return Err(GpuError::NvidiaRefused {
                device: adapter.summary.name,
            });
        }
        let raw = instance.raw();
        let device_name = adapter.summary.name.clone();
        if adapter.properties.api_version < vk::API_VERSION_1_3 {
            return Err(GpuError::DeviceTooOld {
                device: device_name,
                version: version_string(adapter.properties.api_version),
            });
        }
        let missing: Vec<String> = REQUIRED_EXTENSIONS
            .iter()
            .filter(|name| !adapter.has_extension(name))
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        if !missing.is_empty() {
            return Err(GpuError::MissingExtensions {
                device: device_name,
                missing,
            });
        }
        let enabled: Vec<&CStr> = REQUIRED_EXTENSIONS
            .iter()
            .chain(OPTIONAL_EXTENSIONS.iter())
            .filter(|name| adapter.has_extension(name))
            .copied()
            .collect();
        // The extension is enabled whenever the device lists it; its query is
        // used only when the feature it needs is there too.
        let has_memory_host = adapter.has_extension(ash::ext::external_memory_host::NAME);
        // Calibration is offered only when the device counter can be sampled
        // with CLOCK_MONOTONIC, the clock of sync_file signal times.
        let calibrateable =
            crate::probe::calibrateable_domains(instance, &adapter)?.is_some_and(|domains| {
                domains.contains(&vk::TimeDomainKHR::DEVICE)
                    && domains.contains(&vk::TimeDomainKHR::CLOCK_MONOTONIC)
            });
        let calibration_khr = adapter.has_extension(ash::khr::calibrated_timestamps::NAME);
        let has_executable_extension =
            adapter.has_extension(ash::khr::pipeline_executable_properties::NAME);

        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut executable_features =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default();
        let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut features13);
        if has_executable_extension {
            features2 = features2.push_next(&mut executable_features);
        }
        // SAFETY: the physical device belongs to the live instance; the chain
        // holds a core 1.3 structure (the device reports 1.3 or later) and,
        // only when the device has its extension, the executable-properties
        // features structure.
        unsafe { raw.get_physical_device_features2(adapter.physical, &mut features2) };
        let robust_buffer_access = features2.features.robust_buffer_access == vk::TRUE;
        let has_executable_properties =
            has_executable_extension && executable_features.pipeline_executable_info == vk::TRUE;
        if features13.synchronization2 == vk::FALSE {
            return Err(GpuError::MissingFeature {
                device: device_name,
                feature: "synchronization2",
            });
        }
        // The kernels index storage buffers without a clamp of their own
        // (hyprnux-camera-stack-kernel-build): robust buffer access is what
        // keeps every such access inside its buffer, so a device without it
        // is refused.
        if !robust_buffer_access {
            return Err(GpuError::MissingFeature {
                device: device_name,
                feature: "robustBufferAccess",
            });
        }

        let mut vulkan11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut vulkan13 = vk::PhysicalDeviceVulkan13Properties::default();
        {
            let mut properties2 = vk::PhysicalDeviceProperties2::default()
                .push_next(&mut vulkan11)
                .push_next(&mut vulkan13);
            // SAFETY: the physical device belongs to the live instance and
            // reports 1.3 or later, so both core structures may be chained.
            unsafe { raw.get_physical_device_properties2(adapter.physical, &mut properties2) };
        }
        let size_control = features13.subgroup_size_control == vk::TRUE
            && vulkan13
                .required_subgroup_size_stages
                .contains(vk::ShaderStageFlags::COMPUTE);
        let full_subgroups = features13.compute_full_subgroups == vk::TRUE;
        let compute_subgroups = vulkan11
            .subgroup_supported_stages
            .contains(vk::ShaderStageFlags::COMPUTE);
        let subgroups = SubgroupFacts {
            reported_size: vulkan11.subgroup_size,
            min_size: vulkan13.min_subgroup_size,
            max_size: vulkan13.max_subgroup_size,
            max_compute_workgroup_subgroups: vulkan13.max_compute_workgroup_subgroups,
            size_control,
            full_subgroups,
            executable_properties: has_executable_properties,
            arithmetic: compute_subgroups
                && vulkan11.subgroup_supported_operations.contains(
                    vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC,
                ),
            shuffle: compute_subgroups
                && vulkan11
                    .subgroup_supported_operations
                    .contains(vk::SubgroupFeatureFlags::SHUFFLE),
        };

        let host_pointer_alignment = has_memory_host.then(|| {
            let mut host = vk::PhysicalDeviceExternalMemoryHostPropertiesEXT::default();
            let mut properties2 = vk::PhysicalDeviceProperties2::default().push_next(&mut host);
            // SAFETY: the physical device belongs to the live instance and has
            // the extension whose structure is chained.
            unsafe { raw.get_physical_device_properties2(adapter.physical, &mut properties2) };
            host.min_imported_host_pointer_alignment
        });

        // SAFETY: the physical device belongs to the live instance.
        let families = unsafe { raw.get_physical_device_queue_family_properties(adapter.physical) };
        let (queue_family, family) = families
            .iter()
            .enumerate()
            .find(|(_, family)| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .ok_or(GpuError::NoComputeQueue {
                device: device_name.clone(),
            })?;
        let queue_family = u32::try_from(queue_family).map_err(|_| GpuError::NoComputeQueue {
            device: device_name.clone(),
        })?;

        let priorities = [1.0f32];
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family)
            .queue_priorities(&priorities)];
        let extension_pointers: Vec<*const std::ffi::c_char> =
            enabled.iter().map(|name| name.as_ptr()).collect();
        let mut enable13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .subgroup_size_control(features13.subgroup_size_control == vk::TRUE)
            .compute_full_subgroups(full_subgroups);
        let mut enable_executable =
            vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR::default()
                .pipeline_executable_info(true);
        let core_features = vk::PhysicalDeviceFeatures::default().robust_buffer_access(true);
        let mut create_info = vk::DeviceCreateInfo::default()
            .enabled_features(&core_features)
            .queue_create_infos(&queue_info)
            .enabled_extension_names(&extension_pointers)
            .push_next(&mut enable13);
        if has_executable_properties {
            create_info = create_info.push_next(&mut enable_executable);
        }
        // SAFETY: every pointer in `create_info` refers to locals alive for
        // the call; the extensions are all advertised by this device, and
        // each feature enabled was reported supported above (the
        // executable-properties structure is chained only with its extension
        // and feature).
        let device = unsafe { raw.create_device(adapter.physical, &create_info, None) }
            .map_err(failed(Stage::DeviceOpen, "vkCreateDevice"))?;
        // SAFETY: the family was created with one queue, index 0.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // A cache the driver refuses leaves every pipeline compiled at its
        // creation, as with none.
        // SAFETY: the device is alive and the info lives across the call;
        // the cache is destroyed before the device (Drop).
        let pipeline_cache =
            unsafe { device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None) }
                .unwrap_or_default();

        let fence_sync_fd_export = crate::probe::fence_properties(
            instance,
            adapter.physical,
            vk::ExternalFenceHandleTypeFlags::SYNC_FD,
        )
        .external_fence_features
        .contains(vk::ExternalFenceFeatureFlags::EXPORTABLE);
        // SAFETY: the physical device belongs to the live instance.
        let memory_properties =
            unsafe { raw.get_physical_device_memory_properties(adapter.physical) };
        let facts = DeviceFacts {
            adapter: adapter.summary,
            driver_version: adapter.properties.driver_version,
            queue_family,
            queue_family_flags: crate::flag_names(family.queue_flags),
            enabled_extensions: enabled
                .iter()
                .map(|name| name.to_string_lossy().into_owned())
                .collect(),
            fence_sync_fd_export,
            timestamp_valid_bits: family.timestamp_valid_bits,
            timestamp_period_ns: adapter.properties.limits.timestamp_period,
            host_pointer_alignment,
            subgroups,
        };
        Ok(Self {
            _instance: PhantomData,
            memory_fd: ash::khr::external_memory_fd::Device::new(raw, &device),
            fence_fd: ash::khr::external_fence_fd::Device::new(raw, &device),
            semaphore_fd: ash::khr::external_semaphore_fd::Device::new(raw, &device),
            memory_host: has_memory_host
                .then(|| ash::ext::external_memory_host::Device::new(raw, &device)),
            executable_properties: has_executable_properties
                .then(|| ash::khr::pipeline_executable_properties::Device::new(raw, &device)),
            calibrator: calibrateable.then(|| {
                if calibration_khr {
                    Calibrator::Khr(ash::khr::calibrated_timestamps::Device::new(raw, &device))
                } else {
                    Calibrator::Ext(ash::ext::calibrated_timestamps::Device::new(raw, &device))
                }
            }),
            device,
            queue: Mutex::new(queue),
            pipeline_cache,
            memory_properties,
            limits: adapter.properties.limits,
            ledger: MemoryLedger::default(),
            facts,
            #[cfg(feature = "fault-injection")]
            faults: FaultInjector::default(),
        })
    }

    /// What the device was opened with.
    pub fn facts(&self) -> &DeviceFacts {
        &self.facts
    }

    /// `size` as a subgroup size a compute pipeline of this device may
    /// request: refused without subgroup size control, or when it is not a
    /// power of two between the device's minimum and maximum.
    pub fn subgroup_size(&self, size: u32) -> Result<SubgroupSize, GpuError> {
        let facts = &self.facts.subgroups;
        let refused = |reason| GpuError::SubgroupSize {
            size: u64::from(size),
            reason,
        };
        if !facts.size_control {
            return Err(refused(
                "the device has no subgroup size control for compute",
            ));
        }
        if !size.is_power_of_two() {
            return Err(refused("a subgroup size is a power of two"));
        }
        if size < facts.min_size || size > facts.max_size {
            return Err(refused(
                "it is outside the device's minimum and maximum subgroup sizes",
            ));
        }
        Ok(SubgroupSize(size))
    }

    /// Samples the device's timestamp counter and CLOCK_MONOTONIC together.
    /// Refused when the device has no calibrated timestamps for that pair.
    pub fn calibrate(&self) -> Result<Calibration, GpuError> {
        let refused = || GpuError::NoCalibratedTimestamps {
            device: self.facts.adapter.name.clone(),
        };
        let calibrator = self.calibrator.as_ref().ok_or_else(refused)?;
        if self.facts.timestamp_valid_bits == 0 {
            return Err(refused());
        }
        let infos = [
            vk::CalibratedTimestampInfoKHR::default().time_domain(vk::TimeDomainKHR::DEVICE),
            vk::CalibratedTimestampInfoKHR::default()
                .time_domain(vk::TimeDomainKHR::CLOCK_MONOTONIC),
        ];
        let sampled = match calibrator {
            // SAFETY: the loader belongs to this live device, which enabled
            // the extension, and both domains were reported calibrateable
            // (checked when the device was opened); `infos` lives across the
            // call.
            Calibrator::Khr(loader) => unsafe { loader.get_calibrated_timestamps(&infos) },
            // SAFETY: as above, through the EXT loader.
            Calibrator::Ext(loader) => unsafe { loader.get_calibrated_timestamps(&infos) },
        };
        let (samples, max_deviation_ns) =
            sampled.map_err(failed(Stage::DeviceQuery, "vkGetCalibratedTimestamps"))?;
        let [device_ticks, monotonic_ns] = samples[..] else {
            return Err(refused());
        };
        let bits = self.facts.timestamp_valid_bits;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        Ok(Calibration {
            device_ticks: device_ticks & mask,
            monotonic_ns,
            max_deviation_ns,
        })
    }

    /// Every allocation made on this device so far, by kind.
    pub fn ledger(&self) -> LedgerSnapshot {
        self.ledger.snapshot()
    }

    /// Arms a device loss at `point`: the next submission on this device, or
    /// the next completion once its wait returns, reports
    /// VK_ERROR_DEVICE_LOST, and every later one does too, as on a really
    /// lost device. Refused while a loss is armed and once the device is lost.
    #[cfg(feature = "fault-injection")]
    pub fn inject_device_loss(&self, point: LossPoint) -> Result<(), GpuError> {
        self.faults.arm(point)
    }

    /// Where an injected loss struck this device, once one has.
    #[cfg(feature = "fault-injection")]
    pub fn injected_loss(&self) -> Option<LossPoint> {
        self.faults.struck()
    }

    /// The frame path at `point`: VK_ERROR_DEVICE_LOST when an injected loss
    /// strikes here or struck before, for the caller to map as the result of
    /// the call it stands for.
    #[cfg(feature = "fault-injection")]
    pub(crate) fn injection_point(&self, point: LossPoint) -> Result<(), vk::Result> {
        self.faults.strike(point)
    }

    /// The frame path at `point`, without the `fault-injection` feature:
    /// nothing is ever injected.
    #[cfg(not(feature = "fault-injection"))]
    pub(crate) fn injection_point(&self, _point: LossPoint) -> Result<(), vk::Result> {
        Ok(())
    }

    /// The memory types a dma-buf fd can be imported into
    /// (`vkGetMemoryFdPropertiesKHR` with DMA_BUF_EXT), as a bit mask.
    pub fn dma_buf_memory_type_bits(&self, dma_buf: BorrowedFd<'_>) -> Result<u32, GpuError> {
        let mut properties = vk::MemoryFdPropertiesKHR::default();
        // SAFETY: the query only reads the fd, which stays open for the call
        // (the borrow), and takes no ownership of it.
        unsafe {
            self.memory_fd.get_memory_fd_properties(
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                dma_buf.as_raw_fd(),
                &mut properties,
            )
        }
        .map_err(failed(Stage::DeviceQuery, "vkGetMemoryFdPropertiesKHR"))?;
        Ok(properties.memory_type_bits)
    }

    /// The one call of the crate that allocates device memory: every
    /// allocation is entered in the ledger with its kind and size.
    ///
    /// # Safety
    ///
    /// `info` and its chain are valid for `vkAllocateMemory` on this device
    /// (an import chain names a live handle of the size given).
    pub(crate) unsafe fn allocate(
        &self,
        info: &vk::MemoryAllocateInfo<'_>,
        kind: AllocationKind,
    ) -> Result<vk::DeviceMemory, vk::Result> {
        // SAFETY: the caller's contract.
        let memory = unsafe { self.device.allocate_memory(info, None) }?;
        self.ledger.allocated(kind, info.allocation_size);
        Ok(memory)
    }

    /// Enters in the ledger one frame of `bytes` copied by the CPU into
    /// memory of this device (the L1 lane's `FrameCopyBuffer`).
    pub(crate) fn count_frame_copy(&self, bytes: u64) {
        self.ledger.frame_copied(bytes);
    }

    /// Frees memory from [`Self::allocate`] and enters it in the ledger.
    ///
    /// # Safety
    ///
    /// `memory` came from [`Self::allocate`] with `kind`, is freed once, and
    /// no pending command uses it.
    pub(crate) unsafe fn free(&self, memory: vk::DeviceMemory, kind: AllocationKind) {
        if memory == vk::DeviceMemory::null() {
            return;
        }
        // SAFETY: the caller's contract.
        unsafe { self.device.free_memory(memory, None) };
        self.ledger.freed(kind);
    }

    /// Submits to the device's queue, holding its lock for the call.
    ///
    /// # Safety
    ///
    /// The submissions are valid for `vkQueueSubmit2` on this device: their
    /// command buffers are recorded and not pending, and `fence` is unsignalled
    /// with no other pending signal.
    pub(crate) unsafe fn submit(
        &self,
        submits: &[vk::SubmitInfo2<'_>],
        fence: vk::Fence,
    ) -> Result<(), GpuError> {
        let queue = self.lock_queue();
        // An injected loss stands for this call's result: it is not made.
        let submitted = self.injection_point(LossPoint::Submit).and_then(|()| {
            // SAFETY: the caller's contract; the lock gives the external
            // synchronisation Vulkan requires on the queue.
            unsafe { self.device.queue_submit2(*queue, submits, fence) }
        });
        submitted.map_err(failed(Stage::Dispatch, "vkQueueSubmit2"))
    }

    /// Waits for the queue to drain, holding its lock; a failure (device
    /// lost) is ignored, since a pass being dropped can do nothing better.
    pub(crate) fn wait_queue_idle(&self) {
        let queue = self.lock_queue();
        // SAFETY: the queue belongs to this device and the lock gives the
        // external synchronisation Vulkan requires.
        let _ = unsafe { self.device.queue_wait_idle(*queue) };
    }

    fn lock_queue(&self) -> MutexGuard<'_, vk::Queue> {
        // The guarded value is a handle; a panic while it was held leaves it
        // valid.
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn raw(&self) -> &ash::Device {
        &self.device
    }

    /// The cache every compute pipeline is created through (null: none).
    pub(crate) fn pipeline_cache(&self) -> vk::PipelineCache {
        self.pipeline_cache
    }

    /// The bytes the pipeline cache's data holds (the pipelines compiled
    /// on this device so far; 0 without a cache): host memory the driver
    /// keeps until the device closes.
    pub fn pipeline_cache_bytes(&self) -> u64 {
        if self.pipeline_cache == vk::PipelineCache::null() {
            return 0;
        }
        let mut size = 0usize;
        // SAFETY: the cache belongs to this device and is internally
        // synchronised; a null data pointer asks for the size alone.
        let result = unsafe {
            (self.device.fp_v1_0().get_pipeline_cache_data)(
                self.device.handle(),
                self.pipeline_cache,
                &mut size,
                std::ptr::null_mut(),
            )
        };
        if result == vk::Result::SUCCESS {
            size as u64
        } else {
            0
        }
    }

    pub(crate) fn fence_fd(&self) -> &ash::khr::external_fence_fd::Device {
        &self.fence_fd
    }

    pub(crate) fn semaphore_fd(&self) -> &ash::khr::external_semaphore_fd::Device {
        &self.semaphore_fd
    }

    pub(crate) fn memory_host(&self) -> Option<&ash::ext::external_memory_host::Device> {
        self.memory_host.as_ref()
    }

    pub(crate) fn executable_properties(
        &self,
    ) -> Option<&ash::khr::pipeline_executable_properties::Device> {
        self.executable_properties.as_ref()
    }

    pub(crate) fn limits(&self) -> &vk::PhysicalDeviceLimits {
        &self.limits
    }

    /// The flags of memory type `index`.
    pub(crate) fn memory_type_flags(&self, index: u32) -> vk::MemoryPropertyFlags {
        self.memory_properties
            .memory_types_as_slice()
            .get(index as usize)
            .map(|memory_type| memory_type.property_flags)
            .unwrap_or_default()
    }

    /// The first memory type in `type_bits` that has all of `wanted`, trying
    /// each entry of `preferences` in order.
    pub(crate) fn memory_type(
        &self,
        type_bits: u32,
        preferences: &[vk::MemoryPropertyFlags],
    ) -> Option<u32> {
        let types = self.memory_properties.memory_types_as_slice();
        preferences.iter().find_map(|wanted| {
            (0u32..)
                .zip(types)
                .find(|(index, memory_type)| {
                    type_bits & (1 << index) != 0 && memory_type.property_flags.contains(*wanted)
                })
                .map(|(index, _)| index)
        })
    }

    /// The heap of memory type `index`.
    pub(crate) fn memory_type_heap(&self, index: u32) -> u32 {
        self.memory_properties
            .memory_types_as_slice()
            .get(index as usize)
            .map(|memory_type| memory_type.heap_index)
            .unwrap_or_default()
    }
}

impl Drop for ComputeDevice<'_> {
    fn drop(&mut self) {
        // SAFETY: every object created on the device borrows it, so all are
        // destroyed by now, and no pipeline is being created through the
        // cache (its own, destroyed once, null ignored); waiting for idle
        // first covers work still queued. A failed wait leaves nothing
        // better to do than destroy the device.
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            self.device.destroy_device(None);
        }
    }
}
