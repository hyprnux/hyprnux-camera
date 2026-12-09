//! The S0 probe: what every Vulkan device offers the zero-copy frame path,
//! read without creating a device, plus one real import on the target render
//! node.
//!
//! Only the device whose DRM render minor is the target gets a logical
//! device, and `ComputeDevice::open_adapter` refuses an NVIDIA one before
//! creating anything. Every other device is described through instance-level queries.
//! On the target, a sealed memfd of one frame is turned into a udmabuf and
//! really imported as a storage buffer; the verdict gates on that import, not
//! only on the advertised capability. The runtime power state of every render
//! node is recorded before the instance is created and after it is destroyed,
//! so a probe that wakes a discrete GPU says so.

use std::collections::BTreeMap;
use std::ffi::CStr;
use std::os::fd::AsFd;
use std::path::Path;

use ash::vk;
use hyprnux_camera_stack_uapi::{SealedMemfd, UdmabufDevice};
use serde::Serialize;

use crate::error::{failed, Stage};
use crate::instance::{version_string, Adapter};
use crate::sysfs::{render_node_power, RenderNodePower};
use crate::{
    AdapterSummary, ComputeDevice, DeviceFacts, GpuError, ImportFacts, ImportMemoryType,
    RenderMinor, VulkanInstance, VENDOR_INTEL, VENDOR_NVIDIA,
};

/// Device extensions whose presence the probe records.
const PROBED_EXTENSIONS: [&CStr; 12] = [
    ash::khr::external_memory_fd::NAME,
    ash::ext::external_memory_dma_buf::NAME,
    ash::ext::external_memory_host::NAME,
    ash::ext::queue_family_foreign::NAME,
    ash::khr::external_fence_fd::NAME,
    ash::khr::external_semaphore_fd::NAME,
    ash::ext::image_drm_format_modifier::NAME,
    ash::ext::physical_device_drm::NAME,
    ash::ext::pci_bus_info::NAME,
    ash::khr::push_descriptor::NAME,
    ash::khr::calibrated_timestamps::NAME,
    ash::ext::calibrated_timestamps::NAME,
];

/// Formats whose DRM format modifiers the probe lists.
const MODIFIER_FORMATS: [vk::Format; 4] = [
    vk::Format::R8_UNORM,
    vk::Format::R16_UNORM,
    vk::Format::R8G8_UNORM,
    vk::Format::G8_B8R8_2PLANE_420_UNORM,
];

/// What the probe looks at.
#[derive(Debug, Clone, Copy)]
pub struct ProbeConfig<'a> {
    /// The render minor of the device to open (128 for `renderD128`).
    pub render_minor: RenderMinor,
    /// The udmabuf device node.
    pub udmabuf_device: &'a Path,
    /// The size of the sealed memfd behind the trial udmabuf.
    pub udmabuf_bytes: u64,
    /// Where sysfs lists DRM devices.
    pub drm_class_dir: &'a Path,
}

/// Everything the probe found.
#[derive(Debug, Clone, Serialize)]
pub struct ProbeReport {
    pub loader_version: String,
    pub target_render_minor: RenderMinor,
    pub power_before: Vec<RenderNodePower>,
    pub devices: Vec<DeviceReport>,
    pub import_check: ImportCheck,
    pub power_after: Vec<RenderNodePower>,
    pub verdict: Verdict,
}

/// One physical device, from instance-level queries only.
#[derive(Debug, Clone, Serialize)]
pub struct DeviceReport {
    pub adapter: AdapterSummary,
    pub device_type: String,
    pub driver: DriverReport,
    pub queue_families: Vec<QueueFamilyReport>,
    pub memory_heaps: Vec<MemoryHeapReport>,
    pub memory_types: Vec<MemoryTypeReport>,
    pub limits: LimitsReport,
    /// Presence of each probed device extension.
    pub extensions: BTreeMap<String, bool>,
    pub external_buffers: Vec<ExternalHandleReport>,
    pub external_fences: Vec<ExternalHandleReport>,
    pub external_semaphores: Vec<ExternalHandleReport>,
    /// `None` when VK_EXT_image_drm_format_modifier is absent.
    pub drm_format_modifiers: Option<Vec<FormatModifiers>>,
    /// `None` when neither calibrated-timestamps extension is present.
    pub calibrateable_time_domains: Option<Vec<String>>,
    /// `None` when VK_KHR_push_descriptor is absent.
    pub max_push_descriptors: Option<u32>,
}

/// The driver's identity and version.
#[derive(Debug, Clone, Serialize)]
pub struct DriverReport {
    /// From VkPhysicalDeviceVulkan12Properties; `None` below Vulkan 1.3.
    pub id: Option<String>,
    pub name: Option<String>,
    pub info: Option<String>,
    pub conformance_version: Option<String>,
    /// `driverVersion` as reported.
    pub version_raw: u32,
    /// `driverVersion` decoded with the vendor's scheme (NVIDIA packs
    /// 10.8.8.6 bits; others use the Vulkan encoding).
    pub version: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct QueueFamilyReport {
    pub index: u32,
    pub flags: Vec<String>,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryHeapReport {
    pub index: u32,
    pub size_bytes: u64,
    pub flags: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MemoryTypeReport {
    pub index: u32,
    pub heap_index: u32,
    pub flags: Vec<String>,
}

/// The limits the line-sums kernel and its timing depend on.
#[derive(Debug, Clone, Serialize)]
pub struct LimitsReport {
    pub max_compute_shared_memory_size: u32,
    pub max_push_constants_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_storage_buffer_range: u32,
    pub min_storage_buffer_offset_alignment: u64,
    pub non_coherent_atom_size: u64,
    pub min_memory_map_alignment: usize,
    pub timestamp_period_ns: f32,
    pub timestamp_compute_and_graphics: bool,
    /// Of the first queue family with COMPUTE; `None` when there is none.
    pub compute_family_timestamp_valid_bits: Option<u32>,
    /// From VkPhysicalDeviceVulkan11/13Properties; `None` below Vulkan 1.3.
    pub subgroup_size: Option<u32>,
    pub min_subgroup_size: Option<u32>,
    pub max_subgroup_size: Option<u32>,
}

/// The external-handle properties of one handle type.
#[derive(Debug, Clone, Serialize)]
pub struct ExternalHandleReport {
    pub handle_type: String,
    /// The usage queried (buffers only).
    pub usage: Option<Vec<String>>,
    /// `false` when the extension defining the handle type is absent, in
    /// which case nothing was queried.
    pub queried: bool,
    pub features: Vec<String>,
    pub export_from_imported: Vec<String>,
    pub compatible: Vec<String>,
    /// The handle type and feature flags as raw bits, which the verdict
    /// tests (the strings above are for people).
    #[serde(skip)]
    pub(crate) handle_bits: u32,
    #[serde(skip)]
    pub(crate) feature_bits: u32,
}

/// The DRM format modifiers of one format (VkDrmFormatModifierPropertiesList2EXT).
#[derive(Debug, Clone, Serialize)]
pub struct FormatModifiers {
    pub format: String,
    pub modifiers: Vec<ModifierReport>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModifierReport {
    /// The 64-bit modifier, as hexadecimal.
    pub modifier: String,
    pub plane_count: u32,
    pub tiling_features: Vec<String>,
}

/// The real import check on the target render node.
#[derive(Debug, Clone, Serialize)]
pub struct ImportCheck {
    pub render_minor: RenderMinor,
    pub device: Option<DeviceFacts>,
    pub memfd_bytes: u64,
    pub memfd_seals: Option<Vec<String>>,
    pub dma_buf_bytes: Option<u64>,
    /// `vkGetMemoryFdPropertiesKHR(DMA_BUF_EXT)` on the udmabuf.
    pub memory_type_bits: Option<u32>,
    /// The memory types those bits name, with their flags.
    pub memory_types: Vec<MemoryTypeReport>,
    /// The import of the udmabuf as a storage buffer, when it succeeded.
    pub import: Option<ImportFacts>,
    /// Why the check stopped, when it did.
    pub error: Option<String>,
}

/// One named check of the verdict.
#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub name: &'static str,
    pub passed: bool,
    /// Whether the verdict depends on it; the others are recorded facts.
    pub gating: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Verdict {
    pub pass: bool,
    pub checks: Vec<Check>,
}

/// Runs the S0 probe.
pub fn run_probe(config: &ProbeConfig<'_>) -> Result<ProbeReport, GpuError> {
    let power_before = read_power(config.drm_class_dir)?;
    let (loader_version, devices, import_check) = {
        let instance = VulkanInstance::new()?;
        let adapters = instance.adapters()?;
        let devices = adapters
            .iter()
            .map(|adapter| describe(&instance, adapter))
            .collect::<Result<Vec<_>, _>>()?;
        let target = devices
            .iter()
            .find(|device| device.adapter.render_minor == Some(config.render_minor));
        let import_check = check_import(&instance, target.is_some(), config);
        (instance.loader_version(), devices, import_check)
    };
    let power_after = read_power(config.drm_class_dir)?;
    let verdict = verdict(config.render_minor, &devices, &import_check);
    Ok(ProbeReport {
        loader_version,
        target_render_minor: config.render_minor,
        power_before,
        devices,
        import_check,
        power_after,
        verdict,
    })
}

fn read_power(drm_class_dir: &Path) -> Result<Vec<RenderNodePower>, GpuError> {
    render_node_power(drm_class_dir).map_err(|source| GpuError::Sysfs {
        path: drm_class_dir.to_path_buf(),
        source,
    })
}

/// `driverVersion` decoded with the vendor's scheme.
pub fn driver_version_string(vendor_id: u32, version: u32) -> String {
    if vendor_id == VENDOR_NVIDIA {
        format!(
            "{}.{}.{}.{}",
            version >> 22,
            (version >> 14) & 0xFF,
            (version >> 6) & 0xFF,
            version & 0x3F
        )
    } else {
        version_string(version)
    }
}

fn describe(instance: &VulkanInstance, adapter: &Adapter) -> Result<DeviceReport, GpuError> {
    let raw = instance.raw();
    let physical = adapter.physical;
    let properties = &adapter.properties;
    let has_1_3 = properties.api_version >= vk::API_VERSION_1_3;

    let mut vulkan11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut vulkan13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut push_descriptor = vk::PhysicalDevicePushDescriptorPropertiesKHR::default();
    let has_push_descriptor = adapter.has_extension(ash::khr::push_descriptor::NAME);
    {
        let mut properties2 = vk::PhysicalDeviceProperties2::default();
        // Only structures the device knows may be chained: the core ones of
        // its version, and those of extensions it has.
        if has_1_3 {
            properties2 = properties2
                .push_next(&mut vulkan11)
                .push_next(&mut vulkan13);
        }
        if has_push_descriptor {
            properties2 = properties2.push_next(&mut push_descriptor);
        }
        // SAFETY: the physical device belongs to the live instance and the
        // chain holds only structures the device supports.
        unsafe { raw.get_physical_device_properties2(physical, &mut properties2) };
    }

    let driver = driver_report(instance, adapter);

    // SAFETY: the physical device belongs to the live instance.
    let families = unsafe { raw.get_physical_device_queue_family_properties(physical) };
    let queue_families: Vec<QueueFamilyReport> = (0u32..)
        .zip(&families)
        .map(|(index, family)| QueueFamilyReport {
            index,
            flags: crate::flag_names(family.queue_flags),
            queue_count: family.queue_count,
            timestamp_valid_bits: family.timestamp_valid_bits,
        })
        .collect();

    // SAFETY: the physical device belongs to the live instance.
    let memory = unsafe { raw.get_physical_device_memory_properties(physical) };
    let memory_heaps = (0u32..)
        .zip(memory.memory_heaps_as_slice())
        .map(|(index, heap)| MemoryHeapReport {
            index,
            size_bytes: heap.size,
            flags: crate::flag_names(heap.flags),
        })
        .collect();
    let memory_types = (0u32..)
        .zip(memory.memory_types_as_slice())
        .map(|(index, memory_type)| MemoryTypeReport {
            index,
            heap_index: memory_type.heap_index,
            flags: crate::flag_names(memory_type.property_flags),
        })
        .collect();

    let limits = &properties.limits;
    let limits = LimitsReport {
        max_compute_shared_memory_size: limits.max_compute_shared_memory_size,
        max_push_constants_size: limits.max_push_constants_size,
        max_compute_work_group_count: limits.max_compute_work_group_count,
        max_compute_work_group_size: limits.max_compute_work_group_size,
        max_compute_work_group_invocations: limits.max_compute_work_group_invocations,
        max_storage_buffer_range: limits.max_storage_buffer_range,
        min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
        non_coherent_atom_size: limits.non_coherent_atom_size,
        min_memory_map_alignment: limits.min_memory_map_alignment,
        timestamp_period_ns: limits.timestamp_period,
        timestamp_compute_and_graphics: limits.timestamp_compute_and_graphics != vk::FALSE,
        compute_family_timestamp_valid_bits: families
            .iter()
            .find(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
            .map(|family| family.timestamp_valid_bits),
        subgroup_size: has_1_3.then_some(vulkan11.subgroup_size),
        min_subgroup_size: has_1_3.then_some(vulkan13.min_subgroup_size),
        max_subgroup_size: has_1_3.then_some(vulkan13.max_subgroup_size),
    };

    let extensions = PROBED_EXTENSIONS
        .iter()
        .map(|name| {
            (
                name.to_string_lossy().into_owned(),
                adapter.has_extension(name),
            )
        })
        .collect();

    let external_buffers = vec![
        external_buffer(
            instance,
            adapter,
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
            ash::ext::external_memory_dma_buf::NAME,
        ),
        external_buffer(
            instance,
            adapter,
            vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT,
            ash::ext::external_memory_host::NAME,
        ),
    ];
    let external_fences = [
        vk::ExternalFenceHandleTypeFlags::SYNC_FD,
        vk::ExternalFenceHandleTypeFlags::OPAQUE_FD,
    ]
    .map(|handle_type| external_fence(instance, physical, handle_type))
    .to_vec();
    let external_semaphores = [
        vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD,
        vk::ExternalSemaphoreHandleTypeFlags::OPAQUE_FD,
    ]
    .map(|handle_type| external_semaphore(instance, physical, handle_type))
    .to_vec();

    let drm_format_modifiers =
        (has_1_3 && adapter.has_extension(ash::ext::image_drm_format_modifier::NAME)).then(|| {
            MODIFIER_FORMATS
                .iter()
                .map(|&format| format_modifiers(instance, physical, format))
                .collect()
        });

    Ok(DeviceReport {
        adapter: adapter.summary.clone(),
        device_type: format!("{:?}", properties.device_type),
        driver,
        queue_families,
        memory_heaps,
        memory_types,
        limits,
        extensions,
        external_buffers,
        external_fences,
        external_semaphores,
        drm_format_modifiers,
        calibrateable_time_domains: time_domains(instance, adapter)?,
        max_push_descriptors: has_push_descriptor.then_some(push_descriptor.max_push_descriptors),
    })
}

/// The driver's identity (VkPhysicalDeviceVulkan12Properties, on a device of
/// Vulkan 1.3 or later) and its version; shared with the adapter rule's
/// candidate list.
pub(crate) fn driver_report(instance: &VulkanInstance, adapter: &Adapter) -> DriverReport {
    let properties = &adapter.properties;
    let has_1_3 = properties.api_version >= vk::API_VERSION_1_3;
    let mut vulkan12 = vk::PhysicalDeviceVulkan12Properties::default();
    if has_1_3 {
        let mut properties2 = vk::PhysicalDeviceProperties2::default().push_next(&mut vulkan12);
        // SAFETY: the physical device belongs to the live instance and
        // reports 1.3 or later, so the core 1.2 structure may be chained.
        unsafe {
            instance
                .raw()
                .get_physical_device_properties2(adapter.physical, &mut properties2)
        };
    }
    DriverReport {
        id: has_1_3.then(|| format!("{:?}", vulkan12.driver_id)),
        name: has_1_3.then(|| c_text(vulkan12.driver_name_as_c_str())),
        info: has_1_3.then(|| c_text(vulkan12.driver_info_as_c_str())),
        conformance_version: has_1_3.then(|| {
            let version = vulkan12.conformance_version;
            format!(
                "{}.{}.{}.{}",
                version.major, version.minor, version.subminor, version.patch
            )
        }),
        version_raw: properties.driver_version,
        version: driver_version_string(properties.vendor_id, properties.driver_version),
    }
}

fn c_text(text: Result<&CStr, std::ffi::FromBytesUntilNulError>) -> String {
    text.map(|text| text.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// The external-buffer properties of `handle_type` for STORAGE_BUFFER usage,
/// queried only when the device has `extension`; shared with the adapter
/// rule, which requires DMA_BUF_EXT to be IMPORTABLE.
pub(crate) fn external_buffer(
    instance: &VulkanInstance,
    adapter: &Adapter,
    handle_type: vk::ExternalMemoryHandleTypeFlags,
    extension: &CStr,
) -> ExternalHandleReport {
    let usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut report = ExternalHandleReport {
        handle_type: format!("{handle_type:?}"),
        usage: Some(crate::flag_names(usage)),
        queried: false,
        features: Vec::new(),
        export_from_imported: Vec::new(),
        compatible: Vec::new(),
        handle_bits: handle_type.as_raw(),
        feature_bits: 0,
    };
    // A handle type of an absent extension is not a valid query.
    if !adapter.has_extension(extension) {
        return report;
    }
    let info = vk::PhysicalDeviceExternalBufferInfo::default()
        .usage(usage)
        .handle_type(handle_type);
    let mut properties = vk::ExternalBufferProperties::default();
    // SAFETY: the physical device belongs to the live instance and the
    // extension defining the handle type is present.
    unsafe {
        instance
            .raw()
            .get_physical_device_external_buffer_properties(
                adapter.physical,
                &info,
                &mut properties,
            )
    };
    let memory = properties.external_memory_properties;
    report.queried = true;
    report.features = crate::flag_names(memory.external_memory_features);
    report.export_from_imported = crate::flag_names(memory.export_from_imported_handle_types);
    report.compatible = crate::flag_names(memory.compatible_handle_types);
    report.feature_bits = memory.external_memory_features.as_raw();
    report
}

/// The external-fence properties of `handle_type`; shared with the device
/// open, which needs the SYNC_FD export answer.
pub(crate) fn fence_properties(
    instance: &VulkanInstance,
    physical: vk::PhysicalDevice,
    handle_type: vk::ExternalFenceHandleTypeFlags,
) -> vk::ExternalFenceProperties<'static> {
    let info = vk::PhysicalDeviceExternalFenceInfo::default().handle_type(handle_type);
    let mut properties = vk::ExternalFenceProperties::default();
    // SAFETY: the physical device belongs to the live instance; SYNC_FD and
    // OPAQUE_FD are core 1.1 handle types.
    unsafe {
        instance
            .raw()
            .get_physical_device_external_fence_properties(physical, &info, &mut properties)
    };
    properties
}

fn external_fence(
    instance: &VulkanInstance,
    physical: vk::PhysicalDevice,
    handle_type: vk::ExternalFenceHandleTypeFlags,
) -> ExternalHandleReport {
    let properties = fence_properties(instance, physical, handle_type);
    ExternalHandleReport {
        handle_type: format!("{handle_type:?}"),
        usage: None,
        queried: true,
        features: crate::flag_names(properties.external_fence_features),
        export_from_imported: crate::flag_names(properties.export_from_imported_handle_types),
        compatible: crate::flag_names(properties.compatible_handle_types),
        handle_bits: handle_type.as_raw(),
        feature_bits: properties.external_fence_features.as_raw(),
    }
}

/// The properties of a binary semaphore with `handle_type`.
fn external_semaphore(
    instance: &VulkanInstance,
    physical: vk::PhysicalDevice,
    handle_type: vk::ExternalSemaphoreHandleTypeFlags,
) -> ExternalHandleReport {
    let mut binary =
        vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::BINARY);
    let info = vk::PhysicalDeviceExternalSemaphoreInfo::default()
        .handle_type(handle_type)
        .push_next(&mut binary);
    let mut properties = vk::ExternalSemaphoreProperties::default();
    // SAFETY: the physical device belongs to the live instance; the handle
    // types are core 1.1 and the chained semaphore type is core 1.2.
    unsafe {
        instance
            .raw()
            .get_physical_device_external_semaphore_properties(physical, &info, &mut properties)
    };
    ExternalHandleReport {
        handle_type: format!("{handle_type:?}"),
        usage: None,
        queried: true,
        features: crate::flag_names(properties.external_semaphore_features),
        export_from_imported: crate::flag_names(properties.export_from_imported_handle_types),
        compatible: crate::flag_names(properties.compatible_handle_types),
        handle_bits: handle_type.as_raw(),
        feature_bits: properties.external_semaphore_features.as_raw(),
    }
}

/// The DRM format modifiers of `format`, with the two-call idiom.
fn format_modifiers(
    instance: &VulkanInstance,
    physical: vk::PhysicalDevice,
    format: vk::Format,
) -> FormatModifiers {
    let raw = instance.raw();
    let count = {
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default();
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: the device has VK_EXT_image_drm_format_modifier and Vulkan
        // 1.3 (the list's structure); a null array asks for the count.
        unsafe { raw.get_physical_device_format_properties2(physical, format, &mut properties) };
        list.drm_format_modifier_count
    };
    let mut entries = vec![vk::DrmFormatModifierProperties2EXT::default(); count as usize];
    let written = {
        let mut list = vk::DrmFormatModifierPropertiesList2EXT::default()
            .drm_format_modifier_properties(&mut entries);
        let mut properties = vk::FormatProperties2::default().push_next(&mut list);
        // SAFETY: as above; the array holds `count` entries and the driver
        // writes at most that many.
        unsafe { raw.get_physical_device_format_properties2(physical, format, &mut properties) };
        list.drm_format_modifier_count
    };
    entries.truncate(written as usize);
    FormatModifiers {
        format: format!("{format:?}"),
        modifiers: entries
            .iter()
            .map(|entry| ModifierReport {
                modifier: format!("{:#018x}", entry.drm_format_modifier),
                plane_count: entry.drm_format_modifier_plane_count,
                tiling_features: crate::flag_names(entry.drm_format_modifier_tiling_features),
            })
            .collect(),
    }
}

/// The calibrateable time domains, through whichever of the KHR or EXT
/// extension the device has, and only when the loader resolves the call.
fn time_domains(
    instance: &VulkanInstance,
    adapter: &Adapter,
) -> Result<Option<Vec<String>>, GpuError> {
    Ok(calibrateable_domains(instance, adapter)?
        .map(|domains| domains.iter().map(|domain| format!("{domain:?}")).collect()))
}

/// The time domains `vkGetCalibratedTimestamps` can sample together with the
/// device's, through VK_KHR_calibrated_timestamps (or the EXT one); `None`
/// when the device has neither.
pub(crate) fn calibrateable_domains(
    instance: &VulkanInstance,
    adapter: &Adapter,
) -> Result<Option<Vec<vk::TimeDomainKHR>>, GpuError> {
    let khr = adapter.has_extension(ash::khr::calibrated_timestamps::NAME);
    let ext = adapter.has_extension(ash::ext::calibrated_timestamps::NAME);
    let name: &CStr = if khr {
        c"vkGetPhysicalDeviceCalibrateableTimeDomainsKHR"
    } else if ext {
        c"vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"
    } else {
        return Ok(None);
    };
    // SAFETY: the instance handle is alive and the name is a NUL-terminated
    // command name; the call only looks the command up.
    let resolved = unsafe {
        instance
            .entry()
            .get_instance_proc_addr(instance.raw().handle(), name.as_ptr())
    };
    if resolved.is_none() {
        return Ok(None);
    }
    let domains = if khr {
        let loader =
            ash::khr::calibrated_timestamps::Instance::new(instance.entry(), instance.raw());
        // SAFETY: the command resolved above and the physical device belongs
        // to the live instance.
        unsafe { loader.get_physical_device_calibrateable_time_domains(adapter.physical) }
    } else {
        let loader =
            ash::ext::calibrated_timestamps::Instance::new(instance.entry(), instance.raw());
        // SAFETY: as above.
        unsafe { loader.get_physical_device_calibrateable_time_domains(adapter.physical) }
    }
    .map_err(failed(
        Stage::DeviceQuery,
        "vkGetPhysicalDeviceCalibrateableTimeDomains",
    ))?;
    Ok(Some(domains))
}

/// Opens the target device (refused for NVIDIA by `ComputeDevice::open_adapter`),
/// asks which memory types a real udmabuf can be imported into, and imports
/// it. Failures are recorded, not returned: they are findings.
fn check_import(
    instance: &VulkanInstance,
    target_found: bool,
    config: &ProbeConfig<'_>,
) -> ImportCheck {
    let mut check = ImportCheck {
        render_minor: config.render_minor,
        device: None,
        memfd_bytes: config.udmabuf_bytes,
        memfd_seals: None,
        dma_buf_bytes: None,
        memory_type_bits: None,
        memory_types: Vec::new(),
        import: None,
        error: None,
    };
    if !target_found {
        check.error = Some(format!(
            "no Vulkan device has render minor {}",
            config.render_minor
        ));
        return check;
    }
    if let Err(error) = fill_import_check(instance, config, &mut check) {
        check.error = Some(error.to_string());
    }
    check
}

fn fill_import_check(
    instance: &VulkanInstance,
    config: &ProbeConfig<'_>,
    check: &mut ImportCheck,
) -> Result<(), GpuError> {
    let device = ComputeDevice::open(instance, config.render_minor)?;
    check.device = Some(device.facts().clone());
    let memfd = SealedMemfd::create(c"hyprnux-camera-stack-probe", config.udmabuf_bytes)?;
    check.memfd_seals = Some(
        memfd
            .seals()?
            .iter_names()
            .map(|(name, _)| name.to_owned())
            .collect(),
    );
    let dma_buf = UdmabufDevice::open(config.udmabuf_device)?.create(&memfd)?;
    check.dma_buf_bytes = Some(dma_buf.size()?);
    let bits = device.dma_buf_memory_type_bits(dma_buf.as_fd())?;
    check.memory_type_bits = Some(bits);
    check.memory_types = (0u32..32)
        .filter(|index| bits & (1 << index) != 0)
        .map(|index| MemoryTypeReport {
            index,
            heap_index: device.memory_type_heap(index),
            flags: crate::flag_names(device.memory_type_flags(index)),
        })
        .collect();
    let import = device.import_dma_buf(&dma_buf, ImportMemoryType::Lowest)?;
    check.import = Some(import.facts().clone());
    Ok(())
}

fn verdict(render_minor: RenderMinor, devices: &[DeviceReport], import: &ImportCheck) -> Verdict {
    let target = devices
        .iter()
        .find(|device| device.adapter.render_minor == Some(render_minor));
    let mut checks = vec![Check {
        name: "target-device-found",
        passed: target.is_some(),
        gating: true,
        detail: target.map_or_else(
            || format!("no Vulkan device has render minor {render_minor}"),
            |device| device.adapter.name.clone(),
        ),
    }];
    let target_vendor = target.map(|device| device.adapter.vendor_id);
    checks.push(Check {
        name: "target-is-intel",
        passed: target_vendor == Some(VENDOR_INTEL),
        gating: true,
        detail: target_vendor.map_or_else(
            || "no target device".to_owned(),
            |vendor| format!("vendor {vendor:#06x}"),
        ),
    });
    let dma_buf = target.and_then(|device| {
        find_handle(
            &device.external_buffers,
            vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT.as_raw(),
        )
    });
    checks.push(Check {
        name: "dma-buf-importable-as-storage-buffer",
        passed: dma_buf.is_some_and(|buffer| {
            vk::ExternalMemoryFeatureFlags::from_raw(buffer.feature_bits)
                .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        }),
        gating: true,
        detail: format!("features {:?}", dma_buf.map(|buffer| &buffer.features)),
    });
    checks.push(Check {
        name: "udmabuf-imported-as-storage-buffer",
        passed: import
            .import
            .as_ref()
            .is_some_and(|facts| facts.storage_only()),
        gating: true,
        detail: match (&import.import, &import.error) {
            (Some(facts), _) => format!(
                "memory type {} {:?}, dedicated {}",
                facts.memory_type_index, facts.memory_type_flags, facts.dedicated_used
            ),
            (None, Some(error)) => error.clone(),
            (None, None) => "not imported".into(),
        },
    });
    let fence = target.and_then(|device| {
        find_handle(
            &device.external_fences,
            vk::ExternalFenceHandleTypeFlags::SYNC_FD.as_raw(),
        )
    });
    let semaphore = target.and_then(|device| {
        find_handle(
            &device.external_semaphores,
            vk::ExternalSemaphoreHandleTypeFlags::SYNC_FD.as_raw(),
        )
    });
    let fence_exports = fence.is_some_and(|fence| {
        vk::ExternalFenceFeatureFlags::from_raw(fence.feature_bits)
            .contains(vk::ExternalFenceFeatureFlags::EXPORTABLE)
    });
    let semaphore_exports = semaphore.is_some_and(|semaphore| {
        vk::ExternalSemaphoreFeatureFlags::from_raw(semaphore.feature_bits)
            .contains(vk::ExternalSemaphoreFeatureFlags::EXPORTABLE)
    });
    checks.push(Check {
        name: "sync-fd-exportable",
        passed: fence_exports || semaphore_exports,
        gating: true,
        detail: format!("fence {fence_exports}, binary semaphore {semaphore_exports}"),
    });
    checks.push(Check {
        name: "udmabuf-has-memory-types",
        passed: import.memory_type_bits.is_some_and(|bits| bits != 0),
        gating: false,
        detail: match (&import.memory_type_bits, &import.error) {
            (Some(bits), _) => format!("memoryTypeBits {bits:#x}"),
            (None, Some(error)) => error.clone(),
            (None, None) => "not checked".into(),
        },
    });
    let modifiers = target
        .and_then(|device| device.drm_format_modifiers.as_ref())
        .map(|formats| {
            formats
                .iter()
                .map(|format| format!("{} {}", format.format, format.modifiers.len()))
                .collect::<Vec<_>>()
        });
    checks.push(Check {
        name: "drm-modifier-lists-recorded",
        passed: modifiers.is_some(),
        gating: false,
        detail: format!("{modifiers:?}"),
    });
    Verdict {
        pass: checks
            .iter()
            .filter(|check| check.gating)
            .all(|check| check.passed),
        checks,
    }
}

/// The report of the handle type whose raw bits are `handle_bits`.
fn find_handle(
    reports: &[ExternalHandleReport],
    handle_bits: u32,
) -> Option<&ExternalHandleReport> {
    reports
        .iter()
        .find(|report| report.handle_bits == handle_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nvidia_driver_versions_use_their_own_packing() {
        // 580.95.5.0 packed as 10.8.8.6 bits.
        let packed = (580 << 22) | (95 << 14) | (5 << 6);
        assert_eq!(driver_version_string(VENDOR_NVIDIA, packed), "580.95.5.0");
        assert_eq!(
            driver_version_string(VENDOR_INTEL, vk::make_api_version(0, 25, 2, 7)),
            "25.2.7"
        );
    }

    #[test]
    fn probed_extensions_are_distinct() {
        let names: std::collections::BTreeSet<_> = PROBED_EXTENSIONS.iter().collect();
        assert_eq!(names.len(), PROBED_EXTENSIONS.len());
    }
}
