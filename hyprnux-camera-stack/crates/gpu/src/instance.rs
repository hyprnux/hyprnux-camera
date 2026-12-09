//! The Vulkan loader, the instance, and the identity of each physical device
//! (render node, PCI address, extensions) that the adapter rule keys on.
//!
//! The adapter rule itself is `adapter::choose_adapter`. The benches that name
//! their render node skip its trial and use [`VulkanInstance::find_adapter`],
//! the direct lookup by render minor. Either way the device is opened by
//! `ComputeDevice::open_adapter`, the one place that refuses an NVIDIA device.

use std::collections::BTreeSet;
use std::ffi::CStr;
use std::fmt;

use ash::vk;
use serde::Serialize;

use crate::error::{failed, Stage};
use crate::GpuError;

/// PCI vendor id of Intel.
pub const VENDOR_INTEL: u32 = 0x8086;
/// PCI vendor id of NVIDIA, whose devices the stack never opens.
pub const VENDOR_NVIDIA: u32 = 0x10DE;

/// A DRM render node minor: 128 for `renderD128`, at most 191.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct RenderMinor(u32);

impl RenderMinor {
    /// `renderD128`, the first render node.
    pub const FIRST: Self = Self(128);
    /// The render minors the kernel hands out.
    const RANGE: std::ops::RangeInclusive<i64> = 128..=191;

    /// Validates `minor` (an i64, as VK_EXT_physical_device_drm reports it).
    pub fn new(minor: i64) -> Result<Self, GpuError> {
        if !Self::RANGE.contains(&minor) {
            return Err(GpuError::NotARenderMinor(minor));
        }
        // 128..=191 fits a u32.
        Ok(Self(minor as u32))
    }

    pub fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for RenderMinor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// A PCI address, `domain:bus:device.function` in lower-case hexadecimal
/// (`0000:01:00.0`), as sysfs names PCI devices.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize)]
#[serde(transparent)]
pub struct PciAddress(String);

impl PciAddress {
    /// The address of `domain`, `bus`, `device` and `function` (as
    /// VK_EXT_pci_bus_info reports them); refused when a part is beyond its
    /// PCI width (8-bit bus, 5-bit device, 3-bit function).
    pub fn new(domain: u32, bus: u32, device: u32, function: u32) -> Result<Self, GpuError> {
        if bus > 0xFF || device > 0x1F || function > 0x7 {
            return Err(GpuError::NotAPciAddress(format!(
                "{domain:x}:{bus:x}:{device:x}.{function:x}"
            )));
        }
        Ok(Self(format!(
            "{domain:04x}:{bus:02x}:{device:02x}.{function:x}"
        )))
    }

    /// Parses `domain:bus:device.function` in hexadecimal, either case
    /// (`0000:01:00.0`): at most 8 digits of domain, 2 of bus and device and
    /// 1 of function.
    pub fn parse(text: &str) -> Result<Self, GpuError> {
        let refused = || GpuError::NotAPciAddress(text.to_owned());
        let hex = |part: &str, digits: usize| {
            if part.is_empty()
                || part.len() > digits
                || !part.bytes().all(|b| b.is_ascii_hexdigit())
            {
                return Err(refused());
            }
            u32::from_str_radix(part, 16).map_err(|_| refused())
        };
        let (domain, rest) = text.split_once(':').ok_or_else(refused)?;
        let (bus, rest) = rest.split_once(':').ok_or_else(refused)?;
        let (device, function) = rest.split_once('.').ok_or_else(refused)?;
        Self::new(
            hex(domain, 8)?,
            hex(bus, 2)?,
            hex(device, 2)?,
            hex(function, 1)?,
        )
        .map_err(|_| refused())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for PciAddress {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// A Vulkan 1.3 instance with no layer and no instance extension.
pub struct VulkanInstance {
    entry: ash::Entry,
    instance: ash::Instance,
    loader_version: u32,
}

/// What identifies a physical device to a person and to the adapter rule.
#[derive(Debug, Clone, Serialize)]
pub struct AdapterSummary {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: String,
    /// The DRM render node minor (128 for `renderD128`), from
    /// VK_EXT_physical_device_drm; `None` when the device has no render node
    /// (or reports a minor outside 128..=191).
    pub render_minor: Option<RenderMinor>,
    /// The DRM primary node minor, from VK_EXT_physical_device_drm.
    pub primary_minor: Option<i64>,
    /// From VK_EXT_pci_bus_info.
    pub pci_address: Option<PciAddress>,
}

/// A physical device with the facts read once at enumeration.
pub(crate) struct Adapter {
    pub physical: vk::PhysicalDevice,
    pub properties: vk::PhysicalDeviceProperties,
    pub extensions: BTreeSet<String>,
    pub summary: AdapterSummary,
}

impl Adapter {
    pub fn has_extension(&self, name: &CStr) -> bool {
        name.to_str()
            .is_ok_and(|name| self.extensions.contains(name))
    }
}

/// `major.minor.patch` of a Vulkan version number.
pub(crate) fn version_string(version: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(version),
        vk::api_version_minor(version),
        vk::api_version_patch(version)
    )
}

impl VulkanInstance {
    /// Loads the system Vulkan loader and creates a Vulkan 1.3 instance.
    pub fn new() -> Result<Self, GpuError> {
        // SAFETY: this loads the system's libvulkan and runs its initialisers,
        // which is what linking it would do; nothing else is assumed of it.
        let entry = unsafe { ash::Entry::load() }?;
        // SAFETY: `entry` holds a loaded loader for the whole call.
        let loader_version = unsafe { entry.try_enumerate_instance_version() }
            .map_err(failed(Stage::InstanceSetup, "vkEnumerateInstanceVersion"))?
            .unwrap_or(vk::API_VERSION_1_0);
        if loader_version < vk::API_VERSION_1_3 {
            return Err(GpuError::LoaderTooOld(version_string(loader_version)));
        }
        let application = vk::ApplicationInfo::default()
            .application_name(c"hyprnux-camera-stack")
            .engine_name(c"hyprnux-camera-stack-gpu")
            .api_version(vk::API_VERSION_1_3);
        let create_info = vk::InstanceCreateInfo::default().application_info(&application);
        // SAFETY: `create_info` and the structures it points to live across
        // the call; it names no layer and no extension.
        let instance = unsafe { entry.create_instance(&create_info, None) }
            .map_err(failed(Stage::InstanceSetup, "vkCreateInstance"))?;
        Ok(Self {
            entry,
            instance,
            loader_version,
        })
    }

    /// The instance version the loader offers.
    pub fn loader_version(&self) -> String {
        version_string(self.loader_version)
    }

    pub(crate) fn entry(&self) -> &ash::Entry {
        &self.entry
    }

    pub(crate) fn raw(&self) -> &ash::Instance {
        &self.instance
    }

    /// Every physical device the loader reports, in its order.
    pub(crate) fn adapters(&self) -> Result<Vec<Adapter>, GpuError> {
        // SAFETY: the instance is alive for the whole call.
        let physicals = unsafe { self.instance.enumerate_physical_devices() }
            .map_err(failed(Stage::InstanceSetup, "vkEnumeratePhysicalDevices"))?;
        physicals
            .into_iter()
            .map(|physical| self.adapter(physical))
            .collect()
    }

    /// The direct lookup of the benches that name their render node: the
    /// physical device whose render minor is `minor`, or a typed error
    /// listing every device. A filter, not a hint: there is no fallback to
    /// another device.
    pub(crate) fn find_adapter(&self, minor: RenderMinor) -> Result<Adapter, GpuError> {
        let mut adapters = self.adapters()?;
        match adapters
            .iter()
            .position(|adapter| adapter.summary.render_minor == Some(minor))
        {
            Some(position) => Ok(adapters.swap_remove(position)),
            None => Err(GpuError::NoAdapter {
                wanted: minor,
                candidates: adapters
                    .into_iter()
                    .map(|adapter| adapter.summary)
                    .collect(),
            }),
        }
    }

    fn adapter(&self, physical: vk::PhysicalDevice) -> Result<Adapter, GpuError> {
        // SAFETY: `physical` was returned by this instance, which is alive.
        let extension_list = unsafe {
            self.instance
                .enumerate_device_extension_properties(physical)
        }
        .map_err(failed(
            Stage::InstanceSetup,
            "vkEnumerateDeviceExtensionProperties",
        ))?;
        let extensions: BTreeSet<String> = extension_list
            .iter()
            .filter_map(|extension| extension.extension_name_as_c_str().ok())
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        let has = |name: &CStr| name.to_str().is_ok_and(|name| extensions.contains(name));

        let mut drm = vk::PhysicalDeviceDrmPropertiesEXT::default();
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut properties2 = vk::PhysicalDeviceProperties2::default();
        // Only structures of supported extensions may be chained.
        if has(ash::ext::physical_device_drm::NAME) {
            properties2 = properties2.push_next(&mut drm);
        }
        if has(ash::ext::pci_bus_info::NAME) {
            properties2 = properties2.push_next(&mut pci);
        }
        // SAFETY: `physical` belongs to this live instance and the chain holds
        // only structures of extensions the device supports.
        unsafe {
            self.instance
                .get_physical_device_properties2(physical, &mut properties2)
        };
        let properties = properties2.properties;

        let summary = AdapterSummary {
            name: properties
                .device_name_as_c_str()
                .map(|name| name.to_string_lossy().into_owned())
                .unwrap_or_default(),
            vendor_id: properties.vendor_id,
            device_id: properties.device_id,
            api_version: version_string(properties.api_version),
            render_minor: (has(ash::ext::physical_device_drm::NAME) && drm.has_render != 0)
                .then(|| RenderMinor::new(drm.render_minor).ok())
                .flatten(),
            primary_minor: (has(ash::ext::physical_device_drm::NAME) && drm.has_primary != 0)
                .then_some(drm.primary_minor),
            pci_address: has(ash::ext::pci_bus_info::NAME)
                .then(|| {
                    PciAddress::new(
                        pci.pci_domain,
                        pci.pci_bus,
                        pci.pci_device,
                        pci.pci_function,
                    )
                    .ok()
                })
                .flatten(),
        };
        Ok(Adapter {
            physical,
            properties,
            extensions,
            summary,
        })
    }
}

impl Drop for VulkanInstance {
    fn drop(&mut self) {
        // SAFETY: every object created from the instance borrows it, so none
        // outlives this point; the instance is destroyed once.
        unsafe { self.instance.destroy_instance(None) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pci_addresses_are_validated_and_normalised() {
        assert_eq!(
            PciAddress::parse("0000:01:00.0").unwrap().as_str(),
            "0000:01:00.0"
        );
        assert_eq!(
            PciAddress::parse("0:1:0.0").unwrap().as_str(),
            "0000:01:00.0"
        );
        assert_eq!(
            PciAddress::parse("0000:C1:1F.7").unwrap().as_str(),
            "0000:c1:1f.7"
        );
        assert_eq!(
            PciAddress::parse("10000:e0:00.0").unwrap().as_str(),
            "10000:e0:00.0"
        );
        assert_eq!(
            PciAddress::new(0, 1, 0, 0).unwrap(),
            PciAddress::parse("0000:01:00.0").unwrap()
        );
        for bad in [
            "",
            "0000:01:00",
            "01:00.0",
            "0000:01:00.8",
            "0000:01:20.0",
            "0000:100:00.0",
            "0000:0g:00.0",
            "0000:01:00.0.1",
            "000000000:01:00.0",
            "0000::00.0",
            "+000:01:00.0",
        ] {
            assert!(PciAddress::parse(bad).is_err(), "{bad}");
        }
        assert!(PciAddress::new(0, 0x100, 0, 0).is_err());
    }

    #[test]
    fn render_minors_are_validated() {
        assert_eq!(RenderMinor::new(129).unwrap().get(), 129);
        assert!(RenderMinor::new(127).is_err());
        assert!(RenderMinor::new(192).is_err());
    }
}
