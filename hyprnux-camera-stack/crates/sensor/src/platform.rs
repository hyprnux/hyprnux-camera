//! The capture platform, from its YAML file: which PCI device carries the
//! camera receiver, how its CSI2 receivers and capture nodes are named in the
//! media graph, and how many raw buffers a stream keeps.
//!
//! Like the sensor and bridge files, a platform file is validated whole,
//! every refusal naming the field's path and the file's line. Nothing here
//! opens anything: the capture crate walks the graph with these rules.

use std::path::Path;

use serde::{Deserialize, Deserializer};

use crate::de::{deserialize_checked, ViaU32};
use crate::description::DataError;
use crate::units::{EntityPattern, Name, PciId};

/// Raw buffers a stream may keep: at least 3 (two queued while one is at the
/// GPU), at most 6.
pub const RAW_BUFFERS: std::ops::RangeInclusive<u32> = 3..=6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
enum PlatformSchema {
    #[serde(rename = "hyprnux-camera-platform/1")]
    V1,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPci {
    vendor: PciId,
    device: PciId,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlatformHeader {
    name: Name,
    pci: RawPci,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCsi2 {
    pattern: EntityPattern,
}

/// Which capture node a CSI2 receiver feeds: the entity on the data link
/// of the CSI2's source pad `csi2_source_pad`, whose name matches `pattern`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CaptureRule {
    pattern: EntityPattern,
    csi2_source_pad: u32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawCapture {
    pattern: EntityPattern,
    csi2_source_pad: u32,
}

impl TryFrom<RawCapture> for CaptureRule {
    type Error = String;
    fn try_from(raw: RawCapture) -> Result<Self, String> {
        // A media entity has at most a few dozen pads; 255 bounds a typo.
        if raw.csi2_source_pad > 255 {
            return Err(format!(
                "csi2_source_pad {} is above 255",
                raw.csi2_source_pad
            ));
        }
        Ok(CaptureRule {
            pattern: raw.pattern,
            csi2_source_pad: raw.csi2_source_pad,
        })
    }
}

deserialize_checked!(CaptureRule, RawCapture);

impl CaptureRule {
    pub fn pattern(&self) -> &EntityPattern {
        &self.pattern
    }

    /// The pad index (`media_v2_pad.index`) of the CSI2 source pad whose
    /// data link leads to our capture node.
    pub const fn csi2_source_pad(&self) -> u32 {
        self.csi2_source_pad
    }
}

/// The raw buffer count, inside [`RAW_BUFFERS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RawBufferCount(u32);

impl<'de> Deserialize<'de> for RawBufferCount {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<RawBufferCount, D::Error> {
        d.deserialize_u32(ViaU32(|count| {
            if RAW_BUFFERS.contains(&count) {
                Ok(RawBufferCount(count))
            } else {
                Err(format!("{count} raw buffers is outside 3..=6"))
            }
        }))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawPlatformFile {
    // Checked by its type, then dropped.
    #[serde(rename = "schema")]
    _schema: PlatformSchema,
    platform: RawPlatformHeader,
    csi2: RawCsi2,
    capture: CaptureRule,
    raw_buffers: RawBufferCount,
    // Optional: the other PCI devices the same driver binds, which share
    // the graph's names.
    #[serde(default)]
    also_pci: Vec<RawPci>,
}

/// A capture platform, as its validated file describes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlatformDescription {
    name: Name,
    pci_vendor: PciId,
    pci_device: PciId,
    also_pci: Vec<(u16, u16)>,
    csi2: EntityPattern,
    capture: CaptureRule,
    raw_buffers: u32,
}

impl PlatformDescription {
    /// Reads and validates a platform file whole; `file` must be
    /// `<platform name>.yaml`.
    pub fn from_yaml(file: &Path, bytes: &[u8]) -> Result<PlatformDescription, DataError> {
        let raw: RawPlatformFile =
            serde_yaml::from_slice(bytes).map_err(|source| DataError::Yaml {
                file: file.to_owned(),
                source,
            })?;
        if file.file_stem().and_then(|s| s.to_str()) != Some(raw.platform.name.as_str()) {
            return Err(DataError::check(
                file,
                bytes,
                "platform",
                format!("the file must be named {}.yaml", raw.platform.name),
            ));
        }
        Ok(PlatformDescription {
            name: raw.platform.name,
            pci_vendor: raw.platform.pci.vendor,
            pci_device: raw.platform.pci.device,
            also_pci: raw
                .also_pci
                .iter()
                .map(|p| (p.vendor.get(), p.device.get()))
                .collect(),
            csi2: raw.csi2.pattern,
            capture: raw.capture,
            raw_buffers: raw.raw_buffers.0,
        })
    }

    pub fn name(&self) -> &Name {
        &self.name
    }

    /// The receiver's PCI (vendor, device).
    pub const fn pci(&self) -> (u16, u16) {
        (self.pci_vendor.get(), self.pci_device.get())
    }

    /// Whether the platform's driver binds the PCI device (vendor, device):
    /// [`Self::pci`] or one of `also_pci`.
    pub fn accepts_pci(&self, vendor: u16, device: u16) -> bool {
        self.pci() == (vendor, device) || self.also_pci.contains(&(vendor, device))
    }

    /// How a CSI2 receiver entity is named; `{n}` is its port.
    pub fn csi2(&self) -> &EntityPattern {
        &self.csi2
    }

    pub fn capture(&self) -> &CaptureRule {
        &self.capture
    }

    /// Raw buffers per stream, inside [`RAW_BUFFERS`].
    pub const fn raw_buffers(&self) -> u32 {
        self.raw_buffers
    }
}
