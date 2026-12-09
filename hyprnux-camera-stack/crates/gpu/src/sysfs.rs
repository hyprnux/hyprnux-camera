//! The runtime power state of the DRM render nodes, and the GPU frequencies
//! of one of them, read from sysfs.
//!
//! A probe or bench records the power state before and after it touches
//! Vulkan, so a run that wakes a discrete GPU says so; a bench records the
//! frequencies as context for its timings, and the actual frequency after
//! each frame ([`ActualFrequency`]: the attribute opened once, re-read at
//! offset 0, which makes sysfs regenerate it). Read-only: nothing here writes
//! to sysfs.

use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::Serialize;

use crate::RenderMinor;

/// Where the kernel lists DRM devices.
pub const DRM_CLASS_DIR: &str = "/sys/class/drm";

/// The longest sysfs attribute read here; the values are a few words.
const ATTRIBUTE_LIMIT: u64 = 256;

/// One render node and the power state of its PCI device.
#[derive(Debug, Clone, Serialize)]
pub struct RenderNodePower {
    /// `renderD128`, `renderD129`…
    pub node: String,
    /// The PCI address of the device behind the node, when it is a PCI device.
    pub pci_address: Option<String>,
    /// The PCI vendor id, as sysfs writes it (`0x8086`).
    pub vendor: Option<String>,
    /// `power/runtime_status` of the device (`active`, `suspended`…).
    pub runtime_status: Option<String>,
}

/// Every `renderD*` entry of `drm_class_dir`, sorted by name.
pub fn render_node_power(drm_class_dir: &Path) -> std::io::Result<Vec<RenderNodePower>> {
    let mut nodes = Vec::new();
    for entry in std::fs::read_dir(drm_class_dir)? {
        let entry = entry?;
        let node = entry.file_name().to_string_lossy().into_owned();
        if !node.starts_with("renderD") {
            continue;
        }
        let device = entry.path().join("device");
        // A node with no `device` link (a virtual DRM device) has no PCI
        // address; the report shows the value as missing.
        let pci_address = std::fs::canonicalize(&device).ok().and_then(|path| {
            path.file_name()
                .map(|name| name.to_string_lossy().into_owned())
        });
        nodes.push(RenderNodePower {
            node,
            pci_address,
            vendor: read_attribute(&device.join("vendor")),
            runtime_status: read_attribute(&device.join("power/runtime_status")),
        });
    }
    nodes.sort_by(|a, b| a.node.cmp(&b.node));
    Ok(nodes)
}

/// The GT frequencies (MHz) of the device behind a render node, from the
/// i915 `gt_*_freq_mhz` attributes of its card; each `None` when absent (a
/// driver without them, or another node).
#[derive(Debug, Clone, Default, Serialize)]
pub struct GpuFrequency {
    /// `gt_act_freq_mhz`: the frequency the GT runs at now (0 when idle).
    pub actual: Option<u32>,
    /// `gt_cur_freq_mhz`: the frequency last requested.
    pub requested: Option<u32>,
    pub min: Option<u32>,
    pub max: Option<u32>,
    pub boost: Option<u32>,
    pub rp0: Option<u32>,
    pub rp1: Option<u32>,
    pub rpn: Option<u32>,
}

/// The GT frequencies of the device behind `renderD<minor>`.
pub fn gpu_frequency(drm_class_dir: &Path, minor: RenderMinor) -> GpuFrequency {
    let Some(card) = card_dir(drm_class_dir, minor) else {
        return GpuFrequency::default();
    };
    let read = |name: &str| {
        read_attribute(&card.join(format!("gt_{name}_freq_mhz"))).and_then(|text| text.parse().ok())
    };
    GpuFrequency {
        actual: read("act"),
        requested: read("cur"),
        min: read("min"),
        max: read("max"),
        boost: read("boost"),
        rp0: read("RP0"),
        rp1: read("RP1"),
        rpn: read("RPn"),
    }
}

/// `gt_act_freq_mhz` of the device behind a render node, kept open to be
/// read once per frame.
#[derive(Debug)]
pub struct ActualFrequency {
    file: File,
}

impl ActualFrequency {
    /// Opens the attribute; `None` when the card has none (a driver without
    /// it, or another node).
    pub fn open(drm_class_dir: &Path, minor: RenderMinor) -> Option<Self> {
        let card = card_dir(drm_class_dir, minor)?;
        let file = File::open(card.join("gt_act_freq_mhz")).ok()?;
        Some(Self { file })
    }

    /// The frequency the GT runs at now, in MHz (0 when idle); `None` when
    /// the read fails or is not a number.
    pub fn read_mhz(&self) -> Option<u32> {
        let mut text = [0u8; 16];
        let count = self.file.read_at(&mut text, 0).ok()?;
        std::str::from_utf8(text.get(..count)?)
            .ok()?
            .trim()
            .parse()
            .ok()
    }
}

/// The DRM card directory of the device behind `renderD<minor>` (its `gt/`
/// holds the GT's RC6 and throttle attributes).
pub fn card_dir(drm_class_dir: &Path, minor: RenderMinor) -> Option<PathBuf> {
    let drm = drm_class_dir
        .join(format!("renderD{minor}"))
        .join("device/drm");
    std::fs::read_dir(&drm).ok().and_then(|entries| {
        entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name.starts_with("card"))
            })
    })
}

/// A short sysfs attribute, trimmed; `None` when the attribute is absent or
/// unreadable, which the report shows as a missing value.
fn read_attribute(path: &Path) -> Option<String> {
    let mut text = String::new();
    std::fs::File::open(path)
        .ok()?
        .take(ATTRIBUTE_LIMIT)
        .read_to_string(&mut text)
        .ok()?;
    Some(text.trim().to_string())
}
