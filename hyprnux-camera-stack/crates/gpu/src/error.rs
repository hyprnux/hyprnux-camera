//! The errors of the GPU crate, named after what was being done or what is
//! missing; a failed Vulkan call carries its name and result.

use std::path::PathBuf;

use ash::vk;

use crate::adapter::candidate_list;
use crate::{AdapterFilter, AdapterSummary, Candidate, LayoutError, RenderMinor};

/// Why the device, an import or a dispatch failed.
#[derive(Debug, thiserror::Error)]
pub enum GpuError {
    #[error("no Vulkan loader can be loaded: {0}")]
    VulkanUnavailable(#[from] ash::LoadingError),
    #[error("the Vulkan loader offers version {0}; 1.3 is needed")]
    LoaderTooOld(String),
    #[error("setting up the Vulkan instance failed: {call} returned {result}")]
    InstanceSetup {
        call: &'static str,
        result: vk::Result,
    },
    #[error("opening the device failed: {call} returned {result}")]
    DeviceOpen {
        call: &'static str,
        result: vk::Result,
    },
    #[error("querying the device failed: {call} returned {result}")]
    DeviceQuery {
        call: &'static str,
        result: vk::Result,
    },
    #[error("allocating GPU memory failed: {call} returned {result}")]
    Allocation {
        call: &'static str,
        result: vk::Result,
    },
    #[error("building the pass failed: {call} returned {result}")]
    PassSetup {
        call: &'static str,
        result: vk::Result,
    },
    #[error("running a dispatch failed: {call} returned {result}")]
    Dispatch {
        call: &'static str,
        result: vk::Result,
    },
    #[error("{0} is not a DRM render minor (render nodes are 128..=191)")]
    NotARenderMinor(i64),
    #[error("no Vulkan device has DRM render minor {wanted}; candidates: {candidates:?}")]
    NoAdapter {
        wanted: RenderMinor,
        candidates: Vec<AdapterSummary>,
    },
    #[error("{0:?} is not a PCI address (domain:bus:device.function, hexadecimal)")]
    NotAPciAddress(String),
    #[error("no Vulkan device passes the adapter rule ({filter}); candidates: {}", candidate_list(.candidates))]
    NoAdapterPassed {
        filter: AdapterFilter,
        candidates: Vec<Candidate>,
    },
    #[error("the adapter trial's frame producer failed: {0}")]
    TrialProducer(Box<dyn std::error::Error + Send + Sync>),
    #[error("{device} is an NVIDIA device, which the stack never opens")]
    NvidiaRefused { device: String },
    #[error("{device} reports Vulkan {version}; 1.3 is needed")]
    DeviceTooOld { device: String, version: String },
    #[error("{device} lacks the extensions {missing:?}")]
    MissingExtensions {
        device: String,
        missing: Vec<String>,
    },
    #[error("{device} lacks the {feature} feature")]
    MissingFeature {
        device: String,
        feature: &'static str,
    },
    #[error("{device} has no compute queue family")]
    NoComputeQueue { device: String },
    #[error("the import was refused: {0}")]
    ImportRefused(String),
    #[error("memory type {index} is not one the import allows (allowed: {allowed:#x})")]
    MemoryTypeNotAllowed { index: u32, allowed: u32 },
    #[error("the device cannot import host pointers: {0}")]
    HostImportUnavailable(String),
    #[error("cannot duplicate the dma-buf fd: {0}")]
    DuplicateFd(#[source] std::io::Error),
    #[error("no host-visible memory type can hold the {0}")]
    NoHostMemory(&'static str),
    #[error("{what} of {value} is beyond the device limit of {limit}")]
    BeyondLimit {
        what: &'static str,
        value: u64,
        limit: u64,
    },
    #[error("kernel {name} carries malformed SPIR-V: {source}")]
    BadSpirv {
        name: &'static str,
        source: std::io::Error,
    },
    #[error(transparent)]
    Layout(#[from] LayoutError),
    #[error(transparent)]
    KernelCall(#[from] hyprnux_camera_stack_uapi::UapiError),
    #[error("cannot read {path}: {source}")]
    Sysfs {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("a pass needs at least one input slot")]
    NoInputs,
    #[error("slot {slot} does not exist; the pass has {slots}")]
    NoSuchSlot { slot: usize, slots: usize },
    #[error("a frame is already in flight on this pass")]
    FrameInFlight,
    #[error("the in-flight token belongs to another pass")]
    ForeignToken,
    #[error("a wait is already armed for the next submission")]
    WaitArmed,
    #[error("a chain of {count} words, {rounds} rounds and {dispatches} dispatches is refused: {reason}")]
    ChainShape {
        count: u32,
        rounds: u32,
        dispatches: u32,
        reason: &'static str,
    },
    #[error("{device} cannot sample its timestamps with CLOCK_MONOTONIC (calibrated timestamps)")]
    NoCalibratedTimestamps { device: String },
    #[error("a frame of {frame_bytes} bytes cannot be copied into a buffer of {buffer_bytes}")]
    CopySize { frame_bytes: u64, buffer_bytes: u64 },
    #[error("the result row of line {line} carries line index {found}: the GPU did not write it")]
    StaleResult { line: u32, found: u32 },
    #[error("the kernel pass refuses {0}")]
    PassRefused(&'static str),
    #[error("subgroup size {size} is refused: {reason}")]
    SubgroupSize { size: u64, reason: &'static str },
    #[error("the GPU timeline refused a value: {0}")]
    Timeline(&'static str),
    #[error("the device is lost: {call} reported VK_ERROR_DEVICE_LOST")]
    DeviceLost { call: &'static str },
    #[cfg(feature = "fault-injection")]
    #[error("the device-loss injection is refused: {0}")]
    InjectionRefused(&'static str),
    #[error("the lane switch refused a device loss: {0}")]
    LaneSwitch(&'static str),
    #[error("output sequence {sequence} is refused: the next one to publish is {next}")]
    SequenceOrder { sequence: u64, next: u64 },
}

impl GpuError {
    /// The device is lost: the error a lost device gives, whichever call
    /// reported it. Its pipelines, imports and the device itself must be
    /// dropped and the device recreated (`recovery`).
    pub fn is_device_lost(&self) -> bool {
        matches!(self, Self::DeviceLost { .. })
    }
}

/// What was being done when a Vulkan call failed.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Stage {
    InstanceSetup,
    DeviceOpen,
    DeviceQuery,
    Allocation,
    PassSetup,
    Dispatch,
}

/// Maps a failed Vulkan call made during `stage` to its error. A lost device
/// is [`GpuError::DeviceLost`] whatever the stage: it is what the caller must
/// act on.
pub(crate) fn failed(stage: Stage, call: &'static str) -> impl FnOnce(vk::Result) -> GpuError {
    move |result| match stage {
        _ if result == vk::Result::ERROR_DEVICE_LOST => GpuError::DeviceLost { call },
        Stage::InstanceSetup => GpuError::InstanceSetup { call, result },
        Stage::DeviceOpen => GpuError::DeviceOpen { call, result },
        Stage::DeviceQuery => GpuError::DeviceQuery { call, result },
        Stage::Allocation => GpuError::Allocation { call, result },
        Stage::PassSetup => GpuError::PassSetup { call, result },
        Stage::Dispatch => GpuError::Dispatch { call, result },
    }
}

/// Maps a failed call of an import to its refusal, or to
/// [`GpuError::DeviceLost`] when the device is lost.
pub(crate) fn import_refused(call: &'static str) -> impl FnOnce(vk::Result) -> GpuError {
    move |result| match result {
        vk::Result::ERROR_DEVICE_LOST => GpuError::DeviceLost { call },
        _ => GpuError::ImportRefused(format!("{call}: {result}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lost_device_is_named_so_at_every_stage() {
        for stage in [Stage::DeviceQuery, Stage::PassSetup, Stage::Dispatch] {
            let error = failed(stage, "vkQueueSubmit2")(vk::Result::ERROR_DEVICE_LOST);
            assert!(error.is_device_lost(), "{error}");
        }
        let error = failed(Stage::Dispatch, "vkQueueSubmit2")(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert!(!error.is_device_lost());
        assert!(import_refused("vkAllocateMemory")(vk::Result::ERROR_DEVICE_LOST).is_device_lost());
        assert!(matches!(
            import_refused("vkAllocateMemory")(vk::Result::ERROR_INVALID_EXTERNAL_HANDLE),
            GpuError::ImportRefused(_)
        ));
    }
}
