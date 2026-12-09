//! The GPU side of the Hyprnux camera stack: the adapter rule, which picks the
//! Vulkan 1.3 compute device by render node, policy and a trial on the real
//! input ring, dma-buf and host-pointer import as
//! storage buffers with no copy, the L1 fallback lane's counted CPU copy into
//! a buffer the device owns, the WGSL kernels compiled to SPIR-V at build
//! time, the S0 probe of what each device offers, the pieces of the S4
//! synchronisation bench (a submission that waits on the GPU for a sync_file,
//! raw and calibrated timestamps, and a long, checkable load: the LCG chain),
//! those of the S6 timing bench (GPU timestamps unwrapped and placed on
//! CLOCK_MONOTONIC, a requested subgroup size, the GT frequency per frame),
//! the recovery from a lost device: the lane switch that recreates the
//! device or moves the stream to the CPU lane (L2), and, with the
//! `fault-injection` feature only, the S9 bench's injected device loss, and
//! the generic kernel pass ([`KernelPass`]) through which crates that forbid
//! unsafe code (the ISP) drive kernels they compile themselves.
//!
//! Unsafe code is denied crate-wide. Only the modules that call Vulkan allow
//! it, and every unsafe block there states why it is sound (`// SAFETY:`,
//! enforced by clippy's `undocumented_unsafe_blocks`). The other modules (the
//! adapter rule, the frame layout and CPU reference, the memory ledger, sysfs,
//! the kernels' SPIR-V, the GPU timeline, the fault injection, the recovery,
//! the errors) are safe code.

#![deny(unsafe_code)]

mod adapter;
mod chain;
#[allow(unsafe_code)]
mod chain_pass;
#[allow(unsafe_code)]
mod compute;
#[allow(unsafe_code)]
mod device;
mod error;
mod fault;
#[allow(unsafe_code)]
mod host_buffer;
#[allow(unsafe_code)]
mod import;
#[allow(unsafe_code)]
mod instance;
#[allow(unsafe_code)]
mod kernel_pass;
mod kernels;
mod ledger;
mod line_sums;
#[allow(unsafe_code)]
mod line_sums_pass;
#[allow(unsafe_code)]
mod probe;
mod recovery;
#[allow(unsafe_code)]
mod stamp_pass;
mod sysfs;
mod timeline;

pub use adapter::{
    choose_adapter, AdapterChoice, AdapterFilter, Candidate, CandidateOutcome, RingInput,
    TrialProducer, TrialReport, TrialRing, TrialSubmission, TRIAL_SUBMISSIONS_PER_SLOT,
};
pub use chain::{
    chain_reference, lcg_power, ChainShape, CHAIN_WORKGROUP, INDEX_MIX, LCG_INCREMENT,
    LCG_MULTIPLIER, MAX_CHAIN_DISPATCHES, MAX_CHAIN_ROUNDS,
};
pub use chain_pass::{ChainOutcome, ChainOutput, ChainPass};
pub use compute::{tick_difference, CompletionPath, GpuTicks, InFlight, PipelineCode};
pub use device::{Calibration, ComputeDevice, DeviceFacts, SubgroupFacts, SubgroupSize};
pub use error::GpuError;
pub use fault::LossPoint;
pub use host_buffer::{BufferMemory, CopyBufferFacts, CopyMemory, CopyMethod, FrameCopyBuffer};
pub use import::{HostMapping, ImportFacts, ImportMemoryType, ImportedBuffer};
pub use instance::{
    AdapterSummary, PciAddress, RenderMinor, VulkanInstance, VENDOR_INTEL, VENDOR_NVIDIA,
};
pub use kernel_pass::{
    Binding, BufferId, BufferSpec, KernelCompletion, KernelPass, OwnedBytes, PassLayout, Step,
    MAX_PUSH_CONSTANT_WORDS, MAX_STAGE_STAMPS,
};
pub use kernels::{Kernel, COPY_WORDS, LCG_CHAIN, LINE_SUMS, STAMP_LINES};
pub use ledger::{frame_sized, ImportKind, LedgerSnapshot};
pub use line_sums::{
    frame_line_sums, line_sums, pack_csi2_raw10, pack_unpacked16, FrameLayout, LayoutError,
    LineSums, Packing, CSI2_GROUP_BYTES, CSI2_GROUP_PIXELS, SAMPLE_MASK,
};
pub use line_sums_pass::{LineSumsPass, PassFacts, PassOutcome};
pub use probe::{
    driver_version_string, run_probe, Check, DeviceReport, DriverReport, ExternalHandleReport,
    FormatModifiers, ImportCheck, LimitsReport, MemoryHeapReport, MemoryTypeReport, ModifierReport,
    ProbeConfig, ProbeReport, QueueFamilyReport, Verdict,
};
pub use recovery::{
    DeviceLoss, L2Reason, LaneSwitch, OutputSequence, Recovery, SequenceGap, StreamLane, L2_LOSSES,
    L2_LOSS_WINDOW_FRAMES,
};
pub use stamp_pass::{stamp_word, StampOutcome, StampPass, STAMP_LINE_BYTES, STAMP_WORDS_PER_LINE};
pub use sysfs::{
    card_dir, gpu_frequency, render_node_power, ActualFrequency, GpuFrequency, RenderNodePower,
    DRM_CLASS_DIR,
};
pub use timeline::{
    Anchor, CalibrationSample, CalibrationSet, GpuTimeline, QueueState,
    CALIBRATION_INTERVAL_FRAMES, CALIBRATION_SAMPLES,
};

/// The names of the bits set in a Vulkan flag set, as ash prints them
/// (`["COMPUTE", "TRANSFER"]`); an empty set gives an empty list.
pub(crate) fn flag_names<T: std::fmt::Debug>(flags: T) -> Vec<String> {
    format!("{flags:?}")
        .split(" | ")
        .filter(|name| !name.is_empty())
        .map(str::to_owned)
        .collect()
}

#[cfg(test)]
mod tests {
    use ash::vk;

    use super::flag_names;

    #[test]
    fn flag_names_lists_each_bit() {
        assert_eq!(
            flag_names(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS),
            ["GRAPHICS", "COMPUTE"]
        );
        assert!(flag_names(vk::QueueFlags::empty()).is_empty());
    }
}
