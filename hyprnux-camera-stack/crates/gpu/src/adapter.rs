//! The adapter rule (design §2, "Adapter"): which Vulkan device the frame path
//! runs on, decided by one function, [`choose_adapter`].
//!
//! 1. Every physical device the loader reports is a candidate, keyed by its
//!    DRM render node and its PCI address, and listed with its vendor, type,
//!    driver, Vulkan version, missing extensions and whether it imports a
//!    dma-buf as a storage buffer.
//! 2. A configured render node or PCI address is a filter, not a hint
//!    ([`AdapterFilter`]): a device it does not name is left out, never used
//!    as a fallback.
//! 3. An NVIDIA device is refused by policy, before anything is created on
//!    it. It stays in the list, with that reason.
//! 4. A device without a render node, below Vulkan 1.3, missing a required
//!    extension, or whose DMA_BUF_EXT handle is not IMPORTABLE for
//!    STORAGE_BUFFER usage is refused.
//! 5. The others are tried in order: integrated GPUs first, then the lower
//!    render minor. Neither a power preference nor the loader's order plays a
//!    part.
//! 6. The trial opens the device, imports the real input ring, and runs the
//!    line-sums kernel [`TRIAL_SUBMISSIONS_PER_SLOT`] times on every slot,
//!    each time on a new frame that the caller's producer has just written
//!    through its normal path ([`TrialProducer`]). Every line must equal the
//!    CPU reference.
//! 7. The first device that passes is returned, open. When none passes, a
//!    typed error lists every candidate with its reason.
//!
//! The trial checks the input lane, not a kernel: the line sums are a
//! checksum of every byte of the frame, so they stay the trial's dispatch once
//! the ISP kernels exist.

use std::fmt;

use ash::vk;
use hyprnux_camera_stack_uapi::{DeviceMapping, DmaBuf};
use serde::Serialize;

use crate::device::REQUIRED_EXTENSIONS;
use crate::instance::Adapter;
use crate::probe::{driver_report, external_buffer, DriverReport};
use crate::{
    AdapterSummary, ComputeDevice, FrameLayout, GpuError, ImportFacts, ImportMemoryType,
    ImportedBuffer, LineSums, LineSumsPass, PciAddress, RenderMinor, VulkanInstance, VENDOR_NVIDIA,
};

/// Submissions of every ring slot in a trial (pm decision, 2026-11-15). The
/// first submission after an import passes even on an incoherent lane: S1
/// saw frame 0 equal with no producer write-back [measured], because the
/// kernel writes back a newly bound object [deduced]. So the lane is judged
/// on the later submissions, each on a new frame.
pub const TRIAL_SUBMISSIONS_PER_SLOT: u32 = 2;

/// Which devices the configuration allows: each field given must match.
/// With neither, every device is a candidate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct AdapterFilter {
    pub render_minor: Option<RenderMinor>,
    pub pci_address: Option<PciAddress>,
}

impl AdapterFilter {
    /// Whether `adapter` is a device the filter names.
    pub fn matches(&self, adapter: &AdapterSummary) -> bool {
        self.render_minor
            .is_none_or(|minor| adapter.render_minor == Some(minor))
            && self
                .pci_address
                .as_ref()
                .is_none_or(|address| adapter.pci_address.as_ref() == Some(address))
    }
}

impl fmt::Display for AdapterFilter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.render_minor, &self.pci_address) {
            (None, None) => formatter.write_str("no filter"),
            (Some(minor), None) => write!(formatter, "filter renderD{minor}"),
            (None, Some(address)) => write!(formatter, "filter PCI {address}"),
            (Some(minor), Some(address)) => {
                write!(formatter, "filter renderD{minor} and PCI {address}")
            }
        }
    }
}

/// One buffer of the real input ring, as the trial imports it: the dma-buf
/// lane's dma-buf or the host-pointer lane's device mapping.
#[derive(Clone, Copy)]
pub enum RingInput<'a> {
    DmaBuf(&'a DmaBuf),
    HostMapping(&'a DeviceMapping),
}

impl<'a> RingInput<'a> {
    /// Imports this buffer on `device`, by its lane: the trial's import, and
    /// a recovered device's re-import of the same ring (the same fds).
    pub fn import<'d>(
        self,
        device: &'d ComputeDevice<'_>,
        memory_type: ImportMemoryType,
    ) -> Result<ImportedBuffer<'d>, GpuError>
    where
        'a: 'd,
    {
        match self {
            Self::DmaBuf(dma_buf) => device.import_dma_buf(dma_buf, memory_type),
            Self::HostMapping(mapping) => device.import_host_mapping(mapping, memory_type),
        }
    }
}

/// The input ring the trial imports: every slot holds a frame of `layout`.
pub struct TrialRing<'a> {
    layout: FrameLayout,
    inputs: Vec<RingInput<'a>>,
}

impl<'a> TrialRing<'a> {
    /// Refuses a ring of no slot.
    pub fn new(layout: FrameLayout, inputs: Vec<RingInput<'a>>) -> Result<Self, GpuError> {
        if inputs.is_empty() {
            return Err(GpuError::NoInputs);
        }
        Ok(Self { layout, inputs })
    }
}

/// Writes the trial's frames into the ring, as the stream's producer will.
pub trait TrialProducer {
    /// Writes a frame into slot `slot` through the producer's normal path
    /// (its write-back included), a different frame for each (`slot`,
    /// `round`), and returns the CPU reference of every line of what it
    /// wrote. An error stops the rule: it is not the device's fault.
    fn produce(
        &mut self,
        slot: usize,
        round: u32,
    ) -> Result<Vec<LineSums>, Box<dyn std::error::Error + Send + Sync>>;
}

/// What the rule made of one device.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum CandidateOutcome {
    /// The configured filter does not name it.
    FilteredOut,
    /// An NVIDIA device: never opened, by policy.
    NvidiaByPolicy,
    /// It reports no DRM render node (VK_EXT_physical_device_drm).
    NoRenderNode,
    /// It reports a Vulkan version below 1.3 (see its `api_version`).
    VulkanTooOld,
    /// It lacks extensions the frame path needs (see `missing_extensions`).
    MissingExtensions,
    /// DMA_BUF_EXT is not IMPORTABLE for STORAGE_BUFFER usage.
    DmaBufNotImportable,
    /// Eligible, but a device earlier in the order was chosen.
    NotTried,
    /// Creating the device failed.
    OpenFailed { error: String },
    /// The trial imported the ring and dispatched, and failed.
    TrialFailed { trial: TrialReport },
    /// The trial passed: this is the device.
    Chosen { trial: TrialReport },
}

impl CandidateOutcome {
    /// The outcome's kind, as the report spells it.
    pub fn name(&self) -> &'static str {
        match self {
            Self::FilteredOut => "filtered-out",
            Self::NvidiaByPolicy => "nvidia-by-policy",
            Self::NoRenderNode => "no-render-node",
            Self::VulkanTooOld => "vulkan-too-old",
            Self::MissingExtensions => "missing-extensions",
            Self::DmaBufNotImportable => "dma-buf-not-importable",
            Self::NotTried => "not-tried",
            Self::OpenFailed { .. } => "open-failed",
            Self::TrialFailed { .. } => "trial-failed",
            Self::Chosen { .. } => "chosen",
        }
    }

    /// The trial, for a device that was tried.
    pub fn trial(&self) -> Option<&TrialReport> {
        match self {
            Self::TrialFailed { trial } | Self::Chosen { trial } => Some(trial),
            _ => None,
        }
    }
}

/// One device the loader reported, and what the rule made of it.
#[derive(Debug, Clone, Serialize)]
pub struct Candidate {
    /// Its position in the loader's enumeration, for the record: the rule
    /// does not use it.
    pub enumeration_index: usize,
    pub adapter: AdapterSummary,
    /// VkPhysicalDeviceType, as ash prints it.
    pub device_type: String,
    pub integrated: bool,
    pub driver: DriverReport,
    pub missing_extensions: Vec<String>,
    /// DMA_BUF_EXT is IMPORTABLE for STORAGE_BUFFER usage.
    pub dma_buf_storage_import: bool,
    pub matches_filter: bool,
    /// A logical device was created on it (for the trial). Never true for an
    /// NVIDIA device.
    pub device_created: bool,
    pub outcome: CandidateOutcome,
}

impl Candidate {
    /// Screens `adapter` (the `index`-th the loader reported) against the
    /// filter, the policy and the requirements, with instance queries only.
    fn screen(
        instance: &VulkanInstance,
        index: usize,
        adapter: &Adapter,
        filter: &AdapterFilter,
    ) -> Self {
        let summary = adapter.summary.clone();
        let missing_extensions: Vec<String> = REQUIRED_EXTENSIONS
            .iter()
            .filter(|name| !adapter.has_extension(name))
            .map(|name| name.to_string_lossy().into_owned())
            .collect();
        let dma_buf_storage_import = vk::ExternalMemoryFeatureFlags::from_raw(
            external_buffer(
                instance,
                adapter,
                vk::ExternalMemoryHandleTypeFlags::DMA_BUF_EXT,
                ash::ext::external_memory_dma_buf::NAME,
            )
            .feature_bits,
        )
        .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE);
        let matches_filter = filter.matches(&summary);
        let outcome = if !matches_filter {
            CandidateOutcome::FilteredOut
        } else if summary.vendor_id == VENDOR_NVIDIA {
            CandidateOutcome::NvidiaByPolicy
        } else if summary.render_minor.is_none() {
            CandidateOutcome::NoRenderNode
        } else if adapter.properties.api_version < vk::API_VERSION_1_3 {
            CandidateOutcome::VulkanTooOld
        } else if !missing_extensions.is_empty() {
            CandidateOutcome::MissingExtensions
        } else if !dma_buf_storage_import {
            CandidateOutcome::DmaBufNotImportable
        } else {
            CandidateOutcome::NotTried
        };
        Self {
            enumeration_index: index,
            adapter: summary,
            device_type: format!("{:?}", adapter.properties.device_type),
            integrated: adapter.properties.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
            driver: driver_report(instance, adapter),
            missing_extensions,
            dma_buf_storage_import,
            matches_filter,
            device_created: false,
            outcome,
        }
    }

    /// The order key of the rule: integrated first, then the lower render
    /// minor (a device without one last).
    fn order_key(&self) -> (bool, u32) {
        (
            !self.integrated,
            self.adapter.render_minor.map_or(u32::MAX, RenderMinor::get),
        )
    }
}

impl fmt::Display for Candidate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let adapter = &self.adapter;
        write!(
            formatter,
            "{} (vendor {:#06x}, ",
            adapter.name, adapter.vendor_id
        )?;
        match adapter.render_minor {
            Some(minor) => write!(formatter, "renderD{minor}")?,
            None => formatter.write_str("no render node")?,
        }
        match &adapter.pci_address {
            Some(address) => write!(formatter, ", PCI {address}): ")?,
            None => formatter.write_str(", no PCI address): ")?,
        }
        match &self.outcome {
            CandidateOutcome::FilteredOut => formatter.write_str("filtered out"),
            CandidateOutcome::NvidiaByPolicy => formatter.write_str("refused, NVIDIA by policy"),
            CandidateOutcome::NoRenderNode => formatter.write_str("refused, no render node"),
            CandidateOutcome::VulkanTooOld => write!(
                formatter,
                "refused, Vulkan {} is below 1.3",
                adapter.api_version
            ),
            CandidateOutcome::MissingExtensions => {
                write!(formatter, "refused, lacks {:?}", self.missing_extensions)
            }
            CandidateOutcome::DmaBufNotImportable => {
                formatter.write_str("refused, DMA_BUF_EXT is not importable as a storage buffer")
            }
            CandidateOutcome::NotTried => formatter.write_str("eligible, not tried"),
            CandidateOutcome::OpenFailed { error } => {
                write!(formatter, "refused, did not open: {error}")
            }
            CandidateOutcome::TrialFailed { trial } => {
                write!(formatter, "refused, trial failed: {trial}")
            }
            CandidateOutcome::Chosen { .. } => formatter.write_str("chosen"),
        }
    }
}

/// The candidates of a typed error, one after the other.
pub(crate) fn candidate_list(candidates: &[Candidate]) -> String {
    if candidates.is_empty() {
        return "none, the loader reported no device".to_owned();
    }
    candidates
        .iter()
        .map(Candidate::to_string)
        .collect::<Vec<_>>()
        .join("; ")
}

/// One submission of the trial.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TrialSubmission {
    pub slot: usize,
    pub round: u32,
    /// Lines compared with the reference: the frame's height.
    pub lines: u32,
    pub mismatched_lines: u32,
    pub first_mismatched_line: Option<u32>,
    pub gpu_us: Option<f64>,
}

/// The trial of one device on the real input ring.
#[derive(Debug, Clone, Serialize)]
pub struct TrialReport {
    pub slots: usize,
    pub submissions_per_slot: u32,
    /// The imports of the ring's slots, in slot order.
    pub imports: Vec<ImportFacts>,
    pub submissions: Vec<TrialSubmission>,
    /// Every slot's references differ between its submissions: each
    /// submission read a frame the producer had just written, not one the
    /// first submission's side effect could have made visible.
    pub fresh_frames: bool,
    /// Why the trial stopped, when the device failed it (an import refused,
    /// a dispatch failed).
    pub error: Option<String>,
    pub pass: bool,
}

impl TrialReport {
    /// The trial's verdict. It fails with no slot or no submission, with an
    /// import or a submission count short of the ring, with frames that were
    /// not new, with an error, or with any line unequal.
    pub fn passed(&self) -> bool {
        let slots_judged = (0..self.slots).all(|slot| {
            let rounds = self
                .submissions
                .iter()
                .filter(|submission| submission.slot == slot)
                .count();
            rounds >= TRIAL_SUBMISSIONS_PER_SLOT as usize
        });
        self.slots > 0
            && self.error.is_none()
            && self.fresh_frames
            && self.imports.len() == self.slots
            && self.submissions_per_slot >= TRIAL_SUBMISSIONS_PER_SLOT
            && slots_judged
            && self.submissions.len() == self.slots * self.submissions_per_slot as usize
            && self
                .submissions
                .iter()
                .all(|submission| submission.lines > 0 && submission.mismatched_lines == 0)
    }
}

impl fmt::Display for TrialReport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(error) = &self.error {
            return formatter.write_str(error);
        }
        let failed: Vec<String> = self
            .submissions
            .iter()
            .filter(|submission| submission.mismatched_lines > 0)
            .map(|submission| {
                format!(
                    "slot {} round {}: {} lines differ",
                    submission.slot, submission.round, submission.mismatched_lines
                )
            })
            .collect();
        if failed.is_empty() && !self.fresh_frames {
            return formatter.write_str("the producer wrote the same frame twice");
        }
        formatter.write_str(&failed.join(", "))
    }
}

/// What the rule decided, for reports.
#[derive(Debug, Clone, Serialize)]
pub struct AdapterChoice {
    pub filter: AdapterFilter,
    pub chosen: AdapterSummary,
    /// Every device the loader reported, in the rule's order, with what the
    /// rule made of it.
    pub candidates: Vec<Candidate>,
}

/// Applies the adapter rule: returns the first device, in the rule's order,
/// that the filter names, the policy and requirements allow, and whose trial
/// on `ring` with frames from `producer` passes, already open. When none
/// passes, the error lists every candidate with its reason. A producer
/// failure stops the rule with that error.
pub fn choose_adapter<'i>(
    instance: &'i VulkanInstance,
    filter: &AdapterFilter,
    ring: &TrialRing<'_>,
    producer: &mut dyn TrialProducer,
) -> Result<(ComputeDevice<'i>, AdapterChoice), GpuError> {
    let mut adapters: Vec<Option<Adapter>> = instance.adapters()?.into_iter().map(Some).collect();
    let mut candidates: Vec<Candidate> = adapters
        .iter()
        .flatten()
        .enumerate()
        .map(|(index, adapter)| Candidate::screen(instance, index, adapter, filter))
        .collect();
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&index| candidates[index].order_key());

    let mut chosen: Option<(usize, ComputeDevice<'i>)> = None;
    for &index in &order {
        if chosen.is_some() || !matches!(candidates[index].outcome, CandidateOutcome::NotTried) {
            continue;
        }
        let Some(adapter) = adapters[index].take() else {
            continue;
        };
        let device = match ComputeDevice::open_adapter(instance, adapter) {
            Ok(device) => device,
            Err(error) => {
                candidates[index].outcome = CandidateOutcome::OpenFailed {
                    error: error.to_string(),
                };
                continue;
            }
        };
        candidates[index].device_created = true;
        let trial = run_trial(&device, ring, producer)?;
        if trial.pass {
            candidates[index].outcome = CandidateOutcome::Chosen { trial };
            chosen = Some((index, device));
        } else {
            candidates[index].outcome = CandidateOutcome::TrialFailed { trial };
        }
    }

    let ordered: Vec<Candidate> = order
        .iter()
        .map(|&index| candidates[index].clone())
        .collect();
    match chosen {
        Some((index, device)) => Ok((
            device,
            AdapterChoice {
                filter: filter.clone(),
                chosen: candidates[index].adapter.clone(),
                candidates: ordered,
            },
        )),
        None => Err(GpuError::NoAdapterPassed {
            filter: filter.clone(),
            candidates: ordered,
        }),
    }
}

/// The trial of `device`: a failure of the device is recorded in the report,
/// a failure of the producer is returned.
fn run_trial(
    device: &ComputeDevice<'_>,
    ring: &TrialRing<'_>,
    producer: &mut dyn TrialProducer,
) -> Result<TrialReport, GpuError> {
    let mut report = TrialReport {
        slots: ring.inputs.len(),
        submissions_per_slot: TRIAL_SUBMISSIONS_PER_SLOT,
        imports: Vec::new(),
        submissions: Vec::new(),
        fresh_frames: false,
        error: None,
        pass: false,
    };
    match dispatch_trial(device, ring, producer, &mut report) {
        Ok(()) => {}
        Err(error @ GpuError::TrialProducer(_)) => return Err(error),
        Err(error) => report.error = Some(error.to_string()),
    }
    report.pass = report.passed();
    Ok(report)
}

/// Imports the ring, then submits every slot [`TRIAL_SUBMISSIONS_PER_SLOT`]
/// times, round by round, each on a frame the producer has just written.
fn dispatch_trial(
    device: &ComputeDevice<'_>,
    ring: &TrialRing<'_>,
    producer: &mut dyn TrialProducer,
    report: &mut TrialReport,
) -> Result<(), GpuError> {
    let imports = ring
        .inputs
        .iter()
        .map(|input| input.import(device, ImportMemoryType::Lowest))
        .collect::<Result<Vec<ImportedBuffer<'_>>, _>>()?;
    report.imports = imports.iter().map(|input| input.facts().clone()).collect();
    let mut pass = LineSumsPass::new(device, ring.layout, &imports)?;
    let height = ring.layout.height();
    let mut previous: Vec<Option<Vec<LineSums>>> = vec![None; imports.len()];
    let mut fresh = true;
    for round in 0..TRIAL_SUBMISSIONS_PER_SLOT {
        for (slot, last) in previous.iter_mut().enumerate() {
            let reference = producer
                .produce(slot, round)
                .map_err(GpuError::TrialProducer)?;
            if reference.len() != height as usize {
                return Err(GpuError::TrialProducer(
                    format!(
                        "the reference of slot {slot} holds {} lines, a frame {height}",
                        reference.len()
                    )
                    .into(),
                ));
            }
            let in_flight = pass.submit(slot)?;
            let outcome = pass.complete(in_flight)?;
            let mismatched: Vec<u32> = (0u32..)
                .zip(outcome.sums.iter().zip(&reference))
                .filter(|(_, (found, expected))| found != expected)
                .map(|(line, _)| line)
                .collect();
            report.submissions.push(TrialSubmission {
                slot,
                round,
                lines: height,
                mismatched_lines: u32::try_from(mismatched.len()).unwrap_or(u32::MAX),
                first_mismatched_line: mismatched.first().copied(),
                gpu_us: outcome.gpu_time_ns.map(|nanoseconds| nanoseconds / 1e3),
            });
            if let Some(last) = last.as_ref() {
                fresh &= *last != reference;
            }
            *last = Some(reference);
        }
    }
    report.fresh_frames = fresh;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn summary(vendor_id: u32, minor: Option<i64>, pci: Option<&str>) -> AdapterSummary {
        AdapterSummary {
            name: "device".into(),
            vendor_id,
            device_id: 0,
            api_version: "1.4.0".into(),
            render_minor: minor.map(|minor| RenderMinor::new(minor).unwrap()),
            primary_minor: None,
            pci_address: pci.map(|address| PciAddress::parse(address).unwrap()),
        }
    }

    #[test]
    fn a_filter_names_devices_by_every_field_it_gives() {
        let intel = summary(0x8086, Some(128), Some("0000:00:02.0"));
        let nvidia = summary(VENDOR_NVIDIA, Some(129), Some("0000:01:00.0"));
        let bare = summary(0x8086, None, None);
        let any = AdapterFilter::default();
        assert!(any.matches(&intel) && any.matches(&nvidia) && any.matches(&bare));
        let minor = AdapterFilter {
            render_minor: Some(RenderMinor::new(129).unwrap()),
            pci_address: None,
        };
        assert!(!minor.matches(&intel) && minor.matches(&nvidia) && !minor.matches(&bare));
        let pci = AdapterFilter {
            render_minor: None,
            pci_address: Some(PciAddress::parse("0000:00:02.0").unwrap()),
        };
        assert!(pci.matches(&intel) && !pci.matches(&nvidia) && !pci.matches(&bare));
        let both = AdapterFilter {
            render_minor: Some(RenderMinor::FIRST),
            pci_address: Some(PciAddress::parse("0000:01:00.0").unwrap()),
        };
        assert!(!both.matches(&intel) && !both.matches(&nvidia));
        assert_eq!(any.to_string(), "no filter");
        assert_eq!(minor.to_string(), "filter renderD129");
        assert_eq!(pci.to_string(), "filter PCI 0000:00:02.0");
    }

    fn submission(slot: usize, round: u32, mismatched_lines: u32) -> TrialSubmission {
        TrialSubmission {
            slot,
            round,
            lines: 2176,
            mismatched_lines,
            first_mismatched_line: (mismatched_lines > 0).then_some(7),
            gpu_us: None,
        }
    }

    fn import() -> ImportFacts {
        ImportFacts {
            kind: crate::ImportKind::DmaBuf,
            handle_type: "DMA_BUF_EXT".into(),
            size_bytes: 0,
            usage: Vec::new(),
            usage_flags: vk::BufferUsageFlags::STORAGE_BUFFER,
            buffer_handle: 0,
            handle_memory_type_bits: 0,
            buffer_memory_type_bits: 0,
            memory_type_choice: ImportMemoryType::Lowest,
            memory_type_index: 0,
            memory_type_flags: Vec::new(),
            dedicated_required: false,
            dedicated_preferred: false,
            dedicated_used: false,
        }
    }

    fn clean_trial(slots: usize) -> TrialReport {
        TrialReport {
            slots,
            submissions_per_slot: TRIAL_SUBMISSIONS_PER_SLOT,
            imports: vec![import(); slots],
            submissions: (0..TRIAL_SUBMISSIONS_PER_SLOT)
                .flat_map(|round| (0..slots).map(move |slot| submission(slot, round, 0)))
                .collect(),
            fresh_frames: true,
            error: None,
            pass: false,
        }
    }

    #[test]
    fn a_trial_passes_only_on_every_slot_twice_with_new_frames() {
        assert!(clean_trial(4).passed());
        assert!(!clean_trial(0).passed(), "no slot");
        let mut once = clean_trial(4);
        once.submissions.retain(|submission| submission.round == 0);
        assert!(!once.passed(), "one submission per slot");
        let mut second_differs = clean_trial(4);
        second_differs.submissions[5].mismatched_lines = 3;
        assert!(!second_differs.passed(), "a line differs in round 1");
        assert_eq!(second_differs.to_string(), "slot 1 round 1: 3 lines differ");
        let mut stale = clean_trial(4);
        stale.fresh_frames = false;
        assert!(!stale.passed(), "the same frame twice");
        assert_eq!(stale.to_string(), "the producer wrote the same frame twice");
        let mut short = clean_trial(4);
        short.imports.pop();
        assert!(!short.passed(), "an import missing");
        let mut failed = clean_trial(4);
        failed.error = Some("vkQueueSubmit2 failed".into());
        assert!(!failed.passed(), "an error");
        let mut skewed = clean_trial(4);
        skewed.submissions[7].slot = 0;
        assert!(!skewed.passed(), "slot 3 judged once");
        let mut empty_lines = clean_trial(4);
        empty_lines.submissions[0].lines = 0;
        assert!(!empty_lines.passed(), "a submission of no line");
    }

    fn candidate(vendor_id: u32, integrated: bool, minor: Option<i64>) -> Candidate {
        Candidate {
            enumeration_index: 0,
            adapter: summary(vendor_id, minor, None),
            device_type: String::new(),
            integrated,
            driver: DriverReport {
                id: None,
                name: None,
                info: None,
                conformance_version: None,
                version_raw: 0,
                version: String::new(),
            },
            missing_extensions: Vec::new(),
            dma_buf_storage_import: true,
            matches_filter: true,
            device_created: false,
            outcome: CandidateOutcome::NotTried,
        }
    }

    #[test]
    fn integrated_devices_come_first_then_the_lower_minor() {
        let mut candidates = [
            candidate(VENDOR_NVIDIA, false, Some(128)),
            candidate(0x8086, true, Some(130)),
            candidate(0x1002, false, None),
            candidate(0x8086, true, Some(129)),
        ];
        candidates.sort_by_key(Candidate::order_key);
        let minors: Vec<_> = candidates
            .iter()
            .map(|candidate| candidate.adapter.render_minor.map(RenderMinor::get))
            .collect();
        assert_eq!(minors, [Some(129), Some(130), Some(128), None]);
    }

    #[test]
    fn the_typed_error_lists_every_candidate_with_its_reason() {
        let mut nvidia = candidate(VENDOR_NVIDIA, false, Some(129));
        nvidia.outcome = CandidateOutcome::NvidiaByPolicy;
        let mut intel = candidate(0x8086, true, Some(128));
        intel.outcome = CandidateOutcome::FilteredOut;
        let error = GpuError::NoAdapterPassed {
            filter: AdapterFilter {
                render_minor: Some(RenderMinor::new(129).unwrap()),
                pci_address: None,
            },
            candidates: vec![intel, nvidia],
        };
        let text = error.to_string();
        assert!(text.contains("filter renderD129"), "{text}");
        assert!(
            text.contains("renderD128, no PCI address): filtered out"),
            "{text}"
        );
        assert!(
            text.contains("renderD129, no PCI address): refused, NVIDIA by policy"),
            "{text}"
        );
        assert_eq!(candidate_list(&[]), "none, the loader reported no device");
        assert_eq!(CandidateOutcome::NvidiaByPolicy.name(), "nvidia-by-policy");
        assert!(CandidateOutcome::FilteredOut.trial().is_none());
    }
}
