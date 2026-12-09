//! The S7 bench: the adapter choice (design §2, "Adapter"; gate P8).
//!
//! The parent (`s7`) runs this tool again as a child (`s7-arm`), once per arm
//! ([`ARMS`]). Each child starts with every Vulkan loader variable removed,
//! then gets its arm's one setting: VK_ICD_FILENAMES naming the Intel
//! manifest (the reference), nothing at all (the NVIDIA ICD loads and its GPU
//! is enumerated: P8), VK_LOADER_DRIVERS_SELECT=*intel* or
//! VK_LOADER_DRIVERS_DISABLE=*nvidia*. Some arms also give a filter, a lane
//! or a producer write-back. Every child runs with VK_LOADER_DEBUG=driver;
//! its stderr, the loader's log included, is kept beside its report.
//!
//! A child applies the adapter rule ([`choose_adapter`]) to each run's real
//! input ring, with the S1 producer writing the trial's frames. It then runs
//! the S1 line-sums bench (cold) on the chosen device and writes every
//! frame's GPU sums to a `.sums` file: s, w and c of each line, little-endian
//! u32. Arms that test only the rule (`--rule-only`) stop after it. The child
//! records which ICD libraries the process mapped and the render nodes'
//! runtime_status before and after each run.
//!
//! The parent reads runtime_status around every child, compares each arm's
//! sums byte for byte with the reference's, and judges:
//! - every child exits without a crash;
//! - renderD128, the Intel GPU, is chosen in every line-sums run whatever
//!   the loader setting, and the bytes equal the reference's;
//! - a filter naming the NVIDIA GPU ends in the typed refusal listing the
//!   candidates (NVIDIA refused by policy, Intel filtered out). The filter
//!   is strict ([`FORCED_NVIDIA_POLICY`]), so there is no fallback;
//! - no device is ever created on the NVIDIA GPU.
//!
//! What the loader does with each variable, and whether the trial catches
//! an incoherent lane, is recorded but does not gate.
//!
//! The line sums stand in for the ISP ([`STAND_IN_NOTE`]).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    choose_adapter, render_node_power, AdapterChoice, AdapterFilter, Candidate, CandidateOutcome,
    ComputeDevice, GpuError, ImportMemoryType, LineSums, RenderMinor, RenderNodePower, TrialReport,
    VulkanInstance, VENDOR_INTEL, VENDOR_NVIDIA,
};
use hyprnux_camera_stack_uapi::UdmabufDevice;
use serde::{Deserialize, Serialize};

use crate::s1::{
    run_one_on_ring, CacheMode, InputLane, ProducerWriteBack, Ring, RunReport, S1Config, HEIGHT,
    VARIANTS,
};
use crate::s4::{lane_name, Gate};

/// The runs of a line-sums arm, in order, all cold: (variant index, frames).
/// One variant (b, CSI-2 RAW10 at the tight stride) at 60 frames, then
/// variant a at the full 300.
pub const RUNS: [(usize, u64); 2] = [(1, 60), (0, 300)];

/// Bytes of one line in a `.sums` file: s, w and c, little-endian u32.
pub const SUMS_LINE_BYTES: u64 = 12;

/// The loader variables a child records. The parent removes all of them
/// from a child's environment before setting the arm's one.
pub const LOADER_VARIABLES: [&str; 6] = [
    "VK_ICD_FILENAMES",
    "VK_DRIVER_FILES",
    "VK_ADD_DRIVER_FILES",
    "VK_LOADER_DRIVERS_SELECT",
    "VK_LOADER_DRIVERS_DISABLE",
    "VK_LOADER_DEBUG",
];

/// The Intel ICD manifest of the reference arm.
pub const INTEL_ICD: &str = "/usr/share/vulkan/icd.d/intel_icd.json";

/// The parent's report, in the output directory.
pub const REPORT_NAME: &str = "s7-report.json";

/// Why a forced NVIDIA ends in an error and not on renderD128.
pub const FORCED_NVIDIA_POLICY: &str = "strict filter, no fallback: a configured render node or \
     PCI address is a filter, not a hint (design §2), so a filter naming the NVIDIA GPU leaves no \
     device to try, and the rule returns the typed error that lists every candidate with its \
     reason. That error is what the next rung of the fallback ladder (L2, built by S8) reacts to; \
     S7 only shows that it is typed and that nothing crashes.";

/// What stands in for the ISP, and what is re-run once it exists.
pub const STAND_IN_NOTE: &str = "the -isp kernels do not exist yet: the line-sums pass and its \
     CPU reference stand in for them. The trial keeps the line sums once the ISP exists (they are \
     a checksum of every input byte, so they test the lane); the line-sums arms are re-run with \
     the ISP's output compared across the loader settings instead of the sums.";

/// How an arm's child finds its Vulkan drivers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum LoaderSetting {
    /// VK_ICD_FILENAMES names the Intel manifest alone.
    IntelIcdOnly,
    /// No loader variable: every installed ICD loads.
    Unset,
    /// VK_LOADER_DRIVERS_SELECT=*intel*.
    DriversSelectIntel,
    /// VK_LOADER_DRIVERS_DISABLE=*nvidia*.
    DriversDisableNvidia,
}

impl LoaderSetting {
    /// The one variable the arm sets, and its value.
    pub fn variable(self) -> Option<(&'static str, &'static str)> {
        match self {
            Self::IntelIcdOnly => Some(("VK_ICD_FILENAMES", INTEL_ICD)),
            Self::Unset => None,
            Self::DriversSelectIntel => Some(("VK_LOADER_DRIVERS_SELECT", "*intel*")),
            Self::DriversDisableNvidia => Some(("VK_LOADER_DRIVERS_DISABLE", "*nvidia*")),
        }
    }
}

/// The filter an arm configures.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Target {
    /// No filter.
    Any,
    /// The Intel GPU's PCI address.
    IntelPci,
    /// The NVIDIA GPU's render minor.
    NvidiaRenderMinor,
    /// The NVIDIA GPU's PCI address.
    NvidiaPci,
}

/// What an arm shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Role {
    /// The Intel-only reference: its sums are what the others must equal.
    Reference,
    /// NVIDIA's ICD visible, VK_ICD_FILENAMES unset.
    P8,
    /// Another loader setting, lane or filter that must give the same bytes.
    LineSums,
    /// A filter naming the NVIDIA GPU: the rule alone, refused.
    ForcedNvidia,
    /// Lane udmabuf with no producer write-back: the rule alone, to see the
    /// trial refuse an incoherent lane (recorded, not gating).
    TrialControl,
}

/// One child run of the bench.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Arm {
    pub name: &'static str,
    pub loader: LoaderSetting,
    pub target: Target,
    pub lane: InputLane,
    pub write_back: ProducerWriteBack,
    pub role: Role,
}

impl Arm {
    /// The arm applies the rule and stops.
    pub fn rule_only(&self) -> bool {
        matches!(self.role, Role::ForcedNvidia | Role::TrialControl)
    }

    /// The arm's runs: every one of [`RUNS`], or the first alone for the
    /// rule.
    pub fn runs(&self) -> &'static [(usize, u64)] {
        if self.rule_only() {
            &RUNS[..1]
        } else {
            &RUNS
        }
    }

    pub fn report_name(&self) -> String {
        format!("s7-{}.json", self.name)
    }

    pub fn log_name(&self) -> String {
        format!("s7-{}.loader.log", self.name)
    }
}

const fn arm(
    name: &'static str,
    loader: LoaderSetting,
    target: Target,
    lane: InputLane,
    write_back: ProducerWriteBack,
    role: Role,
) -> Arm {
    Arm {
        name,
        loader,
        target,
        lane,
        write_back,
        role,
    }
}

/// Every arm, in run order.
pub const ARMS: [Arm; 10] = {
    use InputLane::{HostPointer, Udmabuf};
    use LoaderSetting::{DriversDisableNvidia, DriversSelectIntel, IntelIcdOnly, Unset};
    use ProducerWriteBack::{CacheLines, None as NoWriteBack};
    use Target::{Any, IntelPci, NvidiaPci, NvidiaRenderMinor};
    [
        arm(
            "intel-icd-only",
            IntelIcdOnly,
            Any,
            Udmabuf,
            CacheLines,
            Role::Reference,
        ),
        arm("icd-unset", Unset, Any, Udmabuf, CacheLines, Role::P8),
        arm(
            "icd-unset-host-pointer",
            Unset,
            Any,
            HostPointer,
            NoWriteBack,
            Role::LineSums,
        ),
        arm(
            "drivers-select-intel",
            DriversSelectIntel,
            Any,
            Udmabuf,
            CacheLines,
            Role::LineSums,
        ),
        arm(
            "drivers-disable-nvidia",
            DriversDisableNvidia,
            Any,
            Udmabuf,
            CacheLines,
            Role::LineSums,
        ),
        arm(
            "pci-filter-intel",
            Unset,
            IntelPci,
            Udmabuf,
            CacheLines,
            Role::LineSums,
        ),
        arm(
            "forced-render-minor-nvidia",
            Unset,
            NvidiaRenderMinor,
            Udmabuf,
            CacheLines,
            Role::ForcedNvidia,
        ),
        arm(
            "forced-pci-nvidia",
            Unset,
            NvidiaPci,
            Udmabuf,
            CacheLines,
            Role::ForcedNvidia,
        ),
        arm(
            "forced-render-minor-nvidia-intel-icd-only",
            IntelIcdOnly,
            NvidiaRenderMinor,
            Udmabuf,
            CacheLines,
            Role::ForcedNvidia,
        ),
        arm(
            "trial-control-udmabuf-no-write-back",
            IntelIcdOnly,
            Any,
            Udmabuf,
            NoWriteBack,
            Role::TrialControl,
        ),
    ]
};

/// `<stem of out>.<variant>-<frames>f.sums`, beside `out`.
pub fn sums_path(out: &Path, variant: &str, frames: u64) -> Result<PathBuf> {
    let stem = out
        .file_stem()
        .with_context(|| format!("{} has no file name", out.display()))?
        .to_string_lossy();
    Ok(out.with_file_name(format!("{stem}.{variant}-{frames}f.sums")))
}

/// The size of the sums of `frames` frames.
pub fn sums_bytes(frames: u64) -> u64 {
    frames * u64::from(HEIGHT) * SUMS_LINE_BYTES
}

/// One render node's power state, as a child or the parent read it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodePower {
    pub node: String,
    pub pci_address: Option<String>,
    pub vendor: Option<String>,
    pub runtime_status: Option<String>,
}

impl From<RenderNodePower> for NodePower {
    fn from(power: RenderNodePower) -> Self {
        Self {
            node: power.node,
            pci_address: power.pci_address,
            vendor: power.vendor,
            runtime_status: power.runtime_status,
        }
    }
}

/// Every render node's power state.
pub fn node_power(drm_class_dir: &Path) -> Result<Vec<NodePower>> {
    Ok(render_node_power(drm_class_dir)
        .with_context(|| format!("reading {}", drm_class_dir.display()))?
        .into_iter()
        .map(NodePower::from)
        .collect())
}

/// A device the rule saw, as a summary carries it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceSeen {
    pub enumeration_index: usize,
    pub name: String,
    pub vendor_id: u32,
    pub render_minor: Option<u32>,
    pub pci_address: Option<String>,
    pub integrated: bool,
    pub driver_name: Option<String>,
    /// The rule's outcome, as [`CandidateOutcome::name`] spells it.
    pub outcome: String,
    pub device_created: bool,
    pub trial: Option<TrialDigest>,
}

impl DeviceSeen {
    pub(crate) fn of(candidate: &Candidate) -> Self {
        let adapter = &candidate.adapter;
        Self {
            enumeration_index: candidate.enumeration_index,
            name: adapter.name.clone(),
            vendor_id: adapter.vendor_id,
            render_minor: adapter.render_minor.map(RenderMinor::get),
            pci_address: adapter
                .pci_address
                .as_ref()
                .map(|address| address.as_str().to_owned()),
            integrated: candidate.integrated,
            driver_name: candidate.driver.name.clone(),
            outcome: candidate.outcome.name().to_owned(),
            device_created: candidate.device_created,
            trial: candidate.outcome.trial().map(TrialDigest::of),
        }
    }

    fn is(&self, gpu: &GpuNode) -> bool {
        self.render_minor == Some(gpu.render_minor)
            && self.pci_address.as_deref() == Some(gpu.pci_address.as_str())
    }
}

/// A trial, in short.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrialDigest {
    pub pass: bool,
    pub submissions: usize,
    /// Mismatched lines of each round, summed over the slots.
    pub mismatched_lines_by_round: Vec<u64>,
    pub fresh_frames: bool,
    pub error: Option<String>,
}

impl TrialDigest {
    fn of(trial: &TrialReport) -> Self {
        let mut by_round = vec![0; trial.submissions_per_slot as usize];
        for submission in &trial.submissions {
            if let Some(total) = by_round.get_mut(submission.round as usize) {
                *total += u64::from(submission.mismatched_lines);
            }
        }
        Self {
            pass: trial.pass,
            submissions: trial.submissions.len(),
            mismatched_lines_by_round: by_round,
            fresh_frames: trial.fresh_frames,
            error: trial.error.clone(),
        }
    }
}

/// One run of an arm, in short.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunSummary {
    pub variant: String,
    /// `None` when the arm applies the rule alone.
    pub frames: Option<u64>,
    pub power_before: Vec<NodePower>,
    pub power_after: Vec<NodePower>,
    /// Every device the loader reported, in the rule's order.
    pub candidates: Vec<DeviceSeen>,
    pub chosen: Option<DeviceSeen>,
    /// The typed refusal (no device passed), as it reads.
    pub refusal: Option<String>,
    /// Any other error of the rule.
    pub error: Option<String>,
    pub run_pass: Option<bool>,
    pub sums_file: Option<String>,
    pub sums_bytes: Option<u64>,
}

/// One arm, in short: what the parent reads back.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmSummary {
    pub filter: String,
    pub lane: InputLane,
    pub write_back: ProducerWriteBack,
    pub rule_only: bool,
    /// The loader variables the child saw (absent ones as `null`).
    pub environment: BTreeMap<String, Option<String>>,
    pub loader_version: String,
    /// Vulkan driver libraries mapped into the child once the rule had run
    /// (`libvulkan_*`, anything named `nvidia`).
    pub icd_libraries_mapped: Vec<String>,
    pub runs: Vec<RunSummary>,
    /// Every run chose a device (and its run passed, on a line-sums arm).
    pub pass: bool,
}

/// The rule's full record of one run.
#[derive(Debug, Clone, Serialize)]
pub struct RunDetail {
    pub variant: &'static str,
    pub choice: Option<AdapterChoice>,
    /// The candidates of the typed refusal.
    pub refused_candidates: Option<Vec<Candidate>>,
    pub run: Option<RunReport>,
}

/// A child's report.
#[derive(Debug, Clone, Serialize)]
pub struct ArmReport {
    pub summary: ArmSummary,
    pub details: Vec<RunDetail>,
}

/// What a child runs.
#[derive(Debug, Clone)]
pub struct ArmConfig {
    /// The report; the sums files go beside it ([`sums_path`]).
    pub out: PathBuf,
    pub filter: AdapterFilter,
    pub lane: InputLane,
    pub write_back: ProducerWriteBack,
    pub rule_only: bool,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
}

/// The child: the rule and, unless `rule_only`, the line-sums run on each
/// of [`RUNS`]. A refusal or a failed run is recorded; an error that stops
/// the arm is returned.
pub fn run_arm(config: &ArmConfig) -> Result<ArmReport> {
    let environment = LOADER_VARIABLES
        .iter()
        .map(|name| {
            (
                (*name).to_owned(),
                std::env::var_os(name).map(|value| value.to_string_lossy().into_owned()),
            )
        })
        .collect();
    let instance = VulkanInstance::new()?;
    let udmabuf = match config.lane {
        InputLane::Udmabuf => Some(UdmabufDevice::open(&config.udmabuf_device)?),
        InputLane::HostPointer => None,
    };
    let wanted: &[(usize, u64)] = if config.rule_only { &RUNS[..1] } else { &RUNS };
    let mut runs = Vec::new();
    let mut details = Vec::new();
    for &(variant_index, frames) in wanted {
        let frames = (!config.rule_only).then_some(frames);
        let (summary, detail) =
            arm_run(&instance, udmabuf.as_ref(), config, variant_index, frames)?;
        runs.push(summary);
        details.push(detail);
    }
    // The instance is alive, so the loader still holds its drivers.
    let icd_libraries_mapped = mapped_icd_libraries()?;
    let pass = !runs.is_empty()
        && runs
            .iter()
            .all(|run| run.chosen.is_some() && (config.rule_only || run.run_pass == Some(true)));
    Ok(ArmReport {
        summary: ArmSummary {
            filter: config.filter.to_string(),
            lane: config.lane,
            write_back: config.write_back,
            rule_only: config.rule_only,
            environment,
            loader_version: instance.loader_version(),
            icd_libraries_mapped,
            runs,
            pass,
        },
        details,
    })
}

/// One run of a child: a ring of the variant, the rule on it, and the
/// line-sums run on the chosen device when `frames` is given.
fn arm_run(
    instance: &VulkanInstance,
    udmabuf: Option<&UdmabufDevice>,
    config: &ArmConfig,
    variant_index: usize,
    frames: Option<u64>,
) -> Result<(RunSummary, RunDetail)> {
    let variant = VARIANTS
        .get(variant_index)
        .with_context(|| format!("there is no variant {variant_index}"))?;
    let power_before = node_power(&config.drm_class_dir)?;
    let mut ring = Ring::new(udmabuf, variant, config.lane)?;
    let rule = {
        let (trial_ring, mut producer) =
            ring.trial(u64::try_from(variant_index)?, config.write_back)?;
        choose_adapter(instance, &config.filter, &trial_ring, &mut producer)
    };
    let mut summary = RunSummary {
        variant: variant.name.to_owned(),
        frames,
        power_before,
        power_after: Vec::new(),
        candidates: Vec::new(),
        chosen: None,
        refusal: None,
        error: None,
        run_pass: None,
        sums_file: None,
        sums_bytes: None,
    };
    let mut detail = RunDetail {
        variant: variant.name,
        choice: None,
        refused_candidates: None,
        run: None,
    };
    match rule {
        Ok((device, choice)) => {
            summary.candidates = choice.candidates.iter().map(DeviceSeen::of).collect();
            summary.chosen = choice
                .candidates
                .iter()
                .find(|candidate| matches!(candidate.outcome, CandidateOutcome::Chosen { .. }))
                .map(DeviceSeen::of);
            if let Some(frames) = frames {
                let render_minor = choice
                    .chosen
                    .render_minor
                    .context("the chosen device has no render node")?;
                let path = sums_path(&config.out, variant.name, frames)?;
                let run = run_keeping_sums(
                    &device,
                    &mut ring,
                    variant_index,
                    frames,
                    render_minor,
                    config,
                    &path,
                )?;
                summary.run_pass = Some(run.pass);
                summary.sums_file = path
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned());
                summary.sums_bytes = Some(
                    std::fs::metadata(&path)
                        .with_context(|| format!("reading {}", path.display()))?
                        .len(),
                );
                detail.run = Some(run);
            }
            detail.choice = Some(choice);
        }
        Err(error) => {
            let text = error.to_string();
            match error {
                GpuError::NoAdapterPassed { candidates, .. } => {
                    summary.candidates = candidates.iter().map(DeviceSeen::of).collect();
                    summary.refusal = Some(text);
                    detail.refused_candidates = Some(candidates);
                }
                _ => summary.error = Some(text),
            }
        }
    }
    summary.power_after = node_power(&config.drm_class_dir)?;
    Ok((summary, detail))
}

/// The S1 run of `frames` cold frames on `ring`, every frame's GPU sums
/// written to `path`, which must not exist.
fn run_keeping_sums(
    device: &ComputeDevice<'_>,
    ring: &mut Ring,
    variant_index: usize,
    frames: u64,
    render_minor: RenderMinor,
    config: &ArmConfig,
    path: &Path,
) -> Result<RunReport> {
    let s1 = S1Config {
        render_minor,
        udmabuf_device: config.udmabuf_device.clone(),
        drm_class_dir: config.drm_class_dir.clone(),
        frames,
        write_back: config.write_back,
        import_memory_type: ImportMemoryType::Lowest,
        unflushed_control: false,
        reimport_each_frame: false,
        lane: config.lane,
    };
    let file = File::create_new(path).with_context(|| format!("creating {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let mut sink = |sums: &[LineSums]| -> Result<()> {
        for line in sums {
            for word in [line.s, line.w, line.c] {
                writer.write_all(&word.to_le_bytes())?;
            }
        }
        Ok(())
    };
    let run = run_one_on_ring(
        device,
        ring,
        u64::try_from(variant_index)?,
        CacheMode::Cold,
        &s1,
        &mut sink,
    );
    writer
        .flush()
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(run)
}

/// The Vulkan driver libraries this process maps.
pub(crate) fn mapped_icd_libraries() -> Result<Vec<String>> {
    let maps = std::fs::read_to_string("/proc/self/maps").context("reading /proc/self/maps")?;
    let libraries: BTreeSet<&str> = maps
        .lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| is_driver_library(path))
        .collect();
    Ok(libraries.into_iter().map(str::to_owned).collect())
}

/// `libvulkan_<driver>.so` (Mesa) or anything named for NVIDIA
/// (`libGLX_nvidia.so.0` is NVIDIA's ICD); not the loader, `libvulkan.so.1`.
fn is_driver_library(path: &str) -> bool {
    let name = path.rsplit('/').next().unwrap_or(path);
    name.starts_with("libvulkan_") || name.to_ascii_lowercase().contains("nvidia")
}

/// A GPU of the machine, found in sysfs.
#[derive(Debug, Clone, Serialize)]
pub struct GpuNode {
    pub node: String,
    pub render_minor: u32,
    pub pci_address: String,
}

/// The render node of the first PCI device of `vendor` (`0x8086`).
fn find_gpu(nodes: &[NodePower], vendor: &str) -> Result<GpuNode> {
    let Some(power) = nodes
        .iter()
        .find(|power| power.vendor.as_deref() == Some(vendor))
    else {
        bail!("no render node of vendor {vendor}");
    };
    let minor = power
        .node
        .strip_prefix("renderD")
        .and_then(|minor| minor.parse().ok())
        .with_context(|| format!("{} is not a render node", power.node))?;
    Ok(GpuNode {
        node: power.node.clone(),
        render_minor: RenderMinor::new(minor)?.get(),
        pci_address: power
            .pci_address
            .clone()
            .with_context(|| format!("{} has no PCI address", power.node))?,
    })
}

/// Where the parent runs and writes.
#[derive(Debug, Clone)]
pub struct S7Config {
    pub out_dir: PathBuf,
    pub drm_class_dir: PathBuf,
    /// This tool, run again as each arm's child.
    pub executable: PathBuf,
}

/// One child, as the parent saw it.
#[derive(Debug, Clone, Serialize)]
pub struct ArmOutcome {
    pub arm: Arm,
    pub args: Vec<String>,
    pub report: String,
    pub loader_log: String,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    /// Read by the parent just before the child started and after it ended.
    pub power_before: Vec<NodePower>,
    pub power_after: Vec<NodePower>,
    /// The loader's lines about NVIDIA, the driver variables or the Intel
    /// manifest (at most [`LOG_LINES_KEPT`]; the whole log is beside).
    pub loader_log_lines: Vec<String>,
    pub summary: Option<ArmSummary>,
    pub summary_error: Option<String>,
}

/// Loader log lines kept in the report, per arm.
pub const LOG_LINES_KEPT: usize = 40;

impl ArmOutcome {
    /// The child exited by itself (PASS 0 or FAIL 1, not 2 for an error nor
    /// a signal) and left a report the parent read.
    fn clean_exit(&self) -> bool {
        self.signal.is_none() && matches!(self.exit_code, Some(0 | 1)) && self.summary.is_some()
    }
}

/// One arm's sums against the reference's.
#[derive(Debug, Clone, Serialize)]
pub struct SumsComparison {
    pub arm: &'static str,
    pub file: String,
    pub reference_file: String,
    pub bytes: Option<u64>,
    pub reference_bytes: Option<u64>,
    pub expected_bytes: u64,
    pub identical: bool,
    /// The first byte that differs (or the shorter length).
    pub first_difference: Option<u64>,
}

/// The parent's report.
#[derive(Debug, Clone, Serialize)]
pub struct S7Report {
    pub pass: bool,
    pub intel: GpuNode,
    pub nvidia: GpuNode,
    pub runs: Vec<(String, u64)>,
    pub forced_nvidia_policy: &'static str,
    pub stand_in_note: &'static str,
    pub arms: Vec<ArmOutcome>,
    pub comparisons: Vec<SumsComparison>,
    pub gates: Vec<Gate>,
    /// Facts recorded, not gating.
    pub recorded: Vec<Gate>,
}

/// Every file the bench writes in `out_dir`: none may exist.
pub fn planned_paths(out_dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = vec![out_dir.join(REPORT_NAME)];
    for arm in &ARMS {
        let report = out_dir.join(arm.report_name());
        if !arm.rule_only() {
            for &(variant_index, frames) in arm.runs() {
                paths.push(sums_path(&report, VARIANTS[variant_index].name, frames)?);
            }
        }
        paths.push(out_dir.join(arm.log_name()));
        paths.push(report);
    }
    Ok(paths)
}

/// The parent: every arm in a child, then the comparisons and the verdict.
pub fn run_s7(config: &S7Config) -> Result<S7Report> {
    if let Some(taken) = planned_paths(&config.out_dir)?
        .into_iter()
        .find(|path| path.exists())
    {
        bail!("{} exists; S7 never overwrites a result", taken.display());
    }
    let nodes = node_power(&config.drm_class_dir)?;
    let intel = find_gpu(&nodes, "0x8086")?;
    let nvidia = find_gpu(&nodes, "0x10de")?;
    let mut arms = Vec::new();
    for arm in &ARMS {
        arms.push(run_child(config, arm, &intel, &nvidia)?);
    }
    let comparisons = compare_sums(&config.out_dir)?;
    let (gates, recorded) = judge(&arms, &comparisons, &intel, &nvidia);
    Ok(S7Report {
        pass: !gates.is_empty() && gates.iter().all(|gate| gate.pass),
        runs: RUNS
            .iter()
            .map(|&(variant_index, frames)| (VARIANTS[variant_index].name.to_owned(), frames))
            .collect(),
        intel,
        nvidia,
        forced_nvidia_policy: FORCED_NVIDIA_POLICY,
        stand_in_note: STAND_IN_NOTE,
        arms,
        comparisons,
        gates,
        recorded,
    })
}

/// Runs `arm` in a child and reads what it left.
fn run_child(
    config: &S7Config,
    arm: &Arm,
    intel: &GpuNode,
    nvidia: &GpuNode,
) -> Result<ArmOutcome> {
    let report = config.out_dir.join(arm.report_name());
    let log = config.out_dir.join(arm.log_name());
    let mut args: Vec<String> = vec![
        "s7-arm".into(),
        "--out".into(),
        report.display().to_string(),
        "--lane".into(),
        lane_name(arm.lane).into(),
        "--write-back".into(),
        arm.write_back.name().into(),
    ];
    match arm.target {
        Target::Any => {}
        Target::IntelPci => args.extend(["--pci-address".into(), intel.pci_address.clone()]),
        Target::NvidiaRenderMinor => {
            args.extend(["--render-minor".into(), nvidia.render_minor.to_string()]);
        }
        Target::NvidiaPci => args.extend(["--pci-address".into(), nvidia.pci_address.clone()]),
    }
    if arm.rule_only() {
        args.push("--rule-only".into());
    }
    let log_file = File::create_new(&log).with_context(|| format!("creating {}", log.display()))?;
    let mut command = Command::new(&config.executable);
    command
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log_file);
    for name in LOADER_VARIABLES {
        command.env_remove(name);
    }
    command.env("VK_LOADER_DEBUG", "driver");
    if let Some((name, value)) = arm.loader.variable() {
        command.env(name, value);
    }
    let power_before = node_power(&config.drm_class_dir)?;
    // Blocks in waitpid until the child exits.
    let status = command
        .status()
        .with_context(|| format!("running arm {}", arm.name))?;
    let power_after = node_power(&config.drm_class_dir)?;
    let (summary, summary_error) = match read_summary(&report) {
        Ok(summary) => (Some(summary), None),
        Err(error) => (None, Some(format!("{error:#}"))),
    };
    Ok(ArmOutcome {
        arm: *arm,
        args,
        report: arm.report_name(),
        loader_log: arm.log_name(),
        exit_code: status.code(),
        signal: status.signal(),
        power_before,
        power_after,
        loader_log_lines: loader_lines(&log)?,
        summary,
        summary_error,
    })
}

/// The summary of a child's report.
fn read_summary(path: &Path) -> Result<ArmSummary> {
    /// The part of the report the parent reads.
    #[derive(Deserialize)]
    struct ArmFile {
        summary: ArmSummary,
    }
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let file: ArmFile =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    Ok(file.summary)
}

/// The loader's lines about NVIDIA, the driver variables or the Intel
/// manifest.
fn loader_lines(log: &Path) -> Result<Vec<String>> {
    let bytes = std::fs::read(log).with_context(|| format!("reading {}", log.display()))?;
    Ok(String::from_utf8_lossy(&bytes)
        .lines()
        .filter(|line| {
            let line = line.to_ascii_lowercase();
            [
                "nvidia",
                "vk_loader_drivers",
                "vk_icd_filenames",
                "intel_icd",
            ]
            .iter()
            .any(|needle| line.contains(needle))
        })
        .take(LOG_LINES_KEPT)
        .map(str::to_owned)
        .collect())
}

/// Each line-sums arm's sums against the reference arm's, run by run.
fn compare_sums(out_dir: &Path) -> Result<Vec<SumsComparison>> {
    let Some(reference) = ARMS.iter().find(|arm| arm.role == Role::Reference) else {
        bail!("no reference arm");
    };
    let reference_report = out_dir.join(reference.report_name());
    let mut comparisons = Vec::new();
    for arm in ARMS
        .iter()
        .filter(|arm| matches!(arm.role, Role::P8 | Role::LineSums))
    {
        let report = out_dir.join(arm.report_name());
        for &(variant_index, frames) in arm.runs() {
            let variant = VARIANTS[variant_index].name;
            let file = sums_path(&report, variant, frames)?;
            let reference_file = sums_path(&reference_report, variant, frames)?;
            let ours = std::fs::read(&file).ok();
            let theirs = std::fs::read(&reference_file).ok();
            let expected_bytes = sums_bytes(frames);
            let first_difference = match (&ours, &theirs) {
                (Some(ours), Some(theirs)) => ours
                    .iter()
                    .zip(theirs)
                    .position(|(a, b)| a != b)
                    .or_else(|| (ours.len() != theirs.len()).then(|| ours.len().min(theirs.len())))
                    .map(|position| position as u64),
                _ => None,
            };
            let length = |bytes: &Option<Vec<u8>>| bytes.as_ref().map(|bytes| bytes.len() as u64);
            comparisons.push(SumsComparison {
                arm: arm.name,
                file: file_name(&file),
                reference_file: file_name(&reference_file),
                bytes: length(&ours),
                reference_bytes: length(&theirs),
                expected_bytes,
                identical: expected_bytes > 0
                    && length(&ours) == Some(expected_bytes)
                    && ours == theirs,
                first_difference,
            });
        }
    }
    Ok(comparisons)
}

fn file_name(path: &Path) -> String {
    path.file_name()
        .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
}

/// Every run of `summary` chose `gpu`, and there is at least one.
fn every_run_on(summary: &ArmSummary, gpu: &GpuNode) -> bool {
    !summary.runs.is_empty()
        && summary
            .runs
            .iter()
            .all(|run| run.chosen.as_ref().is_some_and(|chosen| chosen.is(gpu)))
}

/// Every one of [`RUNS`] ran in order and passed, and wrote all its sums.
fn every_run_passed(summary: &ArmSummary) -> bool {
    summary.runs.len() == RUNS.len()
        && summary
            .runs
            .iter()
            .zip(&RUNS)
            .all(|(run, &(variant_index, frames))| {
                run.variant == VARIANTS[variant_index].name
                    && run.frames == Some(frames)
                    && run.run_pass == Some(true)
                    && run.sums_bytes == Some(sums_bytes(frames))
            })
}

/// A device of `vendor` was among the candidates of some run.
fn enumerated(summary: &ArmSummary, vendor: u32) -> bool {
    summary.runs.iter().any(|run| {
        run.candidates
            .iter()
            .any(|candidate| candidate.vendor_id == vendor)
    })
}

/// A device was created on an NVIDIA GPU in some run.
fn device_on_nvidia(summary: &ArmSummary) -> bool {
    summary.runs.iter().any(|run| {
        run.candidates
            .iter()
            .chain(&run.chosen)
            .any(|candidate| candidate.vendor_id == VENDOR_NVIDIA && candidate.device_created)
    })
}

/// NVIDIA's driver library was mapped.
fn nvidia_mapped(summary: &ArmSummary) -> bool {
    summary
        .icd_libraries_mapped
        .iter()
        .any(|path| path.to_ascii_lowercase().contains("nvidia"))
}

/// The variable's value in the child, `None` when unset.
fn variable<'s>(summary: &'s ArmSummary, name: &str) -> Option<&'s str> {
    summary.environment.get(name).and_then(Option::as_deref)
}

/// Every run was refused by the typed error, every device but `nvidia` was
/// filtered out, `nvidia` (when `nvidia_expected`) was refused by policy,
/// and no device was created.
fn refused_as_forced(summary: &ArmSummary, nvidia: &GpuNode, nvidia_expected: bool) -> bool {
    !summary.runs.is_empty()
        && summary.runs.iter().all(|run| {
            let nvidia_seen: Vec<&DeviceSeen> = run
                .candidates
                .iter()
                .filter(|seen| seen.is(nvidia))
                .collect();
            run.chosen.is_none()
                && run.refusal.is_some()
                && run.error.is_none()
                && !run.candidates.is_empty()
                && run.candidates.iter().all(|seen| !seen.device_created)
                && run
                    .candidates
                    .iter()
                    .filter(|seen| !seen.is(nvidia))
                    .all(|seen| seen.outcome == "filtered-out")
                && if nvidia_expected {
                    nvidia_seen.len() == 1 && nvidia_seen[0].outcome == "nvidia-by-policy"
                } else {
                    nvidia_seen.is_empty()
                }
        })
}

fn gate(name: &str, pass: bool, detail: String) -> Gate {
    Gate {
        name: name.to_owned(),
        pass,
        detail,
    }
}

/// The comparisons of `arm`: one per run, every one identical.
fn identical(comparisons: &[SumsComparison], arm: &Arm) -> bool {
    let ours: Vec<&SumsComparison> = comparisons
        .iter()
        .filter(|comparison| comparison.arm == arm.name)
        .collect();
    ours.len() == arm.runs().len() && ours.iter().all(|comparison| comparison.identical)
}

/// One line per run: the chosen device or the refusal.
fn describe_runs(summary: &ArmSummary) -> String {
    summary
        .runs
        .iter()
        .map(|run| {
            let outcome = match (&run.chosen, &run.refusal, &run.error) {
                (Some(chosen), _, _) => format!(
                    "renderD{} ({}), run {}",
                    chosen.render_minor.unwrap_or(0),
                    chosen.name,
                    match run.run_pass {
                        Some(true) => "PASS",
                        Some(false) => "FAIL",
                        None => "not run",
                    }
                ),
                (None, Some(_), _) => {
                    let outcomes: Vec<String> = run
                        .candidates
                        .iter()
                        .map(|seen| format!("{} {}", seen.name, seen.outcome))
                        .collect();
                    format!("typed refusal [{}]", outcomes.join(", "))
                }
                (None, None, Some(error)) => format!("error {error}"),
                (None, None, None) => "nothing".to_owned(),
            };
            format!("{}: {outcome}", run.variant)
        })
        .collect::<Vec<_>>()
        .join("; ")
}

/// The gates and the recorded facts.
pub fn judge(
    arms: &[ArmOutcome],
    comparisons: &[SumsComparison],
    intel: &GpuNode,
    nvidia: &GpuNode,
) -> (Vec<Gate>, Vec<Gate>) {
    let with_role = |role: Role| -> Vec<&ArmOutcome> {
        arms.iter()
            .filter(|outcome| outcome.arm.role == role)
            .collect()
    };
    let summary_of = |outcome: &ArmOutcome| -> String {
        match &outcome.summary {
            Some(summary) => format!("{}: {}", outcome.arm.name, describe_runs(summary)),
            None => format!(
                "{}: no summary ({})",
                outcome.arm.name,
                outcome.summary_error.as_deref().unwrap_or("-")
            ),
        }
    };
    let line_sums_ok = |outcome: &ArmOutcome| {
        outcome
            .summary
            .as_ref()
            .is_some_and(|summary| every_run_on(summary, intel) && every_run_passed(summary))
    };
    let mut gates = Vec::new();

    gates.push(gate(
        "children-exit-cleanly",
        arms.len() == ARMS.len() && arms.iter().all(ArmOutcome::clean_exit),
        arms.iter()
            .map(|outcome| {
                format!(
                    "{}: exit {}{}",
                    outcome.arm.name,
                    outcome
                        .exit_code
                        .map_or("-".to_owned(), |code| code.to_string()),
                    outcome
                        .signal
                        .map(|signal| format!(", signal {signal}"))
                        .unwrap_or_default()
                )
            })
            .collect::<Vec<_>>()
            .join("; "),
    ));

    let reference = with_role(Role::Reference);
    gates.push(gate(
        "reference-intel-only-on-renderD128",
        reference.len() == 1
            && reference.iter().all(|outcome| {
                line_sums_ok(outcome)
                    && outcome.summary.as_ref().is_some_and(|summary| {
                        variable(summary, "VK_ICD_FILENAMES") == Some(INTEL_ICD)
                    })
            }),
        reference
            .iter()
            .map(|outcome| summary_of(outcome))
            .collect::<Vec<_>>()
            .join("; "),
    ));

    let p8 = with_role(Role::P8);
    gates.push(gate(
        "p8-nvidia-visible-renderD128-identical-bytes",
        p8.len() == 1
            && p8.iter().all(|outcome| {
                line_sums_ok(outcome)
                    && identical(comparisons, &outcome.arm)
                    && outcome.summary.as_ref().is_some_and(|summary| {
                        variable(summary, "VK_ICD_FILENAMES").is_none()
                            && variable(summary, "VK_DRIVER_FILES").is_none()
                            && enumerated(summary, VENDOR_NVIDIA)
                            && enumerated(summary, VENDOR_INTEL)
                    })
            }),
        p8.iter()
            .map(|outcome| {
                format!(
                    "{}; NVIDIA enumerated {}; sums identical {}",
                    summary_of(outcome),
                    outcome
                        .summary
                        .as_ref()
                        .is_some_and(|summary| enumerated(summary, VENDOR_NVIDIA)),
                    identical(comparisons, &outcome.arm)
                )
            })
            .collect::<Vec<_>>()
            .join("; "),
    ));

    let others = with_role(Role::LineSums);
    gates.push(gate(
        "renderD128-and-identical-bytes-on-every-setting",
        !others.is_empty()
            && others
                .iter()
                .all(|outcome| line_sums_ok(outcome) && identical(comparisons, &outcome.arm)),
        others
            .iter()
            .map(|outcome| {
                format!(
                    "{}; sums identical {}",
                    summary_of(outcome),
                    identical(comparisons, &outcome.arm)
                )
            })
            .collect::<Vec<_>>()
            .join("; "),
    ));

    let forced = with_role(Role::ForcedNvidia);
    gates.push(gate(
        "forced-nvidia-typed-refusal-no-crash",
        !forced.is_empty()
            && forced.iter().all(|outcome| {
                outcome.clean_exit()
                    && outcome.summary.as_ref().is_some_and(|summary| {
                        refused_as_forced(
                            summary,
                            nvidia,
                            outcome.arm.loader != LoaderSetting::IntelIcdOnly,
                        )
                    })
            }),
        forced
            .iter()
            .map(|outcome| summary_of(outcome))
            .collect::<Vec<_>>()
            .join("; "),
    ));

    let seen_nvidia = arms.iter().filter(|outcome| {
        outcome
            .summary
            .as_ref()
            .is_some_and(|summary| enumerated(summary, VENDOR_NVIDIA))
    });
    let nvidia_arms: Vec<&str> = seen_nvidia.map(|outcome| outcome.arm.name).collect();
    gates.push(gate(
        "no-device-on-nvidia",
        !nvidia_arms.is_empty()
            && arms.iter().all(|outcome| {
                outcome
                    .summary
                    .as_ref()
                    .is_some_and(|summary| !device_on_nvidia(summary))
            }),
        format!(
            "NVIDIA enumerated in {} arms ({}); a device created on it in none",
            nvidia_arms.len(),
            nvidia_arms.join(", ")
        ),
    ));

    let mut recorded = Vec::new();
    for (name, loader) in [
        (
            "loader-honors-drivers-select",
            LoaderSetting::DriversSelectIntel,
        ),
        (
            "loader-honors-drivers-disable",
            LoaderSetting::DriversDisableNvidia,
        ),
    ] {
        let outcomes: Vec<&ArmOutcome> = arms
            .iter()
            .filter(|outcome| outcome.arm.loader == loader)
            .collect();
        let honored = !outcomes.is_empty()
            && outcomes.iter().all(|outcome| {
                outcome.summary.as_ref().is_some_and(|summary| {
                    enumerated(summary, VENDOR_INTEL)
                        && !enumerated(summary, VENDOR_NVIDIA)
                        && !nvidia_mapped(summary)
                })
            });
        recorded.push(gate(name, honored, loader_detail(&outcomes)));
    }
    recorded.push(gate(
        "nvidia-icd-loaded-when-unset",
        !p8.is_empty()
            && p8.iter().all(|outcome| {
                outcome.summary.as_ref().is_some_and(|summary| {
                    nvidia_mapped(summary) && enumerated(summary, VENDOR_NVIDIA)
                })
            }),
        loader_detail(&p8),
    ));
    let control = with_role(Role::TrialControl);
    recorded.push(gate(
        "trial-refuses-incoherent-lane",
        !control.is_empty()
            && control.iter().all(|outcome| {
                outcome.summary.as_ref().is_some_and(|summary| {
                    !summary.runs.is_empty()
                        && summary.runs.iter().all(|run| {
                            run.chosen.is_none()
                                && run.refusal.is_some()
                                && run.candidates.iter().any(|seen| {
                                    seen.is(intel)
                                        && seen.outcome == "trial-failed"
                                        && seen.trial.as_ref().is_some_and(|trial| {
                                            trial.mismatched_lines_by_round.iter().sum::<u64>() > 0
                                        })
                                })
                        })
                })
            }),
        control
            .iter()
            .map(|outcome| {
                let trials: Vec<String> = outcome
                    .summary
                    .iter()
                    .flat_map(|summary| &summary.runs)
                    .flat_map(|run| &run.candidates)
                    .filter_map(|seen| {
                        seen.trial.as_ref().map(|trial| {
                            format!(
                                "{} trial mismatched lines by round {:?}",
                                seen.name, trial.mismatched_lines_by_round
                            )
                        })
                    })
                    .collect();
                format!("{}; {}", summary_of(outcome), trials.join(", "))
            })
            .collect::<Vec<_>>()
            .join("; "),
    ));
    let status = |power: &[NodePower], gpu: &GpuNode| -> String {
        power
            .iter()
            .find(|node| node.pci_address.as_deref() == Some(gpu.pci_address.as_str()))
            .and_then(|node| node.runtime_status.clone())
            .unwrap_or_else(|| "unread".to_owned())
    };
    let statuses: Vec<String> = arms
        .iter()
        .map(|outcome| {
            format!(
                "{}: iGPU {} -> {}, dGPU {} -> {}",
                outcome.arm.name,
                status(&outcome.power_before, intel),
                status(&outcome.power_after, intel),
                status(&outcome.power_before, nvidia),
                status(&outcome.power_after, nvidia),
            )
        })
        .collect();
    recorded.push(gate(
        "runtime-status-read-around-every-arm",
        !arms.is_empty() && statuses.iter().all(|line| !line.contains("unread")),
        statuses.join("; "),
    ));
    (gates, recorded)
}

/// What the loader enumerated and mapped in `outcomes`.
fn loader_detail(outcomes: &[&ArmOutcome]) -> String {
    outcomes
        .iter()
        .map(|outcome| match &outcome.summary {
            Some(summary) => format!(
                "{}: NVIDIA enumerated {}, Intel enumerated {}, driver libraries mapped {:?}",
                outcome.arm.name,
                enumerated(summary, VENDOR_NVIDIA),
                enumerated(summary, VENDOR_INTEL),
                summary.icd_libraries_mapped
            ),
            None => format!("{}: no summary", outcome.arm.name),
        })
        .collect::<Vec<_>>()
        .join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn intel() -> GpuNode {
        GpuNode {
            node: "renderD128".into(),
            render_minor: 128,
            pci_address: "0000:00:02.0".into(),
        }
    }

    fn nvidia() -> GpuNode {
        GpuNode {
            node: "renderD129".into(),
            render_minor: 129,
            pci_address: "0000:01:00.0".into(),
        }
    }

    fn seen(gpu: &GpuNode, vendor_id: u32, outcome: &str) -> DeviceSeen {
        DeviceSeen {
            enumeration_index: 0,
            name: gpu.node.clone(),
            vendor_id,
            render_minor: Some(gpu.render_minor),
            pci_address: Some(gpu.pci_address.clone()),
            integrated: vendor_id == VENDOR_INTEL,
            driver_name: None,
            outcome: outcome.into(),
            device_created: outcome == "chosen",
            trial: None,
        }
    }

    fn refused_run(candidates: Vec<DeviceSeen>) -> RunSummary {
        RunSummary {
            variant: VARIANTS[1].name.into(),
            frames: None,
            power_before: Vec::new(),
            power_after: Vec::new(),
            candidates,
            chosen: None,
            refusal: Some("no Vulkan device passes the adapter rule".into()),
            error: None,
            run_pass: None,
            sums_file: None,
            sums_bytes: None,
        }
    }

    fn chosen_run(variant_index: usize, frames: u64) -> RunSummary {
        let chosen = seen(&intel(), VENDOR_INTEL, "chosen");
        RunSummary {
            variant: VARIANTS[variant_index].name.into(),
            frames: Some(frames),
            power_before: Vec::new(),
            power_after: Vec::new(),
            candidates: vec![
                chosen.clone(),
                seen(&nvidia(), VENDOR_NVIDIA, "nvidia-by-policy"),
            ],
            chosen: Some(chosen),
            refusal: None,
            error: None,
            run_pass: Some(true),
            sums_file: None,
            sums_bytes: Some(sums_bytes(frames)),
        }
    }

    fn summary(runs: Vec<RunSummary>) -> ArmSummary {
        ArmSummary {
            filter: "no filter".into(),
            lane: InputLane::Udmabuf,
            write_back: ProducerWriteBack::CacheLines,
            rule_only: false,
            environment: BTreeMap::new(),
            loader_version: "1.4.363".into(),
            icd_libraries_mapped: Vec::new(),
            runs,
            pass: true,
        }
    }

    #[test]
    fn a_forced_nvidia_must_be_refused_by_policy_with_nothing_created() {
        let (intel, nvidia) = (intel(), nvidia());
        let good = summary(vec![refused_run(vec![
            seen(&intel, VENDOR_INTEL, "filtered-out"),
            seen(&nvidia, VENDOR_NVIDIA, "nvidia-by-policy"),
        ])]);
        assert!(refused_as_forced(&good, &nvidia, true));
        assert!(!refused_as_forced(&good, &nvidia, false), "NVIDIA was seen");
        let intel_only = summary(vec![refused_run(vec![seen(
            &intel,
            VENDOR_INTEL,
            "filtered-out",
        )])]);
        assert!(refused_as_forced(&intel_only, &nvidia, false));
        assert!(!refused_as_forced(&intel_only, &nvidia, true));
        let mut created = good.clone();
        created.runs[0].candidates[1].device_created = true;
        assert!(!refused_as_forced(&created, &nvidia, true));
        assert!(device_on_nvidia(&created));
        let mut fell_back = good.clone();
        fell_back.runs[0].chosen = Some(seen(&intel, VENDOR_INTEL, "chosen"));
        assert!(!refused_as_forced(&fell_back, &nvidia, true));
        assert!(!refused_as_forced(&summary(Vec::new()), &nvidia, true));
        assert!(
            !refused_as_forced(&summary(vec![refused_run(Vec::new())]), &nvidia, false),
            "a refusal of no candidate"
        );
    }

    #[test]
    fn line_sums_arms_need_every_run_on_intel_with_all_sums() {
        let intel = intel();
        let full = summary(
            RUNS.iter()
                .map(|&(variant_index, frames)| chosen_run(variant_index, frames))
                .collect(),
        );
        assert!(every_run_on(&full, &intel) && every_run_passed(&full));
        assert!(enumerated(&full, VENDOR_NVIDIA) && !device_on_nvidia(&full));
        assert!(!every_run_on(&full, &nvidia()));
        let mut short = full.clone();
        short.runs.pop();
        assert!(!every_run_passed(&short));
        let mut truncated = full.clone();
        truncated.runs[1].sums_bytes = Some(12);
        assert!(!every_run_passed(&truncated));
        let mut failed = full.clone();
        failed.runs[0].run_pass = Some(false);
        assert!(!every_run_passed(&failed));
        assert!(!every_run_on(&summary(Vec::new()), &intel));
    }

    #[test]
    fn the_arms_cover_every_role_once_named() {
        let names: BTreeSet<&str> = ARMS.iter().map(|arm| arm.name).collect();
        assert_eq!(names.len(), ARMS.len());
        for role in [
            Role::Reference,
            Role::P8,
            Role::LineSums,
            Role::ForcedNvidia,
            Role::TrialControl,
        ] {
            assert!(ARMS.iter().any(|arm| arm.role == role), "{role:?}");
        }
        let reference = ARMS.iter().find(|arm| arm.role == Role::Reference).unwrap();
        assert_eq!(reference.loader, LoaderSetting::IntelIcdOnly);
        let p8 = ARMS.iter().find(|arm| arm.role == Role::P8).unwrap();
        assert_eq!((p8.loader, p8.target), (LoaderSetting::Unset, Target::Any));
        assert!(ARMS
            .iter()
            .filter(|arm| arm.role == Role::ForcedNvidia)
            .all(|arm| arm.rule_only() && arm.target != Target::Any));
        assert_eq!(
            sums_path(Path::new("bench/s7/s7-icd-unset.json"), "a", 300).unwrap(),
            PathBuf::from("bench/s7/s7-icd-unset.a-300f.sums")
        );
        assert_eq!(sums_bytes(300), 300 * 2176 * 12);
        let paths = planned_paths(Path::new("out")).unwrap();
        assert_eq!(
            paths.len(),
            1 + 2 * ARMS.len() + RUNS.len() * ARMS.iter().filter(|arm| !arm.rule_only()).count()
        );
        assert!(is_driver_library("/usr/lib/libvulkan_intel.so"));
        assert!(is_driver_library("/usr/lib/libGLX_nvidia.so.575.64"));
        assert!(!is_driver_library("/usr/lib/libvulkan.so.1.4.363"));
    }

    #[test]
    fn find_gpu_reads_the_render_minor_and_pci_address() {
        let nodes = vec![
            NodePower {
                node: "renderD128".into(),
                pci_address: Some("0000:00:02.0".into()),
                vendor: Some("0x8086".into()),
                runtime_status: Some("suspended".into()),
            },
            NodePower {
                node: "renderD129".into(),
                pci_address: Some("0000:01:00.0".into()),
                vendor: Some("0x10de".into()),
                runtime_status: Some("active".into()),
            },
        ];
        let found = find_gpu(&nodes, "0x10de").unwrap();
        assert_eq!(
            (found.render_minor, found.pci_address.as_str()),
            (129, "0000:01:00.0")
        );
        assert!(find_gpu(&nodes, "0x1002").is_err());
    }
}
