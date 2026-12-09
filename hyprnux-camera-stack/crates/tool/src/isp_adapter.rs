//! P8 with the ISP (S7's rerun): with NVIDIA's ICD visible and
//! VK_ICD_FILENAMES unset, the adapter rule chooses renderD128 and the fused
//! pass's output bytes equal those of the Intel-only run.
//!
//! The parent (`isp-adapter`) runs this tool again as a child
//! (`isp-adapter-arm`) once per arm ([`ARMS`]). Each child starts with
//! every Vulkan loader variable removed, then gets its arm's one setting:
//! VK_ICD_FILENAMES naming the Intel manifest (the reference), or nothing
//! (every installed ICD loads, NVIDIA's included). A child applies the
//! adapter rule ([`choose_adapter`]) with no filter, its trial on an S1
//! host-pointer ring as in S7; the rule never creates a device on an NVIDIA
//! GPU (policy), so NVIDIA is enumerated only. On the chosen device the
//! child runs the ISP frames of `isp-output`'s P8 set (640x480 and 1080p
//! V1, S1-S8 with statistics) and writes each output to `<name>.nv12` in
//! its directory, with its report.
//!
//! The parent judges: every child exits cleanly with a report; each arm
//! chose renderD128; the arm without the variable enumerated an NVIDIA
//! device, refused it by policy and created no device on it; and every
//! output file is byte-identical between the arms.

use std::fs::{self, File};
use std::io::Write as _;
use std::os::unix::process::ExitStatusExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, Context as _, Result};
use hyprnux_camera_stack_gpu::{
    choose_adapter, AdapterFilter, CandidateOutcome, GpuError, VulkanInstance, VENDOR_NVIDIA,
};
use hyprnux_camera_stack_uapi::UdmabufDevice;
use serde::{Deserialize, Serialize};

use crate::isp_output::p8_frames;
use crate::s1::{InputLane, ProducerWriteBack, Ring, VARIANTS};
use crate::s4::Gate;
use crate::s7::{
    mapped_icd_libraries, node_power, DeviceSeen, NodePower, INTEL_ICD, LOADER_VARIABLES,
};

/// The parent's report, in its output directory.
pub const REPORT_NAME: &str = "isp-adapter.json";
/// A child's report, in its arm's directory.
pub const ARM_REPORT_NAME: &str = "isp-adapter-arm.json";
/// The render minor P8 requires.
pub const INTEL_RENDER_MINOR: u32 = 128;
/// The S1 ring variant the rule's trial runs on (CSI-2 RAW10 at 4820).
const TRIAL_VARIANT: usize = 1;

/// One arm: its directory name and its one loader variable.
#[derive(Debug, Clone, Copy, Serialize)]
pub struct Arm {
    pub name: &'static str,
    pub variable: Option<(&'static str, &'static str)>,
}

/// The arms, the reference first.
pub const ARMS: [Arm; 2] = [
    Arm {
        name: "intel-only",
        variable: Some(("VK_ICD_FILENAMES", INTEL_ICD)),
    },
    Arm {
        name: "nvidia-visible",
        variable: None,
    },
];

/// One output a child wrote.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmFrame {
    pub name: String,
    pub file: String,
    pub bytes: u64,
}

/// What a child reports.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArmReport {
    /// The loader variables as the child saw them.
    pub environment: Vec<(String, Option<String>)>,
    pub loader_version: String,
    pub candidates: Vec<DeviceSeen>,
    pub chosen: Option<DeviceSeen>,
    /// The rule's error, when no device passed.
    pub refusal: Option<String>,
    pub icd_libraries_mapped: Vec<String>,
    pub frames: Vec<ArmFrame>,
    pub power_before: Vec<NodePower>,
    pub power_after: Vec<NodePower>,
}

/// The child: the rule, then the ISP frames on the chosen device, written
/// into `out_dir`, which it creates (it must not exist).
pub fn run_arm(out_dir: &Path, udmabuf_device: &Path, drm_class_dir: &Path) -> Result<ArmReport> {
    fs::create_dir(out_dir)
        .with_context(|| format!("creating {} (it must not exist)", out_dir.display()))?;
    let environment = LOADER_VARIABLES
        .iter()
        .map(|name| {
            (
                (*name).to_owned(),
                std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()),
            )
        })
        .collect();
    let power_before = node_power(drm_class_dir)?;
    let instance = VulkanInstance::new()?;
    let variant = VARIANTS.get(TRIAL_VARIANT).context("no trial variant")?;
    let mut trial = Ring::new(None, variant, InputLane::HostPointer)?;
    let rule = {
        let (ring, mut producer) = trial.trial(TRIAL_VARIANT as u64, ProducerWriteBack::None)?;
        choose_adapter(&instance, &AdapterFilter::default(), &ring, &mut producer)
    };
    let mut report = ArmReport {
        environment,
        loader_version: instance.loader_version(),
        candidates: Vec::new(),
        chosen: None,
        refusal: None,
        icd_libraries_mapped: Vec::new(),
        frames: Vec::new(),
        power_before,
        power_after: Vec::new(),
    };
    match rule {
        Ok((device, choice)) => {
            report.candidates = choice.candidates.iter().map(DeviceSeen::of).collect();
            report.chosen = choice
                .candidates
                .iter()
                .find(|c| matches!(c.outcome, CandidateOutcome::Chosen { .. }))
                .map(DeviceSeen::of);
            let udmabuf = UdmabufDevice::open(udmabuf_device)
                .with_context(|| format!("opening {}", udmabuf_device.display()))?;
            for (name, bytes) in p8_frames(&device, &udmabuf)? {
                let file = format!("{name}.nv12");
                let path = out_dir.join(&file);
                File::create_new(&path)
                    .and_then(|mut file| file.write_all(&bytes))
                    .with_context(|| format!("writing {}", path.display()))?;
                report.frames.push(ArmFrame {
                    name,
                    file,
                    bytes: bytes.len() as u64,
                });
            }
        }
        Err(error) => {
            report.refusal = Some(error.to_string());
            if let GpuError::NoAdapterPassed { candidates, .. } = error {
                report.candidates = candidates.iter().map(DeviceSeen::of).collect();
            }
        }
    }
    // The instance is alive, so the loader still holds its drivers.
    report.icd_libraries_mapped = mapped_icd_libraries()?;
    report.power_after = node_power(drm_class_dir)?;
    Ok(report)
}

/// How one arm's child ended.
#[derive(Debug, Clone, Serialize)]
pub struct ArmOutcome {
    pub arm: Arm,
    pub exit_code: Option<i32>,
    pub signal: Option<i32>,
    pub log: String,
    pub report: Option<ArmReport>,
    pub report_error: Option<String>,
}

/// One output compared with the reference arm's.
#[derive(Debug, Clone, Serialize)]
pub struct FrameComparison {
    pub arm: &'static str,
    pub file: String,
    pub identical: bool,
    pub bytes: Option<u64>,
}

/// The parent's report.
#[derive(Debug, Clone, Serialize)]
pub struct AdapterReport {
    pub pass: bool,
    pub gates: Vec<Gate>,
    pub arms: Vec<ArmOutcome>,
    pub comparisons: Vec<FrameComparison>,
}

/// The parent: every arm's child, then the gates (see the module
/// documentation). `out_dir` must exist and hold no arm's directory.
pub fn run_isp_adapter(out_dir: &Path, executable: &Path) -> Result<AdapterReport> {
    for arm in ARMS {
        let dir = out_dir.join(arm.name);
        if dir.exists() {
            bail!("{} exists (results are never overwritten)", dir.display());
        }
    }
    let mut arms = Vec::new();
    for arm in ARMS {
        arms.push(run_child(out_dir, executable, arm)?);
    }
    let comparisons = compare(out_dir, &arms)?;
    let gates = judge(&arms, &comparisons);
    Ok(AdapterReport {
        pass: !gates.is_empty() && gates.iter().all(|g| g.pass),
        gates,
        arms,
        comparisons,
    })
}

fn run_child(out_dir: &Path, executable: &Path, arm: Arm) -> Result<ArmOutcome> {
    let dir = out_dir.join(arm.name);
    let log = format!("{}.log", arm.name);
    let log_file = File::create_new(out_dir.join(&log))
        .with_context(|| format!("creating {log} in {}", out_dir.display()))?;
    let mut command = Command::new(executable);
    command
        .args(["isp-adapter-arm", "--out-dir"])
        .arg(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(log_file);
    for name in LOADER_VARIABLES {
        command.env_remove(name);
    }
    command.env("VK_LOADER_DEBUG", "driver");
    if let Some((name, value)) = arm.variable {
        command.env(name, value);
    }
    // Blocks in waitpid until the child exits.
    let status = command
        .status()
        .with_context(|| format!("running arm {}", arm.name))?;
    let path = dir.join(ARM_REPORT_NAME);
    let (report, report_error) = match fs::read_to_string(&path)
        .with_context(|| format!("reading {}", path.display()))
        .and_then(|text| Ok(serde_json::from_str::<ArmReport>(&text)?))
    {
        Ok(report) => (Some(report), None),
        Err(error) => (None, Some(format!("{error:#}"))),
    };
    Ok(ArmOutcome {
        arm,
        exit_code: status.code(),
        signal: status.signal(),
        log,
        report,
        report_error,
    })
}

/// Every output of each later arm against the reference arm's file of the
/// same name, byte for byte.
fn compare(out_dir: &Path, arms: &[ArmOutcome]) -> Result<Vec<FrameComparison>> {
    let Some(reference) = arms.first().and_then(|a| a.report.as_ref()) else {
        return Ok(Vec::new());
    };
    let reference_dir = out_dir.join(ARMS[0].name);
    let mut out = Vec::new();
    for outcome in arms.iter().skip(1) {
        let Some(report) = &outcome.report else {
            continue;
        };
        for frame in &reference.frames {
            let theirs: PathBuf = out_dir.join(outcome.arm.name).join(&frame.file);
            let identical = report.frames.iter().any(|f| f.file == frame.file)
                && fs::read(reference_dir.join(&frame.file))
                    .with_context(|| format!("reading the reference {}", frame.file))?
                    == fs::read(&theirs)
                        .with_context(|| format!("reading {}", theirs.display()))?;
            out.push(FrameComparison {
                arm: outcome.arm.name,
                file: frame.file.clone(),
                identical,
                bytes: Some(frame.bytes),
            });
        }
    }
    Ok(out)
}

fn gate(name: &str, pass: bool, detail: String) -> Gate {
    Gate {
        name: name.to_owned(),
        pass,
        detail,
    }
}

fn on_render_d128(report: &ArmReport) -> bool {
    report
        .chosen
        .as_ref()
        .is_some_and(|c| c.render_minor == Some(INTEL_RENDER_MINOR))
}

/// The gates; each refuses an empty set.
fn judge(arms: &[ArmOutcome], comparisons: &[FrameComparison]) -> Vec<Gate> {
    let mut gates = Vec::new();
    let clean = arms.len() == ARMS.len()
        && arms
            .iter()
            .all(|a| a.exit_code == Some(0) && a.signal.is_none() && a.report.is_some());
    gates.push(gate(
        "every child exits cleanly with its report",
        clean,
        arms.iter()
            .map(|a| {
                format!(
                    "{}: exit {:?} signal {:?} {}",
                    a.arm.name,
                    a.exit_code,
                    a.signal,
                    a.report_error.as_deref().unwrap_or("report read")
                )
            })
            .collect::<Vec<_>>()
            .join("; "),
    ));
    for outcome in arms {
        let chosen = outcome.report.as_ref().is_some_and(on_render_d128);
        gates.push(gate(
            &format!("{}: renderD128 chosen", outcome.arm.name),
            chosen,
            outcome
                .report
                .as_ref()
                .and_then(|r| r.chosen.as_ref())
                .map_or("no device chosen".to_owned(), |c| {
                    format!("{} renderD{:?}", c.name, c.render_minor)
                }),
        ));
    }
    let visible = arms
        .iter()
        .find(|a| a.arm.variable.is_none())
        .and_then(|a| a.report.as_ref());
    let nvidia: Vec<&DeviceSeen> = visible
        .map(|r| {
            r.candidates
                .iter()
                .filter(|c| c.vendor_id == VENDOR_NVIDIA)
                .collect()
        })
        .unwrap_or_default();
    gates.push(gate(
        "VK_ICD_FILENAMES unset: NVIDIA enumerated, refused by policy, no device on it",
        !nvidia.is_empty()
            && nvidia
                .iter()
                .all(|c| c.outcome == CandidateOutcome::NvidiaByPolicy.name() && !c.device_created),
        nvidia
            .iter()
            .map(|c| {
                format!(
                    "{}: {} device_created {}",
                    c.name, c.outcome, c.device_created
                )
            })
            .collect::<Vec<_>>()
            .join("; "),
    ));
    let differing: Vec<&str> = comparisons
        .iter()
        .filter(|c| !c.identical)
        .map(|c| c.file.as_str())
        .collect();
    gates.push(gate(
        "output bytes equal the Intel-only run",
        !comparisons.is_empty() && differing.is_empty(),
        format!(
            "{} files compared, differing: {differing:?}",
            comparisons.len()
        ),
    ));
    gates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reference_arm_names_the_intel_icd_and_the_other_none() {
        assert_eq!(ARMS[0].variable, Some(("VK_ICD_FILENAMES", INTEL_ICD)));
        assert_eq!(ARMS[1].variable, None);
    }

    #[test]
    fn the_gates_refuse_no_arms_and_no_comparison() {
        let gates = judge(&[], &[]);
        assert!(!gates.is_empty());
        assert!(gates.iter().all(|g| !g.pass));
    }
}
