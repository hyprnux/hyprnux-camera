//! `isp-quality`: the ISP's image quality on synthetic scenes, the stage-1
//! indicators P2-P4, P9-P13 and P15 and our side of P7, measured on one
//! lane.
//!
//! The lane is the CPU reference (L2, [`rig`]) or the GPU ([`gpu`]: the
//! ISP pass on a render node, every frame judged against the CPU, P1),
//! the same sections on the same seeds. Every scene comes from the synth
//! crate (seeded frames with their ground truth) and every measurement from
//! its metrics, which share no code with the ISP:
//!
//! - [`noise`]: P2 (σ_out/σ_in against the stream tables' prediction,
//!   through the quad blend where S5 blends, [`blend`]), P3 (p2 and p4
//!   alternation against the correlated-noise floor, the white-noise floor
//!   beside it);
//! - [`sensor`]: P4 (the static-map calibration, the DPC truth table, false
//!   positives, high bits), P10 (statistics window and determinism) and the
//!   packing parity;
//! - [`output`]: P9 (centring), P11 (chart colour), P13 (banding, P010
//!   levels, 100 Hz detection) and P15 (bytes per frame);
//! - [`temporal`]: P12 (static σ, ghosts, the AE step), for each temporal
//!   variant asked for;
//! - [`p7`]: our side of P7 in domains L and D, with its domain line, and the
//!   scene description the other session needs to generate equivalent
//!   frames.
//!
//! Each check is an [`Indicator`] with its rule and numbers; an indicator id
//! passes when every one of its checks does, and the run passes when every
//! counted id does. A run with no check, or an id with none, is an error.
//! On the GPU lane P1 is one check per section (every frame the section
//! ran, judged as [`gpu`] says) plus the packing identity of the parity
//! section.

pub mod blend;
pub mod gpu;
pub mod noise;
pub mod output;
pub mod p7;
pub mod rig;
pub mod sensor;
pub mod temporal;

use std::collections::BTreeMap;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use hyprnux_camera_stack_gpu::{ComputeDevice, RenderMinor, VulkanInstance};
use hyprnux_camera_stack_isp::{
    Colorimetry, OutputFormat, Plan, SpatialConfig, StreamConfig, TemporalVariant, Transfer,
    YcbcrRange,
};
use hyprnux_camera_stack_synth::metrics::plane::Plane;
use hyprnux_camera_stack_synth::sensor::Rect;
use hyprnux_camera_stack_uapi::UdmabufDevice;
use serde::Serialize;
use serde_json::{json, Map, Value};

use gpu::{GpuLane, P1Frame, P1Summary};
use rig::{Bench, RawPacking};

use crate::isp_sensor::Ring;
use crate::s1::InputLane;

/// The bench's base seed; every scene adds its own offset.
pub const SEED: u64 = 0x5100;
/// The motif calibration's seed (frames no indicator reads).
const CALIBRATION_SEED: u64 = SEED + 0xCA1;
/// The noise fit's first seed (one per configuration; frames no indicator
/// reads).
const NOISE_FIT_SEED: u64 = SEED + 0xF00;
/// The report's file name in `--out-dir`.
pub const REPORT_NAME: &str = "isp-quality.json";
/// The P7 scene description's file name in `--out-dir`.
pub const EQUIVALENCE_NAME: &str = "p7-equivalence.json";
/// The default number of P7 frame pairs per scene.
pub const DEFAULT_PAIRS: u32 = 36;
/// The fewest P7 pairs the rule allows.
pub const MIN_PAIRS: u32 = 36;

/// What the run is asked for.
#[derive(Debug, Clone)]
pub struct QualityConfig {
    pub out_dir: PathBuf,
    /// P7 frame pairs per scene (at least [`MIN_PAIRS`]).
    pub pairs: u32,
    /// Only these sections (names as in [`SECTIONS`], `p7` for P7); a
    /// partial run is for tuning and never passes.
    pub sections: Option<Vec<String>>,
    /// The S6 variants P12 runs, in order (at least one; the default is
    /// the `doc` variant alone).
    pub temporal_variants: Vec<TemporalVariant>,
    /// The GPU lane on this render node (with `udmabuf_device` for the
    /// input ring's memory), or the CPU lane.
    pub gpu: Option<GpuTarget>,
    /// P1 on temporal streams starts each GPU frame from the CPU's state
    /// (see the `gpu` module); the default runs the GPU's own state
    /// throughout.
    pub p1_seed_state: bool,
}

/// Where the GPU lane runs.
#[derive(Debug, Clone)]
pub struct GpuTarget {
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
}

/// One check of one indicator.
#[derive(Debug, Clone, Serialize)]
pub struct Indicator {
    pub id: &'static str,
    pub what: String,
    pub value: Value,
    pub rule: String,
    pub pass: bool,
}

/// The checks of a run, in order.
#[derive(Debug, Default)]
pub struct Indicators(Vec<Indicator>);

impl Indicators {
    pub fn add(&mut self, id: &'static str, what: String, value: Value, rule: &str, pass: bool) {
        eprintln!(
            "{} {id} {what}: {value} ({rule})",
            if pass { "ok  " } else { "FAIL" }
        );
        self.0.push(Indicator {
            id,
            what,
            value,
            rule: rule.to_owned(),
            pass,
        });
    }

    pub fn checks(&self) -> &[Indicator] {
        &self.0
    }
}

/// One indicator id's verdict.
#[derive(Debug, Clone, Serialize)]
pub struct Verdict {
    pub checks: usize,
    pub failed: usize,
    pub pass: bool,
    /// Counted in the run's verdict (P7 is not: no libcamera side here).
    pub counted: bool,
}

/// The whole run.
#[derive(Debug, Clone, Serialize)]
pub struct QualityReport {
    pub lane: &'static str,
    /// The GPU lane's device, when it ran there.
    pub adapter: Option<String>,
    pub pass: bool,
    /// Only some sections ran (`--sections`): never a pass.
    pub partial: bool,
    pub verdicts: BTreeMap<&'static str, Verdict>,
    pub indicators: Vec<Indicator>,
    pub sections: Map<String, Value>,
    pub seconds: BTreeMap<String, f64>,
    /// The GPU lane's frames, each against the CPU's (empty on the CPU
    /// lane).
    pub p1_frames: Vec<P1Frame>,
    /// Temporal streams' GPU frames started from the CPU's state.
    pub p1_seed_state: bool,
}

/// The sections of a run, in order (`p7` last).
pub const SECTIONS: [&str; 12] = [
    "p2-noise",
    "p3-alternation",
    "p4-defects",
    "p10-statistics",
    "packing-parity",
    "p9-centring",
    "p11-chart",
    "p13-banding",
    "p15-traffic",
    "p12-temporal",
    "calibration",
    "p7",
];
/// The sections that need no output-noise fit.
const SENSOR_ONLY: [&str; 3] = ["p4-defects", "p10-statistics", "p15-traffic"];

/// The ids this bench measures; P7 is reported, not counted. P1 is the
/// GPU lane's.
const IDS: [&str; 11] = [
    "P1", "P2", "P3", "P4", "P7", "P9", "P10", "P11", "P12", "P13", "P15",
];
const NOT_COUNTED: [&str; 1] = ["P7"];

/// The run's verdicts: on a full run every id must have checks (P1 on the
/// GPU lane only), and the run passes when every counted id does; a
/// partial run judges the ids it measured and never passes.
pub fn verdicts(
    indicators: &Indicators,
    partial: bool,
    gpu_lane: bool,
) -> Result<(bool, BTreeMap<&'static str, Verdict>)> {
    if indicators.checks().is_empty() {
        bail!("no indicator was measured");
    }
    let mut out = BTreeMap::new();
    for id in IDS.into_iter().filter(|&id| gpu_lane || id != "P1") {
        let checks: Vec<&Indicator> = indicators.checks().iter().filter(|c| c.id == id).collect();
        if checks.is_empty() {
            if partial {
                continue;
            }
            bail!("{id} has no check");
        }
        let failed = checks.iter().filter(|c| !c.pass).count();
        out.insert(
            id,
            Verdict {
                checks: checks.len(),
                failed,
                pass: failed == 0,
                counted: !NOT_COUNTED.contains(&id),
            },
        );
    }
    let pass = !partial && out.values().filter(|v| v.counted).all(|v| v.pass);
    Ok((pass, out))
}

/// Creates the output directory, refusing an existing one, so no result is
/// ever overwritten.
fn create_out_dir(dir: &Path) -> Result<()> {
    if dir.exists() {
        bail!("{} exists (results are never overwritten)", dir.display());
    }
    fs::create_dir(dir).with_context(|| format!("creating {}", dir.display()))
}

/// Writes `value` as pretty JSON to a new file.
pub fn write_new_json(path: &Path, value: &impl Serialize) -> Result<()> {
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("{} (never overwritten)", path.display()))?;
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    file.write_all(text.as_bytes())
        .with_context(|| format!("writing {}", path.display()))
}

/// Runs every section on the CPU lane and writes the report and the P7
/// scene description into `config.out_dir`, which must not exist.
pub fn run_isp_quality(config: &QualityConfig) -> Result<QualityReport> {
    if config.pairs < MIN_PAIRS {
        bail!(
            "P7 needs at least {MIN_PAIRS} frame pairs per scene, not {}",
            config.pairs
        );
    }
    if config.temporal_variants.is_empty() {
        bail!("P12 needs at least one temporal variant");
    }
    let wanted = |name: &str| {
        config
            .sections
            .as_ref()
            .is_none_or(|only| only.iter().any(|s| s == name))
    };
    if let Some(only) = &config.sections {
        if only.is_empty() {
            bail!("--sections names no section");
        }
        for name in only {
            if !SECTIONS.contains(&name.as_str()) {
                bail!("unknown section {name} (sections: {})", SECTIONS.join(", "));
            }
        }
    }
    let partial = config.sections.is_some();
    create_out_dir(&config.out_dir)?;
    let mut seconds = BTreeMap::new();
    let start = Instant::now();
    // The GPU lane: a host-pointer ring as large as the largest layout,
    // the device, and the import of slot 0.
    let udmabuf = config
        .gpu
        .as_ref()
        .map(|t| {
            UdmabufDevice::open(&t.udmabuf_device)
                .with_context(|| format!("opening {}", t.udmabuf_device.display()))
        })
        .transpose()?;
    let frame_bytes = RawPacking::ALL
        .iter()
        .map(|p| Ok(p.isp_layout()?.frame_bytes()))
        .collect::<Result<Vec<u64>>>()?
        .into_iter()
        .max()
        .context("no layout")?;
    let ring = match &udmabuf {
        Some(u) => Some(Ring::new(u, InputLane::HostPointer, frame_bytes)?),
        None => None,
    };
    let instance = config
        .gpu
        .as_ref()
        .map(|_| VulkanInstance::new())
        .transpose()?;
    let device = match (&instance, &config.gpu) {
        (Some(instance), Some(target)) => Some(ComputeDevice::open(instance, target.render_minor)?),
        _ => None,
    };
    let (ring, mappings) = match ring {
        Some((ring, mappings)) => (Some(ring), mappings),
        None => (None, Vec::new()),
    };
    let imports = match (&ring, &device) {
        (Some(ring), Some(device)) => ring.import(device, &mappings)?,
        _ => Vec::new(),
    };
    let lane = match (ring, &device, imports.first()) {
        (Some(ring), Some(device), Some(input)) => {
            Some(GpuLane::new(device, input, ring, config.p1_seed_state))
        }
        _ => None,
    };
    let mut bench = Bench::new(CALIBRATION_SEED)?;
    bench.gpu = lane.as_ref();
    let begin = |name: &str| {
        if let Some(lane) = &lane {
            lane.begin(name);
        }
    };
    begin("noise-fit");
    // The sections that only read the sensor domain or the layouts do not
    // need the output-noise fit.
    if SECTIONS
        .iter()
        .filter(|s| !SENSOR_ONLY.contains(s))
        .any(|s| wanted(s))
    {
        eprintln!("== noise fit");
        bench.fits = noise::fit_noise(&bench, NOISE_FIT_SEED)?;
    }
    seconds.insert("noise-fit".to_owned(), start.elapsed().as_secs_f64());
    let bench = bench;
    let mut indicators = Indicators::default();
    let mut sections = Map::new();
    type Section<'a> = &'a dyn Fn(&Bench, &mut Indicators) -> Result<Value>;
    let p12 =
        |bench: &Bench, out: &mut Indicators| temporal::p12(bench, out, &config.temporal_variants);
    let runs: [(&str, Section<'_>); 11] = [
        ("p2-noise", &noise::p2),
        ("p3-alternation", &noise::p3),
        ("p4-defects", &sensor::p4),
        ("p10-statistics", &sensor::p10),
        ("packing-parity", &sensor::parity),
        ("p9-centring", &output::p9),
        ("p11-chart", &output::p11),
        ("p13-banding", &output::p13),
        ("p15-traffic", &output::p15),
        ("p12-temporal", &p12),
        ("calibration", &calibration),
    ];
    for (name, section) in runs {
        if !wanted(name) {
            continue;
        }
        eprintln!("== {name}");
        begin(name);
        let t = Instant::now();
        let value = section(&bench, &mut indicators).with_context(|| name.to_owned())?;
        sections.insert(name.to_owned(), value);
        seconds.insert(name.to_owned(), t.elapsed().as_secs_f64());
    }
    if wanted("p7") {
        eprintln!("== p7");
        begin("p7");
        let t = Instant::now();
        let (p7_value, equivalence) = p7::p7(&bench, &mut indicators, config.pairs)?;
        sections.insert("p7-our-side".to_owned(), p7_value);
        seconds.insert("p7".to_owned(), t.elapsed().as_secs_f64());
        write_new_json(&config.out_dir.join(EQUIVALENCE_NAME), &equivalence)?;
    }
    let p1_frames = lane.as_ref().map(GpuLane::frames).unwrap_or_default();
    if lane.is_some() {
        let mut names: Vec<&str> = p1_frames.iter().map(|f| f.section.as_str()).collect();
        names.dedup();
        for name in names {
            let summary = P1Summary::of(p1_frames.iter().filter(|f| f.section == name));
            let pass = summary.pass;
            indicators.add(
                "P1",
                format!(
                    "{name}: GPU frames against the CPU{}",
                    if config.p1_seed_state {
                        " (temporal frames from the CPU's state)"
                    } else {
                        ""
                    }
                ),
                serde_json::to_value(&summary)?,
                "output within 1/255 on ≥ 99.9 % and ≤ 2/255 max (P010 2/1023), statistics \
                 slot and defect list exact, same S6 outcome",
                pass,
            );
        }
    }
    let (pass, verdicts) = verdicts(&indicators, partial, lane.is_some())?;
    seconds.insert("total".to_owned(), start.elapsed().as_secs_f64());
    let report = QualityReport {
        lane: if lane.is_some() { "gpu" } else { "cpu-l2" },
        adapter: device.as_ref().map(|d| d.facts().adapter.name.clone()),
        pass,
        partial,
        verdicts,
        indicators: indicators.0,
        sections,
        seconds,
        p1_frames,
        p1_seed_state: config.p1_seed_state,
    };
    write_new_json(&config.out_dir.join(REPORT_NAME), &report)?;
    Ok(report)
}

/// The motif calibration and the noise fits the other sections ran with.
fn calibration(bench: &Bench<'_>, _: &mut Indicators) -> Result<Value> {
    Ok(json!({
        "motif": {
            "seed": CALIBRATION_SEED,
            "method": "per absolute phase (x & 3) + 4(y & 3), the mean of 4 flat frames at 300 DN \
                       (motif and correlated noise on); gain = mean of the phase's CFA position / \
                       mean of the phase, Q4.12",
            "gains": bench.motif_gains,
            "q4_12_mean_gain": bench.motif.mean_gain(),
        },
        "noise_fit": {
            "first_seed": NOISE_FIT_SEED,
            "method": "per configuration, 3 frame pairs of a 200 DN flat field (motif and \
                       correlated noise on, motif grid, temporal and spatial off); fit = \
                       (measured σ_out/σ_in ÷ the mode factors' prediction)² for Y, C1 and C2; \
                       where S5 blends its demosaic with the quad path, blend = the quad \
                       path's σ_out/σ_in on the same frames (ramp above every signal), ρ(D, Q) \
                       from linear proxies with the block factors, and v_L, the quad level's \
                       variance over one sample's",
            "fits": bench.fits,
        },
    }))
}

/// A stream with the given output, colorimetry, temporal and spatial
/// switches, everything else at its default.
pub fn stream(
    format: OutputFormat,
    colorimetry: Colorimetry,
    temporal: bool,
    spatial: bool,
) -> StreamConfig {
    StreamConfig {
        format,
        colorimetry,
        temporal,
        spatial: SpatialConfig {
            luma: spatial,
            chroma: spatial,
            ..SpatialConfig::default()
        },
        ..StreamConfig::default()
    }
}

/// BT.709 full range with the given transfer.
pub fn full_range(transfer: Transfer) -> Colorimetry {
    Colorimetry {
        range: YcbcrRange::Full,
        transfer,
        ..Colorimetry::default()
    }
}

/// The central `fraction` of a `width` × `height` plane.
pub fn central(width: usize, height: usize, fraction: f64) -> Rect {
    let w = (width as f64 * fraction).round() as u32;
    let h = (height as f64 * fraction).round() as u32;
    Rect::new(
        (width as u32 - w) / 2,
        (height as u32 - h) / 2,
        w.max(1),
        h.max(1),
    )
}

/// Where output pixel 0's footprint starts and the step, in sensor pixels:
/// the plan's own sampling origin.
pub fn sampling(plan: &Plan) -> (f64, f64, f64) {
    (
        plan.sampling_origin.0.to_f64(),
        plan.sampling_origin.1.to_f64(),
        plan.step.to_f64(),
    )
}

/// The read area exactly centred in the plan's area (the P9 reference).
pub fn exact_centre(plan: &Plan) -> (f64, f64, f64) {
    let s = plan.step.to_f64();
    let (w, h) = plan.output;
    let a = plan.area;
    (
        f64::from(a.x) + (f64::from(a.width) - f64::from(w) * s) / 2.0,
        f64::from(a.y) + (f64::from(a.height) - f64::from(h) * s) / 2.0,
        s,
    )
}

/// The running mean of planes of one size.
#[derive(Debug, Default)]
pub struct MeanPlane {
    size: (usize, usize),
    sum: Vec<f64>,
    count: usize,
}

impl MeanPlane {
    pub fn add(&mut self, plane: &Plane) -> Result<()> {
        if self.count == 0 {
            self.size = (plane.width(), plane.height());
            self.sum = vec![0.0; plane.data().len()];
        } else if self.size != (plane.width(), plane.height()) {
            bail!("planes of different sizes");
        }
        for (s, v) in self.sum.iter_mut().zip(plane.data()) {
            *s += v;
        }
        self.count += 1;
        Ok(())
    }

    pub fn mean(&self) -> Result<Plane> {
        if self.count == 0 {
            bail!("no plane to average");
        }
        let n = self.count as f64;
        Ok(Plane::new(
            self.size.0,
            self.size.1,
            self.sum.iter().map(|s| s / n).collect(),
        )?)
    }
}

/// `value` rounded to `digits` decimals, for readable reports.
pub fn round(value: f64, digits: i32) -> f64 {
    let scale = 10f64.powi(digits);
    (value * scale).round() / scale
}
