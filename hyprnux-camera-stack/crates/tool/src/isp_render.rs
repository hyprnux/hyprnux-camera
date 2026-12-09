//! `isp-render`: the offline render tool. One saved raw frame (or a
//! burst, in order: the temporal blend needs one) goes through one
//! treatment setting on the GPU, and the result is written as files:
//!
//! - the **light path** (`hyprnux-camera-stack-floor`): Economy (`light`,
//!   S/2 + D + T, detail natural) or Balanced (`balanced`, S/2 + D + T + N,
//!   detail smooth), `--detail` and `--temporal` changing the stages, or
//!   any floor kernel set named with `--variants`; full size is the floor's
//!   3852x2176 (bilinear), 1080p its bin2c and 720p its mean3 reduction (with
//!   `--daemon-path` the route crate's: at 1080p the 4x4 block on a sensor
//!   with a site pattern);
//! - the **full pipeline** (`full`, the service's S1-S8 from host memory,
//!   as `isp-output` feeds it), which ignores the options.
//!
//! In `--out DIR` (which must not exist): `out.nv12` (the output buffer)
//! and `out.nv12.txt` (its layout and colorimetry, the keys camera-sink's
//! `--save` writes), `out.png` (8-bit RGB, lossless: the NV12 turned back
//! to R′G′B′ with the path's own colorimetry, see [`nv12_to_rgb`]) and
//! `render.json`. It prints the GPU time of the setting (p50 and p95 over
//! `--repeat` runs of the last frame, the GT clock beside), the reference
//! check and, with `--flat-metrics`, the column-pattern measure of
//! [`flat_metrics`].
//!
//! The reference check: the light path against the floor's CPU reference
//! of the same stages over the whole burst (byte for byte; within 2 codes
//! when the floating-point denoise runs), and its statistics of the last
//! burst frame that gathered them against their CPU reference (the full
//! pipeline's slot, word for word); the full pipeline against the CPU
//! lane, each frame judged with P1's tolerance (`--no-check` skips both).
//!
//! Inputs: `--raw FILE` (repeated for a burst) with `--layout
//! packed10:STRIDE` (CSI-2 RAW10, 4820 bytes of samples a line, any stride
//! of 4820 or more: the camera's is 4864, its padding never read) or
//! `u16:7744` (10 bits in 16-bit little-endian words), checked against the
//! file size (2176 lines of the stride). Without `--layout`, the first
//! frame's sidecar gives it (its `packing` and `stride`). A 16-bit
//! frame is repacked to RAW10 on the CPU for the light path; a sample above
//! 1023 is counted and refused there. The 3A values come from the sidecar
//! `FILE.txt` the daemon's `--save-raw` writes, else unity (and
//! `render.json` says which); `--wb`, `--ccm`, `--gain` and `--noise`
//! override them. `--synthetic N` instead renders frames 0..N of a
//! synthetic scene (`--scene texture`, the floor bench's, by default;
//! `chart`, the colour chart; `marks`, the grid of centring marks);
//! `--no-noise` leaves out the sensor's noise and motif (the defects stay);
//! `--synthetic-gain max|middle|min` sets the sensor's analogue gain
//! (15.5, 3.94 or 1, maximum by default), `--texture LOW,HIGH` the texture's
//! levels (DN above black, 40,700 by default).
//!
//! The noise fit follows the frame's gain, as in the daemon: the
//! sensor's model ([`NoiseModel::for_gain`]) at the analogue gain times the
//! sensor's held digital gain ([`OV08X40_DIGITAL_GAIN`]). A sidecar's
//! analogue gain is its landed `gain_milli` over its ISP `digital_gain`; a
//! synthetic frame's is its `--synthetic-gain`; with no sidecar the model is
//! taken at its measured gain (38.75). `--gain G` sets that total gain.
//! The light path's denoise reads it through `FloorPass::set_sensor_noise`;
//! `render.json`'s `sensor_noise` holds it.
//!
//! Both paths read one colour, one tone curve, one defect map and one
//! read window: the frame's white balance, gains and CCM
//! ([`FrameParams`], identity CCM and the bench's white balance on
//! synthetic frames, the chart's own balance on the chart); the curve of
//! the stream's configuration ([`ToneCurve`], sampled by the light path);
//! the generator's defect map on synthetic frames, none on files; and
//! the floor's read window: the full pipeline plans the floor's
//! `Geometry::full_request`, the floor's window as its crop and, below
//! full size, each output pixel's footprint (the rule's 4x4 block sits
//! one raw pixel off it at 1080p). The full pipeline runs no shading grid (the light
//! path has none). `--p8-tables` gives the full pipeline P8's bench
//! tables and read area instead (its frames equal P8's).
//!
//! The look ([`crate::isp_look`]): `--brightness`,
//! `--contrast`, `--gamma`, `--saturation` and `--lift auto|off|GAIN`
//! (off by default: every key neutral gives the plain picture), with the
//! lift's `--shoulder KNEE_EV[,firm|gentle]` (default `0,gentle`, the
//! look's). `--daemon-look` takes none of them: it is the shipped
//! settings as the daemon applies them ([`LookOptions::daemon`]: a lift
//! of 2^0.75, the owner's pick). `--preset NAME` and `--settings FILE`
//! take the settings the camera's own reader resolves instead ([`resolve`]:
//! the shipped `config.toml` of `--data-dir` (the install's by default),
//! then the preset named, or the file as the user's level, with its own
//! `preset` line): the look as `--daemon-look` takes it, and the colour
//! matrices at `matrix`'s strength and the frame's gain. The keys the
//! render has no stage for (denoise, sharpness, flicker...) are named
//! in `render.json`'s `settings`, not applied. Both paths take one tone
//! ([`ToneCurve::of_look`]) and one frame colour; `render.json`'s `tone`
//! records what they were built from.
//!
//! The quad gain correction ([`crate::isp_quad`]): `--pattern
//! on|off|neutral` (on by default), the daemon's on both paths; `off` is
//! the render before it, `neutral` runs it with every gain 1.
//! `render.json`'s `pattern` says what the last frame ran with.
//!
//! On the chart, `render.json` and the printout give each patch's mean
//! Y′, Cb and Cr; on the marks, each mark's centroid in output pixels,
//! both through the path's own read window; on the `ramp` (black to 1.25 ×
//! white, white balance 1), the means at [`RAMP_POINTS`]; on the `flat`
//! level (`--light` × white), its mean. `--light` scales the chart's
//! white, `--patch-level` sets its saturated patch (× its white).
//!
//! `--daemon-path` ([`crate::isp_route`]): the render takes the path
//! the daemon would take for the settings (`--settings`/`--preset`, else the
//! shipped file) and the frames' layout: the light path, the full pipeline
//! as the economy profile, or the full pipeline, from the route crate both
//! call. The keys that choose a path or a stage are applied; the options
//! that would choose one against the settings are refused. `render.json`
//! gains an object `route`. `--plan-only` writes that object and what is
//! known without rendering, with no GPU and no image; `--sensor NAME` then
//! plans another sensor file of the data folder.
//!
//! It never opens a camera node and reads only the files it is given.

use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context as _, Result};
use gen::defects::DefectPlan;
use gen::generate::Generator;
use gen::noise::{GainPoint, NoiseDraw};
use gen::scene::{Chart, ChartPatch, Content, Effects, Marks, PatchKind, Scene};
use gen::sensor::SensorDesc;
use hyprnux_camera_stack_floor::abi::{ladder_shape, stage, variants, Reduce, Variant, TILE_SHAPE};
use hyprnux_camera_stack_floor::cpu::{compare, reference, Raw};
use hyprnux_camera_stack_floor::ladder::{
    denoise_reference, luma_noise, sharpen_reference, temporal_reference, DefectMap as FloorDefects,
};
use hyprnux_camera_stack_floor::setup::{BENCH_WHITE_BALANCE, RAW_HEIGHT, RAW_WIDTH};
use hyprnux_camera_stack_floor::stats::{self as floor_stats, stats_reference, Stamp};
use hyprnux_camera_stack_floor::{Extras, FloorPass, Geometry, Inputs};
use hyprnux_camera_stack_gpu::{ActualFrequency, ComputeDevice, RenderMinor, VulkanInstance};
use hyprnux_camera_stack_isp::{
    ChromaSiting, DefectMap, FrameParams, Look, NoiseAtGain, NoiseModel, OutputLayout,
    SlotComparison, StatsSlot, StreamConfig, ToneCurve, Variant as IspVariant,
    OV08X40_DIGITAL_GAIN,
};
use hyprnux_camera_stack_route::{FrameNoise, LightPlan};
use hyprnux_camera_stack_sensor::config::SHIPPED_DIR;
use hyprnux_camera_stack_sensor::settings::CameraSettings;
use hyprnux_camera_stack_synth as gen;
use hyprnux_camera_stack_uapi::UdmabufDevice;
use serde::Serialize;

use crate::isp_look::{
    auto_split, frame_stats, lift_of, resolve, AutoFacts, LiftChoice, LookOptions, Resolved,
    SettingsFacts, SettingsPick, StatsInput, ToneFacts,
};
use crate::isp_output::{plan_size, render_full, DaemonFull, FullRender, FullTables};
use crate::isp_quad::{LightField, PatternFacts, PatternMode};
use crate::isp_quality::rig::OutputSize;
use crate::isp_route::{self, Daemon, DaemonOptions, RouteFacts};
use crate::isp_sensor::{cases, defect_effects, pack_frame, SEED, SENSOR_GAIN};
use crate::png;
use hyprnux_camera_stack_floor::quad_gain::QuadTable;

pub const REPORT_NAME: &str = "render.json";

/// The look options `--daemon-look` stands for.
const LOOK_OPTIONS: [&str; 6] = [
    "--brightness",
    "--contrast",
    "--gamma",
    "--saturation",
    "--lift",
    "--shoulder",
];

/// The largest code difference allowed between the denoise kernels and
/// their CPU reference (floating point), the floor bench's.
const DENOISE_BOUND: u8 = 2;
/// Lines of every OV08X40 full-mode frame.
const LINES: usize = RAW_HEIGHT as usize;
/// Samples of a line.
const SAMPLES: usize = 3856;

/// How the saved frame's samples are stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum InputLayout {
    /// CSI-2 RAW10, 4820 bytes a line.
    Packed10,
    /// 10 bits in the low bits of 16-bit little-endian words, 7744 bytes a
    /// line (3856 samples, 16 of padding).
    U16,
}

impl InputLayout {
    /// The line stride the stages read: the samples alone.
    pub fn stride(self) -> usize {
        match self {
            InputLayout::Packed10 => 4820,
            InputLayout::U16 => 7744,
        }
    }

    pub fn frame_bytes(self) -> usize {
        self.stride() * LINES
    }

    /// The full pipeline's bench case of this layout.
    fn case(self) -> &'static str {
        match self {
            InputLayout::Packed10 => "raw10-packed-4820",
            InputLayout::U16 => "raw10-unpacked-7744",
        }
    }

    /// The sidecar's `packing` value of this layout.
    fn sidecar_packing(self) -> &'static str {
        match self {
            InputLayout::Packed10 => "csi2raw10",
            InputLayout::U16 => "unpacked16",
        }
    }
}

/// The widest line stride a file may have, in bytes.
const MAX_FILE_STRIDE: usize = 65_536;

/// How a file's lines are stored: the packing and the line stride in
/// bytes. A RAW10 line may carry padding after its 4820 bytes (the
/// camera's lines are 4864 bytes); the padding is cut at load and never
/// read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct FileLayout {
    packing: InputLayout,
    stride: usize,
}

impl FileLayout {
    /// RAW10 at any stride of 4820 bytes or more; 16-bit at 7744 bytes.
    pub fn new(packing: InputLayout, stride: usize) -> Result<FileLayout> {
        match packing {
            InputLayout::Packed10 => ensure!(
                (packing.stride()..=MAX_FILE_STRIDE).contains(&stride),
                "a RAW10 stride of {stride} bytes: {} to {MAX_FILE_STRIDE}",
                packing.stride()
            ),
            InputLayout::U16 => ensure!(
                stride == packing.stride(),
                "a 16-bit stride of {stride} bytes: only {}",
                packing.stride()
            ),
        }
        Ok(FileLayout { packing, stride })
    }

    /// `packed10:STRIDE` or `u16:7744`.
    pub fn parse(text: &str) -> Result<FileLayout> {
        let bad = || anyhow::anyhow!("--layout {text}: packed10:STRIDE (4820 or more) or u16:7744");
        let (name, stride) = text.split_once(':').ok_or_else(bad)?;
        let packing = match name {
            "packed10" => InputLayout::Packed10,
            "u16" => InputLayout::U16,
            _ => return Err(bad()),
        };
        let stride: usize = stride.parse().map_err(|_| bad())?;
        FileLayout::new(packing, stride).with_context(|| format!("--layout {text}"))
    }

    /// The layout a sidecar states (`packing` and `stride`).
    fn of_sidecar(text: &str) -> Result<FileLayout> {
        let values = sidecar_values(text);
        let get = |key: &str| {
            values
                .iter()
                .find(|(k, _)| k == key)
                .map(|(_, v)| v.as_str())
                .with_context(|| format!("the sidecar has no {key}"))
        };
        let packing = match get("packing")? {
            "csi2raw10" => InputLayout::Packed10,
            "unpacked16" => InputLayout::U16,
            other => bail!("the sidecar's packing {other}: csi2raw10 or unpacked16"),
        };
        FileLayout::new(packing, get("stride")?.parse().context("stride")?)
    }

    pub fn packing(self) -> InputLayout {
        self.packing
    }

    pub fn stride(self) -> usize {
        self.stride
    }

    pub fn frame_bytes(self) -> usize {
        self.stride * LINES
    }

    /// The frame with each line cut to its packing's stride: the padding
    /// bytes after a line's samples are dropped unread.
    pub fn compact(self, bytes: Vec<u8>) -> Result<Vec<u8>> {
        ensure!(
            bytes.len() == self.frame_bytes(),
            "a frame of {} bytes, not {}",
            bytes.len(),
            self.frame_bytes()
        );
        let keep = self.packing.stride();
        if keep == self.stride {
            return Ok(bytes);
        }
        Ok(bytes
            .chunks_exact(self.stride)
            .flat_map(|line| &line[..keep])
            .copied()
            .collect())
    }
}

/// The output size asked.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RenderSize {
    Full,
    P1080,
    P720,
}

impl RenderSize {
    pub fn parse(text: &str) -> Result<RenderSize> {
        match text {
            "full" => Ok(RenderSize::Full),
            "1080p" => Ok(RenderSize::P1080),
            "720p" => Ok(RenderSize::P720),
            other => bail!("--size {other}: full, 1080p or 720p"),
        }
    }

    /// The light path's reduction (design 1.5).
    pub fn reduce(self) -> Reduce {
        match self {
            RenderSize::Full => Reduce::Bilinear,
            RenderSize::P1080 => Reduce::Bin2Centred,
            RenderSize::P720 => Reduce::Mean3,
        }
    }

    /// The full pipeline's output (1080p in its V1 variant, as the benches).
    fn output_size(self) -> OutputSize {
        match self {
            RenderSize::Full => OutputSize::new(3852, 2176),
            RenderSize::P1080 => OutputSize::with_variant(1920, 1080, IspVariant::V1),
            RenderSize::P720 => OutputSize::new(1280, 720),
        }
    }

    fn of(reduce: Reduce) -> RenderSize {
        match reduce.factor() {
            1 => RenderSize::Full,
            2 => RenderSize::P1080,
            _ => RenderSize::P720,
        }
    }
}

/// The preset (design 1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Treatment {
    Light,
    Balanced,
    Full,
}

impl Treatment {
    pub fn parse(text: &str) -> Result<Treatment> {
        match text {
            "light" => Ok(Treatment::Light),
            "balanced" => Ok(Treatment::Balanced),
            "full" => Ok(Treatment::Full),
            other => bail!("--treatment {other}: light, balanced or full"),
        }
    }
}

/// The detail option (design 1.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Detail {
    Smooth,
    Natural,
    Sharp,
}

impl Detail {
    pub fn parse(text: &str) -> Result<Detail> {
        match text {
            "smooth" => Ok(Detail::Smooth),
            "natural" => Ok(Detail::Natural),
            "sharp" => Ok(Detail::Sharp),
            other => bail!("--detail {other}: smooth, natural or sharp"),
        }
    }
}

/// Where the frames come from.
#[derive(Debug, Clone)]
pub enum Source {
    Files {
        paths: Vec<PathBuf>,
        /// `--layout`, else the first frame's sidecar's.
        layout: Option<FileLayout>,
    },
    /// Frames 0..frames of a synthetic scene.
    Synthetic { frames: u64, scene: SceneKind },
}

/// The synthetic scene.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SceneKind {
    /// The floor bench's texture.
    Texture,
    /// The colour chart ([`Chart::bench`]).
    Chart,
    /// The grid of centring marks ([`Marks::bench`]).
    Marks,
    /// A grey ramp from black to 1.25 × the sensor's white, left to right
    /// (the look proofs: [`RAMP_POINTS`] read on it).
    Ramp,
    /// One grey level over the frame: `--light` × the sensor's white.
    Flat,
}

impl SceneKind {
    pub fn parse(text: &str) -> Result<SceneKind> {
        match text {
            "texture" => Ok(SceneKind::Texture),
            "chart" => Ok(SceneKind::Chart),
            "marks" => Ok(SceneKind::Marks),
            "ramp" => Ok(SceneKind::Ramp),
            "flat" => Ok(SceneKind::Flat),
            other => bail!("--scene {other}: texture, chart, marks, ramp or flat"),
        }
    }
}

/// The sensor's white above black, DN (OV08X40: 1023 − 64): linear 1 on
/// every path once the gains are 1.
const WHITE_DN: f64 = 959.0;
/// The ramp's top, a multiple of white: its last fifth clips.
const RAMP_TOP: f64 = 1.25;
/// The ramp's levels the render reads, as shares of white.
pub const RAMP_POINTS: [f64; 7] = [0.045, 0.09, 0.18, 0.36, 0.5, 0.72, 1.15];
/// The bench chart's saturated patch, a multiple of its white.
const CHART_SATURATED: f64 = 2.5;

/// The 3A values a render runs with, the same on both paths (S8's
/// [`FrameParams`]; the light path folds them into its integer matrix).
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Colour {
    pub white_balance: [f64; 4],
    pub digital_gain: f64,
    pub residual_gain: f64,
    pub ccm: [[f64; 4]; 3],
    /// The total gain the noise model is taken at: the analogue gain
    /// times the sensor's held digital gain ([`OV08X40_DIGITAL_GAIN`]).
    pub gain: f64,
}

const IDENTITY: [[f64; 4]; 3] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
];

impl Colour {
    fn unity() -> Colour {
        Colour {
            white_balance: [1.0; 4],
            digital_gain: 1.0,
            residual_gain: 1.0,
            ccm: IDENTITY,
            // Unknown: the model's measured gain.
            gain: f64::from(SENSOR_GAIN),
        }
    }

    fn frame_params(&self) -> FrameParams {
        FrameParams {
            white_balance: self.white_balance.map(|v| v as f32),
            digital_gain: self.digital_gain as f32,
            residual_gain: self.residual_gain as f32,
            ccm: self.ccm.map(|row| row.map(|v| v as f32)),
            ..FrameParams::default()
        }
    }
}

/// What the command was asked.
#[derive(Debug, Clone)]
pub struct RenderConfig {
    pub source: Source,
    pub size: Option<RenderSize>,
    pub treatment: Treatment,
    pub detail: Option<Detail>,
    pub temporal: Option<bool>,
    /// Floor kernels named outright (the light path; frame n runs kernel n
    /// mod their count).
    pub variants: Option<Vec<Variant>>,
    pub wb: Option<[f64; 4]>,
    pub ccm: Option<[[f64; 4]; 3]>,
    pub gain: Option<f64>,
    /// The light path's per-sample noise model (σ² = a·level + b, DN).
    pub noise: Option<(f32, f32)>,
    /// The synthetic sensor's analogue gain (maximum by default).
    pub synthetic_gain: Option<GainPoint>,
    /// The synthetic texture's levels, DN above black.
    pub texture: Option<(f64, f64)>,
    pub repeat: u32,
    pub check: bool,
    pub flat_metrics: bool,
    /// Also `out.rgb`: the bytes the PNG encodes (the PNG gate).
    pub write_rgb: bool,
    /// The full pipeline with P8's bench tables and read area (synthetic
    /// frames only).
    pub p8_tables: bool,
    /// Synthetic frames without the sensor's noise and motif (the defects
    /// stay): what is left between the paths is their colour, tone and
    /// geometry.
    pub noiseless: bool,
    /// Brightness, contrast, gamma, saturation and the mid-tone lift.
    pub look: LookOptions,
    /// The settings `--preset` or `--settings` resolved to (the look above
    /// is theirs, and the colour matrix).
    pub settings: Option<Resolved>,
    /// The synthetic scene's light: the chart's white × it, the flat
    /// scene's level in shares of white.
    pub light: Option<f64>,
    /// The chart's saturated patch, a multiple of its white (2.5 by
    /// default; the background's 0.2 leaves the chart without it).
    pub patch_level: Option<f64>,
    /// The quad gain correction (on by default).
    pub pattern: PatternMode,
    /// `--daemon-path`: the render takes the path the daemon would take
    /// ([`crate::isp_route`]).
    pub daemon: Option<DaemonOptions>,
    pub out: PathBuf,
    pub render_minor: RenderMinor,
    pub udmabuf_device: PathBuf,
    pub drm_class_dir: PathBuf,
}

impl RenderConfig {
    pub fn defaults() -> RenderConfig {
        RenderConfig {
            source: Source::Synthetic {
                frames: 1,
                scene: SceneKind::Texture,
            },
            size: None,
            treatment: Treatment::Balanced,
            detail: None,
            temporal: None,
            variants: None,
            wb: None,
            ccm: None,
            gain: None,
            noise: None,
            synthetic_gain: None,
            texture: None,
            repeat: 50,
            check: true,
            flat_metrics: false,
            write_rgb: false,
            p8_tables: false,
            noiseless: false,
            look: LookOptions::NEUTRAL,
            settings: None,
            light: None,
            patch_level: None,
            pattern: PatternMode::On,
            daemon: None,
            out: PathBuf::new(),
            render_minor: crate::DEFAULT_RENDER_MINOR,
            udmabuf_device: PathBuf::from(hyprnux_camera_stack_uapi::UDMABUF_DEVICE),
            drm_class_dir: PathBuf::from(hyprnux_camera_stack_gpu::DRM_CLASS_DIR),
        }
    }
}

fn numbers<const N: usize>(name: &str, text: &str) -> Result<[f64; N]> {
    let values: Vec<f64> = text
        .split(',')
        .map(|v| v.trim().parse::<f64>())
        .collect::<Result<_, _>>()
        .with_context(|| format!("{name} {text}"))?;
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "{name}: a value is not finite"
    );
    values
        .try_into()
        .map_err(|v: Vec<f64>| anyhow::anyhow!("{name}: {} numbers, not {N}", v.len()))
}

fn variant_named(name: &str) -> Result<Variant> {
    variants()
        .into_iter()
        .find(|v| v.name() == name)
        .with_context(|| format!("no floor kernel {name} (`isp-floor --variants list`)"))
}

/// Parses the command's arguments (after `isp-render`).
pub fn parse(args: impl Iterator<Item = String>) -> Result<RenderConfig> {
    let mut config = RenderConfig::defaults();
    let mut args = args;
    let (mut paths, mut layout, mut synthetic, mut out) = (Vec::new(), None, None, None);
    let mut scene = None;
    let neutral = Look::NEUTRAL;
    let (mut contrast, mut gamma, mut saturation) =
        (neutral.contrast(), neutral.gamma(), neutral.saturation());
    let mut shoulder = neutral.shoulder();
    // `--daemon-look`, and the last look option given (they exclude each
    // other).
    let (mut daemon_look, mut look_option) = (false, None);
    // `--preset`/`--settings` (the settings the camera's reader resolves)
    // and the folder it reads them in.
    let (mut pick, mut data_dir) = (None, None);
    // `--daemon-path`, `--plan-only`, `--sensor`, and the options named (the
    // ones the daemon's path refuses are found by name).
    let (mut daemon_path, mut plan_only, mut sensor) = (false, false, None);
    let mut given: Vec<String> = Vec::new();
    while let Some(arg) = args.next() {
        given.push(arg.clone());
        match arg.as_str() {
            "--daemon-path" => {
                daemon_path = true;
                continue;
            }
            "--plan-only" => {
                plan_only = true;
                continue;
            }
            "--daemon-look" => {
                daemon_look = true;
                continue;
            }
            "--no-check" => {
                config.check = false;
                continue;
            }
            "--flat-metrics" => {
                config.flat_metrics = true;
                continue;
            }
            "--write-rgb" => {
                config.write_rgb = true;
                continue;
            }
            "--p8-tables" => {
                config.p8_tables = true;
                continue;
            }
            "--no-noise" => {
                config.noiseless = true;
                continue;
            }
            _ => {}
        }
        let value = args
            .next()
            .with_context(|| format!("{arg} needs a value"))?;
        if LOOK_OPTIONS.contains(&arg.as_str()) {
            look_option = Some(arg.clone());
        }
        match arg.as_str() {
            "--raw" => paths.push(PathBuf::from(value)),
            "--layout" => layout = Some(FileLayout::parse(&value)?),
            "--synthetic" => synthetic = Some(value.parse::<u64>().context("--synthetic")?),
            "--scene" => scene = Some(SceneKind::parse(&value)?),
            "--size" => config.size = Some(RenderSize::parse(&value)?),
            "--treatment" => config.treatment = Treatment::parse(&value)?,
            "--detail" => config.detail = Some(Detail::parse(&value)?),
            "--temporal" => {
                config.temporal = Some(match value.as_str() {
                    "on" => true,
                    "off" => false,
                    other => bail!("--temporal {other}: on or off"),
                })
            }
            "--variants" => {
                config.variants = Some(value.split('+').map(variant_named).collect::<Result<_>>()?)
            }
            "--wb" => config.wb = Some(numbers::<4>("--wb", &value)?),
            "--ccm" => {
                let v: Vec<&str> = value.split(',').collect();
                let m = match v.len() {
                    9 => {
                        let n = numbers::<9>("--ccm", &value)?;
                        [
                            [n[0], n[1], n[2], 0.0],
                            [n[3], n[4], n[5], 0.0],
                            [n[6], n[7], n[8], 0.0],
                        ]
                    }
                    12 => {
                        let n = numbers::<12>("--ccm", &value)?;
                        [
                            [n[0], n[1], n[2], n[3]],
                            [n[4], n[5], n[6], n[7]],
                            [n[8], n[9], n[10], n[11]],
                        ]
                    }
                    n => bail!("--ccm: {n} numbers, not 9 or 12"),
                };
                config.ccm = Some(m);
            }
            "--gain" => {
                let g: f64 = value.parse().context("--gain")?;
                ensure!(g.is_finite() && g >= 1.0, "--gain {g}: at least 1");
                config.gain = Some(g);
            }
            "--synthetic-gain" => {
                config.synthetic_gain = Some(match value.as_str() {
                    "max" => GainPoint::Max,
                    "middle" => GainPoint::Middle,
                    "min" => GainPoint::Min,
                    other => bail!("--synthetic-gain {other}: max, middle or min"),
                })
            }
            "--texture" => {
                let [low, high] = numbers::<2>("--texture", &value)?;
                ensure!(
                    (0.0..high).contains(&low) && high <= 1023.0,
                    "--texture {low},{high}: 0 <= LOW < HIGH <= 1023"
                );
                config.texture = Some((low, high));
            }
            "--noise" => {
                let [a, b] = numbers::<2>("--noise", &value)?;
                ensure!(a >= 0.0 && b >= 0.0, "--noise: a and b at least 0");
                config.noise = Some((a as f32, b as f32));
            }
            "--repeat" => config.repeat = value.parse().context("--repeat")?,
            "--brightness" => config.look.brightness = LookOptions::brightness_of(&value)?,
            "--contrast" => contrast = value.parse().context("--contrast")?,
            "--gamma" => gamma = value.parse().context("--gamma")?,
            "--saturation" => saturation = value.parse().context("--saturation")?,
            "--lift" => config.look.lift = LiftChoice::parse(&value)?,
            "--shoulder" => {
                shoulder = hyprnux_camera_stack_isp::Shoulder::parse(&value)
                    .with_context(|| format!("--shoulder {value}"))?;
            }
            "--light" => {
                let l: f64 = value.parse().context("--light")?;
                ensure!(
                    l.is_finite() && (0.0..=16.0).contains(&l),
                    "--light {l}: 0 to 16"
                );
                config.light = Some(l);
            }
            "--patch-level" => {
                let l: f64 = value.parse().context("--patch-level")?;
                ensure!(
                    l.is_finite() && (0.0..=16.0).contains(&l),
                    "--patch-level {l}: 0 to 16"
                );
                config.patch_level = Some(l);
            }
            "--pattern" => config.pattern = PatternMode::parse(&value)?,
            "--preset" => {
                ensure!(pick.is_none(), "--preset and --settings: one of them");
                pick = Some(SettingsPick::Preset(value));
            }
            "--settings" => {
                ensure!(pick.is_none(), "--preset and --settings: one of them");
                pick = Some(SettingsPick::File(PathBuf::from(value)));
            }
            "--data-dir" => data_dir = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--sensor" => sensor = Some(value),
            other => bail!("isp-render: unknown option {other}"),
        }
    }
    isp_route::check_options(&given, daemon_path, plan_only)?;
    ensure!(
        daemon_path || pick.is_some() || data_dir.is_none(),
        "--data-dir: with --preset NAME or --settings FILE"
    );
    if daemon_path {
        // The settings are the daemon's: the picked ones, else the shipped
        // file's; every key that picks a path or a stage is applied, and no
        // option stands for one (`check_options` refused them). The
        // reference check has no daemon path to compare with.
        let resolved = isp_route::resolve_settings(data_dir, pick)?;
        config.look = resolved.options;
        config.settings = Some(resolved);
        config.daemon = Some(DaemonOptions { plan_only, sensor });
        config.check = false;
        config.pattern = PatternMode::Off;
    } else if let Some(pick) = pick {
        ensure!(
            !daemon_look,
            "--daemon-look and --preset/--settings are each the whole look"
        );
        if let Some(option) = look_option {
            bail!("--preset/--settings are the whole look: not with {option}");
        }
        ensure!(
            config.ccm.is_none(),
            "--ccm: not with --preset/--settings (the settings' matrix is the render's)"
        );
        let data_dir = data_dir.unwrap_or_else(|| PathBuf::from(SHIPPED_DIR));
        let resolved = resolve(&data_dir, &pick)?;
        config.look = resolved.options;
        config.settings = Some(resolved);
    } else if daemon_look {
        if let Some(option) = look_option {
            bail!("--daemon-look is the whole look: not with {option}");
        }
        config.look = LookOptions::daemon(&CameraSettings::default())?;
    } else {
        config.look.look = Look::new(contrast, gamma, saturation)?.with_shoulder(shoulder);
    }
    config.out = out.context("isp-render needs --out DIR")?;
    config.source = match (paths.is_empty(), synthetic) {
        // `--plan-only` reads no image: the source is never used.
        _ if plan_only => config.source.clone(),
        (false, None) => Source::Files { paths, layout },
        (true, Some(frames)) => {
            ensure!(
                (1..=16).contains(&frames),
                "--synthetic {frames}: 1 to 16 frames"
            );
            Source::Synthetic {
                frames,
                scene: scene.unwrap_or(SceneKind::Texture),
            }
        }
        _ => bail!("isp-render needs --raw FILE [--raw FILE...] or --synthetic N, not both"),
    };
    let synthetic = matches!(config.source, Source::Synthetic { .. });
    ensure!(
        !synthetic || layout.is_none(),
        "--layout names a file's layout: with --raw FILE"
    );
    ensure!(
        synthetic || scene.is_none(),
        "--scene names a synthetic scene: with --synthetic N"
    );
    ensure!(
        synthetic || !config.p8_tables,
        "--p8-tables: with --synthetic N"
    );
    ensure!(
        synthetic || !config.noiseless,
        "--no-noise: with --synthetic N"
    );
    ensure!(
        synthetic || config.synthetic_gain.is_none(),
        "--synthetic-gain: with --synthetic N"
    );
    let scene = scene.unwrap_or(SceneKind::Texture);
    ensure!(
        config.texture.is_none() || (synthetic && scene == SceneKind::Texture),
        "--texture: with --synthetic N and --scene texture"
    );
    ensure!(
        config.light.is_none()
            || (synthetic && matches!(scene, SceneKind::Chart | SceneKind::Flat)),
        "--light: with --synthetic N and --scene chart or flat"
    );
    ensure!(
        config.patch_level.is_none() || (synthetic && scene == SceneKind::Chart),
        "--patch-level: with --synthetic N and --scene chart"
    );
    if let Some(set) = &config.variants {
        ensure!(
            config.treatment != Treatment::Full,
            "--variants names floor kernels: not with --treatment full"
        );
        let first = set.first().context("an empty --variants")?;
        let size = RenderSize::of(first.reduce);
        ensure!(
            config.size.is_none_or(|s| s == size),
            "--size disagrees with the kernels' reduction"
        );
        config.size = Some(size);
    }
    ensure!(
        config.size.is_some(),
        "isp-render needs --size full|1080p|720p"
    );
    Ok(config)
}

/// The light path's kernels for a preset and its options: S/2 (each stage
/// set with the statistics, then without), D always, T unless off, N for
/// smooth, H for sharp.
pub fn light_set(reduce: Reduce, detail: Detail, temporal: bool) -> Vec<Variant> {
    let mut stages = stage::DPC;
    if temporal {
        stages |= stage::TEMPORAL;
    }
    stages |= match detail {
        Detail::Smooth => stage::DENOISE,
        Detail::Natural => stage::NONE,
        Detail::Sharp => stage::SHARPEN,
    };
    let wg = if stages & stage::TILED != 0 {
        TILE_SHAPE
    } else {
        ladder_shape(reduce)
    };
    let v = Variant::floor(reduce, wg);
    vec![v.with(stages | stage::STATS), v.with(stages)]
}

/// One input frame read and checked.
#[derive(Debug, Clone, Serialize)]
pub struct InputFacts {
    pub path: String,
    pub bytes: usize,
    pub fnv1a64: String,
    /// 16-bit samples above 1023 in the active lines (none for packed).
    pub over_1023: u64,
    pub sidecar: Option<String>,
}

/// The FNV-1a (64 bits) of `bytes`, as hexadecimal.
pub fn fnv1a64(bytes: &[u8]) -> String {
    let h = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
    });
    format!("{h:016x}")
}

/// A 16-bit frame (7744-byte lines) repacked to CSI-2 RAW10 (4820-byte
/// lines), and its count of samples above 1023 (written masked).
pub fn repack_u16(bytes: &[u8]) -> Result<(Vec<u8>, u64)> {
    let (src, dst) = (InputLayout::U16.stride(), InputLayout::Packed10.stride());
    ensure!(
        bytes.len() == InputLayout::U16.frame_bytes(),
        "a 16-bit frame of {} bytes",
        bytes.len()
    );
    let mut out = vec![0u8; InputLayout::Packed10.frame_bytes()];
    let mut over = 0u64;
    for (line, packed) in bytes.chunks_exact(src).zip(out.chunks_exact_mut(dst)) {
        for (four, group) in line[..SAMPLES * 2]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(packed.as_chunks_mut::<5>().0)
        {
            let mut low = 0u8;
            for i in 0..4 {
                let v = u16::from_le_bytes([four[2 * i], four[2 * i + 1]]);
                over += u64::from(v > 1023);
                let v = v & 0x3FF;
                group[i] = (v >> 2) as u8;
                low |= ((v & 3) as u8) << (2 * i);
            }
            group[4] = low;
        }
    }
    Ok((out, over))
}

/// The count of 16-bit samples above 1023 in a 16-bit frame's active
/// samples.
fn over_1023(bytes: &[u8]) -> u64 {
    bytes
        .chunks_exact(InputLayout::U16.stride())
        .flat_map(|line| line[..SAMPLES * 2].as_chunks::<2>().0)
        .filter(|s| u16::from_le_bytes(**s) > 1023)
        .count() as u64
}

/// The sidecar beside a frame file: `FILE.txt`.
fn sidecar_path(path: &Path) -> PathBuf {
    let mut text_path = path.as_os_str().to_owned();
    text_path.push(".txt");
    PathBuf::from(text_path)
}

/// The `key = value` lines of a sidecar.
fn sidecar_values(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|line| line.split_once('='))
        .map(|(k, v)| (k.trim().to_owned(), v.trim().to_owned()))
        .collect()
}

/// The 3A values of a sidecar (`--save-raw`'s keys), checked against the
/// file's layout (its real stride, and its packing when the sidecar
/// names one).
fn colour_of_sidecar(text: &str, layout: FileLayout) -> Result<Colour> {
    let values = sidecar_values(text);
    let get = |key: &str| {
        values
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
            .with_context(|| format!("the sidecar has no {key}"))
    };
    let stride: usize = get("stride")?.parse().context("stride")?;
    ensure!(
        stride == layout.stride(),
        "the sidecar's stride {stride} is not the layout's {}",
        layout.stride()
    );
    if let Ok(packing) = get("packing") {
        let want = layout.packing().sidecar_packing();
        ensure!(
            packing == want,
            "the sidecar's packing {packing} is not the layout's {want}"
        );
    }
    let ccm = numbers::<12>("ccm", get("ccm")?)?;
    // A frame whose stream ended before its W2 has no landed gain: unity.
    let gain_milli: f64 = match get("gain_milli") {
        Ok(v) => v.parse().context("gain_milli")?,
        Err(_) => 1000.0,
    };
    let residual_gain: f64 = match get("residual_gain") {
        Ok(v) => v.parse().context("residual_gain")?,
        Err(_) => 1.0,
    };
    let digital_gain: f64 = get("digital_gain")?.parse().context("digital_gain")?;
    ensure!(
        digital_gain.is_finite() && digital_gain > 0.0,
        "the sidecar's digital_gain {digital_gain} is not a gain"
    );
    // The landed total is the analogue gain times the ISP's digital gain;
    // the noise model reads the analogue gain times the sensor's held
    // digital gain (the sidecar's own `noise_gain` was the gain-38.75
    // entry on every frame before it was fixed, so it is not read).
    let analogue = (gain_milli / 1000.0 / digital_gain).max(1.0);
    Ok(Colour {
        white_balance: numbers::<4>("white_balance", get("white_balance")?)?,
        digital_gain,
        residual_gain,
        ccm: [
            [ccm[0], ccm[1], ccm[2], ccm[3]],
            [ccm[4], ccm[5], ccm[6], ccm[7]],
            [ccm[8], ccm[9], ccm[10], ccm[11]],
        ],
        gain: analogue * f64::from(OV08X40_DIGITAL_GAIN),
    })
}

/// The floor bench's texture generator.
#[cfg(test)]
fn texture() -> Result<Generator> {
    scene_generator(SceneKind::Texture, true, None, None, None, GainPoint::Max)
}

/// The bench chart under `light` (its white × it, 1 by default) with its
/// saturated patch at `patch_level` × its white (2.5 by default).
fn chart_of(light: Option<f64>, patch_level: Option<f64>) -> Chart {
    let bench = Chart::bench();
    Chart {
        white: bench.white * light.unwrap_or(1.0),
        saturated: patch_level.unwrap_or(CHART_SATURATED),
        ..bench
    }
}

/// The generator of a synthetic scene: the content (the chart and the
/// flat level under `light`, the chart's saturated patch at
/// `patch_level`, the texture's levels `texture`), the OV08X40's noise and
/// motif at analogue gain `gain` (unless `noise` is false) and the bench's
/// defects, the bench's seed.
fn scene_generator(
    kind: SceneKind,
    noise: bool,
    light: Option<f64>,
    patch_level: Option<f64>,
    texture: Option<(f64, f64)>,
    gain: GainPoint,
) -> Result<Generator> {
    let (name, content) = match kind {
        SceneKind::Texture => {
            let (low, high) = texture.unwrap_or((40.0, 700.0));
            ("texture", Content::Texture { low, high })
        }
        SceneKind::Chart => ("chart", Content::Chart(chart_of(light, patch_level))),
        SceneKind::Marks => ("marks", Content::Marks(Marks::bench())),
        SceneKind::Ramp => (
            "ramp",
            Content::Ramp {
                from: 0.0,
                to: RAMP_TOP * WHITE_DN,
            },
        ),
        SceneKind::Flat => (
            "flat",
            Content::Flat {
                level: light.unwrap_or(1.0) * WHITE_DN,
            },
        ),
    };
    let effects = if noise {
        defect_effects(None)
    } else {
        Effects {
            defects: Some(DefectPlan::bench()),
            ..Effects::none()
        }
    };
    let scene = Scene::new(name, content)?
        .with_effects(effects)?
        .with_gain(gain, NoiseDraw::Nominal);
    Ok(Generator::new(SensorDesc::ov08x40(), scene, SEED)?)
}

/// The noise model's total gain of a synthetic frame at `gain`.
fn synthetic_model_gain(gain: GainPoint) -> f64 {
    gain.factor() * f64::from(OV08X40_DIGITAL_GAIN)
}

/// The generator's defects as the static map both paths read.
fn generator_map(generator: &Generator) -> Result<DefectMap> {
    let points: Vec<(u32, u32)> = generator
        .defects()
        .context("the scene has no defect map")?
        .positions()
        .into_iter()
        .collect();
    Ok(DefectMap::from_points(RAW_WIDTH, RAW_HEIGHT, &points)?)
}

/// What a synthetic scene lets a render measure.
#[derive(Debug, Clone)]
enum Probes {
    None,
    /// The chart's patches.
    Patches(Vec<ChartPatch>),
    /// The marks' centres (sensor pixels) and their σ.
    Marks {
        centres: Vec<(f64, f64)>,
        sigma: f64,
    },
    /// The ramp's levels at [`RAMP_POINTS`], read over the active area.
    Ramp {
        active: gen::sensor::Rect,
    },
    /// The flat level (a share of white), read over the middle.
    Flat {
        level: f64,
    },
}

/// The frames as read (in their layout, each line cut to its samples),
/// the files' line stride, their facts, the 3A values and where those
/// came from, the static defect map both paths read, and what the scene
/// lets the render measure.
struct Loaded {
    layout: InputLayout,
    stride: usize,
    frames: Vec<Vec<u8>>,
    facts: Vec<InputFacts>,
    colour: Colour,
    colour_source: String,
    defects: DefectMap,
    probes: Probes,
}

fn load(config: &RenderConfig) -> Result<Loaded> {
    match &config.source {
        Source::Synthetic { frames, scene } => {
            let all = cases()?;
            let packed = all
                .iter()
                .find(|c| c.name == "raw10-packed-4820")
                .context("no case raw10-packed-4820")?;
            let gain = config.synthetic_gain.unwrap_or(GainPoint::Max);
            let generator = scene_generator(
                *scene,
                !config.noiseless,
                config.light,
                config.patch_level,
                config.texture,
                gain,
            )?;
            let frames: Vec<Vec<u8>> = (0..*frames)
                .map(|i| pack_frame(packed, &generator.frame(i)?.samples))
                .collect::<Result<_>>()?;
            let facts = frames
                .iter()
                .enumerate()
                .map(|(i, f)| InputFacts {
                    path: format!("synthetic {scene:?} frame {i}").to_lowercase(),
                    bytes: f.len(),
                    fnv1a64: fnv1a64(f),
                    over_1023: 0,
                    sidecar: None,
                })
                .collect();
            let defects = generator_map(&generator)?;
            let active = generator.sensor().active();
            // The full ISP's check frames' colour on both paths: the
            // bench's white balance (the chart's own on the chart) and an
            // identity CCM.
            let (white_balance, probes) = match scene {
                SceneKind::Texture => (BENCH_WHITE_BALANCE, Probes::None),
                SceneKind::Chart => {
                    let chart = chart_of(config.light, config.patch_level);
                    let [r, g, b] = chart.wb_gains;
                    ([r, g, g, b], Probes::Patches(chart.patches(active)))
                }
                // Greys: white balance 1.
                SceneKind::Ramp => ([1.0; 4], Probes::Ramp { active }),
                SceneKind::Flat => (
                    [1.0; 4],
                    Probes::Flat {
                        level: config.light.unwrap_or(1.0),
                    },
                ),
                SceneKind::Marks => {
                    let marks = Marks::bench();
                    (
                        BENCH_WHITE_BALANCE,
                        Probes::Marks {
                            centres: marks.centres(active),
                            sigma: marks.sigma,
                        },
                    )
                }
            };
            Ok(Loaded {
                layout: InputLayout::Packed10,
                stride: InputLayout::Packed10.stride(),
                frames,
                facts,
                colour: Colour {
                    white_balance,
                    digital_gain: 1.0,
                    residual_gain: 1.0,
                    ccm: IDENTITY,
                    gain: synthetic_model_gain(gain),
                },
                colour_source: "the benches' values (synthetic)".into(),
                defects,
                probes,
            })
        }
        Source::Files { paths, layout } => {
            let first = paths.first().context("isp-render needs --raw FILE")?;
            let layout = match layout {
                Some(l) => *l,
                None => {
                    let text_path = sidecar_path(first);
                    let text = std::fs::read_to_string(&text_path).with_context(|| {
                        format!(
                            "no --layout and no sidecar {} to take it from",
                            text_path.display()
                        )
                    })?;
                    FileLayout::of_sidecar(&text)
                        .with_context(|| format!("the sidecar {}", text_path.display()))?
                }
            };
            let mut frames = Vec::new();
            let mut facts = Vec::new();
            let mut colour = None;
            for path in paths {
                let bytes =
                    std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
                ensure!(
                    bytes.len() == layout.frame_bytes(),
                    "{}: {} bytes, not {} ({LINES} lines of {})",
                    path.display(),
                    bytes.len(),
                    layout.frame_bytes(),
                    layout.stride()
                );
                let text_path = sidecar_path(path);
                let sidecar = match std::fs::read_to_string(&text_path) {
                    Ok(text) => {
                        if colour.is_none() {
                            colour =
                                Some(colour_of_sidecar(&text, layout).with_context(|| {
                                    format!("the sidecar {}", text_path.display())
                                })?);
                        }
                        Some(text_path.display().to_string())
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => {
                        return Err(e).with_context(|| format!("reading {}", text_path.display()))
                    }
                };
                facts.push(InputFacts {
                    path: path.display().to_string(),
                    bytes: bytes.len(),
                    fnv1a64: fnv1a64(&bytes),
                    over_1023: if layout.packing() == InputLayout::U16 {
                        over_1023(&bytes)
                    } else {
                        0
                    },
                    sidecar,
                });
                frames.push(layout.compact(bytes)?);
            }
            let colour_source = if colour.is_some() {
                "the first frame's sidecar".to_owned()
            } else {
                "unity: no sidecar (white balance 1, identity CCM, the noise at the model's gain 38.75)"
                    .to_owned()
            };
            Ok(Loaded {
                layout: layout.packing(),
                stride: layout.stride(),
                frames,
                facts,
                colour: colour.unwrap_or_else(Colour::unity),
                colour_source,
                defects: DefectMap::new(RAW_WIDTH, RAW_HEIGHT),
                probes: Probes::None,
            })
        }
    }
}

/// The light path's result.
struct LightRun {
    geometry: Geometry,
    output: Vec<u8>,
    burst_ns: Vec<f64>,
    repeat_ns: Vec<f64>,
    clock_mhz: Vec<u32>,
    check: Option<Check>,
    stats_check: Option<StatsCheck>,
    pattern: PatternFacts,
}

/// The light path's statistics (the full pipeline's slot) of one frame
/// against their CPU reference, word for word.
#[derive(Debug, Clone, Serialize)]
pub struct StatsCheck {
    pub frame: u32,
    pub words: usize,
    pub differing: usize,
    /// The first differing word's meaning and both values.
    pub first: Option<String>,
    pub pass: bool,
}

impl StatsCheck {
    fn of(frame: u32, got: &StatsSlot, want: &StatsSlot) -> Result<StatsCheck> {
        let c = floor_stats::compare(got, want)?;
        let (differing, first) = match &c {
            SlotComparison::Equal { .. } => (0, None),
            SlotComparison::Differs {
                meaning,
                left,
                right,
                differing,
                ..
            } => (*differing, Some(format!("{meaning:?}: {left} vs {right}"))),
            SlotComparison::Shape { left, right } => (
                got.words().len(),
                Some(format!("shape {left:?} vs {right:?}")),
            ),
        };
        Ok(StatsCheck {
            frame,
            words: got.words().len(),
            differing,
            first,
            pass: c.passes(),
        })
    }
}

/// The light path against its CPU reference.
#[derive(Debug, Clone, Serialize)]
pub struct Check {
    pub compared: u64,
    pub differ: u64,
    pub max_diff: u8,
    pub bound: u8,
    pub pass: bool,
}

/// The floor's CPU reference of `set`'s stages over the burst `frames`,
/// each with its quad gain table (`tables`): the last frame's output.
fn light_reference(
    frames: &[Vec<u8>],
    tables: &[Option<QuadTable>],
    pass: &FloorPass<'_, '_>,
    set: &[Variant],
    defects: &FloorDefects,
    noise: (f32, f32),
) -> Result<Vec<u8>> {
    let any = |bit| set.iter().any(|v| v.has(bit));
    let (geometry, colour, lut) = (pass.geometry(), pass.colour(), pass.tone());
    let mut past = vec![0u8; geometry.output_bytes()];
    let mut want = vec![0u8; geometry.output_bytes()];
    for (bytes, table) in frames.iter().zip(tables) {
        let raw = Raw::new(bytes).context("a short frame")?;
        let raw = if any(stage::DPC) {
            raw.with_defects(defects)
        } else {
            raw
        };
        let raw = match table {
            Some(table) => raw.with_quad_gain(table),
            None => raw,
        };
        if any(stage::DENOISE) {
            denoise_reference(&raw, geometry, colour, lut, noise, &mut want);
        } else {
            reference(&raw, geometry, colour, lut, &mut want);
        }
        if any(stage::SHARPEN) {
            sharpen_reference(geometry, &mut want);
        }
        if any(stage::TEMPORAL) {
            temporal_reference(geometry, &past, &mut want);
            past.clone_from(&want);
        }
    }
    Ok(want)
}

#[allow(clippy::too_many_arguments)]
fn render_light(
    device: &ComputeDevice<'_>,
    clock: Option<&ActualFrequency>,
    frames: &[Vec<u8>],
    set: &[Variant],
    frame: &FrameParams,
    tone: &ToneCurve,
    noise: &NoiseAtGain,
    defects: &DefectMap,
    repeat: u32,
    check: bool,
    pattern: PatternMode,
    plan: Option<&LightPlan>,
) -> Result<LightRun> {
    // The daemon's light path picks frame f's variant by its plan; the
    // bench's by `f mod` the kernels' count.
    let submit = |pass: &mut FloorPass<'_, '_>, slot: usize, f: usize| -> Result<_> {
        let f = u32::try_from(f)?;
        Ok(match plan {
            Some(plan) => pass.submit_variant(slot, plan.index(f), f, 0)?,
            None => pass.submit(slot, f)?,
        })
    };
    let first = set.first().context("no kernel")?;
    let geometry = Geometry::new(first.reduce)?;
    let defects = FloorDefects::from_isp(defects)?;
    let any = |bit| set.iter().any(|v| v.has(bit));
    let mut pass = FloorPass::new(
        device,
        set,
        Inputs::Owned { slots: 2 },
        Extras {
            defect_words: defects.buffer(&geometry).0.len(),
        },
    )?;
    if any(stage::DPC) {
        let (words, pixels) = defects.buffer(&geometry);
        pass.write_defects(&words, pixels)?;
    }
    pass.set_sensor_noise(noise);
    // The last burst frame's statistics, read before its slot is reused.
    let mut stats = pass.stats_slot();
    let mut stats_frame = None;
    let noise = luma_noise(first.reduce, (noise.a, noise.b));
    pass.set_frame_colour(frame)?;
    pass.set_tone(tone)?;
    let mut burst_ns = Vec::new();
    let mut last_slot = 0;
    // Each frame runs with the field of the frames before it; the tables
    // are kept for the reference.
    let mut field = LightField::new(pattern)?;
    let mut tables = Vec::with_capacity(frames.len());
    for (f, bytes) in frames.iter().enumerate() {
        let slot = f % 2;
        pass.write_raw(slot, bytes)?;
        pass.set_quad_gain(field.table())?;
        if check {
            tables.push(field.table().cloned());
        }
        let in_flight = submit(&mut pass, slot, f)?;
        let done = pass.complete(in_flight)?;
        burst_ns.push(done.gpu_time_ns.context("the queue has no timestamps")?);
        last_slot = slot;
        if check && pass.read_stats(slot, &mut stats)? {
            stats_frame = Some(f);
        }
        if f + 1 < frames.len() {
            let raw = Raw::new(bytes).context("a short frame")?;
            let raw = if any(stage::DPC) {
                raw.with_defects(&defects)
            } else {
                raw
            };
            field.update(&raw)?;
        }
    }
    let mut output = Vec::new();
    pass.read_output(last_slot, &mut output)?;
    let check = if check {
        let want = light_reference(frames, &tables, &pass, set, &defects, noise)?;
        let m = compare(&geometry, &output, &want);
        let bound = if any(stage::DENOISE) {
            DENOISE_BOUND
        } else {
            0
        };
        Some(Check {
            compared: m.compared,
            differ: m.differ,
            max_diff: m.max_diff,
            bound,
            pass: m.compared > 0 && m.max_diff <= bound,
        })
    } else {
        None
    };
    let stats_check = match stats_frame {
        Some(f) => {
            let index = u32::try_from(f)?;
            let dpc = pass.variant_of(index).has(stage::DPC);
            let want = stats_reference(
                &frames[f],
                &geometry,
                dpc.then_some(&defects),
                Stamp {
                    frame_index: index,
                    timestamp_ns: 0,
                },
            )?;
            Some(StatsCheck::of(index, &stats, &want)?)
        }
        None => None,
    };
    // The timing runs: the last frame in both slots, frames numbered on
    // (S/2 keeps alternating).
    let last = frames.last().context("no frame")?;
    pass.write_raw(0, last)?;
    pass.write_raw(1, last)?;
    let mut repeat_ns = Vec::new();
    let mut clock_mhz = Vec::new();
    for r in 0..repeat as usize {
        let f = frames.len() + r;
        let in_flight = submit(&mut pass, f % 2, f)?;
        let done = pass.complete(in_flight)?;
        repeat_ns.push(done.gpu_time_ns.context("the queue has no timestamps")?);
        if let Some(mhz) = clock.and_then(ActualFrequency::read_mhz) {
            clock_mhz.push(mhz);
        }
    }
    Ok(LightRun {
        geometry,
        output,
        burst_ns,
        repeat_ns,
        clock_mhz,
        check,
        stats_check,
        pattern: field.facts(),
    })
}

/// Where an NV12 buffer's planes are and how its chroma sits.
#[derive(Debug, Clone, Copy)]
pub struct Nv12Layout {
    pub width: u32,
    pub height: u32,
    pub y_offset: usize,
    pub y_stride: usize,
    pub c_offset: usize,
    pub c_stride: usize,
    pub siting: ChromaSiting,
}

impl Nv12Layout {
    fn of(layout: &OutputLayout, siting: ChromaSiting) -> Result<Nv12Layout> {
        let planes = layout.planes();
        ensure!(planes.len() == 2, "not a two-plane layout");
        Ok(Nv12Layout {
            width: layout.width(),
            height: layout.height(),
            y_offset: usize::try_from(planes[0].offset)?,
            y_stride: planes[0].stride as usize,
            c_offset: usize::try_from(planes[1].offset)?,
            c_stride: planes[1].stride as usize,
            siting,
        })
    }
}

const KR: f64 = 0.2126;
const KB: f64 = 0.0722;

/// NV12 (BT.709, limited range) to 8-bit R′G′B′, no transfer function
/// applied. Chroma goes to every pixel bilinearly at its siting, edges
/// clamped: vertically 1/4 and 3/4 of the two nearest chroma rows (both
/// sitings sit between the rows of their pair); horizontally, left siting,
/// the sample on even columns and the mean of its two neighbours on odd
/// ones (so the value is exact in eighths of a code), centre siting 3/4 and
/// 1/4 of the two nearest samples (sixteenths). Then, in double precision,
/// `Y′ = (Y − 16)/219`, `C′ = (C − 128)/224`, `R = Y′ + 2(1 − Kr)·Cr′`,
/// `B = Y′ + 2(1 − Kb)·Cb′`, `G = (Y′ − Kr·R − Kb·B)/Kg`, each
/// `floor(255·v + 0.5)` clamped to 0..=255. With left siting this is the
/// arithmetic of `real/stills/convert.py nv12`, operation for operation.
pub fn nv12_to_rgb(bytes: &[u8], l: &Nv12Layout) -> Result<Vec<u8>> {
    let (w, h) = (l.width as usize, l.height as usize);
    ensure!(
        w >= 2 && h >= 2 && w % 2 == 0 && h % 2 == 0,
        "an odd NV12 size"
    );
    let (wc, hc) = (w / 2, h / 2);
    let need_c = l.c_offset + (hc - 1) * l.c_stride + w;
    let need_y = l.y_offset + (h - 1) * l.y_stride + w;
    ensure!(
        bytes.len() >= need_c.max(need_y),
        "an NV12 buffer of {} bytes",
        bytes.len()
    );
    let kg = 1.0 - KR - KB;
    // convert.py's tables, the chroma code in eighths (left siting).
    let ylut: Vec<f64> = (0..256)
        .map(|y| 255.0 * (f64::from(y) - 16.0) / 219.0 + 0.5)
        .collect();
    let cr_r = |c: f64| 255.0 * 2.0 * (1.0 - KR) * c;
    let cr_g = |c: f64| 255.0 * (-KR * 2.0 * (1.0 - KR) * c) / kg;
    let cb_b = |c: f64| 255.0 * 2.0 * (1.0 - KB) * c;
    let cb_g = |c: f64| 255.0 * (-KB * 2.0 * (1.0 - KB) * c) / kg;
    let (crr, crg, cbg, cbb): (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) = {
        let c = |c8: usize| (c8 as f64 / 8.0 - 128.0) / 224.0;
        (
            (0..2041).map(|i| cr_r(c(i))).collect(),
            (0..2041).map(|i| cr_g(c(i))).collect(),
            (0..2041).map(|i| cb_g(c(i))).collect(),
            (0..2041).map(|i| cb_b(c(i))).collect(),
        )
    };
    let code = |v: f64| -> u8 {
        if v < 0.0 {
            0
        } else if v >= 256.0 {
            255
        } else {
            v as u8
        }
    };
    let mut rgb = vec![0u8; w * h * 3];
    let mut vb = vec![0u32; wc];
    let mut vr = vec![0u32; wc];
    let crow = |i: usize| &bytes[l.c_offset + i * l.c_stride..l.c_offset + i * l.c_stride + w];
    for y in 0..h {
        let i = y / 2;
        let (r0, r1, a0, a1) = if y % 2 == 0 {
            (i.saturating_sub(1), i, 1u32, 3u32)
        } else {
            (i, (i + 1).min(hc - 1), 3, 1)
        };
        let (c0, c1) = (crow(r0), crow(r1));
        for j in 0..wc {
            vb[j] = a0 * u32::from(c0[2 * j]) + a1 * u32::from(c1[2 * j]);
            vr[j] = a0 * u32::from(c0[2 * j + 1]) + a1 * u32::from(c1[2 * j + 1]);
        }
        let yrow = &bytes[l.y_offset + y * l.y_stride..l.y_offset + y * l.y_stride + w];
        let out = &mut rgb[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let yy = ylut[usize::from(yrow[x])];
            let (r, g, b) = match l.siting {
                ChromaSiting::Left => {
                    let jl = x / 2;
                    let jr = if x % 2 == 1 { (jl + 1).min(wc - 1) } else { jl };
                    let b8 = (vb[jl] + vb[jr]) as usize;
                    let r8 = (vr[jl] + vr[jr]) as usize;
                    (yy + crr[r8], yy + crg[r8] + cbg[b8], yy + cbb[b8])
                }
                ChromaSiting::Centre => {
                    let j = x / 2;
                    let k = if x % 2 == 0 {
                        j.saturating_sub(1)
                    } else {
                        (j + 1).min(wc - 1)
                    };
                    let c = |v: &[u32]| (f64::from(3 * v[j] + v[k]) / 16.0 - 128.0) / 224.0;
                    let (cb, cr) = (c(&vb), c(&vr));
                    (yy + cr_r(cr), yy + cr_g(cr) + cb_g(cb), yy + cb_b(cb))
                }
            };
            out[3 * x] = code(r);
            out[3 * x + 1] = code(g);
            out[3 * x + 2] = code(b);
        }
    }
    Ok(rgb)
}

/// The column-pattern measure of `real/stills/metrics.py` (and METRICS.md)
/// on an 8-bit RGB image.
#[derive(Debug, Clone, Serialize)]
pub struct FlatMetrics {
    /// The flat tile: 480x480 at step 120, the lowest luma variance among
    /// those whose mean luma (PIL's `L` of BT.709 weights) is within 30..70 %
    /// of 255.
    pub tile: (u32, u32),
    pub tiles_in_range: u32,
    pub tile_mean: f64,
    pub tile_variance: f64,
    /// On Y = 0.2126 R + 0.7152 G + 0.0722 B of the tile: the high-pass is
    /// Y − box9(Y) on the 472x472 interior.
    pub noise_y: f64,
    pub col_std: f64,
    pub row_std: f64,
    pub hp_col_std: f64,
    pub hp_row_std: f64,
    pub ratio: f64,
    /// The lag 2..16 of the highest autocorrelation of the high-pass column
    /// means (mean removed), its r, and lag 1's r.
    pub period: usize,
    pub period_r: f64,
    pub lag1_r: f64,
    pub row_period: usize,
    pub row_period_r: f64,
    /// Mean of the even image columns minus the odd ones (raw Y).
    pub even_odd: f64,
}

const TILE: usize = 480;
const STEP: usize = 120;
const W709: [f64; 3] = [0.2126, 0.7152, 0.0722];

fn mean(a: &[f64]) -> f64 {
    a.iter().sum::<f64>() / a.len() as f64
}

fn std(a: &[f64]) -> f64 {
    let m = mean(a);
    (a.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / a.len() as f64).sqrt()
}

fn autocorr(a: &[f64], lag: usize) -> f64 {
    let m = mean(a);
    let d: Vec<f64> = a.iter().map(|x| x - m).collect();
    let den: f64 = d.iter().map(|x| x * x).sum();
    if den == 0.0 {
        return 0.0;
    }
    d.iter().zip(&d[lag..]).map(|(x, y)| x * y).sum::<f64>() / den
}

/// `v − box_k(v)` on the interior (rows of `w − k + 1`), from an integral
/// image, as metrics.py computes it.
fn highpass(v: &[f64], w: usize, h: usize, k: usize) -> Vec<Vec<f64>> {
    let r = k / 2;
    let mut ii = vec![vec![0.0f64; w + 1]; h + 1];
    for y in 0..h {
        let mut s = 0.0;
        for x in 0..w {
            s += v[y * w + x];
            ii[y + 1][x + 1] = ii[y][x + 1] + s;
        }
    }
    let n = (k * k) as f64;
    (r..h - r)
        .map(|y| {
            let (a, b) = (&ii[y - r], &ii[y + r + 1]);
            (r..w - r)
                .map(|x| {
                    let (x0, x1) = (x - r, x + r + 1);
                    let boxed = (b[x1] - b[x0] - a[x1] + a[x0]) / n;
                    v[y * w + x] - boxed
                })
                .collect()
        })
        .collect()
}

/// The strongest lag 2..16 (the first on a tie) and its r.
fn strongest(a: &[f64]) -> (usize, f64) {
    let mut best = (2, autocorr(a, 2));
    for lag in 3..=16 {
        let r = autocorr(a, lag);
        if r > best.1 {
            best = (lag, r);
        }
    }
    best
}

/// [`FlatMetrics`] of `rgb` (`w`x`h`); `None` when no tile is in range.
pub fn flat_metrics(rgb: &[u8], w: usize, h: usize) -> Option<FlatMetrics> {
    if w < TILE || h < TILE || rgb.len() != w * h * 3 {
        return None;
    }
    // PIL's L: the weights in single precision, rounded to nearest.
    let lum: Vec<u8> = rgb
        .as_chunks::<3>()
        .0
        .iter()
        .map(|p| {
            let v = 0.2126f32 * f32::from(p[0])
                + 0.7152f32 * f32::from(p[1])
                + 0.0722f32 * f32::from(p[2])
                + 0.5;
            v.clamp(0.0, 255.0) as u8
        })
        .collect();
    let mut best: Option<(f64, f64, usize, usize)> = None;
    let mut count = 0;
    for y in (0..=h - TILE).step_by(STEP) {
        for x in (0..=w - TILE).step_by(STEP) {
            let (mut s, mut s2) = (0u64, 0u64);
            for row in lum[y * w..(y + TILE) * w].chunks_exact(w) {
                for &v in &row[x..x + TILE] {
                    s += u64::from(v);
                    s2 += u64::from(v) * u64::from(v);
                }
            }
            let n = (TILE * TILE) as f64;
            let (s, s2) = (s as f64, s2 as f64);
            let m = s / n;
            let var = (s2 - s * s / n) / n;
            if (0.30 * 255.0..=0.70 * 255.0).contains(&m) {
                count += 1;
                if best.is_none_or(|b| var < b.0) {
                    best = Some((var, m, x, y));
                }
            }
        }
    }
    let (var, m, x0, y0) = best?;
    let yv: Vec<f64> = (y0..y0 + TILE)
        .flat_map(|y| (x0..x0 + TILE).map(move |x| (x, y)))
        .map(|(x, y)| {
            let p = &rgb[(y * w + x) * 3..(y * w + x) * 3 + 3];
            W709[0] * f64::from(p[0]) + W709[1] * f64::from(p[1]) + W709[2] * f64::from(p[2])
        })
        .collect();
    let hp = highpass(&yv, TILE, TILE, 9);
    let flat: Vec<f64> = hp.iter().flatten().copied().collect();
    let cols: Vec<f64> = (0..TILE)
        .map(|x| mean(&(0..TILE).map(|y| yv[y * TILE + x]).collect::<Vec<_>>()))
        .collect();
    let rows: Vec<f64> = (0..TILE)
        .map(|y| mean(&yv[y * TILE..(y + 1) * TILE]))
        .collect();
    let hw = hp[0].len();
    let hcols: Vec<f64> = (0..hw)
        .map(|x| mean(&hp.iter().map(|row| row[x]).collect::<Vec<_>>()))
        .collect();
    let hrows: Vec<f64> = hp.iter().map(|row| mean(row)).collect();
    let even: Vec<f64> = (0..TILE)
        .filter(|x| (x0 + x) % 2 == 0)
        .map(|x| cols[x])
        .collect();
    let odd: Vec<f64> = (0..TILE)
        .filter(|x| (x0 + x) % 2 == 1)
        .map(|x| cols[x])
        .collect();
    let (period, period_r) = strongest(&hcols);
    let (row_period, row_period_r) = strongest(&hrows);
    let (hp_col_std, hp_row_std) = (std(&hcols), std(&hrows));
    Some(FlatMetrics {
        tile: (x0 as u32, y0 as u32),
        tiles_in_range: count,
        tile_mean: m,
        tile_variance: var,
        noise_y: std(&flat),
        col_std: std(&cols),
        row_std: std(&rows),
        hp_col_std,
        hp_row_std,
        ratio: hp_col_std / hp_row_std,
        period,
        period_r,
        lag1_r: autocorr(&hcols, 1),
        row_period,
        row_period_r,
        even_odd: mean(&even) - mean(&odd),
    })
}

/// GPU time percentiles (nearest rank), ms.
#[derive(Debug, Clone, Serialize)]
pub struct GpuTime {
    pub runs: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    /// The GT clock read after each run: mean and max, MHz.
    pub clock_mean_mhz: Option<f64>,
    pub clock_max_mhz: Option<u32>,
}

impl GpuTime {
    fn of(ns: &[f64], clock: &[u32]) -> Option<GpuTime> {
        if ns.is_empty() {
            return None;
        }
        let mut s = ns.to_vec();
        s.sort_by(f64::total_cmp);
        let rank = |p: f64| s[((p * s.len() as f64).ceil() as usize).clamp(1, s.len()) - 1] / 1e6;
        Some(GpuTime {
            runs: s.len(),
            p50_ms: rank(0.50),
            p95_ms: rank(0.95),
            min_ms: s[0] / 1e6,
            max_ms: s[s.len() - 1] / 1e6,
            clock_mean_mhz: (!clock.is_empty())
                .then(|| clock.iter().map(|&c| f64::from(c)).sum::<f64>() / clock.len() as f64),
            clock_max_mhz: clock.iter().copied().max(),
        })
    }
}

/// Where a path reads: output pixel i's footprint starts at sensor pixel
/// `origin + i·step` on each axis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct ReadWindow {
    pub origin: (f64, f64),
    pub step: f64,
    /// How far the samples sit from their footprint's exact centre, in
    /// output pixels (the planner's P9 for the full pipeline; 0 for the
    /// floor's centred reductions; `None` when not known).
    pub centre_error: Option<(f64, f64)>,
}

impl ReadWindow {
    /// The light path's window.
    fn light(geometry: &Geometry) -> ReadWindow {
        // The 4x4 block is centred on the footprint as a whole, not by
        // colour (its R and B sit half a raw pixel to either side of the
        // centre): no error is claimed for it.
        let centred = matches!(
            geometry.reduce,
            Reduce::Bilinear | Reduce::Bin2Centred | Reduce::Mean3
        );
        ReadWindow {
            origin: (f64::from(geometry.origin.0), f64::from(geometry.origin.1)),
            step: f64::from(geometry.reduce.factor()),
            centre_error: centred.then_some((0.0, 0.0)),
        }
    }

    /// A sensor position in continuous output coordinates (output pixel i
    /// spans [i, i + 1)).
    fn to_output(self, (x, y): (f64, f64)) -> (f64, f64) {
        (
            (x - self.origin.0) / self.step,
            (y - self.origin.1) / self.step,
        )
    }
}

/// The output pixels a chart patch's mean leaves out at each edge (the
/// demosaic's, the denoise's and the sharpening's reach).
const PATCH_MARGIN: i64 = 3;

/// One chart patch's mean code over its inner output pixels.
#[derive(Debug, Clone, Serialize)]
pub struct PatchMean {
    pub index: usize,
    pub name: String,
    pub kind: PatchKind,
    pub pixels: u64,
    pub y: f64,
    pub cb: f64,
    pub cr: f64,
}

/// One mark's centroid in output pixels (pixel i spans [i, i + 1)), with
/// where the scene put it through the path's window.
#[derive(Debug, Clone, Serialize)]
pub struct MarkCentroid {
    pub index: usize,
    pub expected: (f64, f64),
    pub centroid: (f64, f64),
}

/// What the scene let the render measure.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Measured {
    Patches(Vec<PatchMean>),
    Marks(Vec<MarkCentroid>),
    /// The ramp's means at [`RAMP_POINTS`].
    Ramp(Vec<LevelMean>),
    /// The flat level's mean.
    Flat(LevelMean),
}

/// The mean Y′, Cb and Cr where the scene's grey is `level` × white.
#[derive(Debug, Clone, Serialize)]
pub struct LevelMean {
    pub level: f64,
    pub pixels: u64,
    pub y: f64,
    pub cb: f64,
    pub cr: f64,
}

/// Output columns each side of a ramp point, and the share of the output
/// height (centred) a point and the flat level are read over.
const RAMP_HALF_WIDTH: usize = 2;
const READ_HEIGHT: f64 = 0.5;

/// The mean Y′, Cb and Cr over output columns `[x0, x1)` and the middle
/// rows.
fn band_mean(nv12: &[u8], l: &Nv12Layout, level: f64, (x0, x1): (usize, usize)) -> LevelMean {
    let h = l.height as usize;
    let rows = (h as f64 * READ_HEIGHT) as usize;
    let (y0, y1) = ((h - rows) / 2, (h + rows) / 2);
    let (pixels, y) = plane_mean(nv12, (l.y_offset, l.y_stride), (x0, y0, x1, y1), 1, 0);
    let c = (x0 / 2, y0 / 2, x1.div_ceil(2), y1 / 2);
    let (_, cb) = plane_mean(nv12, (l.c_offset, l.c_stride), c, 2, 0);
    let (_, cr) = plane_mean(nv12, (l.c_offset, l.c_stride), c, 2, 1);
    LevelMean {
        level,
        pixels,
        y,
        cb,
        cr,
    }
}

/// The ramp at each of [`RAMP_POINTS`]: the output column whose
/// footprint centre sits where the ramp reaches the level (sensor pixel
/// x holds the level at its centre, `(x − active.x + ½)/active.w` of the
/// way), ± [`RAMP_HALF_WIDTH`] columns.
fn ramp_means(
    nv12: &[u8],
    l: &Nv12Layout,
    window: &ReadWindow,
    active: gen::sensor::Rect,
) -> Vec<LevelMean> {
    let w = l.width as usize;
    RAMP_POINTS
        .iter()
        .filter_map(|&level| {
            let t = level / RAMP_TOP;
            let x = f64::from(active.x) + t * f64::from(active.w);
            let (ox, _) = window.to_output((x, 0.0));
            // Output pixel i spans [i, i + 1): the one holding ox.
            let centre = ox.floor() as i64;
            let x0 = centre - RAMP_HALF_WIDTH as i64;
            let x1 = centre + RAMP_HALF_WIDTH as i64 + 1;
            if x0 < 0 || x1 as usize > w {
                return None;
            }
            Some(band_mean(nv12, l, level, (x0 as usize, x1 as usize)))
        })
        .collect()
}

/// The flat level over the middle of the output (the same share across
/// as down).
fn flat_mean(nv12: &[u8], l: &Nv12Layout, level: f64) -> LevelMean {
    let w = l.width as usize;
    let cols = (w as f64 * READ_HEIGHT) as usize;
    band_mean(nv12, l, level, ((w - cols) / 2, (w + cols) / 2))
}

/// The mean of one plane over `[x0, x1) × [y0, y1)`, every `step` bytes
/// from byte `comp` of each pixel.
fn plane_mean(
    bytes: &[u8],
    (offset, stride): (usize, usize),
    (x0, y0, x1, y1): (usize, usize, usize, usize),
    step: usize,
    comp: usize,
) -> (u64, f64) {
    let mut sum = 0u64;
    let mut n = 0u64;
    for y in y0..y1 {
        let row = offset + y * stride;
        for x in x0..x1 {
            if let Some(&v) = bytes.get(row + x * step + comp) {
                sum += u64::from(v);
                n += 1;
            }
        }
    }
    (n, if n == 0 { 0.0 } else { sum as f64 / n as f64 })
}

/// Each patch's mean Y′, Cb and Cr over its inner output pixels, its
/// rectangle mapped through `window`; patches left empty are skipped.
fn patch_means(
    nv12: &[u8],
    l: &Nv12Layout,
    window: &ReadWindow,
    patches: &[ChartPatch],
) -> Vec<PatchMean> {
    let clamp = |v: i64, top: u32| v.clamp(0, i64::from(top)) as usize;
    patches
        .iter()
        .filter_map(|p| {
            let r = p.rect;
            let (ax, ay) = window.to_output((f64::from(r.x), f64::from(r.y)));
            let (bx, by) = window.to_output((f64::from(r.x + r.w), f64::from(r.y + r.h)));
            let x0 = clamp(ax.ceil() as i64 + PATCH_MARGIN, l.width);
            let y0 = clamp(ay.ceil() as i64 + PATCH_MARGIN, l.height);
            let x1 = clamp(bx.floor() as i64 - PATCH_MARGIN, l.width);
            let y1 = clamp(by.floor() as i64 - PATCH_MARGIN, l.height);
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            let (pixels, y) = plane_mean(nv12, (l.y_offset, l.y_stride), (x0, y0, x1, y1), 1, 0);
            let c = (x0.div_ceil(2), y0.div_ceil(2), x1 / 2, y1 / 2);
            let (_, cb) = plane_mean(nv12, (l.c_offset, l.c_stride), c, 2, 0);
            let (_, cr) = plane_mean(nv12, (l.c_offset, l.c_stride), c, 2, 1);
            Some(PatchMean {
                index: p.index,
                name: p.name.clone(),
                kind: p.kind,
                pixels,
                y,
                cb,
                cr,
            })
        })
        .collect()
}

/// The part of a mark's height above its background that a pixel's weight
/// starts from: the noise of the background weighs nothing, so it cannot
/// pull the centroid to the window's centre.
const MARK_FLOOR: f64 = 0.25;

/// Each mark's luma centroid over a window of 3σ (plus one pixel) around
/// where `window` puts the mark: each pixel weighs its Y′ above the
/// background (the mean of the window's border) plus [`MARK_FLOOR`] of the
/// mark's height, 0 below.
fn mark_centroids(
    nv12: &[u8],
    l: &Nv12Layout,
    window: &ReadWindow,
    centres: &[(f64, f64)],
    sigma: f64,
) -> Vec<MarkCentroid> {
    let radius = (3.0 * sigma / window.step).ceil() as i64 + 1;
    let luma = |x: i64, y: i64| -> f64 {
        let at = l.y_offset + y as usize * l.y_stride + x as usize;
        nv12.get(at).map_or(0.0, |&v| f64::from(v))
    };
    centres
        .iter()
        .enumerate()
        .filter_map(|(index, &c)| {
            let expected = window.to_output(c);
            let (cx, cy) = (expected.0.floor() as i64, expected.1.floor() as i64);
            let (x0, y0, x1, y1) = (cx - radius, cy - radius, cx + radius, cy + radius);
            if x0 < 0 || y0 < 0 || x1 >= i64::from(l.width) || y1 >= i64::from(l.height) {
                return None;
            }
            let (mut ring, mut ring_n) = (0.0, 0.0);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    if x == x0 || x == x1 || y == y0 || y == y1 {
                        ring += luma(x, y);
                        ring_n += 1.0;
                    }
                }
            }
            let background = ring / ring_n;
            let mut top = background;
            for y in y0..=y1 {
                for x in x0..=x1 {
                    top = top.max(luma(x, y));
                }
            }
            let floor = background + MARK_FLOOR * (top - background);
            let (mut sw, mut sx, mut sy) = (0.0, 0.0, 0.0);
            for y in y0..=y1 {
                for x in x0..=x1 {
                    let w = (luma(x, y) - floor).max(0.0);
                    sw += w;
                    sx += w * (x as f64 + 0.5);
                    sy += w * (y as f64 + 0.5);
                }
            }
            (sw > 0.0).then(|| MarkCentroid {
                index,
                expected,
                centroid: (sx / sw, sy / sw),
            })
        })
        .collect()
}

/// What `probes` measure on `nv12`.
fn measure(probes: &Probes, nv12: &[u8], l: &Nv12Layout, window: &ReadWindow) -> Option<Measured> {
    match probes {
        Probes::None => None,
        Probes::Patches(p) => Some(Measured::Patches(patch_means(nv12, l, window, p))),
        Probes::Marks { centres, sigma } => Some(Measured::Marks(mark_centroids(
            nv12, l, window, centres, *sigma,
        ))),
        Probes::Ramp { active } => Some(Measured::Ramp(ramp_means(nv12, l, window, *active))),
        Probes::Flat { level } => Some(Measured::Flat(flat_mean(nv12, l, *level))),
    }
}

/// The full pipeline's check of one burst frame.
#[derive(Debug, Clone, Serialize)]
pub struct FullCheck {
    pub frame: usize,
    pub pixels: u64,
    pub far: u64,
    pub max_diff: u32,
    pub pass: bool,
}

/// What `render.json` holds.
#[derive(Debug, Clone, Serialize)]
pub struct RenderReport {
    pub inputs: Vec<InputFacts>,
    pub layout: InputLayout,
    /// The files' line stride in bytes (the padding after the samples is
    /// never read).
    pub stride: usize,
    pub size: RenderSize,
    pub treatment: Treatment,
    /// The light path's kernels, or the full pipeline's plan.
    pub kernels: Vec<String>,
    pub plan: Option<String>,
    /// Options given that the setting ignores (the full pipeline's).
    pub ignored: Vec<String>,
    pub colour: Colour,
    pub colour_source: String,
    /// The look and the lift the render ran with (the colour above is the
    /// frame's, before the brightness gain and the saturation).
    pub tone: ToneFacts,
    /// The settings `--preset` or `--settings` resolved to: every key with
    /// its level, the keys the render took and the ones it could not.
    pub settings: Option<SettingsFacts>,
    /// The light path's luma noise model (after the reduction).
    pub noise: Option<(f32, f32)>,
    /// The sensor's noise model at the frame's gain, as the GPU got it
    /// (the light path: with `--noise`'s `a` and `b`).
    pub sensor_noise: NoiseAtGain,
    /// The static defect map's pixels (both paths read the same map).
    pub defects: usize,
    pub window: ReadWindow,
    /// The chart's patch means or the marks' centroids.
    pub measured: Option<Measured>,
    pub output: (u32, u32),
    pub chroma_siting: String,
    pub output_bytes: usize,
    /// FNV-1a of each burst frame's output samples (the full pipeline's,
    /// as `isp-output` digests them) or of the whole output buffer (light).
    pub output_digests: Vec<String>,
    pub burst_gpu_ms: Vec<f64>,
    pub gpu: Option<GpuTime>,
    pub light_check: Option<Check>,
    pub light_stats_check: Option<StatsCheck>,
    pub full_checks: Vec<FullCheck>,
    pub check_pass: Option<bool>,
    pub flat: Option<FlatMetrics>,
    pub png_bytes: u64,
    /// The quad gain correction the last frame ran with.
    pub pattern: PatternFacts,
    /// The daemon's route (`--daemon-path` only).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route: Option<RouteFacts>,
}

fn create(path: &Path) -> Result<BufWriter<File>> {
    let file = File::options()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| format!("creating {}", path.display()))?;
    Ok(BufWriter::new(file))
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut out = create(path)?;
    out.write_all(bytes)?;
    out.flush()
        .with_context(|| format!("writing {}", path.display()))
}

/// The layout file beside `out.nv12`, camera-sink's keys.
fn layout_text(layout: &OutputLayout, buffer_bytes: usize, siting: ChromaSiting) -> String {
    let colour = StreamConfig::default().colorimetry;
    let mut text = format!(
        "format = Nv12\nwidth = {}\nheight = {}\nbuffer_bytes = {buffer_bytes}\nplanes = {}\n",
        layout.width(),
        layout.height(),
        layout.planes().len()
    );
    for (n, plane) in layout.planes().iter().enumerate() {
        text += &format!(
            "plane{n}_offset = {}\nplane{n}_stride = {}\n",
            plane.offset, plane.stride
        );
    }
    text += &format!(
        "colour_matrix = {}\ncolour_range = {}\ncolour_transfer = {}\nchroma_siting = {}\n",
        format!("{:?}", colour.matrix).to_lowercase(),
        format!("{:?}", colour.range).to_lowercase(),
        format!("{:?}", colour.transfer).to_lowercase(),
        format!("{siting:?}").to_lowercase()
    );
    text
}

/// The full pipeline's output for `size`, read as the light path reads
/// it: the floor's [`Geometry::full_request`] (its window as the crop,
/// the footprint mode below full size).
fn full_output_size(size: RenderSize) -> Result<OutputSize> {
    let geometry = Geometry::new(size.reduce())?;
    Ok(OutputSize::of_request(&geometry.full_request()))
}

/// `--lift auto`: the exposure loop's split of the last frame's
/// statistics (the CPU S1-S4 on the full pipeline's plan of `size`, the
/// frame's colour and defect map); `None` for the other lift options.
fn auto_facts(
    config: &RenderConfig,
    loaded: &Loaded,
    colour: &Colour,
    size: RenderSize,
) -> Result<Option<AutoFacts>> {
    if config.look.lift != LiftChoice::Auto {
        return Ok(None);
    }
    let all = cases()?;
    let name = loaded.layout.case();
    let case = all
        .iter()
        .find(|c| c.name == name)
        .with_context(|| format!("no case {name}"))?;
    let plan = plan_size(&case.layout, full_output_size(size)?)?;
    let frame = loaded.frames.last().context("no frame")?;
    let stats = frame_stats(&StatsInput {
        layout: &case.layout,
        plan: &plan,
        frame,
        map: &loaded.defects,
        params: &colour.frame_params(),
        gain: colour.gain as f32,
    })?;
    Ok(Some(auto_split(&stats)?))
}

/// Runs one render (see the module documentation).
pub fn run_isp_render(config: &RenderConfig) -> Result<RenderReport> {
    render(config, load(config)?)
}

/// [`run_isp_render`] on frames already loaded.
fn render(config: &RenderConfig, loaded: Loaded) -> Result<RenderReport> {
    let size = config.size.context("no size")?;
    let mut colour = loaded.colour;
    if let Some(wb) = config.wb {
        colour.white_balance = wb;
    }
    if let Some(ccm) = config.ccm {
        colour.ccm = ccm;
    }
    if let Some(gain) = config.gain {
        colour.gain = gain;
    }
    // The settings' colour matrices, at the frame's gain as the daemon
    // takes them.
    if let Some(ccm) = config.settings.as_ref().and_then(|s| s.ccm(colour.gain)) {
        colour.ccm = ccm;
    }
    // `--daemon-path`: the route the daemon takes for these frames and
    // these settings, on the raw layout the frames are in; the render's
    // path is its (the full pipeline for the economy profile too).
    let daemon = match &config.daemon {
        Some(_) => {
            let all = cases()?;
            let case = all
                .iter()
                .find(|c| c.name == loaded.layout.case())
                .context("no case for the frames' layout")?;
            // The smoothing follows the frames' gain as the daemon's does:
            // the sidecar's total gain over the digital gain the stack holds.
            let analogue = FrameNoise::ov08x40().analogue_of(colour.gain as f32);
            Some(Daemon::for_render(
                config,
                &case.layout,
                size,
                f64::from(analogue),
            )?)
        }
        None => None,
    };
    let treatment = match &daemon {
        Some(d) if d.route.light.is_none() => Treatment::Full,
        Some(d) => isp_route::tool_treatment(d.settings.treatment),
        None => config.treatment,
    };
    // The noise fit at the frame's gain, as the daemon gives it (at the
    // sensor file's noise point under `--daemon-path`); the light path takes
    // `--noise` in place of its `a` and `b`.
    let model = match &daemon {
        Some(d) => d.route.noise.at_total(colour.gain as f32),
        None => NoiseModel::ov08x40().for_gain(colour.gain as f32),
    };
    let sensor_noise = match (treatment, config.noise) {
        (Treatment::Full, _) | (_, None) => model,
        (_, Some((a, b))) => NoiseAtGain { a, b, ..model },
    };
    // The one tone curve: the lift, gamma and contrast over the stream's
    // transfer ([`ToneCurve::of_look`], the daemon's builder); the full
    // pipeline's tables build it from the same 3A tone, the light path
    // samples it. The brightness gain and the saturation go in the frame.
    let stream = StreamConfig::default();
    let auto = auto_facts(config, &loaded, &colour, size)?;
    let lift = lift_of(&config.look, auto.as_ref())?;
    let look = config.look.look;
    let tone = ToneCurve::of_look(lift, &look, stream.colorimetry.transfer);
    let mut frame = config.look.frame_params(colour.frame_params());
    if let Some(d) = &daemon {
        // The frame controls the daemon's frames carry at this gain (the
        // economy profile's at the detail the gain leaves, or the
        // settings' with the smoothing that follows the gain).
        frame.controls = d.followed.controls;
    }
    let tone_facts = ToneFacts::new(&config.look, lift, auto);
    let instance = VulkanInstance::new()?;
    let device = ComputeDevice::open(&instance, config.render_minor)?;
    let clock = ActualFrequency::open(&config.drm_class_dir, config.render_minor);
    let mut ignored = Vec::new();
    let (report, rgb, w, h);
    if treatment == Treatment::Full {
        if config.detail.is_some() {
            ignored.push("--detail".to_owned());
        }
        if config.temporal.is_some() {
            ignored.push("--temporal".to_owned());
        }
        if config.noise.is_some() {
            ignored.push("--noise (the full pipeline takes the model at --gain)".to_owned());
        }
        let udmabuf = UdmabufDevice::open(&config.udmabuf_device)
            .with_context(|| format!("opening {}", config.udmabuf_device.display()))?;
        let (output_size, tables) = if config.p8_tables {
            (size.output_size(), FullTables::P8)
        } else {
            (
                full_output_size(size)?,
                FullTables::Given {
                    map: &loaded.defects,
                },
            )
        };
        let full = render_full(
            &device,
            &udmabuf,
            clock.as_ref(),
            &FullRender {
                case: loaded.layout.case(),
                size: output_size,
                frames: &loaded.frames,
                params: frame,
                tone: ToneCurve::tone_of_look(lift, &look),
                tables,
                gain: colour.gain as f32,
                repeat: config.repeat,
                check: config.check,
                pattern: daemon.as_ref().map_or(config.pattern, Daemon::pattern),
                daemon: daemon.as_ref().map(|d| DaemonFull {
                    plan: &d.route.shape.plan,
                    config: &d.config,
                    noise: &d.route.noise,
                    thresholds: &d.route.thresholds,
                }),
            },
        )?;
        let siting = stream.colorimetry.siting;
        let nv12 = Nv12Layout::of(&full.layout, siting)?;
        let window = ReadWindow {
            origin: full.sampling_origin,
            step: full.step,
            centre_error: Some(full.centre_error),
        };
        (w, h) = (nv12.width as usize, nv12.height as usize);
        rgb = nv12_to_rgb(&full.output, &nv12)?;
        write_file(&config.out.join("out.nv12"), &full.output)?;
        write_file(
            &config.out.join("out.nv12.txt"),
            layout_text(&full.layout, full.output.len(), siting).as_bytes(),
        )?;
        let full_checks: Vec<FullCheck> = full
            .comparisons
            .iter()
            .enumerate()
            .map(|(frame, c)| FullCheck {
                frame,
                pixels: c.pixels,
                far: c.far,
                max_diff: c.max_diff,
                pass: c.passes(),
            })
            .collect();
        report = RenderReport {
            inputs: loaded.facts.clone(),
            layout: loaded.layout,
            stride: loaded.stride,
            size,
            treatment,
            kernels: Vec::new(),
            plan: Some(full.plan.clone()),
            ignored,
            colour,
            colour_source: loaded.colour_source.clone(),
            tone: tone_facts.clone(),
            settings: config.settings.as_ref().map(|s| s.facts.clone()),
            noise: None,
            sensor_noise,
            defects: if config.p8_tables {
                0
            } else {
                loaded.defects.count() as usize
            },
            measured: measure(&loaded.probes, &full.output, &nv12, &window),
            window,
            output: (nv12.width, nv12.height),
            chroma_siting: format!("{siting:?}").to_lowercase(),
            output_bytes: full.output.len(),
            output_digests: full.digests.clone(),
            burst_gpu_ms: full.burst_ns.iter().map(|ns| ns / 1e6).collect(),
            gpu: GpuTime::of(&full.repeat_ns, &full.clock_mhz),
            light_check: None,
            light_stats_check: None,
            check_pass: config
                .check
                .then(|| !full_checks.is_empty() && full_checks.iter().all(|c| c.pass)),
            full_checks,
            flat: None,
            png_bytes: 0,
            pattern: full.pattern.clone(),
            route: daemon.as_ref().map(|d| d.facts.clone()),
        };
    } else {
        let reduce = size.reduce();
        // Under `--daemon-path` the plan's kernels, and the plan picks each
        // frame's variant.
        let plan = daemon.as_ref().and_then(|d| d.route.light.as_ref());
        let set = match (plan, &config.variants) {
            (Some(plan), _) => plan.variants().to_vec(),
            (None, Some(set)) => set.clone(),
            (None, None) => {
                let detail = config.detail.unwrap_or(match treatment {
                    Treatment::Balanced => Detail::Smooth,
                    _ => Detail::Natural,
                });
                light_set(reduce, detail, config.temporal.unwrap_or(true))
            }
        };
        let packed: Vec<Vec<u8>> = match loaded.layout {
            InputLayout::Packed10 => loaded.frames.clone(),
            InputLayout::U16 => {
                let mut out = Vec::new();
                for (frame, facts) in loaded.frames.iter().zip(&loaded.facts) {
                    let (bytes, over) = repack_u16(frame)?;
                    ensure!(
                        over == 0,
                        "{}: {over} samples above 1023; the light path reads 10 bits",
                        facts.path
                    );
                    out.push(bytes);
                }
                out
            }
        };
        let light = render_light(
            &device,
            clock.as_ref(),
            &packed,
            &set,
            &frame,
            &tone,
            &sensor_noise,
            &loaded.defects,
            config.repeat,
            config.check,
            config.pattern,
            plan,
        )?;
        drop(packed);
        let siting = ChromaSiting::Centre;
        let nv12 = Nv12Layout::of(&light.geometry.output, siting)?;
        let window = ReadWindow::light(&light.geometry);
        (w, h) = (nv12.width as usize, nv12.height as usize);
        rgb = nv12_to_rgb(&light.output, &nv12)?;
        write_file(&config.out.join("out.nv12"), &light.output)?;
        write_file(
            &config.out.join("out.nv12.txt"),
            layout_text(&light.geometry.output, light.output.len(), siting).as_bytes(),
        )?;
        let any_dpc = set.iter().any(|v| v.has(stage::DPC));
        report = RenderReport {
            inputs: loaded.facts.clone(),
            layout: loaded.layout,
            stride: loaded.stride,
            size,
            treatment,
            kernels: set.iter().map(Variant::name).collect(),
            plan: None,
            ignored,
            colour,
            colour_source: loaded.colour_source.clone(),
            tone: tone_facts.clone(),
            settings: config.settings.as_ref().map(|s| s.facts.clone()),
            noise: Some(luma_noise(reduce, (sensor_noise.a, sensor_noise.b))),
            sensor_noise,
            defects: if any_dpc {
                loaded.defects.count() as usize
            } else {
                0
            },
            measured: measure(&loaded.probes, &light.output, &nv12, &window),
            window,
            output: (nv12.width, nv12.height),
            chroma_siting: "centre".into(),
            output_bytes: light.output.len(),
            output_digests: vec![fnv1a64(&light.output)],
            burst_gpu_ms: light.burst_ns.iter().map(|ns| ns / 1e6).collect(),
            gpu: GpuTime::of(&light.repeat_ns, &light.clock_mhz),
            check_pass: light
                .check
                .as_ref()
                .map(|c| c.pass && light.stats_check.as_ref().is_none_or(|s| s.pass)),
            light_check: light.check,
            light_stats_check: light.stats_check,
            full_checks: Vec::new(),
            flat: None,
            png_bytes: 0,
            pattern: light.pattern,
            route: daemon.as_ref().map(|d| d.facts.clone()),
        };
    }
    let mut report = report;
    let png_path = config.out.join("out.png");
    {
        let mut out = create(&png_path)?;
        png::write_rgb(&mut out, w as u32, h as u32, &rgb)
            .with_context(|| format!("writing {}", png_path.display()))?;
        out.flush()?;
    }
    report.png_bytes = std::fs::metadata(&png_path)?.len();
    if config.write_rgb {
        write_file(&config.out.join("out.rgb"), &rgb)?;
    }
    if config.flat_metrics {
        report.flat = flat_metrics(&rgb, w, h);
    }
    Ok(report)
}

fn print_report(r: &RenderReport) {
    let what = if r.treatment == Treatment::Full {
        format!("full pipeline {}", r.plan.as_deref().unwrap_or("-"))
    } else {
        r.kernels.join("+")
    };
    println!(
        "isp-render {what} {}x{} from {} frame(s) ({:?}, {}-byte lines), colour: {}",
        r.output.0,
        r.output.1,
        r.inputs.len(),
        r.layout,
        r.stride,
        r.colour_source
    );
    let t = &r.tone;
    println!(
        "look: brightness {} EV, contrast {}, gamma {}, saturation {}; lift {:?}: gain {:.4} ({:.4} EV) toward {:.4} of white",
        t.brightness_ev, t.contrast, t.gamma, t.saturation, t.lift_option, t.lift_gain, t.lift_ev, t.lift_mid
    );
    if let Some(s) = &r.settings {
        println!(
            "settings: {} (preset {}); matrix {}; taken: {}; not taken: {}",
            s.pick,
            s.preset.as_deref().unwrap_or("none"),
            s.matrix,
            s.applied.join(", "),
            if s.not_applied.is_empty() {
                "none".to_owned()
            } else {
                s.not_applied.join(", ")
            }
        );
    }
    if let Some(a) = &t.auto {
        println!(
            "lift auto: mean {:.2} DN, p99 {:.2} DN, clipped {:.5}, white {} DN; mid ×{:.4}, wanted ×{:.4} (guard {:.4} EV), lift {:.4}",
            a.mean_dn, a.p99_dn, a.clipped, a.white_dn, a.mid, a.wanted, a.guard_ev, a.lift
        );
    }
    let p = &r.pattern;
    println!(
        "pattern: {:?}, {}; {} update(s), gains {}",
        p.mode,
        p.source,
        p.updates,
        p.gain_range
            .map_or("-".to_owned(), |(lo, hi)| format!("{lo:.4}..{hi:.4}"))
    );
    match &r.gpu {
        Some(g) => println!(
            "gpu: p50 {:.3} ms, p95 {:.3} ms (min {:.3}, max {:.3}) over {} runs; GT clock mean {} MHz, max {} MHz; burst {:?} ms",
            g.p50_ms,
            g.p95_ms,
            g.min_ms,
            g.max_ms,
            g.runs,
            g.clock_mean_mhz.map_or("-".to_owned(), |c| format!("{c:.0}")),
            g.clock_max_mhz.map_or("-".to_owned(), |c| c.to_string()),
            r.burst_gpu_ms
        ),
        None => println!("gpu: no timing run; burst {:?} ms", r.burst_gpu_ms),
    }
    if let Some(c) = &r.light_check {
        println!(
            "check: {} against the floor's CPU reference: {} of {} bytes differ, max {} (bound {})",
            if c.pass { "PASS" } else { "FAIL" },
            c.differ,
            c.compared,
            c.max_diff,
            c.bound
        );
    }
    if let Some(c) = &r.light_stats_check {
        println!(
            "check: {} statistics of frame {} against the full pipeline's CPU S1-S4: {} of {} words differ{}",
            if c.pass { "PASS" } else { "FAIL" },
            c.frame,
            c.differing,
            c.words,
            c.first
                .as_ref()
                .map_or(String::new(), |f| format!(", first {f}"))
        );
    }
    for c in &r.full_checks {
        println!(
            "check: {} frame {} against the CPU lane (P1): {} of {} pixels far, max {}",
            if c.pass { "PASS" } else { "FAIL" },
            c.frame,
            c.far,
            c.pixels,
            c.max_diff
        );
    }
    if let Some(route) = &r.route {
        println!("{}", route.line());
        println!("{}", route.processing);
    }
    if r.check_pass.is_none() {
        if r.route.is_some() {
            println!("check: none (--daemon-path has no reference of the daemon's path)");
        } else {
            println!("check: none (--no-check)");
        }
    }
    println!(
        "window: origin ({}, {}), step {}, centre error {}; static map {} pixels",
        r.window.origin.0,
        r.window.origin.1,
        r.window.step,
        r.window
            .centre_error
            .map_or("unknown".to_owned(), |(x, y)| format!("({x}, {y})")),
        r.defects
    );
    match &r.measured {
        Some(Measured::Patches(patches)) => {
            for p in patches {
                println!(
                    "patch {:2} {:<16} {:>6} px: Y {:.3} Cb {:.3} Cr {:.3}",
                    p.index, p.name, p.pixels, p.y, p.cb, p.cr
                );
            }
        }
        Some(Measured::Marks(marks)) => {
            for m in marks {
                println!(
                    "mark {:2}: expected ({:.3}, {:.3}) centroid ({:.3}, {:.3})",
                    m.index, m.expected.0, m.expected.1, m.centroid.0, m.centroid.1
                );
            }
        }
        Some(Measured::Ramp(points)) => {
            for p in points {
                println!(
                    "ramp {:.3} of white {:>6} px: Y {:.3} Cb {:.3} Cr {:.3}",
                    p.level, p.pixels, p.y, p.cb, p.cr
                );
            }
        }
        Some(Measured::Flat(p)) => println!(
            "flat {:.3} of white {:>6} px: Y {:.3} Cb {:.3} Cr {:.3}",
            p.level, p.pixels, p.y, p.cb, p.cr
        ),
        None => {}
    }
    if let Some(f) = &r.flat {
        println!(
            "flat: tile ({}, {}) mean L {:.2} var {:.2} ({} tiles in range); noise Y {:.3}; \
             high-pass column-mean std {:.4} vs row-mean std {:.4}, ratio {:.2}; \
             column period {} (r {:+.3}), lag 1 r {:+.3}; row period {} (r {:+.3}); even-odd {:+.4}",
            f.tile.0,
            f.tile.1,
            f.tile_mean,
            f.tile_variance,
            f.tiles_in_range,
            f.noise_y,
            f.hp_col_std,
            f.hp_row_std,
            f.ratio,
            f.period,
            f.period_r,
            f.lag1_r,
            f.row_period,
            f.row_period_r,
            f.even_odd
        );
    }
}

/// The command: parse, refuse an existing `--out`, render, write the
/// report; `Ok(true)` when the reference check passed (or was skipped).
pub fn command(args: impl Iterator<Item = String>) -> Result<bool> {
    let config = parse(args)?;
    // `--plan-only`: the route and what is known without rendering; no GPU
    // opened, no image read, and `render.json` the only file written.
    let planned = match &config.daemon {
        Some(options) if options.plan_only => Some(isp_route::plan_only(&config)?),
        _ => None,
    };
    std::fs::create_dir(&config.out).with_context(|| {
        format!(
            "creating {} (it must not exist: the tool never overwrites a render)",
            config.out.display()
        )
    })?;
    if let Some(planned) = planned {
        println!(
            "isp-render --plan-only {} {}, {}: {}",
            planned.sensor,
            planned.stream,
            planned.raw,
            planned.route.line()
        );
        println!("{}", planned.route.processing);
        let mut text = serde_json::to_string_pretty(&planned)?;
        text.push('\n');
        write_file(&config.out.join(REPORT_NAME), text.as_bytes())?;
        return Ok(true);
    }
    let report = run_isp_render(&config)?;
    print_report(&report);
    if config.flat_metrics && report.flat.is_none() {
        println!("flat: no 480x480 tile with a mean luma within 30..70 % of 255");
    }
    let mut text = serde_json::to_string_pretty(&report)?;
    text.push('\n');
    write_file(&config.out.join(REPORT_NAME), text.as_bytes())?;
    Ok(report.check_pass.unwrap_or(true))
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyprnux_camera_stack_isp::Ratio;

    #[test]
    fn a_u16_frame_repacks_to_the_floor_s_samples() {
        let mut u16_frame = vec![0u8; InputLayout::U16.frame_bytes()];
        let value = |x: usize, y: usize| ((x * 7 + y * 13) % 1024) as u16;
        for y in 0..LINES {
            for x in 0..SAMPLES {
                let at = y * InputLayout::U16.stride() + 2 * x;
                u16_frame[at..at + 2].copy_from_slice(&value(x, y).to_le_bytes());
            }
        }
        let (packed, over) = repack_u16(&u16_frame).unwrap();
        assert_eq!(over, 0);
        let raw = Raw::new(&packed).unwrap();
        for (x, y) in [(0, 0), (1, 0), (3, 5), (4, 5), (3855, 2175), (1001, 777)] {
            assert_eq!(
                raw.at(x as u32, y as i64),
                i32::from(value(x, y)),
                "({x}, {y})"
            );
        }
        u16_frame[2] = 0xFF;
        u16_frame[3] = 0x07;
        assert_eq!(repack_u16(&u16_frame).unwrap().1, 1);
        assert_eq!(over_1023(&u16_frame), 1);
    }

    #[test]
    fn the_presets_name_built_kernels() {
        for reduce in [
            Reduce::Bilinear,
            Reduce::Bin2Centred,
            Reduce::Block4,
            Reduce::Mean3,
        ] {
            for detail in [Detail::Smooth, Detail::Natural, Detail::Sharp] {
                for temporal in [true, false] {
                    for v in light_set(reduce, detail, temporal) {
                        assert!(
                            hyprnux_camera_stack_floor::pass::kernel(&v).is_ok(),
                            "{}",
                            v.name()
                        );
                    }
                }
            }
        }
        let economy = light_set(Reduce::Bilinear, Detail::Natural, true);
        assert_eq!(
            economy.iter().map(Variant::name).collect::<Vec<_>>(),
            ["floor_bilinear_w8x8_sdt", "floor_bilinear_w8x8_dt"]
        );
    }

    /// Left siting is convert.py's arithmetic: a grey limited-range frame
    /// gives grey codes, and a chroma step lands where convert.py puts it.
    #[test]
    fn nv12_to_rgb_reads_grey_and_sitings() {
        let (w, h) = (4usize, 4usize);
        let mut buf = vec![128u8; w * h + w * h / 2];
        for v in &mut buf[..w * h] {
            *v = 126;
        }
        for siting in [ChromaSiting::Left, ChromaSiting::Centre] {
            let l = Nv12Layout {
                width: w as u32,
                height: h as u32,
                y_offset: 0,
                y_stride: w,
                c_offset: w * h,
                c_stride: w,
                siting,
            };
            let rgb = nv12_to_rgb(&buf, &l).unwrap();
            // (126 − 16)·255/219 = 128.08 → 128.
            assert!(rgb.iter().all(|&v| v == 128), "{siting:?} {rgb:?}");
        }
        // Black and white clamp.
        let mut buf2 = buf.clone();
        buf2[0] = 0;
        buf2[1] = 255;
        let l = Nv12Layout {
            width: w as u32,
            height: h as u32,
            y_offset: 0,
            y_stride: w,
            c_offset: w * h,
            c_stride: w,
            siting: ChromaSiting::Left,
        };
        let rgb = nv12_to_rgb(&buf2, &l).unwrap();
        assert_eq!(&rgb[..6], &[0, 0, 0, 255, 255, 255]);
    }

    #[test]
    fn a_column_pattern_of_period_four_is_found() {
        let (w, h) = (600usize, 520usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let v = 120 + if x % 4 == 0 { 6 } else { 0 } + ((x * 31 + y * 17) % 3) as u8;
                rgb[(y * w + x) * 3..(y * w + x) * 3 + 3].fill(v);
            }
        }
        let f = flat_metrics(&rgb, w, h).unwrap();
        assert_eq!(f.period, 4);
        assert!(f.period_r > 0.9, "{f:?}");
        assert!(f.ratio > 2.0, "{f:?}");
        assert_eq!(f.tiles_in_range, 2);
    }

    #[test]
    fn the_arguments_parse_and_refuse() {
        let args = |s: &str| {
            s.split(' ')
                .map(str::to_owned)
                .collect::<Vec<_>>()
                .into_iter()
        };
        let c = parse(args(
            "--raw a.raw --layout u16:7744 --size full --treatment light --out o --flat-metrics",
        ))
        .unwrap();
        assert!(matches!(
            c.source,
            Source::Files {
                layout: Some(l),
                ..
            } if l.packing() == InputLayout::U16 && l.stride() == 7744
        ));
        assert_eq!(c.size, Some(RenderSize::Full));
        // No --layout: the sidecar gives it at load.
        assert!(matches!(
            parse(args("--raw a.raw --size full --out o"))
                .unwrap()
                .source,
            Source::Files { layout: None, .. }
        ));
        assert!(parse(args(
            "--synthetic 1 --raw a --layout u16:7744 --size full --out o"
        ))
        .is_err());
        assert!(parse(args("--synthetic 1 --layout u16:7744 --size full")).is_err());
        let v = parse(args(
            "--synthetic 2 --variants floor_mean3_w64x1_sd+floor_mean3_w64x1_d --out o",
        ))
        .unwrap();
        assert_eq!(v.size, Some(RenderSize::P720));
        assert!(parse(args(
            "--synthetic 2 --variants floor_mean3_w64x1_sd --size full --out o"
        ))
        .is_err());
        assert!(parse(args("--synthetic 1 --size full --wb 1,2,3 --out o")).is_err());
        assert!(parse(args(
            "--synthetic 1 --size full --ccm 1,0,0,0,1,0,0,0,1 --out o"
        ))
        .is_ok());
        assert_eq!(c.pattern, PatternMode::On);
        for (word, mode) in [
            ("on", PatternMode::On),
            ("off", PatternMode::Off),
            ("neutral", PatternMode::Neutral),
        ] {
            let p = parse(args(&format!(
                "--synthetic 1 --size full --pattern {word} --out o"
            )))
            .unwrap();
            assert_eq!(p.pattern, mode);
        }
        assert!(parse(args("--synthetic 1 --size full --pattern half --out o")).is_err());
    }

    #[test]
    fn the_look_options_parse_and_refuse() {
        let args = |s: &str| {
            s.split(' ')
                .map(str::to_owned)
                .collect::<Vec<_>>()
                .into_iter()
        };
        let c = parse(args(
            "--synthetic 1 --scene chart --size 1080p --out o --contrast 1.2 --gamma 2.6 \
             --saturation 0.5 --brightness 0.5 --lift auto --light 0.5 --patch-level 1",
        ))
        .unwrap();
        assert_eq!(c.look.look.contrast(), 1.2);
        assert_eq!(c.look.look.gamma(), 2.6);
        assert_eq!(c.look.look.saturation(), 0.5);
        assert_eq!(c.look.brightness, 0.5);
        assert_eq!(c.look.lift, LiftChoice::Auto);
        assert_eq!(c.light, Some(0.5));
        assert_eq!(c.patch_level, Some(1.0));
        let d = parse(args("--synthetic 1 --size 1080p --out o")).unwrap();
        assert_eq!(d.look, LookOptions::NEUTRAL);
        assert!(parse(args("--synthetic 1 --size 1080p --out o --contrast 3")).is_err());
        assert!(parse(args("--synthetic 1 --size 1080p --out o --lift up")).is_err());
        assert!(parse(args("--synthetic 1 --size 1080p --out o --light 20")).is_err());
        assert!(parse(args(
            "--synthetic 1 --scene ramp --size 1080p --out o --patch-level 1"
        ))
        .is_err());
        // The daemon's look: the shipped settings, and no other look option.
        let daemon = parse(args("--synthetic 1 --size 1080p --daemon-look --out o")).unwrap();
        assert_eq!(
            daemon.look,
            LookOptions::daemon(&CameraSettings::default()).unwrap()
        );
        let pick = parse(args(
            "--synthetic 1 --size 1080p --lift 1.681793 --shoulder 0,gentle --out o",
        ))
        .unwrap();
        assert_eq!(
            lift_of(&daemon.look, None).ok(),
            lift_of(&pick.look, None).ok()
        );
        assert_eq!(daemon.look.look, pick.look.look);
        for other in LOOK_OPTIONS {
            let value = if other == "--shoulder" {
                "0,gentle"
            } else {
                "1"
            };
            let line = format!("--synthetic 1 --size 1080p --daemon-look {other} {value} --out o");
            assert!(parse(args(&line)).is_err(), "{other}");
        }
    }

    #[test]
    fn a_preset_or_a_settings_file_is_the_whole_look() {
        let data = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");
        let args = |s: &str| {
            s.split(' ')
                .map(str::to_owned)
                .collect::<Vec<_>>()
                .into_iter()
        };
        let line =
            |rest: &str| format!("--synthetic 1 --size 1080p --out o --data-dir {data} {rest}");
        let vivid = parse(args(&line("--preset vivid"))).unwrap();
        let settings = vivid.settings.as_ref().unwrap();
        assert_eq!(settings.facts.preset.as_deref(), Some("vivid"));
        assert_eq!(vivid.look.look.saturation(), 1.3);
        assert!(settings.ccm(1.0).is_some());
        // The shipped file as a settings file is the shipped look.
        let file = parse(args(&line(&format!("--settings {data}/config.toml")))).unwrap();
        assert_eq!(
            file.look,
            LookOptions::daemon(&CameraSettings::default()).unwrap()
        );
        assert!(file.settings.as_ref().unwrap().ccm(1.0).is_none());
        // Each of them excludes the look options, `--daemon-look`, `--ccm`,
        // the other pick, and `--data-dir` alone means nothing.
        for other in LOOK_OPTIONS {
            let value = if other == "--shoulder" {
                "0,gentle"
            } else {
                "1"
            };
            let bad = line(&format!("--preset vivid {other} {value}"));
            assert!(parse(args(&bad)).is_err(), "{other}");
        }
        assert!(parse(args(&line("--preset vivid --daemon-look"))).is_err());
        assert!(parse(args(&line("--preset vivid --ccm 1,0,0,0,1,0,0,0,1"))).is_err());
        assert!(parse(args(&line("--preset vivid --settings x.toml"))).is_err());
        assert!(parse(args(&line("--preset not-a-preset-here"))).is_err());
        assert!(parse(args(&format!(
            "--synthetic 1 --size 1080p --out o --data-dir {data}"
        )))
        .is_err());
    }

    #[test]
    fn a_sidecar_gives_the_colour() {
        let text = "width = 3856\nheight = 2176\nstride = 7744\npacking = unpacked16\n\
                    white_balance = 1.5, 1, 1, 2\ndigital_gain = 1.25\n\
                    ccm = 1.6, -0.4, -0.2, 0, -0.3, 1.5, -0.2, 0, 0, -0.5, 1.5, 0\n\
                    exposure_ns = 33000000\ngain_milli = 15500\n";
        let u16 = FileLayout::new(InputLayout::U16, 7744).unwrap();
        let c = colour_of_sidecar(text, u16).unwrap();
        assert_eq!(c.white_balance, [1.5, 1.0, 1.0, 2.0]);
        assert_eq!(c.digital_gain, 1.25);
        assert_eq!(c.ccm[2], [0.0, -0.5, 1.5, 0.0]);
        // The noise model's gain: 15.5 over the digital 1.25 is the
        // analogue 12.4, times the sensor's digital 2.5.
        assert_eq!(c.gain, 15.5 / 1.25 * f64::from(OV08X40_DIGITAL_GAIN));
        let packed = |s| FileLayout::new(InputLayout::Packed10, s).unwrap();
        assert!(colour_of_sidecar(text, packed(4820)).is_err());
        // The stride agrees but the packing does not.
        assert!(colour_of_sidecar(text, packed(7744)).is_err());
        assert_eq!(FileLayout::of_sidecar(text).unwrap(), u16);
        // The camera's own: RAW10 lines of 4864 bytes.
        let camera = text
            .replace("stride = 7744", "stride = 4864")
            .replace("unpacked16", "csi2raw10");
        assert_eq!(FileLayout::of_sidecar(&camera).unwrap(), packed(4864));
        assert!(colour_of_sidecar(&camera, packed(4864)).is_ok());
        assert!(colour_of_sidecar(&camera, packed(4820)).is_err());
        assert!(FileLayout::of_sidecar(&camera.replace("csi2raw10", "raw12")).is_err());
    }

    #[test]
    fn a_file_layout_parses_and_its_padding_is_never_read() {
        assert_eq!(FileLayout::parse("packed10:4820").unwrap().stride(), 4820);
        assert_eq!(FileLayout::parse("packed10:4864").unwrap().stride(), 4864);
        assert_eq!(FileLayout::parse("packed10:4821").unwrap().stride(), 4821);
        assert_eq!(
            FileLayout::parse("u16:7744").unwrap().packing(),
            InputLayout::U16
        );
        for bad in [
            "packed10:4819",
            "packed10:0",
            "packed10:70000",
            "packed10",
            "packed10:x",
            "u16:7800",
            "raw12:6000",
        ] {
            assert!(FileLayout::parse(bad).is_err(), "{bad}");
        }
        // Two frames of the same samples, one with 44 bytes of non-zero
        // padding a line: cut, they are the same bytes.
        let narrow = FileLayout::parse("packed10:4820").unwrap();
        let wide = FileLayout::parse("packed10:4864").unwrap();
        let samples: Vec<u8> = (0..narrow.frame_bytes())
            .map(|i| (i * 7 % 251) as u8)
            .collect();
        let padded: Vec<u8> = samples
            .chunks_exact(narrow.stride())
            .flat_map(|line| line.iter().copied().chain([0xA5; 44]))
            .collect();
        assert_eq!(padded.len(), wide.frame_bytes());
        assert_eq!(wide.compact(padded).unwrap(), samples);
        assert_eq!(narrow.compact(samples.clone()).unwrap(), samples);
        assert!(wide.compact(samples).is_err());
    }

    #[test]
    fn the_scene_and_the_p8_tables_parse_and_refuse() {
        let args = |s: &str| {
            s.split(' ')
                .map(str::to_owned)
                .collect::<Vec<_>>()
                .into_iter()
        };
        let c = parse(args("--synthetic 2 --scene chart --size 720p --out o")).unwrap();
        assert!(matches!(
            c.source,
            Source::Synthetic {
                frames: 2,
                scene: SceneKind::Chart
            }
        ));
        assert!(!c.p8_tables);
        let p = parse(args("--synthetic 4 --size 1080p --p8-tables --out o")).unwrap();
        assert!(p.p8_tables);
        assert!(parse(args("--synthetic 1 --scene sky --size full --out o")).is_err());
        assert!(parse(args(
            "--raw a --layout u16:7744 --scene marks --size full --out o"
        ))
        .is_err());
        assert!(parse(args(
            "--raw a --layout u16:7744 --p8-tables --size full --out o"
        ))
        .is_err());
    }

    /// The full pipeline's plan reads the light path's window at every
    /// size: the floor's own request, the same origin and step, every
    /// footprint centred.
    #[test]
    fn the_full_pipeline_reads_the_light_window() {
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        for size in [RenderSize::P720, RenderSize::P1080, RenderSize::Full] {
            let geometry = Geometry::new(size.reduce()).unwrap();
            let request = full_output_size(size).unwrap().request();
            assert_eq!(request, geometry.full_request(), "{size:?}");
            let plan = hyprnux_camera_stack_isp::plan(&packed.layout, &request).unwrap();
            let light = ReadWindow::light(&geometry);
            let origin = (
                plan.sampling_origin.0.to_f64(),
                plan.sampling_origin.1.to_f64(),
            );
            eprintln!(
                "{size:?}: full {:?} origin {origin:?} step {} centre error ({}, {}); light {light:?}",
                plan.mode,
                plan.step.to_f64(),
                plan.centre_error.0.to_f64(),
                plan.centre_error.1.to_f64()
            );
            assert_eq!(plan.output, Geometry::new(size.reduce()).unwrap().size());
            assert_eq!(origin, light.origin, "{size:?}");
            assert_eq!(plan.step.to_f64(), light.step, "{size:?}");
            assert_eq!(plan.centre_error, (Ratio::ZERO, Ratio::ZERO), "{size:?}");
        }
    }

    /// A small NV12 frame: Y′ from `luma(x, y)`, Cb and Cr constant.
    fn drawn(
        w: u32,
        h: u32,
        luma: impl Fn(f64, f64) -> f64,
        cb: u8,
        cr: u8,
    ) -> (Vec<u8>, Nv12Layout) {
        let (wu, hu) = (w as usize, h as usize);
        let mut bytes = vec![0u8; wu * hu * 3 / 2];
        for y in 0..hu {
            for x in 0..wu {
                bytes[y * wu + x] = luma(x as f64 + 0.5, y as f64 + 0.5).round() as u8;
            }
        }
        for pair in bytes[wu * hu..].chunks_mut(2) {
            pair.copy_from_slice(&[cb, cr]);
        }
        let l = Nv12Layout {
            width: w,
            height: h,
            y_offset: 0,
            y_stride: wu,
            c_offset: wu * hu,
            c_stride: wu,
            siting: ChromaSiting::Centre,
        };
        (bytes, l)
    }

    #[test]
    fn a_drawn_mark_and_patch_are_measured() {
        // A mark at sensor (52.6, 41.2) read at step 2 from (8, 8): output
        // (22.3, 16.6); σ 4 sensor pixels, 2 output pixels.
        let window = ReadWindow {
            origin: (8.0, 8.0),
            step: 2.0,
            centre_error: None,
        };
        let (cx, cy) = (22.3, 16.6);
        let (bytes, l) = drawn(
            64,
            48,
            |x, y| 30.0 + 180.0 * (-((x - cx).powi(2) + (y - cy).powi(2)) / 8.0).exp(),
            100,
            140,
        );
        let marks = mark_centroids(&bytes, &l, &window, &[(52.6, 41.2)], 4.0);
        assert_eq!(marks.len(), 1);
        let m = &marks[0];
        assert!((m.expected.0 - cx).abs() < 1e-9 && (m.expected.1 - cy).abs() < 1e-9);
        assert!(
            (m.centroid.0 - cx).abs() < 0.05 && (m.centroid.1 - cy).abs() < 0.05,
            "{m:?}"
        );
        // A flat patch: its inner pixels' exact codes.
        let (flat, l) = drawn(64, 48, |_, _| 77.0, 100, 140);
        let patch = ChartPatch {
            index: 3,
            name: "p".into(),
            kind: PatchKind::Gray,
            linear_srgb: [0.2; 3],
            camera_dn: [100.0; 3],
            rect: gen::sensor::Rect::new(20, 20, 60, 40),
        };
        let means = patch_means(&flat, &l, &window, &[patch]);
        assert_eq!(means.len(), 1);
        // Output 6..36 by 6..26, less 3 a side.
        assert_eq!(means[0].pixels, 24 * 14);
        assert_eq!((means[0].y, means[0].cb, means[0].cr), (77.0, 100.0, 140.0));
    }

    /// A report with the facts a render without a GPU has to give, and
    /// `route` as asked.
    fn report_with(route: Option<RouteFacts>) -> RenderReport {
        RenderReport {
            inputs: Vec::new(),
            layout: InputLayout::Packed10,
            stride: InputLayout::Packed10.stride(),
            size: RenderSize::P1080,
            treatment: Treatment::Balanced,
            kernels: Vec::new(),
            plan: None,
            ignored: Vec::new(),
            colour: Colour::unity(),
            colour_source: "test".into(),
            tone: ToneFacts::new(
                &LookOptions::NEUTRAL,
                lift_of(&LookOptions::NEUTRAL, None).unwrap(),
                None,
            ),
            settings: None,
            noise: None,
            sensor_noise: NoiseModel::ov08x40().for_gain(1.0),
            defects: 0,
            window: ReadWindow {
                origin: (0.0, 0.0),
                step: 1.0,
                centre_error: None,
            },
            measured: None,
            output: (1920, 1080),
            chroma_siting: "centre".into(),
            output_bytes: 0,
            output_digests: Vec::new(),
            burst_gpu_ms: Vec::new(),
            gpu: None,
            light_check: None,
            light_stats_check: None,
            full_checks: Vec::new(),
            check_pass: None,
            flat: None,
            png_bytes: 0,
            pattern: PatternFacts {
                mode: PatternMode::Off,
                source: "none".into(),
                tuning: None,
                zones: None,
                updates: 0,
                gain_range: None,
            },
            route,
        }
    }

    /// Without `--daemon-path` the report has no `route` object (the bytes
    /// of a render's `render.json` are what they were); with it, the object
    /// is there.
    #[test]
    fn the_route_object_is_written_only_with_the_daemon_path() {
        let plain = serde_json::to_value(report_with(None)).unwrap();
        assert!(plain.get("route").is_none(), "{plain}");
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let sensor = isp_route::sensor_file(isp_route::RENDERED_SENSOR).unwrap();
        let daemon = Daemon::new(
            &CameraSettings::default(),
            &sensor,
            &packed.layout,
            RenderSize::P1080,
        )
        .unwrap();
        let routed = serde_json::to_value(report_with(Some(daemon.facts))).unwrap();
        assert!(routed["route"]["choice"].is_string(), "{routed}");
        assert!(routed["route"]["notes"].is_array(), "{routed}");
    }

    /// Without `--daemon-path`, the command line parses as it did: the
    /// daemon's options are off and the reference check is on.
    #[test]
    fn a_command_line_without_the_daemon_path_parses_as_before() {
        let args = ["--synthetic", "1", "--size", "720p", "--out", "o"];
        let config = parse(args.iter().map(|a| (*a).to_owned())).unwrap();
        assert!(config.daemon.is_none());
        assert!(config.check);
        assert_eq!(config.pattern, PatternMode::On);
        assert_eq!(config.treatment, Treatment::Balanced);
    }
}

/// The numbers of G5's burst test, on the Y plane of an NV12 buffer in
/// codes (BT.709 limited range: 16 to 235), computed in Rust. They are
/// the ones `metrics.py` and `ea-metrics.py` give (the high-pass is X minus
/// its 9x9 mean on the interior), but on the plane the tool wrote, at its
/// real offset and stride, not on a PNG.
#[cfg(test)]
mod pattern_measures {
    use super::Nv12Layout;

    /// The flat zone of the burst's 1080p frames: x, y and side, as
    /// `ea-metrics.py`'s `ZONES`.
    pub(super) const ZONE_1080P: (usize, usize, usize) = (1675, 536, 240);

    /// The Y plane of `nv12`, row by row at its offset and stride.
    pub(super) fn luma(nv12: &[u8], l: &Nv12Layout) -> Vec<f64> {
        let width = l.width as usize;
        (0..l.height as usize)
            .flat_map(|row| {
                let at = l.y_offset + row * l.y_stride;
                nv12[at..at + width].iter().map(|&v| f64::from(v))
            })
            .collect()
    }

    /// `v` minus its 9x9 mean on the interior (4 samples dropped at each
    /// edge), as rows.
    fn highpass(v: &[f64], width: usize, height: usize) -> Vec<Vec<f64>> {
        const R: usize = 4;
        (R..height - R)
            .map(|y| {
                (R..width - R)
                    .map(|x| {
                        let mut sum = 0.0;
                        for yy in y - R..=y + R {
                            for xx in x - R..=x + R {
                                sum += v[yy * width + xx];
                            }
                        }
                        v[y * width + x] - sum / 81.0
                    })
                    .collect()
            })
            .collect()
    }

    /// The amplitude of the period-2 term of `values`:
    /// `2·|Σ (v − m)·(−1)^i| / n`.
    pub(super) fn period2(values: &[f64]) -> f64 {
        let n = values.len() as f64;
        let m = values.iter().sum::<f64>() / n;
        let signed: f64 = values
            .iter()
            .enumerate()
            .map(|(i, v)| if i % 2 == 0 { v - m } else { m - v })
            .sum();
        2.0 * signed.abs() / n
    }

    /// What G5 measures on the flat zone.
    #[derive(Debug, Clone, Copy)]
    pub(super) struct Zone {
        /// The period-2 amplitude of the high-passed column means.
        pub cols: f64,
        /// The same for the row means.
        pub rows: f64,
        /// The standard deviation of the high-passed Y.
        pub noise: f64,
    }

    /// The zone `(x, y, side)` of the Y plane `y` (`width` samples a row).
    pub(super) fn zone(y: &[f64], width: usize, (x0, y0, side): (usize, usize, usize)) -> Zone {
        let crop: Vec<f64> = (y0..y0 + side)
            .flat_map(|row| y[row * width + x0..row * width + x0 + side].iter().copied())
            .collect();
        let hp = highpass(&crop, side, side);
        let (rows_n, cols_n) = (hp.len() as f64, hp[0].len() as f64);
        let cols: Vec<f64> = (0..hp[0].len())
            .map(|x| hp.iter().map(|row| row[x]).sum::<f64>() / rows_n)
            .collect();
        let rows: Vec<f64> = hp
            .iter()
            .map(|row| row.iter().sum::<f64>() / cols_n)
            .collect();
        let all: Vec<f64> = hp.iter().flatten().copied().collect();
        let m = all.iter().sum::<f64>() / all.len() as f64;
        let var = all.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / all.len() as f64;
        Zone {
            cols: period2(&cols),
            rows: period2(&rows),
            noise: var.sqrt(),
        }
    }

    /// The mean of `(|ΔY horizontal| + |ΔY vertical|) / 2` over the central
    /// half of the image.
    pub(super) fn sharpness(y: &[f64], width: usize, height: usize) -> f64 {
        let (mut sum, mut n) = (0.0, 0u64);
        for row in height / 4..3 * height / 4 {
            for col in width / 4..3 * width / 4 {
                let at = row * width + col;
                sum += ((y[at + 1] - y[at]).abs() + (y[at + width] - y[at]).abs()) / 2.0;
                n += 1;
            }
        }
        sum / n as f64
    }

    mod tests {
        use super::*;
        use hyprnux_camera_stack_isp::ChromaSiting;

        #[test]
        fn period2_reads_an_alternation_and_nothing_else() {
            let alternating: Vec<f64> = (0..64)
                .map(|i| 100.0 + if i % 2 == 0 { 0.25 } else { -0.25 })
                .collect();
            assert!((period2(&alternating) - 0.5).abs() < 1e-12);
            assert!(period2(&[7.0; 64]) < 1e-12);
            // A period of four is no period-2 term.
            let four: Vec<f64> = (0..64).map(|i| [1.0, 1.0, -1.0, -1.0][i % 4]).collect();
            assert!(period2(&four) < 1e-12);
        }

        /// Columns that alternate by 0.5 code peak to peak (±0.25) on a zone
        /// inside a bigger plane: the high-pass keeps 8/9 of it (its 9x9 mean
        /// holds 5 columns of one sign and 4 of the other), so the columns'
        /// amplitude is 8·0.5/9, the rows' is 0 and the noise is 4·0.5/9.
        #[test]
        fn the_zone_measures_columns_rows_and_noise() {
            let (width, height) = (400usize, 300usize);
            let y: Vec<f64> = (0..width * height)
                .map(|at| 120.0 + if (at % width) % 2 == 0 { 0.25 } else { -0.25 })
                .collect();
            let z = zone(&y, width, (50, 20, 240));
            assert!((z.cols - 8.0 * 0.5 / 9.0).abs() < 1e-9, "{z:?}");
            assert!(z.rows < 1e-9, "{z:?}");
            assert!((z.noise - 4.0 * 0.5 / 9.0).abs() < 1e-9, "{z:?}");
        }

        #[test]
        fn the_sharpness_is_the_mean_gradient_of_the_central_half() {
            let (width, height) = (64usize, 32usize);
            // Y rises by 2 a column and 3 a row: (2 + 3) / 2 everywhere.
            let y: Vec<f64> = (0..width * height)
                .map(|at| 2.0 * (at % width) as f64 + 3.0 * (at / width) as f64)
                .collect();
            assert!((sharpness(&y, width, height) - 2.5).abs() < 1e-12);
        }

        /// The luma is read at the layout's offset and stride, the padding
        /// never.
        #[test]
        fn the_luma_follows_the_offset_and_the_stride() {
            let l = Nv12Layout {
                width: 3,
                height: 2,
                y_offset: 4,
                y_stride: 5,
                c_offset: 14,
                c_stride: 5,
                siting: ChromaSiting::Centre,
            };
            let mut nv12 = vec![255u8; 20];
            nv12[4..7].copy_from_slice(&[1, 2, 3]);
            nv12[9..12].copy_from_slice(&[4, 5, 6]);
            assert_eq!(luma(&nv12, &l), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        }
    }
}

/// GPU gates (`--ignored`, under the GPU lock, Intel only): the tool's
/// light path from a 16-bit file equals the floor bench's pass on the
/// imported ring and the CPU reference; its full pipeline equals P8's
/// frames, with and without the CPU lane beside.
#[cfg(test)]
mod gpu {
    use super::*;
    use crate::isp_look::{sensor_white, to_frame_stats};
    use crate::isp_output::p8_frames;
    use crate::isp_sensor::Ring;
    use crate::s1::InputLane;
    use hyprnux_camera_stack_aaa::meter::Metering;
    use hyprnux_camera_stack_aaa::Awb;
    use hyprnux_camera_stack_floor::abi::stage;
    use hyprnux_camera_stack_floor::setup::{BENCH_CCM, RAW_STRIDE};
    use hyprnux_camera_stack_isp::RING_SLOTS;
    use hyprnux_camera_stack_sensor::settings::WhiteBalance;
    use hyprnux_camera_stack_sensor::stats::FrameStats;

    /// A new directory under `ISP_RENDER_TEST_DIR` (an existing directory
    /// the runner names: these tests write full-size frames).
    fn dir(name: &str) -> PathBuf {
        let base = PathBuf::from(
            std::env::var_os("ISP_RENDER_TEST_DIR")
                .expect("ISP_RENDER_TEST_DIR names the tests' output directory"),
        );
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let d = base.join(format!("isp-render-{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir(&d).unwrap();
        d
    }

    fn config(
        source: Source,
        size: RenderSize,
        treatment: Treatment,
        out: PathBuf,
    ) -> RenderConfig {
        RenderConfig {
            source,
            size: Some(size),
            treatment,
            repeat: 3,
            out,
            // These tests compare with outputs made before the quad gain stage.
            pattern: PatternMode::Off,
            ..RenderConfig::defaults()
        }
    }

    /// The floor bench's way: the texture frames in the imported ring,
    /// bench colour, the generator's defects, the bench noise; frame f in
    /// slot f mod 3; the last frame's output.
    fn bench_output(set: &[Variant], frames: &[Vec<u8>]) -> Vec<u8> {
        let udmabuf =
            UdmabufDevice::open(Path::new(hyprnux_camera_stack_uapi::UDMABUF_DEVICE)).unwrap();
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let (mut ring, mappings) = Ring::new(
            &udmabuf,
            InputLane::HostPointer,
            packed.layout.frame_bytes(),
        )
        .unwrap();
        let instance = VulkanInstance::new().unwrap();
        let device = ComputeDevice::open(&instance, crate::DEFAULT_RENDER_MINOR).unwrap();
        let imports = ring.import(&device, &mappings).unwrap();
        let generator = texture().unwrap();
        let defects = FloorDefects::new(
            &generator
                .defects()
                .unwrap()
                .positions()
                .into_iter()
                .collect::<Vec<_>>(),
        );
        let geometry = Geometry::new(set[0].reduce).unwrap();
        let mut pass = FloorPass::new(
            &device,
            set,
            Inputs::Imported(&imports),
            Extras {
                defect_words: defects.buffer(&geometry).0.len(),
            },
        )
        .unwrap();
        if set.iter().any(|v| v.has(stage::DPC)) {
            let (words, pixels) = defects.buffer(&geometry);
            pass.write_defects(&words, pixels).unwrap();
        }
        let n = NoiseModel::ov08x40();
        let n = n.at(SENSOR_GAIN);
        pass.set_noise(luma_noise(geometry.reduce, (n.a, n.b)));
        let mut out = Vec::new();
        for (f, bytes) in frames.iter().enumerate() {
            let slot = f % RING_SLOTS;
            ring.write(slot, bytes).unwrap();
            let in_flight = pass.submit(slot, f as u32).unwrap();
            pass.complete(in_flight).unwrap();
            pass.read_output(slot, &mut out).unwrap();
        }
        out
    }

    /// The texture frames 0..n written as one 16-bit file each.
    fn u16_files(n: u64, dir: &Path) -> (Vec<PathBuf>, Vec<Vec<u8>>) {
        let all = cases().unwrap();
        let unpacked = all
            .iter()
            .find(|c| c.name == "raw10-unpacked-7744")
            .unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let generator = texture().unwrap();
        let mut paths = Vec::new();
        let mut packed_frames = Vec::new();
        for i in 0..n {
            let samples = generator.frame(i).unwrap().samples;
            let path = dir.join(format!("texture-{i}.raw"));
            write_file(&path, &pack_frame(unpacked, &samples).unwrap()).unwrap();
            paths.push(path);
            packed_frames.push(pack_frame(packed, &samples).unwrap());
        }
        (paths, packed_frames)
    }

    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_light_path_from_a_file_equals_the_floor_bench() {
        let d = dir("light");
        let (paths, packed) = u16_files(3, &d);
        let ccm = BENCH_CCM
            .iter()
            .flat_map(|r| r.iter().map(f64::to_string))
            .collect::<Vec<_>>()
            .join(",");
        let wb = BENCH_WHITE_BALANCE.map(|v| v.to_string()).join(",");
        let mut failures = Vec::new();
        for (size, detail) in [
            (RenderSize::Full, Detail::Natural),
            (RenderSize::P1080, Detail::Sharp),
            (RenderSize::P720, Detail::Natural),
            (RenderSize::P720, Detail::Smooth),
        ] {
            let set = light_set(size.reduce(), detail, true);
            let out = d.join(format!("{size:?}-{detail:?}"));
            std::fs::create_dir(&out).unwrap();
            let mut args = vec![
                "--layout".to_owned(),
                "u16:7744".to_owned(),
                "--variants".to_owned(),
                set.iter().map(Variant::name).collect::<Vec<_>>().join("+"),
                "--wb".to_owned(),
                wb.clone(),
                "--ccm".to_owned(),
                ccm.clone(),
                "--gain".to_owned(),
                SENSOR_GAIN.to_string(),
                "--repeat".to_owned(),
                "2".to_owned(),
                "--out".to_owned(),
                out.display().to_string(),
            ];
            for p in &paths {
                args.push("--raw".to_owned());
                args.push(p.display().to_string());
            }
            let mut c = parse(args.into_iter()).unwrap();
            // The bench applies no quad gain.
            c.pattern = PatternMode::Off;
            // The file has no defect map; the bench's comes from the
            // generator: the same map here.
            let report = {
                let defects = generator_map(&texture().unwrap()).unwrap();
                c.check = true;
                run_with_defects(&c, defects)
            };
            let got = std::fs::read(out.join("out.nv12")).unwrap();
            let want = bench_output(&set, &packed);
            let equal = got == want;
            eprintln!(
                "light {size:?} {detail:?} {}: tool vs bench {} ({} bytes), check {:?}",
                set.iter().map(Variant::name).collect::<Vec<_>>().join("+"),
                if equal { "identical" } else { "DIFFER" },
                got.len(),
                report.light_check
            );
            if !equal || report.check_pass != Some(true) {
                failures.push(format!("{size:?} {detail:?}"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    /// [`run_isp_render`] with the light path's defect map replaced.
    fn run_with_defects(config: &RenderConfig, defects: DefectMap) -> RenderReport {
        let mut loaded = load(config).unwrap();
        loaded.defects = defects;
        render(config, loaded).unwrap()
    }

    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_full_path_equals_p8_s_frames() {
        let udmabuf =
            UdmabufDevice::open(Path::new(hyprnux_camera_stack_uapi::UDMABUF_DEVICE)).unwrap();
        let instance = VulkanInstance::new().unwrap();
        let device = ComputeDevice::open(&instance, crate::DEFAULT_RENDER_MINOR).unwrap();
        let p8: Vec<(String, Vec<u8>)> = p8_frames(&device, &udmabuf)
            .unwrap()
            .into_iter()
            .filter(|(name, _)| name.starts_with("1920x1080"))
            .collect();
        drop(device);
        drop(instance);
        assert_eq!(p8.len(), 4);
        let mut failures = Vec::new();
        for check in [false, true] {
            let out = dir(if check { "full-check" } else { "full" });
            let mut c = config(
                Source::Synthetic {
                    frames: 4,
                    scene: SceneKind::Texture,
                },
                RenderSize::P1080,
                Treatment::Full,
                out.join("r"),
            );
            c.check = check;
            c.p8_tables = true;
            std::fs::create_dir(&c.out).unwrap();
            let report = run_isp_render(&c).unwrap();
            let got = std::fs::read(c.out.join("out.nv12")).unwrap();
            let equal = got == p8[3].1;
            let digests_equal = report.output_digests.len() == 4;
            eprintln!(
                "full 1080p check={check}: last output vs P8's {} {}, {} bytes; digests {:?}; checks {:?}",
                p8[3].0,
                if equal { "identical" } else { "DIFFER" },
                got.len(),
                report.output_digests,
                report.full_checks
            );
            if !equal || !digests_equal || (check && report.check_pass != Some(true)) {
                failures.push(format!("check={check}"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    /// One synthetic render of `scene` at `size` on `treatment` (two
    /// frames, no timing run, no reference check): its report.
    fn cross_render(
        scene: SceneKind,
        size: RenderSize,
        treatment: Treatment,
        noiseless: bool,
        base: &Path,
    ) -> RenderReport {
        let name = format!(
            "{scene:?}-{size:?}-{treatment:?}-{}",
            if noiseless { "clean" } else { "noisy" }
        );
        let mut c = config(
            Source::Synthetic { frames: 2, scene },
            size,
            treatment,
            base.join(name),
        );
        c.repeat = 0;
        c.check = false;
        c.noiseless = noiseless;
        std::fs::create_dir(&c.out).unwrap();
        run_isp_render(&c).unwrap()
    }

    /// The largest |ΔY′|, |ΔCb|, |ΔCr| between the paths' chart patches,
    /// the saturated one left out (the full pipeline blends clipped
    /// highlights, the light path clips).
    fn chart_diff(size: RenderSize, noiseless: bool, base: &Path) -> [f64; 3] {
        let light = cross_render(SceneKind::Chart, size, Treatment::Light, noiseless, base);
        let full = cross_render(SceneKind::Chart, size, Treatment::Full, noiseless, base);
        let (Some(Measured::Patches(a)), Some(Measured::Patches(b))) =
            (&light.measured, &full.measured)
        else {
            panic!("{size:?}: no patch means");
        };
        assert_eq!(a.len(), 37, "{size:?}");
        assert_eq!(a.len(), b.len(), "{size:?}");
        let mut worst = [0.0f64; 3];
        for (p, q) in a.iter().zip(b) {
            assert_eq!(p.index, q.index);
            let diff = [p.y - q.y, p.cb - q.cb, p.cr - q.cr];
            eprintln!(
                "chart {size:?} noiseless={noiseless} patch {:2} {:<16}: light Y {:.3} Cb {:.3} Cr {:.3} | full Y {:.3} Cb {:.3} Cr {:.3} | diff {:+.3} {:+.3} {:+.3}",
                p.index, p.name, p.y, p.cb, p.cr, q.y, q.cb, q.cr, diff[0], diff[1], diff[2]
            );
            if p.kind != PatchKind::Saturated {
                for (w, v) in worst.iter_mut().zip(diff) {
                    *w = w.max(v.abs());
                }
            }
        }
        eprintln!(
            "chart {size:?} noiseless={noiseless}: 36 patches (saturated left out), max |dY| {:.3} |dCb| {:.3} |dCr| {:.3}",
            worst[0], worst[1], worst[2]
        );
        worst
    }

    /// The paths' mark centroids on clean frames: the largest distance
    /// per axis, the mean of full − light per axis, and the marks that
    /// round to another output pixel.
    fn marks_diff(size: RenderSize, base: &Path) -> ((f64, f64), (f64, f64), usize) {
        let light = cross_render(SceneKind::Marks, size, Treatment::Light, true, base);
        let full = cross_render(SceneKind::Marks, size, Treatment::Full, true, base);
        eprintln!(
            "{size:?} windows: light {:?}, full {:?}",
            light.window, full.window
        );
        let (Some(Measured::Marks(a)), Some(Measured::Marks(b))) =
            (&light.measured, &full.measured)
        else {
            panic!("{size:?}: no mark centroids");
        };
        assert_eq!(a.len(), 63, "{size:?}");
        assert_eq!(a.len(), b.len(), "{size:?}");
        let (mut far, mut sum, mut other_pixel) = ((0.0f64, 0.0f64), (0.0, 0.0), 0);
        let mut off = [(0.0f64, 0.0f64); 2];
        for (p, q) in a.iter().zip(b) {
            assert_eq!(p.index, q.index);
            let (dx, dy) = (q.centroid.0 - p.centroid.0, q.centroid.1 - p.centroid.1);
            far = (far.0.max(dx.abs()), far.1.max(dy.abs()));
            sum = (sum.0 + dx, sum.1 + dy);
            let pixel = |c: (f64, f64)| (c.0.floor(), c.1.floor());
            if pixel(p.centroid) != pixel(q.centroid) {
                other_pixel += 1;
            }
            for (o, r) in off.iter_mut().zip([p, q]) {
                o.0 = o.0.max((r.centroid.0 - r.expected.0).abs());
                o.1 = o.1.max((r.centroid.1 - r.expected.1).abs());
            }
            eprintln!(
                "marks {size:?} mark {:2}: expected ({:.3}, {:.3}); centroid light ({:.3}, {:.3}) full ({:.3}, {:.3}); full - light ({dx:+.3}, {dy:+.3})",
                p.index, p.expected.0, p.expected.1, p.centroid.0, p.centroid.1, q.centroid.0, q.centroid.1
            );
        }
        let n = a.len() as f64;
        let mean = (sum.0 / n, sum.1 / n);
        eprintln!(
            "marks {size:?}: {} marks, max |full - light| ({:.3}, {:.3}) px, mean full - light ({:+.3}, {:+.3}) px, {other_pixel} round to another pixel; max |centroid - expected| light ({:.3}, {:.3}) full ({:.3}, {:.3})",
            a.len(), far.0, far.1, mean.0, mean.1, off[0].0, off[0].1, off[1].0, off[1].1
        );
        (far, mean, other_pixel)
    }

    /// The largest centroid distance allowed between the paths' marks, in
    /// output pixels, where both sample their footprint's centre.
    const MARK_BOUND: f64 = 0.25;

    /// On the clean chart, every patch but the saturated one
    /// has the same mean Y′, Cb and Cr on both paths within 1 code (the
    /// noisy chart's numbers are printed: the paths filter noise
    /// differently before the tone curve). On the clean marks, every
    /// centroid sits within [`MARK_BOUND`] of the other path's at every
    /// size (the full pipeline reads the floor's footprints,
    /// `Geometry::full_request`).
    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_paths_agree_on_the_chart_and_the_marks() {
        let d = dir("cross");
        let mut failures = Vec::new();
        for size in [RenderSize::P720, RenderSize::P1080, RenderSize::Full] {
            let clean = chart_diff(size, true, &d);
            if clean.iter().any(|&w| w > 1.0) {
                failures.push(format!("clean chart {size:?} {clean:?}"));
            }
            chart_diff(size, false, &d);
            let (far, mean, _) = marks_diff(size, &d);
            if far.0 > MARK_BOUND || far.1 > MARK_BOUND {
                failures.push(format!("marks {size:?} far {far:?} mean {mean:?}"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    /// The camera's stride: two texture frames as RAW10 files at 4820
    /// bytes a line and at 4864 with non-zero padding, each with its
    /// sidecar. The 4864 files, with `--layout packed10:4864` and with no
    /// `--layout` (the sidecar's), render byte for byte as the 4820 ones
    /// on every treatment.
    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn a_padded_stride_renders_as_the_packed_one() {
        let d = dir("stride");
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let generator = texture().unwrap();
        let sidecar = |stride: usize| {
            format!(
                "width = 3856\nheight = 2176\nstride = {stride}\npacking = csi2raw10\n\
                 white_balance = 1.6, 1, 1, 1.7\ndigital_gain = 1.25\n\
                 ccm = 1.6, -0.4, -0.2, 0, -0.3, 1.5, -0.2, 0, 0, -0.5, 1.5, 0\n\
                 gain_milli = 4000\n"
            )
        };
        let (mut narrow, mut wide) = (Vec::new(), Vec::new());
        for i in 0..2u64 {
            let frame = pack_frame(packed, &generator.frame(i).unwrap().samples).unwrap();
            let padded: Vec<u8> = frame
                .chunks_exact(InputLayout::Packed10.stride())
                .enumerate()
                .flat_map(|(y, line)| {
                    line.iter()
                        .copied()
                        .chain((0..44).map(move |x| 0x80 | ((x + y) % 127) as u8))
                })
                .collect();
            for (stride, bytes, list) in [(4820, frame, &mut narrow), (4864, padded, &mut wide)] {
                let path = d.join(format!("frame-{stride}-{i}.raw"));
                write_file(&path, &bytes).unwrap();
                write_file(&sidecar_path(&path), sidecar(stride).as_bytes()).unwrap();
                list.push(path);
            }
        }
        let render = |name: &str, paths: &[PathBuf], layout: Option<&str>, t: Treatment| {
            let mut c = config(
                Source::Files {
                    paths: paths.to_vec(),
                    layout: layout.map(|l| FileLayout::parse(l).unwrap()),
                },
                RenderSize::P1080,
                t,
                d.join(format!("{name}-{t:?}")),
            );
            c.repeat = 0;
            c.check = false;
            std::fs::create_dir(&c.out).unwrap();
            let report = run_isp_render(&c).unwrap();
            (std::fs::read(c.out.join("out.nv12")).unwrap(), report)
        };
        let mut failures = Vec::new();
        for t in [Treatment::Light, Treatment::Balanced, Treatment::Full] {
            let (want, r0) = render("4820", &narrow, Some("packed10:4820"), t);
            let (given, r1) = render("4864", &wide, Some("packed10:4864"), t);
            let (found, r2) = render("4864-sidecar", &wide, None, t);
            eprintln!(
                "{t:?}: 4820 {} bytes (stride {}), 4864 given {} (stride {}, {}), \
                 4864 from the sidecar {} (stride {}, {})",
                want.len(),
                r0.stride,
                given.len(),
                r1.stride,
                if given == want { "identical" } else { "DIFFER" },
                found.len(),
                r2.stride,
                if found == want { "identical" } else { "DIFFER" },
            );
            if given != want || found != want || r1.stride != 4864 || r2.stride != 4864 {
                failures.push(format!("{t:?}"));
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    /// The largest relative gap the 3A outputs may show between the light
    /// path's statistics and the full pipeline's on one frame. The two
    /// slots differ only where the full pipeline's dynamic defect
    /// correction replaces a sample the static map does not list: a few
    /// quads in two million, far below a thousandth of any sum.
    const LOOPS_GAP: f64 = 1e-3;

    /// What the AE and AWB loops make of one slot.
    #[derive(Debug)]
    struct LoopsOutput {
        mean: f64,
        p99: f64,
        clipped: f64,
        lift: f64,
        awb: [f64; 3],
    }

    fn loops_output(stats: &FrameStats) -> LoopsOutput {
        let reading = Metering::new(None).read(stats).unwrap();
        let facts = auto_split(stats).unwrap();
        let mut awb = Awb::new(sensor_white().unwrap());
        awb.update(stats, None, WhiteBalance::Auto, 0.0);
        LoopsOutput {
            mean: reading.mean,
            p99: reading.p99,
            clipped: reading.clipped,
            lift: facts.lift,
            awb: awb.gains(None).gains,
        }
    }

    fn gap(a: f64, b: f64) -> f64 {
        (a - b).abs() / a.abs().max(b.abs()).max(f64::MIN_POSITIVE)
    }

    /// The light path's statistics, read from the GPU, equal the CPU
    /// reference word for word at the three sizes, on the texture and on
    /// the chart (its saturated patch clips); the AE and AWB loops read
    /// them as they read the full pipeline's on the same frame.
    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_light_statistics_drive_the_loops_as_the_full_ones() {
        let instance = VulkanInstance::new().unwrap();
        let device = ComputeDevice::open(&instance, crate::DEFAULT_RENDER_MINOR).unwrap();
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let base = dir("loops");
        let mut failures = Vec::new();
        let sizes = [RenderSize::Full, RenderSize::P1080, RenderSize::P720];
        for (scene, size) in [SceneKind::Texture, SceneKind::Chart]
            .into_iter()
            .flat_map(|s| sizes.map(|z| (s, z)))
        {
            let c = config(
                Source::Synthetic { frames: 2, scene },
                size,
                Treatment::Light,
                base.join(format!("{scene:?}-{size:?}")),
            );
            let loaded = load(&c).unwrap();
            assert_eq!(loaded.layout, InputLayout::Packed10);
            let set = light_set(size.reduce(), Detail::Natural, true);
            let geometry = Geometry::new(size.reduce()).unwrap();
            let defects = FloorDefects::from_isp(&loaded.defects).unwrap();
            let mut pass = FloorPass::new(
                &device,
                &set,
                Inputs::Owned { slots: 2 },
                Extras {
                    defect_words: defects.buffer(&geometry).0.len(),
                },
            )
            .unwrap();
            let (words, pixels) = defects.buffer(&geometry);
            pass.write_defects(&words, pixels).unwrap();
            let mut got = pass.stats_slot();
            for (f, bytes) in loaded.frames.iter().enumerate() {
                let index = u32::try_from(f).unwrap();
                let stamp = Stamp {
                    frame_index: index,
                    timestamp_ns: 1_000_000 * u64::from(index),
                };
                pass.write_raw(0, bytes).unwrap();
                let in_flight = pass.submit_at(0, index, stamp.timestamp_ns).unwrap();
                pass.complete(in_flight).unwrap();
                if !pass.read_stats(0, &mut got).unwrap() {
                    continue;
                }
                let dpc = pass.variant_of(index).has(stage::DPC);
                let want =
                    stats_reference(bytes, &geometry, dpc.then_some(&defects), stamp).unwrap();
                let equal = got.words() == want.words();
                let light = loops_output(&to_frame_stats(&got).unwrap());
                let plan = plan_size(&packed.layout, full_output_size(size).unwrap()).unwrap();
                let full = frame_stats(&StatsInput {
                    layout: &packed.layout,
                    plan: &plan,
                    frame: bytes,
                    map: &loaded.defects,
                    params: &loaded.colour.frame_params(),
                    gain: loaded.colour.gain as f32,
                })
                .unwrap();
                let full = loops_output(&full);
                let worst = [
                    gap(light.mean, full.mean),
                    gap(light.p99, full.p99),
                    (light.clipped - full.clipped).abs(),
                    gap(light.lift, full.lift),
                    gap(light.awb[0], full.awb[0]),
                    gap(light.awb[2], full.awb[2]),
                ]
                .into_iter()
                .fold(0.0, f64::max);
                eprintln!(
                    "{scene:?} {size:?} frame {f}: light slot vs CPU reference {} ({} words, {:?}); \
                     loops light {light:?}, full {full:?}, largest gap {worst:.3e}",
                    if equal { "identical" } else { "DIFFER" },
                    got.words().len(),
                    floor_stats::compare(&got, &want).unwrap()
                );
                if !equal || worst > LOOPS_GAP {
                    failures.push(format!("{scene:?} {size:?} frame {f}"));
                }
            }
        }
        assert!(failures.is_empty(), "{failures:?}");
    }

    /// The package's data folder (the shipped `config.toml` and the sensor
    /// files).
    const DATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data");

    /// The frames of the owner's burst, a read-only folder (`NN.raw` and
    /// `NN.raw.txt`, `NN` from 90 to 97).
    const BURST: std::ops::RangeInclusive<u32> = 90..=97;

    /// The size of one of the burst's frames: 4864-byte lines, 2176 lines.
    const BURST_FRAME_BYTES: u64 = 10_584_064;

    /// The output layer the tool writes `out.nv12` in at 1080p: the light
    /// path's (the floor's geometry) or the full pipeline's (the route's
    /// tables, the layer `render_full` runs).
    fn burst_layer(light: bool) -> OutputLayout {
        if light {
            return Geometry::new(RenderSize::P1080.reduce())
                .unwrap()
                .output
                .clone();
        }
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let sensor = isp_route::sensor_file(isp_route::RENDERED_SENSOR).unwrap();
        let daemon = Daemon::new(
            &CameraSettings::default(),
            &sensor,
            &packed.layout,
            RenderSize::P1080,
        )
        .unwrap();
        daemon.route.shape.tables.output.clone()
    }

    /// `isp-render --daemon-path` on the burst under `treatment`: its
    /// `render.json` and `out.nv12`.
    fn burst_render(d: &Path, burst: &Path, treatment: &str) -> (serde_json::Value, Vec<u8>) {
        let settings = d.join(format!("{treatment}.toml"));
        std::fs::write(&settings, format!("treatment = \"{treatment}\"\n")).unwrap();
        let out = d.join(format!("out-{treatment}"));
        let mut args: Vec<String> = Vec::new();
        for n in BURST {
            args.push("--raw".into());
            args.push(burst.join(format!("{n}.raw")).display().to_string());
        }
        for (name, value) in [
            ("--size", "1080p"),
            ("--daemon-path", ""),
            ("--data-dir", DATA),
            ("--settings", settings.to_str().unwrap()),
            ("--repeat", "2"),
            ("--out", out.to_str().unwrap()),
        ] {
            args.push(name.into());
            if !value.is_empty() {
                args.push(value.into());
            }
        }
        assert!(command(args.into_iter()).unwrap(), "{treatment}");
        let text = std::fs::read_to_string(out.join(REPORT_NAME)).unwrap();
        let report: serde_json::Value = serde_json::from_str(&text).unwrap();
        let output = std::fs::read(out.join("out.nv12")).unwrap();
        (report, output)
    }

    /// E13: the owner's burst through the daemon's own paths at 1080p, once
    /// under `light` (the light path) and once under `balanced` (the full
    /// pipeline, the 4x4 block and the sense front): the route says so, each
    /// output is an NV12 frame of the right size that is not one level, and
    /// the two differ. Reads `HYPRNUX_CAMERA_BURST_DIR`, a read-only
    /// folder, and opens `90.raw` to `97.raw` and their `.raw.txt` only.
    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_burst_renders_by_the_daemon_s_light_and_full_paths() {
        let Some(burst) = std::env::var_os("HYPRNUX_CAMERA_BURST_DIR") else {
            eprintln!("SKIPPED: HYPRNUX_CAMERA_BURST_DIR is not set");
            return;
        };
        let burst = PathBuf::from(burst);
        for n in BURST {
            let size = std::fs::metadata(burst.join(format!("{n}.raw")))
                .unwrap()
                .len();
            assert_eq!(size, BURST_FRAME_BYTES, "{n}.raw");
        }
        let d = dir("burst");
        let (light, light_out) = burst_render(&d, &burst, "light");
        let (full, full_out) = burst_render(&d, &burst, "balanced");
        assert_eq!(light["route"]["choice"], "light");
        // The OV08X40 declares a site pattern: the light path's 4x4 block.
        assert_eq!(light["route"]["reduction"], "block4");
        assert_eq!(full["route"]["choice"], "full");
        assert_eq!(full["route"]["reduction"], "block4");
        assert_eq!(full["route"]["front"], "Sense");
        // Each output is in the layer the tool writes it in (planes rounded
        // to the page): its size and its luma rows are that layer's.
        let mut lumas = Vec::new();
        for (name, output, layer) in [
            ("light", &light_out, burst_layer(true)),
            ("balanced", &full_out, burst_layer(false)),
        ] {
            let nv12 = Nv12Layout::of(&layer, ChromaSiting::Centre).unwrap();
            assert_eq!(output.len() as u64, layer.size(), "{name}");
            assert_eq!((nv12.width, nv12.height), (1920, 1080), "{name}");
            let luma: Vec<u8> = (0..nv12.height as usize)
                .flat_map(|y| {
                    let row = nv12.y_offset + y * nv12.y_stride;
                    output[row..row + nv12.width as usize].iter().copied()
                })
                .collect();
            assert!(luma.iter().any(|b| *b != luma[0]), "{name} is uniform");
            lumas.push(luma);
        }
        assert_ne!(lumas[0], lumas[1], "the two paths gave one picture");
        let line = |report: &serde_json::Value| {
            report["route"]["processing"]
                .as_str()
                .unwrap_or_default()
                .to_owned()
        };
        println!(
            "E13 burst rendered: {} frames; light: {}; balanced: {}",
            BURST.count(),
            line(&light),
            line(&full)
        );
    }

    /// `isp-render` without `--daemon-path` on the burst at 1080p: the
    /// `light` preset (S/2 + D + T, detail natural), the tool's own
    /// reduction (Bin2Centred), the daemon's look, the tool's pattern
    /// correction `pattern` (`on` or `off`). Its `render.json` and
    /// `out.nv12`.
    fn burst_render_plain(
        d: &Path,
        burst: &Path,
        name: &str,
        pattern: &str,
    ) -> (serde_json::Value, Vec<u8>) {
        let out = d.join(format!("out-{name}"));
        let mut args: Vec<String> = Vec::new();
        for n in BURST {
            args.push("--raw".into());
            args.push(burst.join(format!("{n}.raw")).display().to_string());
        }
        for (flag, value) in [
            ("--size", "1080p"),
            ("--treatment", "light"),
            ("--daemon-look", ""),
            ("--no-check", ""),
            ("--pattern", pattern),
            ("--repeat", "2"),
            ("--out", out.to_str().unwrap()),
        ] {
            args.push(flag.into());
            if !value.is_empty() {
                args.push(value.into());
            }
        }
        assert!(command(args.into_iter()).unwrap(), "{name}");
        let text = std::fs::read_to_string(out.join(REPORT_NAME)).unwrap();
        let report: serde_json::Value = serde_json::from_str(&text).unwrap();
        let output = std::fs::read(out.join("out.nv12")).unwrap();
        (report, output)
    }

    /// G5: the light path at 1080p on the owner's burst, four ways, each
    /// measured on the last output's Y plane (8-bit codes, BT.709 limited
    /// range: 16 to 235) over the flat zone of `ea-metrics.py` (240x240 at
    /// x 1675, y 536): L0 the light path with Bin2Centred, as it was; A the
    /// light path as the daemon serves it (the 4x4 block); B Bin2Centred
    /// with the tool's pattern correction (the old way without
    /// `--daemon-path`); P the daemon's full pipeline. The period-2
    /// amplitude of the columns and of the rows must vanish on A and show
    /// on L0. Reads `HYPRNUX_CAMERA_BURST_DIR`, a read-only folder, and
    /// opens `90.raw` to `97.raw` and their `.raw.txt` only.
    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_light_path_at_1080p_cancels_the_site_pattern_on_the_burst() {
        use crate::isp_render::pattern_measures::{luma, sharpness, zone, ZONE_1080P};

        let Some(burst) = std::env::var_os("HYPRNUX_CAMERA_BURST_DIR") else {
            eprintln!("SKIPPED: HYPRNUX_CAMERA_BURST_DIR is not set");
            return;
        };
        let burst = PathBuf::from(burst);
        for n in BURST {
            let size = std::fs::metadata(burst.join(format!("{n}.raw")))
                .unwrap()
                .len();
            assert_eq!(size, BURST_FRAME_BYTES, "{n}.raw");
        }
        let d = dir("g5-pattern");
        let cases = [
            ("L0", true, burst_render_plain(&d, &burst, "l0", "off")),
            ("A", true, burst_render(&d, &burst, "light")),
            ("B", true, burst_render_plain(&d, &burst, "b", "on")),
            ("P", false, burst_render(&d, &burst, "balanced")),
        ];
        let mut found = Vec::new();
        for (name, light, (report, output)) in &cases {
            match *name {
                "A" => {
                    assert_eq!(report["route"]["choice"], "light");
                    assert_eq!(report["route"]["reduction"], "block4");
                }
                "P" => assert_eq!(report["route"]["choice"], "full"),
                _ => assert!(report["route"].is_null(), "{name}"),
            }
            let layer = burst_layer(*light);
            assert_eq!(output.len() as u64, layer.size(), "{name}");
            let nv12 = Nv12Layout::of(&layer, ChromaSiting::Centre).unwrap();
            assert_eq!((nv12.width, nv12.height), (1920, 1080), "{name}");
            let y = luma(output, &nv12);
            let z = zone(&y, 1920, ZONE_1080P);
            let sharp = sharpness(&y, 1920, 1080);
            let p50 = report["gpu"]["p50_ms"].as_f64().unwrap_or(f64::NAN);
            let reduce = report["route"]["reduction"]
                .as_str()
                .or_else(|| {
                    report["kernels"][0]
                        .as_str()
                        .and_then(|kernel| kernel.split('_').nth(1))
                })
                .unwrap_or_default();
            println!(
                "G5 pattern: case={name} cols={:.4} rows={:.4} noise={:.3} sharp={sharp:.3} \
                 gpu_p50_ms={p50:.3} reduce={reduce}",
                z.cols, z.rows, z.noise
            );
            found.push((*name, z));
        }
        let of = |name: &str| found.iter().find(|(n, _)| *n == name).unwrap().1;
        let (l0, a) = (of("L0"), of("A"));
        assert!(a.cols < 0.1, "A columns {}", a.cols);
        assert!(a.rows < 0.1, "A rows {}", a.rows);
        assert!(l0.cols > 0.1, "L0 columns {}", l0.cols);
    }

    /// The texture frames 0..n packed as the capture's lines of 4820 bytes.
    fn texture_lines(n: u64) -> Vec<Vec<u8>> {
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let generator = texture().unwrap();
        (0..n)
            .map(|i| pack_frame(packed, &generator.frame(i).unwrap().samples).unwrap())
            .collect()
    }

    /// The last frame of `frames` through a streaming pass of `set`, as the
    /// daemon's light path runs it: an imported input and an imported
    /// output per slot (frame f in slot f mod [`RING_SLOTS`]), the history
    /// the pass keeps itself. The generator's defects and the bench's noise,
    /// as [`bench_output`].
    fn streaming_output(set: &[Variant], frames: &[Vec<u8>]) -> Vec<u8> {
        use hyprnux_camera_stack_gpu::ImportMemoryType;
        use hyprnux_camera_stack_uapi::{store_fence, SealedMemfd};

        let udmabuf =
            UdmabufDevice::open(Path::new(hyprnux_camera_stack_uapi::UDMABUF_DEVICE)).unwrap();
        let all = cases().unwrap();
        let packed = all.iter().find(|c| c.name == "raw10-packed-4820").unwrap();
        let (mut ring, mappings) = Ring::new(
            &udmabuf,
            InputLane::HostPointer,
            packed.layout.frame_bytes(),
        )
        .unwrap();
        let instance = VulkanInstance::new().unwrap();
        let device = ComputeDevice::open(&instance, crate::DEFAULT_RENDER_MINOR).unwrap();
        let inputs = ring.import(&device, &mappings).unwrap();
        let defects = FloorDefects::new(
            &texture()
                .unwrap()
                .defects()
                .unwrap()
                .positions()
                .into_iter()
                .collect::<Vec<_>>(),
        );
        let geometry = Geometry::new(set[0].reduce).unwrap();
        let len = geometry.output_bytes();
        let size = (len as u64).div_ceil(4096) * 4096;
        let mut writers = Vec::new();
        let mut device_sides = Vec::new();
        for _ in 0..RING_SLOTS {
            let memfd = SealedMemfd::create(c"hyprnux-g5-parity", size).unwrap();
            device_sides.push(memfd.map_for_device().unwrap());
            writers.push(memfd.into_mapped().unwrap());
        }
        let outputs: Vec<_> = device_sides
            .iter()
            .map(|side| {
                device
                    .import_host_mapping(side, ImportMemoryType::Lowest)
                    .unwrap()
            })
            .collect();
        let mut pass = FloorPass::streaming(
            &device,
            set,
            RING_SLOTS,
            Extras {
                defect_words: defects.buffer(&geometry).0.len(),
            },
            RAW_STRIDE,
        )
        .unwrap();
        for (slot, (input, output)) in inputs.iter().zip(&outputs).enumerate() {
            pass.bind_input(slot, input).unwrap();
            pass.bind_output(slot, output).unwrap();
        }
        if set.iter().any(|v| v.has(stage::DPC)) {
            let (words, pixels) = defects.buffer(&geometry);
            pass.write_defects(&words, pixels).unwrap();
        }
        let n = NoiseModel::ov08x40();
        let n = n.at(SENSOR_GAIN);
        pass.set_noise(luma_noise(geometry.reduce, (n.a, n.b)));
        for (f, bytes) in frames.iter().enumerate() {
            let slot = f % RING_SLOTS;
            ring.write(slot, bytes).unwrap();
            let in_flight = pass.submit(slot, f as u32).unwrap();
            pass.complete(in_flight).unwrap();
        }
        let last = &writers[(frames.len() - 1) % RING_SLOTS];
        let _ = last.write_back(0..size as usize);
        store_fence();
        let mut out: Vec<u8> = (0..size as usize)
            .step_by(8)
            .flat_map(|at| last.load_u64(at).unwrap_or(0).to_le_bytes())
            .collect();
        out.truncate(len);
        out
    }

    /// The daemon's streaming pass (imported buffers, private history)
    /// renders the bytes the bench's pass renders (owned history in the
    /// previous slot's output): the light path's 4x4 block with its
    /// temporal stage, three frames of the texture. The two read the same
    /// raw, defects and noise and run the same kernels; only where the
    /// output and the past live differ.
    #[test]
    #[ignore = "GPU: Intel only, under the GPU lock"]
    fn the_streaming_pass_renders_the_bench_pass_bytes() {
        let set = light_set(Reduce::Block4, Detail::Natural, true);
        let frames = texture_lines(3);
        let want = bench_output(&set, &frames);
        let got = streaming_output(&set, &frames);
        assert_eq!(got.len(), want.len());
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        if differ == 0 {
            println!("G5 parity: equal");
        } else {
            println!("G5 parity: DIFFERENT {differ} of {}", want.len());
        }
        assert_eq!(differ, 0, "{differ} of {} bytes differ", want.len());
    }
}
