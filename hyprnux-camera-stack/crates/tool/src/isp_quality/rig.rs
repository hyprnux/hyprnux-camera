//! The CPU lane of the `isp-quality` bench: synthetic frames packed into the
//! bench's raw layouts and run through the ISP's L2 path.
//!
//! A [`Rig`] holds one plan (output size and mode) and any number of output
//! streams on it. Each frame's sensor domain (S1-S4) runs once, then S5-S8
//! runs for every stream, so streams that differ only in their output stages
//! (temporal, spatial, transfer, format) see the same
//! samples. Every frame is processed: the L2 publish rule, which skips
//! frames when the lane is slow, is a runtime policy the quality bench does
//! not measure. Output buffers are decoded by the synth crate's decoder, so
//! the judge shares no code with the ISP's writer.
//!
//! On the GPU lane ([`super::gpu`]) each stream also runs through the
//! ISP pass, every frame is judged against the CPU's (P1), and the rig
//! hands the GPU's output and statistics to the sections.

use std::num::NonZeroUsize;

use anyhow::{bail, Context, Result};
use gen::generate::{Frame, Generator};
use gen::metrics::decode::{decode, Decoded, ImageLayout, PixelFormat, PlaneLayout};
use gen::metrics::plane::Plane;
use gen::noise::GAIN_CODE_UNITY;
use gen::packing::{Packing, Padding, RawLayout};
use gen::scene::{Content, Scene, BASE_EXPOSURE_LINES};
use gen::sensor::SensorDesc;
use hyprnux_camera_stack_isp::cpu::{
    run_sensor_domain, L2Lane, OpponentPlanes, SensorFrame, SensorInput,
};
use hyprnux_camera_stack_isp::{
    ov08x40, plan, DefectMap, DefectThresholds, FrameParams, GainGrid, HistogramBins, NoiseAtGain,
    NoiseFit, NoiseModel, OutputFormat, Packing as IspPacking, Plan, PlanRequest,
    RawLayout as IspLayout, ReductionMode, SensorConfig, StreamConfig, Variant,
};
use hyprnux_camera_stack_synth as gen;
use serde::Serialize;

use super::blend::BlendFit;
use super::gpu::{self, GpuLane, GpuStream, StreamSetup};

/// The capture period of the design: 35.0 ms.
pub const PERIOD_NS: u64 = 35_000_000;
/// The ISP noise model's entry for the generator's maximum gain (analogue
/// 1984/128 × digital 2560/1024).
pub const SENSOR_GAIN: f32 = 38.75;
/// Frames of the flat field the motif calibration averages.
const CALIBRATION_FRAMES: u64 = 4;
/// The calibration field's level, DN above black.
const CALIBRATION_LEVEL: f64 = 300.0;

/// The bench's raw layouts of one SGRBG10 frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum RawPacking {
    /// 16-bit containers at stride 7744.
    Unpacked,
    /// CSI-2 RAW10 at stride 4820.
    Packed,
    /// CSI-2 RAW10 at the padded stride 4864.
    PackedPadded,
}

impl RawPacking {
    pub const ALL: [RawPacking; 3] = [
        RawPacking::Unpacked,
        RawPacking::Packed,
        RawPacking::PackedPadded,
    ];

    fn spec(self) -> (Packing, IspPacking, u32) {
        match self {
            RawPacking::Unpacked => (Packing::Unpacked16, IspPacking::Unpacked16, 7744),
            RawPacking::Packed => (Packing::Csi2Raw10, IspPacking::Csi2Raw10, 4820),
            RawPacking::PackedPadded => (Packing::Csi2Raw10, IspPacking::Csi2Raw10, 4864),
        }
    }

    pub fn stride(self) -> u32 {
        self.spec().2
    }

    pub fn isp_layout(self) -> Result<IspLayout> {
        let (_, packing, stride) = self.spec();
        Ok(ov08x40(packing, stride)?)
    }

    pub fn synth_layout(self, sensor: &SensorDesc) -> Result<RawLayout> {
        let (packing, _, stride) = self.spec();
        Ok(RawLayout::new(sensor, packing, stride as usize)?)
    }

    /// The frame's bytes in this layout, line padding zeroed (the synth
    /// crate's packer, not the ISP's).
    pub fn pack(self, sensor: &SensorDesc, frame: &Frame) -> Result<Vec<u8>> {
        Ok(self
            .synth_layout(sensor)?
            .pack(&frame.samples, Padding::Zero)?)
    }
}

/// One output configuration: a size and, at 1080p, the variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct OutputSize {
    pub width: u32,
    pub height: u32,
    pub variant: Option<Variant>,
    /// The planner's crop (`PlanRequest::crop`); `None` reads the active
    /// area.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crop: Option<hyprnux_camera_stack_isp::Rect>,
    /// A mode forced in place of the rule's (`PlanRequest::mode_override`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<ReductionMode>,
}

impl OutputSize {
    pub const fn new(width: u32, height: u32) -> OutputSize {
        OutputSize {
            width,
            height,
            variant: None,
            crop: None,
            mode: None,
        }
    }

    pub const fn with_variant(width: u32, height: u32, variant: Variant) -> OutputSize {
        OutputSize {
            width,
            height,
            variant: Some(variant),
            crop: None,
            mode: None,
        }
    }

    /// The output, crop, variant and mode of `request` (its other fields
    /// at their defaults).
    pub fn of_request(request: &PlanRequest) -> OutputSize {
        OutputSize {
            width: request.output_width,
            height: request.output_height,
            variant: request.variant,
            crop: request.crop,
            mode: request.mode_override,
        }
    }

    pub fn name(&self) -> String {
        match self.variant {
            Some(v) => format!("{}x{}-V{}", self.width, self.height, v.number()),
            None => format!("{}x{}", self.width, self.height),
        }
    }

    pub fn request(&self) -> PlanRequest {
        let mut request = PlanRequest::new(self.width, self.height);
        request.variant = self.variant;
        request.crop = self.crop;
        request.mode_override = self.mode;
        request
    }
}

/// The bench's output configurations: every size of the task, 1080p in
/// V1, full size last.
pub const CONFIGS: [OutputSize; 6] = [
    OutputSize::new(640, 480),
    OutputSize::new(854, 480),
    OutputSize::new(1280, 720),
    OutputSize::with_variant(1920, 1080, Variant::V1),
    OutputSize::new(3840, 2160),
    OutputSize::new(3852, 2176),
];

/// The output-noise fit of one plan (output size and reduction mode), and
/// the measurement it came from.
#[derive(Debug, Clone, Serialize)]
pub struct PlanNoiseFit {
    pub config: String,
    pub output: (u32, u32),
    pub mode: ReductionMode,
    pub fit: NoiseFit,
    /// σ_out/σ_in measured for Y, C1 and C2 on the calibration frames.
    pub measured: [f64; 3],
    /// The same predicted by the mode factors alone.
    pub unfitted: [f64; 3],
    /// Where S5 blends its full-size demosaic with the quad path (a
    /// full-sensor demosaic on a 4-cell sensor), what P2's prediction
    /// through the blend needs (see [`super::blend`]); none elsewhere.
    pub blend: Option<BlendFit>,
}

/// What every rig shares: the sensor, its tables, the two gain grids and,
/// on the GPU lane, the device.
#[derive(Debug, Clone)]
pub struct Bench<'g> {
    pub sensor: SensorDesc,
    pub noise: NoiseModel,
    pub thresholds: DefectThresholds,
    pub bins: HistogramBins,
    pub config: SensorConfig,
    /// Unity gain everywhere (the default until calibration exists).
    pub identity: GainGrid,
    /// The 16-phase motif gains from a flat-field calibration on synthetic
    /// frames (see [`calibrate_motif`]), identity shading.
    pub motif: GainGrid,
    /// The calibrated gains, per absolute phase `(x & 3) + 4·(y & 3)`.
    pub motif_gains: [f64; 16],
    /// The output-noise fits per plan (design §8.1: the bench fits the
    /// factors per mode and size on the correlated generator); empty until
    /// [`super::noise::fit_noise`] has run.
    pub fits: Vec<PlanNoiseFit>,
    pub threads: NonZeroUsize,
    /// The GPU lane, when the bench runs on it.
    pub gpu: Option<&'g GpuLane<'g>>,
}

impl<'g> Bench<'g> {
    /// The OV08X40 tables at maximum gain, with the motif calibrated from
    /// frames of seed `calibration_seed`, on the CPU lane.
    pub fn new(calibration_seed: u64) -> Result<Bench<'g>> {
        let sensor = SensorDesc::ov08x40();
        let noise = NoiseModel::ov08x40();
        let thresholds = DefectThresholds::new(
            noise.at(SENSOR_GAIN),
            DefectThresholds::DEFAULT_K,
            DefectThresholds::DEFAULT_T0_DN,
        )?;
        let identity = GainGrid::identity(1, sensor.width(), sensor.height())?;
        let (motif, motif_gains) = calibrate_motif(&sensor, &identity, calibration_seed)?;
        Ok(Bench {
            thresholds,
            bins: HistogramBins::default(),
            config: SensorConfig::default(),
            identity,
            motif,
            motif_gains,
            fits: Vec::new(),
            threads: std::thread::available_parallelism().context("counting CPUs")?,
            gpu: None,
            noise,
            sensor,
        })
    }

    pub fn noise_at(&self) -> &NoiseAtGain {
        self.noise.at(SENSOR_GAIN)
    }

    /// The noise fit of `plan`'s size and mode, or none before the fit has
    /// run.
    pub fn fit_entry(&self, plan: &Plan) -> Option<&PlanNoiseFit> {
        self.fits
            .iter()
            .find(|f| f.output == plan.output && f.mode == plan.mode)
    }

    /// The fitted output-noise factors of `plan`'s size and mode, or none
    /// before the fit has run.
    pub fn fit_for(&self, plan: &Plan) -> NoiseFit {
        self.fit_entry(plan).map_or(NoiseFit::NONE, |f| f.fit)
    }
}

/// The flat-field motif calibration: the mean of each absolute 4x4 phase
/// over `CALIBRATION_FRAMES` frames of a flat field (motif, correlated
/// noise), each phase's gain the mean of its CFA position over its own
/// mean, in Q4.12; shading identity. A device does the same on a flat
/// field; here the field is synthetic, with its own seed.
pub fn calibrate_motif(
    sensor: &SensorDesc,
    identity: &GainGrid,
    seed: u64,
) -> Result<(GainGrid, [f64; 16])> {
    let scene = Scene::new(
        "motif calibration",
        Content::Flat {
            level: CALIBRATION_LEVEL,
        },
    )?;
    let generator = Generator::new(sensor.clone(), scene, seed)?;
    let (w, active) = (sensor.width() as usize, sensor.active());
    let black = f64::from(sensor.black());
    let mut sums = [0f64; 16];
    let mut counts = [0u64; 16];
    for index in 0..CALIBRATION_FRAMES {
        let frame = generator.frame(index)?;
        for y in active.y..active.y + active.h {
            let row = &frame.samples[y as usize * w..(y as usize + 1) * w];
            for x in active.x..active.x + active.w {
                let phase = ((x & 3) + 4 * (y & 3)) as usize;
                sums[phase] += f64::from(row[x as usize]) - black;
                counts[phase] += 1;
            }
        }
    }
    let means: Vec<f64> = sums
        .iter()
        .zip(&counts)
        .map(|(s, &n)| s / n as f64)
        .collect();
    let cfa = |phase: usize| (phase & 1) + 2 * ((phase >> 2) & 1);
    let mut gains = [1f64; 16];
    let mut q412 = [0u16; 16];
    for phase in 0..16 {
        let same: Vec<f64> = (0..16)
            .filter(|&p| cfa(p) == cfa(phase))
            .map(|p| means[p])
            .collect();
        let channel = same.iter().sum::<f64>() / same.len() as f64;
        gains[phase] = channel / means[phase];
        q412[phase] = (gains[phase] * 4096.0).round() as u16;
    }
    let plane = vec![4096u16; (identity.nodes_x() * identity.nodes_y()) as usize];
    let grid = GainGrid::combine(
        2,
        (sensor.width(), sensor.height()),
        &q412,
        (0, 0),
        [&plane, &plane, &plane, &plane],
        (identity.nodes_x(), identity.nodes_y()),
    )?;
    Ok((grid, gains))
}

/// The frame parameters of a generated frame: its index and timestamp at
/// the design's period, the exposure `E_t` from its AE metadata (lines ×
/// analogue × digital, relative to the base exposure), and the given
/// white balance (R, Gr, Gb, B) and digital gain.
pub fn frame_params(
    frame: &Frame,
    white_balance: [f32; 4],
    digital_gain: f32,
) -> Result<FrameParams> {
    let e = frame.exposure;
    let exposure = e.exposure_lines / BASE_EXPOSURE_LINES * f64::from(e.analog_gain_code)
        / f64::from(GAIN_CODE_UNITY)
        * e.digital_gain;
    Ok(FrameParams {
        frame_index: u32::try_from(frame.index).context("frame index")?,
        timestamp_ns: 1_000_000_000 + frame.index * PERIOD_NS,
        white_balance,
        digital_gain,
        exposure: exposure as f32,
        ..FrameParams::default()
    })
}

/// Grey-world white balance: unity.
pub const UNITY_WB: [f32; 4] = [1.0; 4];

/// One output stream of a rig: the CPU lane and, on the GPU lane, the
/// ISP pass. `buffer` is the output the sections read: the CPU's, or the
/// GPU's when there is an ISP pass (the CPU's is then its reference).
#[derive(Debug)]
struct Stream<'b> {
    lane: L2Lane,
    buffer: Vec<u8>,
    gpu: Option<GpuStream<'b>>,
}

/// One plan and its streams, on one raw layout.
#[derive(Debug)]
pub struct Rig<'b> {
    bench: &'b Bench<'b>,
    layout: IspLayout,
    plan: Plan,
    grid: &'b GainGrid,
    streams: Vec<Stream<'b>>,
    /// The per-device static defect map S3 reads, if any.
    static_map: Option<DefectMap>,
}

impl<'b> Rig<'b> {
    pub fn new(
        bench: &'b Bench<'b>,
        packing: RawPacking,
        size: OutputSize,
        grid: &'b GainGrid,
        configs: &[StreamConfig],
    ) -> Result<Rig<'b>> {
        let layout = packing.isp_layout()?;
        let plan = plan(&layout, &size.request()).with_context(|| size.name())?;
        Rig::with_plan(bench, packing, plan, grid, configs)
    }

    /// A rig on a given plan. A stream without its own noise fit gets the
    /// bench's fit for the plan, so S6 and S7 test against the fitted
    /// output noise.
    pub fn with_plan(
        bench: &'b Bench<'b>,
        packing: RawPacking,
        plan: Plan,
        grid: &'b GainGrid,
        configs: &[StreamConfig],
    ) -> Result<Rig<'b>> {
        if configs.is_empty() {
            bail!("a rig needs at least one stream");
        }
        let layout = packing.isp_layout()?;
        let (w, h) = plan.output;
        let streams = configs
            .iter()
            .map(|config| {
                let mut config = config.clone();
                if config.noise_fit == NoiseFit::NONE {
                    config.noise_fit = bench.fit_for(&plan);
                }
                let lane = L2Lane::new(layout, plan.clone(), config, bench.threads)
                    .with_context(|| format!("{w}x{h}"))?;
                let buffer = vec![0u8; lane.output_layout().size() as usize];
                Ok(Stream {
                    lane,
                    buffer,
                    gpu: None,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut rig = Rig {
            bench,
            layout,
            plan,
            grid,
            streams,
            static_map: None,
        };
        rig.make_gpu_streams()?;
        Ok(rig)
    }

    /// On the GPU lane, (re)creates every stream's ISP pass with the
    /// rig's static map; nothing on the CPU lane.
    fn make_gpu_streams(&mut self) -> Result<()> {
        let bench = self.bench;
        let Some(lane) = bench.gpu else {
            return Ok(());
        };
        for (index, stream) in self.streams.iter_mut().enumerate() {
            stream.gpu = None;
            let config = &stream.lane.tables().config;
            let name = format!(
                "{}x{}/{:?}/s{index}/{:?}{}{}",
                self.plan.output.0,
                self.plan.output.1,
                self.plan.mode,
                config.format,
                if config.temporal { "/temporal" } else { "" },
                if self.static_map.is_some() {
                    "/static-map"
                } else {
                    ""
                },
            );
            let setup = StreamSetup {
                layout: &self.layout,
                plan: &self.plan,
                tables: stream.lane.tables(),
                grid: self.grid,
                static_map: self.static_map.as_ref(),
                primary: index == 0,
                output_bytes: stream.buffer.len(),
                name: name.clone(),
            };
            stream.gpu = Some(
                GpuStream::new(bench, lane, &setup)
                    .with_context(|| format!("the ISP pass of {name}"))?,
            );
        }
        Ok(())
    }

    /// Sets (or clears) the static defect map of the device under test. On
    /// the GPU lane the ISP passes are made anew with it (the map is
    /// written at a pass's creation), which resets their temporal state,
    /// so a rig with temporal filtering refuses it there.
    pub fn set_static_map(&mut self, map: Option<DefectMap>) -> Result<()> {
        self.static_map = map;
        if self.bench.gpu.is_some() {
            if self.streams.iter().any(|s| s.lane.tables().config.temporal) {
                bail!("the static map changes under a temporal stream on the GPU lane");
            }
            self.make_gpu_streams()?;
        }
        Ok(())
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn layout(&self) -> &IspLayout {
        &self.layout
    }

    pub fn lane(&self, stream: usize) -> &L2Lane {
        &self.streams[stream].lane
    }

    pub fn buffer(&self, stream: usize) -> &[u8] {
        &self.streams[stream].buffer
    }

    /// S1-S4 once, then S5-S8 for every stream; the sensor frame is
    /// returned. On the GPU lane the ISP passes then run the frame and
    /// are judged against the CPU (see [`super::gpu`]); the returned frame
    /// carries the GPU's statistics slot.
    pub fn run(&mut self, bytes: &[u8], params: &FrameParams) -> Result<SensorFrame> {
        let bench = self.bench;
        let slot_bands = self
            .streams
            .first()
            .and_then(|s| s.gpu.as_ref())
            .map_or(1, GpuStream::bands);
        let input = SensorInput {
            layout: &self.layout,
            frame: bytes,
            plan: &self.plan,
            grid: self.grid,
            thresholds: &bench.thresholds,
            bins: &bench.bins,
            static_map: self.static_map.as_ref(),
            config: &bench.config,
            frame_params: params,
            slot_bands,
        };
        let mut sensor = run_sensor_domain(&input, bench.threads)?;
        let noise = bench.noise_at();
        let mean_gain = self.grid.mean_gain();
        let Some(lane) = bench.gpu else {
            for stream in &mut self.streams {
                stream.lane.process_plane(
                    &sensor.plane,
                    sensor.corrupt,
                    params,
                    noise,
                    mean_gain,
                    &mut stream.buffer,
                )?;
            }
            return Ok(sensor);
        };
        gpu::load(lane, bytes)?;
        let mut corrupt = None;
        for stream in &mut self.streams {
            let g = stream
                .gpu
                .as_mut()
                .context("a stream without its ISP pass")?;
            // The seeded P1 check: the GPU frame starts from the CPU's
            // state as it is before this frame.
            g.seed(stream.lane.temporal())?;
            let cpu = stream.lane.process_plane(
                &sensor.plane,
                sensor.corrupt,
                params,
                noise,
                mean_gain,
                &mut g.cpu_buffer,
            )?;
            let frame = gpu::run_frame(bench, g, self.grid, params, corrupt, &mut stream.buffer)?;
            let output = stream
                .lane
                .output_layout()
                .compare(&g.cpu_buffer, &stream.buffer)?;
            match corrupt {
                None => {
                    gpu::judge_primary(
                        lane,
                        g,
                        output,
                        &cpu,
                        &frame,
                        &mut sensor,
                        &self.plan,
                        params.frame_index,
                    )?;
                    corrupt = Some(frame.corrupt);
                }
                Some(_) => {
                    gpu::judge_secondary(lane, g, output, &cpu, &frame, params.frame_index);
                }
            }
        }
        Ok(sensor)
    }

    /// Generates, packs and runs frame `index`.
    pub fn run_generated(
        &mut self,
        generator: &Generator,
        packing: RawPacking,
        index: u64,
        white_balance: [f32; 4],
        digital_gain: f32,
    ) -> Result<(Frame, SensorFrame)> {
        let frame = generator.frame(index)?;
        let bytes = packing.pack(&self.bench.sensor, &frame)?;
        let params = frame_params(&frame, white_balance, digital_gain)?;
        let sensor = self.run(&bytes, &params)?;
        Ok((frame, sensor))
    }

    /// The stream's output layout as the synth decoder describes it.
    pub fn image_layout(&self, stream: usize) -> Result<ImageLayout> {
        let layout = self.streams[stream].lane.output_layout();
        let format = match layout.format() {
            OutputFormat::Nv12 => PixelFormat::Nv12,
            OutputFormat::P010 => PixelFormat::P010,
            other => bail!("the bench decodes NV12 and P010, not {other:?}"),
        };
        let planes = layout
            .planes()
            .iter()
            .map(|p| PlaneLayout {
                offset: p.offset as usize,
                stride: p.stride as usize,
            })
            .collect();
        Ok(ImageLayout::new(
            format,
            layout.width() as usize,
            layout.height() as usize,
            planes,
        )?)
    }

    /// The stream's last output buffer, decoded.
    pub fn decode(&self, stream: usize) -> Result<Decoded> {
        let image = self.image_layout(stream)?;
        Ok(decode(&self.streams[stream].buffer, &image)?)
    }

    /// The stream's last luma plane, in code values.
    pub fn luma(&self, stream: usize) -> Result<Plane> {
        match self.decode(stream)? {
            Decoded::Yuv { y, .. } => Ok(y),
            Decoded::Rgb { .. } => bail!("an RGB output has no luma plane"),
        }
    }

    /// The stream's S5 output (linear opponent planes, signal DN).
    pub fn linear(&self, stream: usize) -> &OpponentPlanes {
        self.streams[stream].lane.linear()
    }
}

/// An opponent plane as a metric plane.
pub fn opponent_plane(data: &[f32], width: u32, height: u32) -> Result<Plane> {
    Ok(Plane::new(
        width as usize,
        height as usize,
        data.iter().map(|&v| f64::from(v)).collect(),
    )?)
}

/// The S5 luma (full size) and chroma (half size) planes of a stream.
pub fn linear_planes(planes: &OpponentPlanes) -> Result<[Plane; 3]> {
    let (w, h) = (planes.width(), planes.height());
    Ok([
        opponent_plane(planes.y(), w, h)?,
        opponent_plane(planes.c1(), w / 2, h / 2)?,
        opponent_plane(planes.c2(), w / 2, h / 2)?,
    ])
}
