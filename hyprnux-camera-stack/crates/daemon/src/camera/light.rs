//! The light path (TREATMENT.md 1.2 to 1.5, 3 and step 7): with
//! `treatment = "light"`, the floor's one pass from the packed RAW10 frame
//! straight into the relay's NV12 buffer, in place of the full pipeline,
//! for the streams it can serve: 1280x720 (each colour the mean of its
//! sites in a 3x3 block) and 1920x1080 (the 2x2 cell, R and B centred),
//! NV12, from packed lines of 4820 bytes on the capture's line pitch
//! (bytesperline: 4864 on the IPU6, the padding never read), any pitch of
//! at least the line on a 4-byte step. Any other stream runs the full
//! pipeline, with one note ([`LightPlan::new`]); never a failure. Under
//! `treatment = "light"` an NV12 stream the light path refuses runs as the
//! economy profile ([`hyprnux_camera_stack_route::economy_controls`]): the
//! light path's stages (the temporal blend, one detail, no vibrance, the
//! automatic reduction) by the full pipeline's kernels, up to 1080p. A
//! stream that is not NV12, or above 1080p (the sensor's full image,
//! 3852x2176, and its reduction to 3840x2160), runs the full treatment
//! with all the settings
//! ([`hyprnux_camera_stack_route::above_ceiling`]). The plan itself
//! ([`LightPlan`]) is made on the CPU by the route crate; this file runs it.
//!
//! Its stages per frame (TREATMENT.md 3.1, the economy level): the static
//! defect correction (D) on every frame, the 3A statistics (S) on every
//! second frame, and with `temporal = true` (T) the motion-adaptive blend
//! with the previous output, from the stream's second frame on (the first
//! one seeds the history). `detail` picks the one spatial stage: `natural`
//! none, `smooth` the full pipeline's S7 spatial denoise at the frame's
//! noise (N), `sharp` the 3x3 luma unsharp mask (H); `auto` is natural.
//! The gain raises the person's choice, never lowers it: natural from a
//! gain of 4, smooth from 8, by steps a few frames long
//! ([`hyprnux_camera_stack_route::floor_for`]); a step rebuilds the pass
//! live, like a change of `detail`.
//!
//! The frames go to the relay's imported buffers (written, never read
//! back); the temporal blend reads the pass's private history
//! (`FloorPass::streaming`). Each frame's variant is picked here
//! ([`LightPlan::index`]), counted from the pass's own first frame: a pass
//! built while the stream runs (TREATMENT.md step 12, [`super::rebuild`])
//! starts as a stream's, its first frame seeding its history and gathering
//! the statistics.
//!
//! What acts on the light path, as on the full pipeline: the exposure loop
//! and `brightness` (the 3A's lift in the tone table and the digital gain),
//! with `highlights`, `even-light`'s guard, `digital-gain` and `flicker`;
//! `contrast`, `gamma` and the tone table (the look's curve, the full
//! pipeline's `ToneCurve`), `saturation`, the colour matrices, `matrix`
//! and `hue` (the frame's CCM), the white balance with `temperature`,
//! `tint` and `awb-clip`, and the frame's digital gain (the colour words of
//! each frame), the noise fit at the frame's gain (for N), and `temporal`
//! (T here, S6 on the full pipeline). What does not: `denoise`,
//! `sharpness`, `reduction`, `vibrance`, `temporal-strength` (the blend's
//! weights are constants: no strength parameter), `site-pattern` (the quad
//! field), and the defect learning (paused: the static
//! map is corrected, no new pixel is learnt). The N14 check runs on the
//! full pipeline only. The kernels take black at 64 DN: a sensor file's
//! other black level leaves the stream to the full pipeline, with its note.

use std::fmt;

use hyprnux_camera_stack_floor::{
    DefectMap as FloorDefects, Extras, FloorError, FloorPass, Geometry,
};
use hyprnux_camera_stack_gpu::{
    ComputeDevice, ImportedBuffer, InFlight, Kernel, KernelCompletion, OwnedBytes, PassLayout,
};
use hyprnux_camera_stack_isp::{
    DefectMap, Finish, FrameParams, GainGrid, GpuDefects, IspPass, IspPassError, NoiseAtGain,
    SensorPassError, StatsSlot, ToneCurve, Transfer,
};
use hyprnux_camera_stack_route::LightPlan;

/// What the GPU step adds to the light path's plan, which the route crate
/// makes on the CPU ([`LightPlan::new`], [`hyprnux_camera_stack_route::above_ceiling`]).
pub trait LightPipelines {
    /// The kernels and the layout its pass over a ring of `slots` creates
    /// its pipelines from ([`LightPass::new`]), with no GPU work.
    fn pipelines(&self, slots: usize) -> Result<(Vec<Kernel>, PassLayout), String>;
}

impl LightPipelines for LightPlan {
    fn pipelines(&self, slots: usize) -> Result<(Vec<Kernel>, PassLayout), String> {
        FloorPass::pipelines(self.variants(), slots).map_err(|e| format!("the light path: {e}"))
    }
}

/// The frame a slot was prepared with.
#[derive(Debug, Clone, Copy)]
struct Prepared {
    frame_index: u32,
    timestamp_ns: u64,
    /// A warm-up run: each variant in turn.
    warm: bool,
}

/// The light path's pass for one stream.
pub struct LightPass<'p, 'd> {
    pass: FloorPass<'p, 'd>,
    plan: LightPlan,
    transfer: Transfer,
    prepared: Vec<Option<Prepared>>,
    /// The stream's index of the pass's first frame (warm-up runs aside):
    /// [`LightPlan::index`] counts from it.
    first: Option<u32>,
}

impl<'p, 'd> LightPass<'p, 'd> {
    /// The pass of `plan` over `slots` ring slots, the static defect map
    /// `map` written, its tone table ending in `transfer` (the stream's).
    pub fn new(
        device: &'d ComputeDevice<'d>,
        plan: LightPlan,
        slots: usize,
        map: &DefectMap,
        transfer: Transfer,
    ) -> Result<Self, String> {
        let geometry = Geometry::new(plan.reduce).map_err(|e| e.to_string())?;
        let static_map = FloorDefects::from_isp(map).map_err(|e| e.to_string())?;
        let (words, pixels) = static_map.buffer(&geometry);
        let extras = Extras {
            defect_words: words.len(),
        };
        let mut pass =
            FloorPass::streaming(device, plan.variants(), slots, extras, plan.raw_stride())
                .map_err(|e| e.to_string())?;
        pass.write_defects(&words, pixels)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            pass,
            plan,
            transfer,
            prepared: vec![None; slots],
            first: None,
        })
    }

    pub fn plan(&self) -> &LightPlan {
        &self.plan
    }

    fn prepare(
        &mut self,
        slot: usize,
        noise: &NoiseAtGain,
        params: &FrameParams,
        warm: bool,
    ) -> Result<(), String> {
        let entry = self.prepared.get_mut(slot).ok_or("no such slot")?;
        *entry = Some(Prepared {
            frame_index: params.frame_index,
            timestamp_ns: params.timestamp_ns,
            warm,
        });
        self.pass.set_sensor_noise(noise);
        self.pass
            .set_frame_colour(params)
            .map_err(|e| e.to_string())
    }

    fn submit(&mut self, slot: usize) -> Result<InFlight, PassError> {
        let frame = self
            .prepared
            .get(slot)
            .copied()
            .flatten()
            .ok_or("a submission of a slot never prepared")?;
        let index = if frame.warm {
            frame.frame_index as usize % self.plan.variants().len()
        } else {
            let first = *self.first.get_or_insert(frame.frame_index);
            self.plan.index(frame.frame_index.wrapping_sub(first))
        };
        Ok(self
            .pass
            .submit_variant(slot, index, frame.frame_index, frame.timestamp_ns)?)
    }

    fn write_defect_map(&mut self, map: &DefectMap) -> Result<(), String> {
        let map = FloorDefects::from_isp(map).map_err(|e| e.to_string())?;
        let (words, pixels) = map.buffer(self.pass.geometry());
        self.pass
            .write_defects(&words, pixels)
            .map_err(|e| e.to_string())
    }
}

/// Why a submission or a completion on an engine failed: what it said, and
/// whether the GPU device is lost (the stream recovers from that one, the
/// others stop it).
#[derive(Debug)]
pub struct PassError {
    why: String,
    lost: bool,
}

impl PassError {
    /// The device was lost, whichever call reported it.
    pub fn is_device_lost(&self) -> bool {
        self.lost
    }
}

impl fmt::Display for PassError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.why)
    }
}

impl From<String> for PassError {
    fn from(why: String) -> Self {
        Self { why, lost: false }
    }
}

impl From<&str> for PassError {
    fn from(why: &str) -> Self {
        Self::from(why.to_owned())
    }
}

// The passes' errors keep a GPU error inside a `transparent` variant, which
// hides it from `source()`: the variants are matched here.
impl From<IspPassError> for PassError {
    fn from(error: IspPassError) -> Self {
        let lost = matches!(
            &error,
            IspPassError::Gpu(gpu) | IspPassError::Sensor(SensorPassError::Gpu(gpu))
                if gpu.is_device_lost()
        );
        Self {
            why: error.to_string(),
            lost,
        }
    }
}

impl From<FloorError> for PassError {
    fn from(error: FloorError) -> Self {
        let lost = matches!(&error, FloorError::Gpu(gpu) if gpu.is_device_lost());
        Self {
            why: error.to_string(),
            lost,
        }
    }
}

/// How a frame ended on its engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ended {
    Done,
    /// The full pipeline asks for the slot to run again (a corrupt frame
    /// with a valid state).
    Rerun,
}

/// The GPU work of a stream: the full pipeline, or the light path (both
/// boxed, made at the stream's start and again at each live rebuild,
/// [`super::rebuild`]).
pub enum Engine<'p, 'd> {
    Full(Box<IspPass<'p, 'd>>),
    Light(Box<LightPass<'p, 'd>>),
}

impl<'p, 'd> Engine<'p, 'd> {
    pub fn is_light(&self) -> bool {
        matches!(self, Engine::Light(_))
    }

    /// The buffers the pass owns (G5).
    pub fn owned_bytes(&self) -> OwnedBytes {
        match self {
            Engine::Full(pass) => pass.owned_bytes(),
            Engine::Light(light) => light.pass.owned_bytes(),
        }
    }

    /// A statistics slot of the stream's shape and a defect list, made
    /// once (the light path learns no defect: its list stays empty).
    pub fn stats_buffers(&self) -> (StatsSlot, GpuDefects) {
        match self {
            Engine::Full(pass) => pass.stats_buffers(),
            Engine::Light(light) => (
                light.pass.stats_slot(),
                GpuDefects {
                    detections: 0,
                    entries: Vec::new(),
                },
            ),
        }
    }

    /// The stream's transfer, the last step of its tone table.
    pub fn transfer(&self) -> Transfer {
        match self {
            Engine::Full(pass) => pass.transfer(),
            Engine::Light(light) => light.transfer,
        }
    }

    /// The dynamic defect test's bands (the light path has one).
    pub fn bands(&self) -> u32 {
        match self {
            Engine::Full(pass) => pass.bands().len() as u32,
            Engine::Light(_) => 1,
        }
    }

    /// The full pipeline's pass (the quad field writes its grid there).
    pub fn full_mut(&mut self) -> Option<&mut IspPass<'p, 'd>> {
        match self {
            Engine::Full(pass) => Some(pass.as_mut()),
            Engine::Light(_) => None,
        }
    }

    pub fn bind_input(&mut self, slot: usize, input: &'p ImportedBuffer<'d>) -> Result<(), String> {
        match self {
            Engine::Full(pass) => pass.bind_input(slot, input).map_err(|e| e.to_string()),
            Engine::Light(light) => light
                .pass
                .bind_input(slot, input)
                .map_err(|e| e.to_string()),
        }
    }

    pub fn bind_output(
        &mut self,
        slot: usize,
        output: &'p ImportedBuffer<'d>,
    ) -> Result<(), String> {
        match self {
            Engine::Full(pass) => pass.bind_output(slot, output).map_err(|e| e.to_string()),
            Engine::Light(light) => light
                .pass
                .bind_output(slot, output)
                .map_err(|e| e.to_string()),
        }
    }

    /// The tone table of the frames prepared from now on (written only
    /// when it changed).
    pub fn set_tone(&mut self, curve: &ToneCurve) -> Result<(), String> {
        match self {
            Engine::Full(pass) => pass.set_tone(curve).map(|_| ()).map_err(|e| e.to_string()),
            Engine::Light(light) => light.pass.set_tone(curve).map_err(|e| e.to_string()),
        }
    }

    /// The frame of `slot`: `corrupt` `Some(true)` is a warm-up run.
    pub fn prepare(
        &mut self,
        slot: usize,
        grid: &GainGrid,
        noise: &NoiseAtGain,
        params: &FrameParams,
        corrupt: Option<bool>,
    ) -> Result<(), String> {
        match self {
            Engine::Full(pass) => pass
                .prepare(slot, grid, noise, params, corrupt)
                .map(|_| ())
                .map_err(|e| e.to_string()),
            Engine::Light(light) => light.prepare(slot, noise, params, corrupt == Some(true)),
        }
    }

    pub fn submit(&mut self, slot: usize) -> Result<InFlight, PassError> {
        match self {
            Engine::Full(pass) => Ok(pass.submit(slot)?),
            Engine::Light(light) => light.submit(slot),
        }
    }

    pub fn complete(&mut self, in_flight: InFlight) -> Result<KernelCompletion, PassError> {
        match self {
            Engine::Full(pass) => Ok(pass.complete(in_flight)?),
            Engine::Light(light) => Ok(light.pass.complete(in_flight)?),
        }
    }

    /// Ends `slot`'s completed frame (the light path has no rerun).
    pub fn finish(&mut self, slot: usize, corrupt: bool) -> Result<Ended, String> {
        match self {
            Engine::Full(pass) => match pass.finish(slot, corrupt) {
                Ok(Finish::Done(_)) => Ok(Ended::Done),
                Ok(Finish::Rerun) => Ok(Ended::Rerun),
                Err(error) => Err(error.to_string()),
            },
            Engine::Light(_) => Ok(Ended::Done),
        }
    }

    /// The statistics of `slot`'s frame into `stats` (`Ok(false)`: none
    /// gathered) and its defect list into `defects` (empty on the light
    /// path).
    pub fn read_stats_into(
        &self,
        slot: usize,
        stats: &mut StatsSlot,
        defects: &mut GpuDefects,
    ) -> Result<bool, String> {
        match self {
            Engine::Full(pass) => pass
                .read_stats_into(slot, stats, defects)
                .map_err(|e| e.to_string()),
            Engine::Light(light) => {
                defects.detections = 0;
                defects.entries.clear();
                light
                    .pass
                    .read_stats(slot, stats)
                    .map_err(|e| e.to_string())
            }
        }
    }

    /// Writes the static defect map both paths correct.
    pub fn write_defect_map(&mut self, map: &DefectMap) -> Result<(), String> {
        match self {
            Engine::Full(pass) => pass.write_defect_map(map).map_err(|e| e.to_string()),
            Engine::Light(light) => light.write_defect_map(map),
        }
    }

    /// The S5 records of the checked frame (the full pipeline's only).
    pub fn read_s5_records(&self) -> Result<Vec<u32>, String> {
        match self {
            Engine::Full(pass) => pass.read_s5_records().map_err(|e| e.to_string()),
            Engine::Light(_) => Err("the light path has no S5 records".into()),
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    //! The light path's values on synthetic noisy frames (the fake camera
    //! paints a noiseless picture): each `detail` and `temporal` value
    //! changes the bytes and moves its metric, at both sizes. Needs the
    //! Intel GPU (VK_ICD_FILENAMES naming its driver alone), else skipped.

    use std::ops::Range;

    use hyprnux_camera_stack_floor::setup::{RAW_HEIGHT, RAW_STRIDE};
    use hyprnux_camera_stack_gpu::{ImportMemoryType, VulkanInstance};
    use hyprnux_camera_stack_isp::{ov08x40, Packing};
    use hyprnux_camera_stack_proto::{Layout, PixelFormat, Size, StrideAlign};
    use hyprnux_camera_stack_sensor::settings::{Detail, Processing, Treatment};
    use hyprnux_camera_stack_uapi::store_fence;

    use super::super::lanes::staging;
    use super::super::noise::FrameNoise;
    use super::*;

    const INTEL_ICD: &str = "/usr/share/vulkan/icd.d/intel_icd.json";
    /// The raw column of the step: output column 640 at 1280x720, 960 at
    /// 1920x1080 (the window starts at raw column 8).
    const EDGE_X: usize = 1928;
    /// The two halves' raw levels (10-bit, black 64).
    const DARK: f64 = 220.0;
    const BRIGHT: f64 = 700.0;
    const BLACK: f64 = 64.0;
    /// The analogue gain of the frames' noise.
    const GAIN: f32 = 4.0;
    const FRAMES: usize = 4;

    fn intel_only() -> bool {
        let icd = std::env::var("VK_ICD_FILENAMES").unwrap_or_default();
        if icd == INTEL_ICD {
            return true;
        }
        eprintln!("SKIPPED: VK_ICD_FILENAMES is {icd:?}, not the Intel driver alone");
        false
    }

    /// A packed RAW10 frame: a dark and a bright half split at [`EDGE_X`],
    /// every site with the sensor's noise (σ² = a·signal + b), drawn from
    /// `seed` (the sum of four uniforms, near enough to a Gaussian).
    fn noisy_frame(seed: u64, noise: &NoiseAtGain) -> Vec<u8> {
        let stride = RAW_STRIDE as usize;
        let mut out = vec![0u8; stride * RAW_HEIGHT as usize];
        let sigma = |level: f64| (f64::from(noise.a) * (level - BLACK) + f64::from(noise.b)).sqrt();
        let halves = [(DARK, sigma(DARK)), (BRIGHT, sigma(BRIGHT))];
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        for row in out.chunks_exact_mut(stride) {
            for (group, bytes) in row.as_chunks_mut::<5>().0.iter_mut().enumerate() {
                let mut low = 0u8;
                for (i, byte) in bytes.iter_mut().take(4).enumerate() {
                    state ^= state >> 12;
                    state ^= state << 25;
                    state ^= state >> 27;
                    let r = state.wrapping_mul(0x2545_F491_4F6C_DD1D);
                    let sum: f64 = (0..4)
                        .map(|k| ((r >> (16 * k)) & 0xFFFF) as f64 / 65536.0)
                        .sum();
                    let gauss = (sum - 2.0) * 3f64.sqrt();
                    let (level, s) = halves[usize::from(group * 4 + i >= EDGE_X)];
                    let v = (level + s * gauss).round().clamp(0.0, 1023.0) as u16;
                    *byte = (v >> 2) as u8;
                    low |= ((v & 3) as u8) << (2 * i);
                }
                bytes[4] = low;
            }
        }
        out
    }

    fn layout(size: (u16, u16)) -> Layout {
        let size = Size::new(size.0, size.1).unwrap();
        Layout::linear(PixelFormat::Nv12, size, StrideAlign::DEFAULT).unwrap()
    }

    /// `frame` (packed lines of [`RAW_STRIDE`]) on lines `stride` bytes
    /// apart, the padding `fill`, as a capture with a padded
    /// bytesperline hands it over.
    fn padded(frame: &[u8], stride: u32, fill: u8) -> Vec<u8> {
        let (stride, line) = (stride as usize, RAW_STRIDE as usize);
        let mut out = vec![fill; stride * RAW_HEIGHT as usize];
        for (to, from) in out.chunks_exact_mut(stride).zip(frame.chunks_exact(line)) {
            to[..line].copy_from_slice(from);
        }
        out
    }

    /// Each frame's NV12 bytes through the light path of `processing`,
    /// as the relay reads them; the frames' lines `stride` bytes apart.
    fn run(
        device: &ComputeDevice<'_>,
        size: (u16, u16),
        processing: Processing,
        frames: &[Vec<u8>],
        stride: u32,
    ) -> Vec<Vec<u8>> {
        let raw = ov08x40(Packing::Csi2Raw10, stride).unwrap();
        let layout = layout(size);
        // The OV08X40, which declares a site pattern: the plan the daemon
        // serves it.
        let plan = LightPlan::new(processing, &raw, layout, true).unwrap();
        let (mut input_cpu, input_dev) = staging(raw.frame_bytes()).unwrap();
        let (output_cpu, output_dev) = staging(u64::from(layout.buffer_size())).unwrap();
        let input = device
            .import_host_mapping(&input_dev, ImportMemoryType::Lowest)
            .unwrap();
        let output = device
            .import_host_mapping(&output_dev, ImportMemoryType::Lowest)
            .unwrap();
        let map = DefectMap::new(raw.width(), raw.height());
        let light = LightPass::new(device, plan, 1, &map, Transfer::Srgb).unwrap();
        let mut engine = Engine::Light(Box::new(light));
        engine.bind_input(0, &input).unwrap();
        engine.bind_output(0, &output).unwrap();
        let grid = GainGrid::identity(1, raw.width(), raw.height()).unwrap();
        let noise = FrameNoise::ov08x40().at(GAIN);
        let len = layout.buffer_size() as usize;
        let mut outputs = Vec::with_capacity(frames.len());
        for (index, bytes) in frames.iter().enumerate() {
            input_cpu.as_mut_slice()[..bytes.len()].copy_from_slice(bytes);
            let _ = input_cpu.write_back(0..bytes.len());
            store_fence();
            let params = FrameParams {
                frame_index: index as u32,
                ..FrameParams::default()
            };
            engine
                .prepare(0, &grid, &noise, &params, Some(false))
                .unwrap();
            let gpu = engine.submit(0).unwrap();
            engine.complete(gpu).unwrap();
            assert_eq!(engine.finish(0, false).unwrap(), Ended::Done);
            let _ = output_cpu.write_back(0..len);
            store_fence();
            let mut out: Vec<u8> = (0..len)
                .step_by(8)
                .flat_map(|at| output_cpu.load_u64(at).unwrap_or(0).to_le_bytes())
                .collect();
            out.truncate(len);
            outputs.push(out);
        }
        outputs
    }

    /// The Y samples of rows `rows`, columns `cols`.
    fn luma(out: &[u8], layout: Layout, cols: Range<usize>, rows: Range<usize>) -> Vec<Vec<f64>> {
        let y = layout.planes()[0];
        rows.map(|row| {
            let at = y.offset as usize + row * y.stride as usize;
            out[at + cols.start..at + cols.end]
                .iter()
                .map(|&v| f64::from(v))
                .collect()
        })
        .collect()
    }

    /// The Y standard deviation inside the dark half, away from the step
    /// and the borders.
    fn flat_noise(out: &[u8], layout: Layout) -> f64 {
        let size = layout.size();
        let (w, h) = (usize::from(size.width()), usize::from(size.height()));
        let samples: Vec<f64> = luma(out, layout, w / 8..3 * w / 8, h / 4..3 * h / 4)
            .into_iter()
            .flatten()
            .collect();
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        (samples.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n).sqrt()
    }

    /// The step's contrast: per row, the largest Y difference between
    /// neighbours around the step, averaged over the middle rows.
    fn edge_contrast(out: &[u8], layout: Layout) -> f64 {
        let size = layout.size();
        let (w, h) = (usize::from(size.width()), usize::from(size.height()));
        let edge = w * (EDGE_X - 8) / 3840;
        let rows = luma(out, layout, edge - 4..edge + 4, h / 4..3 * h / 4);
        let n = rows.len() as f64;
        rows.iter()
            .map(|row| {
                row.windows(2)
                    .map(|p| (p[1] - p[0]).abs())
                    .fold(0.0, f64::max)
            })
            .sum::<f64>()
            / n
    }

    #[test]
    fn each_value_changes_the_picture_and_moves_its_metric() {
        if !intel_only() {
            return;
        }
        let instance = VulkanInstance::new().unwrap();
        let minor = super::super::intel_render_minor().unwrap();
        let device = ComputeDevice::open(&instance, minor).unwrap();
        let noise = FrameNoise::ov08x40().at(GAIN);
        let frames: Vec<Vec<u8>> = (0..FRAMES as u64)
            .map(|seed| noisy_frame(seed + 1, &noise))
            .collect();
        let light = |detail, temporal| Processing {
            treatment: Treatment::Light,
            detail,
            temporal,
        };
        for size in [(1280, 720), (1920, 1080)] {
            let layout = layout(size);
            let run = |processing| run(&device, size, processing, &frames, RAW_STRIDE);
            let natural = run(light(Detail::Natural, false));
            let auto = run(light(Detail::Auto, false));
            let smooth = run(light(Detail::Smooth, false));
            let sharp = run(light(Detail::Sharp, false));
            let temporal = run(light(Detail::Natural, true));
            let last = FRAMES - 1;
            let noise_of = |out: &[Vec<u8>], i: usize| flat_noise(&out[i], layout);
            let edge_of = |out: &[Vec<u8>]| edge_contrast(&out[0], layout);
            eprintln!(
                "{}x{}: flat-patch Y noise natural {:.3}, smooth {:.3}; temporal frame {last} \
                 {:.3} (natural {:.3}); edge contrast natural {:.2}, sharp {:.2}",
                size.0,
                size.1,
                noise_of(&natural, 0),
                noise_of(&smooth, 0),
                noise_of(&temporal, last),
                noise_of(&natural, last),
                edge_of(&natural),
                edge_of(&sharp)
            );
            // auto is natural on the light path.
            assert_eq!(auto, natural, "{size:?}: auto is not natural");
            // Every value changes the picture.
            assert_ne!(smooth[0], natural[0], "{size:?}: smooth");
            assert_ne!(sharp[0], natural[0], "{size:?}: sharp");
            assert_ne!(sharp[0], smooth[0], "{size:?}: sharp and smooth");
            assert_ne!(temporal[last], natural[last], "{size:?}: temporal");
            // The first frame seeds the history: no blend yet.
            assert_eq!(temporal[0], natural[0], "{size:?}: temporal frame 0");
            // And moves its metric.
            assert!(
                noise_of(&smooth, 0) < noise_of(&natural, 0),
                "{size:?}: smooth keeps the noise"
            );
            assert!(
                edge_of(&sharp) > edge_of(&natural),
                "{size:?}: sharp keeps the edge"
            );
            assert!(
                noise_of(&temporal, last) < noise_of(&natural, last),
                "{size:?}: temporal keeps the noise"
            );
        }
    }

    /// The capture's padded lines (the IPU6's bytesperline 4864 for 4820
    /// bytes of packed RAW10, and another padding) give the frames of the
    /// unpadded lines, byte for byte, on the GPU at both sizes for each
    /// detail value and the temporal blend, whatever the padding holds;
    /// and the CPU reference (the floor's, bit for bit with the kernels)
    /// on the padded frame gives those bytes too.
    #[test]
    fn padded_lines_give_the_same_frames_cpu_and_gpu() {
        use hyprnux_camera_stack_floor::cpu::{compare, reference, Raw};
        use hyprnux_camera_stack_floor::setup::tone_lut;
        use hyprnux_camera_stack_floor::ColourWords;

        if !intel_only() {
            return;
        }
        let instance = VulkanInstance::new().unwrap();
        let minor = super::super::intel_render_minor().unwrap();
        let device = ComputeDevice::open(&instance, minor).unwrap();
        let noise = FrameNoise::ov08x40().at(GAIN);
        let frames: Vec<Vec<u8>> = (0..FRAMES as u64)
            .map(|seed| noisy_frame(seed + 1, &noise))
            .collect();
        let pitches = [(4864u32, 0xffu8), (4832, 0x5a)];
        let light = |detail, temporal| Processing {
            treatment: Treatment::Light,
            detail,
            temporal,
        };
        for size in [(1280, 720), (1920, 1080)] {
            for processing in [
                light(Detail::Natural, false),
                light(Detail::Smooth, false),
                light(Detail::Sharp, false),
                light(Detail::Natural, true),
            ] {
                let want = run(&device, size, processing, &frames, RAW_STRIDE);
                for (stride, fill) in pitches {
                    let wide: Vec<Vec<u8>> =
                        frames.iter().map(|f| padded(f, stride, fill)).collect();
                    let got = run(&device, size, processing, &wide, stride);
                    assert!(
                        got == want,
                        "{size:?} {processing:?}: pitch {stride} gives other bytes"
                    );
                }
                if processing != light(Detail::Natural, false) {
                    continue;
                }
                // The CPU reference of the light path's natural frames: the
                // floor with the defect correction (an empty map) and the
                // frame's colour, the stream's tone table.
                let plan = LightPlan::new(
                    processing,
                    &ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap(),
                    layout(size),
                    true,
                )
                .unwrap();
                let colour = ColourWords::of_frame(plan.reduce, &FrameParams::default()).unwrap();
                for (stride, fill) in [(RAW_STRIDE, 0)].into_iter().chain(pitches) {
                    let geometry = Geometry::new(plan.reduce)
                        .unwrap()
                        .with_raw_stride(stride)
                        .unwrap();
                    let frame = padded(&frames[0], stride, fill);
                    let raw = Raw::with_stride(&frame, stride).unwrap();
                    let mut cpu = vec![0u8; geometry.output_bytes()];
                    reference(&raw, &geometry, &colour, &tone_lut(), &mut cpu);
                    let m = compare(&geometry, &want[0], &cpu);
                    eprintln!(
                        "{}x{} pitch {stride}: CPU against the GPU {} bytes, {} differ",
                        size.0, size.1, m.compared, m.differ
                    );
                    assert_eq!(m.differ, 0, "{size:?} pitch {stride}: {m:?}");
                }
            }
        }
    }

    /// A light pass's pipelines compiled on another thread while nothing
    /// else waits ([`KernelPass::prepare`], as a live rebuild does): the
    /// pass built after it finds every pipeline in the device's cache (the
    /// cache grows no more) and gives the bytes of the same pass compiled in
    /// place on a fresh device, at both sizes.
    #[test]
    fn pipelines_prepared_on_another_thread_build_the_same_pass() {
        use hyprnux_camera_stack_gpu::KernelPass;

        if !intel_only() {
            return;
        }
        let instance = VulkanInstance::new().unwrap();
        let minor = super::super::intel_render_minor().unwrap();
        let noise = FrameNoise::ov08x40().at(GAIN);
        let frames: Vec<Vec<u8>> = (0..FRAMES as u64)
            .map(|seed| noisy_frame(seed + 1, &noise))
            .collect();
        let processing = Processing {
            treatment: Treatment::Light,
            detail: Detail::Sharp,
            temporal: true,
        };
        let raw = ov08x40(Packing::Csi2Raw10, RAW_STRIDE).unwrap();
        for size in [(1280, 720), (1920, 1080)] {
            let want = {
                let fresh = ComputeDevice::open(&instance, minor).unwrap();
                run(&fresh, size, processing, &frames, RAW_STRIDE)
            };
            let device = ComputeDevice::open(&instance, minor).unwrap();
            let plan = LightPlan::new(processing, &raw, layout(size), true).unwrap();
            let (kernels, pass_layout) = plan.pipelines(1).unwrap();
            let empty = device.pipeline_cache_bytes();
            let started = std::time::Instant::now();
            std::thread::scope(|scope| {
                scope
                    .spawn(|| KernelPass::prepare(&device, &kernels, pass_layout))
                    .join()
            })
            .unwrap()
            .unwrap();
            let prepared_ms = started.elapsed().as_secs_f64() * 1e3;
            let cached = device.pipeline_cache_bytes();
            let got = run(&device, size, processing, &frames, RAW_STRIDE);
            let after = device.pipeline_cache_bytes();
            eprintln!(
                "{}x{}: {} pipelines prepared on another thread in {prepared_ms:.1} ms; the \
                 cache {empty} bytes, {cached} after, {after} after the pass",
                size.0,
                size.1,
                kernels.len()
            );
            assert!(cached > empty, "{size:?}: nothing cached");
            assert_eq!(after, cached, "{size:?}: the pass compiled again");
            assert!(got == want, "{size:?}: other bytes");
        }
    }
}
