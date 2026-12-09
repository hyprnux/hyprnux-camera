//! The floor's GPU pass: one compute dispatch per frame from the raw ring
//! slot to that slot's NV12 output, on [`KernelPass`].
//!
//! Buffers: the raw input per slot (imported, or owned and written by the
//! host), the NV12 output per slot (host-read, as the full ISP's), the tone
//! table (host-written, shared), and the ladder's statistics (the full
//! pipeline's slot, host-read, per slot, cleared after its header before
//! each dispatch that gathers them; the host writes the rest when it reads
//! the slot, [`crate::stats`]) and defect map
//! (host-written, shared); the temporal stage reads the previous slot's
//! output. Bindings a kernel does not use get a one-word buffer, so every
//! kernel shares one layout.
//!
//! A streaming pass ([`FloorPass::streaming`], the daemon's light path)
//! owns neither inputs nor outputs: each slot names an imported input and
//! an imported output (the consumer's buffer, written and never read back)
//! before its frame, and the caller picks each frame's variant
//! ([`FloorPass::submit_variant`]). Its temporal stage reads a private
//! history instead of a past output: one device buffer of the output's
//! size that every dispatch writes after its blend ([`flag::HISTORY`]),
//! cleared before the pass's first frame (a black past, as the owned
//! pass's first frame).

use hyprnux_camera_stack_gpu::{
    Binding, BufferId, BufferMemory, BufferSpec, ComputeDevice, GpuError, ImportedBuffer, InFlight,
    Kernel, KernelCompletion, KernelPass, OwnedBytes, PassLayout, Step,
};
use hyprnux_camera_stack_isp::{FrameParams, NoiseAtGain, SlotError, StatsSlot, ToneCurve};

use crate::abi::{binding, flag, push, stage, stats, Variant};
use crate::kernels;
use crate::ladder::luma_noise;
use crate::quad_gain::{self, QuadTable};
use crate::setup::{
    push_words, tone_lut, tone_lut_of, ColourWords, Geometry, SetupError, RAW_STRIDE,
};
use crate::stats::{finish, SlotTemplate, Stamp};

#[derive(Debug, thiserror::Error)]
pub enum FloorError {
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Setup(#[from] SetupError),
    #[error(transparent)]
    Slot(#[from] SlotError),
    #[error("no kernel {0} in this build")]
    NoKernel(String),
    #[error("{0}")]
    Refused(&'static str),
}

/// Where the raw frames come from.
pub enum Inputs<'p, 'd> {
    /// The pass owns one host-written buffer per slot.
    Owned { slots: usize },
    /// One imported buffer per slot (the bench's ring).
    Imported(&'p [ImportedBuffer<'d>]),
}

/// The ladder's buffer sizes in words (0: a one-word stand-in). The
/// statistics slot's size is the stream's ([`SlotTemplate`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Extras {
    pub defect_words: usize,
}

/// The frame a slot's statistics belong to.
#[derive(Debug, Clone, Copy)]
struct StatsFrame {
    stamp: Stamp,
    /// Its kernel corrects the map's defects (the static counter).
    dpc: bool,
}

/// The kernel of `variant` in this build.
pub fn kernel(variant: &Variant) -> Result<Kernel, FloorError> {
    let name = variant.name();
    kernels::ALL
        .iter()
        .find(|k| k.name == name)
        .copied()
        .ok_or(FloorError::NoKernel(name))
}

pub struct FloorPass<'p, 'd> {
    pass: KernelPass<'p, 'd>,
    geometry: Geometry,
    colour: ColourWords,
    tone: Vec<u32>,
    lut: BufferId,
    groups: [u32; 3],
    kernels: Vec<Variant>,
    raw: Vec<BufferId>,
    outputs: Vec<BufferId>,
    stats: Vec<BufferId>,
    template: SlotTemplate,
    /// Per slot, the last frame's when it gathered statistics.
    stats_frames: Vec<Option<StatsFrame>>,
    defects: BufferId,
    defect_pixels: u32,
    /// The map's samples inside the window.
    static_samples: u32,
    noise: (f32, f32),
    slots: usize,
    /// The quad gain table's word offset in `lut` (after the tone), or 0
    /// while no table is set ([`crate::quad_gain`]).
    quad_gain: u32,
    /// A streaming pass's own state (`None`: the pass owns its outputs).
    streaming: Option<Streaming<'p, 'd>>,
}

/// What a streaming pass keeps per slot and for its history.
struct Streaming<'p, 'd> {
    inputs: Vec<Option<&'p ImportedBuffer<'d>>>,
    outputs: Vec<Option<&'p ImportedBuffer<'d>>>,
    /// The private history (temporal variants), or a one-word stand-in.
    previous: BufferId,
    /// The history's words, 0 without one.
    history_words: usize,
    /// The history was cleared (its first submission's program does it).
    history_cleared: bool,
}

/// The checks and the pipeline every pass starts from: the variants' one
/// reduction and shape, its geometry over raw lines `raw_stride` bytes
/// apart, statistics slot and bench colour.
fn open<'p, 'd>(
    device: &'d ComputeDevice<'d>,
    variants: &[Variant],
    slots: usize,
    raw_stride: u32,
) -> Result<
    (
        KernelPass<'p, 'd>,
        Variant,
        Geometry,
        SlotTemplate,
        ColourWords,
    ),
    FloorError,
> {
    let (compiled, layout) = FloorPass::pipelines(variants, slots)?;
    let first = variants[0];
    let geometry = Geometry::new(first.reduce)?.with_raw_stride(raw_stride)?;
    let template = SlotTemplate::new(&geometry);
    let colour = ColourWords::bench(first.reduce)?;
    let pass = KernelPass::with_kernels(device, &compiled, layout)?;
    Ok((pass, first, geometry, template, colour))
}

/// A buffer of `words` (a one-word stand-in for 0), not clearable.
fn word(words: usize, memory: BufferMemory) -> BufferSpec {
    BufferSpec {
        words: words.max(1),
        memory,
        clearable: false,
    }
}

impl<'p, 'd> FloorPass<'p, 'd> {
    /// The kernels and the layout a pass of `variants` over a ring of
    /// `slots` creates its pipelines from (the variants all of one
    /// reduction and shape), with no GPU work: what [`KernelPass::prepare`]
    /// compiles into the device's pipeline cache ahead of the pass (a live
    /// rebuild compiles off the thread that builds it).
    pub fn pipelines(
        variants: &[Variant],
        slots: usize,
    ) -> Result<(Vec<Kernel>, PassLayout), FloorError> {
        let first = *variants
            .first()
            .ok_or(FloorError::Refused("a pass without a variant"))?;
        if variants
            .iter()
            .any(|v| v.reduce != first.reduce || v.wg != first.wg || v.halo() != first.halo())
        {
            return Err(FloorError::Refused(
                "variants of different reductions or shapes",
            ));
        }
        let compiled = variants.iter().map(kernel).collect::<Result<Vec<_>, _>>()?;
        let layout = PassLayout {
            bindings: binding::COUNT,
            push_constant_words: push::WORDS,
            slots,
            subgroup_size: None,
            subgroup_arithmetic: variants.iter().any(Variant::subgroups),
            subgroup_shuffle: false,
            stage_stamps: 0,
        };
        Ok((compiled, layout))
    }

    /// A pass running `variants` (frame n runs variant n mod their count;
    /// all of one reduction and workgroup shape) over `inputs`.
    pub fn new(
        device: &'d ComputeDevice<'d>,
        variants: &[Variant],
        inputs: Inputs<'p, 'd>,
        extras: Extras,
    ) -> Result<FloorPass<'p, 'd>, FloorError> {
        let slots = match &inputs {
            Inputs::Owned { slots } => *slots,
            Inputs::Imported(buffers) => buffers.len(),
        };
        let (mut pass, first, geometry, template, colour) =
            open(device, variants, slots, RAW_STRIDE)?;
        let any = |bit| variants.iter().any(|v| v.has(bit));
        let stats_words = if any(stage::STATS) {
            template.words()
        } else {
            0
        };
        let mut raw = Vec::new();
        if let Inputs::Owned { slots } = inputs {
            for _ in 0..slots {
                raw.push(pass.add_buffer(word(
                    geometry.raw_bytes().div_ceil(4),
                    BufferMemory::HostWrite,
                ))?);
            }
        }
        let tone = tone_lut();
        let lut = pass.add_buffer(word(tone.len() + quad_gain::WORDS, BufferMemory::HostWrite))?;
        pass.write(lut, 0, &tone)?;
        let defects = pass.add_buffer(word(extras.defect_words, BufferMemory::HostWrite))?;
        let output_words = geometry.output_bytes().div_ceil(4);
        let mut outputs = Vec::with_capacity(slots);
        let mut stats = Vec::with_capacity(slots);
        for _ in 0..slots {
            let output = pass.add_buffer(word(output_words, BufferMemory::HostRead))?;
            if any(stage::TEMPORAL) {
                // The first frame blends with a black past, the reference's.
                pass.write(output, 0, &vec![0u32; output_words])?;
            }
            outputs.push(output);
            stats.push(pass.add_buffer(BufferSpec {
                clearable: any(stage::STATS),
                ..word(stats_words, BufferMemory::HostRead)
            })?);
        }
        for slot in 0..slots {
            let input = match &inputs {
                Inputs::Owned { .. } => Binding::Owned(raw[slot]),
                Inputs::Imported(buffers) => Binding::Imported(&buffers[slot]),
            };
            pass.bind(
                slot,
                &[
                    input,
                    Binding::Owned(outputs[slot]),
                    Binding::Owned(lut),
                    Binding::Owned(stats[slot]),
                    Binding::Owned(defects),
                    Binding::Owned(outputs[(slot + slots - 1) % slots]),
                ],
            )?;
        }
        let (bx, by) = geometry.blocks();
        let (ix, iy) = first.interior();
        let groups = [bx.div_ceil(ix), by.div_ceil(iy), 1];
        Ok(FloorPass {
            pass,
            geometry,
            colour,
            tone,
            lut,
            groups,
            kernels: variants.to_vec(),
            raw,
            outputs,
            stats,
            template,
            stats_frames: vec![None; slots],
            defects,
            defect_pixels: 0,
            static_samples: 0,
            noise: (0.0, 0.0),
            slots,
            quad_gain: 0,
            streaming: None,
        })
    }

    /// A streaming pass of `slots` slots running `variants` (all of one
    /// reduction and workgroup shape; the caller picks each frame's,
    /// [`FloorPass::submit_variant`]) over raw lines `raw_stride` bytes
    /// apart (the capture's bytesperline, [`Geometry::with_raw_stride`]):
    /// no input or output of its own, each slot named by
    /// [`FloorPass::bind_input`] and [`FloorPass::bind_output`]; with a
    /// temporal variant, the private history (see the module
    /// documentation).
    pub fn streaming(
        device: &'d ComputeDevice<'d>,
        variants: &[Variant],
        slots: usize,
        extras: Extras,
        raw_stride: u32,
    ) -> Result<FloorPass<'p, 'd>, FloorError> {
        let (mut pass, first, geometry, template, colour) =
            open(device, variants, slots, raw_stride)?;
        let any = |bit| variants.iter().any(|v| v.has(bit));
        let stats_words = if any(stage::STATS) {
            template.words()
        } else {
            0
        };
        let tone = tone_lut();
        let lut = pass.add_buffer(word(tone.len() + quad_gain::WORDS, BufferMemory::HostWrite))?;
        pass.write(lut, 0, &tone)?;
        let defects = pass.add_buffer(word(extras.defect_words, BufferMemory::HostWrite))?;
        let history_words = if any(stage::TEMPORAL) {
            geometry.output_bytes().div_ceil(4)
        } else {
            0
        };
        let previous = if history_words > 0 {
            pass.add_buffer(BufferSpec {
                words: history_words,
                memory: BufferMemory::Device,
                clearable: true,
            })?
        } else {
            pass.add_buffer(word(0, BufferMemory::HostWrite))?
        };
        let mut stats = Vec::with_capacity(slots);
        for _ in 0..slots {
            stats.push(pass.add_buffer(BufferSpec {
                clearable: any(stage::STATS),
                ..word(stats_words, BufferMemory::HostRead)
            })?);
        }
        let (bx, by) = geometry.blocks();
        let (ix, iy) = first.interior();
        let groups = [bx.div_ceil(ix), by.div_ceil(iy), 1];
        Ok(FloorPass {
            pass,
            geometry,
            colour,
            tone,
            lut,
            groups,
            kernels: variants.to_vec(),
            raw: Vec::new(),
            outputs: Vec::new(),
            stats,
            template,
            stats_frames: vec![None; slots],
            defects,
            defect_pixels: 0,
            static_samples: 0,
            noise: (0.0, 0.0),
            slots,
            quad_gain: 0,
            streaming: Some(Streaming {
                inputs: vec![None; slots],
                outputs: vec![None; slots],
                previous,
                history_words,
                history_cleared: false,
            }),
        })
    }

    /// Names `slot`'s input on a streaming pass: an import of at least one
    /// frame of the pass's raw lines ([`Geometry::raw_bytes`]). The slot's
    /// frames read it from the next submission on.
    pub fn bind_input(
        &mut self,
        slot: usize,
        input: &'p ImportedBuffer<'d>,
    ) -> Result<(), FloorError> {
        if input.size() < self.geometry.raw_bytes() as u64 {
            return Err(FloorError::Refused("an input smaller than a packed frame"));
        }
        let streaming = self
            .streaming
            .as_mut()
            .ok_or(FloorError::Refused("an input bound on a pass with its own"))?;
        *streaming
            .inputs
            .get_mut(slot)
            .ok_or(FloorError::Refused("no such slot"))? = Some(input);
        self.bind_slot(slot)
    }

    /// Names the buffer `slot`'s frames are written into on a streaming
    /// pass: an import (never a read-only one) of at least the output's
    /// whole words, owned by the consumer; only the output's words are
    /// written, and the pass never reads it.
    pub fn bind_output(
        &mut self,
        slot: usize,
        output: &'p ImportedBuffer<'d>,
    ) -> Result<(), FloorError> {
        if output.read_only() {
            return Err(FloorError::Refused("a read-only output"));
        }
        let want = self.geometry.output_bytes().div_ceil(4) as u64 * 4;
        if output.size() < want {
            return Err(FloorError::Refused("an output smaller than the frame"));
        }
        let streaming = self.streaming.as_mut().ok_or(FloorError::Refused(
            "an output bound on a pass with its own",
        ))?;
        *streaming
            .outputs
            .get_mut(slot)
            .ok_or(FloorError::Refused("no such slot"))? = Some(output);
        self.bind_slot(slot)
    }

    /// Writes a streaming slot's descriptors once it has an input and an
    /// output.
    fn bind_slot(&mut self, slot: usize) -> Result<(), FloorError> {
        let Some(streaming) = &self.streaming else {
            return Ok(());
        };
        let input = streaming.inputs.get(slot).copied().flatten();
        let output = streaming.outputs.get(slot).copied().flatten();
        let (Some(input), Some(output)) = (input, output) else {
            return Ok(());
        };
        let stats = *self
            .stats
            .get(slot)
            .ok_or(FloorError::Refused("no such slot"))?;
        self.pass.bind(
            slot,
            &[
                Binding::Imported(input),
                Binding::Imported(output),
                Binding::Owned(self.lut),
                Binding::Owned(stats),
                Binding::Owned(self.defects),
                Binding::Owned(streaming.previous),
            ],
        )?;
        Ok(())
    }

    /// The pass's variants, in the order [`FloorPass::submit_variant`]
    /// takes them.
    pub fn variants(&self) -> &[Variant] {
        &self.kernels
    }

    pub fn geometry(&self) -> &Geometry {
        &self.geometry
    }

    pub fn colour(&self) -> &ColourWords {
        &self.colour
    }

    /// The tone table the kernels read ([`tone_lut_of`]).
    pub fn tone(&self) -> &[u32] {
        &self.tone
    }

    pub fn slots(&self) -> usize {
        self.slots
    }

    pub fn groups(&self) -> [u32; 3] {
        self.groups
    }

    pub fn owned_bytes(&self) -> OwnedBytes {
        self.pass.owned_bytes()
    }

    /// Writes a packed frame into an owned input slot.
    pub fn write_raw(&self, slot: usize, bytes: &[u8]) -> Result<(), FloorError> {
        let id = *self
            .raw
            .get(slot)
            .ok_or(FloorError::Refused("no owned input for this slot"))?;
        let words: Vec<u32> = bytes
            .chunks(4)
            .map(|c| {
                let mut w = [0u8; 4];
                w[..c.len()].copy_from_slice(c);
                u32::from_le_bytes(w)
            })
            .collect();
        Ok(self.pass.write(id, 0, &words)?)
    }

    /// Writes the defect buffer ([`crate::DefectMap::buffer`]): its words
    /// and where its pixel bits start.
    pub fn write_defects(&mut self, words: &[u32], pixels: u32) -> Result<(), FloorError> {
        let bits = words.get(pixels as usize..).ok_or(FloorError::Refused(
            "the defect pixels start beyond the buffer",
        ))?;
        self.pass.write(self.defects, 0, words)?;
        self.defect_pixels = pixels;
        self.static_samples = self.template.static_in_window(bits);
        Ok(())
    }

    /// Sets the denoise's luma noise model (σ² = a·level + b).
    pub fn set_noise(&mut self, noise: (f32, f32)) {
        self.noise = noise;
    }

    /// Sets the denoise's noise from the sensor's model at the frame's
    /// gain (`NoiseModel::for_gain`, the full pipeline's): its luma model
    /// for the pass's reduction ([`luma_noise`]). Two push words: call it
    /// for every frame whose gain moved.
    pub fn set_sensor_noise(&mut self, noise: &NoiseAtGain) {
        self.noise = luma_noise(self.geometry.reduce, (noise.a, noise.b));
    }

    /// Sets the colour words of the frames submitted from now on: white
    /// balance `wb` (R, Gr, Gb, B) then `ccm`, for the pass's reduction (the
    /// bench's colour until then).
    pub fn set_colour(&mut self, wb: [f64; 4], ccm: [[f64; 3]; 3]) -> Result<(), FloorError> {
        self.colour = ColourWords::new(self.geometry.reduce, wb, ccm)?;
        Ok(())
    }

    /// Sets the colour of the frames submitted from now on from the
    /// frame's parameters, the full pipeline's ([`ColourWords::of_frame`]).
    pub fn set_frame_colour(&mut self, frame: &FrameParams) -> Result<(), FloorError> {
        self.colour = ColourWords::of_frame(self.geometry.reduce, frame)?;
        Ok(())
    }

    /// Rewrites the tone table from `curve`, the full pipeline's
    /// ([`tone_lut_of`]); the table is shared by every slot, so call it
    /// between frames, with no frame in flight. An unchanged table is not
    /// written again.
    pub fn set_tone(&mut self, curve: &ToneCurve) -> Result<(), FloorError> {
        let tone = tone_lut_of(curve);
        if tone != self.tone {
            self.pass.write(self.lut, 0, &tone)?;
            self.tone = tone;
        }
        Ok(())
    }

    /// Sets the quad gain table of the frames submitted from now on, or
    /// turns the stage off (`None`); like the tone, call it between frames.
    pub fn set_quad_gain(&mut self, table: Option<&QuadTable>) -> Result<(), FloorError> {
        self.quad_gain = match table {
            Some(table) => {
                let at = u32::try_from(self.tone.len())
                    .map_err(|_| FloorError::Refused("a tone table beyond 2^32 words"))?;
                self.pass.write(self.lut, self.tone.len(), table.words())?;
                at
            }
            None => 0,
        };
        Ok(())
    }

    /// The variant frame `frame` runs.
    pub fn variant_of(&self, frame: u32) -> Variant {
        self.kernels[frame as usize % self.kernels.len()]
    }

    /// Submits frame `frame` from `slot`, its timestamp 0
    /// ([`FloorPass::submit_at`]).
    pub fn submit(&mut self, slot: usize, frame: u32) -> Result<InFlight, FloorError> {
        self.submit_at(slot, frame, 0)
    }

    /// Submits frame `frame` from `slot`: its variant's one dispatch (after
    /// the clear of the slot's statistics when the variant gathers them,
    /// and behind the previous frame's writes when it blends with them).
    /// The statistics' header gives `frame` and `timestamp_ns`.
    pub fn submit_at(
        &mut self,
        slot: usize,
        frame: u32,
        timestamp_ns: u64,
    ) -> Result<InFlight, FloorError> {
        let index = frame as usize % self.kernels.len();
        self.submit_variant(slot, index, frame, timestamp_ns)
    }

    /// Submits frame `frame` from `slot` with variant `index` of the pass's
    /// ([`FloorPass::variants`]), as [`FloorPass::submit_at`] does. On a
    /// streaming pass with a history, every dispatch writes it, behind the
    /// previous frame's writes; the first one clears it before.
    pub fn submit_variant(
        &mut self,
        slot: usize,
        index: usize,
        frame: u32,
        timestamp_ns: u64,
    ) -> Result<InFlight, FloorError> {
        if slot >= self.slots {
            return Err(FloorError::Refused("no such slot"));
        }
        let variant = *self
            .kernels
            .get(index)
            .ok_or(FloorError::Refused("no such variant"))?;
        let history = self
            .streaming
            .as_ref()
            .filter(|s| s.history_words > 0)
            .map(|s| (s.previous, s.history_words, s.history_cleared));
        let flags = if history.is_some() { flag::HISTORY } else { 0 };
        let mut push = push_words(&self.geometry, &self.colour, frame, flags);
        push[push::DEFECT_PIXELS] = self.defect_pixels;
        push[push::NOISE_A] = self.noise.0.to_bits();
        push[push::NOISE_B] = self.noise.1.to_bits();
        push[quad_gain::PUSH_WORD] = self.quad_gain;
        let mut program = Vec::with_capacity(5);
        if let Some((buffer, words, false)) = history {
            // A black past for the pass's first frame, the reference's.
            program.push(Step::Clear {
                buffer,
                first: 0,
                words: words as u64,
                value: 0,
            });
        }
        if variant.has(stage::TEMPORAL) || history.is_some() {
            program.push(Step::Barrier);
        }
        let gathers = variant.has(stage::STATS);
        if gathers {
            let header = u64::from(stats::HEADER);
            program.push(Step::Clear {
                buffer: self.stats[slot],
                first: header,
                words: self.template.words() as u64 - header,
                value: 0,
            });
        }
        program.push(Step::Kernel(index));
        program.push(Step::Dispatch {
            push,
            groups: self.groups,
        });
        let in_flight = self.pass.submit(slot, &program)?;
        if let Some(streaming) = self.streaming.as_mut() {
            streaming.history_cleared = true;
        }
        self.stats_frames[slot] = gathers.then_some(StatsFrame {
            stamp: Stamp {
                frame_index: frame,
                timestamp_ns,
            },
            dpc: variant.has(stage::DPC),
        });
        Ok(in_flight)
    }

    pub fn complete(&mut self, in_flight: InFlight) -> Result<KernelCompletion, FloorError> {
        Ok(self.pass.complete(in_flight)?)
    }

    /// `slot`'s NV12 output bytes into `out` (resized to the layout's size).
    pub fn read_output(&self, slot: usize, out: &mut Vec<u8>) -> Result<(), FloorError> {
        let id = *self
            .outputs
            .get(slot)
            .ok_or(FloorError::Refused("no such slot"))?;
        let mut words = vec![0u32; self.geometry.output_bytes().div_ceil(4)];
        self.pass.read(id, 0, &mut words)?;
        out.clear();
        out.extend(words.iter().flat_map(|w| w.to_le_bytes()));
        out.truncate(self.geometry.output_bytes());
        Ok(())
    }

    /// Output rows `first..end` of `slot` (and their chroma rows) into the
    /// same bytes of `out`, a buffer of the layout's size: a band check
    /// reads only what it compares.
    pub fn read_rows(
        &self,
        slot: usize,
        first: u32,
        end: u32,
        out: &mut [u8],
    ) -> Result<(), FloorError> {
        let id = *self
            .outputs
            .get(slot)
            .ok_or(FloorError::Refused("no such slot"))?;
        let mut words = Vec::new();
        for (p, plane) in self.geometry.output.planes().iter().enumerate() {
            let (a, b) = if p == 0 {
                (first, end)
            } else {
                (first / 2, end.div_ceil(2))
            };
            let b = b.min(plane.rows);
            if a >= b {
                continue;
            }
            let start = plane.offset as usize + a as usize * plane.stride as usize;
            let len = (b - a) as usize * plane.stride as usize;
            let dst = out
                .get_mut(start..start + len)
                .ok_or(FloorError::Refused("a band beyond the output"))?;
            words.resize(len / 4, 0);
            self.pass.read(id, start / 4, &mut words)?;
            for (chunk, w) in dst.as_chunks_mut::<4>().0.iter_mut().zip(&words) {
                *chunk = w.to_le_bytes();
            }
        }
        Ok(())
    }

    /// A statistics slot of the stream's shape, to read frames into.
    pub fn stats_slot(&self) -> StatsSlot {
        self.template.slot()
    }

    /// The statistics of `slot`'s last frame into `out` (a
    /// [`FloorPass::stats_slot`]), the full pipeline's slot complete: false,
    /// `out` untouched, when that frame gathered none.
    pub fn read_stats(&self, slot: usize, out: &mut StatsSlot) -> Result<bool, FloorError> {
        let id = *self
            .stats
            .get(slot)
            .ok_or(FloorError::Refused("no such slot"))?;
        let Some(frame) = self.stats_frames.get(slot).copied().flatten() else {
            return Ok(false);
        };
        if out.shape() != self.template.shape() {
            return Err(FloorError::Refused("a statistics slot of another shape"));
        }
        let static_samples = if frame.dpc { self.static_samples } else { 0 };
        out.refill(|words: &mut [u32]| -> Result<(), FloorError> {
            let header = stats::HEADER as usize;
            self.pass.read(id, header, &mut words[header..])?;
            self.template.complete(words, frame.stamp, static_samples);
            Ok(())
        })?;
        finish(out);
        Ok(true)
    }
}
