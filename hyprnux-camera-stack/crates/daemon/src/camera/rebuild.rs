//! The stream's structure and its live rebuild (TREATMENT.md step 12,
//! PARITY.md C.3 option (ii)).
//!
//! The structure is what a stream's GPU work is built on: the processing
//! (`treatment`, `detail`, `temporal`: the light path or the full pipeline,
//! [`super::light`]; `temporal` is T on the light path and S6 on the full
//! pipeline, whose off kernel records the state without blending), the
//! reduction (`reduction`: the planner's mode, as a preference, the full
//! pipeline's, [`IspShape::new`]), and the sensor file's per-sensor
//! levels: its black level, its noise point and its quad field. A black
//! level and a noise point equal to the shipped sensor file's keep the
//! bench's raw layout and noise model, today's tables bit for bit; another
//! black level is the raw layout's (the full pipeline's: the light path
//! takes black 64 only and leaves such a stream to the full pipeline),
//! another noise point scales the model ([`FrameNoise::of_point`], both
//! paths), the quad field tunes the full pipeline's ([`QuadPath`]).
//!
//! `treatment = "light"` on an NV12 stream the light path does not serve, up
//! to 1080p, plans the economy profile
//! ([`hyprnux_camera_stack_route::runs_economy`]): the full pipeline with
//! the light path's stages ([`super::look::economy_controls`]) and the
//! automatic reduction, `reduction` ignored. A stream that is not NV12, or
//! above 1080p, runs the full treatment with all the settings. Under the
//! light path and the economy profile, `detail` is raised by the gain
//! ([`follow_gain`]); the full pipeline's smoothing follows the gain per
//! frame, with no rebuild.
//!
//! The choice of the path, the layout, the noise and the journal's notes
//! are made on the CPU by the route crate ([`route`], called by
//! [`Builder::plan`]); this file builds the GPU pass from the [`Planned`].
//!
//! The start builds the stream's pass from its structure
//! ([`Builder::plan`], [`Builder::build`]). A change while the stream runs
//! rebuilds it live, at frame boundaries, with no timer:
//! - at the W1 after the reload, the new pass is planned; when it runs what
//!   the running one runs ([`Runs`]: `detail` under the full pipeline,
//!   `auto` and `natural` on the light path, `reduction` under the light
//!   path, a `reduction` the planner already takes), nothing is built;
//!   else its pipelines are compiled on another thread ([`Preparing`]: the
//!   driver's compilation, most of a build on a cold shader cache) while
//!   the running pass serves frames, and at the first W1 after, it is
//!   built beside the running pass on the loop thread (a pass holds host
//!   mappings that cross no thread), its pipelines found in the device's
//!   cache; both times on the journal line;
//! - the frame on the GPU, if any, finishes on the old pass; the old pass
//!   is released at that frame's W2, once its statistics are read, and the
//!   next frame submitted runs on the new one
//!   ([`super::frame::FramePath::swap_pending`]);
//! - the new pass starts as a stream's: its tone table written before its
//!   first frame, the learnt defect map in it, its temporal history seeded
//!   by its first frame (the full pipeline's state invalid, the light
//!   path's history cleared: no blend on that frame, never a black or an
//!   old past); no warm-up run, so the relay's buffers are written by
//!   frames only;
//! - a build that fails keeps the running pass, with one journal line.
//!
//! [`Switches`] keeps the rebuilds' cost for the stream's report: their
//! GPU allocations (outside G5's steady count), the switch peak (both
//! passes held), the build and compile times and the pipeline cache's
//! size.

use std::thread::{Scope, ScopedJoinHandle};
use std::time::Instant;

use hyprnux_camera_stack_gpu::{
    ComputeDevice, ImportedBuffer, Kernel, KernelPass, LedgerSnapshot, PassLayout,
};
use hyprnux_camera_stack_isp::{
    DefectMap, DefectThresholds, GainGrid, HistogramBins, IspPass, IspStream, RawLayout,
    SensorConfig, SensorTables, RING_SLOTS,
};
use hyprnux_camera_stack_proto::Layout;
use hyprnux_camera_stack_route::{effective_detail, route, IspShape, LightPlan, Stream};
pub use hyprnux_camera_stack_route::{Runs, Structure};
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::settings::Treatment;

use super::frame::FramePath;
use super::light::{Engine, LightPass, LightPipelines};
use super::noise::FrameNoise;
use super::quad::QuadPath;
use super::Live;

/// A structure planned for the stream: the CPU's part, no GPU work.
pub struct Planned {
    pub runs: Runs,
    pub raw: RawLayout,
    /// The full pipeline's shape (its plan, tables and front); the light
    /// path's transfer and output size too.
    pub shape: IspShape,
    pub light: Option<LightPlan>,
    pub noise: FrameNoise,
    pub thresholds: DefectThresholds,
    pub sensor: SensorDescription,
    /// The journal's words: the processing line, then the reduction's note
    /// when it has one.
    pub notes: Vec<String>,
}

/// A pass built from a [`Planned`].
pub struct Built<'p, 'd> {
    pub engine: Engine<'p, 'd>,
    pub quad: Option<QuadPath>,
    pub noise: FrameNoise,
    pub runs: Runs,
    /// The pass in the journal's words.
    pub name: String,
    /// The GPU allocations the pass holds (the ledger's live count it
    /// added): the level a stream's GPU memory is judged against.
    pub allocations: u64,
}

/// What every pass of one stream is built with.
pub struct Builder<'p, 'd> {
    pub device: &'d ComputeDevice<'d>,
    /// The capture's raw layout with the shipped file's levels
    /// ([`hyprnux_camera_stack_route::stream_layout`]).
    pub raw: RawLayout,
    /// The relay's layout.
    pub layout: Layout,
    pub period_ns: u64,
    /// The shipped sensor file: levels equal to its keep today's tables.
    pub shipped: SensorDescription,
    /// L1: the staging import every slot reads (L0a binds each frame's).
    pub staging: Option<&'p ImportedBuffer<'d>>,
    pub grid: &'p GainGrid,
    pub bins: HistogramBins,
    /// `--check-exact`: the full pipeline's state host-visible.
    pub host_state: bool,
}

impl<'p, 'd> Builder<'p, 'd> {
    /// The pass `structure` asks for, planned on the CPU.
    pub fn plan(&self, structure: &Structure) -> Result<Planned, String> {
        // The choice of the path (the light path, the economy profile or the
        // full pipeline), its layout, noise and notes are the route crate's,
        // made on the CPU: this builds the GPU pass from them.
        let routed = route(
            structure,
            &Stream {
                raw: &self.raw,
                layout: self.layout,
                period_ns: self.period_ns,
                shipped: &self.shipped,
            },
        )?;
        Ok(Planned {
            runs: routed.runs,
            raw: routed.raw,
            shape: routed.shape,
            light: routed.light,
            noise: routed.noise,
            thresholds: routed.thresholds,
            sensor: structure.sensor.clone(),
            notes: routed.notes,
        })
    }

    /// The full pipeline's stream of `planned`, the defect map `map` in it.
    fn isp_stream<'a>(&self, planned: &'a Planned, map: &'a DefectMap) -> IspStream<'a> {
        IspStream {
            layout: &planned.raw,
            plan: &planned.shape.plan,
            tables: &planned.shape.tables,
            sensor: SensorConfig::default(),
            static_map: Some(map),
            bands: 1,
            host_state: self.host_state,
        }
    }

    /// The kernels and the layout the pass of `planned` creates its
    /// pipelines from ([`Self::build`]), with no GPU work: what
    /// [`Preparing`] compiles off the loop thread.
    pub fn pipelines(
        &self,
        planned: &Planned,
        map: &DefectMap,
    ) -> Result<(Vec<Kernel>, PassLayout), String> {
        match &planned.light {
            Some(plan) => plan.pipelines(RING_SLOTS),
            None => IspPass::pipelines(&self.isp_stream(planned, map))
                .map_err(|e| format!("the ISP pass: {e}")),
        }
    }

    /// The pass of `planned`, the defect map `map` in it: its tables
    /// written and (L1) its input bound in every slot.
    pub fn build(&self, planned: &Planned, map: &DefectMap) -> Result<Built<'p, 'd>, String> {
        let live_before = self.device.ledger().owned_live;
        let transfer = planned.shape.config.colorimetry.transfer;
        let mut engine = match &planned.light {
            Some(plan) => Engine::Light(Box::new(
                LightPass::new(self.device, plan.clone(), RING_SLOTS, map, transfer)
                    .map_err(|e| format!("the light path: {e}"))?,
            )),
            None => Engine::Full(Box::new(
                IspPass::with_bound_outputs(self.device, &self.isp_stream(planned, map))
                    .map_err(|e| format!("the ISP pass: {e}"))?,
            )),
        };
        let tables = SensorTables {
            grid: self.grid,
            thresholds: &planned.thresholds,
            bins: &self.bins,
        };
        for slot in 0..RING_SLOTS {
            let written = match engine.full_mut() {
                Some(full) => full.write_tables(slot, &tables).map_err(|e| e.to_string()),
                None => Ok(()),
            };
            written
                .and_then(|()| match self.staging {
                    Some(import) => engine.bind_input(slot, import),
                    None => Ok(()),
                })
                .map_err(|e| format!("the GPU pass slot {slot}: {e}"))?;
        }
        let (quad, name) = match &engine {
            Engine::Light(light) => (
                None,
                format!("light path ({})", light.plan().reduce.label()),
            ),
            Engine::Full(full) => (
                QuadPath::new(
                    &planned.raw,
                    &planned.shape.plan,
                    full.front(),
                    &planned.sensor,
                    self.grid,
                )?,
                format!("{:?} front", full.front()),
            ),
        };
        Ok(Built {
            engine,
            quad,
            noise: planned.noise.clone(),
            runs: planned.runs.clone(),
            name,
            allocations: self.device.ledger().owned_live.saturating_sub(live_before),
        })
    }
}

/// At a W1: the detail floor the gain imposes moved since the planner was
/// last asked (the loops hold it a few frames before it moves).
/// Under `treatment = "light"` the new floor is a structure change like a
/// change of `detail`: the light path's pass is rebuilt live
/// ([`super::rebuild_live`]), one journal line with the pass's processing
/// line, which names the detail and says the gain imposes it. The economy
/// profile has no pass to rebuild (its frames carry the detail in
/// [`super::loops::Tuning::economy`]): the line alone. The full pipeline
/// ignores the floor (its smoothing follows the gain by value, per frame);
/// a floor that leaves the detail in force as it is builds nothing.
pub(super) fn follow_gain<'s, 'p, 'd: 's>(
    path: &mut FramePath<'p, 'd>,
    builder: &Builder<'p, 'd>,
    live: &mut Live,
    (scope, preparing): (&'s Scope<'s, '_>, &mut Option<Preparing<'s>>),
) {
    let floor = live.loops.floor();
    let before = path.floor_asked();
    if floor == before {
        return;
    }
    path.ask_floor(floor);
    let structure =
        Structure::of(&live.in_force.effective.settings, &live.in_force.sensor).at_floor(floor);
    let processing = structure.processing;
    if processing.treatment != Treatment::Light
        || effective_detail(processing.detail, before) == effective_detail(processing.detail, floor)
    {
        return;
    }
    match builder.plan(&structure) {
        // Not the light path, not the economy profile: the full treatment
        // runs with the settings, whatever the floor.
        Ok(planned) if planned.light.is_none() && !planned.runs.economy() => {}
        Ok(planned) if planned.runs.economy() => {
            let line = planned.notes.first().map_or("", String::as_str);
            note!(
                "camera stream {}: the gain moved the detail floor; the economy profile follows \
                 from the next frame; {line}",
                live.number
            );
        }
        _ => super::rebuild_live(
            path,
            builder,
            &structure,
            &["the gain's detail floor"],
            live,
            (scope, preparing),
        ),
    }
}

/// A pass a structure change asks for, wanted once its pipelines compile.
pub struct Wanted {
    pub planned: Planned,
    /// What changed, in the journal's words.
    pub what: String,
    /// A pass built for an earlier change was released unused for it.
    pub released: bool,
}

/// The pipelines of a pass planned while the stream runs, compiled on a
/// thread of the stream's scope ([`KernelPass::prepare`] into the device's
/// pipeline cache) while the running pass serves frames: on a cold shader
/// cache the driver's compilation is most of a build (hundreds of ms to
/// seconds), and on the loop thread no frame is served meanwhile. The pass
/// is then built on the loop thread at a W1 (its pipelines found in the
/// cache) and takes over at the frame boundary after. One thread at a time:
/// a change while it runs replaces the pass wanted, compiled after it when
/// it runs something else.
pub struct Preparing<'s> {
    /// What the thread compiles the pipelines of.
    runs: Runs,
    /// The pass to build once they are compiled; `None`: no longer wanted
    /// (the running pass runs the last change).
    pub wanted: Option<Wanted>,
    /// The compile time (ns), or why it failed.
    handle: ScopedJoinHandle<'s, Result<u64, String>>,
}

impl<'s> Preparing<'s> {
    /// Starts compiling the pipelines of `wanted`'s pass (`pipelines`,
    /// [`Builder::pipelines`]) on a thread of `scope`.
    pub fn start<'d: 's>(
        scope: &'s Scope<'s, '_>,
        device: &'d ComputeDevice<'d>,
        (kernels, layout): (Vec<Kernel>, PassLayout),
        wanted: Wanted,
    ) -> Preparing<'s> {
        let handle = scope.spawn(move || {
            let start = Instant::now();
            KernelPass::prepare(device, &kernels, layout)
                .map(|()| u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
                .map_err(|e| e.to_string())
        });
        Preparing {
            runs: wanted.planned.runs.clone(),
            wanted: Some(wanted),
            handle,
        }
    }

    /// The thread is done: [`Self::finish`] waits for nothing.
    pub fn is_finished(&self) -> bool {
        self.handle.is_finished()
    }

    /// Joins the thread (waiting for it when not done): what it compiled
    /// the pipelines of, the pass wanted, and the compile time or why it
    /// failed.
    pub fn finish(self) -> (Runs, Option<Wanted>, Result<u64, String>) {
        let compiled = self
            .handle
            .join()
            .unwrap_or_else(|_| Err("the thread that compiled the pipelines panicked".to_owned()));
        (self.runs, self.wanted, compiled)
    }
}

/// The live rebuilds of one stream.
#[derive(Debug, Clone, Copy, Default)]
pub struct Switches {
    pub rebuilds: u32,
    pub failed: u32,
    /// The GPU allocations the builds made (G5 counts the rest).
    pub allocations: u64,
    /// The most the passes held at once, in bytes: the running pass and
    /// the one just built beside it.
    pub peak_passes: u64,
    /// The running pass's bytes at that peak.
    pub peak_running: u64,
    pub build_ns_max: u64,
    pub build_ns_sum: u64,
    /// The pipelines compiled off the loop thread ([`Preparing`]): how
    /// many times, the longest.
    pub prepared: u32,
    pub prepare_ns_max: u64,
    /// The device's pipeline cache at its largest, in bytes (host memory
    /// the driver keeps until the stream's device closes).
    pub cache_bytes: u64,
}

impl Switches {
    /// One build, between the ledgers `before` and `after`, `ns` long;
    /// `held`: the bytes of the running pass and of the new one (`None`:
    /// the build failed).
    pub fn record(
        &mut self,
        before: &LedgerSnapshot,
        after: &LedgerSnapshot,
        ns: u64,
        held: Option<(u64, u64)>,
    ) {
        match held {
            Some((running, new)) => {
                self.rebuilds += 1;
                if running + new > self.peak_passes {
                    self.peak_passes = running + new;
                    self.peak_running = running;
                }
            }
            None => self.failed += 1,
        }
        self.allocations += super::allocations_since(after, before);
        self.build_ns_max = self.build_ns_max.max(ns);
        self.build_ns_sum += ns;
    }

    /// One compilation off the loop thread, `ns` long; `cache_bytes`: the
    /// device's pipeline cache after it.
    pub fn prepared(&mut self, ns: u64, cache_bytes: u64) {
        self.prepared += 1;
        self.prepare_ns_max = self.prepare_ns_max.max(ns);
        self.cache_bytes = self.cache_bytes.max(cache_bytes);
    }

    /// The stream's line: the rebuilds, their cost, and whether the GPU
    /// memory came back to the running pass's (`residual`: the GPU
    /// allocations the ledger held beyond the running pass's, after the
    /// warm-up and at the end).
    pub fn line(&self, name: &str, input: u64, (start, end): (u64, u64)) -> String {
        let mb = |bytes: u64| bytes as f64 / 1e6;
        let builds = u64::from(self.rebuilds + self.failed).max(1);
        format!(
            "live rebuilds {name}: {} built, {} failed, {} GPU allocations, build ms max {:.1} \
             mean {:.1}; pipelines compiled off the loop {} times, ms max {:.1}, pipeline cache \
             {:.2} MB; switch peak {:.1} MB (both passes {:.1}, the running one {:.1}, + input \
             {:.1}); GPU allocations beyond the running pass {start} after the warm-up, {end} at \
             the end: {}",
            self.rebuilds,
            self.failed,
            self.allocations,
            self.build_ns_max as f64 / 1e6,
            self.build_ns_sum as f64 / 1e6 / builds as f64,
            self.prepared,
            self.prepare_ns_max as f64 / 1e6,
            mb(self.cache_bytes),
            mb(self.peak_passes + input),
            mb(self.peak_passes),
            mb(self.peak_running),
            mb(input),
            if start == end {
                "back to level"
            } else {
                "NOT back to level"
            }
        )
    }
}
