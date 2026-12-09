//! [`Rig`]: a whole fake camera for tests. The IPU6 fixture graph and the
//! shipped sensor, bridge and platform files; a graph start, a stream start
//! with the warm start, and -sensor's scheduler driven through
//! [`CaptureIo`] by the simulator.

use std::error::Error;
use std::path::Path;

use hyprnux_camera_stack_sensor::platform::PlatformDescription;
use hyprnux_camera_stack_sensor::sim::{Scene, SimConfig, SimSensor};
use hyprnux_camera_stack_sensor::units::{Positive, Size};
use hyprnux_camera_stack_sensor::{
    drive, Catalog, Controller, FrameStats, Request, SensorControl, SensorDescription, Step,
};

use super::{CaptureIo, FakeGraph, FakeKernel, Handle, Script, GPU_NS, MEDIA_DEV, READOUT_NS};
use crate::controls;
use crate::graph::{self, Want};
use crate::kernel::{Kernel, KernelError, Topology};
use crate::stream::{Outcomes, StartError, Stream, StreamConfig};
use crate::trace::Trace;

pub const SENSOR_FILE: &str = include_str!("../../../../data/sensors/ov08x40.yaml");
pub const BRIDGE_FILE: &str = include_str!("../../../../data/bridges/intel-cvs.yaml");
pub const PLATFORM_FILE: &str = include_str!("../../../../data/platforms/ipu6.yaml");

/// The tokens the rig's stream is watched with.
pub const EVENTS_TOKEN: u64 = 1;
pub const CAPTURE_TOKEN: u64 = 2;
/// 2500 lines of 14 µs.
pub const PERIOD_NS: u64 = 35_000_000;

type Failure = Box<dyn Error>;

/// The shipped files, as the daemon loads them.
pub fn catalog() -> Result<Catalog, Failure> {
    let mut catalog = Catalog::new();
    catalog.load_sensor(Path::new("ov08x40.yaml"), SENSOR_FILE.as_bytes())?;
    catalog.load_bridge(Path::new("intel-cvs.yaml"), BRIDGE_FILE.as_bytes())?;
    catalog.load_platform(Path::new("ipu6.yaml"), PLATFORM_FILE.as_bytes())?;
    Ok(catalog)
}

pub fn sensor() -> Result<SensorDescription, Failure> {
    Ok(SensorDescription::from_yaml(
        Path::new("ov08x40.yaml"),
        SENSOR_FILE.as_bytes(),
    )?)
}

/// The "full" mode's simulator settings for `seed`.
pub fn sim_config(seed: u64) -> Result<SimConfig, Failure> {
    let sensor = sensor()?;
    let mode = sensor.mode("full").ok_or("no full mode")?;
    Ok(SimConfig::new(mode, seed)?)
}

/// A started fake camera.
#[derive(Debug)]
pub struct Rig {
    pub io: CaptureIo,
    pub control: SensorControl,
    pub stats: FrameStats,
    pub sensor: SensorDescription,
    _media: Handle,
}

impl Rig {
    /// Starts the colour path on a fake with `script`, the simulator with
    /// `config`, the scheduler and the warm start at `start`.
    pub fn start(script: Script, config: SimConfig, start: Request) -> Result<Rig, Failure> {
        let catalog = catalog()?;
        let platform: PlatformDescription = catalog
            .platform_for_pci(0x8086, 0x7d19)
            .ok_or("no platform")?
            .clone();
        let sensor = sensor()?;
        let mode = sensor.mode("full").ok_or("no full mode")?;
        let control = SensorControl::new(&sensor, mode, start);
        let initial = control.wanted();
        let scene = Scene::new(Positive::new(0.08)?);
        let sim = SimSensor::new(&sensor, mode, config, scene, initial)?;
        let stats = sim.new_stats()?;

        let mut kernel = FakeKernel::new(FakeGraph::ipu6(), script);
        let media = kernel.open_media(MEDIA_DEV)?;
        let want = Want {
            catalog: &catalog,
            platform: &platform,
            size: Size::new(3856, 2176)?,
            packed: false,
        };
        let mut topology = Topology::default();
        let mut trace = Trace::new();
        let (path, opened) = graph::start(&mut kernel, &media, want, &mut topology, &mut trace)?;
        kernel.attach(sim);
        let stream_config = StreamConfig {
            buffers: 4,
            readout_ns: READOUT_NS,
            period_ns: PERIOD_NS,
            events_token: EVENTS_TOKEN,
            capture_token: CAPTURE_TOKEN,
            warm: controls::batch_of(&initial),
            fallback: true,
        };
        let stream = Stream::start(&mut kernel, opened, &path, stream_config, trace)
            .map_err(|e: StartError| -> Failure { Box::new(e) })?;
        let mut control = control;
        // Without frame_sync, windows open at dequeue (F15).
        control.set_window_at_dequeue(stream.sync_source().is_none());
        Ok(Rig {
            io: CaptureIo::new(kernel, stream, GPU_NS),
            control,
            stats,
            sensor,
            _media: media,
        })
    }

    /// One event through the scheduler and `controller`.
    pub fn step(&mut self, controller: &mut impl Controller) -> Result<Step, KernelError> {
        drive(&mut self.io, &mut self.control, controller, &mut self.stats)
    }

    /// The ordered stop: STREAMOFF, the stand-in's last completions, close.
    pub fn finish(self) -> Result<(FakeKernel, Trace), Failure> {
        let (mut kernel, mut stream) = self.io.into_parts();
        let mut out = Outcomes::new();
        stream.stop(&mut kernel, &mut out);
        while let Some(slot) = kernel.gpu_finish() {
            stream.release(&mut kernel, slot, &mut out);
        }
        let trace = stream
            .close(&mut kernel)
            .map_err(|_| "a slot is still out")?;
        Ok((kernel, trace))
    }
}
