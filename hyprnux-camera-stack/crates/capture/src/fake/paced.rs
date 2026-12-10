//! [`Paced`]: the fake kernel on a real clock and real memory, so the
//! daemon's whole path (the real GPU import, the real event loop) runs
//! without a camera (service specification 2.2, decisions 2 and 4).
//!
//! - **Graph and controls**: the [`FakeKernel`] over
//!   [`FakeGraph::ipu6_named`], with the sensor simulator's latch model
//!   (delays 2/2/1 from the sensor file, latch at half the period, margin 4)
//!   behind the control calls.
//! - **Clock**: the simulator's time 0 of a stream lies at a real
//!   CLOCK_MONOTONIC instant, so the start of frame n falls at
//!   t0 + n × frame_length × line time (35.0 ms at 2500 lines of 14 µs, the
//!   sensor's real period; never an assumed 30 frames per second). There is no
//!   timerfd and no thread: [`Kernel::wait_timeout`] passes the time to the
//!   next modelled happening as the timeout of the one `epoll_wait` of the
//!   shared event set, then moves the model up to the real time. Nothing is
//!   paced while the fake does not stream. Event and buffer timestamps are
//!   CLOCK_MONOTONIC, as the real kernel's. As on the IPU6, a start of frame
//!   that finds no queued buffer emits no frame_sync
//!   ([`Script::sync_needs_buffer`]).
//! - **Memory**: each capture buffer is a sealed memfd of the image size
//!   rounded up to a page (4820 × 2176 = 10 488 320 bytes of SGRBG10P at the
//!   full size). EXPBUF gives a udmabuf dma-buf over it when /dev/udmabuf
//!   opens (lane L0a); a read-only mapping of it serves lane L0c. The real
//!   GPU import code therefore runs on real pages.
//! - **Painting**: at DQBUF, and only when the buffer's paint key (the light,
//!   exposure and gain of its frame) changed since the buffer was painted
//!   last: a horizontal grey gradient with 24 flat colour patches, times
//!   light × exposure × gain / unity, plus the black level, clipped at 1023,
//!   plus 16 seeded hot pixels. The writes are written back from the CPU
//!   caches (uapi's write-back) before the buffer is handed out. Paint time
//!   has its own counter, outside every CPU figure of the daemon.
//!
//! - **Bench sensors** ([`PacedConfig::bench`]): the graph is
//!   [`FakeGraph::ipu6_bench`] instead, each sensor answered as its driver
//!   would ([`BenchSensor`]); the simulator follows the description the
//!   daemon streams with ([`Paced::stream_as`]; until then, the first
//!   colour sensor's from its driver), and the painter its Bayer order,
//!   depth and packing (8-bit samples, 10-bit packed lines, or 10- and
//!   12-bit samples in 16-bit containers), the scene's light scaled to the
//!   depth.
//!
//! Scenarios ([`Scenario`]): `steady`, `light-steps` (x4 up and /4 down
//! every 60 frames), `stall` (no start of frame after frame 120),
//! `buffer-error` (the ERROR flag on frame 90), and two steady scenes with
//! a bright zone over three patches of the top row (3.5 % of the frame):
//! `wall` (reflectance 2.2: a lit wall, 4.4 times the scene's mean) and
//! `lamp` (reflectance 4). `gone` and `gpu-loss` are not built yet.

use std::os::fd::BorrowedFd;
use std::path::PathBuf;

use hyprnux_camera_stack_sensor::description::Cfa;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::sim::{Scene, SimConfig, SimSensor, SplitMix64};
use hyprnux_camera_stack_sensor::units::{Fraction, GainCode, Positive};
use hyprnux_camera_stack_sensor::SensorDescription;
use hyprnux_camera_stack_uapi::subdev::{MbusFormat, Route, SubdevCaps};
use hyprnux_camera_stack_uapi::video::{
    BufferMapping, PixFormat, VideoCaps, PIX_FMT_BAYER10, PIX_FMT_BAYER10P, PIX_FMT_BAYER12,
    PIX_FMT_BAYER8,
};
use hyprnux_camera_stack_uapi::{
    monotonic_ns, round_up_to_page, store_fence, thread_cpu_ns, DmaBuf, EventSet, MappedMemfd,
    SealedMemfd, UapiError, UdmabufDevice, UDMABUF_DEVICE,
};

use super::{rig, BenchSensor, FakeGraph, FakeKernel, FakeLock, Handle, Script, MEDIA_DEV};
use crate::kernel::{
    ControlInfo, DevNode, Done, Errno, ExtControl, FrameSync, Interest, Kernel, KernelError,
    Locked, MediaInfo, Memory, Op, PadRef, Ready, SelectionRect, Timestamp, Topology,
};
use crate::real::fail;

/// The colour sensor's entity name as read on 2026-11-19 at 01:20.
pub const SENSOR_NAME: &str = "ov08x40 18-0036";
/// The last frame with a start of frame in `stall`.
pub const STALL_LAST_FRAME: u64 = 120;
/// The frame whose buffer carries V4L2_BUF_FLAG_ERROR in `buffer-error`.
pub const ERROR_FRAME: u64 = 90;
/// Frames between two light steps in `light-steps`.
pub const LIGHT_STEP_FRAMES: u64 = 60;
/// Light steps in `light-steps` (then the light stays at its start level).
pub const LIGHT_STEPS: u64 = 60;
/// Hot pixels painted in every frame.
pub const HOT_PIXELS: usize = 16;
/// The scene's light: DN (10-bit, above black) per exposure line at unity
/// gain on a mean reflectance (the rig's level).
const SCENE_LEVEL: f64 = 0.08;
/// The gradient's and the patches' reflectance range.
const REFLECTANCE: (f64, f64) = (0.1, 0.9);
/// The bright zone of `wall` and `lamp`: patch row band 1, columns 3..6.
const BRIGHT_BAND: usize = 1;
const BRIGHT_COLUMNS: std::ops::Range<usize> = 3..6;
/// Per Bayer channel (R, G, B), the sensor's response to a white light: the
/// simulator's white point (the R and B gains of a daylight balance).
const WHITE: [f64; 3] = [1.0 / 1.6738, 1.0, 1.0 / 1.7645];
/// The OV08X40 file's mode the fixture streams.
const FULL: &str = "full";

/// A paced fake's run, chosen by `--pipeline fake:<name>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scenario {
    Steady,
    LightSteps,
    Stall,
    BufferError,
    Wall,
    Lamp,
}

impl Scenario {
    pub const ALL: [Scenario; 6] = [
        Scenario::Steady,
        Scenario::LightSteps,
        Scenario::Stall,
        Scenario::BufferError,
        Scenario::Wall,
        Scenario::Lamp,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Scenario::Steady => "steady",
            Scenario::LightSteps => "light-steps",
            Scenario::Stall => "stall",
            Scenario::BufferError => "buffer-error",
            Scenario::Wall => "wall",
            Scenario::Lamp => "lamp",
        }
    }

    /// The reflectance of the scene's bright zone, if it has one.
    pub const fn bright(self) -> Option<f64> {
        match self {
            Scenario::Wall => Some(2.2),
            Scenario::Lamp => Some(4.0),
            _ => None,
        }
    }

    /// The scenario named `name`; `None` for any other name.
    pub fn parse(name: &str) -> Option<Scenario> {
        Self::ALL.into_iter().find(|s| s.name() == name)
    }

    /// The light the scenario puts on the scene.
    fn scene(self) -> Result<Scene, PacedError> {
        let mut scene = Scene::new(positive(SCENE_LEVEL)?);
        if self == Scenario::LightSteps {
            for i in 1..=LIGHT_STEPS {
                let factor = if i % 2 == 1 { 4.0 } else { 0.25 };
                scene = scene.step(i * LIGHT_STEP_FRAMES, positive(factor)?);
            }
        }
        Ok(scene)
    }
}

/// What a paced fake is built with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PacedConfig {
    pub scenario: Scenario,
    /// The colour sensor's entity name (its I2C bus changes between boots).
    pub sensor_name: String,
    /// The seed of the simulator, the patches and the hot pixels.
    pub seed: u64,
    /// Export buffers as udmabufs when /dev/udmabuf opens (lane L0a);
    /// `false`: mappings only (lane L0c).
    pub udmabuf: bool,
    /// The packed lines' pitch (bytesperline) when padded, as the IPU6's
    /// 4864 for 4820 bytes ([`Script::packed_pitch`]); `None`: unpadded.
    pub packed_pitch: Option<u32>,
    /// The bench's sensors instead of the OV08X40 behind the CVS;
    /// empty: the fixture of 2026-11-19.
    pub bench: Vec<BenchSensor>,
    /// A machine's recorded `media-ctl -p` print as the graph instead
    /// ([`FakeGraph::from_media_ctl`]), for what the daemon lists on it;
    /// the bench is then left out.
    pub recorded: Option<String>,
    /// The fake says the drivers behind the CVS bridge are the kernel's own,
    /// not the DKMS build (the daemon then serves no camera); `false`: it
    /// says they are DKMS's.
    pub stock_drivers: bool,
    /// The fake says the drivers are the kernel's own once this file exists
    /// (looked up at each question) and DKMS's until then, so that the
    /// drivers change while the daemon runs; `None`: never. `stock_drivers`
    /// set says it whatever the file.
    pub stock_drivers_when: Option<PathBuf>,
}

impl PacedConfig {
    /// `scenario` with today's sensor name, seed 1, udmabuf tried, unpadded
    /// lines and DKMS drivers.
    pub fn new(scenario: Scenario) -> PacedConfig {
        PacedConfig {
            scenario,
            sensor_name: SENSOR_NAME.to_owned(),
            seed: 1,
            udmabuf: true,
            packed_pitch: None,
            bench: Vec::new(),
            recorded: None,
            stock_drivers: false,
            stock_drivers_when: None,
        }
    }
}

/// A paced fake could not be built.
#[derive(Debug, thiserror::Error)]
#[error("the paced fake camera: {0}")]
pub struct PacedError(String);

fn setup(e: impl std::fmt::Display) -> PacedError {
    PacedError(e.to_string())
}

fn positive(value: f64) -> Result<Positive, PacedError> {
    Positive::new(value).map_err(setup)
}

/// What the paced fake counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PacedCounters {
    /// Calls of [`Kernel::wait_timeout`] (and of [`Kernel::wait`]).
    pub waits: u64,
    /// `epoll_wait` calls of the shared set.
    pub epoll_waits: u64,
    /// Waits that returned the fake's own sources (capture, events).
    pub model_returns: u64,
    /// Waits that returned registered fds, and the ready entries they held.
    pub other_returns: u64,
    pub other_ready: u64,
    /// `epoll_wait`s that ended on the fake's own next happening.
    pub paced_wakes: u64,
    /// Waits that ended on the caller's bound.
    pub timeouts: u64,
    /// The latest a modelled happening was taken after its real time, ns.
    pub max_late_ns: u64,
    /// Buffers painted, and the thread CPU time it took, ns.
    pub paints: u64,
    pub paint_ns: u64,
    /// fds registered now.
    pub registered: u64,
}

/// How samples lie in a line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Packing {
    /// One byte per sample.
    Bytes,
    /// 10 bits: 4 samples in 5 bytes.
    Packed10,
    /// One little-endian 16-bit container per sample.
    Words,
}

/// The capture format the buffers are painted in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Format {
    width: usize,
    height: usize,
    bytesperline: usize,
    packing: Packing,
    cfa: Cfa,
    bits: u8,
}

impl Format {
    /// The packing, Bayer order and depth of a capture format the fake
    /// takes; `None` for any other.
    fn of(pixelformat: u32) -> Option<(Packing, Cfa, u8)> {
        const ORDER: [Cfa; 4] = [Cfa::Bggr, Cfa::Gbrg, Cfa::Grbg, Cfa::Rggb];
        [
            (PIX_FMT_BAYER8, Packing::Bytes, 8),
            (PIX_FMT_BAYER10P, Packing::Packed10, 10),
            (PIX_FMT_BAYER10, Packing::Words, 10),
            (PIX_FMT_BAYER12, Packing::Words, 12),
        ]
        .into_iter()
        .find_map(|(table, packing, bits)| {
            let at = table.iter().position(|&f| f == pixelformat)?;
            Some((packing, ORDER[at], bits))
        })
    }

    /// The largest sample.
    const fn white(&self) -> u16 {
        (1u16 << self.bits) - 1
    }

    /// The Bayer channel (0 R, 1 G, 2 B) at line parity `y` and column
    /// parity `x`.
    const fn channel(&self, y: usize, x: usize) -> usize {
        let quad = match self.cfa {
            Cfa::Rggb | Cfa::Mono => [0, 1, 1, 2],
            Cfa::Grbg => [1, 0, 2, 1],
            Cfa::Gbrg => [1, 2, 0, 1],
            Cfa::Bggr => [2, 1, 1, 0],
        };
        quad[(y % 2) * 2 + x % 2]
    }
}

/// What a buffer's pixels depend on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PaintKey {
    light: u64,
    exposure: u32,
    gain: u32,
    /// The digital gain over the driver's default (f64 bits; 1 at the
    /// default).
    digital: u64,
}

#[derive(Debug)]
struct Buffer {
    memory: MappedMemfd,
    painted: Option<PaintKey>,
}

/// The scene's geometry, the hot pixels and the row scratch, fixed per
/// format (nothing is allocated per paint).
#[derive(Debug)]
struct Painter {
    format: Format,
    black: u16,
    unity: f64,
    /// Column and row ranges of the 6 × 4 patches.
    columns: [(usize, usize); 6],
    rows: [(usize, usize); 4],
    /// Reflectance per patch, R G B.
    patches: [[f64; 3]; 24],
    hot: [(usize, usize); HOT_PIXELS],
    samples: Vec<u16>,
}

impl Painter {
    fn new(format: Format, black: u16, unity: f64, seed: u64, bright: Option<f64>) -> Painter {
        let (w, h) = (format.width, format.height);
        let columns = std::array::from_fn(|i| {
            let start = w / 8 + i * (w * 3 / 4) / 6;
            (start, start + (w * 3 / 4) / 6 * 3 / 4)
        });
        let rows = std::array::from_fn(|j| {
            let start = h / 6 + j * (h * 2 / 3) / 4;
            (start, start + (h * 2 / 3) / 4 * 3 / 4)
        });
        let mut rng = SplitMix64::new(seed ^ 0x7061_7463_6865_7321);
        let (lo, hi) = REFLECTANCE;
        let mut patches: [[f64; 3]; 24] =
            std::array::from_fn(|_| std::array::from_fn(|_| lo + (hi - lo) * rng.unit()));
        if let Some(r) = bright {
            for column in BRIGHT_COLUMNS {
                patches[(BRIGHT_BAND - 1) * 6 + column] = [r; 3];
            }
        }
        let mut hot = [(0, 0); HOT_PIXELS];
        let mut n = 0;
        while n < HOT_PIXELS {
            let at = (
                rng.range(0, w.saturating_sub(1) as u64) as usize,
                rng.range(0, h.saturating_sub(1) as u64) as usize,
            );
            if !hot[..n].contains(&at) {
                hot[n] = at;
                n += 1;
            }
        }
        Painter {
            format,
            black,
            unity,
            columns,
            rows,
            patches,
            hot,
            samples: vec![0; w],
        }
    }

    /// The patch row band of line `y` (0: none).
    fn band(&self, y: usize) -> usize {
        self.rows
            .iter()
            .position(|&(a, b)| (a..b).contains(&y))
            .map_or(0, |j| j + 1)
    }

    /// The reflectance at (`x`, `y`) in Bayer channel `c` (0 R, 1 G, 2 B).
    fn reflectance(&self, x: usize, band: usize, c: usize) -> f64 {
        if band > 0 {
            if let Some(i) = self.columns.iter().position(|&(a, b)| (a..b).contains(&x)) {
                return self.patches[(band - 1) * 6 + i][c];
            }
        }
        let (lo, hi) = REFLECTANCE;
        lo + (hi - lo) * x as f64 / (self.format.width.max(2) - 1) as f64
    }

    /// Paints the frame lit by `light` (DN per line at unity gain) with
    /// `key`'s exposure and gain into `bytes`.
    fn paint(&mut self, key: PaintKey, light: f64, bytes: &mut [u8]) {
        let f = self.format;
        // Twice the light: the scene's mean reflectance is 0.5.
        // The digital gain scales the signal (× 1 at the driver's default),
        // the depth the light (given in 10-bit DN; × 1 at 10 bits).
        let depth = f64::from(1u32 << f.bits) / 1024.0;
        let scale = 2.0 * light * f64::from(key.exposure) * f64::from(key.gain) / self.unity
            * f64::from_bits(key.digital)
            * depth;
        let white = f.white();
        let black = f64::from(self.black);
        let mut previous: [Option<usize>; 2] = [None, None];
        for y in 0..f.height {
            if (y + 1) * f.bytesperline > bytes.len() {
                return;
            }
            let band = self.band(y);
            let parity = y % 2;
            // Lines of the same band and parity are equal: copied.
            if y >= 2 && previous[parity] == Some(band) {
                let from = (y - 2) * f.bytesperline;
                bytes.copy_within(from..from + f.bytesperline, y * f.bytesperline);
                continue;
            }
            previous[parity] = Some(band);
            for x in 0..f.width {
                // The order's channel: GRBG (the OV08X40) is G R on even
                // lines, B G on odd ones.
                let c = f.channel(parity, x);
                let dn = black + self.reflectance(x, band, c) * WHITE[c] * scale;
                self.samples[x] = dn.round().min(f64::from(white)) as u16;
            }
            let line = &mut bytes[y * f.bytesperline..(y + 1) * f.bytesperline];
            pack(f.packing, &self.samples, line);
        }
        for &(x, y) in &self.hot {
            let line = &mut bytes[y * f.bytesperline..(y + 1) * f.bytesperline];
            set_sample(f.packing, line, x, white);
        }
    }
}

/// Packs `samples` into `line`: bytes, 10-bit packed lines (4 samples in 5
/// bytes, bits 9..2 in bytes 0..3, bits 1..0 of sample i in bits 2i+1..2i
/// of byte 4) or 16-bit little-endian containers.
fn pack(packing: Packing, samples: &[u16], line: &mut [u8]) {
    match packing {
        Packing::Packed10 => {
            for (d, s) in line
                .as_chunks_mut::<5>()
                .0
                .iter_mut()
                .zip(samples.chunks(4))
            {
                let mut low = 0u8;
                for (i, byte) in d[..4].iter_mut().enumerate() {
                    let v = s.get(i).copied().unwrap_or(0);
                    *byte = (v >> 2) as u8;
                    low |= ((v & 3) as u8) << (2 * i);
                }
                d[4] = low;
            }
        }
        Packing::Words => {
            for (d, s) in line.as_chunks_mut::<2>().0.iter_mut().zip(samples) {
                d.copy_from_slice(&s.to_le_bytes());
            }
        }
        Packing::Bytes => {
            for (d, &s) in line.iter_mut().zip(samples) {
                // 8-bit samples: the value fits.
                *d = s.min(255) as u8;
            }
        }
    }
}

/// Sets sample `x` of `line` to `value`.
fn set_sample(packing: Packing, line: &mut [u8], x: usize, value: u16) {
    match packing {
        Packing::Packed10 => {
            let (group, i) = (x / 4 * 5, x % 4);
            if let Some(d) = line.get_mut(group..group + 5) {
                d[i] = (value >> 2) as u8;
                d[4] = (d[4] & !(3 << (2 * i))) | (((value & 3) as u8) << (2 * i));
            }
        }
        Packing::Words => {
            if let Some(d) = line.get_mut(2 * x..2 * x + 2) {
                d.copy_from_slice(&value.to_le_bytes());
            }
        }
        Packing::Bytes => {
            if let Some(d) = line.get_mut(x) {
                *d = value.min(255) as u8;
            }
        }
    }
}

/// The paced fake kernel.
#[derive(Debug)]
pub struct Paced {
    inner: FakeKernel,
    /// The one epoll set: the registered fds.
    events: EventSet,
    /// The real CLOCK_MONOTONIC instant of the model's time 0.
    origin_ns: u64,
    udmabuf: Option<UdmabufDevice>,
    sensor: SensorDescription,
    /// The id of the sensor's mode the simulator runs.
    mode: String,
    config: PacedConfig,
    scene: Scene,
    format: Option<Format>,
    painter: Option<Painter>,
    buffers: Vec<Buffer>,
    counters: PacedCounters,
}

impl Paced {
    /// The media device node the fake answers on.
    pub const MEDIA: DevNode = MEDIA_DEV;

    pub fn new(config: PacedConfig) -> Result<Paced, PacedError> {
        let mut script = Script {
            sync_needs_buffer: true,
            packed_pitch: config.packed_pitch,
            ..Script::default()
        };
        if config.scenario == Scenario::BufferError {
            script.error_buffers.push(ERROR_FRAME);
        }
        let graph = match &config.recorded {
            Some(text) => FakeGraph::from_media_ctl(text).map_err(setup)?,
            None if config.bench.is_empty() => FakeGraph::ipu6_named(&config.sensor_name),
            None => FakeGraph::ipu6_bench(&config.bench),
        };
        let inner = FakeKernel::new(graph, script);
        let events = EventSet::new().map_err(setup)?;
        let udmabuf = if config.udmabuf {
            UdmabufDevice::open(std::path::Path::new(UDMABUF_DEVICE)).ok()
        } else {
            None
        };
        // The bench: the first colour sensor's description from its driver
        // until the daemon says which it streams with.
        let probed = config.bench.iter().find_map(|b| b.describe().ok());
        let (sensor, mode) = match probed {
            Some(probed) => {
                let mode = probed
                    .description
                    .modes()
                    .first()
                    .map_or(FULL.to_owned(), |m| m.id().as_str().to_owned());
                (probed.description, mode)
            }
            None => (rig::sensor().map_err(setup)?, FULL.to_owned()),
        };
        let scene = config.scenario.scene()?;
        let bench = !config.bench.is_empty();
        let paced = Paced {
            inner,
            events,
            origin_ns: monotonic_ns(),
            udmabuf,
            sensor,
            mode,
            config,
            scene,
            format: None,
            painter: None,
            buffers: Vec::new(),
            counters: PacedCounters::default(),
        };
        // A simulator before the first start: the driver's exposure maximum
        // follows its frame length, as on the machine (the bench's drivers
        // answer from their own frame until a stream starts).
        if !bench {
            let initial = paced.initial_state()?;
            let sim = paced.simulator(initial)?;
            paced.inner.attach(sim);
        }
        Ok(paced)
    }

    /// The description the daemon streams the bench's sensor with (its
    /// file's, or its driver's): the simulator follows it from the next
    /// STREAMON. The OV08X40 fixture keeps its shipped file.
    pub fn stream_as(&mut self, sensor: &SensorDescription) {
        if self.config.bench.is_empty() {
            return;
        }
        self.sensor = sensor.clone();
        let size = self.format.map(|f| (f.width, f.height));
        let mode = sensor
            .modes()
            .iter()
            .find(|m| Some((m.size().w() as usize, m.size().h() as usize)) == size)
            .or_else(|| sensor.modes().first());
        if let Some(mode) = mode {
            self.mode = mode.id().as_str().to_owned();
        }
        // Painted from now with its black level and unity.
        if let Some(format) = self.format {
            self.painter = Some(self.painter_for(format));
        }
    }

    /// The painter of `format` with the sensor's black level and unity.
    fn painter_for(&self, format: Format) -> Painter {
        let black = self.sensor.black_level().levels()[1];
        let unity = f64::from(self.sensor.analogue_gain().unity().get());
        Painter::new(
            format,
            u16::try_from(black).unwrap_or(0),
            unity,
            self.config.seed,
            self.config.scenario.bright(),
        )
    }

    /// The fake under the clock: its counters, the simulator's truth and
    /// statistics, its log.
    pub fn inner(&self) -> &FakeKernel {
        &self.inner
    }

    pub const fn counters(&self) -> PacedCounters {
        self.counters
    }

    pub const fn config(&self) -> &PacedConfig {
        &self.config
    }

    /// Whether EXPBUF gives udmabufs (lane L0a); otherwise only mappings
    /// (lane L0c) work.
    pub const fn has_udmabuf(&self) -> bool {
        self.udmabuf.is_some()
    }

    /// The bytes of buffer `index` as painted last (a test's exactness
    /// reference).
    pub fn buffer(&self, index: usize) -> Option<&MappedMemfd> {
        self.buffers.get(index).map(|b| &b.memory)
    }

    /// The seeded hot pixels (x, y), once a capture format is set.
    pub fn hot_pixels(&self) -> Option<[(usize, usize); HOT_PIXELS]> {
        self.painter.as_ref().map(|p| p.hot)
    }

    /// The real CLOCK_MONOTONIC instant of the model's time 0.
    pub const fn origin_ns(&self) -> u64 {
        self.origin_ns
    }

    /// The frame period at the default frame length: 2500 lines of 14 µs.
    pub fn period_ns(&self) -> u64 {
        self.sensor.mode(&self.mode).map_or(rig::PERIOD_NS, |mode| {
            u64::from(mode.frame_length().min().get()) * mode.line_time().ps() / 1000
        })
    }

    /// The controls before any write: the shortest frame, half of its
    /// exposure maximum, unity gain.
    fn initial_state(&self) -> Result<ControlState, PacedError> {
        let mode = self
            .sensor
            .mode(&self.mode)
            .ok_or_else(|| setup(format!("no mode {}", self.mode)))?;
        let frame_length = mode.frame_length().min();
        let exposure = mode.exposure().max_for(frame_length);
        let half =
            hyprnux_camera_stack_sensor::units::Lines::new(exposure.get() / 2).map_err(setup)?;
        let gain = GainCode::new(self.sensor.analogue_gain().unity().get()).map_err(setup)?;
        Ok(ControlState {
            frame_length,
            exposure: half,
            analogue_gain: gain,
            digital_gain: self.sensor.digital_gain().driver_default(),
        })
    }

    /// The simulator of one stream, starting with `initial` in effect.
    fn simulator(&self, initial: ControlState) -> Result<SimSensor, PacedError> {
        let mode = self
            .sensor
            .mode(&self.mode)
            .ok_or_else(|| setup(format!("no mode {}", self.mode)))?;
        let mut config = SimConfig::new(mode, self.config.seed).map_err(setup)?;
        config.jitter_ns = 0;
        config.latch = Fraction::new(0.5).map_err(setup)?;
        config.frames = match self.config.scenario {
            Scenario::Stall => STALL_LAST_FRAME + 1,
            _ => u64::MAX,
        };
        SimSensor::new(&self.sensor, mode, config, self.scene.clone(), initial).map_err(setup)
    }

    /// Moves the model through every happening due by the real time `now`,
    /// then its clock to `now`.
    fn catch_up(&mut self, now: u64) {
        let limit = now.saturating_sub(self.origin_ns);
        let mut s = self.inner.state.borrow_mut();
        while let Some(at) = s.next_at().filter(|&at| at <= limit) {
            self.counters.max_late_ns = self.counters.max_late_ns.max(limit - at);
            if !s.step() {
                break;
            }
        }
        s.q.now_ns = s.q.now_ns.max(limit);
    }

    /// Paints buffer `index` for the frame it holds, unless it already
    /// holds that picture.
    fn paint(&mut self, index: usize) {
        let truth = self.inner.buffer_truth(index);
        let (Some((frame, state)), Some(painter), Some(buffer)) =
            (truth, self.painter.as_mut(), self.buffers.get_mut(index))
        else {
            return;
        };
        let light = self.scene.level_at(frame);
        let key = PaintKey {
            light: light.to_bits(),
            exposure: state.exposure.get(),
            gain: state.analogue_gain.get(),
            digital: self
                .sensor
                .digital_gain()
                .ratio(state.digital_gain)
                .to_bits(),
        };
        if buffer.painted == Some(key) {
            return;
        }
        let cpu = thread_cpu_ns();
        painter.paint(key, light, buffer.memory.as_mut_slice());
        buffer.memory.write_back(0..buffer.memory.len());
        store_fence();
        buffer.painted = Some(key);
        self.counters.paints += 1;
        self.counters.paint_ns += thread_cpu_ns().saturating_sub(cpu);
    }
}

impl Kernel for Paced {
    type Media = Handle;
    type Lock = FakeLock;
    type Subdev = Handle;
    type Video = Handle;
    type Export = DmaBuf;
    type Mapping = BufferMapping;

    fn open_media(&mut self, dev: DevNode) -> Result<Handle, KernelError> {
        self.inner.open_media(dev)
    }

    fn media_info(&mut self, media: &Handle) -> Result<MediaInfo, KernelError> {
        self.inner.media_info(media)
    }

    fn topology(&mut self, media: &Handle, into: &mut Topology) -> Result<(), KernelError> {
        self.inner.topology(media, into)
    }

    fn setup_link(
        &mut self,
        media: &Handle,
        source: PadRef,
        sink: PadRef,
        flags: u32,
    ) -> Result<(), KernelError> {
        self.inner.setup_link(media, source, sink, flags)
    }

    fn lock_graph(&mut self, media: &Handle) -> Result<Locked<FakeLock>, KernelError> {
        self.inner.lock_graph(media)
    }

    fn open_subdev(&mut self, dev: DevNode) -> Result<Handle, KernelError> {
        self.inner.open_subdev(dev)
    }

    fn subdev_caps(&mut self, subdev: &Handle) -> Result<SubdevCaps, KernelError> {
        self.inner.subdev_caps(subdev)
    }

    fn set_client_streams(&mut self, subdev: &Handle) -> Result<(), KernelError> {
        self.inner.set_client_streams(subdev)
    }

    fn subdev_format(
        &mut self,
        subdev: &Handle,
        pad: u32,
        set: Option<MbusFormat>,
    ) -> Result<MbusFormat, KernelError> {
        self.inner.subdev_format(subdev, pad, set)
    }

    fn subdev_routing(
        &mut self,
        subdev: &Handle,
        routes: &mut [Route],
    ) -> Result<u32, KernelError> {
        self.inner.subdev_routing(subdev, routes)
    }

    fn set_subdev_routing(
        &mut self,
        subdev: &Handle,
        routes: &mut [Route],
    ) -> Result<(), KernelError> {
        self.inner.set_subdev_routing(subdev, routes)
    }

    fn subdev_enum_code(
        &mut self,
        subdev: &Handle,
        pad: u32,
        index: u32,
    ) -> Result<Option<u32>, KernelError> {
        self.inner.subdev_enum_code(subdev, pad, index)
    }

    fn subdev_enum_size(
        &mut self,
        subdev: &Handle,
        pad: u32,
        code: u32,
        index: u32,
    ) -> Result<Option<(u32, u32)>, KernelError> {
        self.inner.subdev_enum_size(subdev, pad, code, index)
    }

    fn subdev_selection(
        &mut self,
        subdev: &Handle,
        pad: u32,
        target: u32,
    ) -> Result<SelectionRect, KernelError> {
        self.inner.subdev_selection(subdev, pad, target)
    }

    fn open_video(&mut self, dev: DevNode) -> Result<(Handle, VideoCaps), KernelError> {
        self.inner.open_video(dev)
    }

    /// The format the buffers are sized and painted in.
    fn set_video_format(
        &mut self,
        video: &Handle,
        format: &PixFormat,
    ) -> Result<PixFormat, KernelError> {
        let set = self.inner.set_video_format(video, format)?;
        let (packing, cfa, bits) =
            Format::of(set.pixelformat).ok_or(KernelError::new(Op::VideoFormat, Errno::INVAL))?;
        let format = Format {
            width: set.width as usize,
            height: set.height as usize,
            bytesperline: set.bytesperline as usize,
            packing,
            cfa,
            bits,
        };
        // The bench's simulator runs the sensor's mode of that size.
        if !self.config.bench.is_empty() {
            let mode = self
                .sensor
                .modes()
                .iter()
                .find(|m| (m.size().w(), m.size().h()) == (set.width, set.height));
            if let Some(mode) = mode {
                self.mode = mode.id().as_str().to_owned();
            }
        }
        if self.format != Some(format) {
            self.painter = Some(self.painter_for(format));
            self.format = Some(format);
        }
        Ok(set)
    }

    fn query_control(&mut self, subdev: &Handle, id: u32) -> Result<ControlInfo, KernelError> {
        self.inner.query_control(subdev, id)
    }

    /// Runs at the real time: the model is moved to it first.
    fn set_controls(
        &mut self,
        subdev: &Handle,
        controls: &mut [ExtControl],
    ) -> Result<(), KernelError> {
        self.catch_up(monotonic_ns());
        self.inner.set_controls(subdev, controls)
    }

    fn subscribe_frame_sync(&mut self, subdev: &Handle) -> Result<(), KernelError> {
        self.inner.subscribe_frame_sync(subdev)
    }

    fn unsubscribe_frame_sync(&mut self, subdev: &Handle) -> Result<(), KernelError> {
        self.inner.unsubscribe_frame_sync(subdev)
    }

    fn dequeue_event(&mut self, subdev: &Handle) -> Result<Option<FrameSync>, KernelError> {
        let event = self.inner.dequeue_event(subdev)?;
        Ok(event.map(|e| FrameSync {
            timestamp_ns: e.timestamp_ns + self.origin_ns,
            ..e
        }))
    }

    /// REQBUFS on the model; then one sealed memfd per buffer granted, of
    /// the image size rounded up to a page (freed at REQBUFS(0); a live
    /// export or mapping keeps its pages).
    fn request_buffers(
        &mut self,
        video: &Handle,
        count: u32,
        memory: Memory,
    ) -> Result<(u32, u32), KernelError> {
        let (granted, caps) = self.inner.request_buffers(video, count, memory)?;
        self.buffers.clear();
        if granted == 0 || memory != Memory::Mmap {
            return Ok((granted, caps));
        }
        let image = u64::from(self.inner.state.borrow().q.image);
        if image == 0 {
            return Err(KernelError::new(Op::RequestBuffers, Errno::INVAL));
        }
        let size = round_up_to_page(image);
        for _ in 0..granted {
            let made = SealedMemfd::create(c"hyprnux-camera-paced", size)
                .and_then(SealedMemfd::into_mapped);
            match made {
                Ok(memory) => self.buffers.push(Buffer {
                    memory,
                    painted: None,
                }),
                Err(e) => {
                    self.buffers.clear();
                    let _ = self.inner.request_buffers(video, 0, memory);
                    return Err(fail(Op::RequestBuffers)(e));
                }
            }
        }
        Ok((granted, caps))
    }

    /// A udmabuf over buffer `index`'s memfd (lane L0a); EOPNOTSUPP when
    /// /dev/udmabuf did not open.
    fn export_buffer(&mut self, video: &Handle, index: u32) -> Result<DmaBuf, KernelError> {
        drop(self.inner.export_buffer(video, index)?);
        let (Some(device), Some(buffer)) = (&self.udmabuf, self.buffers.get(index as usize)) else {
            return Err(KernelError::new(Op::ExportBuffer, Errno::NOTSUP));
        };
        device
            .create(buffer.memory.memfd())
            .map_err(fail(Op::ExportBuffer))
    }

    fn queue(&mut self, video: &Handle, index: u32) -> Result<(), KernelError> {
        self.inner.queue(video, index)
    }

    /// Lane L0b is modelled, not painted: the imported buffer is never
    /// written.
    fn queue_dmabuf(
        &mut self,
        video: &Handle,
        index: u32,
        fd: BorrowedFd<'_>,
    ) -> Result<(), KernelError> {
        self.inner.queue_dmabuf(video, index, fd)
    }

    /// A read-only mapping of buffer `index`'s memfd (lane L0c).
    fn map_read_only(&mut self, video: &Handle, index: u32) -> Result<BufferMapping, KernelError> {
        drop(self.inner.map_read_only(video, index)?);
        let buffer = self
            .buffers
            .get(index as usize)
            .ok_or(KernelError::new(Op::MapBuffer, Errno::INVAL))?;
        buffer
            .memory
            .memfd()
            .map_read_only()
            .map_err(fail(Op::MapBuffer))
    }

    /// DQBUF on the model; the buffer is painted for its frame before it is
    /// handed out, and its timestamp is CLOCK_MONOTONIC.
    fn dequeue(&mut self, video: &Handle) -> Result<Option<Done>, KernelError> {
        let Some(done) = self.inner.dequeue(video)? else {
            return Ok(None);
        };
        self.paint(done.index as usize);
        Ok(Some(Done {
            timestamp_ns: done.timestamp_ns + self.origin_ns,
            ..done
        }))
    }

    /// STREAMON starts a new simulator at the real time, with the controls
    /// written before it in effect.
    fn stream(&mut self, video: &Handle, on: bool) -> Result<(), KernelError> {
        self.catch_up(monotonic_ns());
        if on {
            let mut initial = self
                .initial_state()
                .map_err(|_| KernelError::new(Op::StreamOn, Errno::INVAL))?;
            if let Some(warm) = self.inner.warm() {
                for write in warm.iter() {
                    initial = initial.with(write);
                }
            }
            let sim = self
                .simulator(initial)
                .map_err(|_| KernelError::new(Op::StreamOn, Errno::INVAL))?;
            self.inner.attach(sim);
            for buffer in &mut self.buffers {
                buffer.painted = None;
            }
        }
        self.inner.stream(video, on)
    }

    fn arm_events(&mut self, subdev: &Handle, token: u64) -> Result<(), KernelError> {
        self.inner.arm_events(subdev, token)
    }

    fn arm_capture(&mut self, video: &Handle, token: u64) -> Result<(), KernelError> {
        self.inner.arm_capture(video, token)
    }

    fn wait(&mut self, ready: &mut [Ready]) -> Result<usize, KernelError> {
        self.wait_timeout(ready, None)
    }

    fn now(&self) -> Timestamp {
        Timestamp::from_ns(monotonic_ns())
    }

    fn register(
        &mut self,
        fd: BorrowedFd<'_>,
        token: u64,
        interest: Interest,
    ) -> Result<(), KernelError> {
        match self.events.modify(fd, token, interest) {
            Err(UapiError::EpollControl(Errno::NOENT)) => {
                self.events
                    .add_with(fd, token, interest)
                    .map_err(fail(Op::Arm))?;
                self.counters.registered += 1;
                Ok(())
            }
            other => other.map_err(fail(Op::Arm)),
        }
    }

    fn deregister(&mut self, fd: BorrowedFd<'_>, _token: u64) -> Result<(), KernelError> {
        self.events.remove(fd).map_err(fail(Op::Arm))?;
        self.counters.registered = self.counters.registered.saturating_sub(1);
        Ok(())
    }

    /// The model's ready sources first; otherwise one `epoll_wait` of the
    /// registered fds bounded by the earlier of the caller's bound and the
    /// model's next happening, repeated until something is ready or the
    /// caller's bound passed. 0 at once when nothing can ever be ready.
    fn wait_timeout(
        &mut self,
        ready: &mut [Ready],
        timeout_ns: Option<u64>,
    ) -> Result<usize, KernelError> {
        self.counters.waits += 1;
        let deadline = timeout_ns.map(|t| monotonic_ns().saturating_add(t));
        loop {
            let now = monotonic_ns();
            self.catch_up(now);
            let n = self.inner.state.borrow_mut().collect(ready);
            if n > 0 {
                self.counters.model_returns += 1;
                return Ok(n);
            }
            let next = self.inner.state.borrow().next_at();
            let next = next.map(|at| self.origin_ns.saturating_add(at));
            let wake = match (deadline, next) {
                (Some(d), Some(n)) => Some(d.min(n)),
                (d, n) => d.or(n),
            };
            if wake.is_none() && self.counters.registered == 0 {
                return Ok(0);
            }
            self.counters.epoll_waits += 1;
            let got = self
                .events
                .wait_ready_within(ready, wake.map(|w| w.saturating_sub(now)))
                .map_err(fail(Op::Wait))?;
            if got > 0 {
                self.counters.other_returns += 1;
                self.counters.other_ready += got as u64;
                return Ok(got);
            }
            if deadline.is_some_and(|d| monotonic_ns() >= d) {
                self.counters.timeouts += 1;
                return Ok(0);
            }
            self.counters.paced_wakes += 1;
        }
    }
}
