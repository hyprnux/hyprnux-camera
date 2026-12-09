//! `capture-real`: real takes on the IPU6 colour camera through the capture
//! crate's real kernel side ([`Uapi`]), never through v4l2-ctl.
//!
//! - `facts`: resolves and chooses the colour path without configuring or
//!   streaming, and prints what the kernel answers (media strings, entities,
//!   pads, links, routing, queue type, buffer capabilities, control limits,
//!   the frame-sync subscriptions).
//! - `stream`: configures the path, starts a stream on a lane, takes frames,
//!   stops, and prints counts and measures (sequence holes, frame-sync
//!   pairing, periods, timestamp flags, wake-ups, CPU time, calls, control
//!   write durations, level statistics, per-line checksums).
//! - `restore`: writes named sensor controls back, each in its range, one
//!   call each, without a stream.
//! - `stream --program FILE` writes control steps at chosen positions in the
//!   frame, and `stream --sched FILE` drives requests through the sensor
//!   crate's scheduler ([`lit`]); every frame's levels are recorded.
//! - `dark-stats`: black level, temporal noise, candidate hot pixels and
//!   row/column spreads of saved dark raw sets ([`dark`]).
//!
//! Only counts and measures leave the tool; raw frames are written only with
//! `--save`, as raw sample files, never as images. No `unsafe` here: every
//! kernel call is in -uapi.

#![forbid(unsafe_code)]

// The crate root of a binary looks for modules beside it, where cargo would
// take them for binaries of their own: they live in capture-real/.
#[path = "capture-real/dark.rs"]
mod dark;
#[path = "capture-real/lit.rs"]
mod lit;

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};

use hyprnux_camera_stack_capture::controls::{CID_ANALOGUE_GAIN, CID_EXPOSURE, CID_VBLANK};
use hyprnux_camera_stack_capture::graph::{self, Want};
use hyprnux_camera_stack_capture::kernel::{
    BufferBytes, ControlInfo, DevNode, Done, ExtControl, FrameSync, Kernel, KernelError, Locked,
    MediaInfo, Memory, Op, PadRef, Ready, SelectionRect, Timestamp, Topology,
};
use hyprnux_camera_stack_capture::stream::{Lane, Outcome, Outcomes, Stream, StreamConfig};
use hyprnux_camera_stack_capture::{Trace, Uapi};
use hyprnux_camera_stack_sensor::ledger::ControlBatch;
use hyprnux_camera_stack_sensor::platform::PlatformDescription;
use hyprnux_camera_stack_sensor::units::Size;
use hyprnux_camera_stack_sensor::Catalog;
use hyprnux_camera_stack_uapi::subdev::{
    MbusFormat, Route, SubdevCaps, SubdevDevice, CID_DIGITAL_GAIN, CID_TEST_PATTERN,
};
use hyprnux_camera_stack_uapi::video::{BufferMapping, PixFormat, VideoCaps, VideoDevice};
use hyprnux_camera_stack_uapi::{
    char_device_path, monotonic_ns, page_size, process_cpu_ns, store_fence, CpuAccess, MappedMemfd,
    SealedMemfd, UapiError, UdmabufDevice, UDMABUF_DEVICE,
};

const SENSOR_FILE: &str = include_str!("../../../../data/sensors/ov08x40.yaml");
const BRIDGE_FILE: &str = include_str!("../../../../data/bridges/intel-cvs.yaml");
const PLATFORM_FILE: &str = include_str!("../../../../data/platforms/ipu6.yaml");

/// The media device driver of the colour path.
const DRIVER: &str = "intel-ipu6";
const WIDTH: u32 = 3856;
const HEIGHT: u32 = 2176;
/// `V4L2_CTRL_FLAG_NEXT_CTRL | V4L2_CTRL_FLAG_NEXT_COMPOUND`.
const NEXT_CTRL: u32 = 0xc000_0000;
/// `V4L2_CID_PRIVACY` (camera class).
const CID_PRIVACY: u32 = 0x009a_0910;
/// The tokens of the stream's sources.
const EVENTS_TOKEN: u64 = 1;
const CAPTURE_TOKEN: u64 = 2;
/// Saturation of a 10-bit sample.
const SATURATED: u64 = 1023;

type Failure = Box<dyn std::error::Error>;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match run(&args) {
        Ok(code) => code,
        Err(e) => {
            println!("error: {e}");
            2
        }
    };
    std::process::exit(code);
}

fn run(args: &[String]) -> Result<i32, Failure> {
    let Some((command, rest)) = args.split_first() else {
        println!(
            "usage: capture-real facts | stream [options] | restore name=value... | dark-stats --sets name=dir,... --out DIR --tag T"
        );
        return Ok(1);
    };
    let options = Options::parse(rest)?;
    match command.as_str() {
        "facts" => facts(),
        "stream" => stream(&options),
        "restore" => restore(rest),
        "refused-probe" => refused_probe(&options),
        "dark-stats" => dark::dark_stats(&options),
        other => Err(format!("unknown command {other}").into()),
    }
}

// ---------------------------------------------------------------- options

#[derive(Debug, Default)]
struct Options {
    map: HashMap<String, String>,
}

impl Options {
    fn parse(args: &[String]) -> Result<Self, Failure> {
        let mut map = HashMap::new();
        let mut it = args.iter();
        while let Some(arg) = it.next() {
            if let Some(key) = arg.strip_prefix("--") {
                let value = it.next().ok_or_else(|| format!("--{key} needs a value"))?;
                map.insert(key.to_owned(), value.clone());
            }
        }
        Ok(Self { map })
    }

    fn text(&self, key: &str) -> Option<&str> {
        self.map.get(key).map(String::as_str)
    }

    fn number(&self, key: &str, default: u64) -> Result<u64, Failure> {
        match self.text(key) {
            Some(v) => Ok(v
                .parse()
                .map_err(|_| format!("--{key}: {v} is no number"))?),
            None => Ok(default),
        }
    }

    /// `a,b` as two numbers.
    fn pair(&self, key: &str) -> Result<Option<(i32, i32)>, Failure> {
        let Some(v) = self.text(key) else {
            return Ok(None);
        };
        let (a, b) = v.split_once(',').ok_or_else(|| format!("--{key}: a,b"))?;
        Ok(Some((a.parse()?, b.parse()?)))
    }
}

// ------------------------------------------------- the counting kernel

/// The real kernel with every seam call counted per operation.
struct Counted {
    inner: Uapi,
    calls: [u64; Op::COUNT],
}

impl Counted {
    fn new() -> Result<Self, KernelError> {
        Ok(Self {
            inner: Uapi::new()?,
            calls: [0; Op::COUNT],
        })
    }

    fn c(&mut self, op: Op) {
        self.calls[op.index()] += 1;
    }

    fn total(&self) -> u64 {
        self.calls.iter().sum()
    }

    fn wait_within(&mut self, ready: &mut [Ready], ns: u64) -> Result<usize, KernelError> {
        self.c(Op::Wait);
        self.inner.wait_within(ready, ns)
    }
}

type Media = <Uapi as Kernel>::Media;

impl Kernel for Counted {
    type Media = <Uapi as Kernel>::Media;
    type Lock = <Uapi as Kernel>::Lock;
    type Subdev = SubdevDevice;
    type Video = VideoDevice;
    type Export = <Uapi as Kernel>::Export;
    type Mapping = BufferMapping;

    fn open_media(&mut self, dev: DevNode) -> Result<Self::Media, KernelError> {
        self.c(Op::OpenMedia);
        self.inner.open_media(dev)
    }
    fn media_info(&mut self, media: &Self::Media) -> Result<MediaInfo, KernelError> {
        self.c(Op::MediaInfo);
        self.inner.media_info(media)
    }
    fn topology(&mut self, media: &Self::Media, into: &mut Topology) -> Result<(), KernelError> {
        self.c(Op::Topology);
        self.inner.topology(media, into)
    }
    fn setup_link(
        &mut self,
        media: &Self::Media,
        source: PadRef,
        sink: PadRef,
        flags: u32,
    ) -> Result<(), KernelError> {
        self.c(Op::SetupLink);
        self.inner.setup_link(media, source, sink, flags)
    }
    fn lock_graph(&mut self, media: &Self::Media) -> Result<Locked<Self::Lock>, KernelError> {
        self.c(Op::LockGraph);
        self.inner.lock_graph(media)
    }
    fn open_subdev(&mut self, dev: DevNode) -> Result<SubdevDevice, KernelError> {
        self.c(Op::OpenSubdev);
        self.inner.open_subdev(dev)
    }
    fn subdev_caps(&mut self, subdev: &SubdevDevice) -> Result<SubdevCaps, KernelError> {
        self.c(Op::SubdevCaps);
        self.inner.subdev_caps(subdev)
    }
    fn set_client_streams(&mut self, subdev: &SubdevDevice) -> Result<(), KernelError> {
        self.c(Op::ClientCap);
        self.inner.set_client_streams(subdev)
    }
    fn subdev_format(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        set: Option<MbusFormat>,
    ) -> Result<MbusFormat, KernelError> {
        self.c(if set.is_some() {
            Op::SetFormat
        } else {
            Op::GetFormat
        });
        self.inner.subdev_format(subdev, pad, set)
    }
    fn subdev_routing(
        &mut self,
        subdev: &SubdevDevice,
        routes: &mut [Route],
    ) -> Result<u32, KernelError> {
        self.c(Op::GetRouting);
        self.inner.subdev_routing(subdev, routes)
    }
    fn set_subdev_routing(
        &mut self,
        subdev: &SubdevDevice,
        routes: &mut [Route],
    ) -> Result<(), KernelError> {
        self.c(Op::SetRouting);
        self.inner.set_subdev_routing(subdev, routes)
    }
    fn subdev_enum_code(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        index: u32,
    ) -> Result<Option<u32>, KernelError> {
        self.c(Op::GetFormat);
        self.inner.subdev_enum_code(subdev, pad, index)
    }
    fn subdev_enum_size(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        code: u32,
        index: u32,
    ) -> Result<Option<(u32, u32)>, KernelError> {
        self.c(Op::GetFormat);
        self.inner.subdev_enum_size(subdev, pad, code, index)
    }
    fn subdev_selection(
        &mut self,
        subdev: &SubdevDevice,
        pad: u32,
        target: u32,
    ) -> Result<SelectionRect, KernelError> {
        self.c(Op::GetFormat);
        self.inner.subdev_selection(subdev, pad, target)
    }
    fn open_video(&mut self, dev: DevNode) -> Result<(VideoDevice, VideoCaps), KernelError> {
        self.c(Op::OpenVideo);
        self.inner.open_video(dev)
    }
    fn set_video_format(
        &mut self,
        video: &VideoDevice,
        format: &PixFormat,
    ) -> Result<PixFormat, KernelError> {
        self.c(Op::VideoFormat);
        self.inner.set_video_format(video, format)
    }
    fn query_control(
        &mut self,
        subdev: &SubdevDevice,
        id: u32,
    ) -> Result<ControlInfo, KernelError> {
        self.c(Op::QueryControl);
        self.inner.query_control(subdev, id)
    }
    fn set_controls(
        &mut self,
        subdev: &SubdevDevice,
        controls: &mut [ExtControl],
    ) -> Result<(), KernelError> {
        self.c(Op::SetControls);
        self.inner.set_controls(subdev, controls)
    }
    fn subscribe_frame_sync(&mut self, subdev: &SubdevDevice) -> Result<(), KernelError> {
        self.c(Op::Subscribe);
        self.inner.subscribe_frame_sync(subdev)
    }
    fn unsubscribe_frame_sync(&mut self, subdev: &SubdevDevice) -> Result<(), KernelError> {
        self.c(Op::Unsubscribe);
        self.inner.unsubscribe_frame_sync(subdev)
    }
    fn dequeue_event(&mut self, subdev: &SubdevDevice) -> Result<Option<FrameSync>, KernelError> {
        self.c(Op::DequeueEvent);
        self.inner.dequeue_event(subdev)
    }
    fn request_buffers(
        &mut self,
        video: &VideoDevice,
        count: u32,
        memory: Memory,
    ) -> Result<(u32, u32), KernelError> {
        self.c(Op::RequestBuffers);
        self.inner.request_buffers(video, count, memory)
    }
    fn export_buffer(
        &mut self,
        video: &VideoDevice,
        index: u32,
    ) -> Result<Self::Export, KernelError> {
        self.c(Op::ExportBuffer);
        self.inner.export_buffer(video, index)
    }
    fn queue(&mut self, video: &VideoDevice, index: u32) -> Result<(), KernelError> {
        self.c(Op::Queue);
        self.inner.queue(video, index)
    }
    fn queue_dmabuf(
        &mut self,
        video: &VideoDevice,
        index: u32,
        fd: BorrowedFd<'_>,
    ) -> Result<(), KernelError> {
        self.c(Op::Queue);
        self.inner.queue_dmabuf(video, index, fd)
    }
    fn map_read_only(
        &mut self,
        video: &VideoDevice,
        index: u32,
    ) -> Result<BufferMapping, KernelError> {
        self.c(Op::MapBuffer);
        self.inner.map_read_only(video, index)
    }
    fn dequeue(&mut self, video: &VideoDevice) -> Result<Option<Done>, KernelError> {
        self.c(Op::Dequeue);
        self.inner.dequeue(video)
    }
    fn stream(&mut self, video: &VideoDevice, on: bool) -> Result<(), KernelError> {
        self.c(if on { Op::StreamOn } else { Op::StreamOff });
        self.inner.stream(video, on)
    }
    fn arm_events(&mut self, subdev: &SubdevDevice, token: u64) -> Result<(), KernelError> {
        self.c(Op::Arm);
        self.inner.arm_events(subdev, token)
    }
    fn arm_capture(&mut self, video: &VideoDevice, token: u64) -> Result<(), KernelError> {
        self.c(Op::Arm);
        self.inner.arm_capture(video, token)
    }
    fn wait(&mut self, ready: &mut [Ready]) -> Result<usize, KernelError> {
        self.c(Op::Wait);
        self.inner.wait(ready)
    }
    fn now(&self) -> Timestamp {
        self.inner.now()
    }
}

// ------------------------------------------------------- the colour path

fn catalog() -> Result<Catalog, Failure> {
    let mut catalog = Catalog::new();
    catalog.load_sensor(Path::new("ov08x40.yaml"), SENSOR_FILE.as_bytes())?;
    catalog.load_bridge(Path::new("intel-cvs.yaml"), BRIDGE_FILE.as_bytes())?;
    catalog.load_platform(Path::new("ipu6.yaml"), PLATFORM_FILE.as_bytes())?;
    Ok(catalog)
}

/// The media device whose driver is intel-ipu6, found through sysfs
/// (MAJOR/MINOR of each media device), never by a node number.
fn find_media(k: &mut Counted) -> Result<(Media, MediaInfo, DevNode), Failure> {
    let mut entries: Vec<PathBuf> = std::fs::read_dir("/sys/bus/media/devices")?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .collect();
    entries.sort();
    for entry in entries {
        let uevent = std::fs::read_to_string(entry.join("uevent"))?;
        let field = |name: &str| {
            uevent
                .lines()
                .find_map(|l| l.strip_prefix(name))
                .and_then(|v| v.parse::<u32>().ok())
        };
        let (Some(major), Some(minor)) = (field("MAJOR="), field("MINOR=")) else {
            continue;
        };
        let dev = DevNode { major, minor };
        let media = k.open_media(dev)?;
        let info = k.media_info(&media)?;
        if info.driver == DRIVER {
            return Ok((media, info, dev));
        }
    }
    Err(format!("no media device with driver {DRIVER}").into())
}

/// The platform file for the PCI device named by the media bus info.
fn platform_for(catalog: &Catalog, info: &MediaInfo) -> Result<PlatformDescription, Failure> {
    let address = info
        .bus_info
        .strip_prefix("PCI:")
        .ok_or_else(|| format!("bus info {} is not PCI", info.bus_info))?;
    if !address
        .bytes()
        .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
    {
        return Err(format!("bus info {} is not a PCI address", info.bus_info).into());
    }
    let read = |name: &str| -> Result<u16, Failure> {
        let text = std::fs::read_to_string(format!("/sys/bus/pci/devices/{address}/{name}"))?;
        let hex = text.trim().trim_start_matches("0x");
        Ok(u16::from_str_radix(hex, 16)?)
    };
    let (vendor, device) = (read("vendor")?, read("device")?);
    println!("pci {address} vendor={vendor:04x} device={device:04x}");
    Ok(catalog
        .platform_for_pci(vendor, device)
        .ok_or_else(|| format!("no platform file for {vendor:04x}:{device:04x}"))?
        .clone())
}

fn dev_path(dev: DevNode) -> String {
    char_device_path(dev.major, dev.minor)
        .map(|p| p.display().to_string())
        .unwrap_or_else(|e| format!("({e})"))
}

fn link_flags(topology: &Topology, id: u32) -> String {
    match topology.links.iter().find(|l| l.id == id) {
        Some(l) => {
            let mut s = format!("{:#x}", l.flags);
            if l.flags & 1 != 0 {
                s.push_str(" ENABLED");
            }
            if l.flags & 2 != 0 {
                s.push_str(" IMMUTABLE");
            }
            if l.flags & 4 != 0 {
                s.push_str(" DYNAMIC");
            }
            s
        }
        None => "absent".to_owned(),
    }
}

fn print_path(path: &graph::Path, topology: &Topology) {
    println!("topology_version={}", path.topology_version);
    for l in &path.listed {
        println!("listed sensor \"{}\" ({:?}): not streamed", l.entity, l.why);
    }
    for note in &path.notes {
        println!("note {note}");
    }
    let mut nodes = vec![("sensor", &path.sensor)];
    nodes.extend(path.bridge.as_ref().map(|b| ("bridge", &b.node)));
    nodes.push(("csi2", &path.csi2));
    nodes.push(("capture", &path.capture));
    for &(role, node) in &nodes {
        println!(
            "path.{role} name=\"{}\" entity={} dev={}:{} node={}",
            node.name,
            node.entity,
            node.dev.major,
            node.dev.minor,
            dev_path(node.dev)
        );
    }
    let (bridge_sink, bridge_source) = path
        .bridge
        .as_ref()
        .map_or((None, None), |b| (Some(b.sink), Some(b.source)));
    println!(
        "path.pads sensor_source={} bridge_sink={bridge_sink:?} bridge_source={bridge_source:?} csi2_sink={} csi2_source={} capture_sink={}",
        path.sensor_source,
        path.csi2_sink,
        path.csi2_source,
        path.capture_sink
    );
    let names: &[&str] = if path.bridge.is_some() {
        &["sensor->bridge", "bridge->csi2", "csi2->capture"]
    } else {
        &["sensor->csi2", "csi2->capture"]
    };
    for (name, &id) in names.iter().zip(&path.links) {
        println!("link {name} id={id} flags={}", link_flags(topology, id));
    }
    for e in &topology.entities {
        let pads: Vec<String> = topology
            .pads
            .iter()
            .filter(|p| p.entity == e.id)
            .map(|p| format!("{}:{:#x}", p.index, p.flags))
            .collect();
        let ours = nodes.iter().any(|(_, n)| n.entity == e.id);
        if ours {
            println!(
                "entity {} \"{}\" function={:#x} pads(index:flags)=[{}]",
                e.id,
                e.name,
                e.function,
                pads.join(" ")
            );
        }
    }
}

fn control_name(id: u32) -> &'static str {
    match id {
        0x0098_0911 => "exposure",
        0x0098_0914 => "horizontal_flip",
        0x0098_0915 => "vertical_flip",
        0x009a_0910 => "privacy",
        0x009a_0922 => "camera_orientation",
        0x009a_0923 => "camera_sensor_rotation",
        0x009e_0901 => "vertical_blanking",
        0x009e_0902 => "horizontal_blanking",
        0x009e_0903 => "analogue_gain",
        0x009f_0901 => "link_frequency",
        0x009f_0902 => "pixel_rate",
        0x009f_0903 => "test_pattern",
        0x009f_0905 => "digital_gain",
        _ => "?",
    }
}

fn print_control(prefix: &str, c: &ControlInfo) {
    println!(
        "{prefix} {:#010x} {} min={} max={} step={} default={} flags={:#x}",
        c.id,
        control_name(c.id),
        c.minimum,
        c.maximum,
        c.step,
        c.default_value,
        c.flags
    );
}

/// Every control of `subdev` (QUERY_EXT_CTRL with NEXT_CTRL).
fn list_controls(prefix: &str, subdev: &SubdevDevice) {
    let mut id = 0u32;
    let mut count = 0;
    loop {
        match subdev.query_control(id | NEXT_CTRL) {
            Ok(c) => {
                print_control(prefix, &c);
                count += 1;
                if c.id <= id || count > 64 {
                    break;
                }
                id = c.id;
            }
            Err(e) => {
                println!("{prefix} end after {count} controls: {e}");
                break;
            }
        }
    }
}

fn caps_text(caps: u32) -> String {
    let names = [
        (1, "MMAP"),
        (2, "USERPTR"),
        (4, "DMABUF"),
        (8, "REQUESTS"),
        (16, "ORPHANED_BUFS"),
        (32, "M2M_HOLD"),
        (64, "MMAP_CACHE_HINTS"),
        (128, "MAX_NUM_BUFFERS"),
        (256, "REMOVE_BUFS"),
    ];
    let set: Vec<&str> = names
        .iter()
        .filter(|(bit, _)| caps & bit != 0)
        .map(|(_, n)| *n)
        .collect();
    format!("{caps:#x} [{}]", set.join(" "))
}

fn fourcc(v: u32) -> String {
    v.to_le_bytes()
        .iter()
        .map(|b| {
            if b.is_ascii_graphic() {
                char::from(*b)
            } else {
                '.'
            }
        })
        .collect()
}

fn result_text<T>(r: &Result<T, KernelError>) -> String {
    match r {
        Ok(_) => "ok".to_owned(),
        Err(e) => format!("refused {:?} ({})", e.errno, e.errno),
    }
}

// ------------------------------------------------------------------ facts

fn facts() -> Result<i32, Failure> {
    let catalog = catalog()?;
    let mut k = Counted::new()?;
    let (media, info, dev) = find_media(&mut k)?;
    println!(
        "media dev={}:{} node={} driver=\"{}\" model=\"{}\" bus_info=\"{}\" media_version={:#x}",
        dev.major,
        dev.minor,
        dev_path(dev),
        info.driver,
        info.model,
        info.bus_info,
        info.media_version
    );
    let platform = platform_for(&catalog, &info)?;
    let mut topology = Topology::default();
    k.topology(&media, &mut topology)?;
    println!(
        "topology entities={} interfaces={} pads={} links={}",
        topology.entities.len(),
        topology.interfaces.len(),
        topology.pads.len(),
        topology.links.len()
    );
    let path = graph::find(
        &mut k,
        &topology,
        &info,
        &catalog,
        &platform,
        &mut Trace::new(),
    )?;
    print_path(&path, &topology);
    let format = graph::choose(&path, &catalog, Size::new(WIDTH, HEIGHT)?)?;
    println!(
        "choose {}x{} code={:#x} field={}",
        format.width, format.height, format.code, format.field
    );

    // Read-only calls on the path's nodes.
    let sensor = k.open_subdev(path.sensor.dev)?;
    let bridge = match &path.bridge {
        Some(b) => Some((k.open_subdev(b.node.dev)?, b.sink, b.source)),
        None => None,
    };
    let csi2 = k.open_subdev(path.csi2.dev)?;
    let mut pads = vec![("sensor", &sensor, path.sensor_source)];
    if let Some((subdev, sink, source)) = &bridge {
        pads.push(("bridge", subdev, *sink));
        pads.push(("bridge", subdev, *source));
    }
    pads.push(("csi2", &csi2, path.csi2_sink));
    pads.push(("csi2", &csi2, path.csi2_source));
    for &(role, subdev, pad) in &pads {
        match k.subdev_format(subdev, pad, None) {
            Ok(f) => println!(
                "g_fmt {role} pad {pad}: {}x{} code={:#x} field={}",
                f.width, f.height, f.code, f.field
            ),
            Err(e) => println!("g_fmt {role} pad {pad}: {e}"),
        }
    }
    let mut subdevs = vec![("sensor", &sensor)];
    subdevs.extend(bridge.as_ref().map(|(subdev, _, _)| ("bridge", subdev)));
    subdevs.push(("csi2", &csi2));
    for &(role, subdev) in &subdevs {
        match k.subdev_caps(subdev) {
            Ok(c) => println!(
                "querycap {role} version={:#x} capabilities={:#x} streams={}",
                c.version,
                c.capabilities,
                c.capabilities & 2 != 0
            ),
            Err(e) => println!("querycap {role}: {e}"),
        }
    }
    let mut routes = [Route::default(); 16];
    let before = k.subdev_routing(&csi2, &mut routes);
    println!(
        "csi2 g_routing before client cap: {} routes={:?}",
        result_text(&before),
        before.ok()
    );
    let cap = k.set_client_streams(&csi2);
    println!("csi2 s_client_cap(streams): {}", result_text(&cap));
    let after = k.subdev_routing(&csi2, &mut routes);
    println!(
        "csi2 g_routing after client cap: {} routes={:?}",
        result_text(&after),
        after.ok()
    );
    if let Ok(n) = after {
        for r in routes.iter().take(n as usize) {
            println!(
                "route {}/{} -> {}/{} flags={:#x}",
                r.sink_pad, r.sink_stream, r.source_pad, r.source_stream, r.flags
            );
        }
    }

    let (video, caps) = k.open_video(path.capture.dev)?;
    println!(
        "capture capabilities={:#x} device_caps={:#x} single_planar={} multi_planar={} streaming={} io_mc={}",
        caps.capabilities,
        caps.device_caps,
        caps.device_caps & 0x1 != 0,
        caps.device_caps & 0x1000 != 0,
        caps.device_caps & 0x0400_0000 != 0,
        caps.device_caps & 0x2000_0000 != 0
    );
    match video.format() {
        Ok(f) => println!(
            "capture g_fmt {}x{} pixelformat={} ({:#x}) field={} bytesperline={} sizeimage={}",
            f.width,
            f.height,
            fourcc(f.pixelformat),
            f.pixelformat,
            f.field,
            f.bytesperline,
            f.sizeimage
        ),
        Err(e) => println!("capture g_fmt: {e}"),
    }
    for memory in [Memory::Mmap, Memory::Dmabuf] {
        match k.request_buffers(&video, 0, memory) {
            Ok((count, caps)) => println!(
                "capture reqbufs(0, {memory:?}) count={count} caps={}",
                caps_text(caps)
            ),
            Err(e) => println!("capture reqbufs(0, {memory:?}): {e}"),
        }
    }

    for &(role, subdev) in &subdevs {
        list_controls(&format!("ctrl {role}"), subdev);
    }
    for id in [CID_EXPOSURE, CID_ANALOGUE_GAIN, CID_VBLANK] {
        match k.query_control(&sensor, id) {
            Ok(c) => print_control("query3 sensor", &c),
            Err(e) => println!("query3 sensor {id:#x}: {e}"),
        }
    }
    if let Some((bridge, _, _)) = &bridge {
        match bridge.query_control(CID_PRIVACY) {
            Ok(c) => print_control("privacy bridge", &c),
            Err(e) => println!("privacy bridge: {e}"),
        }
    }

    for &(role, subdev) in subdevs.iter().rev() {
        let r = k.subscribe_frame_sync(subdev);
        println!("frame_sync subscribe {role}: {}", result_text(&r));
        if r.is_ok() {
            let u = k.unsubscribe_frame_sync(subdev);
            println!("frame_sync unsubscribe {role}: {}", result_text(&u));
        }
    }
    println!("calls total={}", k.total());
    Ok(0)
}

// ---------------------------------------------------------------- restore

/// The controls `restore` may write, in the order it writes them.
const RESTORABLE: [(&str, u32); 5] = [
    ("vertical_blanking", CID_VBLANK),
    ("exposure", CID_EXPOSURE),
    ("analogue_gain", CID_ANALOGUE_GAIN),
    ("digital_gain", CID_DIGITAL_GAIN),
    ("test_pattern", CID_TEST_PATTERN),
];

/// Opens the colour sensor's sub-device by name through the graph.
fn open_sensor(k: &mut Counted) -> Result<(SubdevDevice, graph::Path), Failure> {
    let catalog = catalog()?;
    let (media, info, _) = find_media(k)?;
    let platform = platform_for(&catalog, &info)?;
    let mut topology = Topology::default();
    k.topology(&media, &mut topology)?;
    let path = graph::find(k, &topology, &info, &catalog, &platform, &mut Trace::new())?;
    let sensor = k.open_subdev(path.sensor.dev)?;
    Ok((sensor, path))
}

/// One control written alone, in its range; the duration and the outcome.
fn write_one(sensor: &SubdevDevice, id: u32, value: i64) -> Result<(u64, i32), Failure> {
    let info = sensor.query_control(id)?;
    if value < info.minimum || value > info.maximum {
        return Err(format!(
            "{} = {value} is outside {}..{}: not written",
            control_name(id),
            info.minimum,
            info.maximum
        )
        .into());
    }
    let step = i64::try_from(info.step).unwrap_or(1).max(1);
    if (value - info.minimum) % step != 0 {
        return Err(format!("{} = {value} is off the step {step}", control_name(id)).into());
    }
    let mut c = [ExtControl::new(id, i32::try_from(value)?)];
    let t0 = monotonic_ns();
    let r = sensor.set_controls(&mut c);
    let ns = monotonic_ns() - t0;
    r?;
    Ok((ns, c[0].value()))
}

fn restore(args: &[String]) -> Result<i32, Failure> {
    let mut wanted: HashMap<&str, i64> = HashMap::new();
    for a in args {
        let (name, value) = a
            .split_once('=')
            .ok_or_else(|| format!("{a}: name=value"))?;
        if !RESTORABLE.iter().any(|(n, _)| *n == name) {
            return Err(format!("{name} is not a control restore writes").into());
        }
        wanted.insert(name, value.parse()?);
    }
    let mut k = Counted::new()?;
    let (sensor, path) = open_sensor(&mut k)?;
    println!(
        "restore on \"{}\" {}",
        path.sensor.name,
        dev_path(path.sensor.dev)
    );
    let mut failed = 0;
    for (name, id) in RESTORABLE {
        let Some(&value) = wanted.get(name) else {
            continue;
        };
        match write_one(&sensor, id, value) {
            Ok((ns, now)) => println!("restore {name}={value} ok ({ns} ns, driver holds {now})"),
            Err(e) => {
                failed += 1;
                println!("restore {name}={value} FAILED: {e}");
            }
        }
    }
    Ok(if failed == 0 { 0 } else { 3 })
}

// ---------------------------------------------------------- refused probe

/// `V4L2_CID_HBLANK` (image-source class; read-only on this sensor).
const CID_HBLANK: u32 = 0x009e_0902;
/// `V4L2_CTRL_FLAG_READ_ONLY`.
const FLAG_READ_ONLY: u32 = 0x0004;

/// The value of control `name` in a `v4l2-ctl -L` print.
fn listed_value(text: &str, name: &str) -> Option<i64> {
    text.lines().find_map(|line| {
        let mut words = line.split_whitespace();
        if words.next()? != name {
            return None;
        }
        words.find_map(|w| w.strip_prefix("value=")?.parse().ok())
    })
}

/// M9, the one deliberate refused write: one S_EXT_CTRLS on the sensor
/// carrying [analogue_gain, horizontal_blanking], each at the value the
/// sensor holds now (read by take.sh with `v4l2-ctl -L` into
/// `<out>/ctrls-before.txt`), so that nothing changes even if the kernel
/// applies a control. Written only when the gain is in range and the
/// driver flags horizontal_blanking read-only. No stream.
fn refused_probe(o: &Options) -> Result<i32, Failure> {
    let out = PathBuf::from(o.text("out").ok_or("refused-probe needs --out")?);
    let listed = std::fs::read_to_string(out.join("ctrls-before.txt"))?;
    let gain = listed_value(&listed, "analogue_gain").ok_or("no analogue_gain value listed")?;
    let hblank = listed_value(&listed, "horizontal_blanking")
        .ok_or("no horizontal_blanking value listed")?;
    println!("refused-probe: listed before analogue_gain={gain} horizontal_blanking={hblank}");
    let mut k = Counted::new()?;
    let (sensor, path) = open_sensor(&mut k)?;
    println!(
        "refused-probe on \"{}\" {}",
        path.sensor.name,
        dev_path(path.sensor.dev)
    );
    let g = k.query_control(&sensor, CID_ANALOGUE_GAIN)?;
    let h = k.query_control(&sensor, CID_HBLANK)?;
    print_control("refused-probe query", &g);
    print_control("refused-probe query", &h);
    if gain < g.minimum || gain > g.maximum {
        println!("refused-probe: analogue_gain {gain} outside its range: nothing written");
        return Ok(5);
    }
    if h.flags & FLAG_READ_ONLY == 0 {
        println!("refused-probe: horizontal_blanking is not read-only: nothing written");
        return Ok(5);
    }
    let mut c = [
        ExtControl::new(CID_ANALOGUE_GAIN, i32::try_from(gain)?),
        ExtControl::new(CID_HBLANK, i32::try_from(hblank)?),
    ];
    let t0 = monotonic_ns();
    let r = k.set_controls(&sensor, &mut c);
    let ns = monotonic_ns() - t0;
    match r {
        Ok(()) => {
            println!(
                "refused-probe: [analogue_gain={gain}, horizontal_blanking={hblank}] ACCEPTED in {ns} ns, values now [{}, {}]",
                c[0].value(),
                c[1].value()
            );
            Ok(7)
        }
        Err(e) => {
            let (idx, count) = e
                .controls
                .map_or((None, None), |x| (Some(x.error_idx), Some(x.count)));
            println!(
                "refused-probe: [analogue_gain={gain}, horizontal_blanking={hblank}] refused in {ns} ns: op={} errno={:?} ({}) error_idx={idx:?} count={count:?} written={:?}",
                e.op.name(),
                e.errno,
                e.errno,
                e.controls.map(|x| x.written())
            );
            Ok(0)
        }
    }
}

// ----------------------------------------------------------------- stream

/// Where a captured frame's bytes are read from.
enum Source<'a> {
    /// A read-only mapping (lane L1, or an exported dma-buf on L0a).
    Mapping(&'a BufferMapping),
    /// The memfd behind an imported udmabuf (lane L0b).
    Memfd(&'a MappedMemfd),
}

impl Source<'_> {
    fn load(&self, offset: usize) -> u64 {
        match self {
            Source::Mapping(m) => BufferBytes::load_u64(*m, offset),
            Source::Memfd(m) => m.load_u64(offset),
        }
        .unwrap_or(0)
    }
}

/// Level statistics of one frame from a sparse sample (every 16th pixel of
/// every 16th line pair), per Bayer channel of GRBG: Gr, R, B, Gb.
/// Also the green mean (Gr and Gb) of [`BANDS`] horizontal bands, top to
/// bottom, to see a change that lands part-way down a rolling-shutter frame.
#[derive(Debug, Default, Clone, Copy)]
struct Levels {
    sum: [u64; 4],
    saturated: [u64; 4],
    count: u64,
    max: u64,
    band_green: [u64; BANDS],
    band_count: [u64; BANDS],
}

/// Horizontal bands of the per-band green means.
const BANDS: usize = 8;

/// The same over the whole frame (`--levels full`): every sample of every
/// line pair, about 2.1 million per channel, so a frame mean resolves a
/// fraction of one DN.
fn levels_full(src: &Source<'_>, stride: usize) -> Levels {
    let mut l = Levels::default();
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    for y in (0..h - 1).step_by(2) {
        let band = (y * BANDS / h).min(BANDS - 1);
        let mut sum = [0u64; 4];
        let mut saturated = [0u64; 4];
        let mut max = 0;
        // Four samples per word: x, x + 1, x + 2, x + 3 (Gr R Gr R on the
        // even line, B Gb B Gb on the odd one).
        for x in (0..w).step_by(4) {
            let even = src.load(y * stride + x * 2);
            let odd = src.load((y + 1) * stride + x * 2);
            for shift in [0, 32] {
                let samples = [
                    (even >> shift) & 0xffff,
                    (even >> (shift + 16)) & 0xffff,
                    (odd >> shift) & 0xffff,
                    (odd >> (shift + 16)) & 0xffff,
                ];
                for (c, v) in samples.into_iter().enumerate() {
                    sum[c] += v;
                    saturated[c] += u64::from(v >= SATURATED);
                    max = max.max(v);
                }
            }
        }
        for c in 0..4 {
            l.sum[c] += sum[c];
            l.saturated[c] += saturated[c];
        }
        l.max = l.max.max(max);
        l.band_green[band] += sum[0] + sum[3];
        l.band_count[band] += w as u64;
        l.count += w as u64 / 2;
    }
    l
}

fn levels(src: &Source<'_>, stride: usize) -> Levels {
    let mut l = Levels::default();
    let (w, h) = (WIDTH as usize, HEIGHT as usize);
    for y in (0..h - 1).step_by(16) {
        let band = (y * BANDS / h).min(BANDS - 1);
        for x in (0..w).step_by(16) {
            let even = src.load(y * stride + x * 2);
            let odd = src.load((y + 1) * stride + x * 2);
            let samples = [
                even & 0xffff,
                (even >> 16) & 0xffff,
                odd & 0xffff,
                (odd >> 16) & 0xffff,
            ];
            for (c, v) in samples.into_iter().enumerate() {
                l.sum[c] += v;
                l.saturated[c] += u64::from(v >= SATURATED);
                l.max = l.max.max(v);
            }
            l.band_green[band] += samples[0] + samples[3];
            l.band_count[band] += 2;
            l.count += 1;
        }
    }
    l
}

fn mix(h: u64, w: u64) -> u64 {
    (h ^ w).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29)
}

/// Per-line checksums of the image bytes (padding excluded) into `lines`;
/// returns the frame digest.
/// `mask` keeps the same bits of each 16-bit sample (0xffff: every bit).
fn line_sums(src: &Source<'_>, stride: usize, lines: &mut [u64], mask: u16) -> u64 {
    let bytes = WIDTH as usize * 2;
    let wide = u64::from(mask) * 0x0001_0001_0001_0001;
    let mut digest = 0u64;
    for (y, line) in lines.iter_mut().enumerate() {
        let base = y * stride;
        let mut h = 0x243f_6a88_85a3_08d3u64;
        for x in (0..bytes).step_by(8) {
            h = mix(h, src.load(base + x) & wide);
        }
        *line = h;
        digest = mix(digest, h ^ y as u64);
    }
    digest
}

fn save_frame(src: &Source<'_>, stride: usize, file: &Path) -> Result<(), Failure> {
    let len = stride * HEIGHT as usize;
    let mut bytes = Vec::with_capacity(len);
    for offset in (0..len).step_by(8) {
        bytes.extend_from_slice(&src.load(offset).to_le_bytes());
    }
    std::fs::write(file, &bytes)?;
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct FrameRec {
    sequence: u32,
    /// The buffer timestamp as the kernel gave it.
    raw_ns: u64,
    flags: u32,
    bytesused: u32,
    slot: usize,
    /// CLOCK_MONOTONIC when the loop got it.
    seen_ns: u64,
    digest: u64,
    read_ns: u64,
}

#[derive(Debug, Clone, Copy)]
struct SofRec {
    frame: u32,
    ts: u64,
    seen_ns: u64,
    segment: usize,
}

#[derive(Debug, Clone)]
struct WriteRec {
    frame: u32,
    start_after_sof: u64,
    end_after_sof: u64,
    duration: u64,
    errno: Option<String>,
}

fn percentile(sorted: &[u64], p: f64) -> u64 {
    if sorted.is_empty() {
        return 0;
    }
    let i = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[i.min(sorted.len() - 1)]
}

fn summary(name: &str, values: &[u64], unit_ns: bool) -> String {
    let mut v = values.to_vec();
    v.sort_unstable();
    let f = |x: u64| {
        if unit_ns {
            format!("{:.3}ms", x as f64 / 1e6)
        } else {
            x.to_string()
        }
    };
    format!(
        "{name}: n={} min={} p50={} p95={} p99={} max={}",
        v.len(),
        f(*v.first().unwrap_or(&0)),
        f(percentile(&v, 0.5)),
        f(percentile(&v, 0.95)),
        f(percentile(&v, 0.99)),
        f(*v.last().unwrap_or(&0))
    )
}

/// The buffers of lane L0b: memfds the tool allocates, each turned into a
/// udmabuf, kept mapped for the reads.
struct Imported {
    maps: Vec<MappedMemfd>,
    fds: Vec<OwnedFd>,
}

fn import_buffers(count: usize, size: u64) -> Result<Imported, Failure> {
    let device = UdmabufDevice::open(Path::new(UDMABUF_DEVICE))?;
    let size = size.div_ceil(page_size()) * page_size();
    let mut maps = Vec::new();
    let mut fds = Vec::new();
    for _ in 0..count {
        let memfd = SealedMemfd::create(c"capture-real-l0b", size)?;
        let dmabuf = device.create(&memfd)?;
        fds.push(dmabuf.as_fd().try_clone_to_owned()?);
        let mapped = memfd.into_mapped()?;
        // No dirty line of ours may later land over what the device writes.
        mapped.write_back(0..mapped.len());
        maps.push(mapped);
    }
    store_fence();
    Ok(Imported { maps, fds })
}

/// The vertical-blanking plan: (value, frames to hold).
fn vblank_plan(text: Option<&str>) -> Result<Vec<(i64, u64)>, Failure> {
    let Some(text) = text else {
        return Ok(Vec::new());
    };
    text.split(',')
        .map(|part| {
            let (v, n) = part
                .split_once(':')
                .ok_or_else(|| format!("--vblank {part}: value:frames"))?;
            Ok((v.parse()?, n.parse()?))
        })
        .collect()
}

#[allow(clippy::too_many_lines)]
fn stream(o: &Options) -> Result<i32, Failure> {
    let mut frames = o.number("frames", 300)?;
    let buffers = u32::try_from(o.number("buffers", 4)?)?;
    let lane_name = o.text("lane").unwrap_or("map").to_owned();
    let tag = o.text("tag").unwrap_or("take").to_owned();
    let out_dir = PathBuf::from(o.text("out").unwrap_or("."));
    let program = o
        .text("program")
        .map(|p| lit::parse_program(Path::new(p)))
        .transpose()?;
    let program_from = o.number("program-from", 8)?;
    let sched_states = o
        .text("sched")
        .map(|p| lit::parse_states(Path::new(p)))
        .transpose()?;
    let sched_every = o.number("sched-every", 4)?;
    let sched_changes = o.number("sched-changes", 100)?;
    let mut stats_every = o.number("stats-every", 0)?;
    // `--levels full`: whole-frame means instead of the sparse sample.
    let full_levels = match o.text("levels") {
        None | Some("sparse") => false,
        Some("full") => true,
        Some(other) => return Err(format!("--levels {other}: sparse or full").into()),
    };
    if program.is_some() || sched_states.is_some() {
        // Every frame's levels: the analysis needs them all.
        stats_every = 1;
    }
    let sums_every = o.number("checksum-every", 0)?;
    let save = o.number("save", 0)?;
    let save_dir = o.text("save-dir").map(PathBuf::from);
    let save_from = o.number("save-from", 10)?;
    let max_ns = o.number("max-seconds", 120)? * 1_000_000_000;
    let stall_ns = o.number("stall-ms", 1000)? * 1_000_000;
    let line_ns = o.number("line-ns", 14_000)?;
    let writes = o.number("writes", 0)?;
    let every = o.number("every", 3)?.max(1);
    let write_from = o.number("write-from", 10)?;
    let pair_a = o.pair("pair-a")?.unwrap_or((1000, 256));
    let pair_b = o.pair("pair-b")?.unwrap_or((2000, 1024));
    let late_ns = o.number("late-ms", 20)? * 1_000_000;
    let probe_gain = o.text("probe-refused").map(str::parse::<i32>).transpose()?;
    let plan = vblank_plan(o.text("vblank"))?;
    let test_pattern = o.text("test-pattern").map(str::parse::<i32>).transpose()?;
    let mask = match o.text("mask") {
        Some(m) => u16::from_str_radix(m.trim_start_matches("0x"), 16)?,
        None => 0xffff,
    };
    let mut presets: Vec<(u32, i64)> = Vec::new();
    if let Some(list) = o.text("set") {
        for item in list.split(',') {
            let (name, value) = item
                .split_once('=')
                .ok_or_else(|| format!("--set {item}: name=value"))?;
            let id = RESTORABLE
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, id)| *id)
                .ok_or_else(|| format!("--set {name}: not a control this tool writes"))?;
            presets.push((id, value.parse()?));
        }
    }
    if save > 0 {
        let dir = save_dir.as_ref().ok_or("--save needs --save-dir")?;
        if !dir.is_dir() {
            return Err(format!("{} is not a directory", dir.display()).into());
        }
    }

    let catalog = catalog()?;
    let mut k = Counted::new()?;
    let (media, info, _) = find_media(&mut k)?;
    let platform = platform_for(&catalog, &info)?;
    let want = Want {
        catalog: &catalog,
        platform: &platform,
        size: Size::new(WIDTH, HEIGHT)?,
        packed: false,
    };
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let t_configure = monotonic_ns();
    let started = graph::start(&mut k, &media, want, &mut topology, &mut trace);
    let configure_ns = monotonic_ns() - t_configure;
    let (path, opened) = match started {
        Ok(v) => v,
        Err(e) => {
            println!("graph start refused: {e}");
            print_trace("configure", &mut trace);
            return Ok(4);
        }
    };
    print_path(&path, &topology);
    let format = opened.format;
    println!(
        "configured in {:.3}ms: capture s_fmt answer {}x{} pixelformat={} ({:#x}) field={} bytesperline={} sizeimage={} streams_csi2={} device_caps={:#x}",
        configure_ns as f64 / 1e6,
        format.width,
        format.height,
        fourcc(format.pixelformat),
        format.pixelformat,
        format.field,
        format.bytesperline,
        format.sizeimage,
        opened.streams,
        opened.caps.device_caps
    );
    print_trace("configure", &mut trace);
    for id in [CID_EXPOSURE, CID_ANALOGUE_GAIN, CID_VBLANK] {
        if let Ok(c) = opened.sensor.query_control(id) {
            print_control("after-configure sensor", &c);
        }
    }

    for (id, v) in &presets {
        match write_one(&opened.sensor, *id, *v) {
            Ok((ns, now)) => println!(
                "{}={v} written before STREAMON ({ns} ns, holds {now})",
                control_name(*id)
            ),
            Err(e) => {
                println!("{}={v} FAILED: {e}", control_name(*id));
                return Ok(5);
            }
        }
    }
    // The scheduler (L2): its first state is written before STREAMON, as
    // the daemon's warm start would.
    let mut sched = match sched_states {
        Some(states) => {
            let sensor = catalog
                .sensor("ov08x40")
                .ok_or("the catalog has no ov08x40 file")?;
            // The frame every request keeps: vertical_blanking on its grid.
            let vblank = o.number("sched-vblank", 324)?;
            let s = lit::Sched::new(
                sensor,
                HEIGHT + u32::try_from(vblank)?,
                states,
                sched_every,
                sched_changes,
                o.number("sched-seed", 0x5eed_c0de)?,
            )?;
            let (e, g) = s.initial();
            for (id, v) in [
                (CID_VBLANK, i64::try_from(vblank)?),
                (CID_EXPOSURE, i64::from(e)),
                (CID_ANALOGUE_GAIN, i64::from(g)),
            ] {
                match write_one(&opened.sensor, id, v) {
                    Ok((ns, now)) => println!(
                        "sched start: {}={v} written before STREAMON ({ns} ns, holds {now})",
                        control_name(id)
                    ),
                    Err(e) => {
                        println!("sched start: {}={v} FAILED: {e}", control_name(id));
                        return Ok(5);
                    }
                }
            }
            frames = frames.max(sched_changes * sched_every + 24);
            Some(s)
        }
        None => None,
    };
    let mut program_recs: Vec<lit::ProgramRec> = Vec::new();
    // (step index, its frame_sync frame) of the next step.
    let mut program_next: Option<(usize, u64)> = program.as_ref().map(|_| (0, program_from));
    if let Some(steps) = &program {
        let total: u64 = steps.iter().map(|s| s.hold).sum();
        frames = frames.max(program_from + total + 4);
        println!(
            "program: {} steps from frame {program_from}, {total} frames",
            steps.len()
        );
    }
    // A program write waiting for its position in the frame:
    // (due on CLOCK_MONOTONIC, step, frame, frame_sync stamp).
    let mut pending: Option<(u64, usize, u32, u64)> = None;
    if mask != 0xffff {
        println!("checksums keep the sample bits {mask:#06x}");
    }
    if let Some(v) = test_pattern {
        match write_one(&opened.sensor, CID_TEST_PATTERN, i64::from(v)) {
            Ok((ns, now)) => {
                println!("test_pattern={v} written before STREAMON ({ns} ns, holds {now})")
            }
            Err(e) => {
                println!("test_pattern={v} FAILED: {e}");
                return Ok(5);
            }
        }
    }

    let stride = format.bytesperline as usize;
    let image = u64::from(format.bytesperline) * u64::from(format.height);
    let mut imported = None;
    let lane = match lane_name.as_str() {
        "map" => Lane::Map,
        "export" => Lane::Export,
        "import" => {
            let size = u64::from(format.sizeimage).max(image);
            let bufs = import_buffers(buffers as usize, size)?;
            let mut fds: [Option<OwnedFd>; 6] = Default::default();
            for (slot, fd) in fds.iter_mut().zip(&bufs.fds) {
                *slot = Some(fd.try_clone()?);
            }
            println!(
                "lane import: {} udmabufs of {} bytes",
                bufs.fds.len(),
                size.div_ceil(page_size()) * page_size()
            );
            imported = Some(bufs);
            Lane::Import(fds)
        }
        other => return Err(format!("unknown lane {other}").into()),
    };
    let config = StreamConfig {
        buffers,
        readout_ns: u64::from(format.height) * line_ns,
        period_ns: 35_000_000,
        events_token: EVENTS_TOKEN,
        capture_token: CAPTURE_TOKEN,
        warm: ControlBatch::new(),
        fallback: o.text("fallback") == Some("on"),
    };
    let calls_before_start = k.total();
    let t_start = monotonic_ns();
    let mut stream = match Stream::start_with(&mut k, opened, &path, config, lane, trace) {
        Ok(s) => s,
        Err(e) => {
            println!("stream start refused: {e}");
            return Ok(6);
        }
    };
    println!(
        "stream started in {:.3}ms lane={lane_name} buffer_caps={} orphaned={} sync_source={:?} start_calls={}",
        (monotonic_ns() - t_start) as f64 / 1e6,
        caps_text(stream.buffer_caps()),
        stream.orphaned_buffers(),
        stream.sync_source(),
        k.total() - calls_before_start
    );
    if let Some(l) = stream.driver_limits() {
        for c in [l.exposure, l.analogue_gain, l.vblank]
            .into_iter()
            .flatten()
        {
            print_control("start limits", &c);
        }
    }
    print_trace("start", stream.trace_mut());

    // L0a: the CPU reads each exported dma-buf through its own mapping.
    let mut export_maps: Vec<Option<BufferMapping>> = Vec::new();
    if lane_name == "export" && (stats_every > 0 || sums_every > 0 || save > 0) {
        for slot in 0..buffers as usize {
            let m = stream.export(slot).map(|e| e.map_read_only());
            match m {
                Some(Ok(m)) => export_maps.push(Some(m)),
                Some(Err(e)) => {
                    println!("export slot {slot}: cannot map the dma-buf: {e}");
                    export_maps.push(None);
                }
                None => export_maps.push(None),
            }
        }
    }

    let mut frames_rec: Vec<FrameRec> = Vec::with_capacity(frames as usize + 8);
    let mut sofs: Vec<SofRec> = Vec::with_capacity(frames as usize * 2 + 16);
    let mut write_recs: Vec<WriteRec> = Vec::with_capacity(writes as usize);
    let mut level_rows: Vec<(u32, Levels)> = Vec::new();
    let mut lines = vec![0u64; HEIGHT as usize];
    let mut first_lines: Option<(u32, Vec<u64>)> = None;
    let mut saved = 0u64;
    let mut buffer_errors = 0u64;
    let mut stalls = 0u32;
    let mut wakes = 0u64;
    let mut stop_note = String::from("frames reached");
    let mut ready = [Ready::default(); 8];
    let mut out = Outcomes::new();
    let mut back = Outcomes::new();
    let mut probe_done = probe_gain.is_none();
    let mut last_write_frame = 0u32;
    let mut segment = 0usize;
    let mut segment_left = plan.first().map_or(0, |p| p.1);
    let mut segment_started = plan.is_empty();
    let mut sof_index = 0u64;
    let calls0 = k.total();
    let cpu0 = process_cpu_ns();
    let wall0 = monotonic_ns();
    let mut stopped = false;

    'run: while (frames_rec.len() as u64) < frames {
        if monotonic_ns() - wall0 > max_ns {
            stop_note = "max-seconds reached".to_owned();
            break;
        }
        // A program write waiting for its position bounds the wait.
        let bound = pending.map_or(stall_ns, |(due, ..)| {
            due.saturating_sub(monotonic_ns()).min(stall_ns)
        });
        let n = k.wait_within(&mut ready, bound)?;
        if let Some((due, step, frame, sof_ns)) = pending {
            if monotonic_ns() >= due {
                pending = None;
                if let Some(steps) = &program {
                    program_recs.push(lit::write_step(
                        &stream.opened().sensor,
                        &steps[step],
                        step,
                        frame,
                        sof_ns,
                    ));
                    k.c(Op::SetControls);
                }
                if n == 0 {
                    continue;
                }
            }
        }
        if n == 0 {
            stalls += 1;
            println!(
                "stall: nothing ready for {} ms (stall {stalls})",
                stall_ns / 1_000_000
            );
            if stalls >= 2 {
                stop_note = "stalled twice".to_owned();
                break;
            }
            continue;
        }
        wakes += 1;
        for &r in &ready[..n] {
            out.clear();
            stream.on_ready(&mut k, r, &mut out);
            let items: Vec<Outcome> = out.iter().collect();
            for outcome in items {
                match outcome {
                    Outcome::StartOfFrame { ts, frame } => {
                        let seen = monotonic_ns();
                        sofs.push(SofRec {
                            frame,
                            ts: ts.ns(),
                            seen_ns: seen,
                            segment,
                        });
                        sof_index += 1;
                        // The scheduler's window (L2).
                        if let Some(s) = sched.as_mut() {
                            let before = s.calls.len();
                            s.on_sof(&stream.opened().sensor, frame, ts.ns());
                            for _ in before..s.calls.len() {
                                k.c(Op::SetControls);
                            }
                        }
                        // The program's next step.
                        if let (Some(steps), Some((step, at))) = (&program, program_next) {
                            if u64::from(frame) >= at {
                                let s = &steps[step];
                                if s.pos_ns == 0 {
                                    program_recs.push(lit::write_step(
                                        &stream.opened().sensor,
                                        s,
                                        step,
                                        frame,
                                        ts.ns(),
                                    ));
                                    k.c(Op::SetControls);
                                } else {
                                    pending = Some((ts.ns() + s.pos_ns, step, frame, ts.ns()));
                                }
                                program_next = (step + 1 < steps.len())
                                    .then(|| (step + 1, u64::from(frame) + s.hold));
                            }
                        }
                        // The control schedule, right after the wake-up.
                        let f = u64::from(frame);
                        if (write_recs.len() as u64) < writes
                            && f >= write_from
                            && (f - write_from) % every == 0
                        {
                            let (e, g) = if write_recs.len().is_multiple_of(2) {
                                pair_a
                            } else {
                                pair_b
                            };
                            let mut c = [
                                ExtControl::new(CID_EXPOSURE, e),
                                ExtControl::new(CID_ANALOGUE_GAIN, g),
                            ];
                            let t0 = monotonic_ns();
                            let res = stream.opened().sensor.set_controls(&mut c);
                            let t1 = monotonic_ns();
                            k.c(Op::SetControls);
                            write_recs.push(WriteRec {
                                frame,
                                start_after_sof: t0.saturating_sub(ts.ns()),
                                end_after_sof: t1.saturating_sub(ts.ns()),
                                duration: t1 - t0,
                                errno: res.err().map(|e| e.to_string()),
                            });
                            last_write_frame = frame;
                        } else if !probe_done
                            && (write_recs.len() as u64) >= writes
                            && frame >= last_write_frame + 6
                        {
                            probe_done = true;
                            probe(&stream.opened().sensor, probe_gain.unwrap_or(700), frame);
                        }
                        // The vertical-blanking plan.
                        if !plan.is_empty() && segment < plan.len() && sof_index > 10 {
                            if !segment_started {
                                segment_started = true;
                                vblank_write(
                                    &stream.opened().sensor,
                                    plan[segment].0,
                                    segment,
                                    frame,
                                );
                            } else if segment_left > 0 {
                                segment_left -= 1;
                                if segment_left == 0 && segment + 1 < plan.len() {
                                    segment += 1;
                                    segment_left = plan[segment].1;
                                    vblank_write(
                                        &stream.opened().sensor,
                                        plan[segment].0,
                                        segment,
                                        frame,
                                    );
                                } else if segment_left == 0 {
                                    segment = plan.len();
                                }
                            }
                        }
                    }
                    Outcome::Captured { slot, done } => {
                        let seen = monotonic_ns();
                        let n_frame = frames_rec.len() as u64;
                        let mut rec = FrameRec {
                            sequence: done.sequence,
                            raw_ns: raw_ts(&done, config.readout_ns),
                            flags: done.flags,
                            bytesused: done.bytesused,
                            slot,
                            seen_ns: seen,
                            digest: 0,
                            read_ns: 0,
                        };
                        let want_stats = stats_every > 0 && n_frame.is_multiple_of(stats_every);
                        let want_sums = sums_every > 0 && n_frame.is_multiple_of(sums_every);
                        let want_save = save > 0 && saved < save && n_frame >= save_from;
                        if want_stats || want_sums || want_save {
                            let t0 = monotonic_ns();
                            let mut work = |src: &Source<'_>| -> Result<(), Failure> {
                                if want_stats {
                                    let l = if full_levels {
                                        levels_full(src, stride)
                                    } else {
                                        levels(src, stride)
                                    };
                                    level_rows.push((done.sequence, l));
                                }
                                if want_sums {
                                    rec.digest = line_sums(src, stride, &mut lines, mask);
                                    if first_lines.is_none() {
                                        first_lines = Some((done.sequence, lines.clone()));
                                    }
                                }
                                if want_save {
                                    if let Some(dir) = &save_dir {
                                        let file =
                                            dir.join(format!("{tag}-{:06}.raw", done.sequence));
                                        save_frame(src, stride, &file)?;
                                        saved += 1;
                                    }
                                }
                                Ok(())
                            };
                            let result = match lane_name.as_str() {
                                "map" => match stream.mapping(slot) {
                                    Some(m) => work(&Source::Mapping(m)),
                                    None => Err("no mapping for the slot".into()),
                                },
                                "export" => match (stream.export(slot), export_maps.get(slot)) {
                                    (Some(e), Some(Some(m))) => e
                                        .with_cpu_access(CpuAccess::Read, || {
                                            work(&Source::Mapping(m))
                                        })
                                        .map_err(Failure::from)
                                        .and_then(|r| r),
                                    _ => Err("no export mapping for the slot".into()),
                                },
                                _ => match imported.as_ref().and_then(|i| i.maps.get(slot)) {
                                    Some(m) => {
                                        // Evict our copies of what the device wrote.
                                        m.write_back(0..m.len());
                                        store_fence();
                                        work(&Source::Memfd(m))
                                    }
                                    None => Err("no import mapping for the slot".into()),
                                },
                            };
                            if let Err(e) = result {
                                println!("frame {}: read failed: {e}", done.sequence);
                            }
                            rec.read_ns = monotonic_ns() - t0;
                        }
                        frames_rec.push(rec);
                        // The scheduler lands the frame on its start-of-frame
                        // stamp (the kernel's own, not moved by the readout).
                        if let Some(s) = sched.as_mut() {
                            let before = s.calls.len();
                            s.on_frame(&stream.opened().sensor, done.sequence, rec.raw_ns);
                            for _ in before..s.calls.len() {
                                k.c(Op::SetControls);
                            }
                        }
                        back.clear();
                        stream.release(&mut k, slot, &mut back);
                        for b in back.iter() {
                            if let Outcome::Stopped(reason) = b {
                                println!("stopped at release: {reason}");
                                stop_note = format!("stopped: {reason}");
                                stopped = true;
                            }
                        }
                    }
                    Outcome::BufferError { done } => {
                        buffer_errors += 1;
                        println!(
                            "buffer error: sequence={} flags={:#x} bytesused={}",
                            done.sequence, done.flags, done.bytesused
                        );
                    }
                    Outcome::Stopped(reason) => {
                        println!("stream stopped: {reason}");
                        stop_note = format!("stopped: {reason}");
                        stopped = true;
                    }
                }
            }
            if out.overflow() > 0 {
                println!("outcomes overflow {}", out.overflow());
            }
            if stopped {
                break 'run;
            }
        }
    }
    let wall = monotonic_ns() - wall0;
    let cpu = process_cpu_ns() - cpu0;
    let loop_calls = k.total() - calls0;
    let counters = stream.counters();
    let starts = *stream.starts();

    // Ordered stop: STREAMOFF, then close (every slot is back already).
    let mut end = Outcomes::new();
    stream.stop(&mut k, &mut end);
    for e in end.iter() {
        if let Outcome::Stopped(reason) = e {
            println!("stop: {reason}");
        }
    }
    drop(export_maps);
    let mut trace = match stream.close(&mut k) {
        Ok(t) => t,
        Err(s) => {
            println!("close refused: {} slot(s) still out", s.out());
            return Ok(7);
        }
    };
    drop(imported);
    print_trace("stop", &mut trace);
    println!("stop_note: {stop_note}");

    report(&Report {
        tag: &tag,
        frames: &frames_rec,
        sofs: &sofs,
        writes: &write_recs,
        late_ns,
        levels: &level_rows,
        first_lines: first_lines.as_ref(),
        out_dir: &out_dir,
        plan: &plan,
    })?;
    if let Some(steps) = &program {
        lit::write_program_tsv(&out_dir, &tag, steps, &program_recs)?;
    }
    if let Some(s) = &sched {
        s.report(&out_dir, &tag)?;
    }
    let n = frames_rec.len().max(1) as f64;
    println!(
        "counters: starts_of_frame={} captured={} buffer_errors={} (seen {buffer_errors}) one_shot_dequeues={} arms={} events_lost={} events_seen={} period_estimate_ns={}",
        counters.starts_of_frame,
        counters.captured,
        counters.buffer_errors,
        counters.one_shot_dequeues,
        counters.arms,
        starts.lost(),
        starts.seen(),
        starts.period_ns()
    );
    println!(
        "cost: wall={:.3}s cpu={:.3}ms cpu_per_frame={:.3}ms wakes={wakes} wakes_per_frame={:.3} calls={loop_calls} calls_per_frame={:.3} stalls={stalls} saved={saved}",
        wall as f64 / 1e9,
        cpu as f64 / 1e6,
        cpu as f64 / 1e6 / n,
        wakes as f64 / n,
        loop_calls as f64 / n
    );
    let per_op: Vec<String> = ALL_OPS
        .iter()
        .filter(|op| k.calls[op.index()] > 0)
        .map(|op| format!("{}={}", op.name(), k.calls[op.index()]))
        .collect();
    println!("calls by op (whole run): {}", per_op.join(" "));
    Ok(if stopped || stalls >= 2 { 8 } else { 0 })
}

const ALL_OPS: [Op; Op::COUNT] = [
    Op::OpenMedia,
    Op::MediaInfo,
    Op::Topology,
    Op::SetupLink,
    Op::LockGraph,
    Op::OpenSubdev,
    Op::OpenVideo,
    Op::SubdevCaps,
    Op::ClientCap,
    Op::GetFormat,
    Op::SetFormat,
    Op::GetRouting,
    Op::SetRouting,
    Op::VideoFormat,
    Op::QueryControl,
    Op::SetControls,
    Op::Subscribe,
    Op::Unsubscribe,
    Op::DequeueEvent,
    Op::RequestBuffers,
    Op::ExportBuffer,
    Op::Queue,
    Op::Dequeue,
    Op::StreamOn,
    Op::StreamOff,
    Op::Arm,
    Op::Wait,
    Op::MapBuffer,
];

/// The buffer timestamp as the kernel gave it (the stream moves an
/// end-of-frame stamp back by the readout).
fn raw_ts(done: &Done, readout_ns: u64) -> u64 {
    if done.flags & 0x0007_0000 == 0x0001_0000 {
        done.timestamp_ns
    } else {
        done.timestamp_ns + readout_ns
    }
}

fn print_trace(stage: &str, trace: &mut Trace) {
    for r in trace.drain() {
        println!(
            "trace {stage}: {} entity={} detail={} {}",
            r.op.name(),
            r.entity,
            r.detail,
            r.errno.map_or("ok".to_owned(), |e| format!("errno {e:?}"))
        );
    }
}

/// The one deliberate refused write (M9): a valid gain first, then the
/// exposure one above the maximum the driver reports.
fn probe(sensor: &SubdevDevice, gain: i32, frame: u32) {
    let max = match sensor.query_control(CID_EXPOSURE) {
        Ok(c) => c.maximum,
        Err(e) => {
            println!("probe: cannot read the exposure range: {e}");
            return;
        }
    };
    let Ok(over) = i32::try_from(max + 1) else {
        return;
    };
    let mut c = [
        ExtControl::new(CID_ANALOGUE_GAIN, gain),
        ExtControl::new(CID_EXPOSURE, over),
    ];
    let t0 = monotonic_ns();
    let r = sensor.set_controls(&mut c);
    let ns = monotonic_ns() - t0;
    match r {
        Ok(()) => println!(
            "probe at frame {frame}: [analogue_gain={gain}, exposure={over}] (max {max}) ACCEPTED in {ns} ns, values now [{}, {}]",
            c[0].value(),
            c[1].value()
        ),
        Err(UapiError::Controls {
            errno,
            error_idx,
            count,
        }) => println!(
            "probe at frame {frame}: [analogue_gain={gain}, exposure={over}] (max {max}) refused errno={errno:?} ({errno}) error_idx={error_idx} count={count} in {ns} ns"
        ),
        Err(e) => println!("probe at frame {frame}: refused otherwise: {e}"),
    }
}

fn vblank_write(sensor: &SubdevDevice, value: i64, segment: usize, frame: u32) {
    match write_one(sensor, CID_VBLANK, value) {
        Ok((ns, now)) => {
            let exposure = sensor
                .query_control(CID_EXPOSURE)
                .map(|c| {
                    format!(
                        "exposure range {}..{} default {}",
                        c.minimum, c.maximum, c.default_value
                    )
                })
                .unwrap_or_else(|e| format!("exposure range unread: {e}"));
            println!(
                "vblank segment {segment} at frame {frame}: vertical_blanking={value} written in {ns} ns (holds {now}); {exposure}"
            );
        }
        Err(e) => println!("vblank segment {segment} at frame {frame}: {value} not written: {e}"),
    }
}

struct Report<'a> {
    tag: &'a str,
    frames: &'a [FrameRec],
    sofs: &'a [SofRec],
    writes: &'a [WriteRec],
    late_ns: u64,
    levels: &'a [(u32, Levels)],
    first_lines: Option<&'a (u32, Vec<u64>)>,
    out_dir: &'a Path,
    plan: &'a [(i64, u64)],
}

#[allow(clippy::too_many_lines)]
fn report(r: &Report<'_>) -> Result<(), Failure> {
    let frames = r.frames;
    println!("frames captured={}", frames.len());
    let mut tsv = String::from("sequence\tbuffer_ns\tseen_ns\tflags\tbytesused\tslot\tread_ns\n");
    for f in frames {
        let _ = writeln!(
            tsv,
            "{}\t{}\t{}\t{:#x}\t{}\t{}\t{}",
            f.sequence, f.raw_ns, f.seen_ns, f.flags, f.bytesused, f.slot, f.read_ns
        );
    }
    std::fs::write(r.out_dir.join(format!("{}-frames.tsv", r.tag)), tsv)?;
    let mut tsv = String::from("frame\tsync_ns\tseen_ns\tsegment\n");
    for s in r.sofs {
        let _ = writeln!(tsv, "{}\t{}\t{}\t{}", s.frame, s.ts, s.seen_ns, s.segment);
    }
    std::fs::write(r.out_dir.join(format!("{}-sync.tsv", r.tag)), tsv)?;
    // Sequence holes of the buffers.
    let mut holes = 0u64;
    let mut backwards = 0u64;
    for w in frames.windows(2) {
        let d = w[1].sequence.wrapping_sub(w[0].sequence);
        if d == 0 || d > 1 << 30 {
            backwards += 1;
        } else {
            holes += u64::from(d - 1);
        }
    }
    println!(
        "buffer sequence first={} last={} holes={holes} backwards={backwards}",
        frames.first().map_or(0, |f| f.sequence),
        frames.last().map_or(0, |f| f.sequence)
    );
    // Event frame-sequence holes.
    let mut sof_holes = 0u64;
    for w in r.sofs.windows(2) {
        let d = w[1].frame.wrapping_sub(w[0].frame);
        if (1..1 << 30).contains(&d) {
            sof_holes += u64::from(d - 1);
        }
    }
    println!(
        "frame_sync events={} first_frame={} last_frame={} frame_sequence_holes={sof_holes}",
        r.sofs.len(),
        r.sofs.first().map_or(0, |s| s.frame),
        r.sofs.last().map_or(0, |s| s.frame)
    );
    // Timestamp flags.
    let mut flag_kinds: Vec<(u32, u64)> = Vec::new();
    for f in frames {
        let key = f.flags & 0x0007_e000;
        match flag_kinds.iter_mut().find(|(k, _)| *k == key) {
            Some((_, n)) => *n += 1,
            None => flag_kinds.push((key, 1)),
        }
    }
    for (key, n) in &flag_kinds {
        let clock = match key & 0xe000 {
            0x2000 => "MONOTONIC",
            0x4000 => "COPY",
            0x0000 => "UNKNOWN",
            _ => "other",
        };
        let src = match key & 0x0007_0000 {
            0x0000_0000 => "EOF",
            0x0001_0000 => "SOE",
            _ => "other",
        };
        println!("timestamp flags {key:#x}: {clock} {src} on {n} buffers");
    }
    let all_flags: Vec<String> = {
        let mut v: Vec<u32> = frames.iter().map(|f| f.flags).collect();
        v.sort_unstable();
        v.dedup();
        v.iter().map(|f| format!("{f:#x}")).collect()
    };
    println!("buffer flags seen: {}", all_flags.join(" "));
    let short = frames.iter().filter(|f| f.bytesused == 0).count();
    println!(
        "bytesused first={} zero={short}",
        frames.first().map_or(0, |f| f.bytesused)
    );

    // Pairing by equal sequence numbers.
    let by_frame: HashMap<u32, u64> = r.sofs.iter().map(|s| (s.frame, s.ts)).collect();
    let mut paired = 0u64;
    let mut offsets: Vec<i64> = Vec::new();
    for f in frames {
        if let Some(&ts) = by_frame.get(&f.sequence) {
            paired += 1;
            offsets.push(f.raw_ns as i64 - ts as i64);
        }
    }
    offsets.sort_unstable();
    let off = |p: f64| {
        if offsets.is_empty() {
            0
        } else {
            offsets[((offsets.len() - 1) as f64 * p).round() as usize]
        }
    };
    println!(
        "pairing by equal sequence: {paired}/{} frames; buffer stamp - frame_sync stamp: min={:.3}ms p50={:.3}ms max={:.3}ms",
        frames.len(),
        off(0.0) as f64 / 1e6,
        off(0.5) as f64 / 1e6,
        off(1.0) as f64 / 1e6
    );
    // Pairing by time: the latest frame_sync at or before the buffer stamp.
    let mut deltas: HashMap<i64, u64> = HashMap::new();
    for f in frames {
        if let Some(s) = r.sofs.iter().rev().find(|s| s.ts <= f.raw_ns) {
            *deltas
                .entry(i64::from(f.sequence) - i64::from(s.frame))
                .or_default() += 1;
        }
    }
    let mut deltas: Vec<_> = deltas.into_iter().collect();
    deltas.sort_unstable();
    println!("buffer sequence - latest earlier frame_sync frame: {deltas:?}");

    // Periods.
    let sof_periods: Vec<u64> = r
        .sofs
        .windows(2)
        .filter(|w| w[1].frame.wrapping_sub(w[0].frame) == 1 && w[1].segment == w[0].segment)
        .map(|w| w[1].ts - w[0].ts)
        .collect();
    println!("{}", summary("frame_sync period", &sof_periods, true));
    let buf_periods: Vec<u64> = frames
        .windows(2)
        .filter(|w| w[1].sequence.wrapping_sub(w[0].sequence) == 1)
        .map(|w| w[1].raw_ns.saturating_sub(w[0].raw_ns))
        .collect();
    println!("{}", summary("buffer period", &buf_periods, true));
    let wake_lag: Vec<u64> = r
        .sofs
        .iter()
        .map(|s| s.seen_ns.saturating_sub(s.ts))
        .collect();
    println!("{}", summary("frame_sync wake lag", &wake_lag, true));
    let buf_lag: Vec<u64> = frames
        .iter()
        .map(|f| f.seen_ns.saturating_sub(f.raw_ns))
        .collect();
    println!("{}", summary("buffer seen - buffer stamp", &buf_lag, true));
    let reads: Vec<u64> = frames
        .iter()
        .filter(|f| f.read_ns > 0)
        .map(|f| f.read_ns)
        .collect();
    if !reads.is_empty() {
        println!("{}", summary("cpu read of a frame", &reads, true));
    }
    let mut slots: Vec<usize> = frames.iter().map(|f| f.slot).collect();
    slots.sort_unstable();
    slots.dedup();
    println!("slots used: {slots:?}");

    // Vertical-blanking segments.
    for (i, (value, hold)) in r.plan.iter().enumerate() {
        let seg: Vec<&SofRec> = r.sofs.iter().filter(|s| s.segment == i).collect();
        let periods: Vec<u64> = seg
            .windows(2)
            .skip(3)
            .filter(|w| w[1].frame.wrapping_sub(w[0].frame) == 1)
            .map(|w| w[1].ts - w[0].ts)
            .collect();
        println!(
            "{} (segment {i}: vertical_blanking={value}, hold {hold}, first 3 periods skipped)",
            summary("segment period", &periods, true)
        );
    }

    // Control writes.
    if !r.writes.is_empty() {
        let durations: Vec<u64> = r.writes.iter().map(|w| w.duration).collect();
        let ends: Vec<u64> = r.writes.iter().map(|w| w.end_after_sof).collect();
        let starts: Vec<u64> = r.writes.iter().map(|w| w.start_after_sof).collect();
        let late = r
            .writes
            .iter()
            .filter(|w| w.end_after_sof > r.late_ns)
            .count();
        let errors = r.writes.iter().filter(|w| w.errno.is_some()).count();
        println!("{}", summary("write duration", &durations, true));
        println!("{}", summary("write start after frame_sync", &starts, true));
        println!("{}", summary("write end after frame_sync", &ends, true));
        let over = |ms: u64| durations.iter().filter(|d| **d > ms * 1_000_000).count();
        println!(
            "writes={} errors={errors} ending_later_than_{}ms={late} duration_over_5ms={} over_10ms={} over_20ms={}",
            r.writes.len(),
            r.late_ns / 1_000_000,
            over(5),
            over(10),
            over(20)
        );
        for w in r.writes.iter().filter(|w| w.errno.is_some()).take(5) {
            println!("write error at frame {}: {:?}", w.frame, w.errno);
        }
        let mut tsv = String::from("frame\tstart_ns\tend_ns\tduration_ns\terror\n");
        for w in r.writes {
            let _ = writeln!(
                tsv,
                "{}\t{}\t{}\t{}\t{}",
                w.frame,
                w.start_after_sof,
                w.end_after_sof,
                w.duration,
                w.errno.as_deref().unwrap_or("")
            );
        }
        std::fs::write(r.out_dir.join(format!("{}-writes.tsv", r.tag)), tsv)?;
    }

    // Levels.
    if !r.levels.is_empty() {
        let mut tsv = String::from(
            "sequence\tmean_gr\tmean_r\tmean_b\tmean_gb\tsat_gr\tsat_r\tsat_b\tsat_gb\tmax",
        );
        for b in 0..BANDS {
            let _ = write!(tsv, "\tg_band{b}");
        }
        tsv.push('\n');
        let mut max = 0;
        let mut means = [0f64; 4];
        let mut sats = [0f64; 4];
        for (seq, l) in r.levels {
            let c = l.count.max(1) as f64;
            let _ = write!(tsv, "{seq}");
            for i in 0..4 {
                let _ = write!(tsv, "\t{:.3}", l.sum[i] as f64 / c);
                means[i] += l.sum[i] as f64 / c;
            }
            for (i, s) in l.saturated.iter().enumerate() {
                let _ = write!(tsv, "\t{:.6}", *s as f64 / c);
                sats[i] += *s as f64 / c;
            }
            let _ = write!(tsv, "\t{}", l.max);
            for (g, n) in l.band_green.iter().zip(&l.band_count) {
                let _ = write!(tsv, "\t{:.3}", *g as f64 / (*n).max(1) as f64);
            }
            tsv.push('\n');
            max = max.max(l.max);
        }
        let n = r.levels.len() as f64;
        println!(
            "levels over {} frames (sample {} per channel): mean Gr={:.2} R={:.2} B={:.2} Gb={:.2} saturated Gr={:.5} R={:.5} B={:.5} Gb={:.5} max sample={max}",
            r.levels.len(),
            r.levels.first().map_or(0, |l| l.1.count),
            means[0] / n,
            means[1] / n,
            means[2] / n,
            means[3] / n,
            sats[0] / n,
            sats[1] / n,
            sats[2] / n,
            sats[3] / n
        );
        std::fs::write(r.out_dir.join(format!("{}-levels.tsv", r.tag)), tsv)?;
    }

    // Per-line checksums.
    let digests: Vec<(u32, u64)> = frames
        .iter()
        .filter(|f| f.digest != 0)
        .map(|f| (f.sequence, f.digest))
        .collect();
    if !digests.is_empty() {
        let mut counts: HashMap<u64, u64> = HashMap::new();
        for (_, d) in &digests {
            *counts.entry(*d).or_default() += 1;
        }
        let mut counts: Vec<(u64, u64)> = counts.into_iter().collect();
        counts.sort_unstable_by_key(|c| std::cmp::Reverse(c.1));
        println!(
            "checksummed frames={} distinct digests={} top: {}",
            digests.len(),
            counts.len(),
            counts
                .iter()
                .take(3)
                .map(|(d, n)| format!("{d:016x}x{n}"))
                .collect::<Vec<_>>()
                .join(" ")
        );
        let mut tsv = String::from("sequence\tdigest\n");
        for (s, d) in &digests {
            let _ = writeln!(tsv, "{s}\t{d:016x}");
        }
        std::fs::write(r.out_dir.join(format!("{}-digests.tsv", r.tag)), tsv)?;
    }
    if let Some((seq, lines)) = r.first_lines {
        let mut distinct = lines.clone();
        distinct.sort_unstable();
        distinct.dedup();
        let same_as_previous = lines.windows(2).filter(|w| w[0] == w[1]).count();
        let same_as_two_above = lines.windows(3).filter(|w| w[0] == w[2]).count();
        println!(
            "lines of frame {seq}: distinct={} equal_to_previous={same_as_previous} equal_to_two_above={same_as_two_above}",
            distinct.len()
        );
        let mut text = format!("# per-line checksums of frame {seq}\n");
        for l in lines {
            let _ = writeln!(text, "{l:016x}");
        }
        let mut file = std::fs::File::create(r.out_dir.join(format!("{}-lines.txt", r.tag)))?;
        file.write_all(text.as_bytes())?;
    }
    Ok(())
}
