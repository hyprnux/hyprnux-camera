//! The fake kernel the crate's tests run against: a media graph model with
//! the IPU6 fixture, sub-device pads and routes, a capture node, and a fault
//! script. It counts every call, the live handles, and logs each call with
//! the entity it targets, each close and each unlock, in order.
//!
//! FIXTURE: the CVS entity name (M1), the capture-node names and which CSI2
//! source pad feeds ours (M2), the IR sensor's name, the link flags (M7) and
//! the media device strings (M3) are stand-ins until the graph is read on the
//! machine; when they arrive, [`FakeGraph::ipu6`] changes, not the code.
//!
//! [`CaptureIo`] runs -sensor's `drive` over a stream on this fake.

pub mod bench;
mod capture_io;
pub mod paced;
pub mod replay;
pub mod rig;

pub use bench::BenchSensor;
pub use capture_io::{CaptureIo, IoCounters};
pub use paced::{Paced, PacedConfig, PacedCounters, Scenario};
pub use replay::{check_recording, Verdict};
pub use rig::Rig;

use std::cell::RefCell;
use std::os::fd::{AsRawFd, BorrowedFd};
use std::rc::Rc;

use hyprnux_camera_stack_sensor::ledger::{ControlBatch, ControlState};
use hyprnux_camera_stack_sensor::sim::SimSensor;
use hyprnux_camera_stack_sensor::{FrameStats, SensorEvent, SensorIo};
use hyprnux_camera_stack_uapi::media::{
    INTERFACE_V4L_SUBDEV, INTERFACE_V4L_VIDEO, LINK_ENABLED, LINK_IMMUTABLE, LINK_TYPE_DATA,
    LINK_TYPE_INTERFACE, LINK_TYPE_MASK, PAD_SINK, PAD_SOURCE,
};
use hyprnux_camera_stack_uapi::subdev::{
    MbusFormat, Route, SubdevCaps, CID_HBLANK, CID_HFLIP, CID_PIXEL_RATE, CID_VFLIP,
    SEL_TGT_CROP_DEFAULT, SUBDEV_CAP_STREAMS,
};
use hyprnux_camera_stack_uapi::video::{
    PixFormat, VideoCaps, BUF_CAP_SUPPORTS_DMABUF, BUF_CAP_SUPPORTS_ORPHANED_BUFS, BUF_FLAG_ERROR,
    BUF_FLAG_TIMESTAMP_MONOTONIC, BUF_FLAG_TSTAMP_SRC_MASK, BUF_FLAG_TSTAMP_SRC_SOE, CAP_IO_MC,
    CAP_STREAMING, CAP_VIDEO_CAPTURE, CAP_VIDEO_CAPTURE_MPLANE, FIELD_NONE, PIX_FMT_BAYER10P,
    PIX_FMT_BAYER8,
};

use crate::controls::{self, CID_ANALOGUE_GAIN, CID_DIGITAL_GAIN, CID_EXPOSURE, CID_VBLANK};
use crate::graph::{Field, FUNCTION_CAM_SENSOR};
use crate::kernel::{
    BufferBytes, ControlInfo, DevNode, Done, Entity, Errno, ExtControl, FrameSync, Interface,
    Kernel, KernelError, Link, Locked, MediaInfo, Memory, Op, Pad, PadRef, Ready, SelectionRect,
    Timestamp, Topology,
};

/// Buffers the fake queue holds at most.
const MAX_BUFS: usize = 6;
/// Frame-sync events the fake can hold (the scripted depth is at most this).
const EVENT_RING: usize = 16;
/// Watched sources at most.
const MAX_ARMED: usize = 4;
/// GPU stand-in jobs in flight at most.
const GPU_JOBS: usize = 8;
/// The token the GPU stand-in's completions are reported with.
pub const GPU_TOKEN: u64 = u64::MAX;
/// The GPU stand-in's pass (the colour pass measured at 1080p, CR).
pub const GPU_NS: u64 = 2_200_000;
/// The fixture's readout, 2176 lines of 14 µs: an end-of-frame timestamp is
/// this much after the start of frame.
pub const READOUT_NS: u64 = 2176 * 14_000;
/// A late buffer (scripted) is done this long after the next start.
pub const LATE_NS: u64 = 1_000_000;

/// `MEDIA_ENT_F_IO_V4L`.
const FUNCTION_IO_V4L: u32 = 0x0001_0001;
/// `MEDIA_ENT_F_VID_IF_BRIDGE`.
const FUNCTION_VID_IF_BRIDGE: u32 = 0x0000_5002;
/// `V4L2_CAP_DEVICE_CAPS`.
const CAP_DEVICE_CAPS: u32 = 0x8000_0000;

/// The fixture's media device node.
pub const MEDIA_DEV: DevNode = DevNode {
    major: 239,
    minor: 0,
};
const V4L_MAJOR: u32 = 81;

/// The media graph model: the topology the fake reports, the device info,
/// and the pad formats and routes the sub-devices hold.
#[derive(Debug, Clone)]
pub struct FakeGraph {
    pub info: MediaInfo,
    pub topology: Topology,
    /// (pad id, format) for every pad a format was set on.
    formats: Vec<(u32, MbusFormat)>,
    /// (entity id, route) for every routed sub-device.
    routes: Vec<(u32, Route)>,
    /// The bench's sensors, answered as their drivers would.
    bench: Vec<BenchSensor>,
    next_id: u32,
    next_minor: u32,
}

impl FakeGraph {
    fn empty() -> Self {
        Self {
            info: MediaInfo {
                // FIXTURE (M3).
                driver: "intel-ipu6".into(),
                model: "ipu6".into(),
                bus_info: "PCI:0000:00:05.0".into(),
                media_version: 0x0006_0c00,
            },
            topology: Topology {
                version: 1,
                ..Topology::default()
            },
            formats: Vec::new(),
            routes: Vec::new(),
            bench: Vec::new(),
            next_id: 1,
            next_minor: 0,
        }
    }

    fn id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Adds an entity with its pads `(index, flags)` and, when `interface`
    /// is given, its device node of that kind; returns its id.
    pub fn add_entity(
        &mut self,
        name: &str,
        function: u32,
        pads: &[(u32, u32)],
        interface: Option<u32>,
    ) -> u32 {
        let entity = self.id();
        self.topology.entities.push(Entity {
            id: entity,
            name: name.to_owned(),
            function,
        });
        for &(index, flags) in pads {
            let id = self.id();
            self.topology.pads.push(Pad {
                id,
                entity,
                index,
                flags,
            });
        }
        if let Some(kind) = interface {
            let id = self.id();
            let devnode = DevNode {
                major: V4L_MAJOR,
                minor: self.next_minor,
            };
            self.next_minor += 1;
            self.topology
                .interfaces
                .push(Interface { id, kind, devnode });
            let link = self.id();
            self.topology.links.push(Link {
                id: link,
                source: id,
                sink: entity,
                flags: LINK_TYPE_INTERFACE | LINK_ENABLED | LINK_IMMUTABLE,
            });
        }
        entity
    }

    pub fn entity_id(&self, name: &str) -> Option<u32> {
        self.topology
            .entities
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.id)
    }

    fn entity_name(&self, id: u32) -> Option<&str> {
        self.topology
            .entities
            .iter()
            .find(|e| e.id == id)
            .map(|e| e.name.as_str())
    }

    fn pad_by_index(&self, entity: u32, index: u32) -> Option<&Pad> {
        self.topology
            .pads
            .iter()
            .find(|p| p.entity == entity && p.index == index)
    }

    fn pad_id(&self, name: &str, index: u32) -> Option<u32> {
        let entity = self.entity_id(name)?;
        self.pad_by_index(entity, index).map(|p| p.id)
    }

    /// Adds a data link `from`:`pad` to `to`:`to_pad` (both must exist).
    pub fn add_link(&mut self, from: &str, pad: u32, to: &str, to_pad: u32, flags: u32) {
        let (Some(source), Some(sink)) = (self.pad_id(from, pad), self.pad_id(to, to_pad)) else {
            return;
        };
        let id = self.id();
        self.topology.links.push(Link {
            id,
            source,
            sink,
            flags: LINK_TYPE_DATA | flags,
        });
    }

    pub fn rename(&mut self, from: &str, to: &str) {
        if let Some(e) = self.topology.entities.iter_mut().find(|e| e.name == from) {
            e.name = to.to_owned();
        }
    }

    /// Removes the data links leaving `name`:`pad`.
    pub fn remove_links_from(&mut self, name: &str, pad: u32) {
        if let Some(source) = self.pad_id(name, pad) {
            self.topology
                .links
                .retain(|l| l.flags & LINK_TYPE_MASK != LINK_TYPE_DATA || l.source != source);
        }
    }

    /// Sets the flags (type kept) of the data links leaving `name`:`pad`.
    pub fn set_link_flags(&mut self, name: &str, pad: u32, flags: u32) {
        if let Some(source) = self.pad_id(name, pad) {
            for l in &mut self.topology.links {
                if l.flags & LINK_TYPE_MASK == LINK_TYPE_DATA && l.source == source {
                    l.flags = LINK_TYPE_DATA | flags;
                }
            }
        }
    }

    /// Removes `name`'s device node (its interface link).
    pub fn remove_interface(&mut self, name: &str) {
        if let Some(entity) = self.entity_id(name) {
            self.topology
                .links
                .retain(|l| l.flags & LINK_TYPE_MASK != LINK_TYPE_INTERFACE || l.sink != entity);
        }
    }

    /// Swaps SINK and SOURCE on `name`:`pad`.
    pub fn swap_pad(&mut self, name: &str, pad: u32) {
        let Some(entity) = self.entity_id(name) else {
            return;
        };
        if let Some(p) = self
            .topology
            .pads
            .iter_mut()
            .find(|p| p.entity == entity && p.index == pad)
        {
            p.flags ^= PAD_SINK | PAD_SOURCE;
        }
    }

    /// Gives every entity, interface, pad and link a new id, in a shuffled
    /// order drawn from `seed`, from `base` up.
    pub fn renumber(&mut self, seed: u64, base: u32) {
        let t = &self.topology;
        let mut old: Vec<u32> = t
            .entities
            .iter()
            .map(|e| e.id)
            .chain(t.interfaces.iter().map(|i| i.id))
            .chain(t.pads.iter().map(|p| p.id))
            .chain(t.links.iter().map(|l| l.id))
            .collect();
        old.sort_unstable();
        let mut new: Vec<u32> = (0..old.len() as u32).map(|i| base + i).collect();
        let mut state = seed | 1;
        for i in (1..new.len()).rev() {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            new.swap(i, (state % (i as u64 + 1)) as usize);
        }
        let map = |id: u32| old.binary_search(&id).map_or(id, |at| new[at]);
        let t = &mut self.topology;
        for e in &mut t.entities {
            e.id = map(e.id);
        }
        for i in &mut t.interfaces {
            i.id = map(i.id);
        }
        for p in &mut t.pads {
            p.id = map(p.id);
            p.entity = map(p.entity);
        }
        for l in &mut t.links {
            l.id = map(l.id);
            l.source = map(l.source);
            l.sink = map(l.sink);
        }
        for (pad, _) in &mut self.formats {
            *pad = map(*pad);
        }
        for (entity, _) in &mut self.routes {
            *entity = map(*entity);
        }
        self.next_id = base + old.len() as u32;
    }

    /// The fixture: F1's 56 entities with F2's names, plus the IR sensor
    /// "hm1092 2-0024" on CSI2 1 (FIXTURE). Each CSI2 has sink pad 0 and
    /// source pads 1..=8, pad k feeding capture node 8n + k - 1 through a
    /// mutable, disabled link (FIXTURE, M2); our node is "Intel IPU6 ISYS
    /// Capture 32" on CSI2 4's pad 1. Sensor to CVS to CSI2 4 links are
    /// enabled and mutable (FIXTURE, M7).
    pub fn ipu6() -> Self {
        let mut g = Self::receivers();
        g.add_entity(
            "Intel CVS",
            FUNCTION_VID_IF_BRIDGE,
            &[(0, PAD_SINK), (1, PAD_SOURCE)],
            Some(INTERFACE_V4L_SUBDEV),
        );
        g.add_link("Intel CVS", 1, "Intel IPU6 CSI2 4", 0, LINK_ENABLED);
        g.add_entity(
            "ov08x40 22-0036",
            FUNCTION_CAM_SENSOR,
            &[(0, PAD_SOURCE)],
            Some(INTERFACE_V4L_SUBDEV),
        );
        g.add_link("ov08x40 22-0036", 0, "Intel CVS", 0, LINK_ENABLED);
        g.add_entity(
            "hm1092 2-0024",
            FUNCTION_CAM_SENSOR,
            &[(0, PAD_SOURCE)],
            Some(INTERFACE_V4L_SUBDEV),
        );
        g.add_link("hm1092 2-0024", 0, "Intel IPU6 CSI2 1", 0, LINK_ENABLED);
        g
    }

    /// The six CSI2 receivers and the 48 capture nodes of [`Self::ipu6`],
    /// with no sensor.
    fn receivers() -> Self {
        let mut g = Self::empty();
        let mut csi2_pads = vec![(0, PAD_SINK)];
        csi2_pads.extend((1..=8).map(|k| (k, PAD_SOURCE)));
        for n in 0..6 {
            g.add_entity(
                &format!("Intel IPU6 CSI2 {n}"),
                FUNCTION_VID_IF_BRIDGE,
                &csi2_pads,
                Some(INTERFACE_V4L_SUBDEV),
            );
        }
        for m in 0..48u32 {
            let name = format!("Intel IPU6 ISYS Capture {m}");
            g.add_entity(
                &name,
                FUNCTION_IO_V4L,
                &[(0, PAD_SINK)],
                Some(INTERFACE_V4L_VIDEO),
            );
            g.add_link(
                &format!("Intel IPU6 CSI2 {}", m / 8),
                m % 8 + 1,
                &name,
                0,
                0,
            );
        }
        g
    }

    /// [`Self::ipu6`] with the names and link flags read on the machine
    /// (FACTS-GRAPH, 2026-11-19 01:20): the colour sensor named `sensor`
    /// (`ov08x40 18-0036` that day, `ov08x40 22-0036` on 11-15: the I2C bus
    /// changes between boots), the IR sensor `hm1092 17-0024`, the sensor to
    /// CVS and CVS to CSI2 4 links enabled and immutable, CSI2 4 pad 1 to
    /// Capture 32 enabled (the only mutable link enabled) and the IR
    /// capture link CSI2 1 pad 1 to Capture 8 enabled (the face daemon's).
    pub fn ipu6_named(sensor: &str) -> Self {
        let mut g = Self::ipu6();
        g.rename("ov08x40 22-0036", sensor);
        g.rename("hm1092 2-0024", "hm1092 17-0024");
        g.set_link_flags(sensor, 0, LINK_ENABLED | LINK_IMMUTABLE);
        g.set_link_flags("Intel CVS", 1, LINK_ENABLED | LINK_IMMUTABLE);
        g.set_link_flags("hm1092 17-0024", 0, LINK_ENABLED | LINK_IMMUTABLE);
        g.set_link_flags("Intel IPU6 CSI2 4", 1, LINK_ENABLED);
        g.set_link_flags("Intel IPU6 CSI2 1", 1, LINK_ENABLED);
        g
    }

    /// The graph a recorded `media-ctl -p` print describes (a machine's):
    /// its device information, then its entities in the print's order,
    /// each with its device node, its pads' directions and the data links
    /// leaving them with their flags. Formats and routes are not read; a
    /// sub-device the print types `Sensor` is a camera sensor, any other
    /// sub-device a bridge.
    pub fn from_media_ctl(text: &str) -> Result<FakeGraph, String> {
        struct Recorded {
            name: String,
            function: Option<(u32, u32)>,
            pads: Vec<(u32, u32)>,
        }
        let mut g = Self::empty();
        let mut entities: Vec<Recorded> = Vec::new();
        let mut links: Vec<(String, u32, String, u32, u32)> = Vec::new();
        let mut pad = None;
        for (number, line) in text.lines().enumerate() {
            let at = |what: &str| format!("line {}: {what}", number + 1);
            let line = line.trim();
            if let Some(rest) = line.strip_prefix("- entity ") {
                let (_, rest) = rest.split_once(": ").ok_or_else(|| at("no name"))?;
                let name = rest.rsplit_once(" (").map_or(rest, |(name, _)| name);
                entities.push(Recorded {
                    name: name.to_owned(),
                    function: None,
                    pads: Vec::new(),
                });
                pad = None;
                continue;
            }
            let Some(entity) = entities.last_mut() else {
                if let Some(value) = line.strip_prefix("driver version") {
                    let parts: Vec<u32> = value
                        .trim()
                        .split('.')
                        .map(|p| p.parse().map_err(|_| at("a version")))
                        .collect::<Result<_, _>>()?;
                    let [major, minor, patch] = parts[..] else {
                        return Err(at("a version of three numbers"));
                    };
                    g.info.media_version = (major << 16) | (minor << 8) | patch;
                } else if let Some(value) = line.strip_prefix("driver ") {
                    g.info.driver = value.trim().to_owned();
                } else if let Some(value) = line.strip_prefix("model ") {
                    g.info.model = value.trim().to_owned();
                } else if let Some(value) = line.strip_prefix("bus info ") {
                    g.info.bus_info = value.trim().to_owned();
                }
                continue;
            };
            if let Some(kind) = line.strip_prefix("type ") {
                entity.function = Some(if kind.starts_with("Node subtype V4L") {
                    (FUNCTION_IO_V4L, INTERFACE_V4L_VIDEO)
                } else if kind.starts_with("V4L2 subdev subtype Sensor") {
                    (FUNCTION_CAM_SENSOR, INTERFACE_V4L_SUBDEV)
                } else if kind.starts_with("V4L2 subdev") {
                    (FUNCTION_VID_IF_BRIDGE, INTERFACE_V4L_SUBDEV)
                } else {
                    return Err(at("an entity type not read"));
                });
            } else if let Some(rest) = line.strip_prefix("pad") {
                let (index, flags) = rest.split_once(": ").ok_or_else(|| at("a pad"))?;
                let index: u32 = index.parse().map_err(|_| at("a pad number"))?;
                let flags: Vec<&str> = flags.split(',').collect();
                let direction = if flags.contains(&"SINK") {
                    PAD_SINK
                } else if flags.contains(&"SOURCE") {
                    PAD_SOURCE
                } else {
                    return Err(at("a pad neither sink nor source"));
                };
                entity.pads.push((index, direction));
                pad = Some(index);
            } else if let Some(rest) = line.strip_prefix("-> \"") {
                let (to, rest) = rest.split_once("\":").ok_or_else(|| at("a link"))?;
                let (to_pad, flags) = rest.split_once(" [").ok_or_else(|| at("a link"))?;
                let to_pad: u32 = to_pad.parse().map_err(|_| at("a link's pad"))?;
                let mut bits = 0;
                for flag in flags.trim_end_matches(']').split(',') {
                    bits |= match flag {
                        "" => 0,
                        "ENABLED" => LINK_ENABLED,
                        "IMMUTABLE" => LINK_IMMUTABLE,
                        _ => return Err(at("a link flag not read")),
                    };
                }
                let from = pad.ok_or_else(|| at("a link before any pad"))?;
                links.push((entity.name.clone(), from, to.to_owned(), to_pad, bits));
            }
        }
        for entity in &entities {
            let (function, interface) = entity
                .function
                .ok_or_else(|| format!("{}: no type", entity.name))?;
            g.add_entity(&entity.name, function, &entity.pads, Some(interface));
        }
        for (from, pad, to, to_pad, flags) in links {
            if g.pad_id(&from, pad).is_none() || g.pad_id(&to, to_pad).is_none() {
                return Err(format!("{from}:{pad} -> {to}:{to_pad}: no such pad"));
            }
            g.add_link(&from, pad, &to, to_pad, flags);
        }
        Ok(g)
    }
}

/// What the fake does differently from a faithful kernel.
#[derive(Debug, Clone, Default)]
pub struct Script {
    /// Another process holds the graph lock.
    pub lock_busy: bool,
    /// The CSI2 receivers are streams-capable (M5).
    pub streams: bool,
    /// Routes the sub-devices hold before the start: (entity name, route).
    pub preset_routes: Vec<(String, Route)>,
    /// The capture node has a multi-planar queue only (M6).
    pub multiplanar: bool,
    /// The packed format's line pitch (bytesperline) when the capture pads
    /// its lines (the IPU6: 4864 for 4820 bytes of SGRBG10P); `None`, or a
    /// pitch under the packed line: no padding.
    pub packed_pitch: Option<u32>,
    /// One field of one format altered on every read back: (entity name,
    /// pad, or `None` for the capture node, field).
    pub alter: Option<(String, Option<u32>, Field)>,
    /// Which sub-device emits frame_sync (M4).
    pub sync_at: SyncAt,
    /// The sub-device's event queue depth (M4); `None`: 4.
    pub event_depth: Option<usize>,
    /// The buffers' timestamp flags (M6); `None`: MONOTONIC | SOE.
    pub timestamp_flags: Option<u32>,
    /// Buffers flagged end of frame stamp their start (the IPU6,
    /// FACTS-GRAPH 3c).
    pub eof_flag_start_stamp: bool,
    /// A start of frame that finds no buffer to fill emits no frame_sync
    /// (the IPU6: the 4K takes of 2026-11-19 saw 4 starts of frame, then
    /// none while the daemon held 3 of the 4 buffers and the 4th waited to
    /// be dequeued).
    pub sync_needs_buffer: bool,
    /// Frames whose buffer is done [`LATE_NS`] after the next start (M10).
    pub late_buffers: Vec<u64>,
    /// Frames whose buffer carries V4L2_BUF_FLAG_ERROR.
    pub error_buffers: Vec<u64>,
    /// Frames whose buffer has half the image's bytes.
    pub short_buffers: Vec<u64>,
    /// The queue fails (EIO, EPOLLERR) once this frame is done.
    pub queue_error_after: Option<u64>,
    /// The device goes away once this frame is done.
    pub gone_after: Option<(u64, Gone)>,
    /// The queue keeps exported buffers after REQBUFS(0); without it,
    /// REQBUFS(0) answers EBUSY while an export lives.
    pub orphaned_bufs: bool,
    /// Buffer sequence numbers follow the sensor's frames (gaps at drops)
    /// instead of counting delivered buffers (F16).
    pub sequence_gaps: bool,
    /// Control calls refused: (call number from 0, counted after the first
    /// start of frame; errno; error_idx). error_idx < count writes that
    /// prefix first; error_idx = count writes nothing (M9).
    pub control_errors: Vec<(u64, Errno, u32)>,
    /// QUERY_EXT_CTRL errors (N2): (control id, errno, how many of its
    /// next queries answer it; `u32::MAX`: all of them).
    pub query_errors: Vec<(u32, Errno, u32)>,
    /// Controls any S_EXT_CTRLS naming them refuses, before writing
    /// anything (error_idx = count), the warm call included: (id, errno).
    pub refused_controls: Vec<(u32, Errno)>,
    /// The OV08X40 driver's PIXEL_RATE, Hz, with the line of
    /// [`OV08X40_LINE_PIXELS`] pixels its HBLANK gives. `None`: the
    /// driver answers neither control (EINVAL), as it always did here. The
    /// sensor file's 14.0 µs line is 304 714 285 Hz.
    pub pixel_rate: Option<i64>,
}

/// The OV08X40's line, pixels: its 3856-pixel mode plus the 410 of HBLANK.
pub const OV08X40_LINE_PIXELS: i64 = 4266;
/// The width of that mode, pixels.
const OV08X40_WIDTH: i64 = 3856;

/// The sub-device that emits frame_sync in the fake.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncAt {
    #[default]
    Csi2,
    Bridge,
    Sensor,
    /// No sub-device does.
    Nowhere,
}

/// How the device goes away.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gone {
    /// Removed until [`FakeKernel::readd`].
    Removed,
    /// Back at once with new ids (a USB bridge re-enumerating), this seed.
    Reenumerated(u64),
}

/// What the fake's queue and clock counted.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FakeCounters {
    /// Waits that had to advance time.
    pub wakes: u64,
    /// Frames the sensor delivered with no buffer queued.
    pub starved: u64,
    /// REQBUFS(0) refused with EBUSY.
    pub ebusy: u64,
    /// Exports alive.
    pub exports: i64,
    /// Read-only mappings alive, and made.
    pub mappings: i64,
    pub maps: u64,
    /// QBUF by fd (lane L0b).
    pub dmabuf_queues: u64,
    /// QBUF by fd of an index with another fd than the last time.
    pub fd_changes: u64,
    /// Calls that do not fit the queue's memory (QBUF of the other kind,
    /// EXPBUF or a mapping of DMABUF buffers).
    pub wrong_memory: u64,
    pub starts_of_frame: u64,
    pub buffers_done: u64,
    /// Frame-sync events dropped because the queue was full.
    pub events_dropped: u64,
    /// The fewest buffers queued (not done) at a start of frame.
    pub min_queued_at_sof: Option<usize>,
    /// S_EXT_CTRLS before STREAMON (the warm start).
    pub warm_calls: u64,
    /// S_EXT_CTRLS between STREAMON and the first start of frame.
    pub early_calls: u64,
    /// S_EXT_CTRLS after the first start of frame.
    pub control_calls: u64,
    /// Calls refused by the script.
    pub control_refusals: u64,
    /// Calls with an id other than the three, a bad value or a repeat.
    pub bad_controls: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum BufState {
    #[default]
    Idle,
    Queued,
    /// The DMA target of the frame in progress.
    Filling,
    Done,
    User,
}

#[derive(Debug, Clone, Copy, Default)]
struct Buf {
    state: BufState,
    order: u64,
    visible_ns: u64,
    ts_ns: u64,
    flags: u32,
    bytesused: u32,
    sequence: u32,
    /// The simulator's frame and the controls it was taken with.
    truth: Option<(u64, ControlState)>,
}

#[derive(Debug, Clone, Copy)]
struct Armed {
    token: u64,
    dev: DevNode,
    kind: u32,
    generation: u32,
    capture: bool,
    live: bool,
}

/// The stream side of the fake: a vb2-like queue, a sub-device event queue,
/// readiness, time, and the GPU stand-in, driven by the sensor simulator.
#[derive(Debug, Default)]
struct Model {
    sim: Option<SimSensor>,
    /// Fake time at which the attached simulator's time 0 lies.
    base_ns: u64,
    now_ns: u64,
    streaming: bool,
    ended: bool,
    /// Starts of frame since the simulator was attached.
    frames: u64,
    sequence: u32,
    bufs: [Buf; MAX_BUFS],
    requested: usize,
    memory: Memory,
    /// The fd number each index was queued with last (lane L0b).
    fds: [Option<i32>; MAX_BUFS],
    /// What the DMA wrote in each buffer last: the tag of its frame
    /// ([`frame_tag`]); a word of it is [`frame_word`].
    content: [u64; MAX_BUFS],
    order: u64,
    /// The capture format's image size and height.
    image: u32,
    height: u32,
    /// The batch written before STREAMON.
    warm: Option<ControlBatch>,
    /// The simulator's last frame, as it was pulled.
    last_truth: Option<(u64, ControlState)>,
    /// The simulator ended the control call submitted last.
    call_done: bool,
    stats: Vec<FrameStats>,
    incoming: Option<FrameStats>,
    subscribed: Option<(DevNode, u32)>,
    events: [Option<FrameSync>; EVENT_RING],
    ev_head: usize,
    ev_len: usize,
    event_seq: u32,
    armed: [Option<Armed>; MAX_ARMED],
    gpu: [Option<(u32, u64)>; GPU_JOBS],
    queue_failed: bool,
    absent: bool,
    counters: FakeCounters,
}

impl Model {
    /// The oldest done buffer the kernel shows now.
    fn visible_done(&self) -> Option<usize> {
        let now = self.now_ns;
        self.bufs[..self.requested]
            .iter()
            .enumerate()
            .filter(|(_, b)| b.state == BufState::Done && b.visible_ns <= now)
            .min_by_key(|(_, b)| b.order)
            .map(|(i, _)| i)
    }

    /// The next happening of the fake itself: a GPU job's end, a late
    /// buffer showing.
    fn next_own(&self) -> Option<u64> {
        let gpu = self.gpu.iter().flatten().map(|&(_, due)| due);
        let late = self.bufs[..self.requested]
            .iter()
            .filter(|b| b.state == BufState::Done && b.visible_ns > self.now_ns)
            .filter(|b| b.visible_ns != u64::MAX)
            .map(|b| b.visible_ns);
        gpu.chain(late).min()
    }

    fn next_order(&mut self) -> u64 {
        self.order += 1;
        self.order
    }
}

/// One entry of the fake's log, in call order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A call, with the entity it targets when it targets one.
    Call(Op, Option<String>),
    /// A handle closed (the entity name, or "media").
    Closed(String),
    /// The graph lock released.
    Unlocked,
}

#[derive(Debug)]
struct State {
    graph: FakeGraph,
    script: Script,
    calls: [u64; Op::COUNT],
    log: Vec<Event>,
    live: i64,
    /// Bumped by a re-enumeration: older sub-device and video handles are
    /// gone (ENODEV).
    generation: u32,
    /// Calls that carried an id absent from the current graph.
    stale_ids: u64,
    lock_held: bool,
    q: Model,
    /// A running hash of every call and the time it was made (P35).
    hash: u64,
}

impl State {
    fn fold(&mut self, value: u64) {
        self.hash = (self.hash ^ value).wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn call(&mut self, op: Op, entity: Option<&str>) {
        self.quiet(op);
        self.log.push(Event::Call(op, entity.map(str::to_owned)));
    }

    /// A frame-path call: counted and hashed, not logged (no allocation).
    fn quiet(&mut self, op: Op) {
        self.calls[op.index()] += 1;
        self.fold(op.index() as u64);
        self.fold(self.q.now_ns);
    }

    /// A frame-path call on `handle`: ENODEV once the handle is gone.
    fn check(&mut self, op: Op, handle: &Handle) -> Result<(), KernelError> {
        self.quiet(op);
        if handle.generation != self.generation || self.q.absent {
            return Err(KernelError::new(op, Errno::NODEV));
        }
        Ok(())
    }

    /// Watches `handle` as `token` (replacing the entry with that token).
    fn arm(&mut self, handle: &Handle, token: u64, capture: bool) {
        let entry = Armed {
            token,
            dev: handle.dev,
            kind: handle.kind,
            generation: handle.generation,
            capture,
            live: true,
        };
        let armed = &mut self.q.armed;
        let at = armed
            .iter()
            .position(|a| a.is_some_and(|a| a.token == token))
            .or_else(|| armed.iter().position(Option::is_none));
        if let Some(at) = at {
            armed[at] = Some(entry);
        }
    }

    /// Fills `ready` with what is ready now.
    fn collect(&mut self, ready: &mut [Ready]) -> usize {
        let generation = self.generation;
        let q = &mut self.q;
        let done = q.visible_done().is_some();
        let events = q.ev_len > 0;
        let subscribed = q.subscribed;
        let (absent, failed, now) = (q.absent, q.queue_failed, q.now_ns);
        let mut n = 0;
        for entry in q.armed.iter_mut().flatten() {
            if !entry.live || n >= ready.len() {
                continue;
            }
            let mut r = Ready {
                token: entry.token,
                ..Ready::default()
            };
            if entry.generation != generation || absent {
                r.error = true;
                r.hang_up = true;
            } else if entry.capture {
                r.error = failed;
                r.readable = done;
            } else {
                r.priority = events && subscribed == Some((entry.dev, entry.generation));
            }
            if r.readable || r.priority || r.error || r.hang_up {
                entry.live = !entry.capture;
                ready[n] = r;
                n += 1;
            }
        }
        let gpu_due = q.gpu.iter().flatten().any(|&(_, due)| due <= now);
        if gpu_due && n < ready.len() {
            ready[n] = Ready {
                token: GPU_TOKEN,
                readable: true,
                ..Ready::default()
            };
            n += 1;
        }
        n
    }

    /// When the next happening is due, in fake time: the earliest of the
    /// fake's own and the streaming simulator's next event (what
    /// [`Self::step`] moves to); `None` when nothing can happen.
    fn next_at(&self) -> Option<u64> {
        let q = &self.q;
        let sim = match (&q.sim, q.streaming && !q.ended) {
            (Some(sim), true) => Some(q.base_ns + sim.next_event_at().ns()),
            _ => None,
        };
        match (q.next_own(), sim) {
            (Some(o), Some(s)) => Some(o.min(s)),
            (o, s) => o.or(s),
        }
    }

    /// Moves time to the next happening; `false` when nothing can happen.
    fn step(&mut self) -> bool {
        let q = &self.q;
        let own = q.next_own();
        let sim = match (&q.sim, q.streaming && !q.ended) {
            (Some(sim), true) => Some(q.base_ns + sim.next_event_at().ns()),
            _ => None,
        };
        match (own, sim) {
            (None, None) => false,
            (Some(o), s) if s.is_none_or(|t| o <= t) => {
                self.q.now_ns = self.q.now_ns.max(o);
                true
            }
            _ => {
                self.pull();
                true
            }
        }
    }

    /// Takes the simulator's next event.
    fn pull(&mut self) {
        let q = &mut self.q;
        let (Some(sim), Some(incoming)) = (q.sim.as_mut(), q.incoming.as_mut()) else {
            q.ended = true;
            return;
        };
        let Ok(event) = sim.next_event(incoming) else {
            q.ended = true;
            return;
        };
        q.last_truth = sim.truth().last_frame;
        let k = q.last_truth.map_or(0, |(k, _)| k);
        q.now_ns = q.now_ns.max(q.base_ns + sim.now().ns());
        match event {
            SensorEvent::StartOfFrame(ts) => self.on_start(ts),
            SensorEvent::Frame(ts) => self.on_frame(k, ts),
            SensorEvent::CallDone(_) | SensorEvent::CallFailed(..) => self.q.call_done = true,
            SensorEvent::End => self.q.ended = true,
        }
    }

    /// Runs one control call on the simulator, inline: time moves to its
    /// end, the starts of frame and buffers on the way are queued.
    fn run_call(&mut self, batch: ControlBatch) {
        let q = &mut self.q;
        let Some(sim) = q.sim.as_mut() else {
            return;
        };
        sim.advance_to(Timestamp::from_ns(q.now_ns.saturating_sub(q.base_ns)));
        if sim.submit(batch).is_err() {
            return;
        }
        q.call_done = false;
        while !self.q.call_done && !self.q.ended {
            self.pull();
        }
    }

    fn on_start(&mut self, ts: Timestamp) {
        let generation = self.generation;
        let depth = self.script.event_depth.unwrap_or(4).clamp(1, EVENT_RING);
        let q = &mut self.q;
        let k = q.frames;
        q.frames += 1;
        q.counters.starts_of_frame += 1;
        let queued = q.bufs[..q.requested]
            .iter()
            .filter(|b| b.state == BufState::Queued)
            .count();
        q.counters.min_queued_at_sof = Some(
            q.counters
                .min_queued_at_sof
                .map_or(queued, |m| m.min(queued)),
        );
        let now = q.now_ns;
        for b in &mut q.bufs[..q.requested] {
            if b.state == BufState::Done && b.visible_ns == u64::MAX {
                b.visible_ns = now + LATE_NS;
            }
        }
        // The ISYS takes its DMA target at the start of frame; a buffer
        // still filling (its frame dropped silently) is written again.
        if !q.bufs[..q.requested]
            .iter()
            .any(|b| b.state == BufState::Filling)
        {
            let oldest = q.bufs[..q.requested]
                .iter()
                .enumerate()
                .filter(|(_, b)| b.state == BufState::Queued)
                .min_by_key(|(_, b)| b.order)
                .map(|(i, _)| i);
            if let Some(i) = oldest {
                q.bufs[i].state = BufState::Filling;
            }
        }
        let filling = q.bufs[..q.requested]
            .iter()
            .any(|b| b.state == BufState::Filling);
        if self.script.sync_needs_buffer && !filling {
            return;
        }
        if q.subscribed.is_some_and(|(_, g)| g == generation) {
            if q.ev_len == depth {
                q.ev_head = (q.ev_head + 1) % EVENT_RING;
                q.ev_len -= 1;
                q.counters.events_dropped += 1;
            }
            let at = (q.ev_head + q.ev_len) % EVENT_RING;
            q.events[at] = Some(FrameSync {
                frame_sequence: k as u32,
                sequence: q.event_seq,
                pending: 0,
                timestamp_ns: q.base_ns + ts.ns(),
                id: 0,
            });
            q.ev_len += 1;
            q.event_seq = q.event_seq.wrapping_add(1);
        }
    }

    fn on_frame(&mut self, k: u64, ts: Timestamp) {
        let script = &self.script;
        let q = &mut self.q;
        let filling = q.bufs[..q.requested]
            .iter()
            .position(|b| b.state == BufState::Filling);
        match filling {
            None => q.counters.starved += 1,
            Some(i) => {
                if let (Some(stats), Some(incoming)) = (q.stats.get_mut(i), q.incoming.as_mut()) {
                    std::mem::swap(stats, incoming);
                }
                let mut flags = script
                    .timestamp_flags
                    .unwrap_or(BUF_FLAG_TIMESTAMP_MONOTONIC | BUF_FLAG_TSTAMP_SRC_SOE);
                if script.error_buffers.contains(&k) {
                    flags |= BUF_FLAG_ERROR;
                }
                let eof = flags & BUF_FLAG_TSTAMP_SRC_MASK != BUF_FLAG_TSTAMP_SRC_SOE;
                let sequence = if script.sequence_gaps {
                    k as u32
                } else {
                    q.sequence = q.sequence.wrapping_add(1);
                    q.sequence - 1
                };
                let order = q.next_order();
                q.bufs[i] = Buf {
                    state: BufState::Done,
                    order,
                    visible_ns: if script.late_buffers.contains(&k) {
                        u64::MAX
                    } else {
                        q.now_ns
                    },
                    ts_ns: q.base_ns
                        + ts.ns()
                        + if eof && !script.eof_flag_start_stamp {
                            READOUT_NS
                        } else {
                            0
                        },
                    flags,
                    bytesused: if script.short_buffers.contains(&k) {
                        q.image / 2
                    } else {
                        q.image
                    },
                    sequence,
                    truth: q.last_truth,
                };
                q.content[i] = frame_tag(sequence);
                q.counters.buffers_done += 1;
            }
        }
        let gone = script.gone_after.filter(|&(at, _)| at == k);
        let failed = script.queue_error_after == Some(k);
        q.queue_failed |= failed;
        // Each fault fires once: a later start streams clean.
        if failed {
            self.script.queue_error_after = None;
        }
        if let Some((_, how)) = gone {
            self.script.gone_after = None;
            self.vanish(how);
        }
    }

    /// The device goes away: every open node answers ENODEV.
    fn vanish(&mut self, how: Gone) {
        self.generation += 1;
        self.q.streaming = false;
        self.q.subscribed = None;
        self.q.ev_len = 0;
        match how {
            Gone::Removed => self.q.absent = true,
            Gone::Reenumerated(seed) => self.renumber(seed),
        }
    }

    fn renumber(&mut self, seed: u64) {
        let base = self.graph.next_id + 1000;
        self.graph.renumber(seed, base);
        self.graph.topology.version += 1;
    }

    /// The entity behind a device node of `kind`.
    fn entity_of(&self, dev: DevNode, kind: u32) -> Option<(u32, String)> {
        let t = &self.graph.topology;
        let interface = t
            .interfaces
            .iter()
            .find(|i| i.devnode == dev && i.kind == kind)?;
        let link = t.links.iter().find(|l| {
            l.flags & LINK_TYPE_MASK == LINK_TYPE_INTERFACE && l.source == interface.id
        })?;
        let name = self.graph.entity_name(link.sink)?;
        Some((link.sink, name.to_owned()))
    }

    /// The bench sensor named `entity`, when it is one.
    fn bench(&self, entity: &str) -> Option<&BenchSensor> {
        self.graph.bench.iter().find(|b| b.entity == entity)
    }

    /// The size held on pad 0 of entity `id`, else `fallback`'s first.
    fn held_size(&self, id: u32, fallback: &BenchSensor) -> (u32, u32) {
        let pad = self.graph.pad_by_index(id, 0).map(|p| p.id);
        self.graph
            .formats
            .iter()
            .find(|(p, _)| Some(*p) == pad)
            .map(|(_, f)| (f.width, f.height))
            .filter(|&(w, h)| w > 0 && h > 0)
            .or_else(|| fallback.sizes.first().copied())
            .unwrap_or((0, 0))
    }

    fn alter(&self, entity: &str, pad: Option<u32>, field: Field) -> u32 {
        match &self.script.alter {
            Some((e, p, f)) if e == entity && *p == pad && *f == field => 2,
            _ => 0,
        }
    }
}

/// An open node of the fake. Dropping it closes it.
#[derive(Debug)]
pub struct Handle {
    state: Rc<RefCell<State>>,
    dev: DevNode,
    kind: u32,
    generation: u32,
    name: String,
}

impl Drop for Handle {
    fn drop(&mut self) {
        let mut s = self.state.borrow_mut();
        s.live -= 1;
        // A closed fd leaves the epoll set.
        let (dev, kind, generation) = (self.dev, self.kind, self.generation);
        for slot in &mut s.q.armed {
            if slot.is_some_and(|a| a.dev == dev && a.kind == kind && a.generation == generation) {
                *slot = None;
            }
        }
        if s.q.subscribed == Some((dev, generation)) && kind == INTERFACE_V4L_SUBDEV {
            s.q.subscribed = None;
            s.q.ev_len = 0;
        }
        s.log.push(Event::Closed(std::mem::take(&mut self.name)));
    }
}

/// The tag of the frame with buffer sequence `sequence`: what the fake's
/// DMA writes, never 0.
pub const fn frame_tag(sequence: u32) -> u64 {
    (sequence as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// The word at byte `offset` of a buffer holding the frame tagged `tag`.
pub const fn frame_word(tag: u64, offset: usize) -> u64 {
    (tag ^ offset as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
}

/// A read-only mapping of a fake buffer: its words are computed from what
/// the fake's DMA wrote there last. Dropping it unmaps it.
#[derive(Debug)]
pub struct FakeMapping {
    state: Rc<RefCell<State>>,
    index: usize,
    len: usize,
}

impl BufferBytes for FakeMapping {
    fn len(&self) -> usize {
        self.len
    }

    fn load_u64(&self, offset: usize) -> Option<u64> {
        if !offset.is_multiple_of(8) || offset.checked_add(8)? > self.len {
            return None;
        }
        let tag = self.state.borrow().q.content[self.index];
        Some(frame_word(tag, offset))
    }
}

impl Drop for FakeMapping {
    fn drop(&mut self) {
        let mut s = self.state.borrow_mut();
        s.live -= 1;
        s.q.counters.mappings -= 1;
        s.log.push(Event::Closed("mapping".into()));
    }
}

/// An exported buffer of the fake. Dropping it closes it.
#[derive(Debug)]
pub struct FakeExport {
    state: Rc<RefCell<State>>,
    pub index: u32,
}

impl Drop for FakeExport {
    fn drop(&mut self) {
        let mut s = self.state.borrow_mut();
        s.live -= 1;
        s.q.counters.exports -= 1;
        s.log.push(Event::Closed("export".into()));
    }
}

/// The fake's graph lock. Dropping it releases the lock.
#[derive(Debug)]
pub struct FakeLock {
    state: Rc<RefCell<State>>,
}

impl Drop for FakeLock {
    fn drop(&mut self) {
        let mut s = self.state.borrow_mut();
        s.live -= 1;
        s.lock_held = false;
        s.log.push(Event::Unlocked);
    }
}

/// The fake kernel.
#[derive(Debug)]
pub struct FakeKernel {
    state: Rc<RefCell<State>>,
}

impl FakeKernel {
    pub fn new(graph: FakeGraph, script: Script) -> Self {
        let mut graph = graph;
        for (name, route) in &script.preset_routes {
            if let Some(id) = graph.entity_id(name) {
                graph.routes.push((id, *route));
            }
        }
        Self {
            state: Rc::new(RefCell::new(State {
                graph,
                script,
                calls: [0; Op::COUNT],
                log: Vec::new(),
                live: 0,
                generation: 0,
                stale_ids: 0,
                lock_held: false,
                q: Model::default(),
                hash: 0xcbf2_9ce4_8422_2325,
            })),
        }
    }

    /// Calls of `op` so far.
    pub fn calls(&self, op: Op) -> u64 {
        self.state.borrow().calls[op.index()]
    }

    /// Calls of every mutating operation so far.
    pub fn mutating_calls(&self) -> u64 {
        let s = self.state.borrow();
        ALL_OPS
            .iter()
            .filter(|op| op.mutates())
            .map(|op| s.calls[op.index()])
            .sum()
    }

    /// Calls of every operation so far.
    pub fn all_calls(&self) -> u64 {
        self.state.borrow().calls.iter().sum()
    }

    /// Open handles (the lock included).
    pub fn live(&self) -> i64 {
        self.state.borrow().live
    }

    pub fn stale_ids(&self) -> u64 {
        self.state.borrow().stale_ids
    }

    /// The log so far, in call order.
    pub fn log(&self) -> Vec<Event> {
        self.state.borrow().log.clone()
    }

    /// Changes the graph in place (a test's edit, before a start).
    pub fn edit(&self, change: impl FnOnce(&mut FakeGraph)) {
        change(&mut self.state.borrow_mut().graph);
    }

    /// Changes the fault script (a test's edit, between starts).
    pub fn script(&self, change: impl FnOnce(&mut Script)) {
        change(&mut self.state.borrow_mut().script);
    }

    /// A re-enumeration (a USB bridge coming back, F23): every id renumbered,
    /// topology_version + 1, open sub-device and video handles gone.
    pub fn reenumerate(&self, seed: u64) {
        let mut s = self.state.borrow_mut();
        s.renumber(seed);
        s.generation += 1;
    }

    /// The device comes back after [`Gone::Removed`]: re-enumerated with new
    /// ids.
    pub fn readd(&self, seed: u64) {
        self.reenumerate(seed);
        self.state.borrow_mut().q.absent = false;
    }

    /// Attaches the sensor a stream is driven by (before STREAMON); its time
    /// 0 is now.
    pub fn attach(&self, sim: SimSensor) {
        let mut s = self.state.borrow_mut();
        let q = &mut s.q;
        let shape = |sim: &SimSensor| sim.new_stats().ok();
        q.incoming = shape(&sim);
        q.stats = (0..MAX_BUFS).filter_map(|_| shape(&sim)).collect();
        q.base_ns = q.now_ns;
        q.frames = 0;
        q.ended = false;
        q.queue_failed = false;
        q.sim = Some(sim);
    }

    /// Runs `f` on the attached simulator.
    pub fn with_sim<T>(&self, f: impl FnOnce(&SimSensor) -> T) -> Option<T> {
        self.state.borrow().q.sim.as_ref().map(f)
    }

    /// Hands `slot` to the GPU stand-in for `duration_ns`.
    pub fn gpu_submit(&self, slot: usize, duration_ns: u64) {
        let mut s = self.state.borrow_mut();
        let q = &mut s.q;
        let due = q.now_ns + duration_ns;
        if let Some(free) = q.gpu.iter_mut().find(|j| j.is_none()) {
            // The cast is exact: slot < MAX_BUFS.
            *free = Some((slot as u32, due));
        }
    }

    /// A GPU job that has ended by now, earliest first.
    pub fn gpu_done(&self) -> Option<usize> {
        self.gpu_take(false)
    }

    /// The earliest GPU job, time moved to its end (a stop waiting for the
    /// GPU's last completion).
    pub fn gpu_finish(&self) -> Option<usize> {
        self.gpu_take(true)
    }

    fn gpu_take(&self, wait: bool) -> Option<usize> {
        let mut s = self.state.borrow_mut();
        let q = &mut s.q;
        let now = q.now_ns;
        let (at, due) = q
            .gpu
            .iter()
            .enumerate()
            .filter_map(|(i, j)| j.map(|(_, due)| (i, due)))
            .filter(|&(_, due)| wait || due <= now)
            .min_by_key(|&(_, due)| due)?;
        let (slot, _) = q.gpu[at].take()?;
        q.now_ns = q.now_ns.max(due);
        Some(slot as usize)
    }

    /// GPU jobs in flight.
    pub fn gpu_busy(&self) -> usize {
        self.state.borrow().q.gpu.iter().flatten().count()
    }

    pub fn counters(&self) -> FakeCounters {
        self.state.borrow().q.counters
    }

    /// The fake's time.
    pub fn time(&self) -> Timestamp {
        Timestamp::from_ns(self.state.borrow().q.now_ns)
    }

    /// Whether the attached simulator has ended.
    pub fn ended(&self) -> bool {
        self.state.borrow().q.ended
    }

    /// The hash of every call so far, with the time of each (P35).
    pub fn call_hash(&self) -> u64 {
        self.state.borrow().hash
    }

    /// The simulator's frame in buffer `slot` and its controls (truth).
    pub fn buffer_truth(&self, slot: usize) -> Option<(u64, ControlState)> {
        self.state.borrow().q.bufs.get(slot).and_then(|b| b.truth)
    }

    /// The fd number buffer `index` was queued with last (lane L0b).
    pub fn queued_fd(&self, index: usize) -> Option<i32> {
        self.state.borrow().q.fds.get(index).copied().flatten()
    }

    /// The batch written before STREAMON.
    pub fn warm(&self) -> Option<ControlBatch> {
        self.state.borrow().q.warm
    }

    /// Moves the statistics of buffer `slot` into `stats` (a swap).
    pub fn take_stats(&self, slot: usize, stats: &mut FrameStats) {
        if let Some(held) = self.state.borrow_mut().q.stats.get_mut(slot) {
            std::mem::swap(held, stats);
        }
    }

    fn handle(&self, dev: DevNode, kind: u32, name: String) -> Handle {
        let mut s = self.state.borrow_mut();
        s.live += 1;
        Handle {
            state: Rc::clone(&self.state),
            dev,
            kind,
            generation: s.generation,
            name,
        }
    }

    /// The entity behind a handle, or ENODEV once it is gone.
    fn target(&self, op: Op, handle: &Handle) -> Result<(u32, String), KernelError> {
        let mut s = self.state.borrow_mut();
        let found = if handle.generation == s.generation {
            s.entity_of(handle.dev, handle.kind)
        } else {
            None
        };
        s.call(op, found.as_ref().map(|(_, n)| n.as_str()));
        found.ok_or(KernelError::new(op, Errno::NODEV))
    }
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

impl FakeKernel {
    /// QBUF of `index`: MMAP when `fd` is `None`, else DMABUF by `fd`.
    fn enqueue(&mut self, video: &Handle, index: u32, fd: Option<i32>) -> Result<(), KernelError> {
        let mut s = self.state.borrow_mut();
        s.check(Op::Queue, video)?;
        if s.q.queue_failed {
            return Err(KernelError::new(Op::Queue, Errno::IO));
        }
        let q = &mut s.q;
        let i = index as usize;
        let free = i < q.requested && matches!(q.bufs[i].state, BufState::User | BufState::Idle);
        if !free {
            return Err(KernelError::new(Op::Queue, Errno::INVAL));
        }
        let wanted = if fd.is_some() {
            Memory::Dmabuf
        } else {
            Memory::Mmap
        };
        if q.memory != wanted {
            q.counters.wrong_memory += 1;
            return Err(KernelError::new(Op::Queue, Errno::INVAL));
        }
        if let Some(fd) = fd {
            q.counters.dmabuf_queues += 1;
            if q.fds[i].is_some_and(|last| last != fd) {
                q.counters.fd_changes += 1;
            }
            q.fds[i] = Some(fd);
        }
        let order = q.next_order();
        q.bufs[i] = Buf {
            state: BufState::Queued,
            order,
            ..Buf::default()
        };
        Ok(())
    }
}

impl Kernel for FakeKernel {
    type Media = Handle;
    type Lock = FakeLock;
    type Subdev = Handle;
    type Video = Handle;
    type Export = FakeExport;
    type Mapping = FakeMapping;

    fn open_media(&mut self, dev: DevNode) -> Result<Handle, KernelError> {
        self.state.borrow_mut().call(Op::OpenMedia, None);
        if dev != MEDIA_DEV {
            return Err(KernelError::new(Op::OpenMedia, Errno::NOENT));
        }
        Ok(self.handle(dev, 0, "media".into()))
    }

    fn media_info(&mut self, _media: &Handle) -> Result<MediaInfo, KernelError> {
        let mut s = self.state.borrow_mut();
        s.call(Op::MediaInfo, None);
        Ok(s.graph.info.clone())
    }

    fn topology(&mut self, _media: &Handle, into: &mut Topology) -> Result<(), KernelError> {
        let mut s = self.state.borrow_mut();
        s.call(Op::Topology, None);
        into.clone_from(&s.graph.topology);
        Ok(())
    }

    fn setup_link(
        &mut self,
        _media: &Handle,
        source: PadRef,
        sink: PadRef,
        flags: u32,
    ) -> Result<(), KernelError> {
        let mut s = self.state.borrow_mut();
        let name = s.graph.entity_name(source.entity).map(str::to_owned);
        s.call(Op::SetupLink, name.as_deref());
        let einval = KernelError::new(Op::SetupLink, Errno::INVAL);
        let pads = (
            s.graph
                .pad_by_index(source.entity, source.index)
                .map(|p| p.id),
            s.graph.pad_by_index(sink.entity, sink.index).map(|p| p.id),
        );
        let (Some(from), Some(to)) = pads else {
            s.stale_ids += 1;
            return Err(einval);
        };
        let Some(link) = s.graph.topology.links.iter_mut().find(|l| {
            l.flags & LINK_TYPE_MASK == LINK_TYPE_DATA && l.source == from && l.sink == to
        }) else {
            return Err(einval);
        };
        if link.flags & LINK_IMMUTABLE != 0 && link.flags & LINK_ENABLED != flags & LINK_ENABLED {
            return Err(einval);
        }
        link.flags = (link.flags & !LINK_ENABLED) | (flags & LINK_ENABLED);
        Ok(())
    }

    fn lock_graph(&mut self, _media: &Handle) -> Result<Locked<FakeLock>, KernelError> {
        let mut s = self.state.borrow_mut();
        s.call(Op::LockGraph, None);
        if s.script.lock_busy || s.lock_held {
            return Ok(Locked::Busy);
        }
        s.lock_held = true;
        s.live += 1;
        Ok(Locked::Taken(FakeLock {
            state: Rc::clone(&self.state),
        }))
    }

    fn open_subdev(&mut self, dev: DevNode) -> Result<Handle, KernelError> {
        let found = self.state.borrow().entity_of(dev, INTERFACE_V4L_SUBDEV);
        let name = found.as_ref().map(|(_, n)| n.as_str());
        self.state.borrow_mut().call(Op::OpenSubdev, name);
        let (_, name) = found.ok_or(KernelError::new(Op::OpenSubdev, Errno::NODEV))?;
        Ok(self.handle(dev, INTERFACE_V4L_SUBDEV, name))
    }

    fn subdev_caps(&mut self, subdev: &Handle) -> Result<SubdevCaps, KernelError> {
        let (_, name) = self.target(Op::SubdevCaps, subdev)?;
        let streams = self.state.borrow().script.streams && name.starts_with("Intel IPU6 CSI2 ");
        Ok(SubdevCaps {
            version: 0x0006_0c00,
            capabilities: if streams { SUBDEV_CAP_STREAMS } else { 0 },
        })
    }

    fn set_client_streams(&mut self, subdev: &Handle) -> Result<(), KernelError> {
        self.target(Op::ClientCap, subdev).map(|_| ())
    }

    fn subdev_format(
        &mut self,
        subdev: &Handle,
        pad: u32,
        set: Option<MbusFormat>,
    ) -> Result<MbusFormat, KernelError> {
        let op = if set.is_some() {
            Op::SetFormat
        } else {
            Op::GetFormat
        };
        let (entity, name) = self.target(op, subdev)?;
        let mut s = self.state.borrow_mut();
        let pad_id = s
            .graph
            .pad_by_index(entity, pad)
            .map(|p| p.id)
            .ok_or(KernelError::new(op, Errno::INVAL))?;
        if let Some(format) = set {
            s.graph.formats.retain(|(p, _)| *p != pad_id);
            s.graph.formats.push((pad_id, format));
        }
        let held = s.graph.formats.iter().find(|(p, _)| *p == pad_id).map_or(
            MbusFormat {
                width: 0,
                height: 0,
                code: 0,
                field: 0,
            },
            |(_, f)| *f,
        );
        let at = Some(pad);
        Ok(MbusFormat {
            width: held.width - s.alter(&name, at, Field::Width),
            height: held.height - s.alter(&name, at, Field::Height),
            code: held.code + s.alter(&name, at, Field::Code),
            field: held.field + s.alter(&name, at, Field::Field),
        })
    }

    fn subdev_routing(
        &mut self,
        subdev: &Handle,
        routes: &mut [Route],
    ) -> Result<u32, KernelError> {
        let (entity, _) = self.target(Op::GetRouting, subdev)?;
        let s = self.state.borrow();
        if !s.script.streams {
            return Err(KernelError::new(Op::GetRouting, Errno::NOTTY));
        }
        let mut count = 0;
        for (_, route) in s.graph.routes.iter().filter(|(e, _)| *e == entity) {
            if let Some(slot) = routes.get_mut(count) {
                *slot = *route;
            }
            count += 1;
        }
        Ok(count as u32)
    }

    fn set_subdev_routing(
        &mut self,
        subdev: &Handle,
        routes: &mut [Route],
    ) -> Result<(), KernelError> {
        let (entity, _) = self.target(Op::SetRouting, subdev)?;
        let mut s = self.state.borrow_mut();
        if !s.script.streams {
            return Err(KernelError::new(Op::SetRouting, Errno::NOTTY));
        }
        s.graph.routes.retain(|(e, _)| *e != entity);
        s.graph.routes.extend(routes.iter().map(|r| (entity, *r)));
        Ok(())
    }

    /// A bench sensor's codes (the order its flips give); any other
    /// entity refuses (ENOTTY), as a driver without the call.
    fn subdev_enum_code(
        &mut self,
        subdev: &Handle,
        pad: u32,
        index: u32,
    ) -> Result<Option<u32>, KernelError> {
        let (_, name) = self.target(Op::GetFormat, subdev)?;
        let s = self.state.borrow();
        let bench = s
            .bench(&name)
            .ok_or(KernelError::new(Op::GetFormat, Errno::NOTTY))?;
        if pad != 0 {
            return Err(KernelError::new(Op::GetFormat, Errno::INVAL));
        }
        Ok(bench
            .codes_now()
            .get(index as usize)
            .map(|code| code.mbus()))
    }

    /// A bench sensor's sizes, the same for each of its codes.
    fn subdev_enum_size(
        &mut self,
        subdev: &Handle,
        pad: u32,
        code: u32,
        index: u32,
    ) -> Result<Option<(u32, u32)>, KernelError> {
        let (_, name) = self.target(Op::GetFormat, subdev)?;
        let s = self.state.borrow();
        let bench = s
            .bench(&name)
            .ok_or(KernelError::new(Op::GetFormat, Errno::NOTTY))?;
        if pad != 0 || !bench.codes_now().iter().any(|c| c.mbus() == code) {
            return Err(KernelError::new(Op::GetFormat, Errno::INVAL));
        }
        Ok(bench.sizes.get(index as usize).copied())
    }

    /// A bench sensor's crop default; nothing else has a selection.
    fn subdev_selection(
        &mut self,
        subdev: &Handle,
        pad: u32,
        target: u32,
    ) -> Result<SelectionRect, KernelError> {
        let (_, name) = self.target(Op::GetFormat, subdev)?;
        let s = self.state.borrow();
        let einval = KernelError::new(Op::GetFormat, Errno::INVAL);
        let crop = s.bench(&name).and_then(|b| b.crop).ok_or(einval)?;
        if pad != 0 || target != SEL_TGT_CROP_DEFAULT {
            return Err(einval);
        }
        let (left, top, width, height) = crop;
        Ok(SelectionRect {
            left,
            top,
            width,
            height,
        })
    }

    fn open_video(&mut self, dev: DevNode) -> Result<(Handle, VideoCaps), KernelError> {
        let found = self.state.borrow().entity_of(dev, INTERFACE_V4L_VIDEO);
        let name = found.as_ref().map(|(_, n)| n.as_str());
        self.state.borrow_mut().call(Op::OpenVideo, name);
        let (_, name) = found.ok_or(KernelError::new(Op::OpenVideo, Errno::NODEV))?;
        let queue = if self.state.borrow().script.multiplanar {
            CAP_VIDEO_CAPTURE_MPLANE
        } else {
            CAP_VIDEO_CAPTURE
        };
        let device_caps = queue | CAP_STREAMING | CAP_IO_MC;
        let caps = VideoCaps {
            capabilities: device_caps | CAP_DEVICE_CAPS,
            device_caps,
        };
        Ok((self.handle(dev, INTERFACE_V4L_VIDEO, name), caps))
    }

    fn set_video_format(
        &mut self,
        video: &Handle,
        format: &PixFormat,
    ) -> Result<PixFormat, KernelError> {
        let (_, name) = self.target(Op::VideoFormat, video)?;
        let mut s = self.state.borrow_mut();
        // 10-bit packed lines are 5 bytes per 4 pixels, padded when the
        // script says so; 8-bit samples and 16-bit containers are padded to
        // 64 bytes (3856 px: 7744 B per line, F7).
        let bytesperline = if PIX_FMT_BAYER10P.contains(&format.pixelformat) {
            let line = format.width.div_ceil(4) * 5;
            s.script.packed_pitch.map_or(line, |pitch| pitch.max(line))
        } else if PIX_FMT_BAYER8.contains(&format.pixelformat) {
            format.width.div_ceil(64) * 64
        } else {
            (format.width * 2).div_ceil(64) * 64
        };
        s.q.image = bytesperline * format.height;
        s.q.height = format.height;
        Ok(PixFormat {
            width: format.width - s.alter(&name, None, Field::Width),
            height: format.height - s.alter(&name, None, Field::Height),
            pixelformat: format.pixelformat + s.alter(&name, None, Field::Code),
            field: FIELD_NONE + s.alter(&name, None, Field::Field),
            bytesperline,
            sizeimage: bytesperline * format.height,
        })
    }

    /// A bench sensor's answers ([`BenchSensor::control`], its exposure
    /// maximum the simulator's once one runs); else the OV08X40 driver's
    /// ranges, the exposure maximum the simulator's driver (fixed, or
    /// following the frame length).
    fn query_control(&mut self, subdev: &Handle, id: u32) -> Result<ControlInfo, KernelError> {
        let (entity, name) = self.target(Op::QueryControl, subdev)?;
        let mut s = self.state.borrow_mut();
        if let Some(e) = s
            .script
            .query_errors
            .iter_mut()
            .find(|e| e.0 == id && e.2 > 0)
        {
            if e.2 != u32::MAX {
                e.2 -= 1;
            }
            return Err(KernelError::new(Op::QueryControl, e.1));
        }
        if let Some(bench) = s.bench(&name) {
            if let Some(&(_, errno)) = bench.busy.iter().find(|b| b.0 == id) {
                return Err(KernelError::new(Op::QueryControl, errno));
            }
            let size = s.held_size(entity, bench);
            let mut info = bench
                .control(id, size)
                .ok_or(KernelError::new(Op::QueryControl, Errno::INVAL))?;
            if let (CID_EXPOSURE, Some(sim)) = (id, s.q.sim.as_ref()) {
                info.maximum = i64::from(sim.driver_exposure_max());
            }
            return Ok(info);
        }
        let h = i64::from(s.q.height);
        let exposure_max =
            s.q.sim
                .as_ref()
                .map_or(4992, SimSensor::driver_exposure_max);
        let info = |minimum: i64, maximum: i64| ControlInfo {
            id,
            minimum,
            maximum,
            step: 1,
            default_value: minimum,
            flags: 0,
        };
        match id {
            CID_EXPOSURE => Ok(info(4, i64::from(exposure_max))),
            CID_ANALOGUE_GAIN => Ok(info(128, 1984)),
            CID_VBLANK => Ok(info(2500 - h, 32767 - h)),
            CID_DIGITAL_GAIN => Ok(ControlInfo {
                default_value: 2560,
                ..info(1024, 4095)
            }),
            // Read-only, one value (min = max = default), when the script
            // gives the pixel rate.
            CID_PIXEL_RATE | CID_HBLANK => match s.script.pixel_rate {
                Some(rate) => {
                    let value = if id == CID_PIXEL_RATE {
                        rate
                    } else {
                        OV08X40_LINE_PIXELS - OV08X40_WIDTH
                    };
                    Ok(info(value, value))
                }
                None => Err(KernelError::new(Op::QueryControl, Errno::INVAL)),
            },
            _ => Err(KernelError::new(Op::QueryControl, Errno::INVAL)),
        }
    }

    /// Before the first start of frame, a batch is the simulator's initial
    /// state (it was built with it); after, it runs on the simulator inline.
    fn set_controls(
        &mut self,
        subdev: &Handle,
        controls: &mut [ExtControl],
    ) -> Result<(), KernelError> {
        let mut s = self.state.borrow_mut();
        s.check(Op::SetControls, subdev)?;
        // A bench sensor's flips (the survey's, before any stream).
        let flips = !controls.is_empty()
            && controls
                .iter()
                .all(|c| matches!(c.id(), CID_HFLIP | CID_VFLIP));
        if flips {
            let name = subdev.name.clone();
            let Some(bench) = s.graph.bench.iter_mut().find(|b| b.entity == name) else {
                return Err(KernelError::new(Op::SetControls, Errno::INVAL));
            };
            for c in controls.iter() {
                let on = c.value() != 0;
                match c.id() {
                    CID_HFLIP => bench.flips.0 = on,
                    _ => bench.flips.1 = on,
                }
            }
            s.log.push(Event::Call(Op::SetControls, Some(name)));
            return Ok(());
        }
        // A control the script refuses: the whole call, nothing written.
        let refused = s
            .script
            .refused_controls
            .iter()
            .find(|r| controls.iter().any(|c| c.id() == r.0))
            .map(|r| r.1);
        if let Some(errno) = refused {
            s.q.counters.control_refusals += 1;
            // The cast is exact: at most 4 controls.
            let count = controls.len() as u32;
            return Err(KernelError::controls(errno, count, count));
        }
        // A control a bench sensor's driver lacks: the whole call refused.
        let lacks = s
            .bench(&subdev.name)
            .is_some_and(|b| controls.iter().any(|c| b.missing.contains(&c.id())));
        if lacks {
            s.q.counters.bad_controls += 1;
            return Err(KernelError::new(Op::SetControls, Errno::INVAL));
        }
        let Some(batch) = controls::decode(controls, s.q.height) else {
            s.q.counters.bad_controls += 1;
            return Err(KernelError::new(Op::SetControls, Errno::INVAL));
        };
        if !s.q.streaming {
            s.q.counters.warm_calls += 1;
            // The driver keeps what each call wrote: a second warm call
            // (an unread control's own, N2) adds to the first.
            let mut warm = ControlBatch::new();
            for write in s.q.warm.iter().flat_map(|w| w.iter()) {
                if batch.get(write.control()).is_none() {
                    warm.push(write);
                }
            }
            for write in batch.iter() {
                warm.push(write);
            }
            s.q.warm = Some(warm);
            return Ok(());
        }
        if s.q.frames == 0 {
            s.q.counters.early_calls += 1;
            return Ok(());
        }
        let n = s.q.counters.control_calls;
        s.q.counters.control_calls += 1;
        let fault = s.script.control_errors.iter().find(|e| e.0 == n).copied();
        let count = batch.len();
        let written = fault.map_or(count, |(_, _, idx)| {
            let idx = idx as usize;
            if idx >= count {
                0
            } else {
                idx
            }
        });
        let mut prefix = ControlBatch::new();
        for w in batch.iter().take(written) {
            prefix.push(w);
        }
        if !prefix.is_empty() {
            s.run_call(prefix);
        }
        match fault {
            Some((_, errno, idx)) => {
                s.q.counters.control_refusals += 1;
                // The cast is exact: at most 3 controls.
                let count = count as u32;
                Err(KernelError::controls(errno, idx.min(count), count))
            }
            None => Ok(()),
        }
    }

    fn subscribe_frame_sync(&mut self, subdev: &Handle) -> Result<(), KernelError> {
        let (_, name) = self.target(Op::Subscribe, subdev)?;
        let mut s = self.state.borrow_mut();
        let emits = match s.script.sync_at {
            SyncAt::Csi2 => name.starts_with("Intel IPU6 CSI2 "),
            SyncAt::Bridge => name == "Intel CVS",
            SyncAt::Sensor => name.starts_with("ov08x40 "),
            SyncAt::Nowhere => false,
        };
        if !emits {
            return Err(KernelError::new(Op::Subscribe, Errno::INVAL));
        }
        s.q.subscribed = Some((subdev.dev, subdev.generation));
        s.q.ev_len = 0;
        Ok(())
    }

    fn unsubscribe_frame_sync(&mut self, subdev: &Handle) -> Result<(), KernelError> {
        self.target(Op::Unsubscribe, subdev)?;
        let mut s = self.state.borrow_mut();
        s.q.subscribed = None;
        s.q.ev_len = 0;
        Ok(())
    }

    fn dequeue_event(&mut self, subdev: &Handle) -> Result<Option<FrameSync>, KernelError> {
        let mut s = self.state.borrow_mut();
        s.check(Op::DequeueEvent, subdev)?;
        let q = &mut s.q;
        if q.subscribed != Some((subdev.dev, subdev.generation)) || q.ev_len == 0 {
            return Ok(None);
        }
        let event = q.events[q.ev_head].take();
        q.ev_head = (q.ev_head + 1) % EVENT_RING;
        q.ev_len -= 1;
        // The cast is exact: ev_len < EVENT_RING.
        let pending = q.ev_len as u32;
        Ok(event.map(|e| FrameSync { pending, ..e }))
    }

    fn request_buffers(
        &mut self,
        video: &Handle,
        count: u32,
        memory: Memory,
    ) -> Result<(u32, u32), KernelError> {
        self.target(Op::RequestBuffers, video)?;
        let mut s = self.state.borrow_mut();
        let orphaned = s.script.orphaned_bufs;
        let q = &mut s.q;
        let caps = BUF_CAP_SUPPORTS_DMABUF
            | if orphaned {
                BUF_CAP_SUPPORTS_ORPHANED_BUFS
            } else {
                0
            };
        if q.streaming {
            return Err(KernelError::new(Op::RequestBuffers, Errno::BUSY));
        }
        if count == 0 && (q.counters.exports > 0 || q.counters.mappings > 0) && !orphaned {
            q.counters.ebusy += 1;
            return Err(KernelError::new(Op::RequestBuffers, Errno::BUSY));
        }
        q.requested = (count as usize).min(MAX_BUFS);
        q.bufs = [Buf::default(); MAX_BUFS];
        q.memory = memory;
        q.fds = [None; MAX_BUFS];
        q.content = [0; MAX_BUFS];
        // The cast is exact: requested <= MAX_BUFS.
        Ok((q.requested as u32, caps))
    }

    fn export_buffer(&mut self, video: &Handle, index: u32) -> Result<FakeExport, KernelError> {
        self.target(Op::ExportBuffer, video)?;
        let mut s = self.state.borrow_mut();
        if index as usize >= s.q.requested {
            return Err(KernelError::new(Op::ExportBuffer, Errno::INVAL));
        }
        if s.q.memory != Memory::Mmap {
            s.q.counters.wrong_memory += 1;
            return Err(KernelError::new(Op::ExportBuffer, Errno::INVAL));
        }
        s.live += 1;
        s.q.counters.exports += 1;
        Ok(FakeExport {
            state: Rc::clone(&self.state),
            index,
        })
    }

    fn queue(&mut self, video: &Handle, index: u32) -> Result<(), KernelError> {
        self.enqueue(video, index, None)
    }

    fn queue_dmabuf(
        &mut self,
        video: &Handle,
        index: u32,
        fd: BorrowedFd<'_>,
    ) -> Result<(), KernelError> {
        self.enqueue(video, index, Some(fd.as_raw_fd()))
    }

    fn map_read_only(&mut self, video: &Handle, index: u32) -> Result<FakeMapping, KernelError> {
        self.target(Op::MapBuffer, video)?;
        let mut s = self.state.borrow_mut();
        let i = index as usize;
        if i >= s.q.requested {
            return Err(KernelError::new(Op::MapBuffer, Errno::INVAL));
        }
        if s.q.memory != Memory::Mmap {
            s.q.counters.wrong_memory += 1;
            return Err(KernelError::new(Op::MapBuffer, Errno::INVAL));
        }
        s.live += 1;
        s.q.counters.mappings += 1;
        s.q.counters.maps += 1;
        let len = s.q.image as usize;
        Ok(FakeMapping {
            state: Rc::clone(&self.state),
            index: i,
            len,
        })
    }

    fn dequeue(&mut self, video: &Handle) -> Result<Option<Done>, KernelError> {
        let mut s = self.state.borrow_mut();
        s.check(Op::Dequeue, video)?;
        if s.q.queue_failed {
            return Err(KernelError::new(Op::Dequeue, Errno::IO));
        }
        let q = &mut s.q;
        if !q.streaming {
            return Err(KernelError::new(Op::Dequeue, Errno::INVAL));
        }
        let Some(i) = q.visible_done() else {
            return Ok(None);
        };
        let b = &mut q.bufs[i];
        b.state = BufState::User;
        Ok(Some(Done {
            // The cast is exact: i < MAX_BUFS.
            index: i as u32,
            flags: b.flags,
            bytesused: b.bytesused,
            sequence: b.sequence,
            timestamp_ns: b.ts_ns,
        }))
    }

    fn stream(&mut self, video: &Handle, on: bool) -> Result<(), KernelError> {
        let op = if on { Op::StreamOn } else { Op::StreamOff };
        self.target(op, video)?;
        let mut s = self.state.borrow_mut();
        let q = &mut s.q;
        if on && (q.sim.is_none() || q.requested == 0) {
            return Err(KernelError::new(op, Errno::INVAL));
        }
        q.streaming = on;
        if !on {
            // The next start's warm calls make its own warm batch.
            q.warm = None;
            // STREAMOFF takes every queued and done buffer back.
            for b in &mut q.bufs {
                if matches!(
                    b.state,
                    BufState::Queued | BufState::Filling | BufState::Done
                ) {
                    b.state = BufState::Idle;
                }
            }
        }
        Ok(())
    }

    fn arm_events(&mut self, subdev: &Handle, token: u64) -> Result<(), KernelError> {
        let mut s = self.state.borrow_mut();
        s.check(Op::Arm, subdev)?;
        s.arm(subdev, token, false);
        Ok(())
    }

    fn arm_capture(&mut self, video: &Handle, token: u64) -> Result<(), KernelError> {
        let mut s = self.state.borrow_mut();
        s.check(Op::Arm, video)?;
        s.arm(video, token, true);
        Ok(())
    }

    fn wait(&mut self, ready: &mut [Ready]) -> Result<usize, KernelError> {
        let mut s = self.state.borrow_mut();
        s.quiet(Op::Wait);
        let mut advanced = false;
        loop {
            let n = s.collect(ready);
            if n > 0 {
                s.q.counters.wakes += u64::from(advanced);
                return Ok(n);
            }
            if !s.step() {
                return Ok(0);
            }
            advanced = true;
        }
    }

    fn now(&self) -> Timestamp {
        Timestamp::from_ns(self.state.borrow().q.now_ns)
    }
}
