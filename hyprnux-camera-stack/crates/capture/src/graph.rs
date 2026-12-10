//! The media graph: [`find`] walks the graph by names, picks the colour
//! sensor and checks its path against the descriptions; [`configure`] takes
//! the graph lock, sets and reads back the formats, writes the one link
//! (D9) and reads the topology back.
//!
//! A sensor without a file is described from its driver
//! ([`hyprnux_camera_stack_sensor::probe`]): under the graph lock, its
//! codes, sizes, selection and controls are read and its flips set for an
//! upright image. A sensor with a file is never surveyed, so a path whose
//! sensors all have files makes exactly the calls it made before.
//!
//! The sensor's path: straight to an IPU6 CSI2, or through one entity. An
//! entity a bridge file names lets through what its file allows for a
//! sensor the file lists; any other (no file, or a file that does not list
//! the sensor) passes the sensor's own modes, with a note.
//!
//! Entities are found by name, never by number, and ids are never kept
//! across starts (D10). This module depends only on the kernel seam and the
//! sensor crate's descriptions, so it can move to its own crate (D1).

use std::borrow::Cow;

use hyprnux_camera_stack_sensor::description::{BusCode, Cfa, Mode, SensorDescription, SensorKind};
use hyprnux_camera_stack_sensor::platform::PlatformDescription;
use hyprnux_camera_stack_sensor::probe::{self, DriverFacts, DriverMode, Probed, Range};
use hyprnux_camera_stack_sensor::units::Size;
use hyprnux_camera_stack_sensor::Catalog;
use hyprnux_camera_stack_uapi::media::{
    INTERFACE_V4L_SUBDEV, INTERFACE_V4L_VIDEO, LINK_ENABLED, LINK_TYPE_DATA, LINK_TYPE_INTERFACE,
    LINK_TYPE_MASK, MEDIA_VERSION_V2_INDEX, PAD_SINK, PAD_SOURCE,
};
use hyprnux_camera_stack_uapi::subdev::{
    ExtControl, MbusFormat, Route, CID_ANALOGUE_GAIN, CID_CAMERA_ORIENTATION,
    CID_CAMERA_SENSOR_ROTATION, CID_DIGITAL_GAIN, CID_EXPOSURE, CID_HBLANK, CID_HFLIP,
    CID_PIXEL_RATE, CID_VBLANK, CID_VFLIP, ROUTE_ACTIVE, SEL_TGT_CROP_DEFAULT, SEL_TGT_NATIVE_SIZE,
    SUBDEV_CAP_STREAMS,
};
use hyprnux_camera_stack_uapi::video::{
    PixFormat, VideoCaps, CAP_STREAMING, CAP_VIDEO_CAPTURE, CAP_VIDEO_CAPTURE_MPLANE, FIELD_NONE,
    PIX_FMT_BAYER10, PIX_FMT_BAYER10P, PIX_FMT_BAYER12, PIX_FMT_BAYER8,
};

use crate::kernel::{
    ControlInfo, DevNode, Entity, Kernel, KernelError, Link, Locked, MediaInfo, Op, Pad, PadRef,
    Topology,
};
use crate::trace::Trace;

/// `MEDIA_ENT_F_CAM_SENSOR`.
pub const FUNCTION_CAM_SENSOR: u32 = 0x0002_0001;

/// The infrared sensor gazed owns: never opened here, file or not.
pub const GAZED_SENSOR: &str = "hm1092";

/// `V4L2_CAMERA_ORIENTATION_FRONT`.
const ORIENTATION_FRONT: i64 = 0;

/// Routes read from a streams-capable CSI2 at most.
const MAX_ROUTES: usize = 16;
/// Bus codes and frame sizes read from a sensor at most.
const MAX_CODES: u32 = 32;
const MAX_SIZES: u32 = 32;

/// One entity of the colour path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub entity: u32,
    pub name: String,
    pub dev: DevNode,
}

/// A sensor entity the daemon does not stream from, and why.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Listed {
    pub entity: String,
    pub why: ListedWhy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ListedWhy {
    /// No file names it and a sensor with a file was chosen: never opened.
    NoFile,
    /// Its file says `kind: infrared`: gazed's, never opened here.
    Infrared,
    /// The infrared sensor gazed owns ([`GAZED_SENSOR`]): never opened.
    Gazed,
    /// No file, and its driver offers monochrome codes only: an infrared
    /// or mono sensor, never the colour camera.
    Mono,
    /// No file, and its driver's answers make no description (the reason
    /// is in [`Path::notes`] or the refusal).
    NoDescription,
    /// A colour sensor another one was chosen over.
    NotChosen,
}

impl std::fmt::Display for ListedWhy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ListedWhy::NoFile => "no sensor file",
            ListedWhy::Infrared => "its file says infrared",
            ListedWhy::Gazed => "gazed's infrared sensor",
            ListedWhy::Mono => "monochrome codes only",
            ListedWhy::NoDescription => "no description from its driver",
            ListedWhy::NotChosen => "another sensor was chosen",
        })
    }
}

/// The entity between the sensor and the CSI2, when there is one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Bridge {
    pub node: Node,
    /// Its bridge file (`intel-cvs`); `None`: no file names the entity, or
    /// the file does not list the sensor, and the sensor's own modes pass.
    pub file: Option<String>,
    pub sink: u32,
    pub source: u32,
}

/// The colour path of one start, found by names in one topology walk.
#[derive(Debug, Clone, PartialEq)]
pub struct Path {
    pub sensor: Node,
    /// The sensor's description name (`ov08x40`): its file's, or the
    /// name the driver's description took.
    pub sensor_file: String,
    pub sensor_source: u32,
    pub bridge: Option<Bridge>,
    pub csi2: Node,
    pub csi2_sink: u32,
    pub csi2_source: u32,
    pub capture: Node,
    pub capture_sink: u32,
    /// Data link ids, sensor to capture: sensor to bridge and bridge to
    /// CSI2 (or sensor to CSI2), then CSI2 to capture.
    pub links: Vec<u32>,
    pub topology_version: u64,
    /// Sensor entities seen and not streamed from.
    pub listed: Vec<Listed>,
    /// The description read from the sensor's driver when no file names it.
    pub probed: Option<Box<Probed>>,
    /// The flips were set for an upright image (a 180-degree mounting).
    pub flipped: bool,
    /// One journal line each: a sensor described from its driver, an
    /// entity passed through, a choice between sensors, a driver's refusal.
    pub notes: Vec<String>,
}

impl Path {
    /// The sensor's description: the probed one, else its file's.
    pub fn description<'a>(&'a self, catalog: &'a Catalog) -> Option<&'a SensorDescription> {
        match &self.probed {
            Some(probed) => Some(&probed.description),
            None => catalog.sensor(&self.sensor_file),
        }
    }

    /// The sensor's modes that reach the CSI2: through the bridge file when
    /// one names the entity between them and lists the sensor, else all of
    /// them.
    pub fn modes<'a>(&'a self, catalog: &'a Catalog) -> Vec<&'a Mode> {
        let file = self.bridge.as_ref().and_then(|b| b.file.as_deref());
        match (&self.probed, file) {
            // A probed sensor has no name in a bridge file's allow list: its
            // own modes pass, and a bridge file is never held against it.
            (Some(probed), _) => probed.description.modes().iter().collect(),
            (None, file) => catalog.modes_of(&self.sensor_file, file).collect(),
        }
    }

    /// The largest mode that reaches the CSI2.
    pub fn full_mode<'a>(&'a self, catalog: &'a Catalog) -> Option<&'a Mode> {
        self.modes(catalog)
            .into_iter()
            .max_by_key(|m| u64::from(m.size().w()) * u64::from(m.size().h()))
    }

    /// What the bridge is called in a refusal.
    fn bridge_name(&self) -> String {
        match &self.bridge {
            Some(Bridge {
                file: Some(file), ..
            }) => file.clone(),
            Some(bridge) => bridge.node.name.clone(),
            None => "the receiver".into(),
        }
    }
}

/// Why an entity of the path does not fit the description.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Problem {
    #[error("no data link")]
    NoDataLink,
    #[error("more than one data link")]
    TwoDataLinks,
    #[error("the data link is disabled")]
    LinkDisabled,
    #[error("the link starts on a pad that is not a source")]
    NotSource,
    #[error("the link ends on a pad that is not a sink")]
    NotSink,
    #[error("the platform's CSI2 pattern does not name it")]
    NotCsi2,
    #[error("no data link to a capture node the platform names")]
    NoCaptureLink,
    #[error("no device node (interface link)")]
    NoInterface,
    #[error("no bridge file names this entity")]
    NoBridgeFile,
    #[error("the node does not stream video capture")]
    NotCapture,
    #[error("the mode's bus code has no capture format")]
    BusCode,
    #[error("more routes than the walk reads")]
    TooManyRoutes,
    #[error("the link is not enabled after the start")]
    NotEnabledAfter,
}

/// A format field compared on read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field {
    Code,
    Width,
    Height,
    Field,
    PixelFormat,
    BytesPerLine,
    ImageSize,
}

impl std::fmt::Display for Field {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Field::Code => "code",
            Field::Width => "width",
            Field::Height => "height",
            Field::Field => "field",
            Field::PixelFormat => "pixelformat",
            Field::BytesPerLine => "bytesperline",
            Field::ImageSize => "sizeimage",
        })
    }
}

/// Where a start-time refusal points: entity and pad.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Place {
    pub entity: String,
    pub pad: Option<u32>,
}

impl std::fmt::Display for Place {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.pad {
            Some(pad) => write!(f, "{}, pad {pad}", self.entity),
            None => write!(f, "{}", self.entity),
        }
    }
}

/// A refused graph start. Built at start only, never per frame.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GraphError {
    #[error(transparent)]
    Kernel(#[from] KernelError),
    #[error("busy: another process holds the media graph's lock")]
    Busy,
    #[error("media_version {found:#x} is below 4.19: pads have no index")]
    MediaVersion { found: u32 },
    #[error("no colour sensor in the graph (sensors seen: {seen})")]
    NoSensor { seen: String },
    #[error("{place}: {problem}")]
    Entity { place: Place, problem: Problem },
    #[error("{w}x{h} is not a mode of {sensor} that {bridge} passes")]
    Size {
        sensor: String,
        bridge: String,
        w: u32,
        h: u32,
    },
    #[error("{place}: {field} reads back {got:#x}, {want:#x} was set")]
    Format {
        place: Place,
        field: Field,
        want: u32,
        got: u32,
    },
    #[error("the graph changed during the start (topology version {before}, then {after})")]
    Changed { before: u64, after: u64 },
}

fn refuse(entity: &str, pad: Option<u32>, problem: Problem) -> GraphError {
    GraphError::Entity {
        place: Place {
            entity: entity.to_owned(),
            pad,
        },
        problem,
    }
}

impl GraphError {
    /// The refusal as one plain sentence for the person at the computer: what
    /// the stack found, the gesture that may help when there is one, and the
    /// refusal's own text ([`Display`](std::fmt::Display)) in parentheses,
    /// unchanged, for whoever reads the journal.
    pub fn sentence(&self) -> String {
        let what = match self {
            GraphError::Kernel(_) => "The kernel refused a request while the camera was being \
                 set up; close the applications that use the camera and open it again"
                .to_owned(),
            GraphError::Busy => "Another program is setting up the camera at this moment; \
                 wait a few seconds and open the camera again"
                .to_owned(),
            GraphError::MediaVersion { .. } => "The kernel is too old to describe how the \
                 camera is connected; a newer kernel is needed"
                .to_owned(),
            GraphError::NoSensor { .. } => format!(
                "No colour camera is listed by the kernel; the camera may be off in the \
                 firmware settings or its driver may not be loaded{SEND_GRAPH}"
            ),
            GraphError::Entity { place, problem } => problem_sentence(&place.entity, *problem),
            GraphError::Size { w, h, .. } => format!(
                "The camera has no picture size of {w}x{h} that its connection to the \
                 receiver lets through{SEND_GRAPH}"
            ),
            GraphError::Format { place, .. } => format!(
                "{} did not keep the picture format that was set; a firmware or driver \
                 update may be needed",
                place.entity
            ),
            GraphError::Changed { .. } => "The camera's connections changed while it was \
                 starting; open the camera again"
                .to_owned(),
        };
        format!("{what} ({self})")
    }
}

/// The gesture that helps when a part of the camera path is not known.
pub(crate) const SEND_GRAPH: &str =
    ". Sending the recorded graph of this camera (`media-ctl -p`) to the \
                          project lets the part be added";

impl ListedWhy {
    /// Why the sensor is left alone, as one plain sentence followed by the
    /// reason's own text ([`Display`](std::fmt::Display)) in parentheses.
    pub fn sentence(&self) -> String {
        let what = match self {
            ListedWhy::NoFile => {
                "A sensor with no file of its own is left alone: another one, which has a file, \
                 was chosen"
                    .to_owned()
            }
            ListedWhy::Infrared => {
                "This is an infrared camera, which this stack does not serve".to_owned()
            }
            ListedWhy::Gazed => {
                "This is the infrared camera another program uses, so it is never opened".to_owned()
            }
            ListedWhy::Mono => "This sensor offers monochrome pixels only, so it is an infrared \
                 or black-and-white camera, not the colour one"
                .to_owned(),
            ListedWhy::NoDescription => format!(
                "The sensor's driver did not answer enough to describe it, so it is left \
                 alone{SEND_GRAPH}"
            ),
            ListedWhy::NotChosen => "Another colour sensor was chosen over this one".to_owned(),
        };
        format!("{what} ({self})")
    }
}

impl Listed {
    /// The sensor and why it is left alone, as one sentence
    /// ([`ListedWhy::sentence`]).
    pub fn sentence(&self) -> String {
        format!("{}: {}", self.entity, self.why.sentence())
    }
}

/// The sentence of a refusal on one entity, without the refusal's own text.
fn problem_sentence(entity: &str, problem: Problem) -> String {
    match problem {
        Problem::NoDataLink => format!(
            "{entity} is not connected on to the receiver; the camera's driver may not be \
             loaded, or a privacy switch may have cut it off"
        ),
        Problem::TwoDataLinks => format!(
            "{entity} has two connections on and the stack cannot tell which one carries \
             the image"
        ),
        Problem::LinkDisabled => format!(
            "The connection from {entity} is switched off; a privacy switch or the \
             firmware may have turned it off"
        ),
        Problem::NotSource | Problem::NotSink => {
            format!("The connection from {entity} is wired in a way this stack does not read")
        }
        Problem::NotCsi2 => format!(
            "{entity} is not a camera receiver this stack knows, so this computer's camera \
             path is not one it can serve yet{SEND_GRAPH}"
        ),
        Problem::NoCaptureLink => {
            format!("{entity} has no video output of the platform to deliver images to")
        }
        Problem::NoInterface => format!(
            "{entity} has no device file; the driver may still be loading, so open the \
             camera again in a moment"
        ),
        Problem::NoBridgeFile => format!(
            "The part between the camera and the receiver ({entity}) is not one this stack \
             knows{SEND_GRAPH}"
        ),
        Problem::NotCapture => format!("{entity} is not a video capture device"),
        Problem::BusCode => format!(
            "{entity} sends its pixels in a form the receiver cannot capture (a monochrome \
             sensor, or a depth this stack does not take){SEND_GRAPH}"
        ),
        Problem::TooManyRoutes => format!(
            "{entity} reports more routes than this stack reads, so it does not serve this \
             camera"
        ),
        Problem::NotEnabledAfter => format!(
            "The connection through {entity} did not stay on once it was switched on; \
             another program may have switched it off"
        ),
    }
}

/// The sensor file name in a sensor entity name `<name> <bus>-<4 hex>`
/// (the I2C bus is assigned at runtime and never used as identity, F3).
pub(crate) fn sensor_file_name(entity: &str) -> Option<&str> {
    let (name, place) = entity.rsplit_once(' ')?;
    let (bus, address) = place.split_once('-')?;
    let bus_ok = !bus.is_empty() && bus.bytes().all(|b| b.is_ascii_digit());
    let address_ok = address.len() == 4
        && address
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    (bus_ok && address_ok && !name.is_empty()).then_some(name)
}

/// The driver's part of a sensor entity name: the file name it would have,
/// else the first word.
pub(crate) fn driver_name(entity: &str) -> &str {
    sensor_file_name(entity)
        .or_else(|| entity.split_whitespace().next())
        .unwrap_or(entity)
}

/// The capture format of `code` in packed lines or 16-bit containers;
/// `None` when the capture has no such format (12-bit packed, mono).
pub fn pixel_format(code: BusCode, packed: bool) -> Option<u32> {
    let order = match code.cfa() {
        Cfa::Bggr => 0,
        Cfa::Gbrg => 1,
        Cfa::Grbg => 2,
        Cfa::Rggb => 3,
        Cfa::Mono => return None,
    };
    match (code.bits(), packed) {
        (8, _) => Some(PIX_FMT_BAYER8[order]),
        (10, true) => Some(PIX_FMT_BAYER10P[order]),
        (10, false) => Some(PIX_FMT_BAYER10[order]),
        (12, false) => Some(PIX_FMT_BAYER12[order]),
        _ => None,
    }
}

/// Bytes per line at least: 8-bit samples, 10-bit packed, or 16-bit
/// containers (F7).
pub fn min_stride(width: u32, bits: u8, packed: bool) -> u32 {
    match (bits, packed) {
        (8, _) => width,
        (10, true) => width.div_ceil(4) * 5,
        _ => width * 2,
    }
}

/// One data link followed from an entity.
struct Hop<'t> {
    link: Link,
    source_pad: &'t Pad,
    sink: &'t Entity,
    sink_pad: &'t Pad,
}

struct Walk<'t> {
    topology: &'t Topology,
}

impl<'t> Walk<'t> {
    fn entity(&self, id: u32) -> Option<&'t Entity> {
        self.topology.entities.iter().find(|e| e.id == id)
    }

    fn pad(&self, id: u32) -> Option<&'t Pad> {
        self.topology.pads.iter().find(|p| p.id == id)
    }

    /// The data link leaving `from` (only from its pad `index` when given):
    /// exactly one, from a source pad to a sink pad.
    fn follow(&self, from: &Entity, index: Option<u32>) -> Result<Hop<'t>, GraphError> {
        let mut found: Option<Hop<'t>> = None;
        for link in &self.topology.links {
            if link.flags & LINK_TYPE_MASK != LINK_TYPE_DATA {
                continue;
            }
            let (Some(source_pad), Some(sink_pad)) = (self.pad(link.source), self.pad(link.sink))
            else {
                continue;
            };
            if source_pad.entity != from.id || index.is_some_and(|i| i != source_pad.index) {
                continue;
            }
            let Some(sink) = self.entity(sink_pad.entity) else {
                continue;
            };
            if found.is_some() {
                return Err(refuse(&from.name, index, Problem::TwoDataLinks));
            }
            found = Some(Hop {
                link: *link,
                source_pad,
                sink,
                sink_pad,
            });
        }
        let Some(hop) = found else {
            // Name the pad asked for, else the entity's first source pad.
            let pad = index.or_else(|| {
                self.topology
                    .pads
                    .iter()
                    .find(|p| p.entity == from.id && p.flags & PAD_SOURCE != 0)
                    .map(|p| p.index)
            });
            return Err(refuse(&from.name, pad, Problem::NoDataLink));
        };
        if hop.source_pad.flags & PAD_SOURCE == 0 {
            return Err(refuse(
                &from.name,
                Some(hop.source_pad.index),
                Problem::NotSource,
            ));
        }
        if hop.sink_pad.flags & PAD_SINK == 0 {
            return Err(refuse(
                &hop.sink.name,
                Some(hop.sink_pad.index),
                Problem::NotSink,
            ));
        }
        Ok(hop)
    }

    /// The device node of `entity`'s interface of `kind`.
    fn devnode(&self, entity: &Entity, kind: u32) -> Result<DevNode, GraphError> {
        self.topology
            .links
            .iter()
            .filter(|l| l.flags & LINK_TYPE_MASK == LINK_TYPE_INTERFACE && l.sink == entity.id)
            .find_map(|l| {
                self.topology
                    .interfaces
                    .iter()
                    .find(|i| i.id == l.source && i.kind == kind)
            })
            .map(|i| i.devnode)
            .ok_or_else(|| refuse(&entity.name, None, Problem::NoInterface))
    }

    fn node(&self, entity: &Entity, kind: u32) -> Result<Node, GraphError> {
        Ok(Node {
            entity: entity.id,
            name: entity.name.clone(),
            dev: self.devnode(entity, kind)?,
        })
    }
}

fn enabled(hop: &Hop<'_>, from: &str) -> Result<(), GraphError> {
    if hop.link.flags & LINK_ENABLED == 0 {
        return Err(refuse(
            from,
            Some(hop.source_pad.index),
            Problem::LinkDisabled,
        ));
    }
    Ok(())
}

/// What the walk makes of one sensor entity before opening anything.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Class<'c> {
    /// A colour sensor whose file is `name`.
    File(&'c str),
    /// Left alone, never opened.
    Listed(ListedWhy),
    /// No file: described from its driver if it is chosen.
    Unknown,
}

/// By the entity's name and the catalog only: nothing is opened here, so a
/// sensor this lists (gazed's, or one whose file says infrared) is never
/// opened by the walk, even when a colour file names it too.
fn classify<'c>(entity: &Entity, catalog: &'c Catalog) -> Class<'c> {
    let file = sensor_file_name(&entity.name).and_then(|n| catalog.sensor(n));
    match file.map(|d| (d.kind(), d.name().as_str())) {
        Some((SensorKind::Infrared, _)) => Class::Listed(ListedWhy::Infrared),
        _ if driver_name(&entity.name) == GAZED_SENSOR => Class::Listed(ListedWhy::Gazed),
        Some((SensorKind::Color, name)) => Class::File(name),
        None => Class::Unknown,
    }
}

fn sensors(topology: &Topology) -> impl Iterator<Item = &Entity> {
    topology
        .entities
        .iter()
        .filter(|e| e.function == FUNCTION_CAM_SENSOR)
}

/// Whether a start may describe a sensor from its driver: one sensor has
/// no file (it may be read, then chosen over a file that does not say
/// front; the walk then holds the lock).
pub fn needs_survey(topology: &Topology, catalog: &Catalog) -> bool {
    sensors(topology).any(|e| classify(e, catalog) == Class::Unknown)
}

fn range(info: &ControlInfo) -> Range {
    Range {
        min: info.minimum,
        max: info.maximum,
        step: i64::try_from(info.step).unwrap_or(1).max(1),
        default: info.default_value,
    }
}

/// A sensor without a file, opened, with its first read: the bus codes and
/// the mounting.
struct Candidate<'t, K: Kernel> {
    entity: &'t Entity,
    pad: u32,
    subdev: K::Subdev,
    codes: Vec<BusCode>,
    front: bool,
    rotated: bool,
}

/// The bus codes of `subdev`'s `pad` the sensor crate knows, in the
/// driver's order; a refusal ends the list.
fn read_codes<K: Kernel>(kernel: &mut K, subdev: &K::Subdev, pad: u32) -> Vec<BusCode> {
    let mut codes = Vec::new();
    for index in 0..MAX_CODES {
        match kernel.subdev_enum_code(subdev, pad, index) {
            Ok(Some(code)) => codes.extend(BusCode::from_mbus(code)),
            Ok(None) | Err(_) => break,
        }
    }
    codes
}

/// Opens a sensor without a file and reads its codes and mounting; `Err`
/// is why it is left alone (the note says more).
fn first_read<'t, K: Kernel>(
    kernel: &mut K,
    walk: &Walk<'t>,
    entity: &'t Entity,
    notes: &mut Vec<String>,
) -> Result<Candidate<'t, K>, ListedWhy> {
    let place = |what: String| format!("{}: {what}", entity.name);
    let hop = walk.follow(entity, None).map_err(|e| {
        notes.push(place(format!("not described: {e}")));
        ListedWhy::NoDescription
    })?;
    let pad = hop.source_pad.index;
    let node = walk.node(entity, INTERFACE_V4L_SUBDEV).map_err(|e| {
        notes.push(place(format!("not described: {e}")));
        ListedWhy::NoDescription
    })?;
    let subdev = kernel.open_subdev(node.dev).map_err(|e| {
        notes.push(place(format!("not described: opening it: {e}")));
        ListedWhy::NoDescription
    })?;
    let codes = read_codes(kernel, &subdev, pad);
    if codes.is_empty() {
        notes.push(place(
            "not described: its driver lists no known bus code".into(),
        ));
        return Err(ListedWhy::NoDescription);
    }
    if codes.iter().all(|c| c.cfa() == Cfa::Mono) {
        notes.push(place(
            "monochrome codes only: an infrared or mono sensor, never the colour camera".into(),
        ));
        return Err(ListedWhy::Mono);
    }
    let value = |kernel: &mut K, id| {
        kernel
            .query_control(&subdev, id)
            .ok()
            .map(|i| i.default_value)
    };
    let front = value(kernel, CID_CAMERA_ORIENTATION) == Some(ORIENTATION_FRONT);
    let rotated = value(kernel, CID_CAMERA_SENSOR_ROTATION) == Some(180);
    Ok(Candidate {
        entity,
        pad,
        subdev,
        codes,
        front,
        rotated,
    })
}

/// The sizes of `code`, the largest of each entry.
fn read_sizes<K: Kernel>(
    kernel: &mut K,
    subdev: &K::Subdev,
    pad: u32,
    code: BusCode,
) -> Vec<(u32, u32)> {
    let mut sizes = Vec::new();
    for index in 0..MAX_SIZES {
        match kernel.subdev_enum_size(subdev, pad, code.mbus(), index) {
            Ok(Some(size)) if !sizes.contains(&size) => sizes.push(size),
            Ok(Some(_)) => {}
            Ok(None) | Err(_) => break,
        }
    }
    sizes
}

/// Describes a chosen candidate from its driver: the flips for an upright
/// image, the codes read again after them, then per size (set on the
/// sensor's pad) the timing controls and the selection, and the gains.
fn describe<K: Kernel>(
    kernel: &mut K,
    candidate: &Candidate<'_, K>,
    trace: &mut Trace,
    notes: &mut Vec<String>,
) -> Result<(Probed, bool), String> {
    let (subdev, pad, entity) = (&candidate.subdev, candidate.pad, candidate.entity);
    let mut flipped = false;
    let mut codes = candidate.codes.clone();
    if candidate.rotated {
        let mut flips = [ExtControl::new(CID_HFLIP, 1), ExtControl::new(CID_VFLIP, 1)];
        let result = kernel.set_controls(subdev, &mut flips);
        trace.record(Op::SetControls, entity.id, 2, &result);
        match result {
            Ok(()) => {
                flipped = true;
                // The Bayer order may move with the flips.
                codes = read_codes(kernel, subdev, pad);
            }
            Err(e) => notes.push(format!(
                "{}: mounted at 180 degrees, the flips were refused ({e}): the image stays upside down",
                entity.name
            )),
        }
    }
    // One depth: 10 bits first, then 12, then 8 (the capture's formats).
    let depth = [10, 12, 8]
        .into_iter()
        .find(|&d| codes.iter().any(|c| c.cfa() != Cfa::Mono && c.bits() == d))
        .ok_or_else(|| format!("{}: no Bayer code after the flips", entity.name))?;
    let mut sizes: Vec<(BusCode, u32, u32)> = Vec::new();
    for &code in codes
        .iter()
        .filter(|c| c.cfa() != Cfa::Mono && c.bits() == depth)
    {
        for (w, h) in read_sizes(kernel, subdev, pad, code) {
            if !sizes.iter().any(|&(_, sw, sh)| (sw, sh) == (w, h)) {
                sizes.push((code, w, h));
            }
        }
    }
    sizes.sort_by_key(|&(_, w, h)| std::cmp::Reverse(u64::from(w) * u64::from(h)));
    sizes.truncate(probe::MAX_MODES);
    if sizes.is_empty() {
        return Err(format!("{}: its driver lists no frame size", entity.name));
    }
    let mut modes = Vec::new();
    for (code, w, h) in sizes {
        let want = MbusFormat {
            width: w,
            height: h,
            code: code.mbus(),
            field: FIELD_NONE,
        };
        let result = kernel.subdev_format(subdev, pad, Some(want));
        trace.record(Op::SetFormat, entity.id, pad, &result);
        let set = match result {
            Ok(set) => set,
            Err(e) => {
                notes.push(format!("{}: {w}x{h} refused ({e}); left out", entity.name));
                continue;
            }
        };
        if (set.width, set.height) != (w, h) {
            notes.push(format!(
                "{}: {w}x{h} set as {}x{}; left out",
                entity.name, set.width, set.height
            ));
            continue;
        }
        let code = BusCode::from_mbus(set.code).unwrap_or(code);
        let mut control = |id| kernel.query_control(subdev, id).ok();
        let pixel_rate = control(CID_PIXEL_RATE).map(|i| i.default_value);
        let hblank = control(CID_HBLANK).as_ref().map(range);
        let vblank = control(CID_VBLANK).as_ref().map(range);
        let exposure = control(CID_EXPOSURE).as_ref().map(range);
        let active = [SEL_TGT_CROP_DEFAULT, SEL_TGT_NATIVE_SIZE]
            .into_iter()
            .find_map(|target| kernel.subdev_selection(subdev, pad, target).ok())
            .map(|r| (r.left, r.top, r.width, r.height));
        modes.push(DriverMode {
            code,
            width: w,
            height: h,
            active,
            pixel_rate,
            hblank,
            vblank,
            exposure,
        });
    }
    let analogue = kernel
        .query_control(subdev, CID_ANALOGUE_GAIN)
        .ok()
        .as_ref()
        .map(range);
    let digital = kernel
        .query_control(subdev, CID_DIGITAL_GAIN)
        .ok()
        .as_ref()
        .map(range);
    let facts = DriverFacts {
        name: driver_name(&entity.name).to_owned(),
        modes,
        analogue,
        digital,
        flipped,
    };
    probe::describe(&facts).map(|probed| (probed, flipped))
}

/// The sensor the start streams from, and how it was found.
struct Chosen<'t> {
    entity: &'t Entity,
    file: String,
    probed: Option<Box<Probed>>,
    flipped: bool,
}

/// Whether `entity`'s driver says front; opens it to read the control (a
/// sensor that does not open or answer is not front).
fn says_front<K: Kernel>(kernel: &mut K, walk: &Walk<'_>, entity: &Entity) -> bool {
    let Ok(node) = walk.node(entity, INTERFACE_V4L_SUBDEV) else {
        return false;
    };
    let Ok(subdev) = kernel.open_subdev(node.dev) else {
        return false;
    };
    kernel
        .query_control(&subdev, CID_CAMERA_ORIENTATION)
        .is_ok_and(|i| i.default_value == ORIENTATION_FRONT)
}

/// Describes `candidate` from its driver with its notes; `None` when its
/// answers make no description (it is then listed, with the reason).
fn described<'t, K: Kernel>(
    kernel: &mut K,
    candidate: &Candidate<'t, K>,
    trace: &mut Trace,
    listed: &mut Vec<Listed>,
    notes: &mut Vec<String>,
) -> Option<Chosen<'t>> {
    let name = &candidate.entity.name;
    match describe(kernel, candidate, trace, notes) {
        Ok((probed, flipped)) => {
            notes.push(format!(
                "{name}: no sensor file names it; described from its driver as {} ({}), assumed: {}",
                probed.description.name(),
                if candidate.front {
                    "orientation front"
                } else {
                    "orientation not front or unknown"
                },
                probed.assumptions.join("; ")
            ));
            for skipped in &probed.skipped {
                notes.push(format!("{name}: left out: {skipped}"));
            }
            Some(Chosen {
                entity: candidate.entity,
                file: probed.description.name().as_str().to_owned(),
                probed: Some(Box::new(probed)),
                flipped,
            })
        }
        Err(why) => {
            notes.push(format!("{name}: not described: {why}"));
            listed.push(Listed {
                entity: name.clone(),
                why: ListedWhy::NoDescription,
            });
            None
        }
    }
}

/// The one note naming the pick when there were several colour sensors to
/// choose from; `tied`: others shared its rank, the entity id decided.
fn note_pick(notes: &mut Vec<String>, entity: &Entity, among: usize, tied: bool, why: &str) {
    if among > 1 {
        let why = if tied { "the lowest entity id" } else { why };
        notes.push(format!(
            "{}: chosen among {among} colour sensors ({why})",
            entity.name
        ));
    }
}

/// Picks the colour sensor, never refusing while one can stream, in this
/// order: a file whose driver says front, a front one without a file
/// (described from its driver; the caller holds the graph lock), one with
/// a file, then the lowest entity id. Each other sensor is listed with its
/// reason and one note names the pick. The hm1092 and every sensor whose
/// file says infrared are listed by [`classify`] before anything is
/// opened; a mono sensor is read, never taken.
fn pick<'t, K: Kernel>(
    kernel: &mut K,
    walk: &Walk<'t>,
    catalog: &Catalog,
    trace: &mut Trace,
    listed: &mut Vec<Listed>,
    notes: &mut Vec<String>,
) -> Result<Chosen<'t>, GraphError> {
    let mut files: Vec<(&'t Entity, &str)> = Vec::new();
    let mut unknown: Vec<&'t Entity> = Vec::new();
    for entity in sensors(walk.topology) {
        match classify(entity, catalog) {
            Class::File(name) => files.push((entity, name)),
            Class::Listed(why) => listed.push(Listed {
                entity: entity.name.clone(),
                why,
            }),
            Class::Unknown => unknown.push(entity),
        }
    }
    files.sort_by_key(|(e, _)| e.id);
    unknown.sort_by_key(|e| e.id);
    let not_chosen = |listed: &mut Vec<Listed>, entity: &Entity| {
        listed.push(Listed {
            entity: entity.name.clone(),
            why: ListedWhy::NotChosen,
        });
    };
    let with_file = |entity, file: &str| Chosen {
        entity,
        file: file.to_owned(),
        probed: None,
        flipped: false,
    };
    // One file and no other sensor to weigh: nothing is opened.
    if let ([(entity, file)], []) = (&files[..], &unknown[..]) {
        return Ok(with_file(entity, file));
    }
    // A file whose driver says front wins; the files are opened in entity
    // order to read their orientation, the others never.
    let mut front_file = None;
    for &(entity, file) in &files {
        if says_front(kernel, walk, entity) {
            front_file = Some((entity, file));
            break;
        }
    }
    if let Some((entity, file)) = front_file {
        for &(other, _) in files.iter().filter(|(e, _)| e.id != entity.id) {
            not_chosen(listed, other);
        }
        listed.extend(unknown.iter().map(|e| Listed {
            entity: e.name.clone(),
            why: ListedWhy::NoFile,
        }));
        // The files after it are not read, so no tie is known.
        let (among, why) = (
            files.len() + unknown.len(),
            "a file and its driver says front",
        );
        note_pick(notes, entity, among, false, why);
        return Ok(with_file(entity, file));
    }
    // Else the sensors without a file are read (mono ones are left out):
    // a front one, then a file, then the lowest entity id.
    let mut candidates = Vec::new();
    for entity in unknown {
        match first_read(kernel, walk, entity, notes) {
            Ok(candidate) => candidates.push(candidate),
            Err(why) => listed.push(Listed {
                entity: entity.name.clone(),
                why,
            }),
        }
    }
    let among = files.len() + candidates.len();
    let fronts = candidates.iter().filter(|c| c.front).count();
    let mut failed = vec![false; candidates.len()];
    let mut chosen = None;
    for (i, candidate) in candidates.iter().enumerate().filter(|(_, c)| c.front) {
        match described(kernel, candidate, trace, listed, notes) {
            Some(c) => {
                chosen = Some((c, fronts > 1, "its driver says front"));
                break;
            }
            None => failed[i] = true,
        }
    }
    if chosen.is_none() {
        if let Some(&(entity, file)) = files.first() {
            chosen = Some((with_file(entity, file), files.len() > 1, "it has a file"));
        }
    }
    if chosen.is_none() {
        for (i, candidate) in candidates.iter().enumerate().filter(|(_, c)| !c.front) {
            match described(kernel, candidate, trace, listed, notes) {
                Some(c) => {
                    chosen = Some((c, true, "the lowest entity id"));
                    break;
                }
                None => failed[i] = true,
            }
        }
    }
    if let Some((c, tied, why)) = &chosen {
        for &(other, _) in files.iter().filter(|(e, _)| e.id != c.entity.id) {
            not_chosen(listed, other);
        }
        for (candidate, _) in candidates
            .iter()
            .zip(&failed)
            .filter(|&(k, &failed)| !failed && k.entity.id != c.entity.id)
        {
            not_chosen(listed, candidate.entity);
        }
        note_pick(notes, c.entity, among, *tied, why);
    }
    // No image is possible: the refusal says why of each sensor.
    chosen.map(|(c, _, _)| c).ok_or_else(|| {
        let mut seen: Vec<String> = listed
            .iter()
            .map(|l| format!("{} ({})", l.entity, l.why))
            .collect();
        seen.extend(notes.iter().cloned());
        GraphError::NoSensor {
            seen: seen.join("; "),
        }
    })
}

/// Finds the colour path by names in one topology walk and checks it against
/// the sensor, bridge and platform files. A sensor without a file is
/// described from its driver, which opens it and sets its format: the
/// caller holds the graph lock then ([`needs_survey`]). A sensor with a
/// file opens nothing here when it is the only sensor to weigh; else the
/// files' orientation is read.
pub fn find<K: Kernel>(
    kernel: &mut K,
    topology: &Topology,
    info: &MediaInfo,
    catalog: &Catalog,
    platform: &PlatformDescription,
    trace: &mut Trace,
) -> Result<Path, GraphError> {
    if info.media_version < MEDIA_VERSION_V2_INDEX {
        return Err(GraphError::MediaVersion {
            found: info.media_version,
        });
    }
    let walk = Walk { topology };
    let mut listed = Vec::new();
    let mut notes = Vec::new();
    let chosen = pick(kernel, &walk, catalog, trace, &mut listed, &mut notes)?;
    let sensor = chosen.entity;

    // The sensor's link: to a CSI2 the platform names, else to one entity
    // between them (a bridge file's, or passed through).
    let first = walk.follow(sensor, None)?;
    enabled(&first, &sensor.name)?;
    let (sensor_source, first_link) = (first.source_pad.index, first.link.id);
    let csi2_number = |entity: &Entity| platform.csi2().number(&entity.name);
    let (bridge, to_csi2) = if csi2_number(first.sink).is_some() {
        (None, first)
    } else {
        let entity = first.sink;
        let file = match catalog.bridge_for_entity(&entity.name) {
            Some(file) => {
                let allows = chosen.probed.is_none()
                    && catalog
                        .modes_through(&chosen.file, file.name().as_str())
                        .next()
                        .is_some();
                if allows {
                    Some(file.name().as_str().to_owned())
                } else {
                    // A bridge file that does not list the sensor holds
                    // nothing against it: the receiver and the sensor's
                    // own answers decide, as for an entity no file names.
                    notes.push(format!(
                        "{}: the bridge file {} does not list {}; passed with the sensor's own modes",
                        entity.name,
                        file.name().as_str(),
                        sensor.name
                    ));
                    None
                }
            }
            None => {
                notes.push(format!(
                    "{}: no bridge file names it; passed through with the sensor's own modes",
                    entity.name
                ));
                None
            }
        };
        let next = walk.follow(entity, None)?;
        enabled(&next, &entity.name)?;
        if csi2_number(next.sink).is_none() {
            return Err(refuse(
                &next.sink.name,
                Some(next.sink_pad.index),
                Problem::NotCsi2,
            ));
        }
        let bridge = Bridge {
            node: walk.node(entity, INTERFACE_V4L_SUBDEV)?,
            file,
            sink: first.sink_pad.index,
            source: next.source_pad.index,
        };
        (Some(bridge), next)
    };
    let csi2 = to_csi2.sink;

    // The capture node: by the platform's rule (M2).
    let rule = platform.capture();
    let to_capture = walk
        .follow(csi2, Some(rule.csi2_source_pad()))
        .map_err(|e| match e {
            GraphError::Entity {
                problem: Problem::NoDataLink,
                ..
            } => refuse(
                &csi2.name,
                Some(rule.csi2_source_pad()),
                Problem::NoCaptureLink,
            ),
            other => other,
        })?;
    if rule.pattern().number(&to_capture.sink.name).is_none() {
        return Err(refuse(
            &csi2.name,
            Some(rule.csi2_source_pad()),
            Problem::NoCaptureLink,
        ));
    }

    let mut links = Vec::with_capacity(3);
    links.extend(bridge.is_some().then_some(first_link));
    links.push(to_csi2.link.id);
    links.push(to_capture.link.id);
    Ok(Path {
        sensor: walk.node(sensor, INTERFACE_V4L_SUBDEV)?,
        sensor_file: chosen.file,
        sensor_source,
        bridge,
        csi2: walk.node(csi2, INTERFACE_V4L_SUBDEV)?,
        csi2_sink: to_csi2.sink_pad.index,
        csi2_source: to_capture.source_pad.index,
        capture: walk.node(to_capture.sink, INTERFACE_V4L_VIDEO)?,
        capture_sink: to_capture.sink_pad.index,
        links,
        topology_version: topology.version,
        listed,
        probed: chosen.probed,
        flipped: chosen.flipped,
        notes,
    })
}

/// The bus format of `size`, refused (before any kernel call) unless it is a
/// mode of the sensor that reaches the CSI2 (F4, F8).
pub fn choose(path: &Path, catalog: &Catalog, size: Size) -> Result<MbusFormat, GraphError> {
    let mode = path
        .modes(catalog)
        .into_iter()
        .find(|m| m.size() == size)
        .ok_or_else(|| GraphError::Size {
            sensor: path.sensor_file.clone(),
            bridge: path.bridge_name(),
            w: size.w(),
            h: size.h(),
        })?;
    // A monochrome code is never the colour camera's.
    if mode.cfa() == Cfa::Mono {
        return Err(refuse(&path.sensor.name, None, Problem::BusCode));
    }
    Ok(MbusFormat {
        width: size.w(),
        height: size.h(),
        code: mode.bus_code().mbus(),
        field: FIELD_NONE,
    })
}

/// The open nodes of a configured path. Dropping it closes them.
#[derive(Debug)]
pub struct Opened<K: Kernel> {
    pub sensor: K::Subdev,
    /// The entity between the sensor and the CSI2, when there is one.
    pub bridge: Option<K::Subdev>,
    pub csi2: K::Subdev,
    pub video: K::Video,
    pub caps: VideoCaps,
    /// The capture format as read back: the stride and image size are the
    /// driver's, never assumed (F7).
    pub format: PixFormat,
    /// Whether the CSI2 is streams-capable (M5).
    pub streams: bool,
}

fn compare(place: impl Fn() -> Place, fields: &[(Field, u32, u32)]) -> Result<(), GraphError> {
    for &(field, want, got) in fields {
        if want != got {
            return Err(GraphError::Format {
                place: place(),
                field,
                want,
                got,
            });
        }
    }
    Ok(())
}

fn compare_bus(node: &Node, pad: u32, want: MbusFormat, got: MbusFormat) -> Result<(), GraphError> {
    compare(
        || Place {
            entity: node.name.clone(),
            pad: Some(pad),
        },
        &[
            (Field::Code, want.code, got.code),
            (Field::Width, want.width, got.width),
            (Field::Height, want.height, got.height),
            (Field::Field, want.field, got.field),
        ],
    )
}

/// Adds our route (CSI2 sink, stream 0 to our source pad, stream 0) on a
/// streams-capable CSI2 when it is absent; any route using either end is
/// replaced, the others are kept.
fn route<K: Kernel>(
    kernel: &mut K,
    csi2: &K::Subdev,
    path: &Path,
    trace: &mut Trace,
) -> Result<(), GraphError> {
    let result = kernel.set_client_streams(csi2);
    trace.record(Op::ClientCap, path.csi2.entity, 0, &result);
    result?;
    let mut routes = [Route::default(); MAX_ROUTES];
    let count = kernel.subdev_routing(csi2, &mut routes)? as usize;
    if count > MAX_ROUTES {
        return Err(refuse(&path.csi2.name, None, Problem::TooManyRoutes));
    }
    let ours = Route::new(path.csi2_sink, 0, path.csi2_source, 0, ROUTE_ACTIVE);
    let same = |r: &Route| {
        r.sink_pad == ours.sink_pad
            && r.sink_stream == 0
            && r.source_pad == ours.source_pad
            && r.source_stream == 0
            && r.flags & ROUTE_ACTIVE != 0
    };
    if routes[..count].iter().any(same) {
        return Ok(());
    }
    let mut kept = 0;
    for i in 0..count {
        let r = routes[i];
        let clashes = (r.sink_pad == ours.sink_pad && r.sink_stream == 0)
            || (r.source_pad == ours.source_pad && r.source_stream == 0);
        if !clashes {
            routes[kept] = r;
            kept += 1;
        }
    }
    if kept == MAX_ROUTES {
        return Err(refuse(&path.csi2.name, None, Problem::TooManyRoutes));
    }
    routes[kept] = ours;
    let result = kernel.set_subdev_routing(csi2, &mut routes[..=kept]);
    // `kept + 1` is at most MAX_ROUTES (16): the cast is exact.
    trace.record(Op::SetRouting, path.csi2.entity, (kept + 1) as u32, &result);
    result?;
    Ok(())
}

/// Configures the resolved path under the graph lock: routing (only on a
/// streams-capable CSI2, and first, because a routing change resets the
/// routed formats), the pad formats sensor to CSI2 sink, the one link, the
/// capture format, then reads everything back. The lock is released when
/// this returns.
pub fn configure<K: Kernel>(
    kernel: &mut K,
    media: &K::Media,
    path: &Path,
    want: MbusFormat,
    packed: bool,
    topology: &mut Topology,
    trace: &mut Trace,
) -> Result<Opened<K>, GraphError> {
    let lock = match kernel.lock_graph(media)? {
        Locked::Taken(lock) => lock,
        Locked::Busy => return Err(GraphError::Busy),
    };
    let opened = configure_locked(kernel, media, path, want, packed, topology, trace);
    drop(lock);
    opened
}

/// [`configure`] for a caller that already holds the graph lock (the
/// daemon holds it for a whole session: a second lock on the same file
/// would be busy).
pub fn configure_locked<K: Kernel>(
    kernel: &mut K,
    media: &K::Media,
    path: &Path,
    want: MbusFormat,
    packed: bool,
    topology: &mut Topology,
    trace: &mut Trace,
) -> Result<Opened<K>, GraphError> {
    let sensor = kernel.open_subdev(path.sensor.dev)?;
    let bridge = match &path.bridge {
        Some(b) => Some(kernel.open_subdev(b.node.dev)?),
        None => None,
    };
    let csi2 = kernel.open_subdev(path.csi2.dev)?;
    let (video, caps) = kernel.open_video(path.capture.dev)?;
    let streaming = caps.device_caps & CAP_STREAMING != 0;
    let capture = caps.device_caps & (CAP_VIDEO_CAPTURE | CAP_VIDEO_CAPTURE_MPLANE) != 0;
    if !streaming || !capture {
        return Err(refuse(&path.capture.name, None, Problem::NotCapture));
    }
    let code = BusCode::from_mbus(want.code)
        .ok_or_else(|| refuse(&path.sensor.name, None, Problem::BusCode))?;
    // The refusal names the sensor, as its sentence does: the sensor is what
    // sends a depth the capture has no format for.
    let pixelformat = pixel_format(code, packed)
        .ok_or_else(|| refuse(&path.sensor.name, None, Problem::BusCode))?;

    let streams = kernel.subdev_caps(&csi2)?.capabilities & SUBDEV_CAP_STREAMS != 0;
    if streams {
        route(kernel, &csi2, path, trace)?;
    }

    let mut pads = Vec::with_capacity(4);
    pads.push((&sensor, &path.sensor, path.sensor_source));
    if let (Some(subdev), Some(b)) = (&bridge, &path.bridge) {
        pads.push((subdev, &b.node, b.sink));
        pads.push((subdev, &b.node, b.source));
    }
    pads.push((&csi2, &path.csi2, path.csi2_sink));
    for &(subdev, node, pad) in &pads {
        let result = kernel.subdev_format(subdev, pad, Some(want));
        trace.record(Op::SetFormat, node.entity, pad, &result);
        compare_bus(node, pad, want, result?)?;
    }

    let result = kernel.setup_link(
        media,
        PadRef {
            entity: path.csi2.entity,
            index: path.csi2_source,
        },
        PadRef {
            entity: path.capture.entity,
            index: path.capture_sink,
        },
        LINK_ENABLED,
    );
    trace.record(Op::SetupLink, path.csi2.entity, path.csi2_source, &result);
    result?;

    let result = kernel.set_video_format(
        &video,
        &PixFormat {
            width: want.width,
            height: want.height,
            pixelformat,
            field: FIELD_NONE,
            bytesperline: 0,
            sizeimage: 0,
        },
    );
    trace.record(Op::VideoFormat, path.capture.entity, 0, &result);
    let format = result?;
    let capture_place = || Place {
        entity: path.capture.name.clone(),
        pad: None,
    };
    compare(
        capture_place,
        &[
            (Field::Width, want.width, format.width),
            (Field::Height, want.height, format.height),
            (Field::PixelFormat, pixelformat, format.pixelformat),
            (Field::Field, FIELD_NONE, format.field),
        ],
    )?;
    let stride = min_stride(want.width, code.bits(), packed);
    if format.bytesperline < stride {
        return Err(GraphError::Format {
            place: capture_place(),
            field: Field::BytesPerLine,
            want: stride,
            got: format.bytesperline,
        });
    }
    let image = u64::from(format.bytesperline) * u64::from(want.height);
    if u64::from(format.sizeimage) < image {
        return Err(GraphError::Format {
            place: capture_place(),
            field: Field::ImageSize,
            want: u32::try_from(image).unwrap_or(u32::MAX),
            got: format.sizeimage,
        });
    }

    // Read back: the formats, then the links and the topology version.
    for &(subdev, node, pad) in &pads {
        let got = kernel.subdev_format(subdev, pad, None)?;
        compare_bus(node, pad, want, got)?;
    }
    kernel.topology(media, topology)?;
    if topology.version != path.topology_version {
        return Err(GraphError::Changed {
            before: path.topology_version,
            after: topology.version,
        });
    }
    let mut nodes = vec![&path.sensor];
    nodes.extend(path.bridge.as_ref().map(|b| &b.node));
    nodes.push(&path.csi2);
    for (&id, node) in path.links.iter().zip(nodes) {
        let on = topology
            .links
            .iter()
            .any(|l| l.id == id && l.flags & LINK_ENABLED != 0);
        if !on {
            return Err(refuse(&node.name, None, Problem::NotEnabledAfter));
        }
    }
    Ok(Opened {
        sensor,
        bridge,
        csi2,
        video,
        caps,
        format,
        streams,
    })
}

/// What a graph start asks for.
#[derive(Debug, Clone, Copy)]
pub struct Want<'a> {
    pub catalog: &'a Catalog,
    pub platform: &'a PlatformDescription,
    pub size: Size,
    /// 10-bit packed lines (SGRBG10P) instead of 16-bit containers.
    pub packed: bool,
}

/// `size`, or the full mode's when the path's sensor was described from
/// its driver and `size` is not one of its modes (the caller asks for the
/// file sensor's full size before it knows the sensor).
fn size_for(path: &Path, catalog: &Catalog, size: Size) -> Size {
    if path.probed.is_none() || path.modes(catalog).iter().any(|m| m.size() == size) {
        return size;
    }
    path.full_mode(catalog).map_or(size, Mode::size)
}

/// One graph start: walk, find the sensor, choose the mode, configure. A
/// start that describes a sensor from its driver holds the graph lock from
/// the walk on.
pub fn start<K: Kernel>(
    kernel: &mut K,
    media: &K::Media,
    want: Want<'_>,
    topology: &mut Topology,
    trace: &mut Trace,
) -> Result<(Path, Opened<K>), GraphError> {
    let info = kernel.media_info(media)?;
    kernel.topology(media, topology)?;
    if !needs_survey(topology, want.catalog) {
        let path = find(kernel, topology, &info, want.catalog, want.platform, trace)?;
        let format = choose(&path, want.catalog, want.size)?;
        let opened = configure(kernel, media, &path, format, want.packed, topology, trace)?;
        return Ok((path, opened));
    }
    let lock = match kernel.lock_graph(media)? {
        Locked::Taken(lock) => lock,
        Locked::Busy => return Err(GraphError::Busy),
    };
    let found = find(kernel, topology, &info, want.catalog, want.platform, trace);
    let started = found.and_then(|path| {
        let size = size_for(&path, want.catalog, want.size);
        let format = choose(&path, want.catalog, size)?;
        let opened = configure_locked(kernel, media, &path, format, want.packed, topology, trace)?;
        Ok((path, opened))
    });
    drop(lock);
    started
}

/// [`start`] for a caller that already holds the graph lock. A sensor
/// described from its driver streams its full mode when `want.size` is
/// not one of its modes.
pub fn start_locked<K: Kernel>(
    kernel: &mut K,
    media: &K::Media,
    want: Want<'_>,
    topology: &mut Topology,
    trace: &mut Trace,
) -> Result<(Path, Opened<K>), GraphError> {
    let info = kernel.media_info(media)?;
    kernel.topology(media, topology)?;
    let path = find(kernel, topology, &info, want.catalog, want.platform, trace)?;
    let size = size_for(&path, want.catalog, want.size);
    let format = choose(&path, want.catalog, size)?;
    let opened = configure_locked(kernel, media, &path, format, want.packed, topology, trace)?;
    Ok((path, opened))
}

/// The path a start would take, for a caller that only looks (the daemon's
/// camera list): walk and find, under the graph lock when a sensor is to be
/// described from its driver. Nothing is configured.
pub fn survey<K: Kernel>(
    kernel: &mut K,
    media: &K::Media,
    (catalog, platform): (&Catalog, &PlatformDescription),
    topology: &mut Topology,
    trace: &mut Trace,
) -> Result<Path, GraphError> {
    let info = kernel.media_info(media)?;
    kernel.topology(media, topology)?;
    if !needs_survey(topology, catalog) {
        return find(kernel, topology, &info, catalog, platform, trace);
    }
    let lock = match kernel.lock_graph(media)? {
        Locked::Taken(lock) => lock,
        Locked::Busy => return Err(GraphError::Busy),
    };
    let found = find(kernel, topology, &info, catalog, platform, trace);
    drop(lock);
    found
}

/// The catalog with the path's probed description added, when it has one.
pub fn with_probed<'a>(catalog: &'a Catalog, path: &Path) -> Cow<'a, Catalog> {
    let Some(probed) = &path.probed else {
        return Cow::Borrowed(catalog);
    };
    let mut owned = catalog.clone();
    let file = format!("{}.yaml", probed.description.name());
    match owned.load_sensor(std::path::Path::new(&file), probed.text.as_bytes()) {
        Ok(_) => Cow::Owned(owned),
        Err(_) => Cow::Borrowed(catalog),
    }
}

#[cfg(test)]
mod tests {
    use super::{driver_name, min_stride, pixel_format, sensor_file_name};
    use hyprnux_camera_stack_sensor::description::BusCode;
    use hyprnux_camera_stack_uapi::video::{PIX_FMT_SGRBG10, PIX_FMT_SGRBG10P};

    #[test]
    fn sensor_names_carry_bus_and_address() {
        assert_eq!(sensor_file_name("ov08x40 22-0036"), Some("ov08x40"));
        assert_eq!(sensor_file_name("ov08x40 7-0036"), Some("ov08x40"));
        assert_eq!(sensor_file_name("ov08x40 7-00366"), None);
        assert_eq!(sensor_file_name("ov08x40 x-0036"), None);
        assert_eq!(sensor_file_name("ov08x40 7-00A6"), None);
        assert_eq!(sensor_file_name("ov08x40"), None);
        assert_eq!(driver_name("ov02e10 3-0010"), "ov02e10");
        assert_eq!(driver_name("hm1092"), "hm1092");
    }

    #[test]
    fn capture_formats_follow_the_code() {
        assert_eq!(pixel_format(BusCode::Sgrbg10, true), Some(PIX_FMT_SGRBG10P));
        assert_eq!(pixel_format(BusCode::Sgrbg10, false), Some(PIX_FMT_SGRBG10));
        assert_eq!(pixel_format(BusCode::Srggb12, true), None);
        assert_eq!(pixel_format(BusCode::Y10, false), None);
        assert_eq!(min_stride(1928, 10, true), 2410);
        assert_eq!(min_stride(1928, 10, false), 3856);
        assert_eq!(min_stride(1928, 8, true), 1928);
    }
}
