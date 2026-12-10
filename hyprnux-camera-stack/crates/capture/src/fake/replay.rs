//! Replay of a recorded camera graph: the text `media-ctl -p` prints for a
//! computer (one print per `/dev/media*`, put end to end, `#` lines ignored)
//! goes through the same graph walk and start the daemon makes, on the fake
//! kernel, and comes back as one line: `served <sensor> <size> <entities>`
//! or `refused: <sentence>` ([`Verdict`]).
//!
//! The device whose driver is `intel-ipu6` is the one read; a recording with
//! none is refused with the drivers it holds. A sensor no file names is
//! described from what the recording really holds, the format and size on
//! its pad (`fmt:`) and its crop, everything else its driver would answer
//! being absent; the verdict says what was assumed. A recording that says
//! nothing of such a sensor is refused, and the refusal says so.
//!
//! The kernel here is the fake, so a verdict says what the stack makes of
//! the graph, not that the hardware streams.

use std::fmt;

use hyprnux_camera_stack_sensor::description::{BusCode, BUS_CODES};
use hyprnux_camera_stack_sensor::platform::PlatformDescription;
use hyprnux_camera_stack_sensor::units::Size;
use hyprnux_camera_stack_sensor::Catalog;
use hyprnux_camera_stack_uapi::subdev::{
    CID_ANALOGUE_GAIN, CID_CAMERA_ORIENTATION, CID_CAMERA_SENSOR_ROTATION, CID_DIGITAL_GAIN,
    CID_EXPOSURE, CID_HBLANK, CID_PIXEL_RATE, CID_VBLANK,
};
use hyprnux_camera_stack_uapi::video::PixFormat;

use super::{BenchSensor, FakeGraph, FakeKernel, Script, MEDIA_DEV};
use crate::graph::{self, driver_name, sensor_file_name, GraphError, Want, GAZED_SENSOR};
use crate::kernel::{Kernel, Topology};
use crate::trace::Trace;

/// The driver of the media devices this stack serves.
const IPU6_DRIVER: &str = "intel-ipu6";
/// The first line of each `media-ctl -p` print.
const HEADER: &str = "Media controller API version";

/// What a recorded graph comes to: one line.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Verdict {
    /// The stack streams from it.
    Served {
        /// The sensor's description name (`ov08x40`).
        sensor: String,
        /// The size streamed.
        size: (u32, u32),
        /// The entities of the path, sensor to capture node.
        path: Vec<String>,
        /// What the recording did not hold and the stack took as given.
        assumed: Vec<String>,
    },
    /// The stack does not, in one sentence ([`GraphError::sentence`]).
    Refused(String),
}

impl Verdict {
    /// Whether the graph is served.
    pub fn is_served(&self) -> bool {
        matches!(self, Verdict::Served { .. })
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Verdict::Served {
                sensor,
                size,
                path,
                assumed,
            } => {
                write!(
                    f,
                    "served {sensor} {}x{} {}",
                    size.0,
                    size.1,
                    path.join(" > ")
                )?;
                if !assumed.is_empty() {
                    write!(f, " (assumed: {})", assumed.join("; "))?;
                }
                Ok(())
            }
            Verdict::Refused(sentence) => write!(f, "refused: {sentence}"),
        }
    }
}

/// What the recording holds of a sensor's pad.
#[derive(Debug, Clone, Copy)]
struct PadFormat {
    code: BusCode,
    size: (u32, u32),
    crop: Option<(i32, i32, u32, u32)>,
}

/// The prints of `text`, one per media device, without the `#` lines. A
/// text with no header line is one print.
fn devices(text: &str) -> Vec<String> {
    let mut blocks: Vec<Vec<&str>> = Vec::new();
    for line in text.lines() {
        if line.trim_start().starts_with('#') {
            continue;
        }
        if line.starts_with(HEADER) || blocks.is_empty() {
            blocks.push(Vec::new());
        }
        if let Some(block) = blocks.last_mut() {
            block.push(line);
        }
    }
    blocks
        .into_iter()
        .map(|block| block.join("\n"))
        .filter(|block| !block.trim().is_empty())
        .collect()
}

/// The driver a print names, before its first entity.
fn driver_of(block: &str) -> Option<String> {
    for line in block.lines() {
        let line = line.trim();
        if line.starts_with("- entity ") {
            break;
        }
        if line.starts_with("driver version") {
            continue;
        }
        if let Some(value) = line.strip_prefix("driver ") {
            return Some(value.trim().to_owned());
        }
    }
    None
}

/// The bus code a `fmt:` names (`SGRBG10_1X10`).
fn bus_code(name: &str) -> Option<BusCode> {
    BUS_CODES.into_iter().find(|code| code.file_name() == name)
}

/// `3856x2176` (a frame interval after an `@` is ignored).
fn size_of(text: &str) -> Option<(u32, u32)> {
    let text = text.split('@').next()?.trim_end_matches(']');
    let (w, h) = text.split_once('x')?;
    Some((w.parse().ok()?, h.parse().ok()?))
}

/// `(0,112)/3872x2208`.
fn crop_of(text: &str) -> Option<(i32, i32, u32, u32)> {
    let (origin, size) = text.trim_end_matches(']').split_once('/')?;
    let (left, top) = origin
        .strip_prefix('(')?
        .strip_suffix(')')?
        .split_once(',')?;
    let (w, h) = size_of(size)?;
    Some((left.parse().ok()?, top.parse().ok()?, w, h))
}

/// Each sensor entity of a print with the first format and crop it shows.
fn recorded_sensors(block: &str) -> Vec<(String, Option<PadFormat>)> {
    struct Seen {
        name: String,
        sensor: bool,
        code: Option<(BusCode, (u32, u32))>,
        crop: Option<(i32, i32, u32, u32)>,
    }
    let mut seen: Vec<Seen> = Vec::new();
    for line in block.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("- entity ") {
            let name = rest.split_once(": ").map_or(rest, |(_, name)| name);
            let name = name.rsplit_once(" (").map_or(name, |(name, _)| name);
            seen.push(Seen {
                name: name.to_owned(),
                sensor: false,
                code: None,
                crop: None,
            });
            continue;
        }
        let Some(entity) = seen.last_mut() else {
            continue;
        };
        if let Some(kind) = line.strip_prefix("type ") {
            entity.sensor = kind.starts_with("V4L2 subdev subtype Sensor");
            continue;
        }
        for token in line.split_whitespace() {
            let token = token.trim_start_matches('[');
            if let Some(format) = token.strip_prefix("fmt:") {
                if entity.code.is_none() {
                    entity.code = format
                        .split_once('/')
                        .and_then(|(code, size)| Some((bus_code(code)?, size_of(size)?)));
                }
            } else if let Some(crop) = token.strip_prefix("crop:") {
                if entity.crop.is_none() {
                    entity.crop = crop_of(crop);
                }
            }
        }
    }
    seen.into_iter()
        .filter(|entity| entity.sensor)
        .map(|entity| {
            let format = entity.code.map(|(code, size)| PadFormat {
                code,
                size,
                crop: entity.crop,
            });
            (entity.name, format)
        })
        .collect()
}

/// The bench sensor that answers as the recording says: the one code and
/// size, the crop, and none of the controls.
fn answering(entity: &str, format: PadFormat) -> BenchSensor {
    BenchSensor {
        entity: entity.to_owned(),
        csi2: 0,
        through: None,
        codes: vec![format.code],
        order_follows_flips: false,
        sizes: vec![format.size],
        crop: format.crop,
        pixel_rate: 0,
        line_length: 0,
        frame_length: (0, 0, 0),
        exposure: (0, 0),
        analogue: (0, 0, 1, 0),
        digital: None,
        orientation: None,
        rotation: None,
        flips: (false, false),
        missing: vec![
            CID_PIXEL_RATE,
            CID_HBLANK,
            CID_VBLANK,
            CID_EXPOSURE,
            CID_ANALOGUE_GAIN,
            CID_DIGITAL_GAIN,
            CID_CAMERA_ORIENTATION,
            CID_CAMERA_SENSOR_ROTATION,
        ],
        busy: Vec::new(),
    }
}

/// The walk on a fresh fake of `graph`: the path a start would take.
fn survey_of(
    recorded: &FakeGraph,
    catalog: &Catalog,
    platform: &PlatformDescription,
) -> Result<graph::Path, GraphError> {
    let mut kernel = FakeKernel::new(recorded.clone(), Script::default());
    let media = kernel.open_media(MEDIA_DEV)?;
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    graph::survey(
        &mut kernel,
        &media,
        (catalog, platform),
        &mut topology,
        &mut trace,
    )
}

/// One start on a fresh fake of `graph`: the path and the capture format.
fn start_of(
    recorded: &FakeGraph,
    catalog: &Catalog,
    platform: &PlatformDescription,
    size: Size,
    packed: bool,
) -> Result<(graph::Path, PixFormat), GraphError> {
    let mut kernel = FakeKernel::new(recorded.clone(), Script::default());
    let media = kernel.open_media(MEDIA_DEV)?;
    let mut topology = Topology::default();
    let mut trace = Trace::new();
    let want = Want {
        catalog,
        platform,
        size,
        packed,
    };
    let (path, opened) = graph::start(&mut kernel, &media, want, &mut topology, &mut trace)?;
    Ok((path, opened.format))
}

/// The refusal of `error`; `blind` are the sensors the recording says
/// nothing of, which may be why the walk found none.
fn refusal(error: &GraphError, blind: &[String]) -> Verdict {
    if blind.is_empty() {
        return Verdict::Refused(error.sentence());
    }
    Verdict::Refused(format!(
        "The recording says nothing about the format of {} (no fmt: line on its pad), so the \
         sensor cannot be judged; record the graph again with the camera's driver loaded ({})",
        blind.join(", "),
        error.sentence()
    ))
}

/// What the stack makes of the recorded graph in `text` with the sensor,
/// bridge and platform files of `catalog`: the verdict the daemon's start
/// would come to, the packed lines refused and 16-bit containers tried as
/// the daemon does.
pub fn check_recording(text: &str, catalog: &Catalog) -> Verdict {
    let blocks = devices(text);
    let drivers: Vec<String> = blocks
        .iter()
        .map(|block| driver_of(block).unwrap_or_else(|| IPU6_DRIVER.to_owned()))
        .collect();
    let Some(at) = drivers.iter().position(|driver| driver == IPU6_DRIVER) else {
        let mut seen = drivers;
        seen.sort();
        seen.dedup();
        let seen = if seen.is_empty() {
            "none".to_owned()
        } else {
            seen.join(", ")
        };
        return Verdict::Refused(format!(
            "This stack serves cameras behind an Intel IPU6 only: the recording has no \
             {IPU6_DRIVER} media device (drivers seen: {seen}){}",
            graph::SEND_GRAPH
        ));
    };
    let block = &blocks[at];
    let mut recorded = match FakeGraph::from_media_ctl(block) {
        Ok(recorded) => recorded,
        Err(why) => {
            return Verdict::Refused(format!(
                "The recorded graph of the {IPU6_DRIVER} device cannot be read ({why})"
            ));
        }
    };
    // The sensors no file names answer as the recording says they would.
    let mut blind = Vec::new();
    for (name, format) in recorded_sensors(block) {
        let known = sensor_file_name(&name)
            .and_then(|file| catalog.sensor(file))
            .is_some();
        if known || driver_name(&name) == GAZED_SENSOR {
            continue;
        }
        match format {
            Some(format) => recorded.bench.push(answering(&name, format)),
            None => blind.push(name),
        }
    }
    let driver = recorded.info.driver.clone();
    let platform_name = driver.strip_prefix("intel-").unwrap_or(&driver);
    let Some(platform) = catalog.platform(platform_name) else {
        return Verdict::Refused(format!(
            "No platform file named {platform_name} is installed, so the camera path of the \
             {driver} device is not one this stack knows"
        ));
    };

    let path = match survey_of(&recorded, catalog, platform) {
        Ok(path) => path,
        Err(error) => return refusal(&error, &blind),
    };
    let described = graph::with_probed(catalog, &path);
    let Some(size) = path.full_mode(&described).map(|mode| mode.size()) else {
        return Verdict::Refused(format!(
            "{} has no mode that reaches the receiver",
            path.sensor_file
        ));
    };
    let mut packed = true;
    let mut containers = false;
    let started = loop {
        match start_of(&recorded, catalog, platform, size, packed) {
            Ok(done) => break Ok(done),
            Err(_) if packed => {
                packed = false;
                containers = true;
            }
            Err(error) => break Err(error),
        }
    };
    let (path, format) = match started {
        Ok(done) => done,
        Err(error) => return refusal(&error, &blind),
    };

    let mut assumed = Vec::new();
    if path.probed.is_some() {
        assumed.push(
            "frame timing, gain ranges, mounting, noise and colour are generic values: the \
             recording holds the pad's format and size only"
                .to_owned(),
        );
    }
    if let Some(bridge) = path.bridge.as_ref().filter(|bridge| bridge.file.is_none()) {
        assumed.push(format!(
            "{} passes the sensor's own modes (no bridge file lists the sensor)",
            bridge.node.name
        ));
    }
    if containers {
        assumed.push("16-bit containers, as packed lines are not captured at this depth".into());
    }
    let mut chain = vec![path.sensor.name.clone()];
    chain.extend(path.bridge.as_ref().map(|bridge| bridge.node.name.clone()));
    chain.push(path.csi2.name.clone());
    chain.push(path.capture.name.clone());
    Verdict::Served {
        sensor: path.sensor_file.clone(),
        size: (format.width, format.height),
        path: chain,
        assumed,
    }
}
