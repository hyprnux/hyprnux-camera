//! The bench's sensors: a sensor straight on a CSI2 receiver, or
//! behind an entity no bridge file names, with any name, bus codes, sizes
//! and controls; the fake answers its `ENUM_MBUS_CODE`, `ENUM_FRAME_SIZE`,
//! `G_SELECTION` and `QUERY_EXT_CTRL` as its driver would, and takes its
//! flips.
//!
//! [`FakeGraph::ipu6_bench`] builds the IPU6 receivers and capture nodes,
//! the infrared hm1092 (gazed's, never opened) and the bench's sensors,
//! without the CVS and the OV08X40 (but for the `ov08x40-direct` sensor,
//! the OV08X40 with no CVS, and the `unknown-cvs` sensor, behind a CVS
//! entity). [`BenchSensor::preset`] names the sensors the daemon's
//! `--fake-sensor` flag takes.

use hyprnux_camera_stack_sensor::description::{BusCode, Cfa};
use hyprnux_camera_stack_sensor::probe::{self, DriverFacts, DriverMode, Probed, Range};
use hyprnux_camera_stack_uapi::media::{
    INTERFACE_V4L_SUBDEV, LINK_ENABLED, LINK_IMMUTABLE, PAD_SINK, PAD_SOURCE,
};
use hyprnux_camera_stack_uapi::subdev::{
    CID_ANALOGUE_GAIN, CID_CAMERA_ORIENTATION, CID_CAMERA_SENSOR_ROTATION, CID_DIGITAL_GAIN,
    CID_EXPOSURE, CID_HBLANK, CID_HFLIP, CID_PIXEL_RATE, CID_VBLANK, CID_VFLIP,
};

use super::{FakeGraph, FUNCTION_VID_IF_BRIDGE};
use crate::graph::FUNCTION_CAM_SENSOR;
use crate::kernel::{ControlInfo, Errno};

/// `V4L2_CAMERA_ORIENTATION_FRONT`, `_BACK` and `_EXTERNAL`.
pub const FRONT: i64 = 0;
pub const BACK: i64 = 1;
pub const EXTERNAL: i64 = 2;

/// A sensor the bench presents, as its driver answers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BenchSensor {
    /// The entity name, `<driver> <bus>-<address>`.
    pub entity: String,
    /// The CSI2 receiver (`Intel IPU6 CSI2 <n>`) its source pad feeds.
    pub csi2: u32,
    /// An entity between it and the CSI2, which no bridge file names.
    pub through: Option<String>,
    /// The bus codes `ENUM_MBUS_CODE` lists, with no flip set.
    pub codes: Vec<BusCode>,
    /// The Bayer order moves with the flips (most drivers keep it).
    pub order_follows_flips: bool,
    /// The frame sizes `ENUM_FRAME_SIZE` lists for every code.
    pub sizes: Vec<(u32, u32)>,
    /// The crop default, `None`: the driver has no selection.
    pub crop: Option<(i32, i32, u32, u32)>,
    pub pixel_rate: i64,
    /// The line length: HBLANK is this minus the width (negative when the
    /// driver counts it in other units, as some do).
    pub line_length: i64,
    /// The frame length, lines: (default, minimum, maximum); VBLANK is it
    /// minus the height.
    pub frame_length: (i64, i64, i64),
    /// EXPOSURE's minimum, and the lines its maximum leaves in the frame.
    pub exposure: (i64, i64),
    /// ANALOGUE_GAIN: (minimum, maximum, step, default).
    pub analogue: (i64, i64, u64, i64),
    /// DIGITAL_GAIN, when the driver has it.
    pub digital: Option<(i64, i64, u64, i64)>,
    /// CAMERA_ORIENTATION and CAMERA_SENSOR_ROTATION, when given.
    pub orientation: Option<i64>,
    pub rotation: Option<i64>,
    /// HFLIP and VFLIP as last written.
    pub flips: (bool, bool),
    /// The controls its driver lacks: `QUERY_EXT_CTRL` answers EINVAL and
    /// a write that names one is refused with EINVAL.
    pub missing: Vec<u32>,
    /// Controls whose `QUERY_EXT_CTRL` answers a passing error, every
    /// time, while their writes are taken (N2): (id, errno).
    pub busy: Vec<(u32, Errno)>,
}

impl BenchSensor {
    /// The sensors the daemon's `--fake-sensor` takes, by name.
    pub const PRESETS: [&'static str; 9] = [
        "unknown",
        "mono",
        "ov02e10",
        "unknown8",
        "bare",
        "ov02e10-busy",
        "ov08x40-direct",
        "unknown-cvs",
        "unknown12",
    ];

    /// `name`'s sensor:
    /// - `unknown`: a colour sensor no file will ever name (`xx2000`),
    ///   SRGGB10 at 2000x1500 and 1000x750, with a crop, no DIGITAL_GAIN,
    ///   mounted at 180 degrees with its Bayer order following the flips,
    ///   orientation external, on CSI2 0;
    /// - `mono`: a Y10-only sensor (`xx0100`), orientation front, on CSI2 2;
    /// - `ov02e10`: the mainline ov02e10 driver's answers (v7.3.4: SGRBG10
    ///   1928x1088, HTS 534 below the width, VTS 2244 to 0x7fff, exposure
    ///   margin 2, analogue 0x10..0xf8, digital 256..1020 at 256),
    ///   orientation front, on CSI2 3;
    /// - `unknown8`: a colour sensor no file names (`xx0800`) with 8-bit
    ///   codes only, SGBRG8 at 1600x1200 and 800x600, upright, orientation
    ///   front, on CSI2 4;
    /// - `bare`: a colour sensor no file names (`xx3000`) whose driver has
    ///   no EXPOSURE and no VBLANK control, SRGGB10 at 1920x1080, upright,
    ///   orientation front, on CSI2 5;
    /// - `unknown-cvs`: a colour sensor no file names (`xx2100`), SRGGB10 at
    ///   2000x1500 and 1000x750, upright, behind the entity `Intel CVS` that
    ///   the shipped bridge file names (whose allow list does not list it),
    ///   on CSI2 4;
    /// - `unknown12`: a colour sensor no file names (`xx1200`) with 12-bit
    ///   codes only (SRGGB12), 2000x1500 and 1000x750, upright, on CSI2 0;
    /// - `ov02e10-busy`: the `ov02e10` whose driver answers EBUSY to every
    ///   query of EXPOSURE and EIO to every query of ANALOGUE_GAIN, and
    ///   takes their writes (N2: passing errors, not absent controls);
    /// - `ov08x40-direct`: the OV08X40 (`ov08x40 22-0036`, its shipped file
    ///   names it) with no bridge between it and CSI2 4, as when the kernel
    ///   registers the CVS under another name or not at all: SGRBG10 at
    ///   3856x2176 only, crop (2, 0, 3852, 2176), HTS 672 at 48 MHz (14 us a
    ///   line), 2500 to 32767 lines, exposure margin 4, analogue 128..1984,
    ///   digital 1024..4095 default 2560, orientation front. The link is
    ///   enabled and immutable, as every bench sensor's.
    pub fn preset(name: &str) -> Option<BenchSensor> {
        if name == "ov02e10-busy" {
            return Self::preset("ov02e10").map(|sensor| BenchSensor {
                busy: vec![(CID_EXPOSURE, Errno::BUSY), (CID_ANALOGUE_GAIN, Errno::IO)],
                ..sensor
            });
        }
        match name {
            "unknown" => Some(BenchSensor {
                entity: "xx2000 5-0010".into(),
                csi2: 0,
                through: None,
                codes: vec![BusCode::Srggb10],
                order_follows_flips: true,
                sizes: vec![(2000, 1500), (1000, 750)],
                crop: Some((8, 8, 1984, 1484)),
                // Lines of 12.5 µs, 1760 a frame: 22 ms, the readout of
                // 1500 lines ending 3.25 ms before the next frame.
                pixel_rate: 176_000_000,
                line_length: 2200,
                frame_length: (1760, 1560, 32767),
                exposure: (2, 8),
                analogue: (64, 1023, 1, 64),
                digital: None,
                orientation: Some(EXTERNAL),
                rotation: Some(180),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            "mono" => Some(BenchSensor {
                entity: "xx0100 6-0010".into(),
                csi2: 2,
                through: None,
                codes: vec![BusCode::Y10],
                order_follows_flips: false,
                sizes: vec![(640, 480)],
                crop: None,
                pixel_rate: 48_000_000,
                line_length: 800,
                frame_length: (600, 600, 4000),
                exposure: (1, 4),
                analogue: (16, 248, 1, 16),
                digital: None,
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            "ov02e10" => Some(BenchSensor {
                entity: "ov02e10 3-0010".into(),
                csi2: 3,
                through: None,
                codes: vec![BusCode::Sgrbg10],
                order_follows_flips: false,
                sizes: vec![(1928, 1088)],
                crop: None,
                // 360 MHz x 2 x 2 lanes / 10 bits.
                pixel_rate: 144_000_000,
                line_length: 534,
                frame_length: (2244, 2244, 0x7fff),
                exposure: (1, 2),
                analogue: (0x10, 0xf8, 1, 0x10),
                digital: Some((256, 1020, 1, 256)),
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            "unknown8" => Some(BenchSensor {
                entity: "xx0800 4-0010".into(),
                csi2: 4,
                through: None,
                codes: vec![BusCode::Sgbrg8],
                order_follows_flips: false,
                sizes: vec![(1600, 1200), (800, 600)],
                crop: Some((8, 8, 1584, 1184)),
                // Lines of 18.75 µs, 1400 a frame: 26.25 ms; the shortest,
                // 1340 lines, ends the 1200-line readout 2.6 ms before the
                // next frame (the simulator's statistics need 2 ms).
                pixel_rate: 96_000_000,
                line_length: 1800,
                frame_length: (1400, 1340, 32767),
                exposure: (2, 8),
                analogue: (64, 1023, 1, 64),
                digital: None,
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            "unknown-cvs" => Some(BenchSensor {
                entity: "xx2100 18-0036".into(),
                csi2: 4,
                // The entity the shipped bridge file names, in front of a
                // sensor its allow list does not list.
                through: Some("Intel CVS".into()),
                codes: vec![BusCode::Srggb10],
                order_follows_flips: false,
                sizes: vec![(2000, 1500), (1000, 750)],
                crop: Some((8, 8, 1984, 1484)),
                // The lines and frames of `unknown`.
                pixel_rate: 176_000_000,
                line_length: 2200,
                frame_length: (1760, 1560, 32767),
                exposure: (2, 8),
                analogue: (64, 1023, 1, 64),
                digital: None,
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            "unknown12" => Some(BenchSensor {
                entity: "xx1200 8-0010".into(),
                csi2: 0,
                through: None,
                codes: vec![BusCode::Srggb12],
                order_follows_flips: false,
                sizes: vec![(2000, 1500), (1000, 750)],
                crop: Some((8, 8, 1984, 1484)),
                // The lines and frames of `unknown`.
                pixel_rate: 176_000_000,
                line_length: 2200,
                frame_length: (1760, 1560, 32767),
                exposure: (2, 8),
                analogue: (64, 1023, 1, 64),
                digital: None,
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            "bare" => Some(BenchSensor {
                entity: "xx3000 7-0010".into(),
                csi2: 5,
                through: None,
                codes: vec![BusCode::Srggb10],
                order_follows_flips: false,
                sizes: vec![(1920, 1080)],
                crop: None,
                // Lines of 25 µs; with no VBLANK the stack assumes the
                // height and a tenth, 1188 lines (29.7 ms, the readout
                // ending 2.7 ms before the next frame), which the bench runs.
                pixel_rate: 120_000_000,
                line_length: 3000,
                frame_length: (1188, 1188, 1190),
                exposure: (1, 4),
                analogue: (16, 248, 1, 16),
                digital: None,
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: vec![CID_EXPOSURE, CID_VBLANK],
                busy: Vec::new(),
            }),
            "ov08x40-direct" => Some(BenchSensor {
                entity: "ov08x40 22-0036".into(),
                csi2: 4,
                through: None,
                codes: vec![BusCode::Sgrbg10],
                order_follows_flips: false,
                sizes: vec![(3856, 2176)],
                crop: Some((2, 0, 3852, 2176)),
                // Lines of 14 us (HTS 672 at 48 MHz), 2500 a frame: 35 ms.
                pixel_rate: 48_000_000,
                line_length: 672,
                frame_length: (2500, 2500, 32767),
                exposure: (4, 4),
                analogue: (128, 1984, 1, 128),
                digital: Some((1024, 4095, 1, 2560)),
                orientation: Some(FRONT),
                rotation: Some(0),
                flips: (false, false),
                missing: Vec::new(),
                busy: Vec::new(),
            }),
            _ => None,
        }
    }

    /// The codes it lists now: the Bayer order moved by the flips when it
    /// follows them.
    pub fn codes_now(&self) -> Vec<BusCode> {
        let (h, v) = self.flips;
        self.codes
            .iter()
            .map(|&c| {
                if self.order_follows_flips && c.cfa() != Cfa::Mono {
                    c.with_cfa(c.cfa().flipped(h, v))
                } else {
                    c
                }
            })
            .collect()
    }

    /// Whether it sits upside down: the flips are set for an upright image.
    pub fn rotated(&self) -> bool {
        self.rotation == Some(180)
    }

    /// The answer to `QUERY_EXT_CTRL` of `id` with `size` set; `None`: the
    /// driver has no such control.
    pub fn control(&self, id: u32, size: (u32, u32)) -> Option<ControlInfo> {
        if self.missing.contains(&id) {
            return None;
        }
        let (w, h) = (i64::from(size.0), i64::from(size.1));
        let info = |minimum: i64, maximum: i64, step: u64, default_value: i64| ControlInfo {
            id,
            minimum,
            maximum,
            step,
            default_value,
            flags: 0,
        };
        let (fl_default, fl_min, fl_max) = self.frame_length;
        let fixed = |value: i64| info(value, value, 1, value);
        match id {
            CID_PIXEL_RATE => Some(fixed(self.pixel_rate)),
            CID_HBLANK => Some(fixed(self.line_length - w)),
            CID_VBLANK => Some(info(fl_min - h, fl_max - h, 1, fl_default - h)),
            CID_EXPOSURE => {
                let (min, margin) = self.exposure;
                let max = fl_default - margin;
                Some(info(min, max, 1, max))
            }
            CID_ANALOGUE_GAIN => {
                let (min, max, step, default) = self.analogue;
                Some(info(min, max, step, default))
            }
            CID_DIGITAL_GAIN => self
                .digital
                .map(|(min, max, step, default)| info(min, max, step, default)),
            CID_CAMERA_ORIENTATION => self.orientation.map(|o| info(0, 2, 1, o)),
            CID_CAMERA_SENSOR_ROTATION => self.rotation.map(fixed),
            CID_HFLIP => Some(info(0, 1, 1, i64::from(self.flips.0))),
            CID_VFLIP => Some(info(0, 1, 1, i64::from(self.flips.1))),
            _ => None,
        }
    }

    /// What the stack reads from its driver, the flips set when it sits
    /// upside down (the daemon's survey reads the same through the fake).
    pub fn facts(&self) -> DriverFacts {
        let mut upright = self.clone();
        upright.flips = (self.rotated(), self.rotated());
        let range = |info: Option<ControlInfo>| {
            info.map(|i| Range {
                min: i.minimum,
                max: i.maximum,
                step: i64::try_from(i.step).unwrap_or(1).max(1),
                default: i.default_value,
            })
        };
        let mut modes = Vec::new();
        for code in upright.codes_now() {
            for &(w, h) in &self.sizes {
                modes.push(DriverMode {
                    code,
                    width: w,
                    height: h,
                    active: self.crop,
                    pixel_rate: Some(self.pixel_rate),
                    hblank: range(self.control(CID_HBLANK, (w, h))),
                    vblank: range(self.control(CID_VBLANK, (w, h))),
                    exposure: range(self.control(CID_EXPOSURE, (w, h))),
                });
            }
        }
        let first = self.sizes.first().copied().unwrap_or((0, 0));
        DriverFacts {
            name: self
                .entity
                .split_whitespace()
                .next()
                .unwrap_or(&self.entity)
                .to_owned(),
            modes,
            analogue: range(self.control(CID_ANALOGUE_GAIN, first)),
            digital: range(self.control(CID_DIGITAL_GAIN, first)),
            flipped: self.rotated(),
        }
    }

    /// Its description from its driver's answers ([`probe::describe`]).
    pub fn describe(&self) -> Result<Probed, String> {
        probe::describe(&self.facts())
    }
}

impl FakeGraph {
    /// The IPU6 receivers and capture nodes of [`FakeGraph::ipu6`], the
    /// infrared `hm1092 17-0024` on CSI2 1, and `sensors`: each on its CSI2
    /// (sink pad 0), straight or through its pass-through entity, its
    /// links enabled and immutable as on the machine.
    pub fn ipu6_bench(sensors: &[BenchSensor]) -> FakeGraph {
        let mut g = FakeGraph::receivers();
        g.add_entity(
            "hm1092 17-0024",
            FUNCTION_CAM_SENSOR,
            &[(0, PAD_SOURCE)],
            Some(INTERFACE_V4L_SUBDEV),
        );
        g.add_link(
            "hm1092 17-0024",
            0,
            "Intel IPU6 CSI2 1",
            0,
            LINK_ENABLED | LINK_IMMUTABLE,
        );
        for sensor in sensors {
            g.add_entity(
                &sensor.entity,
                FUNCTION_CAM_SENSOR,
                &[(0, PAD_SOURCE)],
                Some(INTERFACE_V4L_SUBDEV),
            );
            let csi2 = format!("Intel IPU6 CSI2 {}", sensor.csi2);
            let flags = LINK_ENABLED | LINK_IMMUTABLE;
            match &sensor.through {
                Some(through) => {
                    g.add_entity(
                        through,
                        FUNCTION_VID_IF_BRIDGE,
                        &[(0, PAD_SINK), (1, PAD_SOURCE)],
                        Some(INTERFACE_V4L_SUBDEV),
                    );
                    g.add_link(&sensor.entity, 0, through, 0, flags);
                    g.add_link(through, 1, &csi2, 0, flags);
                }
                None => g.add_link(&sensor.entity, 0, &csi2, 0, flags),
            }
            g.bench.push(sensor.clone());
        }
        g
    }
}
