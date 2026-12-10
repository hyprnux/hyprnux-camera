//! The pipeline choice (service specification 2.1): `--pipeline virtual`
//! (the test pattern, no device), `--pipeline ipu6` (the real camera,
//! `CameraDaemon<capture::Uapi>`) and `--pipeline fake:<scenario>` (the
//! paced fake, `CameraDaemon<capture::fake::Paced>`, only with the cargo
//! feature `fake-camera`). ipu6 and fake run the same generic camera code
//! ([`crate::camera`]): the real GPU pipeline and the real loop.

use std::path::{Path, PathBuf};

use hyprnux_camera_stack_capture::kernel::{DevNode, Kernel, MediaInfo};
use hyprnux_camera_stack_capture::Uapi;
use hyprnux_camera_stack_sensor::description::SensorDescription;
use hyprnux_camera_stack_sensor::ledger::ControlState;
use hyprnux_camera_stack_sensor::measured::{self, MeasuredSensor};
use hyprnux_camera_stack_sensor::platform::PlatformDescription;
use hyprnux_camera_stack_sensor::Catalog;

use crate::modules::{DriverRefusal, ModuleRoots};

/// What `--pipeline` names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PipelineChoice {
    /// A test pattern; opens no device.
    Virtual,
    /// The IPU6 colour camera through the kernel.
    Ipu6,
    /// The paced fake camera, running `scenario` (built with `fake-camera`;
    /// without it the parser refuses the choice, so it is never made).
    #[cfg_attr(not(feature = "fake-camera"), allow(dead_code))]
    Fake(String),
}

/// A command line the daemon refuses: one line, exit 64 (EX_USAGE).
#[derive(Debug)]
pub struct Usage(pub String);

/// Parses `--pipeline`'s value. `fake:<scenario>` is refused here, before
/// anything is opened, on a build without the `fake-camera` feature, and
/// for a scenario the paced fake does not know.
pub fn parse_choice(value: &str) -> Result<PipelineChoice, Usage> {
    match value {
        "virtual" => Ok(PipelineChoice::Virtual),
        "ipu6" => Ok(PipelineChoice::Ipu6),
        other => match other.strip_prefix("fake:") {
            Some(scenario) => fake_choice(scenario),
            None => Err(Usage(format!(
                "unknown pipeline {other:?}: virtual, ipu6 or fake:<scenario>"
            ))),
        },
    }
}

#[cfg(feature = "fake-camera")]
fn fake_choice(scenario: &str) -> Result<PipelineChoice, Usage> {
    use hyprnux_camera_stack_capture::fake::Scenario;
    match Scenario::parse(scenario) {
        Some(_) => Ok(PipelineChoice::Fake(scenario.to_owned())),
        None => {
            let known: Vec<&str> = Scenario::ALL.iter().map(|s| s.name()).collect();
            Err(Usage(format!(
                "unknown fake scenario {scenario:?}: one of {}",
                known.join(", ")
            )))
        }
    }
}

#[cfg(not(feature = "fake-camera"))]
fn fake_choice(scenario: &str) -> Result<PipelineChoice, Usage> {
    Err(Usage(format!(
        "--pipeline fake:{scenario} needs a build with the fake-camera feature; this one has none"
    )))
}

/// Where the camera's description files are read from.
#[derive(Clone, Debug)]
pub struct DataFiles {
    /// `--data-dir`, else the installed directory when it exists.
    pub dir: Option<PathBuf>,
}

/// The shipped description files, compiled in: the daemon runs from the
/// build tree with no installation.
const SHIPPED: [(&str, &str); 8] = [
    (
        "sensors/ov08x40.yaml",
        include_str!("../../../data/sensors/ov08x40.yaml"),
    ),
    (
        "sensors/ov02e10.yaml",
        include_str!("../../../data/sensors/ov02e10.yaml"),
    ),
    (
        "sensors/ov02c10.yaml",
        include_str!("../../../data/sensors/ov02c10.yaml"),
    ),
    (
        "sensors/ov01a10.yaml",
        include_str!("../../../data/sensors/ov01a10.yaml"),
    ),
    (
        "sensors/ov2740.yaml",
        include_str!("../../../data/sensors/ov2740.yaml"),
    ),
    (
        "sensors/hi556.yaml",
        include_str!("../../../data/sensors/hi556.yaml"),
    ),
    (
        "bridges/intel-cvs.yaml",
        include_str!("../../../data/bridges/intel-cvs.yaml"),
    ),
    (
        "platforms/ipu6.yaml",
        include_str!("../../../data/platforms/ipu6.yaml"),
    ),
];

/// The installed data directory.
pub const DATA_DIR: &str = "/usr/share/hyprnux/camera";

/// The list of the sensors the stack has been measured on, as the data
/// folder names it.
const MEASURED_FILE: &str = "measured-sensors.toml";

/// The compiled-in copy of that list, for a daemon run from the build tree
/// or with a data folder that has no such file. It is not one of
/// [`SHIPPED`]'s description files: the catalog does not load it, and a
/// fault in it refuses no start.
const MEASURED_BUILT_IN: &str = include_str!("../../../data/measured-sensors.toml");

impl DataFiles {
    /// `--data-dir DIR`, or the installed directory when it exists, else the
    /// compiled-in copies.
    pub fn new(dir: Option<PathBuf>) -> Self {
        let dir = dir.or_else(|| {
            let installed = PathBuf::from(DATA_DIR);
            installed.is_dir().then_some(installed)
        });
        Self { dir }
    }

    /// The catalog of the sensor, bridge and platform files. Each is read
    /// from the directory, else taken from the compiled-in copy; a file
    /// that does not load refuses the start.
    pub fn catalog(&self) -> Result<Catalog, String> {
        let mut catalog = Catalog::new();
        for (name, shipped) in SHIPPED {
            let read = self
                .dir
                .as_ref()
                .map(|dir| dir.join(name))
                .filter(|path| path.is_file());
            let (path, bytes) = match read {
                Some(path) => {
                    let bytes = std::fs::read(&path)
                        .map_err(|error| format!("{}: {error}", path.display()))?;
                    (path, bytes)
                }
                None => (
                    PathBuf::from(format!("(built in) {name}")),
                    shipped.as_bytes().to_vec(),
                ),
            };
            let loaded = if name.starts_with("sensors/") {
                catalog.load_sensor(&path, &bytes).map(|_| ())
            } else if name.starts_with("bridges/") {
                catalog.load_bridge(&path, &bytes).map(|_| ())
            } else {
                catalog.load_platform(&path, &bytes).map(|_| ())
            };
            loaded.map_err(|error| format!("{}: {error}", path.display()))?;
        }
        for (kind, path) in self.extra_files() {
            let loaded = std::fs::read(&path)
                .map_err(|error| error.to_string())
                .and_then(|bytes| match kind {
                    "sensors" => catalog
                        .load_sensor(&path, &bytes)
                        .map(|_| ())
                        .map_err(|e| e.to_string()),
                    _ => catalog
                        .load_bridge(&path, &bytes)
                        .map(|_| ())
                        .map_err(|e| e.to_string()),
                });
            if let Err(why) = loaded {
                note!("{}: skipped ({why})", path.display());
            }
        }
        Ok(catalog)
    }

    /// The sensors the stack has been measured on: the data folder's
    /// `measured-sensors.toml`, else the compiled-in copy. A file that
    /// cannot be read, is over the size limit or holds a fault gives an
    /// empty list (no sensor is taken as measured) and one line of the
    /// journal, never a refused start: the list only decides whether a
    /// camera is kept when the graph cannot be read.
    pub fn measured(&self) -> Vec<MeasuredSensor> {
        let file = self
            .dir
            .as_ref()
            .map(|dir| dir.join(MEASURED_FILE))
            .filter(|path| path.is_file());
        let (from, bytes) = match file {
            Some(path) => match read_bounded(&path, measured::MAX_BYTES) {
                Ok(bytes) => (path.display().to_string(), bytes),
                Err(error) => {
                    note!(
                        "the measured sensors: {}: {error}; no sensor is taken as measured",
                        path.display()
                    );
                    return Vec::new();
                }
            },
            None => (
                format!("(built in) {MEASURED_FILE}"),
                MEASURED_BUILT_IN.as_bytes().to_vec(),
            ),
        };
        match measured::parse(&bytes) {
            Ok(list) => list,
            Err(error) => {
                note!("the measured sensors: {from}: {error}; no sensor is taken as measured");
                Vec::new()
            }
        }
    }

    /// The directory's other sensor and bridge files (`sensors/*.yaml`,
    /// `bridges/*.yaml`), by name: a sensor straight on a CSI2
    /// needs no bridge, and a sensor's file adds it without a new build.
    fn extra_files(&self) -> Vec<(&'static str, PathBuf)> {
        let Some(dir) = &self.dir else {
            return Vec::new();
        };
        let mut found = Vec::new();
        for kind in ["sensors", "bridges"] {
            let Ok(entries) = std::fs::read_dir(dir.join(kind)) else {
                continue;
            };
            let mut paths: Vec<PathBuf> = entries
                .flatten()
                .map(|entry| entry.path())
                .filter(|path| path.extension().is_some_and(|e| e == "yaml") && path.is_file())
                .filter(|path| {
                    let name = format!(
                        "{kind}/{}",
                        path.file_name()
                            .map_or(String::new(), |n| n.to_string_lossy().into())
                    );
                    SHIPPED.iter().all(|(shipped, _)| *shipped != name)
                })
                .collect();
            paths.sort();
            found.extend(paths.into_iter().map(|path| (kind, path)));
        }
        found
    }

    /// Where the files come from, for the log.
    pub fn describe(&self) -> String {
        match &self.dir {
            Some(dir) => format!("{} (built-in copies for missing files)", dir.display()),
            None => "the built-in copies".to_owned(),
        }
    }
}

/// At most `limit` bytes of the file, and one more if it holds more: a
/// reader that checks the size then finds the file over it, without the
/// whole of a large file in memory.
fn read_bounded(path: &Path, limit: usize) -> std::io::Result<Vec<u8>> {
    use std::io::Read;
    let mut bytes = Vec::new();
    std::fs::File::open(path)?
        .take(limit as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// What a kernel counted of its own calls (the paced fake counts them; the
/// real kernel has no counter).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelCounts {
    /// Real `epoll_wait` calls of the shared event set.
    pub epoll_waits: u64,
    /// The frame path's capture calls (DQEVENT, DQBUF, QBUF, epoll_ctl):
    /// ioctls on the real kernel.
    pub capture_calls: u64,
    /// CPU time the fake spent painting frames, ns (not the daemon's).
    pub paint_ns: u64,
}

/// What a camera pipeline's kernel adds to [`Kernel`]: how its media device
/// and its platform file are found.
pub trait CameraKernel: Kernel {
    /// Its own counts, when it keeps them.
    fn counts(&self) -> Option<KernelCounts> {
        None
    }

    /// The pipeline's name in the log (`ipu6`, `fake:steady`).
    fn pipeline_name(&self) -> String;

    /// The media device to open at a start, and its information.
    fn find_media(&mut self) -> Result<(Self::Media, MediaInfo), String>;

    /// The platform description of the receiver behind `info`.
    fn platform(&self, catalog: &Catalog, info: &MediaInfo) -> Result<PlatformDescription, String>;

    /// Whether each of `modules` (kernel modules) is the DKMS build, not the
    /// kernel's own: the first that is not is the refusal. No default: a
    /// kernel says what it loaded, or it is not a camera pipeline.
    fn check_dkms(&self, modules: &[&str]) -> Result<(), DriverRefusal>;

    /// Whether `module` is loaded on this machine, graph or no graph; a
    /// kernel that cannot say refuses. No default, as for
    /// [`Self::check_dkms`].
    fn module_loaded(&self, module: &str) -> Result<bool, DriverRefusal>;

    /// The simulator's frame in capture buffer `slot` and the controls it
    /// really had (the paced fake's truth; `None` on a real camera).
    fn truth_of(&self, _slot: usize) -> Option<(u64, ControlState)> {
        None
    }

    /// The simulator's control calls and those whose controls landed later
    /// than intended (the fake's truth, N2).
    fn sim_calls(&self) -> Option<(u64, u64)> {
        None
    }

    /// The scene's light on simulator frame `k`, relative to its start, and
    /// the frames between its light steps, when it steps (N3).
    fn light_at(&self, _k: u64) -> Option<f64> {
        None
    }

    fn step_frames(&self) -> Option<u64> {
        None
    }

    /// The hot pixels the fake paints in every frame (x, y), N13.
    fn hot_pixels(&self) -> Option<Vec<(u32, u32)>> {
        None
    }

    /// The description the stream runs its sensor with (its file's, or the
    /// one its driver gave): the paced fake's bench paints by it.
    fn stream_as(&mut self, _sensor: &SensorDescription) {}
}

/// The IPU6 driver's name in MEDIA_IOC_DEVICE_INFO.
const IPU6_DRIVER: &str = "intel-ipu6";

impl CameraKernel for Uapi {
    fn pipeline_name(&self) -> String {
        "ipu6".to_owned()
    }

    /// The media device whose driver is intel-ipu6, found through sysfs
    /// (MAJOR and MINOR of each media device), never by a node number.
    fn find_media(&mut self) -> Result<(Self::Media, MediaInfo), String> {
        let devices = Path::new("/sys/bus/media/devices");
        let mut entries: Vec<PathBuf> = std::fs::read_dir(devices)
            .map_err(|error| format!("{}: {error}", devices.display()))?
            .filter_map(|entry| entry.ok().map(|entry| entry.path()))
            .collect();
        entries.sort();
        for entry in entries {
            let Ok(uevent) = std::fs::read_to_string(entry.join("uevent")) else {
                continue;
            };
            let field = |name: &str| {
                uevent
                    .lines()
                    .find_map(|line| line.strip_prefix(name))
                    .and_then(|value| value.parse::<u32>().ok())
            };
            let (Some(major), Some(minor)) = (field("MAJOR="), field("MINOR=")) else {
                continue;
            };
            let media = self
                .open_media(DevNode { major, minor })
                .map_err(|error| error.to_string())?;
            let info = self.media_info(&media).map_err(|error| error.to_string())?;
            if info.driver == IPU6_DRIVER {
                return Ok((media, info));
            }
        }
        Err(format!("no media device with driver {IPU6_DRIVER}"))
    }

    /// The platform file for the PCI device the media bus info names.
    fn platform(&self, catalog: &Catalog, info: &MediaInfo) -> Result<PlatformDescription, String> {
        let address = info
            .bus_info
            .strip_prefix("PCI:")
            .filter(|address| {
                address
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() || b == b':' || b == b'.')
            })
            .ok_or_else(|| format!("bus info {:?} is not a PCI address", info.bus_info))?;
        let read = |name: &str| -> Result<u16, String> {
            let path = format!("/sys/bus/pci/devices/{address}/{name}");
            let text =
                std::fs::read_to_string(&path).map_err(|error| format!("{path}: {error}"))?;
            u16::from_str_radix(text.trim().trim_start_matches("0x"), 16)
                .map_err(|error| format!("{path}: {error}"))
        };
        let (vendor, device) = (read("vendor")?, read("device")?);
        catalog
            .platform_for_pci(vendor, device)
            .cloned()
            .ok_or_else(|| format!("no platform file for PCI {vendor:04x}:{device:04x}"))
    }

    /// The machine's own `/sys/module`, kernel release and modules folder.
    fn check_dkms(&self, modules: &[&str]) -> Result<(), DriverRefusal> {
        ModuleRoots::system().check_dkms(modules)
    }

    fn module_loaded(&self, module: &str) -> Result<bool, DriverRefusal> {
        ModuleRoots::system().is_loaded(module)
    }
}

#[cfg(feature = "fake-camera")]
mod fake {
    use hyprnux_camera_stack_capture::fake::paced::{LIGHT_STEPS, LIGHT_STEP_FRAMES};
    use hyprnux_camera_stack_capture::fake::{Paced, Scenario};
    use hyprnux_camera_stack_capture::kernel::{Kernel, MediaInfo};
    use hyprnux_camera_stack_capture::Op;
    use hyprnux_camera_stack_sensor::description::SensorDescription;
    use hyprnux_camera_stack_sensor::ledger::ControlState;
    use hyprnux_camera_stack_sensor::platform::PlatformDescription;
    use hyprnux_camera_stack_sensor::Catalog;

    use super::{CameraKernel, KernelCounts};
    use crate::modules::DriverRefusal;

    /// The paced fake answers on one media node, an IPU6 at PCI 8086:7d19.
    impl CameraKernel for Paced {
        fn pipeline_name(&self) -> String {
            format!("fake:{}", self.config().scenario.name())
        }

        fn counts(&self) -> Option<KernelCounts> {
            let counters = self.counters();
            let inner = self.inner();
            let capture_calls = [Op::DequeueEvent, Op::Dequeue, Op::Queue, Op::Arm]
                .into_iter()
                .map(|op| inner.calls(op))
                .sum();
            Some(KernelCounts {
                epoll_waits: counters.epoll_waits,
                capture_calls,
                paint_ns: counters.paint_ns,
            })
        }

        fn find_media(&mut self) -> Result<(Self::Media, MediaInfo), String> {
            let media = self
                .open_media(Paced::MEDIA)
                .map_err(|error| error.to_string())?;
            let info = self.media_info(&media).map_err(|error| error.to_string())?;
            Ok((media, info))
        }

        fn platform(
            &self,
            catalog: &Catalog,
            _info: &MediaInfo,
        ) -> Result<PlatformDescription, String> {
            catalog
                .platform_for_pci(0x8086, 0x7d19)
                .cloned()
                .ok_or_else(|| "no platform file for PCI 8086:7d19".to_owned())
        }

        /// The DKMS build, unless the fake was asked for the kernel's own
        /// drivers (`--fake-stock-drivers`, or `--fake-stock-drivers-when`
        /// and its file exists now).
        fn check_dkms(&self, modules: &[&str]) -> Result<(), DriverRefusal> {
            let config = self.config();
            let stock = config.stock_drivers
                || config
                    .stock_drivers_when
                    .as_ref()
                    .is_some_and(|file| file.exists());
            match modules.first() {
                Some(module) if stock => Err(DriverRefusal::new(
                    module,
                    "the fake camera was asked for the kernel's own drivers",
                )),
                _ => Ok(()),
            }
        }

        /// Every module is loaded: with the DKMS build nothing changes,
        /// and with `--fake-stock-drivers` a sensor the graph shows with
        /// no bridge is refused too.
        fn module_loaded(&self, _module: &str) -> Result<bool, DriverRefusal> {
            Ok(true)
        }

        fn truth_of(&self, slot: usize) -> Option<(u64, ControlState)> {
            self.inner().buffer_truth(slot)
        }

        fn sim_calls(&self) -> Option<(u64, u64)> {
            self.inner().with_sim(|sim| {
                let counters = sim.truth().counters;
                (counters.calls, counters.slipped_calls)
            })
        }

        /// `light-steps`: x4 up on odd steps, /4 down on even ones, every
        /// [`LIGHT_STEP_FRAMES`] frames, [`LIGHT_STEPS`] steps.
        fn light_at(&self, k: u64) -> Option<f64> {
            if self.config().scenario != Scenario::LightSteps {
                return Some(1.0);
            }
            let step = k / LIGHT_STEP_FRAMES;
            Some(if step <= LIGHT_STEPS && step % 2 == 1 {
                4.0
            } else {
                1.0
            })
        }

        fn step_frames(&self) -> Option<u64> {
            (self.config().scenario == Scenario::LightSteps).then_some(LIGHT_STEP_FRAMES)
        }

        fn hot_pixels(&self) -> Option<Vec<(u32, u32)>> {
            Paced::hot_pixels(self)
                .map(|hot| hot.iter().map(|&(x, y)| (x as u32, y as u32)).collect())
        }

        fn stream_as(&mut self, sensor: &SensorDescription) {
            Paced::stream_as(self, sensor);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_choices_parse() {
        assert_eq!(parse_choice("virtual").ok(), Some(PipelineChoice::Virtual));
        assert_eq!(parse_choice("ipu6").ok(), Some(PipelineChoice::Ipu6));
        assert!(parse_choice("v4l2").is_err());
        #[cfg(feature = "fake-camera")]
        {
            assert_eq!(
                parse_choice("fake:steady").ok(),
                Some(PipelineChoice::Fake("steady".into()))
            );
            assert!(parse_choice("fake:sunny").is_err());
        }
        #[cfg(not(feature = "fake-camera"))]
        assert!(parse_choice("fake:steady").is_err());
    }

    #[test]
    fn the_built_in_files_load() {
        let catalog = DataFiles { dir: None }.catalog().unwrap();
        assert!(catalog.sensor("ov08x40").is_some());
        assert!(catalog.platform_for_pci(0x8086, 0x7d19).is_some());
    }

    /// Every sensor file of `data/sensors/` is compiled in, so a
    /// daemon run from the build tree, or with an older data folder, knows
    /// each shipped sensor; and the compiled-in list names no other.
    #[test]
    fn every_shipped_sensor_file_is_built_in() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/sensors");
        let mut on_disk: Vec<String> = std::fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(".yaml"))
            .map(|name| format!("sensors/{name}"))
            .collect();
        on_disk.sort();
        let mut built_in: Vec<String> = SHIPPED
            .iter()
            .map(|(name, _)| (*name).to_owned())
            .filter(|name| name.starts_with("sensors/"))
            .collect();
        built_in.sort();
        assert_eq!(built_in, on_disk);
        let catalog = DataFiles { dir: None }.catalog().unwrap();
        for name in &built_in {
            let stem = name
                .trim_start_matches("sensors/")
                .trim_end_matches(".yaml");
            assert!(catalog.sensor(stem).is_some(), "{name}");
        }
    }

    fn fresh(name: &str) -> PathBuf {
        let base = std::env::var_os("HYPRNUX_CAMERA_TEST_RUN_DIR")
            .map_or_else(std::env::temp_dir, PathBuf::from);
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let dir = base.join(format!("{name}-{}-{stamp}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn names(list: &[MeasuredSensor]) -> Vec<&str> {
        list.iter().map(|sensor| sensor.name().as_str()).collect()
    }

    #[test]
    fn the_built_in_measured_list_names_the_ov08x40() {
        let list = DataFiles { dir: None }.measured();
        assert!(measured::is_measured(&list, "ov08x40"));
        let empty = DataFiles {
            dir: Some(fresh("measured-no-file")),
        };
        assert_eq!(names(&empty.measured()), names(&list));
    }

    #[test]
    fn the_data_folders_measured_file_is_read_in_place_of_the_built_in_copy() {
        let dir = fresh("measured-file");
        std::fs::write(
            dir.join(MEASURED_FILE),
            "[ov02e10]\nlibcamera-product = \"ov02e10\"\ndate = \"2026-12-01\"\nevidence = \"e\"\n",
        )
        .unwrap();
        let list = DataFiles { dir: Some(dir) }.measured();
        assert_eq!(names(&list), ["ov02e10"]);
    }

    #[test]
    fn a_measured_file_that_is_wrong_or_too_big_gives_an_empty_list() {
        let wrong = fresh("measured-wrong");
        std::fs::write(wrong.join(MEASURED_FILE), "[ov08x40]\ndate = 3\n").unwrap();
        assert!(DataFiles { dir: Some(wrong) }.measured().is_empty());
        let big = fresh("measured-big");
        std::fs::write(
            big.join(MEASURED_FILE),
            vec![b'#'; measured::MAX_BYTES + 1000],
        )
        .unwrap();
        assert!(DataFiles { dir: Some(big) }.measured().is_empty());
        // A folder where the file should be is no file: the built-in copy.
        let folder = fresh("measured-folder");
        std::fs::create_dir_all(folder.join(MEASURED_FILE)).unwrap();
        let list = DataFiles { dir: Some(folder) }.measured();
        assert!(measured::is_measured(&list, "ov08x40"));
    }

    #[test]
    fn a_read_stops_one_byte_past_its_limit() {
        let dir = fresh("measured-bounded");
        let file = dir.join("big");
        std::fs::write(&file, vec![b'x'; 5000]).unwrap();
        assert_eq!(read_bounded(&file, 100).unwrap().len(), 101);
        assert_eq!(read_bounded(&file, 5000).unwrap().len(), 5000);
        assert!(read_bounded(&dir.join("missing"), 100).is_err());
    }
}
