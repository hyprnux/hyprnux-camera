//! What the daemon serves when the graph cannot say, and what it tells
//! clients and the `served` file about it. Pure rules and the
//! one read of `/sys`; the file itself is [`super::state_file`].
//!
//! - **The phantom**: the OV08X40 listed without the graph having been read.
//!   It exists only if the OV08X40 is in the measured list
//!   (`measured-sensors.toml`) and its driver is bound ([`keep_phantom`]).
//!   A daemon never lists a camera the project has not measured, and never
//!   one whose driver is not there.
//! - **The reason** ([`Why`]): how a graph read ended, typed from the
//!   graph's own refusal before it becomes a line of the journal.
//! - **The events** ([`changes`]): what a change of the camera served tells
//!   the clients that may list.

use std::path::Path;

use hyprnux_camera_stack_capture::graph::{GraphError, Problem};
use hyprnux_camera_stack_proto::{CameraChange, CameraChanged, CameraInfo};
use hyprnux_camera_stack_sensor::config;
use hyprnux_camera_stack_sensor::measured::{is_measured, MeasuredSensor};
use hyprnux_camera_stack_sensor::served_state::{Colour, Defaults, Reason, ServedState};
use hyprnux_camera_stack_sensor::units::Name;

use super::files;
use super::served::{Served, CAMERA_ID};

/// Why a read of the graph gave no camera to serve: the reason the `served`
/// file spells, and the sentence of the journal.
#[derive(Debug)]
pub(super) struct Why {
    pub reason: Reason,
    pub text: String,
}

impl Why {
    pub(super) fn new(reason: Reason, text: impl Into<String>) -> Why {
        Why {
            reason,
            text: text.into(),
        }
    }
}

impl From<&GraphError> for Why {
    fn from(error: &GraphError) -> Why {
        Why::new(reason_of(error), error.sentence())
    }
}

/// The reason a refusal of the graph walk stands for. Every variant is
/// named, so that a new one has to be placed here.
fn reason_of(error: &GraphError) -> Reason {
    match error {
        GraphError::Busy => Reason::Busy,
        GraphError::NoSensor { .. } => Reason::NoCamera,
        GraphError::Entity { problem, .. } => match problem {
            Problem::NoDataLink | Problem::LinkDisabled | Problem::NotEnabledAfter => {
                Reason::LinkOff
            }
            Problem::NoBridgeFile | Problem::NotCsi2 | Problem::BusCode => Reason::UnknownPart,
            Problem::TwoDataLinks
            | Problem::NotSource
            | Problem::NotSink
            | Problem::NoCaptureLink
            | Problem::NoInterface
            | Problem::NotCapture
            | Problem::TooManyRoutes => Reason::Unread,
        },
        GraphError::Size { .. } => Reason::UnknownPart,
        GraphError::Kernel(_)
        | GraphError::MediaVersion { .. }
        | GraphError::Format { .. }
        | GraphError::Changed { .. } => Reason::Unread,
    }
}

/// Whether the phantom OV08X40 is kept: the sensor is in the measured list
/// and its driver is bound. Neither alone is enough.
pub(super) fn keep_phantom(measured: &[MeasuredSensor], bound: bool) -> bool {
    bound && is_measured(measured, CAMERA_ID)
}

/// Whether `driver` is bound to a device on some bus under `root` (`/sys`):
/// `<root>/bus/<bus>/drivers/<driver>/` holds a symbolic link, other than
/// `module`, which the kernel puts there for each device the driver is
/// bound to. The folder alone is not proof: it exists as soon as the module
/// is loaded, with `bind`, `unbind`, `uevent` and the `module` link in it.
pub(super) fn driver_bound(root: &Path, driver: &str) -> bool {
    if driver.is_empty() || driver == "." || driver == ".." || driver.contains('/') {
        return false;
    }
    let Ok(buses) = std::fs::read_dir(root.join("bus")) else {
        return false;
    };
    buses
        .flatten()
        .any(|bus| bound_on(&bus.path().join("drivers").join(driver)))
}

/// Whether `folder` (a driver's folder on a bus) holds a device link.
fn bound_on(folder: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(folder) else {
        return false;
    };
    entries.flatten().any(|entry| {
        entry.file_type().is_ok_and(|kind| kind.is_symlink()) && entry.file_name() != "module"
    })
}

/// The events a change of the camera served is, for a client that may list:
/// Added, Removed (with the camera it had) or Changed; a different camera is
/// Removed then Added. The same info is no change.
pub(super) fn changes(
    before: Option<&CameraInfo>,
    after: Option<&CameraInfo>,
) -> Vec<CameraChanged> {
    let event = |change, camera: &CameraInfo| CameraChanged {
        change,
        camera: camera.clone(),
    };
    match (before, after) {
        (None, None) => Vec::new(),
        (None, Some(new)) => vec![event(CameraChange::Added, new)],
        (Some(old), None) => vec![event(CameraChange::Removed, old)],
        (Some(old), Some(new)) if old == new => Vec::new(),
        (Some(old), Some(new)) if old.id == new.id => vec![event(CameraChange::Changed, new)],
        (Some(old), Some(new)) => vec![
            event(CameraChange::Removed, old),
            event(CameraChange::Added, new),
        ],
    }
}

/// The `served` file's content for the camera served (`None`: no camera),
/// the reason of the last read, the colour source and the defaults of the
/// camera served. The sensor is named only when the graph was read: the
/// phantom has none. `digital` and `clamp` say only what is
/// known; nothing served knows neither. `quad` is a capacity of
/// the sensor served, known from the graph survey with no stream open: `yes`
/// when its layout has a pattern correction field; nothing served says
/// nothing, never `no`.
pub(super) fn state_of(
    served: Option<&Served>,
    reason: Reason,
    colour: Option<Colour>,
    defaults: Defaults,
    known: Known,
    pid: u32,
) -> ServedState {
    ServedState {
        serves: served.is_some(),
        reason,
        sensor: served
            .filter(|served| !served.phantom)
            .and_then(|served| Name::new(served.info.id.as_str()).ok()),
        colour: served.and(colour),
        quad: served.map(|served| served.packed.quad().is_some()),
        defaults: if served.is_some() {
            defaults
        } else {
            Defaults::Common
        },
        digital: served.and(known.digital),
        clamp: served.and(known.clamp),
        pid,
    }
}

/// What the daemon knows of the sensor and of the manual gain, for the two
/// optional lines of the `served` file. `None` is unknown.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Known {
    /// The sensor has a digital gain the stack can drive: taken when a
    /// stream opens (the graph survey makes no query); unknown before.
    pub(super) digital: Option<bool>,
    /// The manual gain asked for exceeds the sensor's bound: known only with
    /// an open stream.
    pub(super) clamp: Option<bool>,
}

/// `sensor` when a defaults file is in force for `sensor` under `data` (the
/// package's folder, `sensor-defaults/<sensor>.toml` holding at least one
/// good key: what the settings of a stream of this sensor read as their
/// sensor level), else `common`. Without a data folder there is no file.
pub(super) fn defaults_of(data: Option<&Path>, sensor: &str) -> Defaults {
    let in_force = data
        .and_then(|data| config::read_sensor_defaults(data, sensor))
        .is_some_and(|layer| !layer.is_empty());
    if in_force {
        Defaults::Sensor
    } else {
        Defaults::Common
    }
}

/// `file` when a calibration file exists for `sensor` (the override folder's
/// or the package's, the lookup a stream start makes), else `free`. Two
/// files for the sensor is not a file the stream could use: `free`.
pub(super) fn colour_of(data: Option<&Path>, config: &Path, sensor: &str) -> Colour {
    match files::calibration_file(data, config, sensor) {
        Ok(Some(_)) => Colour::File,
        Ok(None) | Err(_) => Colour::Free,
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    use hyprnux_camera_stack_capture::graph::{Field, Place};
    use hyprnux_camera_stack_capture::kernel::{Errno, KernelError, Op};
    use hyprnux_camera_stack_proto::{CameraId, CameraKind};
    use hyprnux_camera_stack_sensor::measured;

    use super::*;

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

    fn place() -> Place {
        Place {
            entity: "Intel IPU6 CSI2 4".to_owned(),
            pad: Some(1),
        }
    }

    fn entity(problem: Problem) -> GraphError {
        GraphError::Entity {
            place: place(),
            problem,
        }
    }

    fn reason(error: &GraphError) -> Reason {
        Why::from(error).reason
    }

    #[test]
    fn a_refusal_of_the_graph_walk_has_its_reason() {
        let cases = [
            (GraphError::Busy, Reason::Busy),
            (
                GraphError::NoSensor {
                    seen: "mono 5-0010".to_owned(),
                },
                Reason::NoCamera,
            ),
            (
                GraphError::Kernel(KernelError::new(Op::Topology, Errno::NOTTY)),
                Reason::Unread,
            ),
            (GraphError::MediaVersion { found: 0x30000 }, Reason::Unread),
            (
                GraphError::Format {
                    place: place(),
                    field: Field::Width,
                    want: 3856,
                    got: 1928,
                },
                Reason::Unread,
            ),
            (
                GraphError::Changed {
                    before: 1,
                    after: 2,
                },
                Reason::Unread,
            ),
            (
                GraphError::Size {
                    sensor: "ov08x40".to_owned(),
                    bridge: "intel-cvs".to_owned(),
                    w: 3856,
                    h: 2176,
                },
                Reason::UnknownPart,
            ),
        ];
        for (error, want) in cases {
            assert_eq!(reason(&error), want, "{error}");
        }
    }

    #[test]
    fn each_problem_of_an_entity_has_its_reason() {
        let cases = [
            (Problem::NoDataLink, Reason::LinkOff),
            (Problem::LinkDisabled, Reason::LinkOff),
            (Problem::NotEnabledAfter, Reason::LinkOff),
            (Problem::NoBridgeFile, Reason::UnknownPart),
            (Problem::NotCsi2, Reason::UnknownPart),
            (Problem::BusCode, Reason::UnknownPart),
            (Problem::TwoDataLinks, Reason::Unread),
            (Problem::NotSource, Reason::Unread),
            (Problem::NotSink, Reason::Unread),
            (Problem::NoCaptureLink, Reason::Unread),
            (Problem::NoInterface, Reason::Unread),
            (Problem::NotCapture, Reason::Unread),
            (Problem::TooManyRoutes, Reason::Unread),
        ];
        for (problem, want) in cases {
            assert_eq!(reason(&entity(problem)), want, "{problem}");
        }
    }

    #[test]
    fn the_sentence_of_the_journal_is_the_refusal_s_own() {
        let error = entity(Problem::LinkDisabled);
        let text = Why::from(&error).text;
        assert_eq!(text, error.sentence());
        assert!(text.contains("Intel IPU6 CSI2 4"), "{text}");
        // The refusal's own text is in it, unchanged.
        assert!(text.contains(&error.to_string()), "{text}");
    }

    #[test]
    fn every_refusal_has_a_reason_and_a_sentence() {
        let problems = [
            Problem::NoDataLink,
            Problem::TwoDataLinks,
            Problem::LinkDisabled,
            Problem::NotSource,
            Problem::NotSink,
            Problem::NotCsi2,
            Problem::NoCaptureLink,
            Problem::NoInterface,
            Problem::NoBridgeFile,
            Problem::NotCapture,
            Problem::BusCode,
            Problem::TooManyRoutes,
            Problem::NotEnabledAfter,
        ];
        let mut errors = vec![
            GraphError::Busy,
            GraphError::NoSensor {
                seen: "mono 5-0010".to_owned(),
            },
            GraphError::Kernel(KernelError::new(Op::Topology, Errno::NOTTY)),
            GraphError::MediaVersion { found: 0x30000 },
            GraphError::Format {
                place: place(),
                field: Field::Width,
                want: 3856,
                got: 1928,
            },
            GraphError::Changed {
                before: 1,
                after: 2,
            },
            GraphError::Size {
                sensor: "ov08x40".to_owned(),
                bridge: "intel-cvs".to_owned(),
                w: 3856,
                h: 2176,
            },
        ];
        errors.extend(problems.into_iter().map(entity));
        for error in &errors {
            let why = Why::from(error);
            // One line, in plain words, that holds the refusal's text.
            assert!(!why.text.is_empty() && !why.text.contains('\n'), "{error}");
            assert!(why.text.contains(&error.to_string()), "{}", why.text);
            assert!(
                why.text.len() > error.to_string().len() + 20,
                "{}",
                why.text
            );
            assert_eq!(why.reason, reason_of(error), "{error}");
        }
    }

    /// The tree the kernel shows for a loaded driver: its folder with
    /// `bind`, `unbind`, `uevent` and the `module` link, and, when `bound`,
    /// the link to the device it is bound to.
    fn tree(name: &str, bus: &str, driver: &str, bound: bool) -> PathBuf {
        let root = fresh(name);
        let folder = root.join("bus").join(bus).join("drivers").join(driver);
        std::fs::create_dir_all(&folder).unwrap();
        for file in ["bind", "unbind", "uevent"] {
            std::fs::write(folder.join(file), "").unwrap();
        }
        symlink("../../../../module/ov08x40", folder.join("module")).unwrap();
        if bound {
            let device = "../../../../devices/i2c-OVTI08F4:00";
            symlink(device, folder.join("i2c-OVTI08F4:00")).unwrap();
        }
        root
    }

    #[test]
    fn a_driver_bound_to_a_device_is_bound() {
        let root = tree("state-bound", "i2c", "ov08x40", true);
        assert!(driver_bound(&root, "ov08x40"));
    }

    #[test]
    fn a_driver_that_is_loaded_but_bound_to_nothing_is_not_bound() {
        let root = tree("state-unbound", "i2c", "ov08x40", false);
        assert!(root.join("bus/i2c/drivers/ov08x40/bind").is_file());
        assert!(root.join("bus/i2c/drivers/ov08x40/module").is_symlink());
        assert!(!driver_bound(&root, "ov08x40"));
    }

    #[test]
    fn the_bus_does_not_matter_and_the_driver_name_does() {
        let root = tree("state-other-bus", "platform", "ov08x40", true);
        assert!(driver_bound(&root, "ov08x40"));
        assert!(!driver_bound(&root, "ov02e10"));
        let other = tree("state-other-driver", "i2c", "ov02e10", true);
        assert!(!driver_bound(&other, "ov08x40"));
        assert!(driver_bound(&other, "ov02e10"));
    }

    #[test]
    fn no_tree_and_no_name_give_no_driver() {
        let empty = fresh("state-empty");
        assert!(!driver_bound(&empty, "ov08x40"));
        assert!(!driver_bound(&empty.join("missing"), "ov08x40"));
        let root = tree("state-names", "i2c", "ov08x40", true);
        for name in ["", ".", "..", "../drivers/ov08x40", "i2c/drivers/ov08x40"] {
            assert!(!driver_bound(&root, name), "{name:?}");
        }
    }

    fn list(text: &str) -> Vec<MeasuredSensor> {
        measured::parse(text.as_bytes()).unwrap()
    }

    const OV08X40: &str =
        "[ov08x40]\nlibcamera-product = \"ov08x40\"\ndate = \"2026-11-19\"\nevidence = \"e\"\n";
    const OV02E10: &str =
        "[ov02e10]\nlibcamera-product = \"ov02e10\"\ndate = \"2026-12-01\"\nevidence = \"e\"\n";

    #[test]
    fn the_phantom_needs_a_measured_sensor_and_a_bound_driver() {
        let measured = list(OV08X40);
        let others = list(OV02E10);
        let empty = list("");
        assert!(keep_phantom(&measured, true));
        assert!(!keep_phantom(&measured, false));
        assert!(!keep_phantom(&others, true));
        assert!(!keep_phantom(&empty, true));
        assert!(!keep_phantom(&empty, false));
    }

    /// A camera the driver guard refused serves nothing and the file says
    /// `stock-driver`; the reason is the guard's, not a graph's.
    #[test]
    fn a_camera_the_guard_refused_serves_nothing_and_says_stock_driver() {
        let state = state_of(
            None,
            Reason::StockDriver,
            None,
            Defaults::Common,
            Known::default(),
            7,
        );
        assert!(!state.serves);
        assert_eq!(state.sensor, None);
        assert_eq!(Reason::StockDriver.word(), "stock-driver");
        assert!(state.render().contains("reason=stock-driver\n"));
        let back = ServedState::parse(state.render().as_bytes()).unwrap();
        assert_eq!(back.reason, Reason::StockDriver);
        // No graph refusal stands for it: the guard alone gives the reason.
        assert_ne!(reason_of(&GraphError::Busy), Reason::StockDriver);
    }

    #[test]
    fn the_shipped_list_measures_the_ov08x40() {
        let shipped = list(include_str!("../../../../data/measured-sensors.toml"));
        assert!(keep_phantom(&shipped, true));
        assert!(!keep_phantom(&shipped, false));
    }

    fn camera(id: &str) -> CameraInfo {
        let mut info = Served::ov08x40().unwrap().info;
        info.id = CameraId::new(id).unwrap();
        info
    }

    #[test]
    fn a_camera_that_appears_is_added_and_one_that_goes_is_removed_with_its_info() {
        let info = camera("ov08x40");
        let added = changes(None, Some(&info));
        assert_eq!(added.len(), 1);
        assert_eq!(added[0].change, CameraChange::Added);
        assert_eq!(added[0].camera, info);
        let removed = changes(Some(&info), None);
        assert_eq!(removed.len(), 1);
        assert_eq!(removed[0].change, CameraChange::Removed);
        assert_eq!(removed[0].camera, info);
        assert!(changes(None, None).is_empty());
    }

    #[test]
    fn the_same_info_is_no_change_and_a_new_info_under_the_same_id_is_changed() {
        let info = camera("ov08x40");
        assert!(changes(Some(&info), Some(&info.clone())).is_empty());
        let mut infrared = info.clone();
        infrared.kind = CameraKind::Infrared;
        let changed = changes(Some(&info), Some(&infrared));
        assert_eq!(changed.len(), 1);
        assert_eq!(changed[0].change, CameraChange::Changed);
        assert_eq!(changed[0].camera, infrared);
    }

    #[test]
    fn another_camera_is_the_old_one_removed_then_the_new_one_added() {
        let (old, new) = (camera("ov08x40"), camera("ov02e10"));
        let events = changes(Some(&old), Some(&new));
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].change, CameraChange::Removed);
        assert_eq!(events[0].camera, old);
        assert_eq!(events[1].change, CameraChange::Added);
        assert_eq!(events[1].camera, new);
    }

    #[test]
    fn the_phantom_has_no_sensor_in_the_state_and_a_read_camera_has() {
        let phantom = Served::ov08x40().unwrap();
        assert!(phantom.phantom);
        let state = state_of(
            Some(&phantom),
            Reason::Unread,
            Some(Colour::Free),
            Defaults::Common,
            Known::default(),
            77,
        );
        assert!(state.serves);
        assert_eq!(state.reason, Reason::Unread);
        assert_eq!(state.sensor, None);
        assert_eq!(state.colour, Some(Colour::Free));
        assert_eq!(state.defaults, Defaults::Common);
        assert_eq!(state.pid, 77);
        let read = Served {
            phantom: false,
            ..phantom
        };
        let state = state_of(
            Some(&read),
            Reason::Ok,
            Some(Colour::File),
            Defaults::Sensor,
            Known {
                digital: Some(true),
                clamp: Some(false),
            },
            77,
        );
        assert_eq!(state.digital, Some(true));
        assert_eq!(state.clamp, Some(false));
        assert_eq!(state.sensor.as_ref().map(Name::as_str), Some("ov08x40"));
        assert_eq!(state.colour, Some(Colour::File));
        assert_eq!(state.defaults, Defaults::Sensor);
    }

    #[test]
    fn state_of_says_quad_from_the_layout() {
        let known = Known::default();
        let quad_of = |served: Option<&Served>| {
            state_of(
                served,
                Reason::Ok,
                Some(Colour::Free),
                Defaults::Common,
                known,
                1,
            )
            .quad
        };
        // The phantom is the OV08X40, whose layout has a correction field.
        let phantom = Served::ov08x40().unwrap();
        assert_eq!(quad_of(Some(&phantom)), Some(true));
        // A sensor without a field says no.
        let catalog = crate::pipeline::DataFiles { dir: None }.catalog().unwrap();
        let sensor = catalog.sensor("ov02e10").unwrap();
        let mode = catalog
            .modes_of("ov02e10", None)
            .max_by_key(|m| u64::from(m.size().w()) * u64::from(m.size().h()))
            .unwrap();
        let plain = Served::of(sensor, mode).unwrap();
        assert_eq!(quad_of(Some(&plain)), Some(false));
        // Nothing served: unknown, never no.
        assert_eq!(quad_of(None), None);
    }

    #[test]
    fn nothing_served_has_no_sensor_and_no_colour_whatever_the_reason() {
        let state = state_of(
            None,
            Reason::NoCamera,
            Some(Colour::File),
            Defaults::Sensor,
            Known {
                digital: Some(true),
                clamp: Some(true),
            },
            5,
        );
        assert!(!state.serves);
        assert_eq!(state.digital, None);
        assert_eq!(state.clamp, None);
        assert_eq!(state.reason, Reason::NoCamera);
        assert_eq!(state.sensor, None);
        assert_eq!(state.colour, None);
        assert_eq!(state.defaults, Defaults::Common);
    }

    #[test]
    fn the_defaults_are_the_sensors_when_a_file_with_a_good_key_is_in_force() {
        let data = fresh("state-defaults-data");
        assert_eq!(defaults_of(Some(&data), "ov02e10"), Defaults::Common);
        assert_eq!(defaults_of(None, "ov02e10"), Defaults::Common);
        let folder = data.join("sensor-defaults");
        std::fs::create_dir_all(&folder).unwrap();
        std::fs::write(folder.join("ov02e10.toml"), "gamma = 2.7\n").unwrap();
        assert_eq!(defaults_of(Some(&data), "ov02e10"), Defaults::Sensor);
        // Another sensor, a name that is no sensor name: the common defaults.
        assert_eq!(defaults_of(Some(&data), "ov08x40"), Defaults::Common);
        assert_eq!(defaults_of(Some(&data), "../ov02e10"), Defaults::Common);
        // A file with no good key is no file in force.
        std::fs::write(folder.join("hi556.toml"), "exposure = 5000\n").unwrap();
        assert_eq!(defaults_of(Some(&data), "hi556"), Defaults::Common);
        std::fs::write(folder.join("xx2000.toml"), "").unwrap();
        assert_eq!(defaults_of(Some(&data), "xx2000"), Defaults::Common);
    }

    #[test]
    fn the_colour_is_a_file_when_a_calibration_file_exists() {
        let (data, config) = (fresh("state-colour-data"), fresh("state-colour-config"));
        assert_eq!(colour_of(Some(&data), &config, "ov08x40"), Colour::Free);
        assert_eq!(colour_of(None, &config, "ov08x40"), Colour::Free);
        let calibration = data.join("calibration");
        std::fs::create_dir_all(&calibration).unwrap();
        std::fs::write(calibration.join("ov08x40.sample.calib.yaml"), "").unwrap();
        assert_eq!(colour_of(Some(&data), &config, "ov08x40"), Colour::File);
        assert_eq!(colour_of(Some(&data), &config, "ov02e10"), Colour::Free);
        // Two files in one folder is no file the stream could use.
        let twice = config.join("calibration");
        std::fs::create_dir_all(&twice).unwrap();
        for name in ["ov08x40.a.calib.yaml", "ov08x40.b.calib.yaml"] {
            std::fs::write(twice.join(name), "").unwrap();
        }
        assert_eq!(colour_of(Some(&data), &config, "ov08x40"), Colour::Free);
    }
}
