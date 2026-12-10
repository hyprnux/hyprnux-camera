//! The driver guard: no sensor is served through a bridge whose drivers must
//! be the DKMS build while the modules loaded are the kernel's own.
//!
//! A bridge file's `dkms` key names the modules concerned (the Intel CVS:
//! `intel_cvs` and `ov08x40`; with the kernel's own builds the camera
//! light would not turn on). For a sensor the guard asks about the bridge's
//! own driver and the sensor's, and about no other module of the list. A
//! bridge with no `dkms` key asks nothing. A bridge file holds a sensor in
//! one of two cases, and the modules asked are the same in both:
//!
//! - **crossed**: the path the graph shows goes through the entity the file
//!   names, for any sensor: one the file lists, one it does not, one with a
//!   file of its own or described from its driver only;
//! - **present**: the sensor is one of the file's `dkms` names and the
//!   bridge's driver is loaded on the machine, whether the graph shows the
//!   bridge or not (a sensor straight on the receiver, or behind an entity
//!   no file names, as when the kernel's driver names the bridge another way
//!   or fails to register it). A machine that has not loaded the driver has
//!   not the chip, and nothing is asked of it.
//!
//! The question is the kernel seam's (`CameraKernel::check_dkms` and
//! `CameraKernel::module_loaded`); any doubt it has is a refusal, and a
//! refusal is [`Reason::StockDriver`].
//!
//! The files are the data folder's and the compiled-in ones, both: a data
//! folder (`--data-dir`) cannot lift what the shipped files ask for.
//!
//! The guard stands at each point that serves a sensor or starts a stream:
//! the survey (`CameraDaemon::discover`), the start before the graph is
//! configured, and the phantom camera.

use hyprnux_camera_stack_sensor::description::BridgeDescription;
use hyprnux_camera_stack_sensor::served_state::Reason;
use hyprnux_camera_stack_sensor::Catalog;

use super::state::Why;
use crate::modules::DriverRefusal;
use crate::pipeline::DataFiles;

/// What the guard says in a refusal, after what is wrong.
const ADVICE: &str = "the camera light would not turn on. Update the system, then restart.";

/// The compiled-in files, to hold alongside the data folder's. They load
/// (a test says so); if they ever did not, the drivers could not be
/// checked.
pub(super) fn built_in() -> Result<Catalog, Why> {
    DataFiles { dir: None }.catalog().map_err(|error| {
        Why::new(
            Reason::Unread,
            format!(
                "the built-in data files cannot be loaded ({error}), so the drivers behind the bridge cannot be checked"
            ),
        )
    })
}

/// What the journal says when `sensor` is refused behind the bridge the
/// graph shows.
fn refused_behind(sensor: &str, bridge: &BridgeDescription, refusal: &DriverRefusal) -> Why {
    Why::new(
        Reason::StockDriver,
        format!(
            "{sensor} behind {}: refused, {refusal}; {ADVICE}",
            bridge.entity()
        ),
    )
}

/// What the journal says when `sensor` is refused with no bridge in the
/// graph, the bridge's driver being loaded.
fn refused_without(sensor: &str, bridge: &BridgeDescription, refusal: &DriverRefusal) -> Why {
    Why::new(
        Reason::StockDriver,
        format!(
            "{sensor}: refused, {} is loaded and {refusal}; {ADVICE}",
            bridge.driver()
        ),
    )
}

/// What the journal says when whether the bridge's driver is loaded cannot
/// be told.
fn refused_unknown(sensor: &str, bridge: &BridgeDescription, refusal: &DriverRefusal) -> Why {
    Why::new(
        Reason::StockDriver,
        format!(
            "{sensor}: refused, cannot tell whether {} is loaded ({}); {ADVICE}",
            bridge.driver(),
            refusal.why
        ),
    )
}

/// One bridge file held to `sensor`: when the path `crossed` the entity the
/// file names, or when the bridge is present (the sensor is named in the
/// file's `dkms` and the bridge's driver is loaded),
/// the modules it asks for are all DKMS builds according to `check`.
fn check_bridge(
    check: &impl Fn(&[&str]) -> Result<(), DriverRefusal>,
    loaded: &impl Fn(&str) -> Result<bool, DriverRefusal>,
    bridge: &BridgeDescription,
    sensor: &str,
    crossed: bool,
) -> Result<(), Why> {
    let modules: Vec<&str> = bridge
        .dkms_required(sensor)
        .into_iter()
        .map(|module| module.as_str())
        .collect();
    if modules.is_empty() {
        return Ok(());
    }
    if crossed {
        return check(&modules).map_err(|refusal| refused_behind(sensor, bridge, &refusal));
    }
    if !bridge.dkms_names(sensor) {
        return Ok(());
    }
    match loaded(bridge.driver().as_str()) {
        Ok(false) => Ok(()),
        Ok(true) => check(&modules).map_err(|refusal| refused_without(sensor, bridge, &refusal)),
        Err(refusal) => Err(refused_unknown(sensor, bridge, &refusal)),
    }
}

/// A sensor read in the graph: `sensor` is its description's name (a sensor
/// described from its driver, with no file, has its driver's name) and
/// `entity` the name of the entity the path crosses between the sensor and
/// the receiver (`None`: no bridge). Every bridge file of `catalogs` is held
/// to it, as crossed when the file names that entity and as present
/// otherwise. Whether the file lists the sensor in its `allow` list, or the
/// sensor has a file of its own, makes no difference: the modes the bridge
/// passes are not what the guard asks about, the drivers are.
pub(super) fn check_served(
    check: impl Fn(&[&str]) -> Result<(), DriverRefusal>,
    loaded: impl Fn(&str) -> Result<bool, DriverRefusal>,
    catalogs: &[&Catalog],
    sensor: &str,
    entity: Option<&str>,
) -> Result<(), Why> {
    catalogs
        .iter()
        .copied()
        .flat_map(Catalog::bridges)
        .try_for_each(|bridge| {
            let crossed = entity.is_some_and(|name| bridge.entity().as_str() == name);
            check_bridge(&check, &loaded, bridge, sensor, crossed)
        })
}

/// The phantom `sensor`, listed with no graph read: no path is known, so
/// every bridge file of `catalogs` is held to it as present.
pub(super) fn check_phantom(
    check: impl Fn(&[&str]) -> Result<(), DriverRefusal>,
    loaded: impl Fn(&str) -> Result<bool, DriverRefusal>,
    catalogs: &[&Catalog],
    sensor: &str,
) -> Result<(), Why> {
    catalogs
        .iter()
        .copied()
        .flat_map(Catalog::bridges)
        .try_for_each(|bridge| check_bridge(&check, &loaded, bridge, sensor, false))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::path::Path;

    use super::*;

    const BRIDGE: &str = include_str!("../../../../data/bridges/intel-cvs.yaml");
    const OTHER_BRIDGE: &str = "schema: hyprnux-camera-bridge/1\n\
        bridge: {name: other, driver: other_drv, entity: \"Other\"}\n\
        dkms: [other_drv, ov08x40]\n\
        allow:\n  - {sensor: ov02e10, sizes: [{w: 1928, h: 1088}]}\n";

    fn catalog_of(bridge: &str) -> Catalog {
        let mut catalog = Catalog::new();
        catalog
            .load_bridge(Path::new("intel-cvs.yaml"), bridge.as_bytes())
            .unwrap();
        catalog
    }

    /// The shipped bridge file without its `dkms` line.
    fn without_the_key() -> String {
        BRIDGE
            .lines()
            .filter(|line| !line.starts_with("dkms:"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// A kernel whose modules are all the kernel's own; it records what it
    /// was asked.
    fn stock(asked: &RefCell<Vec<String>>) -> impl Fn(&[&str]) -> Result<(), DriverRefusal> + '_ {
        move |modules| {
            asked
                .borrow_mut()
                .extend(modules.iter().map(|module| (*module).to_owned()));
            Err(DriverRefusal::new(modules[0], "taint \"\" without O"))
        }
    }

    fn dkms(_: &[&str]) -> Result<(), DriverRefusal> {
        Ok(())
    }

    /// Every module is loaded.
    fn all_loaded(_: &str) -> Result<bool, DriverRefusal> {
        Ok(true)
    }

    /// No module is loaded: a machine without the chip.
    fn none_loaded(_: &str) -> Result<bool, DriverRefusal> {
        Ok(false)
    }

    /// Whether a module is loaded cannot be read.
    fn unreadable(module: &str) -> Result<bool, DriverRefusal> {
        Err(DriverRefusal::new(
            module,
            "/sys/module: Input/output error",
        ))
    }

    #[test]
    fn the_built_in_files_load_and_hold_the_shipped_bridge() {
        let built_in = built_in().unwrap();
        let bridge = built_in.bridge("intel-cvs").unwrap();
        assert_eq!(
            bridge.dkms_required("ov08x40").len(),
            2,
            "the shipped file asks for both modules"
        );
    }

    #[test]
    fn the_ov08x40_behind_the_cvs_needs_both_modules() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let why = check_served(
            stock(&asked),
            none_loaded,
            &[&shipped],
            "ov08x40",
            Some("Intel CVS"),
        )
        .unwrap_err();
        // The bridge is in the graph: it is asked whether or not its driver
        // is loaded.
        assert_eq!(*asked.borrow(), ["intel_cvs", "ov08x40"]);
        assert_eq!(why.reason, Reason::StockDriver);
        assert_eq!(why.reason.word(), "stock-driver");
        assert_eq!(
            why.text,
            "ov08x40 behind Intel CVS: refused, intel_cvs is not the DKMS build (taint \"\" without O); the camera light would not turn on. Update the system, then restart."
        );
        let ok = check_served(dkms, all_loaded, &[&shipped], "ov08x40", Some("Intel CVS"));
        assert!(ok.is_ok());
    }

    #[test]
    fn another_sensor_behind_the_cvs_needs_the_bridge_driver_alone() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let why = check_served(
            stock(&asked),
            all_loaded,
            &[&shipped],
            "ov02e10",
            Some("Intel CVS"),
        )
        .unwrap_err();
        assert_eq!(*asked.borrow(), ["intel_cvs"]);
        assert_eq!(why.reason, Reason::StockDriver);
    }

    #[test]
    fn a_bridge_without_the_key_needs_nothing() {
        let bare = catalog_of(&without_the_key());
        let asked = RefCell::new(Vec::new());
        // Crossed, present, or the phantom: no key, no question.
        let crossed = check_served(
            stock(&asked),
            all_loaded,
            &[&bare],
            "ov08x40",
            Some("Intel CVS"),
        );
        assert!(crossed.is_ok());
        let present = check_served(stock(&asked), all_loaded, &[&bare], "ov08x40", None);
        assert!(present.is_ok());
        assert!(check_phantom(stock(&asked), all_loaded, &[&bare], "ov08x40").is_ok());
        assert!(asked.borrow().is_empty());
    }

    #[test]
    fn a_data_folder_cannot_lift_what_the_shipped_files_ask_for() {
        let bare = catalog_of(&without_the_key());
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let why = check_served(
            stock(&asked),
            all_loaded,
            &[&bare, &shipped],
            "ov08x40",
            Some("Intel CVS"),
        )
        .unwrap_err();
        assert_eq!(why.reason, Reason::StockDriver);
        assert_eq!(*asked.borrow(), ["intel_cvs", "ov08x40"]);
        let phantom = check_phantom(stock(&asked), all_loaded, &[&bare, &shipped], "ov08x40");
        assert!(phantom.is_err());
    }

    /// A sensor no bridge file lists, or that only its driver describes (its
    /// name is then its driver's), behind the entity the file names: the
    /// bridge's driver is asked, as for any sensor behind it.
    #[test]
    fn an_unknown_sensor_behind_the_cvs_needs_the_bridge_driver() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let why = check_served(
            stock(&asked),
            none_loaded,
            &[&shipped],
            "xx2100",
            Some("Intel CVS"),
        )
        .unwrap_err();
        assert_eq!(*asked.borrow(), ["intel_cvs"]);
        assert_eq!(why.reason, Reason::StockDriver);
        assert_eq!(
            why.text,
            "xx2100 behind Intel CVS: refused, intel_cvs is not the DKMS build (taint \"\" without O); the camera light would not turn on. Update the system, then restart."
        );
        let ok = check_served(dkms, none_loaded, &[&shipped], "xx2100", Some("Intel CVS"));
        assert!(ok.is_ok());
        // The OV08X40 described from its driver alone has its name: both
        // modules are asked.
        asked.borrow_mut().clear();
        let ov08x40 = check_served(
            stock(&asked),
            none_loaded,
            &[&shipped],
            "ov08x40",
            Some("Intel CVS"),
        );
        assert!(ov08x40.is_err());
        assert_eq!(*asked.borrow(), ["intel_cvs", "ov08x40"]);
    }

    /// An entity no bridge file names is not crossed: a sensor no file names
    /// is asked nothing, one a file names is asked as present, and with no
    /// file at all nothing is asked.
    #[test]
    fn an_entity_no_file_names_is_not_a_bridge_the_guard_knows() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let unknown = check_served(
            stock(&asked),
            all_loaded,
            &[&shipped],
            "xx2100",
            Some("Gone"),
        );
        assert!(unknown.is_ok());
        assert!(asked.borrow().is_empty());
        let why = check_served(
            stock(&asked),
            all_loaded,
            &[&shipped],
            "ov08x40",
            Some("Gone"),
        )
        .unwrap_err();
        assert_eq!(
            why.text,
            "ov08x40: refused, intel_cvs is loaded and intel_cvs is not the DKMS build (taint \"\" without O); the camera light would not turn on. Update the system, then restart."
        );
        let none: [&Catalog; 0] = [];
        let held = check_served(
            stock(&asked),
            all_loaded,
            &none,
            "ov08x40",
            Some("Intel CVS"),
        );
        assert!(held.is_ok());
    }

    /// The sensor `dkms` names, the graph showing no bridge (straight on the
    /// receiver, or behind an entity no file names: the path crosses no
    /// entity a file names either way), the bridge's driver loaded: both
    /// modules are asked.
    #[test]
    fn a_dkms_sensor_with_no_bridge_in_the_path_and_the_driver_loaded_needs_both_modules() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let why =
            check_served(stock(&asked), all_loaded, &[&shipped], "ov08x40", None).unwrap_err();
        assert_eq!(*asked.borrow(), ["intel_cvs", "ov08x40"]);
        assert_eq!(why.reason, Reason::StockDriver);
        assert_eq!(
            why.text,
            "ov08x40: refused, intel_cvs is loaded and intel_cvs is not the DKMS build (taint \"\" without O); the camera light would not turn on. Update the system, then restart."
        );
        // The same with the DKMS builds loaded: served.
        assert!(check_served(dkms, all_loaded, &[&shipped], "ov08x40", None).is_ok());
        // The refusal of the second module is the one named.
        let second = |modules: &[&str]| match modules {
            [.., last] if *last == "ov08x40" => Err(DriverRefusal::new(last, "taint \"\"")),
            _ => Ok(()),
        };
        let why = check_served(second, all_loaded, &[&shipped], "ov08x40", None).unwrap_err();
        assert!(
            why.text.starts_with(
                "ov08x40: refused, intel_cvs is loaded and ov08x40 is not the DKMS build"
            ),
            "{}",
            why.text
        );
    }

    /// The machine has not the chip: the bridge's driver is not loaded, the
    /// graph shows no bridge, and nothing is asked.
    #[test]
    fn a_dkms_sensor_with_no_bridge_and_the_driver_not_loaded_needs_nothing() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let served = check_served(stock(&asked), none_loaded, &[&shipped], "ov08x40", None);
        assert!(served.is_ok());
        assert!(asked.borrow().is_empty());
        // Only the bridge's driver is asked about: the sensor's own module
        // loaded alone is no reason.
        let sensor_alone = |module: &str| Ok(module == "ov08x40");
        let served = check_served(stock(&asked), sensor_alone, &[&shipped], "ov08x40", None);
        assert!(served.is_ok());
        assert!(asked.borrow().is_empty());
    }

    /// A sensor the file does not name is held only when the path crosses
    /// the bridge; with no bridge in the path the loaded driver is no reason.
    #[test]
    fn another_sensor_with_no_bridge_in_the_path_needs_nothing() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let served = check_served(stock(&asked), all_loaded, &[&shipped], "ov02e10", None);
        assert!(served.is_ok());
        assert!(asked.borrow().is_empty());
    }

    /// Whether the driver is loaded cannot be read: nothing says it is not,
    /// so the sensor is refused, whatever `check` would say.
    #[test]
    fn a_failed_read_of_the_loaded_driver_refuses() {
        let shipped = catalog_of(BRIDGE);
        let why = check_served(dkms, unreadable, &[&shipped], "ov08x40", None).unwrap_err();
        assert_eq!(why.reason, Reason::StockDriver);
        assert_eq!(
            why.text,
            "ov08x40: refused, cannot tell whether intel_cvs is loaded (/sys/module: Input/output error); the camera light would not turn on. Update the system, then restart."
        );
        let phantom = check_phantom(dkms, unreadable, &[&shipped], "ov08x40").unwrap_err();
        assert_eq!(phantom.reason, Reason::StockDriver);
        // A sensor the file does not name never asks, so a failed read does
        // not refuse it.
        assert!(check_served(dkms, unreadable, &[&shipped], "ov02e10", None).is_ok());
        // Crossing the bridge needs no read at all.
        let crossed = check_served(dkms, unreadable, &[&shipped], "ov08x40", Some("Intel CVS"));
        assert!(crossed.is_ok());
    }

    #[test]
    fn the_phantom_is_held_to_each_bridge_that_names_it_when_the_driver_is_loaded() {
        let shipped = catalog_of(BRIDGE);
        let asked = RefCell::new(Vec::new());
        let why = check_phantom(stock(&asked), all_loaded, &[&shipped], "ov08x40").unwrap_err();
        assert_eq!(*asked.borrow(), ["intel_cvs", "ov08x40"]);
        assert_eq!(why.reason, Reason::StockDriver);
        assert!(check_phantom(dkms, all_loaded, &[&shipped], "ov08x40").is_ok());
        // The driver not loaded: no chip, the phantom stands as before.
        asked.borrow_mut().clear();
        assert!(check_phantom(stock(&asked), none_loaded, &[&shipped], "ov08x40").is_ok());
        assert!(asked.borrow().is_empty());
        // A sensor no bridge names is held to none.
        assert!(check_phantom(stock(&asked), all_loaded, &[&shipped], "hi556").is_ok());
        assert!(asked.borrow().is_empty());
        // Another bridge that names it is held to its own driver, loaded or
        // not on its own.
        let mut both = shipped.clone();
        both.load_bridge(Path::new("other.yaml"), OTHER_BRIDGE.as_bytes())
            .unwrap();
        let other_is_stock = |modules: &[&str]| {
            if modules.contains(&"other_drv") {
                Err(DriverRefusal::new("other_drv", "x"))
            } else {
                Ok(())
            }
        };
        let only_cvs = |module: &str| Ok(module == "intel_cvs");
        let only_other = |module: &str| Ok(module == "other_drv");
        assert!(check_phantom(other_is_stock, only_cvs, &[&both], "ov08x40").is_ok());
        assert!(check_phantom(other_is_stock, only_other, &[&both], "ov08x40").is_err());
        assert!(check_phantom(other_is_stock, all_loaded, &[&both], "ov08x40").is_err());
    }
}
