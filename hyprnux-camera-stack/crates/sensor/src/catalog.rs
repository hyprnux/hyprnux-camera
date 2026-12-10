//! The active set of sensor, bridge and platform descriptions. A file replaces its
//! namesake whole or not at all: a refused file leaves the last good set
//! active, field for field. Watching the files is the daemon's job; it hands
//! the bytes here.

use std::path::Path;

use crate::description::{BridgeDescription, DataError, Mode, SensorDescription};
use crate::platform::PlatformDescription;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Catalog {
    sensors: Vec<SensorDescription>,
    bridges: Vec<BridgeDescription>,
    platforms: Vec<PlatformDescription>,
}

impl Catalog {
    pub fn new() -> Catalog {
        Catalog::default()
    }

    /// Validates a sensor file and makes it the active description of its
    /// sensor; on error nothing changes.
    pub fn load_sensor(
        &mut self,
        file: &Path,
        bytes: &[u8],
    ) -> Result<&SensorDescription, DataError> {
        let new = SensorDescription::from_yaml(file, bytes)?;
        let at = match self.sensors.iter().position(|s| s.name() == new.name()) {
            Some(i) => {
                self.sensors[i] = new;
                i
            }
            None => {
                self.sensors.push(new);
                self.sensors.len() - 1
            }
        };
        Ok(&self.sensors[at])
    }

    /// Validates a bridge file and makes it the active description of its
    /// bridge; on error nothing changes.
    pub fn load_bridge(
        &mut self,
        file: &Path,
        bytes: &[u8],
    ) -> Result<&BridgeDescription, DataError> {
        let new = BridgeDescription::from_yaml(file, bytes)?;
        let at = match self.bridges.iter().position(|b| b.name() == new.name()) {
            Some(i) => {
                self.bridges[i] = new;
                i
            }
            None => {
                self.bridges.push(new);
                self.bridges.len() - 1
            }
        };
        Ok(&self.bridges[at])
    }

    /// Validates a platform file and makes it the active description of its
    /// platform; on error nothing changes.
    pub fn load_platform(
        &mut self,
        file: &Path,
        bytes: &[u8],
    ) -> Result<&PlatformDescription, DataError> {
        let new = PlatformDescription::from_yaml(file, bytes)?;
        let at = match self.platforms.iter().position(|p| p.name() == new.name()) {
            Some(i) => {
                self.platforms[i] = new;
                i
            }
            None => {
                self.platforms.push(new);
                self.platforms.len() - 1
            }
        };
        Ok(&self.platforms[at])
    }

    /// The platform description named `name` (`ipu6`).
    pub fn platform(&self, name: &str) -> Option<&PlatformDescription> {
        self.platforms.iter().find(|p| p.name().as_str() == name)
    }

    /// Forgets a platform whose file was deleted.
    pub fn remove_platform(&mut self, name: &str) {
        self.platforms.retain(|p| p.name().as_str() != name);
    }

    /// The platform whose receiver is the PCI device (vendor, device): its
    /// main id or one of the others its driver binds.
    pub fn platform_for_pci(&self, vendor: u16, device: u16) -> Option<&PlatformDescription> {
        self.platforms
            .iter()
            .find(|p| p.accepts_pci(vendor, device))
    }

    /// Forgets a sensor whose file was deleted: it is no longer opened.
    pub fn remove_sensor(&mut self, name: &str) {
        self.sensors.retain(|s| s.name().as_str() != name);
    }

    /// Forgets a bridge whose file was deleted.
    pub fn remove_bridge(&mut self, name: &str) {
        self.bridges.retain(|b| b.name().as_str() != name);
    }

    /// The active description of `name`; `None` means the sensor is never
    /// opened.
    pub fn sensor(&self, name: &str) -> Option<&SensorDescription> {
        self.sensors.iter().find(|s| s.name().as_str() == name)
    }

    pub fn bridge(&self, name: &str) -> Option<&BridgeDescription> {
        self.bridges.iter().find(|b| b.name().as_str() == name)
    }

    /// Every bridge file loaded.
    pub fn bridges(&self) -> &[BridgeDescription] {
        &self.bridges
    }

    /// The bridge whose media-graph entity is named `entity`.
    pub fn bridge_for_entity(&self, entity: &str) -> Option<&BridgeDescription> {
        self.bridges.iter().find(|b| b.entity().as_str() == entity)
    }

    /// The modes of `sensor` that reach the receiver: through `bridge` when
    /// a known bridge that lists the sensor sits between them, else all of
    /// them (the sensor on the receiver straight, or behind an entity that
    /// passes its modes: no file names it, or its file does not list the
    /// sensor).
    pub fn modes_of<'a>(
        &'a self,
        sensor: &str,
        bridge: Option<&str>,
    ) -> Box<dyn Iterator<Item = &'a Mode> + 'a> {
        match bridge {
            Some(bridge) => Box::new(self.modes_through(sensor, bridge)),
            None => Box::new(self.sensor(sensor).into_iter().flat_map(|s| s.modes())),
        }
    }

    /// The modes of `sensor` that `bridge` lets through; empty when either
    /// is unknown (an empty set is never usable).
    pub fn modes_through<'a>(
        &'a self,
        sensor: &str,
        bridge: &str,
    ) -> impl Iterator<Item = &'a Mode> + 'a {
        let sensor = self.sensor(sensor);
        let bridge = self.bridge(bridge);
        sensor
            .into_iter()
            .flat_map(|s| s.modes().iter().map(move |m| (s, m)))
            .filter(move |(s, m)| bridge.is_some_and(|b| b.allows(s.name(), m.size())))
            .map(|(_, m)| m)
    }
}
