//! The media controller: device information, the topology (entities,
//! interfaces, pads, links) and the one link write.
//!
//! Layouts and request numbers from `linux/media.h`: `struct
//! media_device_info` (256 B, `MEDIA_IOC_DEVICE_INFO = _IOWR('|', 0x00)`),
//! `struct media_v2_topology` (72 B, `MEDIA_IOC_G_TOPOLOGY = _IOWR('|',
//! 0x04)`) with its packed `media_v2_entity` (96 B), `media_v2_interface`
//! (112 B), `media_v2_pad` (32 B) and `media_v2_link` (40 B) arrays, and
//! `struct media_link_desc` (52 B, `MEDIA_IOC_SETUP_LINK = _IOWR('|', 0x03)`).

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use rustix::io::Errno;
use rustix::ioctl::{opcode, Opcode};

use crate::ioctl::update;
use crate::UapiError;

/// `MEDIA_LNK_FL_ENABLED`.
pub const LINK_ENABLED: u32 = 1;
/// `MEDIA_LNK_FL_IMMUTABLE`.
pub const LINK_IMMUTABLE: u32 = 1 << 1;
/// `MEDIA_LNK_FL_LINK_TYPE`, the link type field.
pub const LINK_TYPE_MASK: u32 = 0xf << 28;
/// `MEDIA_LNK_FL_DATA_LINK`.
pub const LINK_TYPE_DATA: u32 = 0;
/// `MEDIA_LNK_FL_INTERFACE_LINK`.
pub const LINK_TYPE_INTERFACE: u32 = 1 << 28;
/// `MEDIA_PAD_FL_SINK`.
pub const PAD_SINK: u32 = 1;
/// `MEDIA_PAD_FL_SOURCE`.
pub const PAD_SOURCE: u32 = 1 << 1;
/// `MEDIA_INTF_T_V4L_VIDEO`.
pub const INTERFACE_V4L_VIDEO: u32 = 0x200;
/// `MEDIA_INTF_T_V4L_SUBDEV`.
pub const INTERFACE_V4L_SUBDEV: u32 = 0x203;
/// The first `media_version` whose entities carry flags and whose pads carry
/// their index (4.19.0, `MEDIA_V2_ENTITY_HAS_FLAGS`, `MEDIA_V2_PAD_HAS_INDEX`).
pub const MEDIA_VERSION_V2_INDEX: u32 = 4 << 16 | 19 << 8;

/// `struct media_device_info`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MediaDeviceInfo {
    driver: [u8; 16],
    model: [u8; 32],
    serial: [u8; 40],
    bus_info: [u8; 32],
    media_version: u32,
    hw_revision: u32,
    driver_version: u32,
    reserved: [u32; 31],
}

/// `struct media_v2_topology`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct MediaV2Topology {
    topology_version: u64,
    num_entities: u32,
    reserved1: u32,
    ptr_entities: u64,
    num_interfaces: u32,
    reserved2: u32,
    ptr_interfaces: u64,
    num_pads: u32,
    reserved3: u32,
    ptr_pads: u64,
    num_links: u32,
    reserved4: u32,
    ptr_links: u64,
}

/// `struct media_v2_entity` (packed).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct MediaEntity {
    id: u32,
    name: [u8; 64],
    function: u32,
    flags: u32,
    reserved: [u32; 5],
}

/// `struct media_v2_interface` (packed); the union's `devnode` is its first
/// two words.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct MediaInterface {
    id: u32,
    intf_type: u32,
    flags: u32,
    reserved: [u32; 9],
    raw: [u32; 16],
}

/// `struct media_v2_pad` (packed).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct MediaPad {
    id: u32,
    entity_id: u32,
    flags: u32,
    index: u32,
    reserved: [u32; 4],
}

/// `struct media_v2_link` (packed).
#[repr(C, packed)]
#[derive(Debug, Clone, Copy)]
pub struct MediaLink {
    id: u32,
    source_id: u32,
    sink_id: u32,
    flags: u32,
    reserved: [u32; 6],
}

/// `struct media_pad_desc`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MediaPadDesc {
    entity: u32,
    index: u16,
    padding: u16,
    flags: u32,
    reserved: [u32; 2],
}

/// `struct media_link_desc`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct MediaLinkDesc {
    source: MediaPadDesc,
    sink: MediaPadDesc,
    flags: u32,
    reserved: [u32; 2],
}

const _: () = assert!(size_of::<MediaDeviceInfo>() == 256);
const _: () = assert!(size_of::<MediaV2Topology>() == 72);
const _: () = assert!(size_of::<MediaEntity>() == 96);
const _: () = assert!(size_of::<MediaInterface>() == 112);
const _: () = assert!(size_of::<MediaPad>() == 32);
const _: () = assert!(size_of::<MediaLink>() == 40);
const _: () = assert!(size_of::<MediaPadDesc>() == 20);
const _: () = assert!(size_of::<MediaLinkDesc>() == 52);

const MEDIA_BASE: u8 = b'|';
/// `MEDIA_IOC_DEVICE_INFO`.
const MEDIA_IOC_DEVICE_INFO: Opcode = opcode::read_write::<MediaDeviceInfo>(MEDIA_BASE, 0x00);
/// `MEDIA_IOC_SETUP_LINK`.
const MEDIA_IOC_SETUP_LINK: Opcode = opcode::read_write::<MediaLinkDesc>(MEDIA_BASE, 0x03);
/// `MEDIA_IOC_G_TOPOLOGY`.
const MEDIA_IOC_G_TOPOLOGY: Opcode = opcode::read_write::<MediaV2Topology>(MEDIA_BASE, 0x04);

/// A C string field up to its first NUL; `None` if it is not UTF-8.
fn c_text(bytes: &[u8]) -> Option<&str> {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).ok()
}

impl MediaDeviceInfo {
    const ZERO: Self = Self {
        driver: [0; 16],
        model: [0; 32],
        serial: [0; 40],
        bus_info: [0; 32],
        media_version: 0,
        hw_revision: 0,
        driver_version: 0,
        reserved: [0; 31],
    };

    pub fn driver(&self) -> Option<&str> {
        c_text(&self.driver)
    }

    pub fn model(&self) -> Option<&str> {
        c_text(&self.model)
    }

    pub fn bus_info(&self) -> Option<&str> {
        c_text(&self.bus_info)
    }

    pub fn media_version(&self) -> u32 {
        self.media_version
    }
}

impl MediaEntity {
    const ZERO: Self = Self {
        id: 0,
        name: [0; 64],
        function: 0,
        flags: 0,
        reserved: [0; 5],
    };

    pub fn id(&self) -> u32 {
        self.id
    }

    /// The entity name; `None` if it is not UTF-8.
    pub fn name(&self) -> Option<&str> {
        c_text(&self.name)
    }

    /// `MEDIA_ENT_F_*`.
    pub fn function(&self) -> u32 {
        self.function
    }
}

impl MediaInterface {
    const ZERO: Self = Self {
        id: 0,
        intf_type: 0,
        flags: 0,
        reserved: [0; 9],
        raw: [0; 16],
    };

    pub fn id(&self) -> u32 {
        self.id
    }

    /// `MEDIA_INTF_T_*`.
    pub fn interface_type(&self) -> u32 {
        self.intf_type
    }

    /// The device node's (major, minor).
    pub fn devnode(&self) -> (u32, u32) {
        let raw = self.raw;
        (raw[0], raw[1])
    }
}

impl MediaPad {
    const ZERO: Self = Self {
        id: 0,
        entity_id: 0,
        flags: 0,
        index: 0,
        reserved: [0; 4],
    };

    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn entity_id(&self) -> u32 {
        self.entity_id
    }

    /// `MEDIA_PAD_FL_*`.
    pub fn flags(&self) -> u32 {
        self.flags
    }

    /// The pad's index in its entity (meaningful from
    /// [`MEDIA_VERSION_V2_INDEX`]).
    pub fn index(&self) -> u32 {
        self.index
    }
}

impl MediaLink {
    const ZERO: Self = Self {
        id: 0,
        source_id: 0,
        sink_id: 0,
        flags: 0,
        reserved: [0; 6],
    };

    pub fn id(&self) -> u32 {
        self.id
    }

    /// The source pad's id (a data link) or the interface's (an interface
    /// link).
    pub fn source_id(&self) -> u32 {
        self.source_id
    }

    /// The sink pad's id (a data link) or the entity's (an interface link).
    pub fn sink_id(&self) -> u32 {
        self.sink_id
    }

    /// `MEDIA_LNK_FL_*`.
    pub fn flags(&self) -> u32 {
        self.flags
    }
}

/// The topology arrays, reused from walk to walk.
#[derive(Debug, Default)]
pub struct Topology {
    version: u64,
    entities: Vec<MediaEntity>,
    interfaces: Vec<MediaInterface>,
    pads: Vec<MediaPad>,
    links: Vec<MediaLink>,
}

impl Topology {
    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn entities(&self) -> &[MediaEntity] {
        &self.entities
    }

    pub fn interfaces(&self) -> &[MediaInterface] {
        &self.interfaces
    }

    pub fn pads(&self) -> &[MediaPad] {
        &self.pads
    }

    pub fn links(&self) -> &[MediaLink] {
        &self.links
    }
}

/// One end of a link to write: an entity id and a pad index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PadRef {
    pub entity: u32,
    pub index: u16,
}

/// How many times a walk retries when the graph changes between its count
/// call and its array call.
const TOPOLOGY_ATTEMPTS: usize = 3;

/// An open media controller device node.
#[derive(Debug)]
pub struct MediaDevice {
    fd: OwnedFd,
}

impl MediaDevice {
    /// Opens the media device (major, minor) ([`crate::open_char_device`]).
    pub fn open(major: u32, minor: u32) -> Result<Self, UapiError> {
        crate::open_char_device(major, minor).map(|fd| Self { fd })
    }

    /// `MEDIA_IOC_DEVICE_INFO`.
    pub fn device_info(&self) -> Result<MediaDeviceInfo, UapiError> {
        let mut info = MediaDeviceInfo::ZERO;
        // SAFETY: DEVICE_INFO takes a pointer to a `struct media_device_info`,
        // laid out as `MediaDeviceInfo` (size asserted); it holds no pointer.
        unsafe {
            update::<MEDIA_IOC_DEVICE_INFO, _>(self.fd.as_fd(), "MEDIA_IOC_DEVICE_INFO", &mut info)
        }?;
        Ok(info)
    }

    /// Fills `topology` with two `MEDIA_IOC_G_TOPOLOGY` calls: the counts,
    /// then the arrays, sized once. A graph that changes between the two
    /// (another version, or `ENOSPC`) is walked again, at most three times.
    pub fn topology(&self, topology: &mut Topology) -> Result<(), UapiError> {
        for _ in 0..TOPOLOGY_ATTEMPTS {
            let mut counts = MediaV2Topology::default();
            // SAFETY: G_TOPOLOGY takes a pointer to a `struct
            // media_v2_topology`, laid out as `MediaV2Topology`; its four
            // array pointers are 0, so the kernel writes only the counts.
            unsafe {
                update::<MEDIA_IOC_G_TOPOLOGY, _>(
                    self.fd.as_fd(),
                    "MEDIA_IOC_G_TOPOLOGY",
                    &mut counts,
                )
            }?;
            let t = &mut *topology;
            fill(&mut t.entities, counts.num_entities, MediaEntity::ZERO);
            fill(
                &mut t.interfaces,
                counts.num_interfaces,
                MediaInterface::ZERO,
            );
            fill(&mut t.pads, counts.num_pads, MediaPad::ZERO);
            fill(&mut t.links, counts.num_links, MediaLink::ZERO);
            let mut arrays = MediaV2Topology {
                num_entities: counts.num_entities,
                ptr_entities: t.entities.as_mut_ptr() as u64,
                num_interfaces: counts.num_interfaces,
                ptr_interfaces: t.interfaces.as_mut_ptr() as u64,
                num_pads: counts.num_pads,
                ptr_pads: t.pads.as_mut_ptr() as u64,
                num_links: counts.num_links,
                ptr_links: t.links.as_mut_ptr() as u64,
                ..MediaV2Topology::default()
            };
            // SAFETY: as above; each pointer is a live vector of exactly
            // `num_*` initialised elements laid out as the kernel's packed
            // structs (sizes asserted), and the kernel writes at most `num_*`
            // of them (it answers ENOSPC otherwise); the vectors are not
            // touched until the call returns.
            let result = unsafe {
                update::<MEDIA_IOC_G_TOPOLOGY, _>(
                    self.fd.as_fd(),
                    "MEDIA_IOC_G_TOPOLOGY",
                    &mut arrays,
                )
            };
            match result {
                Err(UapiError::Ioctl {
                    errno: Errno::NOSPC,
                    ..
                }) => continue,
                Err(error) => return Err(error),
                Ok(()) if arrays.topology_version != counts.topology_version => continue,
                Ok(()) => {
                    t.entities.truncate(arrays.num_entities as usize);
                    t.interfaces.truncate(arrays.num_interfaces as usize);
                    t.pads.truncate(arrays.num_pads as usize);
                    t.links.truncate(arrays.num_links as usize);
                    t.version = arrays.topology_version;
                    return Ok(());
                }
            }
        }
        Err(UapiError::TopologyUnstable)
    }

    /// `MEDIA_IOC_SETUP_LINK` of the data link `source` → `sink` with
    /// `flags` (`LINK_ENABLED` or 0).
    pub fn setup_link(&self, source: PadRef, sink: PadRef, flags: u32) -> Result<(), UapiError> {
        let pad = |end: PadRef| MediaPadDesc {
            entity: end.entity,
            index: end.index,
            padding: 0,
            flags: 0,
            reserved: [0; 2],
        };
        let mut link = MediaLinkDesc {
            source: pad(source),
            sink: pad(sink),
            flags,
            reserved: [0; 2],
        };
        // SAFETY: SETUP_LINK takes a pointer to a `struct media_link_desc`,
        // laid out as `MediaLinkDesc` (size asserted); it holds no pointer.
        unsafe {
            update::<MEDIA_IOC_SETUP_LINK, _>(self.fd.as_fd(), "MEDIA_IOC_SETUP_LINK", &mut link)
        }
    }
}

impl AsFd for MediaDevice {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// Makes `vector` exactly `count` copies of `zero`, keeping its allocation
/// when it is large enough.
fn fill<T: Copy>(vector: &mut Vec<T>, count: u32, zero: T) {
    vector.clear();
    vector.resize(count as usize, zero);
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;
    use crate::header::Header;

    /// U1 (media): sizes, offsets, request numbers and flag values against
    /// the installed `linux/media.h`.
    #[test]
    fn the_installed_header_agrees() {
        let Some(header) = Header::read("/usr/include/linux/media.h") else {
            return;
        };
        for (name, request) in [
            ("MEDIA_IOC_DEVICE_INFO", MEDIA_IOC_DEVICE_INFO),
            ("MEDIA_IOC_SETUP_LINK", MEDIA_IOC_SETUP_LINK),
            ("MEDIA_IOC_G_TOPOLOGY", MEDIA_IOC_G_TOPOLOGY),
        ] {
            assert_eq!(header.ioctl(name).unwrap(), request, "{name}");
        }
        assert_eq!(MEDIA_IOC_DEVICE_INFO, 0xc100_7c00);
        assert_eq!(MEDIA_IOC_G_TOPOLOGY, 0xc048_7c04);
        assert_eq!(MEDIA_IOC_SETUP_LINK, 0xc034_7c03);
        for (name, size) in [
            ("media_device_info", size_of::<MediaDeviceInfo>()),
            ("media_v2_topology", size_of::<MediaV2Topology>()),
            ("media_v2_entity", size_of::<MediaEntity>()),
            ("media_v2_interface", size_of::<MediaInterface>()),
            ("media_v2_pad", size_of::<MediaPad>()),
            ("media_v2_link", size_of::<MediaLink>()),
            ("media_pad_desc", size_of::<MediaPadDesc>()),
            ("media_link_desc", size_of::<MediaLinkDesc>()),
        ] {
            assert_eq!(header.layout(name).unwrap().size, size, "{name}");
        }
        let offsets = |name: &str, fields: &[(&str, usize)]| {
            let layout = header.layout(name).unwrap();
            for (field, offset) in fields {
                assert_eq!(layout.offset(field), Some(*offset), "{name}.{field}");
            }
        };
        offsets(
            "media_device_info",
            &[
                ("bus_info", offset_of!(MediaDeviceInfo, bus_info)),
                ("media_version", offset_of!(MediaDeviceInfo, media_version)),
            ],
        );
        offsets(
            "media_v2_topology",
            &[
                ("ptr_entities", offset_of!(MediaV2Topology, ptr_entities)),
                ("num_links", offset_of!(MediaV2Topology, num_links)),
                ("ptr_links", offset_of!(MediaV2Topology, ptr_links)),
            ],
        );
        offsets(
            "media_v2_entity",
            &[
                ("function", offset_of!(MediaEntity, function)),
                ("flags", offset_of!(MediaEntity, flags)),
            ],
        );
        offsets(
            "media_v2_interface",
            &[
                ("intf_type", offset_of!(MediaInterface, intf_type)),
                ("devnode", offset_of!(MediaInterface, raw)),
            ],
        );
        offsets("media_v2_pad", &[("index", offset_of!(MediaPad, index))]);
        offsets("media_v2_link", &[("flags", offset_of!(MediaLink, flags))]);
        offsets(
            "media_pad_desc",
            &[("flags", offset_of!(MediaPadDesc, flags))],
        );
        offsets(
            "media_link_desc",
            &[
                ("sink", offset_of!(MediaLinkDesc, sink)),
                ("flags", offset_of!(MediaLinkDesc, flags)),
            ],
        );
        for (name, value) in [
            ("MEDIA_LNK_FL_ENABLED", LINK_ENABLED),
            ("MEDIA_LNK_FL_IMMUTABLE", LINK_IMMUTABLE),
            ("MEDIA_LNK_FL_LINK_TYPE", LINK_TYPE_MASK),
            ("MEDIA_LNK_FL_DATA_LINK", LINK_TYPE_DATA),
            ("MEDIA_LNK_FL_INTERFACE_LINK", LINK_TYPE_INTERFACE),
            ("MEDIA_PAD_FL_SINK", PAD_SINK),
            ("MEDIA_PAD_FL_SOURCE", PAD_SOURCE),
            ("MEDIA_INTF_T_V4L_VIDEO", INTERFACE_V4L_VIDEO),
            ("MEDIA_INTF_T_V4L_SUBDEV", INTERFACE_V4L_SUBDEV),
        ] {
            assert_eq!(header.constant(name).unwrap(), u64::from(value), "{name}");
        }
    }

    #[test]
    fn text_fields_stop_at_the_first_nul() {
        let mut entity = MediaEntity::ZERO;
        entity.name[..10].copy_from_slice(b"ov08x40 22");
        assert_eq!(entity.name(), Some("ov08x40 22"));
        entity.name[3] = 0xff;
        assert_eq!(entity.name(), None);
    }
}
