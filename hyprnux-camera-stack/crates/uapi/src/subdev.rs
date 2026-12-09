//! A V4L2 sub-device node: capabilities, the streams client capability, pad
//! formats, routing, controls and frame-sync events.
//!
//! Layouts and request numbers from `linux/v4l2-subdev.h`,
//! `linux/v4l2-mediabus.h` and `linux/videodev2.h` (x86-64):
//! `v4l2_subdev_capability` 64 B, `v4l2_subdev_client_capability` 8 B,
//! `v4l2_subdev_format` 88 B (its `v4l2_mbus_framefmt` 48 B),
//! `v4l2_subdev_routing` 64 B and `v4l2_subdev_route` 40 B, packed
//! `v4l2_ext_control` 20 B, `v4l2_ext_controls` 32 B (the array pointer at
//! 24), `v4l2_query_ext_ctrl` 232 B, `v4l2_event` 136 B (sequence at 76,
//! timestamp at 80, id at 96) and `v4l2_event_subscription` 32 B.

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use rustix::io::Errno;
use rustix::ioctl::{opcode, Opcode};

use crate::ioctl::update;
use crate::UapiError;

/// `V4L2_SUBDEV_CAP_STREAMS`: the sub-device routes multiplexed streams.
pub const SUBDEV_CAP_STREAMS: u32 = 0x2;
/// `V4L2_SUBDEV_CLIENT_CAP_STREAMS`.
pub const CLIENT_CAP_STREAMS: u64 = 1;
/// `V4L2_SUBDEV_ROUTE_FL_ACTIVE`.
pub const ROUTE_ACTIVE: u32 = 1;
/// `V4L2_SUBDEV_FORMAT_ACTIVE` (an enum value of `v4l2_subdev_format_whence`).
pub const FORMAT_ACTIVE: u32 = 1;
/// `V4L2_CTRL_WHICH_CUR_VAL`.
pub const CTRL_WHICH_CUR_VAL: u32 = 0;
/// `V4L2_CTRL_FLAG_READ_ONLY`.
pub const CTRL_FLAG_READ_ONLY: u32 = 0x4;
/// `V4L2_EVENT_FRAME_SYNC`.
pub const EVENT_FRAME_SYNC: u32 = 4;
/// `V4L2_CID_EXPOSURE` (user class, in lines).
pub const CID_EXPOSURE: u32 = 0x0098_0911;
/// `V4L2_CID_VBLANK` (image-source class, in lines).
pub const CID_VBLANK: u32 = 0x009e_0901;
/// `V4L2_CID_ANALOGUE_GAIN` (image-source class, a sensor code).
pub const CID_ANALOGUE_GAIN: u32 = 0x009e_0903;
/// `V4L2_CID_LINK_FREQ` (image-processing class, read only).
pub const CID_LINK_FREQ: u32 = 0x009f_0901;
/// `V4L2_CID_PIXEL_RATE` (image-processing class, read only).
pub const CID_PIXEL_RATE: u32 = 0x009f_0902;
/// `V4L2_CID_TEST_PATTERN` (image-processing class, a menu).
pub const CID_TEST_PATTERN: u32 = 0x009f_0903;
/// `V4L2_CID_DIGITAL_GAIN` (image-processing class).
pub const CID_DIGITAL_GAIN: u32 = 0x009f_0905;
/// `MEDIA_BUS_FMT_SGRBG10_1X10`.
pub const MBUS_SGRBG10_1X10: u32 = 0x300a;
/// `V4L2_CID_HFLIP` (user class).
pub const CID_HFLIP: u32 = 0x0098_0914;
/// `V4L2_CID_VFLIP` (user class).
pub const CID_VFLIP: u32 = 0x0098_0915;
/// `V4L2_CID_CAMERA_ORIENTATION` (camera class, read only, a menu).
pub const CID_CAMERA_ORIENTATION: u32 = 0x009a_0922;
/// `V4L2_CID_CAMERA_SENSOR_ROTATION` (camera class, read only, degrees).
pub const CID_CAMERA_SENSOR_ROTATION: u32 = 0x009a_0923;
/// `V4L2_CID_HBLANK` (image-source class, in pixels).
pub const CID_HBLANK: u32 = 0x009e_0902;
/// `V4L2_CAMERA_ORIENTATION_FRONT`.
pub const CAMERA_ORIENTATION_FRONT: i64 = 0;
/// `V4L2_SEL_TGT_CROP_DEFAULT`.
pub const SEL_TGT_CROP_DEFAULT: u32 = 0x0001;
/// `V4L2_SEL_TGT_NATIVE_SIZE`.
pub const SEL_TGT_NATIVE_SIZE: u32 = 0x0003;

/// `struct v4l2_subdev_capability`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevCapability {
    version: u32,
    capabilities: u32,
    reserved: [u32; 14],
}

/// `struct v4l2_subdev_client_capability`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevClientCapability {
    capabilities: u64,
}

/// `struct v4l2_mbus_framefmt`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2MbusFramefmt {
    width: u32,
    height: u32,
    code: u32,
    field: u32,
    colorspace: u32,
    ycbcr_enc: u16,
    quantization: u16,
    xfer_func: u16,
    flags: u16,
    reserved: [u16; 10],
}

/// `struct v4l2_subdev_format`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevFormat {
    which: u32,
    pad: u32,
    format: V4l2MbusFramefmt,
    stream: u32,
    reserved: [u32; 7],
}

/// `struct v4l2_subdev_mbus_code_enum`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevMbusCodeEnum {
    pad: u32,
    index: u32,
    code: u32,
    which: u32,
    flags: u32,
    stream: u32,
    reserved: [u32; 6],
}

/// `struct v4l2_subdev_frame_size_enum`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevFrameSizeEnum {
    index: u32,
    pad: u32,
    code: u32,
    min_width: u32,
    max_width: u32,
    min_height: u32,
    max_height: u32,
    which: u32,
    stream: u32,
    reserved: [u32; 7],
}

/// `struct v4l2_subdev_selection` (its `v4l2_rect` inline).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevSelection {
    which: u32,
    pad: u32,
    target: u32,
    flags: u32,
    left: i32,
    top: i32,
    width: u32,
    height: u32,
    stream: u32,
    reserved: [u32; 7],
}

/// A selection rectangle on a pad (`v4l2_rect`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SelectionRect {
    pub left: i32,
    pub top: i32,
    pub width: u32,
    pub height: u32,
}

/// `struct v4l2_subdev_route`: one route of a streams-capable sub-device.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Route {
    pub sink_pad: u32,
    pub sink_stream: u32,
    pub source_pad: u32,
    pub source_stream: u32,
    /// `ROUTE_ACTIVE` or 0.
    pub flags: u32,
    reserved: [u32; 5],
}

impl Route {
    /// A route from (`sink_pad`, `sink_stream`) to (`source_pad`,
    /// `source_stream`).
    pub fn new(
        sink_pad: u32,
        sink_stream: u32,
        source_pad: u32,
        source_stream: u32,
        flags: u32,
    ) -> Self {
        Self {
            sink_pad,
            sink_stream,
            source_pad,
            source_stream,
            flags,
            reserved: [0; 5],
        }
    }
}

/// `struct v4l2_subdev_routing`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2SubdevRouting {
    which: u32,
    len_routes: u32,
    routes: u64,
    num_routes: u32,
    reserved: [u32; 11],
}

/// `struct v4l2_ext_control` (packed): one control of an
/// `S_EXT_CTRLS` array, built on the caller's stack.
#[repr(C, packed)]
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtControl {
    id: u32,
    size: u32,
    reserved2: u32,
    /// The packed union; a 32-bit control reads its low four bytes.
    value: i64,
}

impl ExtControl {
    /// An integer control `id` set to `value`.
    pub fn new(id: u32, value: i32) -> Self {
        Self {
            id,
            size: 0,
            reserved2: 0,
            value: i64::from(value),
        }
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    /// The 32-bit value (as written, or as the driver adjusted it).
    pub fn value(&self) -> i32 {
        let value = self.value;
        // The low four bytes on little-endian x86-64: the union's `value`.
        value as i32
    }
}

/// `struct v4l2_ext_controls`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2ExtControls {
    which: u32,
    count: u32,
    error_idx: u32,
    request_fd: i32,
    reserved: [u32; 1],
    controls: u64,
}

/// `struct v4l2_query_ext_ctrl`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct V4l2QueryExtCtrl {
    id: u32,
    ctrl_type: u32,
    name: [u8; 32],
    minimum: i64,
    maximum: i64,
    step: u64,
    default_value: i64,
    flags: u32,
    elem_size: u32,
    elems: u32,
    nr_of_dims: u32,
    dims: [u32; 4],
    reserved: [u32; 32],
}

/// `struct v4l2_event`; the payload union is kept as its 64 bytes, 8-byte
/// aligned as the union is (its control member holds an `__s64`), so it
/// starts at 8.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct V4l2Event {
    event_type: u32,
    payload: [u64; 8],
    pending: u32,
    sequence: u32,
    timestamp_seconds: i64,
    timestamp_nanoseconds: i64,
    id: u32,
    reserved: [u32; 8],
}

/// `struct v4l2_event_subscription`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct V4l2EventSubscription {
    event_type: u32,
    id: u32,
    flags: u32,
    reserved: [u32; 5],
}

const _: () = assert!(size_of::<V4l2SubdevCapability>() == 64);
const _: () = assert!(size_of::<V4l2SubdevClientCapability>() == 8);
const _: () = assert!(size_of::<V4l2MbusFramefmt>() == 48);
const _: () = assert!(size_of::<V4l2SubdevFormat>() == 88);
const _: () = assert!(size_of::<Route>() == 40);
const _: () = assert!(size_of::<V4l2SubdevRouting>() == 64);
const _: () = assert!(size_of::<ExtControl>() == 20);
const _: () = assert!(size_of::<V4l2ExtControls>() == 32);
const _: () = assert!(std::mem::offset_of!(V4l2ExtControls, controls) == 24);
const _: () = assert!(size_of::<V4l2QueryExtCtrl>() == 232);
const _: () = assert!(size_of::<V4l2Event>() == 136);
const _: () = assert!(std::mem::offset_of!(V4l2Event, payload) == 8);
const _: () = assert!(std::mem::offset_of!(V4l2Event, sequence) == 76);
const _: () = assert!(std::mem::offset_of!(V4l2Event, timestamp_seconds) == 80);
const _: () = assert!(std::mem::offset_of!(V4l2Event, id) == 96);
const _: () = assert!(size_of::<V4l2EventSubscription>() == 32);
const _: () = assert!(size_of::<V4l2SubdevMbusCodeEnum>() == 48);
const _: () = assert!(size_of::<V4l2SubdevFrameSizeEnum>() == 64);
const _: () = assert!(size_of::<V4l2SubdevSelection>() == 64);
const _: () = assert!(std::mem::offset_of!(V4l2SubdevSelection, left) == 16);

const V: u8 = b'V';
const VIDIOC_SUBDEV_ENUM_MBUS_CODE: Opcode = opcode::read_write::<V4l2SubdevMbusCodeEnum>(V, 2);
const VIDIOC_SUBDEV_ENUM_FRAME_SIZE: Opcode = opcode::read_write::<V4l2SubdevFrameSizeEnum>(V, 74);
const VIDIOC_SUBDEV_G_SELECTION: Opcode = opcode::read_write::<V4l2SubdevSelection>(V, 61);
const VIDIOC_SUBDEV_QUERYCAP: Opcode = opcode::read::<V4l2SubdevCapability>(V, 0);
const VIDIOC_SUBDEV_G_FMT: Opcode = opcode::read_write::<V4l2SubdevFormat>(V, 4);
const VIDIOC_SUBDEV_S_FMT: Opcode = opcode::read_write::<V4l2SubdevFormat>(V, 5);
const VIDIOC_SUBDEV_G_ROUTING: Opcode = opcode::read_write::<V4l2SubdevRouting>(V, 38);
const VIDIOC_SUBDEV_S_ROUTING: Opcode = opcode::read_write::<V4l2SubdevRouting>(V, 39);
const VIDIOC_SUBDEV_S_CLIENT_CAP: Opcode = opcode::read_write::<V4l2SubdevClientCapability>(V, 102);
const VIDIOC_S_EXT_CTRLS: Opcode = opcode::read_write::<V4l2ExtControls>(V, 72);
const VIDIOC_QUERY_EXT_CTRL: Opcode = opcode::read_write::<V4l2QueryExtCtrl>(V, 103);
const VIDIOC_DQEVENT: Opcode = opcode::read::<V4l2Event>(V, 89);
const VIDIOC_SUBSCRIBE_EVENT: Opcode = opcode::write::<V4l2EventSubscription>(V, 90);
const VIDIOC_UNSUBSCRIBE_EVENT: Opcode = opcode::write::<V4l2EventSubscription>(V, 91);

/// What a sub-device node can do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubdevCaps {
    pub version: u32,
    /// `V4L2_SUBDEV_CAP_*`.
    pub capabilities: u32,
}

/// A media-bus format on one pad, as set and as read back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MbusFormat {
    pub width: u32,
    pub height: u32,
    /// `MEDIA_BUS_FMT_*`.
    pub code: u32,
    /// `V4L2_FIELD_*`.
    pub field: u32,
}

/// A control's range, from `VIDIOC_QUERY_EXT_CTRL`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlInfo {
    pub id: u32,
    pub minimum: i64,
    pub maximum: i64,
    pub step: u64,
    pub default_value: i64,
    /// `V4L2_CTRL_FLAG_*`.
    pub flags: u32,
}

/// One dequeued frame-sync event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameSync {
    /// The payload: the frame number the sub-device counts.
    pub frame_sequence: u32,
    /// The event counter of this file handle (gaps are lost events).
    pub sequence: u32,
    /// Events still queued after this one.
    pub pending: u32,
    /// When the event was queued, in CLOCK_MONOTONIC ns.
    pub timestamp_ns: u64,
    /// The subscription id the event came from.
    pub id: u32,
}

/// An open sub-device node.
#[derive(Debug)]
pub struct SubdevDevice {
    fd: OwnedFd,
}

impl SubdevDevice {
    /// Opens the sub-device (major, minor) ([`crate::open_char_device`]).
    pub fn open(major: u32, minor: u32) -> Result<Self, UapiError> {
        crate::open_char_device(major, minor).map(|fd| Self { fd })
    }

    /// `VIDIOC_SUBDEV_QUERYCAP`.
    pub fn querycap(&self) -> Result<SubdevCaps, UapiError> {
        let mut cap = V4l2SubdevCapability::default();
        // SAFETY: SUBDEV_QUERYCAP takes a pointer to a `struct
        // v4l2_subdev_capability`, laid out as `V4l2SubdevCapability` (size
        // asserted); it holds no pointer.
        unsafe {
            update::<VIDIOC_SUBDEV_QUERYCAP, _>(self.fd.as_fd(), "VIDIOC_SUBDEV_QUERYCAP", &mut cap)
        }?;
        Ok(SubdevCaps {
            version: cap.version,
            capabilities: cap.capabilities,
        })
    }

    /// `VIDIOC_SUBDEV_S_CLIENT_CAP` with `V4L2_SUBDEV_CLIENT_CAP_STREAMS`;
    /// returns the client capabilities the kernel granted.
    pub fn set_client_streams(&self) -> Result<u64, UapiError> {
        let mut cap = V4l2SubdevClientCapability {
            capabilities: CLIENT_CAP_STREAMS,
        };
        // SAFETY: S_CLIENT_CAP takes a pointer to a `struct
        // v4l2_subdev_client_capability` (one u64, size asserted).
        unsafe {
            update::<VIDIOC_SUBDEV_S_CLIENT_CAP, _>(
                self.fd.as_fd(),
                "VIDIOC_SUBDEV_S_CLIENT_CAP",
                &mut cap,
            )
        }?;
        Ok(cap.capabilities)
    }

    /// The active format of (`pad`, `stream`): `VIDIOC_SUBDEV_S_FMT` with
    /// `set`, or `VIDIOC_SUBDEV_G_FMT` when `set` is `None`; returns what the
    /// driver holds after the call.
    pub fn format(
        &self,
        pad: u32,
        stream: u32,
        set: Option<MbusFormat>,
    ) -> Result<MbusFormat, UapiError> {
        let mut raw = V4l2SubdevFormat {
            which: FORMAT_ACTIVE,
            pad,
            stream,
            ..V4l2SubdevFormat::default()
        };
        if let Some(format) = set {
            raw.format.width = format.width;
            raw.format.height = format.height;
            raw.format.code = format.code;
            raw.format.field = format.field;
            // SAFETY: SUBDEV_S_FMT takes a pointer to a `struct
            // v4l2_subdev_format`, laid out as `V4l2SubdevFormat` (size
            // asserted); it holds no pointer.
            unsafe {
                update::<VIDIOC_SUBDEV_S_FMT, _>(self.fd.as_fd(), "VIDIOC_SUBDEV_S_FMT", &mut raw)
            }?;
        } else {
            // SAFETY: as above, for SUBDEV_G_FMT.
            unsafe {
                update::<VIDIOC_SUBDEV_G_FMT, _>(self.fd.as_fd(), "VIDIOC_SUBDEV_G_FMT", &mut raw)
            }?;
        }
        Ok(MbusFormat {
            width: raw.format.width,
            height: raw.format.height,
            code: raw.format.code,
            field: raw.format.field,
        })
    }

    /// `VIDIOC_SUBDEV_ENUM_MBUS_CODE` of (`pad`, stream 0) at `index`: the
    /// code, or `None` past the last one (EINVAL ends the list).
    pub fn enum_code(&self, pad: u32, index: u32) -> Result<Option<u32>, UapiError> {
        let mut raw = V4l2SubdevMbusCodeEnum {
            pad,
            index,
            which: FORMAT_ACTIVE,
            ..V4l2SubdevMbusCodeEnum::default()
        };
        // SAFETY: SUBDEV_ENUM_MBUS_CODE takes a pointer to a `struct
        // v4l2_subdev_mbus_code_enum`, laid out as `V4l2SubdevMbusCodeEnum`
        // (size asserted); it holds no pointer.
        match unsafe {
            update::<VIDIOC_SUBDEV_ENUM_MBUS_CODE, _>(
                self.fd.as_fd(),
                "VIDIOC_SUBDEV_ENUM_MBUS_CODE",
                &mut raw,
            )
        } {
            Ok(()) => Ok(Some(raw.code)),
            Err(UapiError::Ioctl { errno, .. }) if errno == Errno::INVAL => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// `VIDIOC_SUBDEV_ENUM_FRAME_SIZE` of (`pad`, `code`) at `index`: the
    /// largest size of the entry (a discrete size has min = max), or `None`
    /// past the last one.
    pub fn enum_size(
        &self,
        pad: u32,
        code: u32,
        index: u32,
    ) -> Result<Option<(u32, u32)>, UapiError> {
        let mut raw = V4l2SubdevFrameSizeEnum {
            index,
            pad,
            code,
            which: FORMAT_ACTIVE,
            ..V4l2SubdevFrameSizeEnum::default()
        };
        // SAFETY: SUBDEV_ENUM_FRAME_SIZE takes a pointer to a `struct
        // v4l2_subdev_frame_size_enum`, laid out as `V4l2SubdevFrameSizeEnum`
        // (size asserted); it holds no pointer.
        match unsafe {
            update::<VIDIOC_SUBDEV_ENUM_FRAME_SIZE, _>(
                self.fd.as_fd(),
                "VIDIOC_SUBDEV_ENUM_FRAME_SIZE",
                &mut raw,
            )
        } {
            Ok(()) => Ok(Some((raw.max_width, raw.max_height))),
            Err(UapiError::Ioctl { errno, .. }) if errno == Errno::INVAL => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// `VIDIOC_SUBDEV_G_SELECTION` of (`pad`, `target`) on the active
    /// state.
    pub fn selection(&self, pad: u32, target: u32) -> Result<SelectionRect, UapiError> {
        let mut raw = V4l2SubdevSelection {
            which: FORMAT_ACTIVE,
            pad,
            target,
            ..V4l2SubdevSelection::default()
        };
        // SAFETY: SUBDEV_G_SELECTION takes a pointer to a `struct
        // v4l2_subdev_selection`, laid out as `V4l2SubdevSelection` (size
        // and rectangle offset asserted); it holds no pointer.
        unsafe {
            update::<VIDIOC_SUBDEV_G_SELECTION, _>(
                self.fd.as_fd(),
                "VIDIOC_SUBDEV_G_SELECTION",
                &mut raw,
            )
        }?;
        Ok(SelectionRect {
            left: raw.left,
            top: raw.top,
            width: raw.width,
            height: raw.height,
        })
    }

    /// `VIDIOC_SUBDEV_G_ROUTING` into `routes`; returns the sub-device's
    /// route count, which may exceed `routes.len()` (then only the first
    /// `routes.len()` were written, or the kernel answered ENOSPC).
    pub fn routing(&self, routes: &mut [Route]) -> Result<u32, UapiError> {
        // SAFETY: G_ROUTING takes a `v4l2_subdev_routing`.
        unsafe { self.routing_call::<VIDIOC_SUBDEV_G_ROUTING>("VIDIOC_SUBDEV_G_ROUTING", routes) }
    }

    /// `VIDIOC_SUBDEV_S_ROUTING` of `routes` (the whole routing table); the
    /// kernel may adjust them in place. Returns the route count it keeps.
    pub fn set_routing(&self, routes: &mut [Route]) -> Result<u32, UapiError> {
        // SAFETY: S_ROUTING takes a `v4l2_subdev_routing`.
        unsafe { self.routing_call::<VIDIOC_SUBDEV_S_ROUTING>("VIDIOC_SUBDEV_S_ROUTING", routes) }
    }

    /// # Safety
    ///
    /// `OP` must be SUBDEV_G_ROUTING or SUBDEV_S_ROUTING.
    unsafe fn routing_call<const OP: Opcode>(
        &self,
        call: &'static str,
        routes: &mut [Route],
    ) -> Result<u32, UapiError> {
        let mut routing = V4l2SubdevRouting {
            which: FORMAT_ACTIVE,
            len_routes: u32::try_from(routes.len()).unwrap_or(u32::MAX),
            routes: routes.as_mut_ptr() as u64,
            num_routes: u32::try_from(routes.len()).unwrap_or(u32::MAX),
            ..V4l2SubdevRouting::default()
        };
        // SAFETY: the caller passes a routing request, whose argument is a
        // `struct v4l2_subdev_routing` laid out as `V4l2SubdevRouting` (size
        // asserted); `routes` points at `len_routes` live `Route`s with the
        // kernel's layout (size asserted), and the kernel reads or writes at
        // most `len_routes` of them during the call.
        unsafe { update::<OP, _>(self.fd.as_fd(), call, &mut routing) }?;
        Ok(routing.num_routes)
    }

    /// `VIDIOC_QUERY_EXT_CTRL` of control `id`.
    pub fn query_control(&self, id: u32) -> Result<ControlInfo, UapiError> {
        let mut query = V4l2QueryExtCtrl {
            id,
            ctrl_type: 0,
            name: [0; 32],
            minimum: 0,
            maximum: 0,
            step: 0,
            default_value: 0,
            flags: 0,
            elem_size: 0,
            elems: 0,
            nr_of_dims: 0,
            dims: [0; 4],
            reserved: [0; 32],
        };
        // SAFETY: QUERY_EXT_CTRL takes a pointer to a `struct
        // v4l2_query_ext_ctrl`, laid out as `V4l2QueryExtCtrl` (size
        // asserted); it holds no pointer.
        unsafe {
            update::<VIDIOC_QUERY_EXT_CTRL, _>(self.fd.as_fd(), "VIDIOC_QUERY_EXT_CTRL", &mut query)
        }?;
        Ok(ControlInfo {
            id: query.id,
            minimum: query.minimum,
            maximum: query.maximum,
            step: query.step,
            default_value: query.default_value,
            flags: query.flags,
        })
    }

    /// One `VIDIOC_S_EXT_CTRLS` of `controls` on the current values (`which`
    /// = `V4L2_CTRL_WHICH_CUR_VAL`), in array order; the driver may adjust
    /// the values in place. A refusal is [`UapiError::Controls`], carrying the
    /// errno and the kernel's `error_idx`.
    pub fn set_controls(&self, controls: &mut [ExtControl]) -> Result<(), UapiError> {
        let count = u32::try_from(controls.len()).unwrap_or(u32::MAX);
        let mut request = V4l2ExtControls {
            which: CTRL_WHICH_CUR_VAL,
            count,
            controls: controls.as_mut_ptr() as u64,
            ..V4l2ExtControls::default()
        };
        // SAFETY: S_EXT_CTRLS takes a pointer to a `struct v4l2_ext_controls`,
        // laid out as `V4l2ExtControls` (size and array offset asserted);
        // `controls` points at `count` live packed `ExtControl`s (size
        // asserted) holding integer values only, so the kernel follows no
        // other pointer, and it writes back at most `count` of them.
        match unsafe {
            update::<VIDIOC_S_EXT_CTRLS, _>(self.fd.as_fd(), "VIDIOC_S_EXT_CTRLS", &mut request)
        } {
            Ok(()) => Ok(()),
            Err(error) => Err(UapiError::Controls {
                errno: error.errno().unwrap_or(Errno::IO),
                error_idx: request.error_idx,
                count,
            }),
        }
    }

    /// `VIDIOC_SUBSCRIBE_EVENT` to `V4L2_EVENT_FRAME_SYNC` with `id`.
    pub fn subscribe_frame_sync(&self, id: u32) -> Result<(), UapiError> {
        let mut subscription = V4l2EventSubscription {
            event_type: EVENT_FRAME_SYNC,
            id,
            ..V4l2EventSubscription::default()
        };
        // SAFETY: SUBSCRIBE_EVENT takes a pointer to a `struct
        // v4l2_event_subscription`, laid out as `V4l2EventSubscription` (size
        // asserted); it holds no pointer.
        unsafe {
            update::<VIDIOC_SUBSCRIBE_EVENT, _>(
                self.fd.as_fd(),
                "VIDIOC_SUBSCRIBE_EVENT",
                &mut subscription,
            )
        }
    }

    /// `VIDIOC_UNSUBSCRIBE_EVENT` from `V4L2_EVENT_FRAME_SYNC` with `id`.
    pub fn unsubscribe_frame_sync(&self, id: u32) -> Result<(), UapiError> {
        let mut subscription = V4l2EventSubscription {
            event_type: EVENT_FRAME_SYNC,
            id,
            ..V4l2EventSubscription::default()
        };
        // SAFETY: as in `subscribe_frame_sync`.
        unsafe {
            update::<VIDIOC_UNSUBSCRIBE_EVENT, _>(
                self.fd.as_fd(),
                "VIDIOC_UNSUBSCRIBE_EVENT",
                &mut subscription,
            )
        }
    }

    /// `VIDIOC_DQEVENT`: the oldest queued frame-sync event, `None` when the
    /// queue is empty (ENOENT). Another event type is
    /// [`UapiError::UnexpectedEvent`]: only frame-sync is ever subscribed.
    pub fn dequeue_event(&self) -> Result<Option<FrameSync>, UapiError> {
        let mut event = V4l2Event {
            event_type: 0,
            payload: [0; 8],
            pending: 0,
            sequence: 0,
            timestamp_seconds: 0,
            timestamp_nanoseconds: 0,
            id: 0,
            reserved: [0; 8],
        };
        // SAFETY: DQEVENT takes a pointer to a `struct v4l2_event`, laid out
        // as `V4l2Event` (size and offsets asserted); it holds no pointer.
        match unsafe { update::<VIDIOC_DQEVENT, _>(self.fd.as_fd(), "VIDIOC_DQEVENT", &mut event) }
        {
            Err(UapiError::Ioctl {
                errno: Errno::NOENT,
                ..
            }) => return Ok(None),
            other => other?,
        }
        if event.event_type != EVENT_FRAME_SYNC {
            return Err(UapiError::UnexpectedEvent(event.event_type));
        }
        let seconds = u64::try_from(event.timestamp_seconds).unwrap_or(0);
        let nanos = u64::try_from(event.timestamp_nanoseconds).unwrap_or(0);
        Ok(Some(FrameSync {
            // `v4l2_event_frame_sync.frame_sequence`, the payload's first
            // four bytes: the low half of the first word on little-endian x86-64.
            frame_sequence: event.payload[0] as u32,
            sequence: event.sequence,
            pending: event.pending,
            timestamp_ns: seconds.saturating_mul(1_000_000_000).saturating_add(nanos),
            id: event.id,
        }))
    }
}

impl AsFd for SubdevDevice {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

#[cfg(test)]
mod tests {
    use std::mem::offset_of;

    use super::*;
    use crate::header::Header;

    /// U1 (subdev): sizes, offsets, request numbers and constants against
    /// the installed headers.
    #[test]
    fn the_installed_headers_agree() {
        let Some(header) = Header::read_all(&[
            "/usr/include/linux/v4l2-common.h",
            "/usr/include/linux/v4l2-controls.h",
            "/usr/include/linux/videodev2.h",
            "/usr/include/linux/v4l2-mediabus.h",
            "/usr/include/linux/v4l2-subdev.h",
        ]) else {
            return;
        };
        for (name, request, probe) in [
            (
                "VIDIOC_SUBDEV_QUERYCAP",
                VIDIOC_SUBDEV_QUERYCAP,
                0x8040_5600,
            ),
            ("VIDIOC_SUBDEV_G_FMT", VIDIOC_SUBDEV_G_FMT, 0xc058_5604),
            ("VIDIOC_SUBDEV_S_FMT", VIDIOC_SUBDEV_S_FMT, 0xc058_5605),
            (
                "VIDIOC_SUBDEV_G_ROUTING",
                VIDIOC_SUBDEV_G_ROUTING,
                0xc040_5626,
            ),
            (
                "VIDIOC_SUBDEV_S_ROUTING",
                VIDIOC_SUBDEV_S_ROUTING,
                0xc040_5627,
            ),
            (
                "VIDIOC_SUBDEV_S_CLIENT_CAP",
                VIDIOC_SUBDEV_S_CLIENT_CAP,
                0xc008_5666,
            ),
            ("VIDIOC_S_EXT_CTRLS", VIDIOC_S_EXT_CTRLS, 0xc020_5648),
            ("VIDIOC_QUERY_EXT_CTRL", VIDIOC_QUERY_EXT_CTRL, 0xc0e8_5667),
            ("VIDIOC_DQEVENT", VIDIOC_DQEVENT, 0x8088_5659),
            (
                "VIDIOC_SUBSCRIBE_EVENT",
                VIDIOC_SUBSCRIBE_EVENT,
                0x4020_565a,
            ),
            (
                "VIDIOC_UNSUBSCRIBE_EVENT",
                VIDIOC_UNSUBSCRIBE_EVENT,
                0x4020_565b,
            ),
            (
                "VIDIOC_SUBDEV_ENUM_MBUS_CODE",
                VIDIOC_SUBDEV_ENUM_MBUS_CODE,
                0xc030_5602,
            ),
            (
                "VIDIOC_SUBDEV_ENUM_FRAME_SIZE",
                VIDIOC_SUBDEV_ENUM_FRAME_SIZE,
                0xc040_564a,
            ),
            (
                "VIDIOC_SUBDEV_G_SELECTION",
                VIDIOC_SUBDEV_G_SELECTION,
                0xc040_563d,
            ),
        ] {
            assert_eq!(header.ioctl(name).unwrap(), request, "{name}");
            assert_eq!(request, probe, "{name} against the C probe");
        }
        for (name, size) in [
            ("v4l2_subdev_capability", size_of::<V4l2SubdevCapability>()),
            (
                "v4l2_subdev_client_capability",
                size_of::<V4l2SubdevClientCapability>(),
            ),
            ("v4l2_mbus_framefmt", size_of::<V4l2MbusFramefmt>()),
            ("v4l2_subdev_format", size_of::<V4l2SubdevFormat>()),
            ("v4l2_subdev_route", size_of::<Route>()),
            ("v4l2_subdev_routing", size_of::<V4l2SubdevRouting>()),
            ("v4l2_ext_control", size_of::<ExtControl>()),
            ("v4l2_ext_controls", size_of::<V4l2ExtControls>()),
            ("v4l2_query_ext_ctrl", size_of::<V4l2QueryExtCtrl>()),
            ("v4l2_event", size_of::<V4l2Event>()),
            (
                "v4l2_event_subscription",
                size_of::<V4l2EventSubscription>(),
            ),
            (
                "v4l2_subdev_mbus_code_enum",
                size_of::<V4l2SubdevMbusCodeEnum>(),
            ),
            (
                "v4l2_subdev_frame_size_enum",
                size_of::<V4l2SubdevFrameSizeEnum>(),
            ),
            ("v4l2_subdev_selection", size_of::<V4l2SubdevSelection>()),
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
            "v4l2_mbus_framefmt",
            &[
                ("code", offset_of!(V4l2MbusFramefmt, code)),
                ("field", offset_of!(V4l2MbusFramefmt, field)),
                ("quantization", offset_of!(V4l2MbusFramefmt, quantization)),
            ],
        );
        offsets(
            "v4l2_subdev_format",
            &[
                ("format", offset_of!(V4l2SubdevFormat, format)),
                ("stream", offset_of!(V4l2SubdevFormat, stream)),
            ],
        );
        offsets(
            "v4l2_subdev_routing",
            &[
                ("routes", offset_of!(V4l2SubdevRouting, routes)),
                ("num_routes", offset_of!(V4l2SubdevRouting, num_routes)),
            ],
        );
        offsets(
            "v4l2_ext_control",
            &[("reserved2", offset_of!(ExtControl, reserved2))],
        );
        offsets(
            "v4l2_ext_controls",
            &[
                ("error_idx", offset_of!(V4l2ExtControls, error_idx)),
                ("controls", offset_of!(V4l2ExtControls, controls)),
            ],
        );
        offsets(
            "v4l2_query_ext_ctrl",
            &[
                ("minimum", offset_of!(V4l2QueryExtCtrl, minimum)),
                ("default_value", offset_of!(V4l2QueryExtCtrl, default_value)),
                ("flags", offset_of!(V4l2QueryExtCtrl, flags)),
            ],
        );
        offsets(
            "v4l2_event",
            &[
                ("u", offset_of!(V4l2Event, payload)),
                ("pending", offset_of!(V4l2Event, pending)),
                ("sequence", offset_of!(V4l2Event, sequence)),
                ("timestamp", offset_of!(V4l2Event, timestamp_seconds)),
                ("id", offset_of!(V4l2Event, id)),
            ],
        );
        for (name, value) in [
            ("V4L2_SUBDEV_CAP_STREAMS", u64::from(SUBDEV_CAP_STREAMS)),
            ("V4L2_SUBDEV_CLIENT_CAP_STREAMS", CLIENT_CAP_STREAMS),
            ("V4L2_SUBDEV_ROUTE_FL_ACTIVE", u64::from(ROUTE_ACTIVE)),
            ("V4L2_CTRL_WHICH_CUR_VAL", u64::from(CTRL_WHICH_CUR_VAL)),
            ("V4L2_CTRL_FLAG_READ_ONLY", u64::from(CTRL_FLAG_READ_ONLY)),
            ("V4L2_EVENT_FRAME_SYNC", u64::from(EVENT_FRAME_SYNC)),
        ] {
            assert_eq!(header.constant(name).unwrap(), value, "{name}");
        }
        // Control ids are sums of class bases the reader evaluates.
        for (name, value) in [
            ("V4L2_CID_EXPOSURE", CID_EXPOSURE),
            ("V4L2_CID_VBLANK", CID_VBLANK),
            ("V4L2_CID_ANALOGUE_GAIN", CID_ANALOGUE_GAIN),
            ("V4L2_CID_LINK_FREQ", CID_LINK_FREQ),
            ("V4L2_CID_PIXEL_RATE", CID_PIXEL_RATE),
            ("V4L2_CID_TEST_PATTERN", CID_TEST_PATTERN),
            ("V4L2_CID_DIGITAL_GAIN", CID_DIGITAL_GAIN),
            ("V4L2_CID_HFLIP", CID_HFLIP),
            ("V4L2_CID_VFLIP", CID_VFLIP),
            ("V4L2_CID_HBLANK", CID_HBLANK),
            ("V4L2_CID_CAMERA_ORIENTATION", CID_CAMERA_ORIENTATION),
            (
                "V4L2_CID_CAMERA_SENSOR_ROTATION",
                CID_CAMERA_SENSOR_ROTATION,
            ),
            ("V4L2_SEL_TGT_CROP_DEFAULT", SEL_TGT_CROP_DEFAULT),
            ("V4L2_SEL_TGT_NATIVE_SIZE", SEL_TGT_NATIVE_SIZE),
        ] {
            assert_eq!(
                header.constant(name).unwrap(),
                u64::from(value),
                "{name} (the C probe's value)"
            );
        }
        // An enum value and a media-bus code the probe printed.
        assert_eq!((FORMAT_ACTIVE, MBUS_SGRBG10_1X10), (1, 0x300a));
    }

    #[test]
    fn a_control_keeps_its_32_bit_value() {
        let control = ExtControl::new(CID_VBLANK, -324);
        assert_eq!((control.id(), control.value()), (CID_VBLANK, -324));
        let control = ExtControl::new(CID_EXPOSURE, 2496);
        assert_eq!(control.value(), 2496);
    }
}
