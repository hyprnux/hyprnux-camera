//! Datagrams to messages and back.
//!
//! Header (16 bytes, little-endian): magic u32, type u16, flags u16 (0 in
//! version 1), body length u32, request id u32. Bodies are fixed layouts,
//! little-endian; a string is a length byte (u16 for the options and the
//! 1.1 texts) then its bytes; a list is a count byte then its items. Every
//! count and length is checked against its bound before anything is
//! allocated.
//!
//! The 1.1 fields follow a 1.0 body, and only when present, so a body
//! without them is the 1.0 one byte for byte:
//! - the options (OpenStream, SetOptions): a flags byte (1: the user's
//!   preset, 2: the sensor text; never 0), then the preset's name and text,
//!   then the sensor text;
//! - Cameras: one sensor name per camera (empty for none; never all empty);
//! - CameraChanged: the sensor name (never empty).

use std::num::{NonZeroU32, NonZeroU64};
use std::os::fd::OwnedFd;

use crate::layout::{Layout, PixelFormat, Plane};
use crate::message::{
    AddBuffers, CameraChanged, CameraInfo, CameraList, Envelope, FrameReady, Hello, Message,
    MessageClass, MessageKind, OpenStream, SetOptions, SlotBuffer, Status, StreamOpened, Welcome,
};
use crate::socket::Side;
use crate::types::{
    BufferCount, CameraChange, CameraId, CameraKind, ClientName, Features, FormatSet, Fraction,
    FrameFlags, FrameRateRange, InvalidValue, LayoutKind, Location, MemoryKind, RefuseReason, Role,
    SensorName, SensorText, Size, SizeList, SlotId, SlotSet, StopReason, StreamOptions,
    StreamState, UserPreset, Version,
};

/// The options' 1.1 flags byte: the user's preset follows.
const HAS_PRESET: u8 = 1;
/// The options' 1.1 flags byte: the sensor text follows.
const HAS_SENSOR: u8 = 2;
use crate::{HEADER_BYTES, MAGIC, MAX_DATAGRAM_BYTES, MAX_FDS};

/// Why a datagram was refused. The receiver closes the connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecodeError {
    /// Fewer bytes than a header.
    #[error("datagram of {0} bytes, shorter than the header")]
    Short(usize),
    /// More bytes than the largest datagram (or MSG_TRUNC).
    #[error("datagram longer than {MAX_DATAGRAM_BYTES} bytes")]
    Oversized,
    /// More descriptors than [`MAX_FDS`] (or MSG_CTRUNC).
    #[error("more than {MAX_FDS} descriptors")]
    TooManyFds,
    /// Ancillary data other than SCM_RIGHTS.
    #[error("ancillary data other than SCM_RIGHTS")]
    Ancillary,
    /// Not our magic.
    #[error("bad magic {0:#010x}")]
    Magic(u32),
    /// A type this version does not define.
    #[error("unknown message type {0}")]
    UnknownType(u16),
    /// Header flags set; version 1 defines none.
    #[error("{kind:?}: header flags {flags:#06x}")]
    Flags {
        /// The message.
        kind: MessageKind,
        /// The flags.
        flags: u16,
    },
    /// The declared body length is not the datagram's.
    #[error("{kind:?}: body length {declared}, datagram body {actual}")]
    BodyLength {
        /// The message.
        kind: MessageKind,
        /// From the header.
        declared: u32,
        /// From the datagram.
        actual: usize,
    },
    /// The peer's side never sends this message.
    #[error("{kind:?} from the {sender:?} side")]
    WrongSide {
        /// The message.
        kind: MessageKind,
        /// The peer's side.
        sender: Side,
    },
    /// A request or reply without an id, or an event with one.
    #[error("{kind:?}: request id {id} does not fit its class")]
    RequestId {
        /// The message.
        kind: MessageKind,
        /// The id.
        id: u32,
    },
    /// A missing or extra descriptor.
    #[error("{kind:?}: {got} descriptors, {expected} expected")]
    Fds {
        /// The message.
        kind: MessageKind,
        /// What the body asks for.
        expected: usize,
        /// What came.
        got: usize,
    },
    /// The body ends inside a field.
    #[error("{kind:?}: body ends early")]
    Truncated {
        /// The message.
        kind: MessageKind,
    },
    /// Bytes after the last field.
    #[error("{kind:?}: {extra} bytes after the body")]
    Trailing {
        /// The message.
        kind: MessageKind,
        /// How many.
        extra: usize,
    },
    /// A field out of its bounds.
    #[error("{kind:?}: invalid {field}")]
    Field {
        /// The message.
        kind: MessageKind,
        /// Which field.
        field: &'static str,
    },
}

/// Writes `envelope` into `out` and returns the datagram's length. It cannot
/// fail: every value is valid by construction and every body fits (a test
/// checks the largest of each). Its descriptors are [`Message::fds`].
pub fn encode(envelope: &Envelope, out: &mut [u8; MAX_DATAGRAM_BYTES]) -> usize {
    let mut writer = Writer {
        out,
        at: HEADER_BYTES,
    };
    write_body(envelope.message(), &mut writer);
    let end = writer.at;
    let body = (end - HEADER_BYTES) as u32;
    let id = envelope.id().map_or(0, NonZeroU32::get);
    out[0..4].copy_from_slice(&MAGIC.to_le_bytes());
    out[4..6].copy_from_slice(&envelope.message().kind().code().to_le_bytes());
    out[6..8].copy_from_slice(&0u16.to_le_bytes());
    out[8..12].copy_from_slice(&body.to_le_bytes());
    out[12..16].copy_from_slice(&id.to_le_bytes());
    end
}

/// Reads one datagram sent by `sender`, with the descriptors that came with
/// it, and validates it whole. On error the descriptors are closed.
pub fn decode(datagram: &[u8], fds: Vec<OwnedFd>, sender: Side) -> Result<Envelope, DecodeError> {
    if datagram.len() > MAX_DATAGRAM_BYTES {
        return Err(DecodeError::Oversized);
    }
    if fds.len() > MAX_FDS {
        return Err(DecodeError::TooManyFds);
    }
    let Some((header, body)) = datagram.split_first_chunk::<HEADER_BYTES>() else {
        return Err(DecodeError::Short(datagram.len()));
    };
    let half = |at: usize| u16::from_le_bytes([header[at], header[at + 1]]);
    let word = |at: usize| {
        u32::from_le_bytes([header[at], header[at + 1], header[at + 2], header[at + 3]])
    };
    let magic = word(0);
    if magic != MAGIC {
        return Err(DecodeError::Magic(magic));
    }
    let kind = MessageKind::from_code(half(4)).ok_or(DecodeError::UnknownType(half(4)))?;
    let flags = half(6);
    if flags != 0 {
        return Err(DecodeError::Flags { kind, flags });
    }
    let declared = word(8);
    if usize::try_from(declared) != Ok(body.len()) {
        return Err(DecodeError::BodyLength {
            kind,
            declared,
            actual: body.len(),
        });
    }
    if kind.sender() != sender {
        return Err(DecodeError::WrongSide { kind, sender });
    }
    let raw_id = word(12);
    let id = NonZeroU32::new(raw_id);
    if id.is_none() != (kind.class() == MessageClass::Event) {
        return Err(DecodeError::RequestId { kind, id: raw_id });
    }
    if kind != MessageKind::AddBuffers && !fds.is_empty() {
        return Err(DecodeError::Fds {
            kind,
            expected: 0,
            got: fds.len(),
        });
    }
    let mut reader = Reader { rest: body, kind };
    let message = read_body(&mut reader, fds)?;
    reader.finish()?;
    Envelope::new(id, message).map_err(|_| DecodeError::RequestId { kind, id: raw_id })
}

struct Writer<'a> {
    out: &'a mut [u8; MAX_DATAGRAM_BYTES],
    at: usize,
}

impl Writer<'_> {
    fn put(&mut self, bytes: &[u8]) {
        let end = self.at + bytes.len();
        self.out[self.at..end].copy_from_slice(bytes);
        self.at = end;
    }

    fn u8(&mut self, value: u8) {
        self.put(&[value]);
    }

    fn u16(&mut self, value: u16) {
        self.put(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.put(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.put(&value.to_le_bytes());
    }

    /// A string of at most 255 bytes (every bound below that).
    fn short_str(&mut self, text: &str) {
        self.u8(text.len() as u8);
        self.put(text.as_bytes());
    }

    fn size(&mut self, size: Size) {
        self.u16(size.width());
        self.u16(size.height());
    }

    fn rates(&mut self, rates: FrameRateRange) {
        for fraction in [rates.min(), rates.max()] {
            self.u32(fraction.num());
            self.u32(fraction.den());
        }
    }

    fn camera(&mut self, camera: &CameraInfo) {
        self.short_str(camera.id.as_str());
        self.u8(camera.kind.code());
        self.u8(camera.location.code());
        self.u8(camera.formats.bits());
        self.u8(camera.sizes.as_slice().len() as u8);
        for &size in camera.sizes.as_slice() {
            self.size(size);
        }
        self.rates(camera.rates);
    }

    /// A text of at most 65535 bytes (every bound below that).
    fn wide_str(&mut self, text: &str) {
        self.u16(text.len() as u16);
        self.put(text.as_bytes());
    }

    /// The options text, then the 1.1 texts when there are any.
    fn options(&mut self, options: &StreamOptions) {
        self.wide_str(options.as_str());
        let flags = (u8::from(options.preset().is_some()) * HAS_PRESET)
            | (u8::from(options.sensor().is_some()) * HAS_SENSOR);
        if flags == 0 {
            return;
        }
        self.u8(flags);
        if let Some(preset) = options.preset() {
            self.short_str(preset.name());
            self.wide_str(preset.text());
        }
        if let Some(sensor) = options.sensor() {
            self.wide_str(sensor.as_str());
        }
    }
}

fn write_body(message: &Message, w: &mut Writer<'_>) {
    match message {
        Message::Hello(hello) => {
            w.u16(hello.version.major);
            w.u16(hello.version.minor);
            w.u8(hello.role.code());
            w.short_str(hello.name.as_str());
        }
        Message::Welcome(welcome) => {
            w.u16(welcome.version.major);
            w.u16(welcome.version.minor);
            w.u64(welcome.features.bits());
        }
        Message::Refused(reason) => w.u8(reason.code()),
        Message::Ack
        | Message::ListCameras
        | Message::GetStatus
        | Message::Start
        | Message::Stop
        | Message::Close => {}
        Message::Cameras(list) => {
            let cameras = list.as_slice();
            w.u8(cameras.len() as u8);
            for camera in cameras {
                w.camera(camera);
            }
            if cameras.iter().any(|camera| camera.sensor.is_some()) {
                for camera in cameras {
                    w.short_str(camera.sensor.as_ref().map_or("", SensorName::as_str));
                }
            }
        }
        Message::CameraChanged(changed) => {
            w.u8(changed.change.code());
            w.camera(&changed.camera);
            if let Some(sensor) = &changed.camera.sensor {
                w.short_str(sensor.as_str());
            }
        }
        Message::Status(status) => {
            w.u8(status.stream.code());
            w.u64(status.frames_ready);
            w.u64(status.outputs_skipped);
        }
        Message::OpenStream(open) => {
            w.short_str(open.camera.as_str());
            w.size(open.size);
            w.u32(open.format.fourcc());
            w.u8(open.memory.code());
            w.u8(open.layout.code());
            w.u8(open.buffers.get());
            w.rates(open.rates);
            w.options(&open.options);
        }
        Message::SetOptions(set) => {
            w.short_str(set.camera.as_str());
            w.options(&set.options);
        }
        Message::StreamOpened(opened) => {
            let layout = &opened.layout;
            w.u32(layout.format().fourcc());
            w.size(layout.size());
            w.u8(layout.planes().len() as u8);
            for plane in layout.planes() {
                w.u32(plane.offset);
                w.u32(plane.stride);
            }
            w.u32(layout.buffer_size());
            w.u8(opened.slots.bits());
        }
        Message::AddBuffers(add) => {
            w.u8(add.memory().code());
            w.u8(add.slots().bits());
        }
        Message::FrameReady(frame) => {
            w.u8(frame.slot.index());
            w.u8(frame.flags.bits());
            w.u64(frame.sequence);
            w.u64(frame.timestamp_ns);
            w.u64(frame.duration_ns.get());
            w.u64(frame.exposure_ns);
            w.u32(frame.gain_milli.get());
            w.u32(frame.outputs_skipped);
        }
        Message::ReleaseBuffer(slot) => w.u8(slot.index()),
        Message::StreamStopped(reason) => w.u8(reason.code()),
    }
}

struct Reader<'a> {
    rest: &'a [u8],
    kind: MessageKind,
}

impl<'a> Reader<'a> {
    fn array<const N: usize>(&mut self) -> Result<[u8; N], DecodeError> {
        let (head, rest) = self
            .rest
            .split_first_chunk::<N>()
            .ok_or(DecodeError::Truncated { kind: self.kind })?;
        self.rest = rest;
        Ok(*head)
    }

    fn bytes(&mut self, len: usize) -> Result<&'a [u8], DecodeError> {
        let (head, rest) = self
            .rest
            .split_at_checked(len)
            .ok_or(DecodeError::Truncated { kind: self.kind })?;
        self.rest = rest;
        Ok(head)
    }

    fn u8(&mut self) -> Result<u8, DecodeError> {
        Ok(u8::from_le_bytes(self.array()?))
    }

    fn u16(&mut self) -> Result<u16, DecodeError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, DecodeError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, DecodeError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn check<T>(&self, value: Result<T, InvalidValue>) -> Result<T, DecodeError> {
        value.map_err(|e| DecodeError::Field {
            kind: self.kind,
            field: e.what,
        })
    }

    fn code<T>(
        &mut self,
        from_code: fn(u8) -> Option<T>,
        field: &'static str,
    ) -> Result<T, DecodeError> {
        let code = self.u8()?;
        from_code(code).ok_or(DecodeError::Field {
            kind: self.kind,
            field,
        })
    }

    /// UTF-8 of at most `max` bytes after its length (one byte, two when
    /// `wide`); the bound is checked before anything is read or allocated.
    fn text(
        &mut self,
        max: usize,
        wide: bool,
        field: &'static str,
    ) -> Result<&'a str, DecodeError> {
        let len = if wide {
            usize::from(self.u16()?)
        } else {
            usize::from(self.u8()?)
        };
        if len > max {
            return Err(DecodeError::Field {
                kind: self.kind,
                field,
            });
        }
        let bytes = self.bytes(len)?;
        std::str::from_utf8(bytes).map_err(|_| DecodeError::Field {
            kind: self.kind,
            field,
        })
    }

    fn size(&mut self) -> Result<Size, DecodeError> {
        let width = self.u16()?;
        let height = self.u16()?;
        self.check(Size::new(width, height))
    }

    fn rates(&mut self) -> Result<FrameRateRange, DecodeError> {
        let min = Fraction::new(self.u32()?, self.u32()?);
        let min = self.check(min)?;
        let max = Fraction::new(self.u32()?, self.u32()?);
        let max = self.check(max)?;
        self.check(FrameRateRange::new(min, max))
    }

    fn camera(&mut self) -> Result<CameraInfo, DecodeError> {
        let id = self.text(CameraId::MAX_BYTES, false, "camera id")?;
        let id = self.check(CameraId::new(id))?;
        let kind = self.code(CameraKind::from_code, "camera kind")?;
        let location = self.code(Location::from_code, "location")?;
        let formats = FormatSet::from_bits(self.u8()?);
        let formats = self.check(formats)?;
        let count = usize::from(self.u8()?);
        if !(1..=SizeList::MAX).contains(&count) {
            return Err(DecodeError::Field {
                kind: self.kind,
                field: "size list",
            });
        }
        let mut sizes = Vec::with_capacity(count);
        for _ in 0..count {
            sizes.push(self.size()?);
        }
        let sizes = self.check(SizeList::new(sizes))?;
        let rates = self.rates()?;
        Ok(CameraInfo {
            id,
            kind,
            location,
            formats,
            sizes,
            rates,
            sensor: None,
        })
    }

    /// A sensor name (1.1); empty is `None` where `empty` allows it.
    fn sensor(&mut self, empty: bool) -> Result<Option<SensorName>, DecodeError> {
        let name = self.text(SensorName::MAX_BYTES, false, "sensor name")?;
        if name.is_empty() && empty {
            return Ok(None);
        }
        self.check(SensorName::new(name)).map(Some)
    }

    /// The options text, then the 1.1 texts when bytes are left (the
    /// options end the body).
    fn options(&mut self) -> Result<StreamOptions, DecodeError> {
        let text = self.text(StreamOptions::MAX_BYTES, true, "stream options")?;
        let options = self.check(StreamOptions::new(text.to_owned()))?;
        if self.rest.is_empty() {
            return Ok(options);
        }
        let flags = self.u8()?;
        if flags == 0 || flags & !(HAS_PRESET | HAS_SENSOR) != 0 {
            return Err(DecodeError::Field {
                kind: self.kind,
                field: "options flags",
            });
        }
        let preset = if flags & HAS_PRESET != 0 {
            let name = self.text(UserPreset::NAME_MAX_BYTES, false, "preset name")?;
            let text = self.text(UserPreset::MAX_BYTES, true, "preset text")?;
            Some(self.check(UserPreset::new(name, text.to_owned()))?)
        } else {
            None
        };
        let sensor = if flags & HAS_SENSOR != 0 {
            let text = self.text(SensorText::MAX_BYTES, true, "sensor text")?;
            Some(self.check(SensorText::new(text.to_owned()))?)
        } else {
            None
        };
        Ok(options.with_preset(preset).with_sensor(sensor))
    }

    fn finish(self) -> Result<(), DecodeError> {
        if self.rest.is_empty() {
            Ok(())
        } else {
            Err(DecodeError::Trailing {
                kind: self.kind,
                extra: self.rest.len(),
            })
        }
    }
}

fn read_body(r: &mut Reader<'_>, fds: Vec<OwnedFd>) -> Result<Message, DecodeError> {
    let kind = r.kind;
    let field = |field: &'static str| DecodeError::Field { kind, field };
    Ok(match kind {
        MessageKind::Hello => {
            let version = Version {
                major: r.u16()?,
                minor: r.u16()?,
            };
            let role = r.code(Role::from_code, "role")?;
            let name = r.text(ClientName::MAX_BYTES, false, "client name")?;
            let name = r.check(ClientName::new(name))?;
            Message::Hello(Hello {
                version,
                role,
                name,
            })
        }
        MessageKind::Welcome => {
            let version = Version {
                major: r.u16()?,
                minor: r.u16()?,
            };
            let features = Features::from_bits(r.u64()?);
            let features = r.check(features)?;
            Message::Welcome(Welcome { version, features })
        }
        MessageKind::Refused => Message::Refused(r.code(RefuseReason::from_code, "reason")?),
        MessageKind::Ack => Message::Ack,
        MessageKind::ListCameras => Message::ListCameras,
        MessageKind::GetStatus => Message::GetStatus,
        MessageKind::Start => Message::Start,
        MessageKind::Stop => Message::Stop,
        MessageKind::Close => Message::Close,
        MessageKind::Cameras => {
            let count = usize::from(r.u8()?);
            if count > CameraList::MAX {
                return Err(field("camera list"));
            }
            let mut cameras = Vec::with_capacity(count);
            for _ in 0..count {
                cameras.push(r.camera()?);
            }
            if !r.rest.is_empty() {
                for camera in &mut cameras {
                    camera.sensor = r.sensor(true)?;
                }
                if cameras.iter().all(|camera| camera.sensor.is_none()) {
                    return Err(field("sensor names"));
                }
            }
            Message::Cameras(r.check(CameraList::new(cameras))?)
        }
        MessageKind::CameraChanged => {
            let change = r.code(CameraChange::from_code, "change")?;
            let mut camera = r.camera()?;
            if !r.rest.is_empty() {
                camera.sensor = r.sensor(false)?;
            }
            Message::CameraChanged(CameraChanged { change, camera })
        }
        MessageKind::Status => {
            let stream = r.code(StreamState::from_code, "stream state")?;
            Message::Status(Status {
                stream,
                frames_ready: r.u64()?,
                outputs_skipped: r.u64()?,
            })
        }
        MessageKind::OpenStream => {
            let camera = r.text(CameraId::MAX_BYTES, false, "camera id")?;
            let camera = r.check(CameraId::new(camera))?;
            let size = r.size()?;
            let format = PixelFormat::from_fourcc(r.u32()?).ok_or(field("format"))?;
            let memory = r.code(MemoryKind::from_code, "memory kind")?;
            let layout = r.code(LayoutKind::from_code, "layout kind")?;
            let buffers = BufferCount::new(r.u8()?);
            let buffers = r.check(buffers)?;
            let rates = r.rates()?;
            let options = r.options()?;
            Message::OpenStream(OpenStream {
                camera,
                size,
                format,
                memory,
                layout,
                rates,
                buffers,
                options,
            })
        }
        MessageKind::StreamOpened => {
            let format = PixelFormat::from_fourcc(r.u32()?).ok_or(field("format"))?;
            let size = r.size()?;
            let count = usize::from(r.u8()?);
            if count != format.plane_count() {
                return Err(field("plane count"));
            }
            let mut planes = [Plane::default(); 3];
            for plane in planes.iter_mut().take(count) {
                *plane = Plane {
                    offset: r.u32()?,
                    stride: r.u32()?,
                };
            }
            let buffer_size = r.u32()?;
            let layout = r.check(Layout::new(format, size, &planes[..count], buffer_size))?;
            let slots = SlotSet::from_bits(r.u8()?);
            let slots = r.check(slots)?;
            Message::StreamOpened(StreamOpened { layout, slots })
        }
        MessageKind::AddBuffers => {
            let memory = r.code(MemoryKind::from_code, "memory kind")?;
            let slots = SlotSet::from_bits(r.u8()?);
            let slots = r.check(slots)?;
            let expected = slots.count() * memory.fds_per_slot();
            if fds.len() != expected {
                return Err(DecodeError::Fds {
                    kind,
                    expected,
                    got: fds.len(),
                });
            }
            let mut fds = fds.into_iter();
            let mut buffers = Vec::with_capacity(slots.count());
            for slot in slots.iter() {
                let missing = DecodeError::Fds {
                    kind,
                    expected,
                    got: 0,
                };
                let memfd = fds.next().ok_or(missing)?;
                let udmabuf = match memory {
                    MemoryKind::MemfdUdmabuf => Some(fds.next().ok_or(missing)?),
                    MemoryKind::Memfd => None,
                };
                buffers.push(SlotBuffer {
                    slot,
                    memfd,
                    udmabuf,
                });
            }
            Message::AddBuffers(r.check(AddBuffers::new(memory, buffers))?)
        }
        MessageKind::FrameReady => {
            let slot = SlotId::new(r.u8()?);
            let slot = r.check(slot)?;
            let flags = FrameFlags::from_bits(r.u8()?);
            let flags = r.check(flags)?;
            let sequence = r.u64()?;
            let timestamp_ns = r.u64()?;
            let duration_ns = NonZeroU64::new(r.u64()?).ok_or(field("frame duration"))?;
            let exposure_ns = r.u64()?;
            let gain_milli = NonZeroU32::new(r.u32()?).ok_or(field("gain"))?;
            let outputs_skipped = r.u32()?;
            Message::FrameReady(FrameReady {
                slot,
                sequence,
                timestamp_ns,
                duration_ns,
                exposure_ns,
                gain_milli,
                outputs_skipped,
                flags,
            })
        }
        MessageKind::ReleaseBuffer => {
            let slot = SlotId::new(r.u8()?);
            Message::ReleaseBuffer(r.check(slot)?)
        }
        MessageKind::StreamStopped => {
            Message::StreamStopped(r.code(StopReason::from_code, "stop reason")?)
        }
        MessageKind::SetOptions => {
            let camera = r.text(CameraId::MAX_BYTES, false, "camera id")?;
            let camera = r.check(CameraId::new(camera))?;
            let options = r.options()?;
            Message::SetOptions(SetOptions { camera, options })
        }
    })
}
