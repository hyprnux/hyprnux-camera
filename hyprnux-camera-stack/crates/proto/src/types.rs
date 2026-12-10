//! Validated newtypes of the protocol: every identifier and every bounded
//! quantity. A value of one of these types is valid; a constructor refuses
//! anything else with an [`InvalidValue`] naming what failed, and the decoder
//! goes through the same constructors.

use std::cmp::Ordering;
use std::num::NonZeroU32;
use std::ops::BitOr;

use crate::layout::PixelFormat;

/// A value outside its type's bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("invalid {what}")]
pub struct InvalidValue {
    /// The field or type that failed.
    pub what: &'static str,
}

pub(crate) const fn invalid(what: &'static str) -> InvalidValue {
    InvalidValue { what }
}

/// A request's id, echoed by its reply; `None` (0 on the wire) on events and
/// notifications. A client numbers its requests itself, from 1.
pub type RequestId = Option<NonZeroU32>;

/// A protocol version. Any pair is representable; [`crate::negotiate_minor`]
/// decides which ones talk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Version {
    /// Must be equal on both sides.
    pub major: u16,
    /// Each side serves its own minor and the one before it.
    pub minor: u16,
}

/// A one-byte enumeration on the wire: codes from 1, 0 is never valid.
macro_rules! wire_enum {
    ($(#[$meta:meta])* $name:ident { $($(#[$vmeta:meta])* $variant:ident = $code:literal,)+ }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum $name {
            $($(#[$vmeta])* $variant = $code,)+
        }

        impl $name {
            /// Its byte on the wire.
            pub fn code(self) -> u8 {
                self as u8
            }

            /// The value a wire byte names, if any.
            pub fn from_code(code: u8) -> Option<Self> {
                match code {
                    $($code => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

wire_enum! {
    /// What a client asks to be (Hello). [`crate::grant`] decides.
    Role {
        /// The per-user relay: the uid owning the seat's active session.
        Relay = 1,
        /// Version and health for any local uid; status and cameras for the
        /// active-session uid and root.
        Control = 2,
        /// State-changing commands, uid 0 only.
        Admin = 3,
    }
}

wire_enum! {
    /// Why the daemon refuses a request (the reply `Refused`).
    RefuseReason {
        /// No common protocol version; the connection closes after it.
        Version = 1,
        /// The peer's uid may not have this role, or the role may not send
        /// this request.
        Role = 2,
        /// The camera is streaming for another relay, or a per-uid or total
        /// cap is reached.
        Busy = 3,
        /// The request does not fit the connection's phase ([`crate::Phase`]).
        State = 4,
        /// No camera has this id.
        UnknownCamera = 5,
        /// Size, format, memory kind, frame rate or buffer count not offered.
        Unsupported = 6,
        /// The buffer set failed validation (seals, sizes, provenance,
        /// import); it is refused whole.
        InvalidBuffers = 7,
        /// The stream options are not a valid options document.
        InvalidOptions = 8,
        /// The daemon failed on its side; its journal says why.
        Internal = 9,
    }
}

wire_enum! {
    /// Why the daemon closed a stream on its own (`StreamStopped`). The
    /// stream is gone: slots and imports are dropped, and a new stream
    /// starts again with OpenStream.
    StopReason {
        /// An admin or control command stopped it.
        Requested = 1,
        /// The relay's uid no longer owns the seat's active session: the
        /// relay removes its node at once.
        SeatInactive = 2,
        /// The system is going to sleep.
        Suspend = 3,
        /// The camera disappeared (unbind, unplug).
        DeviceGone = 4,
        /// The stack is switching to libcamera mode.
        ModeSwitch = 5,
        /// The camera was taken by another holder.
        Busy = 6,
        /// The pipeline failed; the daemon's journal says why.
        Error = 7,
    }
}

wire_enum! {
    /// The sensor's light.
    CameraKind {
        /// A color sensor: the only kind the relay publishes.
        Color = 1,
        /// An infrared sensor: never published as a camera.
        Infrared = 2,
    }
}

wire_enum! {
    /// Where the camera faces.
    Location {
        /// Built in, facing the user.
        Front = 1,
        /// Built in, facing away.
        Back = 2,
        /// Not built in (and the virtual pipeline).
        External = 3,
    }
}

wire_enum! {
    /// What happened to a camera (`CameraChanged`).
    CameraChange {
        /// It appeared.
        Added = 1,
        /// It disappeared; the info is its last.
        Removed = 2,
        /// Its sizes, formats or timing changed.
        Changed = 3,
    }
}

wire_enum! {
    /// How the relay supplies the output ring (OpenStream, AddBuffers).
    MemoryKind {
        /// Per slot, a sealed memfd and the udmabuf made from it: consumers
        /// get DmaBuf or MemFd over the same pages.
        MemfdUdmabuf = 1,
        /// Per slot, a sealed memfd only (no udmabuf access): MemFd
        /// consumers only.
        Memfd = 2,
    }
}

wire_enum! {
    /// Which layout the relay asks for its ring (OpenStream); the daemon
    /// builds it with [`crate::Layout::of_kind`].
    LayoutKind {
        /// The stack's DMA layout ([`crate::Layout::linear`] at the default
        /// A): rows padded to A, each plane at a page. For DmaBuf consumers.
        Linear = 1,
        /// Planes back to back, each stride its row's bytes, only the buffer
        /// rounded to a page ([`crate::Layout::packed`]): the frame a memory
        /// consumer reading one block expects (libwebrtc). For MemFd
        /// consumers.
        Packed = 2,
    }
}

impl MemoryKind {
    /// Descriptors per slot in AddBuffers: the memfd, then its udmabuf.
    pub fn fds_per_slot(self) -> usize {
        match self {
            Self::MemfdUdmabuf => 2,
            Self::Memfd => 1,
        }
    }
}

wire_enum! {
    /// The stream of the relay's connection, in `Status`.
    StreamState {
        /// No stream.
        Idle = 1,
        /// Opened (layout sent), buffers maybe added, not streaming.
        Opened = 2,
        /// Frames flowing.
        Streaming = 3,
    }
}

/// A slot of a stream's output ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotId(u8);

impl SlotId {
    /// Slots are 0 to 7.
    pub const COUNT: u8 = 8;

    /// The slot of this index.
    pub fn new(index: u8) -> Result<Self, InvalidValue> {
        if index < Self::COUNT {
            Ok(Self(index))
        } else {
            Err(invalid("slot id"))
        }
    }

    /// Its index, below [`SlotId::COUNT`].
    pub fn index(self) -> u8 {
        self.0
    }
}

/// How many output buffers a stream asks for (SPA_PARAM_Buffers: 2 to 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BufferCount(u8);

impl BufferCount {
    /// The fewest buffers of a ring.
    pub const MIN: u8 = 2;
    /// The most buffers of a ring.
    pub const MAX: u8 = SlotId::COUNT;

    /// A count in `MIN..=MAX`.
    pub fn new(count: u8) -> Result<Self, InvalidValue> {
        if (Self::MIN..=Self::MAX).contains(&count) {
            Ok(Self(count))
        } else {
            Err(invalid("buffer count"))
        }
    }

    /// The count.
    pub fn get(self) -> u8 {
        self.0
    }
}

/// The slots of one stream's ring, as a bit set (bit i is slot i): 2 to 8
/// distinct slots, in ascending order when iterated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SlotSet(u8);

impl SlotSet {
    /// Slots 0 to `count - 1`.
    pub fn first(count: BufferCount) -> Self {
        Self(u8::MAX >> (SlotId::COUNT - count.0))
    }

    /// The set of these bits, if it holds at least [`BufferCount::MIN`] slots.
    pub fn from_bits(bits: u8) -> Result<Self, InvalidValue> {
        if bits.count_ones() >= u32::from(BufferCount::MIN) {
            Ok(Self(bits))
        } else {
            Err(invalid("slot set"))
        }
    }

    /// Its bits.
    pub fn bits(self) -> u8 {
        self.0
    }

    /// How many slots it holds (2 to 8).
    pub fn count(self) -> usize {
        self.0.count_ones() as usize
    }

    /// Whether it holds this slot.
    pub fn contains(self, slot: SlotId) -> bool {
        self.0 & (1 << slot.0) != 0
    }

    /// Its slots, ascending.
    pub fn iter(self) -> impl Iterator<Item = SlotId> {
        (0..SlotId::COUNT)
            .filter(move |i| self.0 & (1 << i) != 0)
            .map(SlotId)
    }
}

/// A frame size. Both dimensions are even, because every format of the stack
/// subsamples chroma by two or packs pixel pairs, and in 2 to 8192.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Size {
    width: u16,
    height: u16,
}

impl Size {
    /// The largest width or height.
    pub const MAX_DIMENSION: u16 = 8192;

    /// The size `width` × `height`.
    pub fn new(width: u16, height: u16) -> Result<Self, InvalidValue> {
        let valid = |d: u16| (2..=Self::MAX_DIMENSION).contains(&d) && d.is_multiple_of(2);
        if valid(width) && valid(height) {
            Ok(Self { width, height })
        } else {
            Err(invalid("size"))
        }
    }

    /// Width in pixels.
    pub fn width(self) -> u16 {
        self.width
    }

    /// Height in pixels.
    pub fn height(self) -> u16 {
        self.height
    }
}

/// The sizes a camera offers: 1 to 16.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SizeList(Vec<Size>);

impl SizeList {
    /// The most sizes of one camera.
    pub const MAX: usize = 16;

    /// The list, if it holds 1 to [`SizeList::MAX`] sizes.
    pub fn new(sizes: Vec<Size>) -> Result<Self, InvalidValue> {
        if (1..=Self::MAX).contains(&sizes.len()) {
            Ok(Self(sizes))
        } else {
            Err(invalid("size list"))
        }
    }

    /// The sizes, in the order given.
    pub fn as_slice(&self) -> &[Size] {
        &self.0
    }
}

/// A non-empty set of pixel formats, as a bit set over [`PixelFormat::ALL`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FormatSet(u8);

impl FormatSet {
    /// The set of these formats, if there is at least one.
    pub fn of(formats: &[PixelFormat]) -> Result<Self, InvalidValue> {
        let bits = formats.iter().fold(0, |bits, f| bits | f.bit());
        Self::from_bits(bits)
    }

    /// The set of these bits, if they are non-zero and each names a format.
    pub fn from_bits(bits: u8) -> Result<Self, InvalidValue> {
        let known = PixelFormat::ALL.iter().fold(0, |all, f| all | f.bit());
        if bits != 0 && bits & !known == 0 {
            Ok(Self(bits))
        } else {
            Err(invalid("format set"))
        }
    }

    /// Its bits.
    pub fn bits(self) -> u8 {
        self.0
    }

    /// Whether it holds this format.
    pub fn contains(self, format: PixelFormat) -> bool {
        self.0 & format.bit() != 0
    }
}

/// A positive rational, frames per second here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Fraction {
    num: NonZeroU32,
    den: NonZeroU32,
}

impl Fraction {
    /// `num / den`, both non-zero.
    pub fn new(num: u32, den: u32) -> Result<Self, InvalidValue> {
        match (NonZeroU32::new(num), NonZeroU32::new(den)) {
            (Some(num), Some(den)) => Ok(Self { num, den }),
            _ => Err(invalid("fraction")),
        }
    }

    /// Numerator.
    pub fn num(self) -> u32 {
        self.num.get()
    }

    /// Denominator.
    pub fn den(self) -> u32 {
        self.den.get()
    }

    /// Compares values exactly (cross products in 64 bits).
    pub fn cmp_value(self, other: Self) -> Ordering {
        let left = u64::from(self.num()) * u64::from(other.den());
        let right = u64::from(other.num()) * u64::from(self.den());
        left.cmp(&right)
    }
}

/// A frame-rate range, `min` at most `max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FrameRateRange {
    min: Fraction,
    max: Fraction,
}

impl FrameRateRange {
    /// The range, if `min` is at most `max`.
    pub fn new(min: Fraction, max: Fraction) -> Result<Self, InvalidValue> {
        if min.cmp_value(max) != Ordering::Greater {
            Ok(Self { min, max })
        } else {
            Err(invalid("frame-rate range"))
        }
    }

    /// The lowest rate.
    pub fn min(self) -> Fraction {
        self.min
    }

    /// The highest rate.
    pub fn max(self) -> Fraction {
        self.max
    }
}

/// A camera's stable id, from which the relay derives its node.name:
/// 1 to 64 bytes of `A-Z a-z 0-9 . _ -`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CameraId(String);

impl CameraId {
    /// The longest id.
    pub const MAX_BYTES: usize = 64;

    /// The id, if every byte is allowed.
    pub fn new(id: &str) -> Result<Self, InvalidValue> {
        let allowed = |b: &u8| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-');
        if (1..=Self::MAX_BYTES).contains(&id.len()) && id.bytes().all(|b| allowed(&b)) {
            Ok(Self(id.to_owned()))
        } else {
            Err(invalid("camera id"))
        }
    }

    /// The id.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// A client's name, for the daemon's journal: 1 to 64 printable ASCII bytes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ClientName(String);

impl ClientName {
    /// The longest name.
    pub const MAX_BYTES: usize = 64;

    /// The name, if every byte is printable ASCII (space included).
    pub fn new(name: &str) -> Result<Self, InvalidValue> {
        let printable = |b: u8| (0x20..=0x7e).contains(&b);
        if (1..=Self::MAX_BYTES).contains(&name.len()) && name.bytes().all(printable) {
            Ok(Self(name.to_owned()))
        } else {
            Err(invalid("client name"))
        }
    }

    /// The name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The user's stream options: the good keys of the user's `config.toml`
/// (~/.config/hyprnux/camera/), as TOML text the relay writes, at most 2048
/// bytes of UTF-8; empty when the user set none. This crate checks the bound
/// and the encoding; the daemon reads the text again with the same reader
/// as the files, and a mistake there is a journal note, never a refusal.
///
/// Protocol 1.1 adds two texts of the user's level, each optional: the
/// user's preset the levels pick ([`UserPreset`]) and the user's file of the
/// camera's sensor ([`SensorText`]). On the wire they follow the options
/// text, and only when one is present, so a 1.0 body is unchanged; a relay
/// sets them only on a 1.1 connection.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct StreamOptions {
    text: String,
    preset: Option<UserPreset>,
    sensor: Option<SensorText>,
}

impl StreamOptions {
    /// The longest options text.
    pub const MAX_BYTES: usize = 2048;

    /// The options, if they fit; no preset and no sensor text.
    pub fn new(text: String) -> Result<Self, InvalidValue> {
        if text.len() <= Self::MAX_BYTES {
            Ok(Self {
                text,
                preset: None,
                sensor: None,
            })
        } else {
            Err(invalid("stream options"))
        }
    }

    /// The options with the user's preset `preset` (1.1).
    pub fn with_preset(mut self, preset: Option<UserPreset>) -> Self {
        self.preset = preset;
        self
    }

    /// The options with the user's sensor text `sensor` (1.1).
    pub fn with_sensor(mut self, sensor: Option<SensorText>) -> Self {
        self.sensor = sensor;
        self
    }

    /// The TOML text.
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// The user's preset, if the relay sent one.
    pub fn preset(&self) -> Option<&UserPreset> {
        self.preset.as_ref()
    }

    /// The user's sensor text, if the relay sent one.
    pub fn sensor(&self) -> Option<&SensorText> {
        self.sensor.as_ref()
    }
}

/// The user's preset the settings levels pick, as the relay sends it (1.1):
/// its name (`<name>.toml` in ~/.config/hyprnux/camera/presets/; 1 to 48
/// bytes of `a-z 0-9 . -`, a letter or digit first, never `none`) and its
/// good keys as TOML text, at most 1024 bytes. The daemon reads the text
/// with the presets' reader, a mistake being a journal note.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct UserPreset {
    name: String,
    text: String,
}

impl UserPreset {
    /// The longest name.
    pub const NAME_MAX_BYTES: usize = 48;
    /// The longest text.
    pub const MAX_BYTES: usize = 1024;

    /// The preset, if its name is allowed and its text fits.
    pub fn new(name: &str, text: String) -> Result<Self, InvalidValue> {
        let first = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
        let rest = |b: u8| first(b) || matches!(b, b'.' | b'-');
        let named = (1..=Self::NAME_MAX_BYTES).contains(&name.len())
            && name.bytes().next().is_some_and(first)
            && name.bytes().all(rest)
            && name != "none";
        if !named {
            return Err(invalid("preset name"));
        }
        if text.len() > Self::MAX_BYTES {
            return Err(invalid("preset text"));
        }
        Ok(Self {
            name: name.to_owned(),
            text,
        })
    }

    /// The name, without `.toml`.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The TOML text.
    pub fn text(&self) -> &str {
        &self.text
    }
}

/// The user's file of the camera's sensor (~/.config/hyprnux/camera/
/// sensors/<sensor>.toml) as the relay sends it (1.1): TOML text of at most
/// 4096 bytes. The daemon reads it with the sensor files' reader.
///
/// The limit leaves room for the values a page of Settings writes (colour
/// matrices, white locus, shading, black level, noise). A message holding
/// the largest [`StreamOptions`], the largest [`UserPreset`] and this text
/// still fits under [`crate::MAX_BODY_BYTES`]: the wire has no new field,
/// the text was always sent with a 16-bit length.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SensorText(String);

impl SensorText {
    /// The longest text. The sensor crate's `tuning::USER_MAX_BYTES` is the
    /// same number (the crates do not depend on each other: the relay, which
    /// depends on both, asserts that they agree).
    pub const MAX_BYTES: usize = 4096;

    /// The text, if it fits.
    pub fn new(text: String) -> Result<Self, InvalidValue> {
        if text.len() <= Self::MAX_BYTES {
            Ok(Self(text))
        } else {
            Err(invalid("sensor text"))
        }
    }

    /// The TOML text.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// The name of a camera's sensor, as its files are named
/// (`sensors/<sensor>.toml`): 1 to 32 bytes of `a-z 0-9 _ -`, a letter or
/// digit first. Protocol 1.1, in [`crate::CameraInfo`]: the relay finds the
/// user's sensor file by it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct SensorName(String);

impl SensorName {
    /// The longest name.
    pub const MAX_BYTES: usize = 32;

    /// The name, if every byte is allowed.
    pub fn new(name: &str) -> Result<Self, InvalidValue> {
        let first = |b: u8| b.is_ascii_lowercase() || b.is_ascii_digit();
        let rest = |b: u8| first(b) || matches!(b, b'_' | b'-');
        if (1..=Self::MAX_BYTES).contains(&name.len())
            && name.bytes().next().is_some_and(first)
            && name.bytes().all(rest)
        {
            Ok(Self(name.to_owned()))
        } else {
            Err(invalid("sensor name"))
        }
    }

    /// The name.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Flags of one published frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FrameFlags(u8);

impl FrameFlags {
    /// A gap before this frame: capture dropped at least one.
    pub const DISCONTINUITY: Self = Self(1);
    /// The frame is damaged (a capture error); consumers may drop it.
    pub const CORRUPT: Self = Self(2);
    /// The frame repeats the previous content.
    pub const REPEATED: Self = Self(4);
    const ALL: u8 = 7;

    /// The flags of these bits, if each names a flag.
    pub fn from_bits(bits: u8) -> Result<Self, InvalidValue> {
        if bits & !Self::ALL == 0 {
            Ok(Self(bits))
        } else {
            Err(invalid("frame flags"))
        }
    }

    /// Its bits.
    pub fn bits(self) -> u8 {
        self.0
    }

    /// Whether every flag of `other` is set.
    pub fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl BitOr for FrameFlags {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// Optional protocol features the daemon offers in Welcome. Version 1.0
/// defines none; a bit this crate does not name is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Features(u64);

impl Features {
    const KNOWN: u64 = 0;

    /// The features of these bits, if each names a feature.
    pub fn from_bits(bits: u64) -> Result<Self, InvalidValue> {
        if bits & !Self::KNOWN == 0 {
            Ok(Self(bits))
        } else {
            Err(invalid("features"))
        }
    }

    /// Its bits.
    pub fn bits(self) -> u64 {
        self.0
    }
}
