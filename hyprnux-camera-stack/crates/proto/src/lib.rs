//! The socket protocol between the Hyprnux camera daemon (the one process
//! that holds the camera) and its clients: the per-user relay that publishes
//! the camera in PipeWire, and control or admin tools.
//!
//! One AF_UNIX `SOCK_SEQPACKET` socket per client: every datagram is one
//! message, with its file descriptors (SCM_RIGHTS, received close-on-exec).
//! A datagram is a 16-byte little-endian [header](HEADER_BYTES) (magic, type,
//! flags, body length, request id) and a fixed-layout body of at most
//! [`MAX_BODY_BYTES`], with at most [`MAX_FDS`] descriptors.
//!
//! Everything received is validated whole before it is used: the header, the
//! sender side, the request id, every field, every count (bounded before any
//! allocation) and the exact number of descriptors. A datagram that fails is
//! a [`DecodeError`], never a panic; the receiver closes the connection.
//!
//! The crate holds the messages ([`Message`]), their codec ([`encode`],
//! [`decode`]), the sockets ([`Listener`], [`Connection`]), the peer check and
//! the role decision ([`grant`]), the version rule ([`negotiate_minor`]) and
//! the per-connection state machine ([`Phase`], [`check`]). The bounded send
//! queues are the daemon's. With the `test-support` feature, [`testing`]
//! holds a fake daemon and a fake relay.

#![forbid(unsafe_code)]

mod codec;
mod layout;
mod message;
mod session;
mod socket;
mod types;

#[cfg(feature = "test-support")]
pub mod testing;

pub use codec::{decode, encode, DecodeError};
pub use layout::{Layout, PixelFormat, Plane, StrideAlign};
pub use message::{
    AddBuffers, CameraChanged, CameraInfo, CameraList, Envelope, FrameReady, Hello, Message,
    MessageClass, MessageKind, OpenStream, SetOptions, SlotBuffer, Status, StreamOpened, Welcome,
};
pub use session::{check, grant, negotiate_minor, Grant, Phase, Verdict};
pub use socket::{
    Accepted, Connection, Listener, PeerCredentials, RecvError, SendError, Side, SocketPath,
};
pub use types::{
    BufferCount, CameraChange, CameraId, CameraKind, ClientName, Features, FormatSet, Fraction,
    FrameFlags, FrameRateRange, InvalidValue, LayoutKind, Location, MemoryKind, RefuseReason,
    RequestId, Role, SensorName, SensorText, Size, SizeList, SlotId, SlotSet, StopReason,
    StreamOptions, StreamState, UserPreset, Version,
};

/// The first four bytes of every datagram: "HXCS" in little-endian order.
pub const MAGIC: u32 = u32::from_le_bytes(*b"HXCS");
/// Header: magic u32, type u16, flags u16, body length u32, request id u32.
pub const HEADER_BYTES: usize = 16;
/// The largest body of any message (4096 in 1.0; 1.1 adds the user's
/// preset and sensor texts to OpenStream and SetOptions, which then reach
/// 7316 bytes with every text at its longest: a test adds it up).
pub const MAX_BODY_BYTES: usize = 8192;
/// The largest datagram: a receive buffer of this size detects anything
/// longer through MSG_TRUNC.
pub const MAX_DATAGRAM_BYTES: usize = HEADER_BYTES + MAX_BODY_BYTES;
/// The most descriptors one datagram carries (8 slots × memfd + udmabuf).
pub const MAX_FDS: usize = 16;
/// The protocol this crate speaks. The major must match; the two sides serve
/// their own minor and the one before it ([`negotiate_minor`]).
///
/// 1.1 adds SetOptions (the user's level while a stream is open), the
/// user's preset and sensor texts in the options ([`StreamOptions`]) and the
/// sensor's name in [`CameraInfo`]. Each 1.1 field follows the 1.0 body and
/// is sent only on a 1.1 connection, so a 1.0 peer never sees one.
pub const VERSION: Version = Version { major: 1, minor: 1 };
