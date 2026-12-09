//! One client connection: its peer, its phase and grant, and its bounded
//! send queue.
//!
//! The socket is non-blocking. A reply that finds the socket full waits in
//! the queue, and the event set watches the socket for room until the queue
//! drains; a client whose queue reaches [`QUEUE_LIMIT`] has stopped
//! draining and is disconnected. FrameReady never enters the queue: it goes
//! now or counts as an output skipped (the daemon's frame step).

use std::collections::VecDeque;
use std::fmt;
use std::os::fd::{AsFd, BorrowedFd};

use hyprnux_camera_stack_proto::{
    Connection, DecodeError, Envelope, Grant, MessageKind, PeerCredentials, Phase, RefuseReason,
    SendError, Version, VERSION,
};
use hyprnux_camera_stack_uapi::EventSet;

/// Replies and events waiting for room in one client's socket. A client
/// sends one request and waits for its reply: the fake relay and the relay
/// never have more than one outstanding (measured in the flow tests), so 16
/// is reached only by a client that sends without reading.
pub const QUEUE_LIMIT: usize = 16;

/// Why a client leaves.
#[derive(Debug)]
pub enum Leave {
    /// It closed its end.
    Gone,
    /// It sent a datagram the codec refused.
    Malformed(DecodeError),
    /// It broke the session rules (anything before Hello, a second Hello).
    Protocol(MessageKind),
    /// Hello was refused for this reason (version or role).
    Refused(RefuseReason),
    /// Its send queue reached [`QUEUE_LIMIT`].
    NotDraining,
    /// The socket failed.
    Io(String),
}

impl fmt::Display for Leave {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gone => write!(f, "closed by the peer"),
            Self::Malformed(error) => write!(f, "malformed datagram: {error}"),
            Self::Protocol(kind) => write!(f, "{kind:?} out of the session rules"),
            Self::Refused(reason) => write!(f, "Hello refused: {reason:?}"),
            Self::NotDraining => write!(f, "stopped draining its {QUEUE_LIMIT} queued replies"),
            Self::Io(error) => write!(f, "socket error: {error}"),
        }
    }
}

impl From<SendError> for Leave {
    fn from(error: SendError) -> Self {
        match error {
            SendError::Closed => Self::Gone,
            other => Self::Io(other.to_string()),
        }
    }
}

/// The event set a client's socket is watched in: the virtual pipeline's
/// own [`EventSet`], or the capture kernel's one set (camera pipelines).
pub trait Watch {
    /// Watches `fd` (already registered as `token`) for readability when
    /// `read` and for room when `write`; errors and hang-ups always.
    fn watch(
        &mut self,
        fd: BorrowedFd<'_>,
        token: u64,
        read: bool,
        write: bool,
    ) -> Result<(), String>;
}

/// The virtual pipeline reads every client at every turn.
impl Watch for EventSet {
    fn watch(
        &mut self,
        fd: BorrowedFd<'_>,
        token: u64,
        _read: bool,
        write: bool,
    ) -> Result<(), String> {
        self.watch_writable(fd, token, write)
            .map_err(|error| error.to_string())
    }
}

/// A connected client.
pub struct Client {
    pub connection: Connection,
    pub peer: PeerCredentials,
    /// Its event-set token.
    pub token: u64,
    pub phase: Phase,
    /// What Hello granted; `None` before Welcome.
    pub grant: Option<Grant>,
    /// The version Welcome settled ([`VERSION`] until then): a field newer
    /// than it never reaches this peer.
    pub version: Version,
    /// Its socket wakes the loop when readable. A camera stream's relay is
    /// not (service decision 5): its socket is read at the start of frame.
    pub reading: bool,
    queue: VecDeque<Envelope>,
}

impl Client {
    pub fn new(connection: Connection, peer: PeerCredentials, token: u64) -> Self {
        Self {
            connection,
            peer,
            token,
            phase: Phase::Greeting,
            grant: None,
            version: VERSION,
            reading: true,
            queue: VecDeque::new(),
        }
    }

    /// Sends `envelope` now, or queues it behind earlier ones.
    pub fn send(&mut self, events: &mut impl Watch, envelope: Envelope) -> Result<(), Leave> {
        if self.queue.is_empty() {
            match self.connection.send(&envelope) {
                Ok(()) => return Ok(()),
                Err(SendError::WouldBlock) => self.watch_room(events, true)?,
                Err(error) => return Err(error.into()),
            }
        }
        if self.queue.len() >= QUEUE_LIMIT {
            return Err(Leave::NotDraining);
        }
        self.queue.push_back(envelope);
        Ok(())
    }

    /// Sends what the queue holds while the socket takes it; stops watching
    /// for room once the queue is empty.
    pub fn flush(&mut self, events: &mut impl Watch) -> Result<(), Leave> {
        if self.queue.is_empty() {
            return Ok(());
        }
        while let Some(envelope) = self.queue.front() {
            match self.connection.send(envelope) {
                Ok(()) => {
                    self.queue.pop_front();
                }
                Err(SendError::WouldBlock) => return Ok(()),
                Err(error) => return Err(error.into()),
            }
        }
        self.watch_room(events, false)
    }

    fn watch_room(&self, events: &mut impl Watch, writable: bool) -> Result<(), Leave> {
        events
            .watch(self.connection.as_fd(), self.token, self.reading, writable)
            .map_err(Leave::Io)
    }

    /// Whether replies wait for room in its socket.
    pub fn queued(&self) -> bool {
        !self.queue.is_empty()
    }

    /// Its role for the log.
    pub fn describe(&self) -> String {
        let role = match self.grant {
            Some(Grant::Relay) => "relay",
            Some(Grant::Control { .. }) => "control",
            Some(Grant::Admin) => "admin",
            None => "client",
        };
        format!("{role} pid {} uid {}", self.peer.pid, self.peer.uid)
    }
}
