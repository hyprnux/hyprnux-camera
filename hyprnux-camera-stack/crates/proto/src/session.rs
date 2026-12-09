//! Who may connect as what, which version two sides speak, and what a client
//! may send in each phase of its connection.

use crate::message::MessageKind;
use crate::types::{RefuseReason, Role, Version};

const ROOT: u32 = 0;

/// What a connection was granted at Hello.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Grant {
    /// The relay of the uid owning the seat's active session.
    Relay,
    /// A control client; `full` for the active-session uid and root
    /// (cameras and status), otherwise version and health only (Welcome).
    Control {
        /// Cameras and status allowed.
        full: bool,
    },
    /// Root.
    Admin,
}

/// The role decision (design section 5) for a peer uid read by SO_PEERCRED,
/// given the uid owning the camera seat's active session (logind
/// Seat.ActiveSession, then Session.User), if any. One relay per uid is the
/// daemon's to enforce (`Refused(Busy)`).
pub fn grant(role: Role, peer_uid: u32, active_uid: Option<u32>) -> Result<Grant, RefuseReason> {
    let active = active_uid == Some(peer_uid);
    match role {
        Role::Relay if active => Ok(Grant::Relay),
        Role::Control => Ok(Grant::Control {
            full: active || peer_uid == ROOT,
        }),
        Role::Admin if peer_uid == ROOT => Ok(Grant::Admin),
        Role::Relay | Role::Admin => Err(RefuseReason::Role),
    }
}

impl Grant {
    /// Whether this grant may send `kind` after Hello. Stream messages are
    /// the relay's; cameras and status need the relay, a full control
    /// client or admin. Version 1.0 defines no admin command.
    pub fn permits(self, kind: MessageKind) -> bool {
        match kind {
            MessageKind::ListCameras | MessageKind::GetStatus => {
                self != Self::Control { full: false }
            }
            MessageKind::OpenStream
            | MessageKind::AddBuffers
            | MessageKind::Start
            | MessageKind::Stop
            | MessageKind::Close
            | MessageKind::ReleaseBuffer
            | MessageKind::SetOptions => self == Self::Relay,
            _ => false,
        }
    }
}

/// The version two sides speak: the majors must be equal, and each side
/// serves its own minor and the one before it, so the lower minor wins when
/// they are at most one apart. `None` means `Refused(Version)`.
pub fn negotiate_minor(ours: Version, theirs: Version) -> Option<Version> {
    let low = ours.minor.min(theirs.minor);
    let high = ours.minor.max(theirs.minor);
    (ours.major == theirs.major && high - low <= 1).then_some(Version {
        major: ours.major,
        minor: low,
    })
}

/// Where a client connection stands. The daemon keeps it per connection;
/// the relay tracks the same from what it sent and received.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
    /// Connected; only Hello is valid.
    Greeting,
    /// Welcomed; no stream.
    Ready,
    /// StreamOpened sent; AddBuffers expected.
    Opened,
    /// Buffers accepted; not streaming (before the first Start, or after
    /// Stop).
    Loaded,
    /// Started: FrameReady flows.
    Streaming,
}

impl Phase {
    /// The phase once `kind` succeeded (Hello welcomed, OpenStream answered
    /// by StreamOpened, AddBuffers, Start, Stop or Close acknowledged), or
    /// once the daemon sent StreamStopped. A refused request leaves the
    /// phase as it was.
    pub fn after(self, kind: MessageKind) -> Self {
        match kind {
            MessageKind::Hello | MessageKind::Close | MessageKind::StreamStopped => Self::Ready,
            MessageKind::OpenStream => Self::Opened,
            MessageKind::AddBuffers | MessageKind::Stop => Self::Loaded,
            MessageKind::Start => Self::Streaming,
            _ => self,
        }
    }
}

/// What the daemon does with a message a client sent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Verdict {
    /// Handle it; on success the phase becomes [`Phase::after`].
    Proceed,
    /// Reply `Refused` with this reason; the phase stays.
    Refuse(RefuseReason),
    /// Drop it: a ReleaseBuffer with no buffers loaded (it crossed a
    /// StreamStopped or a Close).
    Ignore,
    /// Close the connection: anything but Hello first, or a second Hello.
    Disconnect,
}

/// The daemon's verdict on `kind` in `phase`, for a connection granted
/// `grant` (`None` until Welcome).
pub fn check(phase: Phase, grant: Option<Grant>, kind: MessageKind) -> Verdict {
    let grant = match (phase, grant, kind) {
        (Phase::Greeting, None, MessageKind::Hello) => return Verdict::Proceed,
        (Phase::Greeting, _, _) | (_, None, _) | (_, _, MessageKind::Hello) => {
            return Verdict::Disconnect
        }
        (_, Some(grant), _) => grant,
    };
    if !grant.permits(kind) {
        return Verdict::Refuse(RefuseReason::Role);
    }
    match (kind, phase) {
        (MessageKind::ListCameras | MessageKind::GetStatus, _)
        | (MessageKind::OpenStream, Phase::Ready)
        | (MessageKind::AddBuffers, Phase::Opened)
        | (MessageKind::Start, Phase::Loaded)
        | (MessageKind::Stop, Phase::Streaming)
        | (MessageKind::Close, Phase::Opened | Phase::Loaded | Phase::Streaming)
        | (MessageKind::SetOptions, Phase::Opened | Phase::Loaded | Phase::Streaming)
        | (MessageKind::ReleaseBuffer, Phase::Loaded | Phase::Streaming) => Verdict::Proceed,
        (MessageKind::ReleaseBuffer, _) => Verdict::Ignore,
        _ => Verdict::Refuse(RefuseReason::State),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const USER: u32 = 1000;
    const OTHER: u32 = 1001;

    #[test]
    fn roles_follow_the_seat_and_root() {
        let active = Some(USER);
        assert_eq!(grant(Role::Relay, USER, active), Ok(Grant::Relay));
        assert_eq!(grant(Role::Relay, OTHER, active), Err(RefuseReason::Role));
        assert_eq!(grant(Role::Relay, USER, None), Err(RefuseReason::Role));
        assert_eq!(grant(Role::Relay, ROOT, active), Err(RefuseReason::Role));
        assert_eq!(
            grant(Role::Control, USER, active),
            Ok(Grant::Control { full: true })
        );
        assert_eq!(
            grant(Role::Control, ROOT, None),
            Ok(Grant::Control { full: true })
        );
        assert_eq!(
            grant(Role::Control, OTHER, active),
            Ok(Grant::Control { full: false })
        );
        assert_eq!(grant(Role::Admin, ROOT, None), Ok(Grant::Admin));
        assert_eq!(grant(Role::Admin, USER, active), Err(RefuseReason::Role));
    }

    #[test]
    fn minors_one_apart_talk_at_the_lower() {
        let v = |major, minor| Version { major, minor };
        assert_eq!(negotiate_minor(v(1, 3), v(1, 3)), Some(v(1, 3)));
        assert_eq!(negotiate_minor(v(1, 3), v(1, 2)), Some(v(1, 2)));
        assert_eq!(negotiate_minor(v(1, 2), v(1, 3)), Some(v(1, 2)));
        assert_eq!(negotiate_minor(v(1, 3), v(1, 1)), None);
        assert_eq!(negotiate_minor(v(1, 0), v(2, 0)), None);
    }

    #[test]
    fn greeting_takes_hello_only_once() {
        use MessageKind as K;
        assert_eq!(check(Phase::Greeting, None, K::Hello), Verdict::Proceed);
        assert_eq!(
            check(Phase::Greeting, None, K::ListCameras),
            Verdict::Disconnect
        );
        let relay = Some(Grant::Relay);
        assert_eq!(check(Phase::Ready, relay, K::Hello), Verdict::Disconnect);
        assert_eq!(check(Phase::Ready, None, K::GetStatus), Verdict::Disconnect);
    }

    #[test]
    fn stream_requests_follow_the_phases() {
        use MessageKind as K;
        use Phase as P;
        let relay = Some(Grant::Relay);
        let state = Verdict::Refuse(RefuseReason::State);
        let table = [
            (P::Ready, K::OpenStream, Verdict::Proceed),
            (P::Opened, K::OpenStream, state),
            (P::Opened, K::AddBuffers, Verdict::Proceed),
            (P::Loaded, K::AddBuffers, state),
            (P::Loaded, K::Start, Verdict::Proceed),
            (P::Streaming, K::Start, state),
            (P::Streaming, K::Stop, Verdict::Proceed),
            (P::Loaded, K::Stop, state),
            (P::Ready, K::Close, state),
            (P::Opened, K::Close, Verdict::Proceed),
            (P::Streaming, K::Close, Verdict::Proceed),
            (P::Streaming, K::ReleaseBuffer, Verdict::Proceed),
            (P::Loaded, K::ReleaseBuffer, Verdict::Proceed),
            (P::Ready, K::ReleaseBuffer, Verdict::Ignore),
            (P::Streaming, K::GetStatus, Verdict::Proceed),
            (P::Ready, K::SetOptions, state),
            (P::Opened, K::SetOptions, Verdict::Proceed),
            (P::Loaded, K::SetOptions, Verdict::Proceed),
            (P::Streaming, K::SetOptions, Verdict::Proceed),
        ];
        for (phase, kind, verdict) in table {
            assert_eq!(check(phase, relay, kind), verdict, "{kind:?} in {phase:?}");
        }
        let path = [
            K::Hello,
            K::OpenStream,
            K::AddBuffers,
            K::Start,
            K::Stop,
            K::Close,
        ];
        let phases: Vec<_> = path
            .iter()
            .scan(P::Greeting, |phase, &kind| {
                *phase = phase.after(kind);
                Some(*phase)
            })
            .collect();
        assert_eq!(
            phases,
            [
                P::Ready,
                P::Opened,
                P::Loaded,
                P::Streaming,
                P::Loaded,
                P::Ready
            ]
        );
        assert_eq!(P::Streaming.after(K::StreamStopped), P::Ready);
        assert_eq!(P::Streaming.after(K::SetOptions), P::Streaming);
    }

    #[test]
    fn grants_limit_what_is_sent() {
        use MessageKind as K;
        let health = Some(Grant::Control { full: false });
        let full = Some(Grant::Control { full: true });
        let role = Verdict::Refuse(RefuseReason::Role);
        assert_eq!(check(Phase::Ready, health, K::GetStatus), role);
        assert_eq!(check(Phase::Ready, health, K::ListCameras), role);
        assert_eq!(check(Phase::Ready, full, K::GetStatus), Verdict::Proceed);
        assert_eq!(check(Phase::Ready, full, K::OpenStream), role);
        assert_eq!(
            check(Phase::Ready, Some(Grant::Admin), K::ListCameras),
            Verdict::Proceed
        );
        assert_eq!(check(Phase::Ready, Some(Grant::Admin), K::OpenStream), role);
        assert_eq!(check(Phase::Streaming, full, K::SetOptions), role);
    }
}
