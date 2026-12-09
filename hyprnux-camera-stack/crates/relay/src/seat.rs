//! Seat following (design §5): logind never signals User.State, so the
//! relay watches the seat's Seat.ActiveSession, which emits
//! PropertiesChanged, and reads that session's User on each change. Its
//! node exists only while its uid owns the seat's active session. Reads
//! only: no logind method that changes state is ever called.
//!
//! zbus's blocking API runs on its own thread, which sends "ours or not"
//! to the PipeWire loop through a pipewire channel (an eventfd): no
//! polling, no timer.
//!
//! The bus socket is connected here, on that thread, not by zbus
//! (`Connection::system`): zbus connects on the `blocking` crate's thread
//! pool, whose idle threads (blocking 1.7) never end and wake every 500 ms
//! (test frame r3, finding R3-F1). Connected here, the relay starts no pool
//! thread, and a failed connect leaves no thread at all.

use std::os::unix::net::UnixStream;
use std::thread;

use pipewire::channel::Sender;
use zbus::address::transport::{Transport, UnixSocket};
use zbus::blocking::connection::Builder;
use zbus::blocking::{Connection, Proxy};
use zbus::zvariant::OwnedObjectPath;
use zbus::Address;

const LOGIND: &str = "org.freedesktop.login1";
/// The device's seat. Stage 2 has one seat.
const SEAT_PATH: &str = "/org/freedesktop/login1/seat/seat0";
const SEAT: &str = "org.freedesktop.login1.Seat";
const SESSION: &str = "org.freedesktop.login1.Session";

/// What the seat thread tells the PipeWire loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Seat {
    /// Whether our uid owns the seat's active session.
    Active(bool),
    /// logind can no longer be followed. Sent after `Active(false)`: the
    /// relay then exits 1, and its unit's `Restart=on-failure` starts it
    /// again, which connects to the bus anew.
    Lost,
}

/// How following the seat ended without an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Followed {
    /// The receiving end is gone: the relay is exiting.
    Exiting,
    /// logind's change stream ended (the bus closed).
    Ended,
}

/// Starts the watch: `seat` gets `Active` with whether `uid` owns the
/// seat's active session, now and after every change. It fails closed: if
/// logind cannot be read, at start or later, or its change stream ends,
/// `seat` gets `Active(false)` then `Lost`, one journal line gives the
/// reason, and the thread ends. Nothing else checks the seat: the daemon
/// grants the relay role to its own uid and never reads logind.
pub fn watch(uid: u32, seat: Sender<Seat>) -> std::io::Result<()> {
    thread::Builder::new()
        .name("seat".into())
        .spawn(move || {
            let outcome = follow(uid, &seat);
            if let Some(reason) = lost(outcome, |message| seat.send(message).is_ok()) {
                eprintln!(
                    "hyprnux-camera-stack-relay: seat not followed ({reason}): camera withdrawn, \
                     the relay exits to reconnect"
                );
            }
        })
        .map(drop)
}

/// Fails closed once following has ended: unless the relay is exiting,
/// sends `Active(false)` then `Lost` and returns the reason to log. `send`
/// returns false once the receiving end is gone (the relay exiting).
fn lost(outcome: zbus::Result<Followed>, mut send: impl FnMut(Seat) -> bool) -> Option<String> {
    let reason = match outcome {
        Ok(Followed::Exiting) => return None,
        Ok(Followed::Ended) => "logind's ActiveSession changes ended".to_owned(),
        Err(error) => error.to_string(),
    };
    if !send(Seat::Active(false)) || !send(Seat::Lost) {
        return None;
    }
    Some(reason)
}

fn follow(uid: u32, seat: &Sender<Seat>) -> zbus::Result<Followed> {
    let bus = bus_at(&Address::system()?)?;
    let proxy = Proxy::new(&bus, LOGIND, SEAT_PATH, SEAT)?;
    let changes = proxy.receive_property_changed::<(String, OwnedObjectPath)>("ActiveSession");
    let (_, session) = proxy.get_property::<(String, OwnedObjectPath)>("ActiveSession")?;
    if seat.send(Seat::Active(owns(&bus, &session, uid))).is_err() {
        return Ok(Followed::Exiting);
    }
    for change in changes {
        let (_, session) = change.get()?;
        if seat.send(Seat::Active(owns(&bus, &session, uid))).is_err() {
            return Ok(Followed::Exiting);
        }
    }
    Ok(Followed::Ended)
}

/// Whether `uid` owns `session` ("/" when the seat has no active session).
fn owns(bus: &Connection, session: &OwnedObjectPath, uid: u32) -> bool {
    let user = Proxy::new(bus, LOGIND, session.as_str(), SESSION)
        .and_then(|proxy| proxy.get_property::<(u32, OwnedObjectPath)>("User"));
    matches!(user, Ok((owner, _)) if owner == uid)
}

/// A bus connection at `address` (a unix socket, by path or abstract
/// name), its socket connected on the calling thread.
fn bus_at(address: &Address) -> zbus::Result<Connection> {
    let Transport::Unix(unix) = address.transport() else {
        return Err(zbus::Error::Unsupported);
    };
    let stream = match unix.path() {
        UnixSocket::File(path) => UnixStream::connect(path)?,
        UnixSocket::Abstract(name) => {
            use std::os::linux::net::SocketAddrExt;
            let name = std::os::unix::net::SocketAddr::from_abstract_name(name.as_encoded_bytes())?;
            UnixStream::connect_addr(&name)?
        }
        _ => return Err(zbus::Error::Unsupported),
    };
    Builder::async_io_unix_stream(stream).build()
}

#[cfg(test)]
mod tests {
    use std::os::linux::net::SocketAddrExt;
    use std::os::unix::net::{SocketAddr, UnixListener};
    use std::str::FromStr;

    use super::*;

    /// The names of this process's threads.
    fn threads() -> Vec<String> {
        std::fs::read_dir("/proc/self/task")
            .unwrap()
            .filter_map(|task| std::fs::read_to_string(task.ok()?.path().join("comm")).ok())
            .map(|name| name.trim_end().to_owned())
            .collect()
    }

    /// R3-F1 (test frame r3): neither a missing bus nor a bus that hangs up
    /// during the handshake leaves a thread of the `blocking` pool, which
    /// would wake every 500 ms for the relay's whole life.
    #[test]
    fn a_failed_bus_connect_leaves_no_pool_thread() {
        // Its socket and bus descriptors must not land inside the count of
        // a descriptor-counting test running beside it (r9: flow's
        // hundred_link_cycles_keep_the_descriptor_count failed 20 vs 19).
        let _serial = crate::serial();
        let missing = Address::from_str("unix:path=/nonexistent/hyprnux-camera-test/bus").unwrap();
        assert!(bus_at(&missing).is_err());

        let name = format!("hyprnux-camera-relay-test-{}", std::process::id());
        let listener =
            UnixListener::bind_addr(&SocketAddr::from_abstract_name(&name).unwrap()).unwrap();
        let server = thread::spawn(move || drop(listener.accept()));
        let hangs_up = Address::from_str(&format!("unix:abstract={name}")).unwrap();
        assert!(bus_at(&hangs_up).is_err());
        server.join().unwrap();

        let pool: Vec<_> = threads()
            .into_iter()
            .filter(|name| name.starts_with("blocking-"))
            .collect();
        assert!(pool.is_empty(), "{pool:?}");
    }

    /// Runs `lost` with a receiver that accepts `accepted` messages, then
    /// is gone; what it returned and what it sent.
    fn run_lost(outcome: zbus::Result<Followed>, accepted: usize) -> (Option<String>, Vec<Seat>) {
        let mut sent = Vec::new();
        let reason = lost(outcome, |message| {
            if sent.len() < accepted {
                sent.push(message);
                true
            } else {
                false
            }
        });
        (reason, sent)
    }

    /// relay-packaging#0: a logind error, at start or mid-run, fails
    /// closed: not active, then lost, and one reason to log.
    #[test]
    fn a_logind_error_withdraws_the_camera_and_asks_to_exit() {
        let error = zbus::Error::Failure("seat0 missing".into());
        let (reason, sent) = run_lost(Err(error), usize::MAX);
        assert_eq!(sent, [Seat::Active(false), Seat::Lost]);
        assert!(reason.unwrap().contains("seat0 missing"));
    }

    /// relay-packaging#0: the change stream ending (the bus closed) no
    /// longer freezes the last state: not active, then lost.
    #[test]
    fn the_end_of_the_change_stream_withdraws_the_camera_and_asks_to_exit() {
        let (reason, sent) = run_lost(Ok(Followed::Ended), usize::MAX);
        assert_eq!(sent, [Seat::Active(false), Seat::Lost]);
        assert!(reason.unwrap().contains("ended"));
    }

    /// The relay exiting (receiver gone) is not a loss: nothing is sent or
    /// logged, also when the receiver goes between the two messages.
    #[test]
    fn the_relay_exiting_is_not_a_loss() {
        assert_eq!(run_lost(Ok(Followed::Exiting), usize::MAX), (None, vec![]));
        assert_eq!(run_lost(Ok(Followed::Ended), 0), (None, vec![]));
        let (reason, sent) = run_lost(Err(zbus::Error::Unsupported), 1);
        assert_eq!((reason, sent), (None, vec![Seat::Active(false)]));
    }
}
