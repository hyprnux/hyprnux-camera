//! The sockets: AF_UNIX `SOCK_SEQPACKET`, every one close-on-exec and
//! non-blocking (the daemon's epoll loop and the relay's PipeWire loop wait
//! on them); descriptors travel by SCM_RIGHTS and arrive with
//! MSG_CMSG_CLOEXEC.

use std::io;
use std::io::{IoSlice, IoSliceMut};
use std::mem::MaybeUninit;
use std::os::fd::{AsFd, AsRawFd, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use rustix::event::{poll, PollFd, PollFlags};
use rustix::fs::{
    chmodat, openat, renameat_with, unlinkat, AtFlags, Mode, OFlags, RenameFlags, CWD,
};
use rustix::io::{ioctl_fionbio, Errno};
use rustix::net::sockopt::socket_peercred;
use rustix::net::{
    accept_with, bind, connect, listen, recvmsg, sendmsg, socket_with, socketpair, AddressFamily,
    RecvAncillaryBuffer, RecvAncillaryMessage, RecvFlags, ReturnFlags, SendAncillaryBuffer,
    SendAncillaryMessage, SendFlags, SocketAddrUnix, SocketFlags, SocketType,
};

use crate::codec::{decode, encode, DecodeError};
use crate::message::Envelope;
use crate::types::{invalid, InvalidValue};
use crate::{MAX_DATAGRAM_BYTES, MAX_FDS};

/// Pending connections the listener holds; beyond them connect() fails or
/// waits, which caps a burst of clients.
const BACKLOG: i32 = 16;

/// The listener's mode: the daemon's user and group only (pm, 2026-11-18).
const SOCKET_MODE: u32 = 0o660;

/// Numbers the temporary socket names of this process, so that two
/// listeners bound at once never share one.
static TEMPORARY_NAMES: AtomicU32 = AtomicU32::new(0);

/// Who sends a message: the daemon, or a client (relay, control, admin).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Side {
    /// The daemon.
    Daemon,
    /// A relay, control or admin client.
    Client,
}

/// A socket path that fits `sun_path`: 1 to 107 bytes, no NUL.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SocketPath(PathBuf);

impl SocketPath {
    /// `sun_path` holds 108 bytes with the terminating NUL.
    pub const MAX_BYTES: usize = 107;

    /// The path, if it fits.
    pub fn new(path: impl Into<PathBuf>) -> Result<Self, InvalidValue> {
        let path = path.into();
        let bytes = path.as_os_str().as_encoded_bytes();
        if (1..=Self::MAX_BYTES).contains(&bytes.len()) && !bytes.contains(&0) {
            Ok(Self(path))
        } else {
            Err(invalid("socket path"))
        }
    }

    /// The path.
    pub fn as_path(&self) -> &Path {
        &self.0
    }
}

/// The peer process of a connection (SO_PEERCRED: as it was at connect()).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerCredentials {
    /// Process id.
    pub pid: i32,
    /// User id: the input of [`crate::grant`].
    pub uid: u32,
    /// Group id.
    pub gid: u32,
}

fn peer_credentials(fd: BorrowedFd<'_>) -> io::Result<PeerCredentials> {
    let cred = socket_peercred(fd)?;
    Ok(PeerCredentials {
        pid: cred.pid.as_raw_nonzero().get(),
        uid: cred.uid.as_raw(),
        gid: cred.gid.as_raw(),
    })
}

fn seqpacket() -> io::Result<OwnedFd> {
    let flags = SocketFlags::CLOEXEC | SocketFlags::NONBLOCK;
    Ok(socket_with(
        AddressFamily::UNIX,
        SocketType::SEQPACKET,
        flags,
        None,
    )?)
}

/// The daemon's listening socket.
#[derive(Debug)]
pub struct Listener {
    fd: OwnedFd,
}

/// A connection the listener accepted, with its peer.
#[derive(Debug)]
pub struct Accepted {
    /// The connection (its peer is a client).
    pub connection: Connection,
    /// Who connected.
    pub peer: PeerCredentials,
}

impl Listener {
    /// Creates the socket at `path`, mode 0660 and listening, in one step as
    /// seen from the directory: the socket is bound under a temporary name
    /// beside `path` (`.hxcs-<pid>-<n>`), its mode set, listen() called, and
    /// only then renamed onto `path`. A client watching the directory
    /// (inotify: the rename is IN_MOVED_TO) never finds the name before it
    /// accepts connections. The directory is held open (O_PATH) and the
    /// temporary name bound through `/proc/self/fd/<dir>/`, so any `path`
    /// that fits `sun_path` works whatever the temporary name's length.
    /// An existing file at `path` is an error (EADDRINUSE), as with bind():
    /// the rename never replaces it (RENAME_NOREPLACE).
    pub fn bind(path: &SocketPath) -> io::Result<Self> {
        let fd = seqpacket()?;
        let name = path.as_path().file_name().ok_or(Errno::INVAL)?;
        let parent = match path.as_path().parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent,
            _ => Path::new("."),
        };
        let flags = OFlags::PATH | OFlags::DIRECTORY | OFlags::CLOEXEC;
        let dir = openat(CWD, parent, flags, Mode::empty())?;
        let temporary = format!(
            ".hxcs-{}-{}",
            std::process::id(),
            TEMPORARY_NAMES.fetch_add(1, Ordering::Relaxed)
        );
        let through_dir = format!("/proc/self/fd/{}/{temporary}", dir.as_raw_fd());
        bind(&fd, &SocketAddrUnix::new(through_dir.as_str())?)?;
        let mode = Mode::from_raw_mode(SOCKET_MODE);
        let ready = chmodat(&dir, temporary.as_str(), mode, AtFlags::empty())
            .and_then(|()| listen(&fd, BACKLOG))
            .and_then(|()| {
                let noreplace = RenameFlags::NOREPLACE;
                renameat_with(&dir, temporary.as_str(), &dir, name, noreplace)
            });
        if let Err(error) = ready {
            // The temporary file is ours and useless: removing it is all that
            // is left to do, and a second failure adds nothing to the first.
            let _ = unlinkat(&dir, temporary.as_str(), AtFlags::empty());
            let error = if error == Errno::EXIST {
                Errno::ADDRINUSE
            } else {
                error
            };
            return Err(error.into());
        }
        Ok(Self { fd })
    }

    /// The next pending connection and its peer credentials, or `None` when
    /// none is pending.
    pub fn accept(&self) -> io::Result<Option<Accepted>> {
        match accept_with(&self.fd, SocketFlags::CLOEXEC | SocketFlags::NONBLOCK) {
            Ok(fd) => {
                let peer = peer_credentials(fd.as_fd())?;
                Ok(Some(Accepted {
                    connection: Connection {
                        fd,
                        peer: Side::Client,
                    },
                    peer,
                }))
            }
            Err(Errno::AGAIN) => Ok(None),
            Err(error) => Err(error.into()),
        }
    }
}

impl AsFd for Listener {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// Sending failed.
#[derive(Debug, thiserror::Error)]
pub enum SendError {
    /// The socket buffer is full; nothing was sent (a datagram goes whole or
    /// not at all). The daemon counts a FrameReady as an output skipped.
    #[error("socket full")]
    WouldBlock,
    /// The peer is gone.
    #[error("peer closed the connection")]
    Closed,
    /// Any other error.
    #[error(transparent)]
    Io(#[from] io::Error),
}

/// Receiving failed.
#[derive(Debug, thiserror::Error)]
pub enum RecvError {
    /// Nothing to read now.
    #[error("nothing to read")]
    WouldBlock,
    /// The peer is gone (end of stream).
    #[error("peer closed the connection")]
    Closed,
    /// The datagram was refused; close the connection.
    #[error("malformed datagram: {0}")]
    Malformed(#[from] DecodeError),
    /// Any other error.
    #[error(transparent)]
    Io(io::Error),
}

/// One end of a connection.
#[derive(Debug)]
pub struct Connection {
    fd: OwnedFd,
    /// Who sends what this end receives.
    peer: Side,
}

impl Connection {
    /// Connects a client to the daemon's socket. connect() blocks (a full
    /// backlog waits instead of failing); the connection is non-blocking.
    pub fn connect(path: &SocketPath) -> io::Result<Self> {
        let fd = socket_with(
            AddressFamily::UNIX,
            SocketType::SEQPACKET,
            SocketFlags::CLOEXEC,
            None,
        )?;
        connect(&fd, &SocketAddrUnix::new(path.as_path())?)?;
        ioctl_fionbio(&fd, true)?;
        Ok(Self {
            fd,
            peer: Side::Daemon,
        })
    }

    /// A connected pair: the daemon's end, then the client's end.
    pub fn pair() -> io::Result<(Self, Self)> {
        let flags = SocketFlags::CLOEXEC | SocketFlags::NONBLOCK;
        let (daemon, client) = socketpair(AddressFamily::UNIX, SocketType::SEQPACKET, flags, None)?;
        Ok((
            Self {
                fd: daemon,
                peer: Side::Client,
            },
            Self {
                fd: client,
                peer: Side::Daemon,
            },
        ))
    }

    /// The peer process (SO_PEERCRED).
    pub fn peer_credentials(&self) -> io::Result<PeerCredentials> {
        peer_credentials(self.fd.as_fd())
    }

    /// Sends one message with its descriptors, whole or not at all.
    pub fn send(&self, envelope: &Envelope) -> Result<(), SendError> {
        let mut datagram = [0u8; MAX_DATAGRAM_BYTES];
        let len = encode(envelope, &mut datagram);
        let fds = envelope.message().fds();
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS))];
        let mut control = SendAncillaryBuffer::new(&mut space);
        if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(&fds)) {
            return Err(SendError::Io(io::Error::other("descriptors do not fit")));
        }
        let iov = [IoSlice::new(&datagram[..len])];
        match sendmsg(&self.fd, &iov, &mut control, SendFlags::NOSIGNAL) {
            Ok(sent) if sent == len => Ok(()),
            Ok(_) => Err(SendError::Io(io::Error::other("datagram cut short"))),
            Err(Errno::AGAIN) => Err(SendError::WouldBlock),
            Err(Errno::PIPE | Errno::CONNRESET) => Err(SendError::Closed),
            Err(error) => Err(SendError::Io(error.into())),
        }
    }

    /// Receives one message and validates it whole ([`decode`]). The
    /// descriptors arrive close-on-exec and are closed on any error.
    pub fn recv(&self) -> Result<Envelope, RecvError> {
        let mut datagram = [0u8; MAX_DATAGRAM_BYTES];
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS))];
        let mut control = RecvAncillaryBuffer::new(&mut space);
        let mut iov = [IoSliceMut::new(&mut datagram)];
        let received = match recvmsg(&self.fd, &mut iov, &mut control, RecvFlags::CMSG_CLOEXEC) {
            Ok(received) => received,
            Err(Errno::AGAIN) => return Err(RecvError::WouldBlock),
            Err(Errno::CONNRESET) => return Err(RecvError::Closed),
            Err(error) => return Err(RecvError::Io(error.into())),
        };
        let mut fds = Vec::new();
        let mut foreign = false;
        for message in control.drain() {
            match message {
                RecvAncillaryMessage::ScmRights(rights) => fds.extend(rights),
                _ => foreign = true,
            }
        }
        if received.flags.contains(ReturnFlags::TRUNC) {
            return Err(DecodeError::Oversized.into());
        }
        if received.flags.contains(ReturnFlags::CTRUNC) {
            return Err(DecodeError::TooManyFds.into());
        }
        if foreign {
            return Err(DecodeError::Ancillary.into());
        }
        if received.bytes == 0 && fds.is_empty() {
            return Err(RecvError::Closed);
        }
        Ok(decode(&datagram[..received.bytes], fds, self.peer)?)
    }

    /// Blocks until a datagram (or the end of the stream) is readable, with
    /// no timeout: for blocking clients and tests. The event loops register
    /// [`AsFd::as_fd`] instead.
    pub fn wait_readable(&self) -> io::Result<()> {
        let mut fds = [PollFd::new(&self.fd, PollFlags::IN)];
        loop {
            match poll(&mut fds, None) {
                Err(Errno::INTR) => continue,
                result => return result.map(drop).map_err(io::Error::from),
            }
        }
    }

    /// Sends raw bytes and descriptors as one datagram, bypassing the
    /// encoder: the fake peers use it to drive the error paths.
    #[cfg(feature = "test-support")]
    pub(crate) fn send_raw(&self, datagram: &[u8], fds: &[BorrowedFd<'_>]) -> io::Result<()> {
        let mut space = [MaybeUninit::uninit(); rustix::cmsg_space!(ScmRights(MAX_FDS + 4))];
        let mut control = SendAncillaryBuffer::new(&mut space);
        if !fds.is_empty() && !control.push(SendAncillaryMessage::ScmRights(fds)) {
            return Err(io::Error::other("descriptors do not fit"));
        }
        sendmsg(
            &self.fd,
            &[IoSlice::new(datagram)],
            &mut control,
            SendFlags::NOSIGNAL,
        )?;
        Ok(())
    }
}

impl AsFd for Connection {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}
