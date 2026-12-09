//! The media graph's advisory lock: one process at a time writes the graph.
//!
//! The lock file is opened read-only and close-on-exec, then locked with
//! `flock(LOCK_EX | LOCK_NB)`: a lock held by another open file description
//! is answered at once with [`LockOutcome::Busy`], never waited on, so an
//! event loop never blocks on it. The lock is released when the
//! [`GraphLock`] is dropped (its fd closes).

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::path::Path;

use rustix::fs::{FlockOperation, Mode, OFlags};
use rustix::io::Errno;

use crate::UapiError;

/// A held exclusive lock on the graph's lock file.
#[derive(Debug)]
pub struct GraphLock {
    fd: OwnedFd,
}

/// What [`GraphLock::try_take`] found.
#[derive(Debug)]
pub enum LockOutcome {
    /// The lock is ours until the [`GraphLock`] is dropped.
    Taken(GraphLock),
    /// Another open file description holds it.
    Busy,
}

impl GraphLock {
    /// Opens `path` (O_RDONLY | O_CLOEXEC | O_NOFOLLOW; it must exist) and
    /// takes an exclusive lock on it without waiting.
    pub fn try_take(path: &Path) -> Result<LockOutcome, UapiError> {
        let fd = rustix::fs::open(
            path,
            OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW,
            Mode::empty(),
        )
        .map_err(|errno| UapiError::LockOpen {
            path: path.to_path_buf(),
            errno,
        })?;
        match rustix::fs::flock(&fd, FlockOperation::NonBlockingLockExclusive) {
            Ok(()) => Ok(LockOutcome::Taken(Self { fd })),
            Err(Errno::WOULDBLOCK) => Ok(LockOutcome::Busy),
            Err(errno) => Err(UapiError::Lock {
                path: path.to_path_buf(),
                errno,
            }),
        }
    }
}

impl AsFd for GraphLock {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

// U3 is tests/graph_lock.rs: its lock file lives under CARGO_TARGET_TMPDIR,
// which only integration tests are given.
