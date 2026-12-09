//! One `poll()` on one fd, in one of two modes.
//!
//! - A wait: no timeout. The thread sleeps until the kernel wakes it, and the
//!   call is restarted only when a signal interrupts it. No timer, no loop on
//!   the clock.
//! - A readiness probe: a single `poll()` with a zero timeout, never repeated.
//!   It answers "is the fd ready at this instant?" so a bench can record that a
//!   fence is still pending at a given point. It is not a way to wait.

use std::os::fd::BorrowedFd;

use rustix::event::{PollFd, PollFlags, Timespec};
use rustix::io::Errno;

/// Whether [`poll_fd`] sleeps until the fd is ready or asks once.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PollMode {
    /// Sleep until ready: no timeout.
    Wait,
    /// One-shot readiness probe: a zero timeout, one call.
    Probe,
}

/// Why [`poll_fd`] could not answer.
#[derive(Debug)]
pub(crate) enum PollFailure {
    /// `poll()` itself failed.
    Call(Errno),
    /// The fd reported an error, a hang-up or an invalid fd, or woke a wait
    /// without the events asked for; the raw `revents` bits.
    Broken(u32),
}

/// Polls `fd` for `events` in `mode`. `Ok(true)`: every event in `events` is
/// ready. `Ok(false)`: a probe found the fd not ready (a wait never returns it).
pub(crate) fn poll_fd(
    fd: BorrowedFd<'_>,
    events: PollFlags,
    mode: PollMode,
) -> Result<bool, PollFailure> {
    let zero = Timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let timeout = match mode {
        PollMode::Wait => None,
        PollMode::Probe => Some(&zero),
    };
    loop {
        let mut fds = [PollFd::from_borrowed_fd(fd, events)];
        match rustix::event::poll(&mut fds, timeout) {
            Ok(_) => {
                let revents = fds[0].revents();
                let broken = PollFlags::ERR | PollFlags::HUP | PollFlags::NVAL;
                if revents.intersects(broken) {
                    return Err(PollFailure::Broken(u32::from(revents.bits())));
                }
                if revents.contains(events) {
                    return Ok(true);
                }
                return match mode {
                    PollMode::Probe => Ok(false),
                    PollMode::Wait => Err(PollFailure::Broken(u32::from(revents.bits()))),
                };
            }
            // Only a wait is restarted; a probe is one call by definition.
            Err(Errno::INTR) if mode == PollMode::Wait => {}
            Err(error) => return Err(PollFailure::Call(error)),
        }
    }
}
