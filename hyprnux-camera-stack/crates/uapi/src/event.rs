//! The event loop's two kernel objects: an epoll set ([`EventSet`]) and a
//! periodic CLOCK_MONOTONIC timer ([`FrameClock`]).
//!
//! The frame path waits on fds only: a completion sync_file, a V4L2 queue, a
//! socket, and, on a bench with no sensor, a timerfd standing in for the
//! sensor's frame clock. [`EventSet::wait`] is one `epoll_wait` with no
//! timeout, restarted only when a signal interrupts it: the thread sleeps
//! until one of its fds is ready. No timer is read in a loop, nothing sleeps.
//!
//! A [`FrameClock`] expires every `period` from its first expiry, which is one
//! period after it was started (an absolute CLOCK_MONOTONIC time, so the
//! expected time of every tick is known and a late wake-up can be measured).
//! Its fd becomes readable at each expiry; [`FrameClock::take_expirations`]
//! reads how many expiries happened since the last read (more than one means
//! ticks were missed).

use std::os::fd::{AsFd, BorrowedFd, OwnedFd};

use rustix::event::epoll;
use rustix::io::Errno;
use rustix::time::{
    timerfd_create, timerfd_settime, Itimerspec, TimerfdClockId, TimerfdFlags, TimerfdTimerFlags,
    Timespec,
};

use crate::{monotonic_ns, UapiError};

/// Events [`EventSet::wait`] hands back per call at most; more ready fds are
/// returned by the next call.
const EVENTS_PER_WAIT: usize = 8;

/// The longest frame period a [`FrameClock`] accepts: one minute.
pub const MAX_FRAME_PERIOD_NS: u64 = 60_000_000_000;

const NANOS_PER_SECOND: u64 = 1_000_000_000;

/// What an fd of an [`EventSet`] is watched for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Interest {
    /// Readable (EPOLLIN): a done buffer, a socket message.
    pub read: bool,
    /// Priority data (EPOLLPRI): a pending V4L2 event.
    pub priority: bool,
    /// Room to write (EPOLLOUT): a send queue waiting on a socket.
    pub write: bool,
    /// Reported once, then disarmed until [`EventSet::modify`]
    /// (EPOLLONESHOT).
    pub one_shot: bool,
}

impl Interest {
    fn flags(self) -> epoll::EventFlags {
        let mut flags = epoll::EventFlags::empty();
        if self.read {
            flags |= epoll::EventFlags::IN;
        }
        if self.priority {
            flags |= epoll::EventFlags::PRI;
        }
        if self.write {
            flags |= epoll::EventFlags::OUT;
        }
        if self.one_shot {
            flags |= epoll::EventFlags::ONESHOT;
        }
        flags
    }
}

/// One ready fd of [`EventSet::wait_ready`]: its token and what was found.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Ready {
    pub token: u64,
    pub readable: bool,
    pub priority: bool,
    /// EPOLLOUT: room to write.
    pub writable: bool,
    /// EPOLLERR: the fd is in error (a queue error, a node gone).
    pub error: bool,
    /// EPOLLHUP: the other end is gone.
    pub hang_up: bool,
}

/// An epoll set: fds registered for readability, each with a token that
/// [`Self::wait`] returns when the fd is readable.
#[derive(Debug)]
pub struct EventSet {
    epoll: OwnedFd,
}

impl EventSet {
    /// An empty set (`epoll_create1(EPOLL_CLOEXEC)`).
    pub fn new() -> Result<Self, UapiError> {
        let epoll = epoll::create(epoll::CreateFlags::CLOEXEC).map_err(UapiError::EpollCreate)?;
        Ok(Self { epoll })
    }

    /// Watches `fd` for readability (level-triggered); [`Self::wait`] returns
    /// `token` while it is readable. The fd stays the caller's: remove it
    /// before closing it.
    pub fn add(&self, fd: BorrowedFd<'_>, token: u64) -> Result<(), UapiError> {
        epoll::add(
            &self.epoll,
            fd,
            epoll::EventData::new_u64(token),
            epoll::EventFlags::IN,
        )
        .map_err(UapiError::EpollControl)
    }

    /// Watches `fd` for what `interest` names; [`Self::wait_ready`] returns
    /// `token` with the conditions found. Errors and hang-ups are always
    /// reported (epoll adds them itself). The fd stays the caller's: remove
    /// it before closing it.
    pub fn add_with(
        &self,
        fd: BorrowedFd<'_>,
        token: u64,
        interest: Interest,
    ) -> Result<(), UapiError> {
        epoll::add(
            &self.epoll,
            fd,
            epoll::EventData::new_u64(token),
            interest.flags(),
        )
        .map_err(UapiError::EpollControl)
    }

    /// Replaces the interest of a watched `fd`; this re-arms a one-shot
    /// interest that has fired.
    pub fn modify(
        &self,
        fd: BorrowedFd<'_>,
        token: u64,
        interest: Interest,
    ) -> Result<(), UapiError> {
        epoll::modify(
            &self.epoll,
            fd,
            epoll::EventData::new_u64(token),
            interest.flags(),
        )
        .map_err(UapiError::EpollControl)
    }

    /// Changes what `fd`, added with `token`, is watched for: readability,
    /// and writability too when `writable`. A send queue waiting for room in
    /// a socket sets it, and clears it once drained.
    pub fn watch_writable(
        &self,
        fd: BorrowedFd<'_>,
        token: u64,
        writable: bool,
    ) -> Result<(), UapiError> {
        let flags = if writable {
            epoll::EventFlags::IN | epoll::EventFlags::OUT
        } else {
            epoll::EventFlags::IN
        };
        epoll::modify(&self.epoll, fd, epoll::EventData::new_u64(token), flags)
            .map_err(UapiError::EpollControl)
    }

    /// Stops watching `fd`.
    pub fn remove(&self, fd: BorrowedFd<'_>) -> Result<(), UapiError> {
        epoll::delete(&self.epoll, fd).map_err(UapiError::EpollControl)
    }

    /// Sleeps (no timeout, restarted on a signal) until at least one fd of
    /// the set is ready, then writes the ready fds into `ready`, which the
    /// caller owns (nothing is allocated), and returns how many it wrote:
    /// at most `ready.len()`, the others are returned by the next call.
    pub fn wait_ready(&self, ready: &mut [Ready]) -> Result<usize, UapiError> {
        self.wait_ready_within(ready, None)
    }

    /// [`Self::wait_ready`] bounded by `timeout_ns` (`None`: no bound); 0
    /// when nothing became ready within it. Only a watchdog of a bench may
    /// pass a bound: every normal wake is an fd's, never the timeout's.
    pub fn wait_ready_within(
        &self,
        ready: &mut [Ready],
        timeout_ns: Option<u64>,
    ) -> Result<usize, UapiError> {
        let empty = epoll::Event {
            flags: epoll::EventFlags::empty(),
            data: epoll::EventData::new_u64(0),
        };
        let mut events = [empty; EVENTS_PER_WAIT];
        let room = ready.len().min(EVENTS_PER_WAIT);
        let timeout = timeout_ns.map(|ns| Timespec {
            tv_sec: i64::try_from(ns / NANOS_PER_SECOND).unwrap_or(i64::MAX),
            // Below 10^9: the cast is exact.
            tv_nsec: (ns % NANOS_PER_SECOND) as i64,
        });
        let count = loop {
            match epoll::wait(&self.epoll, &mut events[..room], timeout.as_ref()) {
                Ok(count) => break count,
                Err(Errno::INTR) => {}
                Err(error) => return Err(UapiError::EpollWait(error)),
            }
        };
        for (slot, event) in ready.iter_mut().zip(events.iter().take(count)) {
            // `Event` is packed: copy the fields out before reading them.
            let data = event.data;
            let flags = event.flags;
            *slot = Ready {
                token: data.u64(),
                readable: flags.contains(epoll::EventFlags::IN),
                priority: flags.contains(epoll::EventFlags::PRI),
                writable: flags.contains(epoll::EventFlags::OUT),
                error: flags.contains(epoll::EventFlags::ERR),
                hang_up: flags.contains(epoll::EventFlags::HUP),
            };
        }
        Ok(count)
    }

    /// Sleeps until at least one fd of the set is readable, then replaces
    /// the contents of `ready` with the tokens of the readable fds. No
    /// timeout: `epoll_wait(-1)`, restarted only when a signal interrupts
    /// it. An fd that reports an error or a hang-up is returned too; its
    /// owner finds out what happened when it reads it.
    pub fn wait(&self, ready: &mut Vec<u64>) -> Result<(), UapiError> {
        let empty = epoll::Event {
            flags: epoll::EventFlags::empty(),
            data: epoll::EventData::new_u64(0),
        };
        let mut events = [empty; EVENTS_PER_WAIT];
        let count = loop {
            match epoll::wait(&self.epoll, &mut events, None) {
                Ok(count) => break count,
                Err(Errno::INTR) => {}
                Err(error) => return Err(UapiError::EpollWait(error)),
            }
        };
        ready.clear();
        for event in events.iter().take(count) {
            // `Event` is packed: copy the field out before reading it.
            let data = event.data;
            ready.push(data.u64());
        }
        Ok(())
    }
}

/// A periodic CLOCK_MONOTONIC timer (a timerfd): the stand-in for a sensor's
/// frame clock.
#[derive(Debug)]
pub struct FrameClock {
    fd: OwnedFd,
    period_ns: u64,
    first_expiry_ns: u64,
}

impl FrameClock {
    /// Starts a clock that expires every `period_ns`, the first time one
    /// period from now. A period of 0 or above [`MAX_FRAME_PERIOD_NS`] is
    /// refused.
    pub fn start(period_ns: u64) -> Result<Self, UapiError> {
        if period_ns == 0 || period_ns > MAX_FRAME_PERIOD_NS {
            return Err(UapiError::FramePeriod(period_ns));
        }
        let fd = timerfd_create(
            TimerfdClockId::Monotonic,
            TimerfdFlags::CLOEXEC | TimerfdFlags::NONBLOCK,
        )
        .map_err(UapiError::TimerCreate)?;
        let first_expiry_ns = monotonic_ns().saturating_add(period_ns);
        let spec = Itimerspec {
            it_interval: timespec(period_ns),
            it_value: timespec(first_expiry_ns),
        };
        timerfd_settime(&fd, TimerfdTimerFlags::ABSTIME, &spec).map_err(UapiError::TimerSet)?;
        Ok(Self {
            fd,
            period_ns,
            first_expiry_ns,
        })
    }

    pub fn period_ns(&self) -> u64 {
        self.period_ns
    }

    /// When expiry `n` (0 for the first) was due, in CLOCK_MONOTONIC ns.
    pub fn expiry_ns(&self, n: u64) -> u64 {
        self.first_expiry_ns
            .saturating_add(n.saturating_mul(self.period_ns))
    }

    /// The expiries since the last call, read from the timerfd. Called when
    /// the event set reports the clock readable; 0 if it was not (the fd is
    /// non-blocking, so the read never waits).
    pub fn take_expirations(&self) -> Result<u64, UapiError> {
        let mut count = [0u8; 8];
        match rustix::io::read(&self.fd, &mut count) {
            Ok(8) => Ok(u64::from_ne_bytes(count)),
            Ok(_) => Err(UapiError::TimerRead(Errno::IO)),
            Err(Errno::AGAIN) => Ok(0),
            Err(error) => Err(UapiError::TimerRead(error)),
        }
    }
}

impl AsFd for FrameClock {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.fd.as_fd()
    }
}

/// `nanoseconds` as a timespec.
fn timespec(nanoseconds: u64) -> Timespec {
    // Both quotient and remainder fit an i64: the quotient is at most
    // u64::MAX / 1e9, the remainder below 1e9.
    Timespec {
        tv_sec: (nanoseconds / NANOS_PER_SECOND) as i64,
        tv_nsec: (nanoseconds % NANOS_PER_SECOND) as i64,
    }
}

#[cfg(test)]
mod tests {
    use rustix::event::{eventfd, EventfdFlags};

    use super::*;

    #[test]
    fn a_frame_clock_ticks_through_the_event_set() {
        const TOKEN: u64 = 7;
        let period = 2_000_000;
        let clock = FrameClock::start(period).unwrap();
        let set = EventSet::new().unwrap();
        set.add(clock.as_fd(), TOKEN).unwrap();
        assert_eq!(clock.take_expirations().unwrap(), 0, "not expired yet");
        let mut ready = Vec::new();
        let mut expirations = 0;
        while expirations < 3 {
            set.wait(&mut ready).unwrap();
            assert_eq!(ready, [TOKEN]);
            expirations += clock.take_expirations().unwrap();
        }
        let now = monotonic_ns();
        assert!(
            now >= clock.expiry_ns(expirations - 1),
            "woke before the tick"
        );
        assert_eq!(clock.expiry_ns(1) - clock.expiry_ns(0), period);
        set.remove(clock.as_fd()).unwrap();
    }

    #[test]
    fn the_set_returns_the_token_of_a_readable_fd() {
        let set = EventSet::new().unwrap();
        let first = eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).unwrap();
        let second = eventfd(0, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).unwrap();
        set.add(first.as_fd(), 1).unwrap();
        set.add(second.as_fd(), 2).unwrap();
        rustix::io::write(&second, &1u64.to_ne_bytes()).unwrap();
        let mut ready = vec![99];
        set.wait(&mut ready).unwrap();
        assert_eq!(ready, [2]);
        set.remove(second.as_fd()).unwrap();
        rustix::io::write(&first, &1u64.to_ne_bytes()).unwrap();
        set.wait(&mut ready).unwrap();
        assert_eq!(ready, [1]);
        assert!(set.remove(second.as_fd()).is_err(), "already removed");
    }

    /// U4: a one-shot interest is reported once and again only after
    /// `modify`; a pipe whose writer is closed reports a hang-up.
    #[test]
    fn one_shot_fires_once_and_hang_up_is_reported() {
        let set = EventSet::new().unwrap();
        let fd = eventfd(1, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).unwrap();
        let once = Interest {
            read: true,
            one_shot: true,
            ..Interest::default()
        };
        set.add_with(fd.as_fd(), 5, once).unwrap();
        let mut ready = [Ready::default(); 4];
        assert_eq!(set.wait_ready(&mut ready).unwrap(), 1);
        assert_eq!((ready[0].token, ready[0].readable), (5, true));
        // Still readable, but disarmed: a second readable fd is the only one
        // reported.
        let other = eventfd(1, EventfdFlags::CLOEXEC | EventfdFlags::NONBLOCK).unwrap();
        set.add(other.as_fd(), 6).unwrap();
        assert_eq!(set.wait_ready(&mut ready).unwrap(), 1);
        assert_eq!(ready[0].token, 6);
        set.remove(other.as_fd()).unwrap();
        set.modify(fd.as_fd(), 5, once).unwrap();
        assert_eq!(set.wait_ready(&mut ready).unwrap(), 1);
        assert_eq!(ready[0].token, 5);
        set.remove(fd.as_fd()).unwrap();

        let (reader, writer) = std::io::pipe().unwrap();
        set.add_with(reader.as_fd(), 9, Interest::default())
            .unwrap();
        drop(writer);
        assert_eq!(set.wait_ready(&mut ready).unwrap(), 1);
        assert_eq!(
            ready[0],
            Ready {
                token: 9,
                readable: false,
                priority: false,
                writable: false,
                error: false,
                hang_up: true,
            }
        );
        set.remove(reader.as_fd()).unwrap();
    }

    /// A write interest reports room in a socket; with no interest at all
    /// (events 0) only a hang-up wakes the set.
    #[test]
    fn write_interest_and_no_interest() {
        let set = EventSet::new().unwrap();
        let (ours, theirs) = std::os::unix::net::UnixStream::pair().unwrap();
        let write = Interest {
            write: true,
            ..Interest::default()
        };
        set.add_with(ours.as_fd(), 3, write).unwrap();
        let mut ready = [Ready::default(); 4];
        assert_eq!(set.wait_ready_within(&mut ready, Some(0)).unwrap(), 1);
        assert_eq!((ready[0].token, ready[0].writable), (3, true));
        set.modify(ours.as_fd(), 3, Interest::default()).unwrap();
        assert_eq!(set.wait_ready_within(&mut ready, Some(0)).unwrap(), 0);
        drop(theirs);
        assert_eq!(set.wait_ready_within(&mut ready, Some(0)).unwrap(), 1);
        assert!(ready[0].hang_up);
        set.remove(ours.as_fd()).unwrap();
    }

    #[test]
    fn periods_are_validated() {
        assert!(matches!(
            FrameClock::start(0),
            Err(UapiError::FramePeriod(0))
        ));
        assert!(FrameClock::start(MAX_FRAME_PERIOD_NS + 1).is_err());
        let spec = timespec(35_000_000_123);
        assert_eq!((spec.tv_sec, spec.tv_nsec), (35, 123));
    }
}
