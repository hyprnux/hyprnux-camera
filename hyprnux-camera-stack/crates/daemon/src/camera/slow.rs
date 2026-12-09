//! The slow-GPU knob, for tests and the fake camera only:
//! `--slow-gpu MS[,FIRST_MS]` with `--pipeline fake:<scenario>`.
//!
//! Each GPU pass takes at least MS milliseconds from its submission to the
//! moment the loop sees it done, whatever else runs on the GPU: when the GPU
//! finishes it sooner, its sync_file, once readable, leaves the event set
//! while a timer under the same token runs for the rest; a pass the GPU
//! takes longer on is seen done when it ends. The warm-up runs likewise.
//! With FIRST_MS, the first pass of each stream after STREAMON takes at
//! least FIRST_MS instead (a cold GPU at the start). A pass with no
//! sync_file (completed in place) is not held. At the stream's end the
//! path prints how long the passes took (the first one apart), which the
//! tests' arithmetic reads.
//!
//! It exists only in a build with the `fake-camera` feature, which the
//! package never enables: without it this module, the option and every call
//! to it are not compiled, and `--slow-gpu` is an unknown argument (exit
//! 64). With the feature, `main` refuses it unless the pipeline is a fake.

use std::os::fd::{AsFd, OwnedFd};

use hyprnux_camera_stack_capture::kernel::{Interest, Kernel};
use hyprnux_camera_stack_uapi::monotonic_ns;
use rustix::event::{poll, PollFd, PollFlags};
use rustix::time::{
    timerfd_create, timerfd_settime, Itimerspec, TimerfdClockId, TimerfdFlags, TimerfdTimerFlags,
    Timespec,
};

/// The longest pass the knob asks for, ms.
const MOST_MS: u64 = 60_000;

/// How long a GPU pass takes at least.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlowGpu {
    pub every_ns: u64,
    /// The first pass after STREAMON, when it differs.
    pub first_ns: Option<u64>,
}

impl SlowGpu {
    /// `MS` or `MS,FIRST_MS`, whole milliseconds up to 60000.
    pub fn parse(value: &str) -> Option<SlowGpu> {
        let ns = |ms: &str| {
            ms.parse::<u64>()
                .ok()
                .filter(|&ms| ms <= MOST_MS)
                .map(|ms| ms * 1_000_000)
        };
        let (every_ns, first_ns) = match value.split_once(',') {
            Some((every, first)) => (ns(every)?, Some(ns(first)?)),
            None => (ns(value)?, None),
        };
        Some(SlowGpu { every_ns, first_ns })
    }
}

/// One stream's knob: the timer that holds the pass in flight, and how
/// long the passes took.
pub struct Delay {
    knob: SlowGpu,
    timer: OwnedFd,
    /// When the pass in flight (or the warm-up run) was submitted.
    submitted_ns: u64,
    /// Stream passes the GPU finished.
    passes: u64,
    /// The pass in flight is held: the timer is in the event set.
    held: bool,
    /// Submission to seen done: the first stream pass, then the sum and
    /// count of the others.
    first_took_ns: Option<u64>,
    took_ns: u64,
    took: u64,
}

fn timespec(ns: u64) -> Timespec {
    Timespec {
        tv_sec: (ns / 1_000_000_000) as i64,
        tv_nsec: (ns % 1_000_000_000) as i64,
    }
}

impl Delay {
    pub fn new(knob: SlowGpu) -> Result<Delay, String> {
        let timer = timerfd_create(
            TimerfdClockId::Monotonic,
            TimerfdFlags::CLOEXEC | TimerfdFlags::NONBLOCK,
        )
        .map_err(|e| format!("the slow-GPU timer: {e}"))?;
        Ok(Delay {
            knob,
            timer,
            submitted_ns: 0,
            passes: 0,
            held: false,
            first_took_ns: None,
            took_ns: 0,
            took: 0,
        })
    }

    /// Arms the timer once, `ns` from now (0 disarms it).
    fn arm(&self, ns: u64) -> Result<(), String> {
        let spec = Itimerspec {
            it_interval: timespec(0),
            it_value: timespec(ns),
        };
        timerfd_settime(&self.timer, TimerfdTimerFlags::empty(), &spec)
            .map(drop)
            .map_err(|e| format!("the slow-GPU timer: {e}"))
    }

    /// What is left of `least` since the submission.
    fn left(&self, least: u64) -> u64 {
        (self.submitted_ns + least).saturating_sub(monotonic_ns())
    }

    /// A pass (or a warm-up run) goes to the GPU now.
    pub fn submitted(&mut self) {
        self.submitted_ns = monotonic_ns();
    }

    /// After a warm-up run: waits until it took the knob's time.
    pub fn warm_up_run(&self) -> Result<(), String> {
        let left = self.left(self.knob.every_ns);
        if left == 0 {
            return Ok(());
        }
        self.arm(left)?;
        let mut fds = [PollFd::new(&self.timer, PollFlags::IN)];
        poll(&mut fds, None).map_err(|e| format!("the slow-GPU timer: {e}"))?;
        Ok(())
    }

    /// The pass in flight is seen done now.
    fn seen(&mut self) {
        let took = monotonic_ns().saturating_sub(self.submitted_ns);
        if self.first_took_ns.is_none() {
            self.first_took_ns = Some(took);
        } else {
            self.took_ns += took;
            self.took += 1;
        }
    }

    /// At a GPU wake under `token`: whether the pass in flight is done for
    /// the loop. The GPU finishing a pass (its `sync` readable) before the
    /// knob's time moves the sync_file out of the event set and puts the
    /// timer in, armed for the rest; the timer's wake ends the hold.
    pub fn gate<K: Kernel>(
        &mut self,
        kernel: &mut K,
        token: u64,
        sync: Option<&impl AsFd>,
    ) -> Result<bool, String> {
        if self.held {
            self.held = false;
            let _ = kernel.deregister(self.timer.as_fd(), token);
            self.arm(0)?;
            self.seen();
            return Ok(true);
        }
        let least = match (self.passes, self.knob.first_ns) {
            (0, Some(first)) => first,
            _ => self.knob.every_ns,
        };
        self.passes += 1;
        let left = self.left(least);
        let Some(sync) = sync.filter(|_| left > 0) else {
            self.seen();
            return Ok(true);
        };
        let _ = kernel.deregister(sync.as_fd(), token);
        self.arm(left)?;
        let interest = Interest {
            read: true,
            ..Interest::default()
        };
        kernel
            .register(self.timer.as_fd(), token, interest)
            .map_err(|e| format!("the slow-GPU timer: {e}"))?;
        self.held = true;
        Ok(false)
    }

    /// The stream is down: the timer leaves the event set. Returns the
    /// passes' line.
    pub fn stop<K: Kernel>(&mut self, kernel: &mut K, token: u64) -> String {
        if self.held {
            self.held = false;
            let _ = kernel.deregister(self.timer.as_fd(), token);
            let _ = self.arm(0);
        }
        let ms = |ns: u64| ns as f64 / 1e6;
        format!(
            "slow-GPU knob: {} passes seen done, submission to seen done: the first {:.1} ms, the others {:.1} ms on average (at least {} ms)",
            self.took + u64::from(self.first_took_ns.is_some()),
            ms(self.first_took_ns.unwrap_or(0)),
            ms(self.took_ns / self.took.max(1)),
            self.knob.every_ns / 1_000_000
        )
    }
}

#[cfg(test)]
mod tests {
    use super::SlowGpu;

    #[test]
    fn the_knob_reads_ms_or_ms_and_first_ms() {
        assert_eq!(
            SlowGpu::parse("150"),
            Some(SlowGpu {
                every_ns: 150_000_000,
                first_ns: None
            })
        );
        assert_eq!(
            SlowGpu::parse("0,1400"),
            Some(SlowGpu {
                every_ns: 0,
                first_ns: Some(1_400_000_000)
            })
        );
        for wrong in ["", "x", "-1", "1.5", "60001", "1,", ",1", "1,2,3"] {
            assert_eq!(SlowGpu::parse(wrong), None, "{wrong:?}");
        }
    }
}
