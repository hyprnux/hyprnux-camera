//! The clocks the stack and its benches read, in nanoseconds:
//! - CLOCK_MONOTONIC, the clock of sync_file signal times and frame clocks;
//! - CLOCK_BOOTTIME, which also counts the time the system was suspended, so
//!   its gap from CLOCK_MONOTONIC grows by exactly the time slept: a bench
//!   compares the gap before and after a run to know the run straddled a
//!   suspend;
//! - the CPU time of the whole process (every thread) and of the calling
//!   thread, the units of a frame's CPU cost.

use rustix::time::{clock_gettime, ClockId};

fn clock_ns(clock: ClockId) -> u64 {
    let now = clock_gettime(clock);
    // These clocks start at boot or at the process's or thread's start: both
    // fields are non-negative.
    let secs = u64::try_from(now.tv_sec).unwrap_or(0);
    let nanos = u64::try_from(now.tv_nsec).unwrap_or(0);
    secs.saturating_mul(1_000_000_000).saturating_add(nanos)
}

/// CLOCK_MONOTONIC, the clock of
/// [`FenceInfo::signalled_at_ns`](crate::FenceInfo::signalled_at_ns).
pub fn monotonic_ns() -> u64 {
    clock_ns(ClockId::Monotonic)
}

/// CLOCK_BOOTTIME: CLOCK_MONOTONIC plus the time spent suspended.
pub fn boottime_ns() -> u64 {
    clock_ns(ClockId::Boottime)
}

/// CLOCK_PROCESS_CPUTIME_ID: the CPU time of every thread of the process.
pub fn process_cpu_ns() -> u64 {
    clock_ns(ClockId::ProcessCPUTime)
}

/// CLOCK_THREAD_CPUTIME_ID: the CPU time of the calling thread.
pub fn thread_cpu_ns() -> u64 {
    clock_ns(ClockId::ThreadCPUTime)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clocks_move_forward_and_boottime_is_not_behind() {
        let (monotonic, boottime) = (monotonic_ns(), boottime_ns());
        assert!(boottime >= monotonic);
        let (process, thread) = (process_cpu_ns(), thread_cpu_ns());
        let mut spin = 0u64;
        for value in 0..200_000u64 {
            spin = std::hint::black_box(spin.wrapping_add(value));
        }
        assert!(thread_cpu_ns() > thread);
        assert!(process_cpu_ns() > process);
        assert!(process_cpu_ns() >= thread_cpu_ns());
        assert!(monotonic_ns() >= monotonic);
    }
}
