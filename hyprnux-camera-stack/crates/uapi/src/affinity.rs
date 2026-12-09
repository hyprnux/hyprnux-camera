//! Pinning the calling thread to one CPU, so that a bench's reader and
//! writer run on known, separate cores (and separate private caches), or
//! keeping it off one, so that a measuring process leaves the bench's core
//! alone.

use rustix::thread::{sched_setaffinity, CpuSet};

use crate::UapiError;

/// Restricts the calling thread to CPU `cpu` (sched_setaffinity).
pub fn pin_current_thread(cpu: usize) -> Result<(), UapiError> {
    if cpu >= CpuSet::MAX_CPU {
        return Err(UapiError::NoSuchCpu {
            cpu,
            limit: CpuSet::MAX_CPU,
        });
    }
    let mut set = CpuSet::new();
    set.set(cpu);
    sched_setaffinity(None, &set).map_err(|source| UapiError::PinThread { cpu, source })
}

/// Lets the calling thread run on every CPU but `cpu` (sched_setaffinity;
/// the kernel keeps the CPUs that exist).
pub fn keep_current_thread_off(cpu: usize) -> Result<(), UapiError> {
    if cpu >= CpuSet::MAX_CPU {
        return Err(UapiError::NoSuchCpu {
            cpu,
            limit: CpuSet::MAX_CPU,
        });
    }
    let mut set = CpuSet::new();
    (0..CpuSet::MAX_CPU)
        .filter(|&other| other != cpu)
        .for_each(|other| set.set(other));
    sched_setaffinity(None, &set).map_err(|source| UapiError::PinThread { cpu, source })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_thread_can_be_pinned_and_a_bad_cpu_is_refused() {
        let handle = std::thread::spawn(|| {
            pin_current_thread(0).unwrap();
            rustix::thread::sched_getcpu()
        });
        assert_eq!(handle.join().unwrap(), 0);
        let handle = std::thread::spawn(|| {
            pin_current_thread(0).unwrap();
            keep_current_thread_off(0).unwrap();
            rustix::thread::sched_getaffinity(None).unwrap().is_set(0)
        });
        assert!(!handle.join().unwrap());
        assert!(matches!(
            pin_current_thread(CpuSet::MAX_CPU),
            Err(UapiError::NoSuchCpu { .. })
        ));
    }
}
