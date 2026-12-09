//! The worker pool of the output stages: a list of jobs (row bands or
//! tiles, each owning the disjoint part of the output it writes) is pulled
//! by `threads` scoped workers from one shared queue, so a fast core takes
//! more jobs than a slow one (the machine mixes performance and efficiency
//! cores). One job, or one thread, runs on the caller's thread.

use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::thread;

use crate::layout::Rect;

/// An output stage that cannot run.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum StageError {
    #[error("an output-stage worker panicked")]
    WorkerPanicked,
    #[error("the {what} is {got:?}, the stream needs {want:?}")]
    Shape {
        what: &'static str,
        got: (u32, u32),
        want: (u32, u32),
    },
    #[error("S5 reads outside the sensor plane {0:?}")]
    PlaneTooSmall(Rect),
    #[error("the output buffer has {got} bytes, the layout needs {want}")]
    OutputBuffer { got: usize, want: u64 },
    #[error(transparent)]
    Unpack(#[from] super::unpack::UnpackError),
}

/// Runs `work` on every job, on up to `threads` workers.
pub(crate) fn run_jobs<J, F>(threads: NonZeroUsize, jobs: Vec<J>, work: F) -> Result<(), StageError>
where
    J: Send,
    F: Fn(J) + Sync,
{
    let workers = threads.get().min(jobs.len());
    if workers <= 1 {
        jobs.into_iter().for_each(work);
        return Ok(());
    }
    let queue = Mutex::new(jobs.into_iter());
    let next = || queue.lock().ok().and_then(|mut q| q.next());
    let (next, work) = (&next, &work);
    thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(move || {
                    while let Some(job) = next() {
                        work(job);
                    }
                })
            })
            .collect();
        let mut ok = true;
        for h in handles {
            ok &= h.join().is_ok();
        }
        if ok {
            Ok(())
        } else {
            Err(StageError::WorkerPanicked)
        }
    })
}

/// Splits `rows` (even) into bands of `band` rows (even), the last shorter.
pub(crate) fn bands(rows: u32, band: u32) -> Vec<std::ops::Range<u32>> {
    let band = band.max(2) & !1;
    (0..rows)
        .step_by(band as usize)
        .map(|start| start..(start + band).min(rows))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, Ordering};

    #[test]
    fn every_job_runs_once_on_any_thread_count() {
        for threads in [1, 3, 16] {
            let sum = AtomicU32::new(0);
            let jobs: Vec<u32> = (1..=100).collect();
            run_jobs(NonZeroUsize::new(threads).unwrap(), jobs, |j| {
                sum.fetch_add(j, Ordering::Relaxed);
            })
            .unwrap();
            assert_eq!(sum.into_inner(), 5050);
        }
    }

    #[test]
    fn bands_cover_the_rows_in_even_steps() {
        assert_eq!(bands(10, 4), vec![0..4, 4..8, 8..10]);
        assert_eq!(bands(8, 3), vec![0..2, 2..4, 4..6, 6..8]);
    }
}
