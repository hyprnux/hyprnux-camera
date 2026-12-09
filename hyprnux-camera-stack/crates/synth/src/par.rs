//! Row bands over scoped threads. A full frame has 8.4 M samples and every
//! sample needs a Poisson draw and an 81-tap correlation, so the generator
//! splits each pass into contiguous bands of rows, one per thread. The work
//! of a row depends only on the row (each has its own random stream), so the
//! result does not depend on the number of threads. Threads are joined at the
//! end of each pass: no waiting, no polling.

use std::convert::Infallible;
use std::num::NonZeroUsize;
use std::thread;

/// The threads a pass uses: the machine's parallelism, at most 16.
fn threads() -> usize {
    thread::available_parallelism()
        .map(NonZeroUsize::get)
        .unwrap_or(1)
        .min(16)
}

/// Calls `work(first_row, band)` for contiguous bands of whole rows of `out`
/// (rows of `width` elements), in parallel. `out.len()` must be a multiple
/// of `width`; a `width` of 0 or an empty `out` does nothing.
pub(crate) fn for_each_band<T, F>(out: &mut [T], width: usize, work: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let result: Result<(), Infallible> = try_for_each_band(out, width, |first, band| {
        work(first, band);
        Ok(())
    });
    match result {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// [`for_each_band`] for work that can fail: every band runs, and the first
/// error (in band order) is returned. A panicking band resumes its panic.
pub(crate) fn try_for_each_band<T, E, F>(out: &mut [T], width: usize, work: F) -> Result<(), E>
where
    T: Send,
    E: Send,
    F: Fn(usize, &mut [T]) -> Result<(), E> + Sync,
{
    if width == 0 || out.is_empty() {
        return Ok(());
    }
    let rows = out.len() / width;
    let rows_per_band = rows.div_ceil(threads()).max(1);
    let work = &work;
    thread::scope(|scope| {
        let handles: Vec<_> = out
            .chunks_mut(rows_per_band * width)
            .enumerate()
            .map(|(band, chunk)| scope.spawn(move || work(band * rows_per_band, chunk)))
            .collect();
        let mut first_error = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    first_error.get_or_insert(error);
                }
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        first_error.map_or(Ok(()), Err)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_is_visited_once_with_its_index() {
        let width = 3;
        let mut out = vec![0usize; width * 37];
        for_each_band(&mut out, width, |first, band| {
            for (r, row) in band.chunks_mut(width).enumerate() {
                for v in row {
                    *v += first + r + 1;
                }
            }
        });
        for (y, row) in out.chunks(width).enumerate() {
            assert!(row.iter().all(|&v| v == y + 1), "row {y}");
        }
        let mut empty: Vec<u8> = Vec::new();
        for_each_band(&mut empty, 4, |_, _| unreachable!());
    }

    #[test]
    fn the_first_error_in_band_order_is_returned() {
        let mut out = vec![0u8; 64];
        let result = try_for_each_band(
            &mut out,
            1,
            |first, _| {
                if first > 0 {
                    Err(first)
                } else {
                    Ok(())
                }
            },
        );
        let rows_per_band = 64usize.div_ceil(threads()).max(1);
        if rows_per_band < 64 {
            assert_eq!(result, Err(rows_per_band));
        } else {
            assert_eq!(result, Ok(()));
        }
    }
}
