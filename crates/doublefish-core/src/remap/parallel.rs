//! `Parallel.For` over rows on rayon, and the frame access the row workers share. Not a port of a
//! C# file. Every row computes the same values whatever thread runs it, so results do not depend
//! on the number of threads.

use std::marker::PhantomData;

use rayon::prelude::*;

use super::{Error, Result};
use crate::CancellationToken;

/// `ParallelOptions.MaxDegreeOfParallelism`: a pool of that many threads, or `None` (rayon's
/// global pool) for 0 or less.
pub(crate) fn thread_pool(max_degree_of_parallelism: i32) -> Result<Option<rayon::ThreadPool>> {
    if max_degree_of_parallelism <= 0 {
        return Ok(None);
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(max_degree_of_parallelism as usize)
        .build()
        .map(Some)
        .map_err(|error| Error::invalid_operation(format!("The thread pool could not be created: {error}")))
}

/// `Parallel.For(0, count, options, body)`: runs `body` for every row. Fails with
/// [`Error::OperationCanceled`] when the token is cancelled before or during the loop, and with
/// the first error a row reports.
pub(crate) fn for_each_row<F>(
    count: usize,
    pool: Option<&rayon::ThreadPool>,
    cancellation_token: &CancellationToken,
    body: F,
) -> Result<()>
where
    F: Fn(usize) -> Result<()> + Send + Sync,
{
    map_rows(count, pool, cancellation_token, body).map(|_| ())
}

/// The same loop for bodies that return a value per row; the values come back in row order.
pub(crate) fn map_rows<T, F>(
    count: usize,
    pool: Option<&rayon::ThreadPool>,
    cancellation_token: &CancellationToken,
    body: F,
) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(usize) -> Result<T> + Send + Sync,
{
    if cancellation_token.is_cancellation_requested() {
        return Err(Error::OperationCanceled);
    }

    // A single row runs on the calling thread, as `Parallel.For` does.
    if count <= 1 {
        return (0..count).map(body).collect();
    }

    let run = || {
        (0..count)
            .into_par_iter()
            .map(|row| {
                if cancellation_token.is_cancellation_requested() {
                    return Err(Error::OperationCanceled);
                }

                body(row)
            })
            .collect::<Result<Vec<T>>>()
    };
    match pool {
        Some(pool) => pool.install(run),
        None => run(),
    }
}

/// The 16-bit sample at `index` of a frame of little-endian samples (`MemoryMarshal.Cast<byte,
/// ushort>` in the C#, which needs a little-endian machine; this reads the bytes in order instead).
#[inline(always)]
pub(crate) fn read_u16(frame: &[u8], index: usize) -> u16 {
    let bytes = &frame[2 * index..2 * index + 2];
    u16::from_le_bytes([bytes[0], bytes[1]])
}

/// An output frame that several row workers write at the same time, each its own samples.
pub(crate) struct SharedFrame<'frame> {
    pointer: *mut u8,
    length: usize,
    frame: PhantomData<&'frame mut [u8]>,
}

// SAFETY: the workers write disjoint samples (each output row belongs to one worker), which is
// the contract of the unsafe methods below.
unsafe impl Send for SharedFrame<'_> {}
unsafe impl Sync for SharedFrame<'_> {}

impl<'frame> SharedFrame<'frame> {
    pub(crate) fn new(frame: &'frame mut [u8]) -> SharedFrame<'frame> {
        SharedFrame { pointer: frame.as_mut_ptr(), length: frame.len(), frame: PhantomData }
    }

    /// Writes the 16-bit sample at `index` (little-endian).
    ///
    /// # Safety
    /// No other thread reads or writes this sample during the call.
    #[inline(always)]
    pub(crate) unsafe fn write_u16(&self, index: usize, value: u16) {
        assert!(2 * index + 2 <= self.length);
        // SAFETY: inside the frame (checked above); exclusive by the caller's contract.
        unsafe { self.pointer.add(2 * index).cast::<[u8; 2]>().write_unaligned(value.to_le_bytes()) };
    }

    /// Writes `count` 16-bit samples from `start` on with one value.
    ///
    /// # Safety
    /// No other thread reads or writes these samples during the call.
    pub(crate) unsafe fn fill_u16(&self, start: usize, count: usize, value: u16) {
        assert!(2 * (start + count) <= self.length);
        // SAFETY: inside the frame (checked above); exclusive by the caller's contract.
        let samples = unsafe { std::slice::from_raw_parts_mut(self.pointer.add(2 * start), 2 * count) };
        for sample in samples.chunks_exact_mut(2) {
            sample.copy_from_slice(&value.to_le_bytes());
        }
    }

    /// The bytes from `start` on, `count` of them, for one worker.
    ///
    /// # Safety
    /// No other thread reads or writes these bytes while the slice lives.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn bytes(&self, start: usize, count: usize) -> &mut [u8] {
        assert!(start + count <= self.length);
        // SAFETY: inside the frame (checked above); exclusive by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.add(start), count) }
    }
}
