//! `Parallel.For` on rayon for this module, and a slice several workers write at the same time.
//! Not a port of a C# file. Every index computes the same values whatever thread runs it, so
//! results do not depend on the number of threads.

use std::marker::PhantomData;

use rayon::prelude::*;

use super::{Error, Result};
use crate::CancellationToken;

/// `Parallel.For(first, end, new ParallelOptions { CancellationToken = token }, body)`: runs
/// `body` for every index of `first..end` (nothing when the range is empty). Fails with
/// [`Error::Cancelled`] when the token is cancelled before or during the loop, and with the first
/// error an index reports.
pub(crate) fn for_range<F>(first: i32, end: i32, cancellation_token: &CancellationToken, body: F) -> Result<()>
where
    F: Fn(i32) -> Result<()> + Send + Sync,
{
    map_range(first, end, cancellation_token, body).map(|_| ())
}

/// The same loop for bodies that return a value per index; the values come back in index order.
pub(crate) fn map_range<T, F>(first: i32, end: i32, cancellation_token: &CancellationToken, body: F) -> Result<Vec<T>>
where
    T: Send,
    F: Fn(i32) -> Result<T> + Send + Sync,
{
    if cancellation_token.is_cancellation_requested() {
        return Err(Error::Cancelled);
    }

    if end <= first {
        return Ok(Vec::new());
    }

    // A single index runs on the calling thread, as `Parallel.For` does.
    if end - first == 1 {
        return Ok(vec![body(first)?]);
    }

    (first..end)
        .into_par_iter()
        .map(|index| {
            if cancellation_token.is_cancellation_requested() {
                return Err(Error::Cancelled);
            }

            body(index)
        })
        .collect()
}

/// An array that several workers of a parallel loop write at the same time, each its own
/// elements (the C# loops write into a shared array from `Parallel.For`).
pub(crate) struct SharedSlice<'slice, T> {
    pointer: *mut T,
    length: usize,
    slice: PhantomData<&'slice mut [T]>,
}

// SAFETY: the workers touch disjoint elements, which is the contract of the unsafe methods below.
unsafe impl<T: Send> Send for SharedSlice<'_, T> {}
unsafe impl<T: Send> Sync for SharedSlice<'_, T> {}

impl<'slice, T> SharedSlice<'slice, T> {
    pub(crate) fn new(slice: &'slice mut [T]) -> SharedSlice<'slice, T> {
        SharedSlice { pointer: slice.as_mut_ptr(), length: slice.len(), slice: PhantomData }
    }

    /// Number of elements.
    pub(crate) fn len(&self) -> usize {
        self.length
    }

    /// Writes one element.
    ///
    /// # Safety
    /// No other thread reads or writes this element during the call.
    #[inline(always)]
    pub(crate) unsafe fn write(&self, index: usize, value: T) {
        assert!(index < self.length);
        // SAFETY: inside the slice (checked above); exclusive by the caller's contract.
        unsafe { self.pointer.add(index).write(value) };
    }

    /// Reads one element.
    ///
    /// # Safety
    /// No other thread writes this element during the call.
    #[inline(always)]
    pub(crate) unsafe fn read(&self, index: usize) -> T
    where
        T: Copy,
    {
        assert!(index < self.length);
        // SAFETY: inside the slice (checked above); not written meanwhile by the caller's contract.
        unsafe { self.pointer.add(index).read() }
    }

    /// The elements from `start` on, `count` of them, for one worker.
    ///
    /// # Safety
    /// No other thread reads or writes these elements while the slice lives.
    #[allow(clippy::mut_from_ref)]
    pub(crate) unsafe fn part(&self, start: usize, count: usize) -> &mut [T] {
        assert!(start.checked_add(count).is_some_and(|end| end <= self.length));
        // SAFETY: inside the slice (checked above); exclusive by the caller's contract.
        unsafe { std::slice::from_raw_parts_mut(self.pointer.add(start), count) }
    }
}
