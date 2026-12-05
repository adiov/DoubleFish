//! Port of src/DoubleFish.Core/FFmpeg/ConcurrencyLimiter.cs.

use std::sync::{Condvar, Mutex, PoisonError};
use std::time::Duration;

use crate::CancellationToken;

use super::{Error, Result};

/// Lets at most a fixed number of pieces of work run at the same time; the others wait in line
/// without holding any resources, and a caller that cancels while waiting leaves the line without
/// its work ever starting.
///
/// Used for precise previews, each of which holds whole 16-bit frames in this process's memory
/// (about 190 MB for a 4096 pixel wide preview of a 4K clip). A user interface that asks for a
/// new preview on every slider movement without cancelling the previous one would otherwise have
/// dozens of them in memory at once (measured: 40 requests 30 ms apart reached 7.7 GB).
#[derive(Debug)]
pub(crate) struct ConcurrencyLimiter {
    max_concurrent: i32,
    free_slots: Mutex<i32>,
    slot_freed: Condvar,
}

/// How often a waiting caller looks at its cancellation token (the token cannot wake a waiter).
const CANCELLATION_POLL_INTERVAL: Duration = Duration::from_millis(5);

impl ConcurrencyLimiter {
    /// Creates a limiter. `max_concurrent` is how many pieces of work may run at once; at least 1.
    pub(crate) fn new(max_concurrent: i32) -> Result<ConcurrencyLimiter> {
        if max_concurrent < 1 {
            return Err(Error::argument_out_of_range(
                format!("maxConcurrent ('{max_concurrent}') must be greater than or equal to '1'."),
                "maxConcurrent",
            ));
        }

        Ok(ConcurrencyLimiter { max_concurrent, free_slots: Mutex::new(max_concurrent), slot_freed: Condvar::new() })
    }

    /// How many pieces of work may run at once.
    pub(crate) fn max_concurrent(&self) -> i32 {
        self.max_concurrent
    }

    /// Runs `work` as soon as a slot is free and returns its result. The slot is given back when
    /// the work ends, however it ends (also when it panics).
    ///
    /// The token cancels the wait for a slot ([`Error::Cancelled`]); the work is then never
    /// started. Cancelling the work itself is the work's own business.
    pub(crate) fn run<T>(&self, work: impl FnOnce() -> T, cancellation_token: &CancellationToken) -> Result<T> {
        {
            let mut free_slots = self.free_slots.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                // Like SemaphoreSlim.WaitAsync: a cancelled token wins even when a slot is free.
                if cancellation_token.is_cancellation_requested() {
                    return Err(Error::Cancelled);
                }

                if *free_slots > 0 {
                    *free_slots -= 1;
                    break;
                }

                free_slots = self
                    .slot_freed
                    .wait_timeout(free_slots, CANCELLATION_POLL_INTERVAL)
                    .unwrap_or_else(PoisonError::into_inner)
                    .0;
            }
        }

        let _slot = SlotGuard { limiter: self };
        Ok(work())
    }
}

/// Gives the slot back when dropped.
struct SlotGuard<'limiter> {
    limiter: &'limiter ConcurrencyLimiter,
}

impl Drop for SlotGuard<'_> {
    fn drop(&mut self) {
        *self.limiter.free_slots.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        self.limiter.slot_freed.notify_one();
    }
}
