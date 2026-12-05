//! The `Parallel.For` of the C# module (StabilizationAnalyzer.cs `Run`, SyntheticClip.cs), on scoped std
//! threads: the crate has no dependencies, the thread cap of the caller is honoured exactly, and the results
//! come back in index order whatever the thread count, so nothing computed from them depends on it.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::StabilizerError;

/// The C# `CancellationToken` (and its source): cancelling makes a running analysis end with
/// [`StabilizerError::Canceled`]. Clones share the flag.
#[derive(Clone, Debug, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    pub fn new() -> CancellationToken {
        CancellationToken::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }

    pub(crate) fn check(&self) -> Result<(), StabilizerError> {
        if self.is_cancelled() {
            Err(StabilizerError::Canceled)
        } else {
            Ok(())
        }
    }
}

/// Runs `body(i)` for i in [from, to) on up to `threads` threads and returns the results in index order.
/// An error of the body is passed on as it is (the one of the lowest index that was reached) and stops the
/// remaining indices from starting; without one, a cancelled token gives [`StabilizerError::Canceled`].
pub(crate) fn run<T, F>(
    from: usize,
    to: usize,
    threads: usize,
    cancellation: Option<&CancellationToken>,
    body: F,
) -> Result<Vec<T>, StabilizerError>
where
    T: Send,
    F: Fn(usize) -> Result<T, StabilizerError> + Sync,
{
    if to <= from {
        return Ok(Vec::new());
    }

    let count = to - from;
    let cancelled = || cancellation.is_some_and(|c| c.is_cancelled());
    if cancelled() {
        return Err(StabilizerError::Canceled);
    }

    let next = AtomicUsize::new(from);
    let stop = AtomicBool::new(false);
    let first: Mutex<Option<(usize, StabilizerError)>> = Mutex::new(None);
    let work = || -> Vec<(usize, T)> {
        let mut done = Vec::new();
        loop {
            if stop.load(Ordering::SeqCst) || cancelled() {
                break;
            }

            let i = next.fetch_add(1, Ordering::SeqCst);
            if i >= to {
                break;
            }

            match body(i) {
                Ok(value) => done.push((i, value)),
                Err(error) => {
                    let mut slot = first.lock().expect("no panic while the lock is held");
                    if slot.as_ref().is_none_or(|(index, _)| i < *index) {
                        *slot = Some((i, error));
                    }

                    stop.store(true, Ordering::SeqCst);
                }
            }
        }

        done
    };

    let workers = threads.max(1).min(count);
    let mut parts: Vec<Vec<(usize, T)>> = Vec::with_capacity(workers);
    if workers == 1 {
        parts.push(work());
    } else {
        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..workers).map(|_| scope.spawn(work)).collect();
            for handle in handles {
                match handle.join() {
                    Ok(part) => parts.push(part),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });
    }

    if let Some((_, error)) = first.into_inner().expect("no panic while the lock is held") {
        return Err(error);
    }

    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for (i, value) in parts.into_iter().flatten() {
        results[i - from] = Some(value);
    }

    if results.iter().any(Option::is_none) {
        return Err(StabilizerError::Canceled);
    }

    Ok(results.into_iter().flatten().collect())
}

/// [`run`] for a body that cannot fail and without a cancellation token.
pub(crate) fn map<T, F>(count: usize, threads: usize, body: F) -> Vec<T>
where
    T: Send,
    F: Fn(usize) -> T + Sync,
{
    match run(0, count, threads, None, |i| Ok(body(i))) {
        Ok(values) => values,
        Err(_) => unreachable!("the body returns no error and no token is given"),
    }
}
