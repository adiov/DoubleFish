//! Not a port of a C# file: the pieces of `System.Threading` and `System.Diagnostics.Stopwatch` the sinks lean
//! on, with the behaviour the C# relies on.
//!
//! - [`ticks`]: `Stopwatch.GetTimestamp()`.
//! - [`Abort`]: `CancellationTokenSource.CreateLinkedTokenSource(cancellation)`.
//! - [`CancelRegistration`]: `CancellationToken.Register(callback)`. The token of this crate is a flag without
//!   callbacks, so a registration is a thread that looks at the flag every few milliseconds.
//! - [`BlockingQueue`]: `BlockingCollection<T>` over a `ConcurrentQueue<T>`.
//! - [`Semaphore`]: `SemaphoreSlim`.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::CancellationToken;

/// How often a blocked wait looks at its abort flag.
const POLL: Duration = Duration::from_millis(20);

/// `Stopwatch.GetTimestamp()`: nanoseconds since the first call in this process.
pub(crate) fn ticks() -> i64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_nanos() as i64
}

/// `Stopwatch.GetElapsedTime(since)`.
pub(crate) fn elapsed_since(since: i64) -> Duration {
    Duration::from_nanos((ticks() - since).max(0) as u64)
}

/// Ticks to seconds (`ticks / Stopwatch.Frequency`).
pub(crate) fn seconds(tick_count: i64) -> f64 {
    tick_count as f64 * (1.0 / 1e9)
}

/// Locks a mutex; a lock poisoned by a panicking thread is taken all the same (the data are plain values).
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A wait was ended by its [`Abort`] (the C# `OperationCanceledException` of a linked token).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Aborted;

/// A cancellation source linked to the caller's token: cancelled when the sink cancels it or the caller cancels.
#[derive(Debug)]
pub(crate) struct Abort {
    own: AtomicBool,
    cancellation: CancellationToken,
}

impl Abort {
    pub(crate) fn linked_to(cancellation: &CancellationToken) -> Abort {
        Abort { own: AtomicBool::new(false), cancellation: cancellation.clone() }
    }

    pub(crate) fn cancel(&self) {
        self.own.store(true, Ordering::SeqCst);
    }

    pub(crate) fn is_cancellation_requested(&self) -> bool {
        self.own.load(Ordering::SeqCst) || self.cancellation.is_cancellation_requested()
    }
}

/// `CancellationTokenRegistration`: runs an action once, soon after the token is cancelled.
pub(crate) struct CancelRegistration {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl CancelRegistration {
    /// `cancellation.Register(action)`. The action runs on a thread of its own, within a few milliseconds of the cancel.
    pub(crate) fn register(cancellation: &CancellationToken, action: impl FnOnce() + Send + 'static) -> CancelRegistration {
        let stop = Arc::new(AtomicBool::new(false));
        let token = cancellation.clone();
        let stopped = Arc::clone(&stop);
        let thread = std::thread::Builder::new()
            .name("sink cancel watch".to_string())
            .spawn(move || {
                while !stopped.load(Ordering::SeqCst) {
                    if token.is_cancellation_requested() {
                        action();
                        return;
                    }

                    std::thread::sleep(Duration::from_millis(5));
                }
            })
            .ok();
        CancelRegistration { stop, thread }
    }

    /// A registration of nothing (before the real one exists).
    pub(crate) fn none() -> CancelRegistration {
        CancelRegistration { stop: Arc::new(AtomicBool::new(true)), thread: None }
    }

    /// `CancellationTokenRegistration.Dispose()`: the action will not start any more; one that is running is waited for.
    pub(crate) fn dispose(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl Drop for CancelRegistration {
    fn drop(&mut self) {
        self.dispose();
    }
}

struct QueueState<T> {
    items: VecDeque<T>,
    adding_completed: bool,
}

/// `BlockingCollection<T>`: first in, first out, optionally bounded.
pub(crate) struct BlockingQueue<T> {
    state: Mutex<QueueState<T>>,
    changed: Condvar,
    bound: Option<usize>,
}

impl<T> BlockingQueue<T> {
    pub(crate) fn new(bound: Option<usize>) -> BlockingQueue<T> {
        BlockingQueue { state: Mutex::new(QueueState { items: VecDeque::new(), adding_completed: false }), changed: Condvar::new(), bound }
    }

    /// `Add(item, token)`: waits while a bounded queue is full.
    pub(crate) fn add(&self, item: T, abort: Option<&Abort>) -> Result<(), Aborted> {
        let mut state = lock(&self.state);
        while self.bound.is_some_and(|bound| state.items.len() >= bound) {
            if abort.is_some_and(Abort::is_cancellation_requested) {
                return Err(Aborted);
            }

            state = self.changed.wait_timeout(state, POLL).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }

        if abort.is_some_and(Abort::is_cancellation_requested) {
            return Err(Aborted);
        }

        state.items.push_back(item);
        self.changed.notify_all();
        Ok(())
    }

    /// `Take(token)` / one step of `GetConsumingEnumerable(token)`: the next item; `None` when adding was completed
    /// and nothing is left.
    pub(crate) fn take(&self, abort: Option<&Abort>) -> Result<Option<T>, Aborted> {
        let mut state = lock(&self.state);
        loop {
            if abort.is_some_and(Abort::is_cancellation_requested) {
                return Err(Aborted);
            }

            if let Some(item) = state.items.pop_front() {
                self.changed.notify_all();
                return Ok(Some(item));
            }

            if state.adding_completed {
                return Ok(None);
            }

            state = self.changed.wait_timeout(state, POLL).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }

    pub(crate) fn complete_adding(&self) {
        lock(&self.state).adding_completed = true;
        self.changed.notify_all();
    }
}

/// `SemaphoreSlim`, as far as the sinks use it.
pub(crate) struct Semaphore {
    count: Mutex<u64>,
    changed: Condvar,
}

impl Semaphore {
    pub(crate) fn new() -> Semaphore {
        Semaphore { count: Mutex::new(0), changed: Condvar::new() }
    }

    pub(crate) fn release(&self) {
        *lock(&self.count) += 1;
        self.changed.notify_one();
    }

    /// `Wait(token)`.
    pub(crate) fn wait(&self, abort: &Abort) -> Result<(), Aborted> {
        let mut count = lock(&self.count);
        loop {
            if abort.is_cancellation_requested() {
                return Err(Aborted);
            }

            if *count > 0 {
                *count -= 1;
                return Ok(());
            }

            count = self.changed.wait_timeout(count, POLL).unwrap_or_else(std::sync::PoisonError::into_inner).0;
        }
    }
}

/// `thread.Join(milliseconds)`: true when the thread has ended within the time.
pub(crate) fn join_within(thread: &JoinHandle<()>, limit: Duration) -> bool {
    let start = Instant::now();
    loop {
        if thread.is_finished() {
            return true;
        }

        if start.elapsed() >= limit {
            return false;
        }

        std::thread::sleep(Duration::from_millis(2));
    }
}
