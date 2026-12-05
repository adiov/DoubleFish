//! Port of tests/DoubleFish.Core.Tests/FFmpeg/CancellationAndConcurrencyTests.cs.
//!
//! Two small rules of the process layer that protect the calling application: cancelling must
//! not hold up the thread that cancels, and only a few memory-heavy renders may run at once.
//!
//! `ConcurrencyLimiter.RunAsync` returns a task in the C#; the port's `run` blocks, so each call
//! that the C# starts without awaiting runs on a thread of its own here.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::ffmpeg::concurrency_limiter::ConcurrencyLimiter;
use crate::ffmpeg::{ffmpeg_process, Error};
use crate::{CancellationToken, CancellationTokenSource};

const PATIENCE: Duration = Duration::from_secs(10);

/// `TaskCompletionSource`: work waits at it until the test lets it go on.
#[derive(Default)]
struct Release {
    is_set: Mutex<bool>,
    changed: Condvar,
}

impl Release {
    fn set_result(&self) {
        *self.is_set.lock().unwrap() = true;
        self.changed.notify_all();
    }

    fn wait(&self) {
        let mut is_set = self.is_set.lock().unwrap();
        while !*is_set {
            is_set = self.changed.wait(is_set).unwrap();
        }
    }
}

#[test]
fn kill_on_cancel_runs_off_the_cancelling_thread_so_cancel_returns_while_the_kill_is_still_running() {
    let cancellation = CancellationTokenSource::new();
    let (kill_started, kill_started_receiver) = mpsc::channel::<(std::thread::ThreadId, Option<String>)>();
    let (let_kill_finish, let_kill_finish_receiver) = mpsc::channel::<()>();
    let cancelling_thread_id = std::thread::current().id();

    let _registration = ffmpeg_process::register_cancellation_kill(&cancellation.token(), move || {
        let thread = std::thread::current();
        let _ = kill_started.send((thread.id(), thread.name().map(str::to_string)));
        let _ = let_kill_finish_receiver.recv_timeout(PATIENCE);
    });

    // If the kill ran inside cancel() (as a plain token registration does in .NET), this call
    // would block until the kill gave up waiting, and the kill would see this thread's id.
    let cancel_started = Instant::now();
    cancellation.cancel();
    let kill_still_running_after_cancel_returned = cancel_started.elapsed() < PATIENCE;

    let started = kill_started_receiver.recv_timeout(PATIENCE);
    let _ = let_kill_finish.send(());

    let (kill_thread_id, kill_thread_name) = started.expect("The kill never ran.");
    assert!(kill_still_running_after_cancel_returned);
    assert_ne!(cancelling_thread_id, kill_thread_id);
    // `Assert.False(killUsesThreadPool)`: there is no thread pool here; the kill has a thread of
    // its own, made for it.
    assert_eq!(Some("ffmpeg-kill-on-cancel"), kill_thread_name.as_deref());
}

#[test]
fn kill_on_cancel_does_nothing_when_the_operation_ends_without_cancellation() {
    let cancellation = CancellationTokenSource::new();
    let killed = Arc::new(AtomicBool::new(false));
    let kill_flag = Arc::clone(&killed);

    drop(ffmpeg_process::register_cancellation_kill(&cancellation.token(), move || kill_flag.store(true, Ordering::SeqCst)));
    cancellation.cancel();
    std::thread::sleep(Duration::from_millis(50));

    assert!(!killed.load(Ordering::SeqCst));
}

#[test]
fn limiter_runs_at_most_its_number_at_once_and_the_rest_in_turn() {
    let limiter = ConcurrencyLimiter::new(2).unwrap();
    let release = Release::default();
    let running = AtomicI32::new(0);
    let most_at_once = AtomicI32::new(0);
    let started = AtomicI32::new(0);

    let work = |id: i32| {
        started.fetch_add(1, Ordering::SeqCst);
        let now = running.fetch_add(1, Ordering::SeqCst) + 1;
        most_at_once.fetch_max(now, Ordering::SeqCst);
        release.wait();
        running.fetch_sub(1, Ordering::SeqCst);
        id
    };

    let results: Vec<i32> = std::thread::scope(|scope| {
        let all: Vec<_> = (0..6)
            .map(|id| {
                let (limiter, work) = (&limiter, &work);
                scope.spawn(move || limiter.run(|| work(id), &CancellationToken::none()))
            })
            .collect();

        // Only two have started; the other four wait without having begun.
        let reached = wait_until(|| started.load(Ordering::SeqCst) == 2);
        std::thread::sleep(Duration::from_millis(50));
        let started_while_held = started.load(Ordering::SeqCst);

        release.set_result();
        let results = all.into_iter().map(|thread| thread.join().unwrap().unwrap()).collect();
        assert!(reached, "The condition was not reached in time.");
        assert_eq!(2, started_while_held);
        results
    });

    assert_eq!(vec![0, 1, 2, 3, 4, 5], results);
    assert_eq!(6, started.load(Ordering::SeqCst));
    assert_eq!(2, most_at_once.load(Ordering::SeqCst));
}

#[test]
fn limiter_a_call_cancelled_while_waiting_never_starts_its_work_and_the_slot_stays_usable() {
    let limiter = ConcurrencyLimiter::new(1).unwrap();
    let release = Release::default();
    let cancellation = CancellationTokenSource::new();
    let first_work_started = AtomicBool::new(false);
    let waiting_work_started = AtomicBool::new(false);

    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            limiter.run(
                || {
                    first_work_started.store(true, Ordering::SeqCst);
                    release.wait();
                    1
                },
                &CancellationToken::none(),
            )
        });
        // The C# starts the two calls one after the other on one thread, so the first has the
        // slot when the second asks for it.
        let first_has_the_slot = wait_until(|| first_work_started.load(Ordering::SeqCst));
        let waiting = scope.spawn(|| {
            limiter.run(
                || {
                    waiting_work_started.store(true, Ordering::SeqCst);
                    2
                },
                &cancellation.token(),
            )
        });
        std::thread::sleep(Duration::from_millis(50));

        cancellation.cancel();
        let waiting_outcome = waiting.join().unwrap();

        release.set_result();
        let first_outcome = first.join().unwrap();

        assert!(first_has_the_slot, "The condition was not reached in time.");
        assert!(matches!(waiting_outcome, Err(Error::Cancelled)), "{waiting_outcome:?}");
        assert!(!waiting_work_started.load(Ordering::SeqCst));
        assert_eq!(1, first_outcome.unwrap());
    });

    assert_eq!(3, limiter.run(|| 3, &CancellationToken::none()).unwrap());
}

#[test]
fn limiter_gives_the_slot_back_when_the_work_fails() {
    let limiter = ConcurrencyLimiter::new(1).unwrap();

    // Work that fails with an error ...
    let outcome = limiter.run(|| -> Result<i32, Error> { Err(Error::invalid_operation("failed")) }, &CancellationToken::none());
    assert!(matches!(outcome, Ok(Err(Error::InvalidOperation(_)))), "{outcome:?}");

    assert_eq!(7, limiter.run(|| 7, &CancellationToken::none()).unwrap());

    // ... and work that unwinds, as the C# exception does.
    let unwound = catch_unwind(AssertUnwindSafe(|| limiter.run(|| -> i32 { panic!("failed") }, &CancellationToken::none())));
    assert!(unwound.is_err());

    assert_eq!(7, limiter.run(|| 7, &CancellationToken::none()).unwrap());
}

#[test]
fn precise_previews_are_limited_to_a_few() {
    assert!((1..=2).contains(&crate::ffmpeg::precise_preview::MAX_CONCURRENT_RENDERS));
}

/// The C# `WaitUntilAsync`, without its assertion: false when the condition was not reached in
/// time (the caller asserts after it has let its threads go, so a failure cannot leave them waiting).
fn wait_until(condition: impl Fn() -> bool) -> bool {
    let give_up_at = Instant::now() + PATIENCE;
    while !condition() {
        if Instant::now() >= give_up_at {
            return false;
        }

        std::thread::sleep(Duration::from_millis(5));
    }

    true
}
