//! Port of tests/DoubleFish.Core.Tests/FFmpeg/CinemaRawPlaybackPrefetchTests.cs.
//!
//! The C# tests are asynchronous; here the calls block, and where a C# test cancels while a call
//! is pending the call runs on a thread of its own. A callback that the C# lets throw
//! `InvalidOperationException` answers with `CrxError::Argument` here (an error the prefetch does
//! not swallow either).

use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::mpsc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use doublefish_crx::CrxError;

use crate::ffmpeg::cinema_raw_playback_prefetch::CinemaRawPlaybackPrefetch;
use crate::{CancellationToken, CancellationTokenSource};

/// `cancellationToken.WaitHandle.WaitOne(timeout)`: true when the token was cancelled in time.
fn wait_for_cancellation(token: &doublefish_crx::CancellationToken, timeout: Duration) -> bool {
    let started = Instant::now();
    while started.elapsed() < timeout {
        if token.is_cancellation_requested() {
            return true;
        }

        std::thread::sleep(Duration::from_millis(1));
    }

    token.is_cancellation_requested()
}

#[test]
fn matching_request_uses_the_decoded_mosaic() {
    let calls = Arc::new(AtomicI32::new(0));
    let counted = Arc::clone(&calls);
    let mut prefetch = CinemaRawPlaybackPrefetch::new(
        4,
        Arc::new(move |frame, samples, _| {
            counted.fetch_add(1, Ordering::SeqCst);
            samples[0] = frame as u16;
            Ok(())
        }),
    );
    let mut buffer = vec![0_u16; 4];
    prefetch.start(12, &CancellationToken::none()).unwrap();
    prefetch.take_or_decode(12, &mut buffer, &CancellationToken::none()).unwrap();
    assert_eq!(12, buffer[0]);
    assert_eq!(1, calls.load(Ordering::SeqCst));
}

#[test]
fn seek_cancels_and_drains_before_reusing_the_decoder() {
    let (started_sender, started) = mpsc::channel::<()>();
    let started_sender = std::sync::Mutex::new(started_sender);
    let active = Arc::new(AtomicI32::new(0));
    let worker_active = Arc::clone(&active);
    let overlapped = Arc::new(AtomicBool::new(false));
    let worker_overlapped = Arc::clone(&overlapped);
    let mut prefetch = CinemaRawPlaybackPrefetch::new(
        4,
        Arc::new(move |frame, samples, cancellation_token| {
            if worker_active.fetch_add(1, Ordering::SeqCst) + 1 != 1 {
                worker_overlapped.store(true, Ordering::SeqCst);
            }

            let outcome = (|| {
                if frame == 12 {
                    let _ = started_sender.lock().unwrap().send(());
                    wait_for_cancellation(cancellation_token, Duration::from_secs(10));
                    cancellation_token.check()?;
                    return Err(CrxError::Argument("The obsolete decode was not cancelled.".to_string()));
                }

                samples[0] = frame as u16;
                Ok(())
            })();
            worker_active.fetch_sub(1, Ordering::SeqCst);
            outcome
        }),
    );
    let mut buffer = vec![0_u16; 4];
    prefetch.start(12, &CancellationToken::none()).unwrap();
    started.recv_timeout(Duration::from_secs(10)).unwrap();
    prefetch.take_or_decode(9, &mut buffer, &CancellationToken::none()).unwrap();
    assert_eq!(9, buffer[0]);
    assert!(!overlapped.load(Ordering::SeqCst));
}

#[test]
fn cancelling_a_matching_request_drains_the_prefetch_from_the_previous_caller() {
    let (started_sender, started) = mpsc::channel::<()>();
    let started_sender = std::sync::Mutex::new(started_sender);
    let producer = CancellationTokenSource::new();
    let consumer = CancellationTokenSource::new();
    let mut prefetch = CinemaRawPlaybackPrefetch::new(
        4,
        Arc::new(move |frame, samples, cancellation_token| {
            if frame == 12 {
                let _ = started_sender.lock().unwrap().send(());
                wait_for_cancellation(cancellation_token, Duration::from_secs(10));
                cancellation_token.check()?;
                return Err(CrxError::Argument("The matching decode was not cancelled.".to_string()));
            }

            samples[0] = frame as u16;
            Ok(())
        }),
    );
    let mut buffer = vec![0_u16; 4];
    prefetch.start(12, &producer.token()).unwrap();
    started.recv_timeout(Duration::from_secs(10)).unwrap();
    let consumer_token = consumer.token();
    let matching = std::thread::scope(|scope| {
        let matching = scope.spawn(|| prefetch.take_or_decode(12, &mut buffer, &consumer_token));
        consumer.cancel();
        let waited = Instant::now();
        while !matching.is_finished() {
            assert!(waited.elapsed() < Duration::from_secs(5), "the cancelled request did not return");
            std::thread::sleep(Duration::from_millis(1));
        }

        matching.join().unwrap()
    });
    assert!(matching.unwrap_err().is_cancelled());
    assert!(!producer.is_cancellation_requested());
    assert_eq!(None, prefetch.pending_frame());

    prefetch.take_or_decode(9, &mut buffer, &CancellationToken::none()).unwrap();
    assert_eq!(9, buffer[0]);
    producer.cancel();
}

#[test]
fn prefetch_failures_use_the_normal_decode_path() {
    let attempts = Arc::new(AtomicI32::new(0));
    let counted = Arc::clone(&attempts);
    let mut prefetch = CinemaRawPlaybackPrefetch::new(
        4,
        Arc::new(move |frame, samples, _| {
            if counted.fetch_add(1, Ordering::SeqCst) + 1 == 1 {
                return Err(CrxError::Format("A partially read sample.".to_string()));
            }

            samples[0] = frame as u16;
            Ok(())
        }),
    );
    let mut buffer = vec![0_u16; 4];
    prefetch.start(12, &CancellationToken::none()).unwrap();
    prefetch.take_or_decode(12, &mut buffer, &CancellationToken::none()).unwrap();
    assert_eq!(12, buffer[0]);
    assert_eq!(2, attempts.load(Ordering::SeqCst));
}

#[test]
fn changing_format_after_a_device_failure_decodes_the_same_index_again() {
    let (started_sender, started) = mpsc::channel::<()>();
    let started_sender = std::sync::Mutex::new(started_sender);
    let decode_components = Arc::new(AtomicBool::new(true));
    let worker_decode_components = Arc::clone(&decode_components);
    let typical_decodes = Arc::new(AtomicI32::new(0));
    let counted = Arc::clone(&typical_decodes);
    let mut prefetch = CinemaRawPlaybackPrefetch::new(
        4,
        Arc::new(move |frame, samples, cancellation_token| {
            if worker_decode_components.load(Ordering::SeqCst) {
                samples[0] = u16::MAX;
                let _ = started_sender.lock().unwrap().send(());
                if !wait_for_cancellation(cancellation_token, Duration::from_secs(10)) {
                    return Err(CrxError::Argument("The obsolete component prefetch was not cancelled.".to_string()));
                }

                cancellation_token.check()?;
            }

            counted.fetch_add(1, Ordering::SeqCst);
            samples[0] = frame as u16;
            Ok(())
        }),
    );
    let mut buffer = vec![0_u16; 4];
    prefetch.start(12, &CancellationToken::none()).unwrap();
    started.recv_timeout(Duration::from_secs(10)).unwrap();
    prefetch.discard().unwrap();
    decode_components.store(false, Ordering::SeqCst);
    prefetch.take_or_decode(12, &mut buffer, &CancellationToken::none()).unwrap();
    assert_eq!(12, buffer[0]);
    assert_eq!(1, typical_decodes.load(Ordering::SeqCst));
}
