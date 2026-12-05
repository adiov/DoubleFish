//! Port of `SinkStallEncodeTests` (SinkStallTests.cs): a cancel while Finish waits for a muxing writer that is
//! behind, and a writer that takes nothing (the stall timeout). These encode with the NVIDIA encoder; without it
//! each test prints why it is skipped and returns.

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::sink_hardening_encode_tests::slow_writer;
use super::sink_test_support::{self as support, processes, skip_because_nvenc_is_missing};
use crate::sink::threading::{elapsed_since, ticks};
use crate::sink::{open, FrameLayout, NvencSink, VideoSink, VideoSinkError, VideoSinkKind, VideoSinkSettings};
use crate::{CancellationToken, CancellationTokenSource};

const WIDTH: i32 = 1280;
const HEIGHT: i32 = 720;

/// A stand-in for the muxing ffmpeg that creates the output file and then reads nothing.
fn deaf(output: &str) -> String {
    support::script("deaf", &format!("type nul > \"{output}\"\r\nping -n 600 127.0.0.1 >nul"))
}

/// A stand-in that takes everything, creates the output file, and after the end of its input neither ends nor does anything.
fn never_ends(output: &str) -> String {
    support::script(
        "neverends",
        &format!(
            "type nul > \"{output}\"\r\npowershell -NoProfile -NonInteractive -Command \"$i=[Console]::OpenStandardInput(); $b=New-Object byte[] 1048576; while($i.Read($b,0,$b.Length) -gt 0){{}}; Start-Sleep -Seconds 600\""
        ),
    )
}

fn mux_process_id(sink: &dyn VideoSink) -> u32 {
    sink.as_any().downcast_ref::<NvencSink>().expect("an NvencSink").mux_process_id()
}

/// Cancels after a while on another thread; the value says when (0 before).
fn cancel_later(cancel: &CancellationTokenSource, milliseconds: u64) -> (Arc<AtomicI64>, std::thread::JoinHandle<()>) {
    let cancelled_at = Arc::new(AtomicI64::new(0));
    let (cancel, at) = (cancel.clone(), Arc::clone(&cancelled_at));
    let canceller = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(milliseconds));
        at.store(ticks(), Ordering::SeqCst);
        cancel.cancel();
    });
    (cancelled_at, canceller)
}

/// Finish waits for a writer that is behind (it takes nothing, or 10 MiB per second with seconds of video still
/// to go) and the token is cancelled from another thread: Finish used to stay until the writer was through, with a
/// writer that does not read for ever. Now: a cancel within a second, the writer ended, no file.
#[test]
fn a_cancel_during_finish_is_honoured_within_a_second_while_the_writer_is_behind() {
    if skip_because_nvenc_is_missing("a_cancel_during_finish_is_honoured_within_a_second_while_the_writer_is_behind") {
        return;
    }

    let _gpu = support::gpu();
    for (kind, writer, sessions) in [
        (VideoSinkKind::NvencCuda, "deaf", 0),
        (VideoSinkKind::NvencSystemMemory, "deaf", 0),
        (VideoSinkKind::NvencCuda, "deaf", 2),
        (VideoSinkKind::NvencCuda, "slow", 0),
        (VideoSinkKind::NvencSystemMemory, "slow", 0),
    ] {
        let row = format!("{kind:?}, {writer}, {sessions}");
        const FRAMES: i64 = 30;
        let output = support::temp_file("finish-cancel.mp4");
        let mux = if writer == "deaf" { deaf(&output) } else { slow_writer() };
        let noise: Vec<Vec<u8>> = (0..3).map(|i| support::noise(WIDTH, HEIGHT, 20 + i)).collect();
        let cancel = CancellationTokenSource::new();

        // 30 lossless noise pictures of about 4 MB: 120 MB wait for the writer when Finish is called (the queue
        // limit is not reached, no Submit is held), at 10 MiB per second twelve seconds of work.
        let settings = VideoSinkSettings {
            lossless: true,
            ffmpeg_path: mux.clone(),
            parallelism: sessions,
            writer_stall_timeout_seconds: None,
            ..support::hardening_settings(&output, kind, WIDTH, HEIGHT, Some(FRAMES))
        };
        let mut sink = open(&settings, &cancel.token()).unwrap_or_else(|error| panic!("{row}: {error}"));
        let mux_process = mux_process_id(sink.as_ref());
        for p in 0..FRAMES {
            let n = sink.frame_at_position(p);
            sink.submit(n, &noise[n as usize % noise.len()], FrameLayout::Planar16).unwrap_or_else(|error| panic!("{row}: {error}"));
        }

        let (cancelled_at, canceller) = cancel_later(&cancel, 400);
        let watch = Instant::now();
        let error = sink.finish().err();
        let finish_milliseconds = watch.elapsed().as_millis();
        let since_cancel = elapsed_since(cancelled_at.load(Ordering::SeqCst)).as_secs_f64() * 1000.0;
        assert_eq!(Some(VideoSinkError::Canceled), error, "{row}");
        assert!(finish_milliseconds >= 350, "{row}: Finish ended after {finish_milliseconds} ms, before the cancel: the writer was not behind");
        assert!(cancelled_at.load(Ordering::SeqCst) != 0 && since_cancel < 1000.0, "{row}: Finish failed {since_cancel:.0} ms after the cancel");

        // The sink stays cancelled, and after Dispose nothing is left: no process, no file.
        assert_eq!(Some(VideoSinkError::Canceled), sink.finish().err(), "{row}");
        canceller.join().expect("the canceller");
        let dispose = Instant::now();
        sink.dispose();
        assert!(dispose.elapsed().as_millis() < 5000, "{row}: Dispose took {} ms", dispose.elapsed().as_millis());
        assert!(support::wait_for(|| processes::gone(mux_process), 3000), "{row}: the muxing process is still there");
        assert!(!std::path::Path::new(&output).exists(), "{row}: the unfinished output file was left behind");
        drop(sink);
        support::delete_all(&[&output, &mux]);
    }
}

/// The same with the real ffmpeg writing a real file: whichever wins, there is either a whole file or none.
#[test]
fn a_cancel_around_the_end_of_finish_leaves_a_whole_file_or_none() {
    if skip_because_nvenc_is_missing("a_cancel_around_the_end_of_finish_leaves_a_whole_file_or_none") {
        return;
    }

    let _gpu = support::gpu();
    const FRAMES: i64 = 30;
    let output = support::temp_file("finish-race.mp4");
    let frame = support::frame(4, FrameLayout::Planar16);
    let (mut whole, mut none) = (0, 0);
    for round in 0..12_u64 {
        let cancel = CancellationTokenSource::new();
        let mut sink = open(&support::settings(&output, VideoSinkKind::NvencCuda, 0, Some(FRAMES)), &cancel.token()).expect("the sink");
        for n in 0..FRAMES {
            sink.submit(n, &frame, FrameLayout::Planar16).expect("a frame");
        }

        let (_, canceller) = cancel_later(&cancel, round * 12);
        let error = sink.finish().err();
        sink.dispose();
        match error {
            None => {
                whole += 1;
                assert_eq!(FRAMES as usize, support::packets(&output).0.len(), "round {round}");
                std::fs::remove_file(&output).expect("the whole file can be removed");
            }
            Some(error) => {
                none += 1;
                assert_eq!(VideoSinkError::Canceled, error, "round {round}");
                assert!(!std::path::Path::new(&output).exists(), "round {round}: Finish was cancelled and a file is left");
            }
        }

        canceller.join().expect("the canceller");
    }

    assert_eq!(12, whole + none);
    println!("a_cancel_around_the_end_of_finish_leaves_a_whole_file_or_none: {whole} whole, {none} none");
    support::delete_all(&[&output]);
}

/// A writer that takes nothing and no cancel: Finish used to wait for ever. Now it fails after the stall timeout.
#[test]
fn finish_fails_after_the_stall_timeout_when_the_writer_takes_nothing() {
    if skip_because_nvenc_is_missing("finish_fails_after_the_stall_timeout_when_the_writer_takes_nothing") {
        return;
    }

    let _gpu = support::gpu();
    for kind in [VideoSinkKind::NvencCuda, VideoSinkKind::NvencSystemMemory] {
        const FRAMES: i64 = 6;
        let output = support::temp_file("finish-stall.mp4");
        let deaf = deaf(&output);
        let frame = support::noise(WIDTH, HEIGHT, 5);
        let settings = VideoSinkSettings {
            lossless: true,
            ffmpeg_path: deaf.clone(),
            writer_stall_timeout_seconds: Some(1.5),
            ..support::hardening_settings(&output, kind, WIDTH, HEIGHT, Some(FRAMES))
        };
        let mut sink = open(&settings, &CancellationToken::none()).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
        let mux_process = mux_process_id(sink.as_ref());
        for n in 0..FRAMES {
            sink.submit(n, &frame, FrameLayout::Planar16).unwrap_or_else(|error| panic!("{kind:?}: {error}"));
        }

        let watch = Instant::now();
        let error = sink.finish().expect_err("the writer takes nothing");
        let seconds = watch.elapsed().as_secs_f64();
        assert!(matches!(error, VideoSinkError::Sink(_)), "{kind:?}: {error:?}");
        assert!(error.message().contains("made no progress for 1.5 s"), "{kind:?}: {error}");
        assert!(error.message().contains("WriterStallTimeoutSeconds"), "{kind:?}: {error}");
        assert!((1.4..=8.0).contains(&seconds), "{kind:?}: {seconds} s");
        assert!(support::wait_for(|| processes::gone(mux_process), 3000), "{kind:?}: the muxing process is still there");

        // The sink has failed for good.
        assert!(matches!(sink.finish(), Err(VideoSinkError::Sink(_))), "{kind:?}");
        sink.dispose();
        assert!(!std::path::Path::new(&output).exists(), "{kind:?}: the unfinished output file was left behind");
        drop(sink);
        support::delete_all(&[&output, &deaf]);
    }
}

/// The same in Submit: held back at the queue limit by a writer that takes nothing, it fails after the stall timeout.
#[test]
fn submit_fails_after_the_stall_timeout_when_the_writer_takes_nothing() {
    if skip_because_nvenc_is_missing("submit_fails_after_the_stall_timeout_when_the_writer_takes_nothing") {
        return;
    }

    let _gpu = support::gpu();
    for sessions in [0, 2] {
        const FRAMES: i64 = 600;
        let output = support::temp_file("submit-stall.mp4");
        let deaf = deaf(&output);
        let frame = support::noise(WIDTH, HEIGHT, 6);
        let settings = VideoSinkSettings {
            lossless: true,
            ffmpeg_path: deaf.clone(),
            max_queued_megabytes: 16,
            parallelism: sessions,
            writer_stall_timeout_seconds: Some(1.5),
            ..support::hardening_settings(&output, VideoSinkKind::NvencCuda, WIDTH, HEIGHT, Some(FRAMES))
        };
        let mut sink = open(&settings, &CancellationToken::none()).unwrap_or_else(|error| panic!("{sessions} sessions: {error}"));
        let mut position = 0_i64;
        let watch = Instant::now();
        let mut failure = None;
        while position < FRAMES {
            let n = sink.frame_at_position(position);
            if let Err(error) = sink.submit(n, &frame, FrameLayout::Planar16) {
                failure = Some(error);
                break;
            }

            position += 1;
        }

        let seconds = watch.elapsed().as_secs_f64();
        let error = failure.expect("the writer takes nothing");
        assert!(matches!(error, VideoSinkError::Sink(_)), "{sessions} sessions: {error:?}");
        assert!(error.message().contains("made no progress for 1.5 s"), "{sessions} sessions: {error}");
        assert!((2..=100).contains(&position), "{sessions} sessions: {position}");
        assert!((1.4..=15.0).contains(&seconds), "{sessions} sessions: {seconds} s");
        let n = sink.frame_at_position(position);
        assert!(matches!(sink.submit(n, &frame, FrameLayout::Planar16), Err(VideoSinkError::Sink(_))), "{sessions} sessions");
        sink.dispose();
        assert!(!std::path::Path::new(&output).exists(), "{sessions} sessions: the unfinished output file was left behind");
        drop(sink);
        support::delete_all(&[&output, &deaf]);
    }
}

/// A writer that is slow but takes its megabytes is not a stalled one: a timeout far below the length of the run does not trip.
#[test]
fn a_slow_writer_does_not_trip_the_stall_timeout() {
    if skip_because_nvenc_is_missing("a_slow_writer_does_not_trip_the_stall_timeout") {
        return;
    }

    let _gpu = support::gpu();
    const FRAMES: i64 = 60;
    let (width, height) = (640, 360);
    let output = support::temp_file("slow-not-stalled.mp4");
    let slow = slow_writer();
    let noise: Vec<Vec<u8>> = (0..4).map(|i| support::noise(width, height, 30 + i)).collect();
    {
        let settings = VideoSinkSettings {
            lossless: true,
            ffmpeg_path: slow.clone(),
            max_queued_megabytes: 8,
            writer_stall_timeout_seconds: Some(3.0),
            ..support::hardening_settings(&output, VideoSinkKind::NvencCuda, width, height, Some(FRAMES))
        };
        let mut sink = open(&settings, &CancellationToken::none()).expect("the sink");
        for n in 0..FRAMES {
            sink.submit(n, &noise[n as usize % noise.len()], FrameLayout::Planar16).expect("a frame");
        }

        let result = sink.finish().expect("a slow writer is not a stalled one");
        assert_eq!(FRAMES, result.frames);
        assert!(result.seconds > 3.5, "the run took {:.1} s: not longer than the timeout, nothing was tested", result.seconds);
    }

    support::delete_all(&[&output, &slow]);
}

/// The writer took every picture and then does not end (its input is closed, it does nothing): Finish waited for
/// ever. Now a cancel ends the wait within a second, and without a cancel the stall timeout does.
#[test]
fn a_writer_that_does_not_end_after_its_input_was_closed_does_not_hold_finish_for_ever() {
    if skip_because_nvenc_is_missing("a_writer_that_does_not_end_after_its_input_was_closed_does_not_hold_finish_for_ever") {
        return;
    }

    let _gpu = support::gpu();
    for cancelled in [true, false] {
        const FRAMES: i64 = 10;
        let output = support::temp_file("never-ends.mp4");
        let mux = never_ends(&output);
        let cancel = CancellationTokenSource::new();
        let settings = VideoSinkSettings {
            ffmpeg_path: mux.clone(),
            writer_stall_timeout_seconds: if cancelled { None } else { Some(4.0) },
            ..support::settings(&output, VideoSinkKind::NvencCuda, 0, Some(FRAMES))
        };
        let mut sink = open(&settings, &cancel.token()).unwrap_or_else(|error| panic!("cancelled {cancelled}: {error}"));
        let mux_process = mux_process_id(sink.as_ref());
        for n in 0..FRAMES {
            sink.submit(n, &support::frame(n, FrameLayout::Planar16), FrameLayout::Planar16).expect("a frame");
        }

        // The stand-in has started and read everything by the time of the cancel.
        let canceller = cancelled.then(|| cancel_later(&cancel, 3000));
        let watch = Instant::now();
        let error = sink.finish().expect_err("the writer does not end");
        let milliseconds = watch.elapsed().as_millis();
        match canceller {
            Some((cancelled_at, canceller)) => {
                let since_cancel = elapsed_since(cancelled_at.load(Ordering::SeqCst)).as_secs_f64() * 1000.0;
                assert_eq!(VideoSinkError::Canceled, error);
                assert!(milliseconds >= 2900 && since_cancel < 1000.0, "Finish failed after {milliseconds} ms, {since_cancel:.0} ms after the cancel");
                canceller.join().expect("the canceller");
            }
            None => {
                assert!(matches!(error, VideoSinkError::Sink(_)), "{error:?}");
                assert!(error.message().contains("did not end"), "{error}");
                assert!((3900..=30000).contains(&milliseconds), "{milliseconds} ms");
            }
        }

        sink.dispose();
        assert!(support::wait_for(|| processes::gone(mux_process), 3000), "cancelled {cancelled}: the muxing process is still there");
        assert!(!std::path::Path::new(&output).exists(), "cancelled {cancelled}: the unfinished output file was left behind");
        drop(sink);
        support::delete_all(&[&output, &mux]);
    }
}
