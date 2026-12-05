//! Port of tests/DoubleFish.Core.Tests/FFmpeg/FFmpegProcessTests.cs.
//!
//! Runs the real ffmpeg through `ffmpeg_process` and `media_probe`. Skipped when FFmpeg is not
//! installed.
//!
//! The C# `CollectingProgress<T>` (an `IProgress<T>` that collects reports on the calling thread)
//! is a closure that pushes into a `Vec` here: the port's progress callback is called on the
//! calling thread.

use std::path::Path;
use std::time::{Duration, Instant};

use super::ffmpeg_test_support::{self, SyntheticClipFixture};
use crate::api::Rational;
use crate::ffmpeg::ffmpeg_process::{self, FFmpegProgressSnapshot};
use crate::ffmpeg::{media_probe, Error};
use crate::support::test_support::assert_equal_precision;
use crate::{CancellationToken, CancellationTokenSource};

fn clips() -> &'static SyntheticClipFixture {
    SyntheticClipFixture::shared()
}

fn ffmpeg_path() -> &'static str {
    &ffmpeg_test_support::tools().expect("FFmpeg was not found.").ffmpeg_path
}

fn ffprobe_path() -> &'static str {
    &ffmpeg_test_support::tools().expect("FFmpeg was not found.").ffprobe_path
}

fn arguments(list: &[&str]) -> Vec<String> {
    list.iter().map(|argument| (*argument).to_string()).collect()
}

fn file_length(path: &str) -> u64 {
    std::fs::metadata(path).expect("the file exists").len()
}

#[test]
fn run_async_reports_progress_and_ends_with_the_end_block() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_async_reports_progress_and_ends_with_the_end_block") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let mut reports: Vec<FFmpegProgressSnapshot> = Vec::new();
    let mut progress = |snapshot: &FFmpegProgressSnapshot| reports.push(*snapshot);

    let result = ffmpeg_process::run(
        ffmpeg_path(),
        &arguments(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", &clips().silent_clip_path,
            "-c:v", "libx264", "-preset", "ultrafast",
            "-progress", "pipe:1", "-nostats",
            &output_path,
        ]),
        Some(&mut progress),
        &CancellationToken::none(),
    )
    .unwrap();

    assert_eq!(0, result.exit_code);
    assert!(!reports.is_empty());

    let last = reports.last().unwrap();
    assert!(last.is_end);
    assert_eq!(75, last.frame); // 3 s at 25 fps
    let last_seconds = last.out_time.total_seconds();
    assert!((2.9..=3.0).contains(&last_seconds), "{last_seconds} is not in the range 2.9 to 3.0");
    assert!(reports[..reports.len() - 1].iter().all(|snapshot| !snapshot.is_end));
    assert!(file_length(&output_path) > 0);
}

#[test]
fn run_async_returns_the_exit_code_and_the_error_text_of_a_failed_run() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_async_returns_the_exit_code_and_the_error_text_of_a_failed_run") {
        return;
    }

    let result = ffmpeg_process::run(
        ffmpeg_path(),
        &arguments(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", &clips().silent_clip_path,
            "-filter_complex", "[0:v]nosuchfilter=1[vout]",
            "-map", "[vout]",
            "-progress", "pipe:1", "-nostats",
            &clips().new_output_path(".mp4"),
        ]),
        None,
        &CancellationToken::none(),
    )
    .unwrap();

    assert_ne!(0, result.exit_code);
    assert!(result.standard_error.contains("nosuchfilter"), "{}", result.standard_error);
    assert!(result.standard_error.encode_utf16().count() <= ffmpeg_process::STANDARD_ERROR_TAIL_MAX_CHARACTERS as usize + 1024);
}

#[test]
fn run_async_cancellation_kills_ffmpeg_and_throws() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_async_cancellation_kills_ffmpeg_and_throws") {
        return;
    }

    // An endless synthetic source: this job never finishes by itself.
    let output_path = clips().new_output_path(".mkv");
    let cancellation = CancellationTokenSource::new();
    let mut reports: Vec<FFmpegProgressSnapshot> = Vec::new();
    let mut progress = |snapshot: &FFmpegProgressSnapshot| {
        reports.push(*snapshot);
        cancellation.cancel();
    };
    let stopwatch = Instant::now();

    let outcome = ffmpeg_process::run(
        ffmpeg_path(),
        &arguments(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "testsrc2=size=640x320:rate=30",
            "-c:v", "libx264", "-preset", "ultrafast",
            "-progress", "pipe:1", "-nostats",
            &output_path,
        ]),
        Some(&mut progress),
        &cancellation.token(),
    );
    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");

    assert!(stopwatch.elapsed() < Duration::from_secs(20), "Cancellation took too long.");
    assert!(!reports.is_empty());

    // FFmpeg keeps its output file open, and keeps it growing, for as long as it runs. A file
    // that no longer grows and can be opened with exclusive access proves that the process is
    // gone, not merely told to stop.
    assert!(Path::new(&output_path).exists());
    let size_after_cancel = file_length(&output_path);
    std::thread::sleep(Duration::from_millis(500));
    assert_eq!(size_after_cancel, file_length(&output_path));
    assert!(
        can_open_exclusively(&output_path, Duration::from_secs(5)),
        "The output file is still held open after cancellation."
    );
}

/// Tries to open a file with exclusive access, repeating for a short while: a virus scanner may
/// hold a freshly written file for a moment (seen on Windows as an occasional sharing violation),
/// whereas a surviving FFmpeg would hold it for good.
///
/// Only Windows refuses a second open (`FileShare.None`); elsewhere .NET takes an advisory lock
/// that FFmpeg does not look at, so there the open simply succeeds.
fn can_open_exclusively(path: &str, patience: Duration) -> bool {
    let stopwatch = Instant::now();
    loop {
        let mut options = std::fs::OpenOptions::new();
        options.read(true).write(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(0);
        }

        match options.open(path) {
            Ok(_) => return true,
            Err(_) if stopwatch.elapsed() < patience => std::thread::sleep(Duration::from_millis(100)),
            Err(_) => return false,
        }
    }
}

#[test]
fn run_async_already_cancelled_token_starts_nothing() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_async_already_cancelled_token_starts_nothing") {
        return;
    }

    let output_path = clips().new_output_path(".mp4");
    let cancellation = CancellationTokenSource::new();
    cancellation.cancel();

    let outcome = ffmpeg_process::run(
        ffmpeg_path(),
        &arguments(&["-hide_banner", "-nostdin", "-y", "-i", &clips().silent_clip_path, &output_path]),
        None,
        &cancellation.token(),
    );
    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");

    assert!(!Path::new(&output_path).exists());
}

#[test]
fn run_async_a_failing_progress_callback_does_not_hang_the_run() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_async_a_failing_progress_callback_does_not_hang_the_run") {
        return;
    }

    // The C# callback throws FormatException("callback bug"); a callback that fails is one that
    // panics here.
    let mut progress = |_: &FFmpegProgressSnapshot| panic!("callback bug");

    let outcome = ffmpeg_process::run(
        ffmpeg_path(),
        &arguments(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", &clips().silent_clip_path,
            "-c:v", "libx264", "-preset", "ultrafast",
            "-progress", "pipe:1", "-nostats",
            &clips().new_output_path(".mp4"),
        ]),
        Some(&mut progress),
        &CancellationToken::none(),
    );

    // The C# goes on with `Assert.IsType<FormatException>(exception.InnerException)`; the port
    // does not keep what the callback failed with.
    match outcome {
        Err(Error::InvalidOperation(message)) => assert_eq!("The progress callback failed.", message),
        other => panic!("expected InvalidOperation, got {other:?}"),
    }
}

#[test]
fn run_and_capture_output_async_returns_standard_output_as_bytes() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_and_capture_output_async_returns_standard_output_as_bytes") {
        return;
    }

    let result = ffmpeg_process::run_and_capture_output(
        ffprobe_path(),
        &arguments(&["-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", &clips().silent_clip_path]),
        &CancellationToken::none(),
    )
    .unwrap();

    assert_eq!(0, result.exit_code);
    assert_eq!("640,320", String::from_utf8(result.standard_output).unwrap().trim());
    assert_eq!("", result.standard_error);
}

#[test]
fn run_and_capture_output_async_cancellation_kills_ffmpeg_and_throws() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("run_and_capture_output_async_cancellation_kills_ffmpeg_and_throws") {
        return;
    }

    // `new CancellationTokenSource(TimeSpan.FromMilliseconds(500))`.
    let cancellation = CancellationTokenSource::new();
    let cancel_later = cancellation.clone();
    let timer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(500));
        cancel_later.cancel();
    });
    let stopwatch = Instant::now();

    // Endless raw video to standard output.
    let outcome = ffmpeg_process::run_and_capture_output(
        ffmpeg_path(),
        &arguments(&[
            "-hide_banner", "-loglevel", "error", "-nostdin",
            "-re", "-f", "lavfi", "-i", "testsrc2=size=64x32:rate=10",
            "-f", "rawvideo", "-pix_fmt", "gray", "pipe:1",
        ]),
        &cancellation.token(),
    );
    assert!(matches!(outcome, Err(Error::Cancelled)), "{:?}", outcome.map(|result| result.exit_code));

    assert!(stopwatch.elapsed() < Duration::from_secs(20), "Cancellation took too long.");
    timer.join().unwrap();
}

#[test]
fn run_async_missing_executable_is_reported_as_ffmpeg_not_found() {
    let missing_path = Path::new(&clips().folder).join("no such ffmpeg.exe").to_string_lossy().into_owned();

    let outcome = ffmpeg_process::run(&missing_path, &arguments(&["-version"]), None, &CancellationToken::none());

    assert!(matches!(outcome, Err(Error::Api(crate::api::Error::FFmpegNotFound { .. }))), "{outcome:?}");
}

// ------------------------------------------------------------ MediaProbe

#[test]
fn probe_reads_the_ten_bit_clip() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("probe_reads_the_ten_bit_clip") {
        return;
    }

    let info = media_probe::probe(&clips().ten_bit_clip_with_audio_path, &CancellationToken::none()).unwrap();

    assert_eq!(clips().ten_bit_clip_with_audio_path, info.path);
    assert_eq!(640, info.width);
    assert_eq!(320, info.height);
    assert_eq!(Rational::new(30000, 1001), info.frame_rate);
    assert_equal_precision(29.97, info.frame_rate_fps(), 2);
    let seconds = info.duration.total_seconds();
    assert!((2.9..=3.1).contains(&seconds), "{seconds} is not in the range 2.9 to 3.1");
    assert!((89..=90).contains(&info.estimated_frame_count()), "{}", info.estimated_frame_count());
    assert_eq!("h264", info.video_codec);
    assert_eq!("yuv422p10le", info.pixel_format);
    assert_eq!(10, info.bit_depth);
    assert_eq!(Some("bt709"), info.color_primaries.as_deref());
    assert_eq!(Some("bt709"), info.color_transfer.as_deref());
    assert_eq!(Some("bt709"), info.color_matrix.as_deref());
    assert_eq!(Some("pc"), info.color_range.as_deref());
    assert!(info.has_audio);
    assert_eq!(Some("aac"), info.audio_codec.as_deref());
}

#[test]
fn probe_reads_the_silent_untagged_clip() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("probe_reads_the_silent_untagged_clip") {
        return;
    }

    let info = media_probe::probe(&clips().silent_clip_path, &CancellationToken::none()).unwrap();

    assert_eq!(Rational::new(25, 1), info.frame_rate);
    assert_equal_precision(3.0, info.duration.total_seconds(), 2);
    assert_eq!(75, info.estimated_frame_count());
    assert_eq!("yuv420p", info.pixel_format);
    assert_eq!(8, info.bit_depth);
    assert_eq!(None, info.color_primaries);
    assert_eq!(None, info.color_transfer);
    assert!(!info.has_audio);
    assert_eq!(None, info.audio_codec);
}

#[test]
fn probe_missing_file_throws_file_not_found() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("probe_missing_file_throws_file_not_found") {
        return;
    }

    let missing_path = Path::new(&clips().folder).join("does not exist.mp4").to_string_lossy().into_owned();

    let outcome = media_probe::probe(&missing_path, &CancellationToken::none());

    match outcome {
        Err(Error::FileNotFound { message, .. }) => assert!(message.contains(&missing_path), "{message}"),
        other => panic!("expected FileNotFound, got {other:?}"),
    }
}

#[test]
fn probe_file_that_is_not_media_throws_ffmpeg_failed_with_a_readable_message() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("probe_file_that_is_not_media_throws_ffmpeg_failed_with_a_readable_message") {
        return;
    }

    let error = media_probe::probe(&clips().not_media_path, &CancellationToken::none()).unwrap_err();
    let Some((message, exit_code, error_output)) = error.as_ffmpeg_failed() else {
        panic!("expected FFmpegFailed, got {error:?}");
    };

    assert!(message.contains("could not be read as a media file"), "{message}");
    assert!(message.contains(&clips().not_media_path), "{message}");
    assert_ne!(0, exit_code);
    assert!(!error_output.is_empty());
}

#[test]
fn probe_audio_only_file_throws_invalid_data() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("probe_audio_only_file_throws_invalid_data") {
        return;
    }

    let outcome = media_probe::probe(&clips().audio_only_path, &CancellationToken::none());

    match outcome {
        Err(Error::InvalidData(message)) => assert!(message.contains("only audio"), "{message}"),
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[test]
fn probe_cancelled_token_throws() {
    if ffmpeg_test_support::skip_because_ffmpeg_is_missing("probe_cancelled_token_throws") {
        return;
    }

    let cancellation = CancellationTokenSource::new();
    cancellation.cancel();

    let outcome = media_probe::probe(&clips().silent_clip_path, &cancellation.token());

    assert!(matches!(outcome, Err(Error::Cancelled)), "{outcome:?}");
}
