//! Port of tests/DoubleFish.Core.Tests/FFmpeg/RawFramePipelineTests.cs.
//!
//! The two-process frame pipeline with real FFmpeg processes and a trivial frame transform:
//! normal flow, each way of failing, and cancellation. The decoder is FFmpeg's built-in test
//! picture, so no clip is needed.

use std::time::{Duration, Instant};

use super::ffmpeg_test_support::{self, skip_because_ffmpeg_is_missing};
use crate::ffmpeg::ffmpeg_process::FFmpegProgressSnapshot;
use crate::ffmpeg::raw_frame_pipeline::{self, RawFramePipelineResult};
use crate::ffmpeg::{Error, Result};
use crate::support::test_support::ScratchFolder;
use crate::{CancellationToken, CancellationTokenSource};

const WIDTH: i32 = 64;
const HEIGHT: i32 = 48;
const FRAME_BYTES: i32 = WIDTH * HEIGHT; // one 8-bit grey plane

fn ffmpeg_path() -> &'static str {
    &ffmpeg_test_support::tools().expect("FFmpeg was not found.").ffmpeg_path
}

/// Gives the arguments that write `frames` grey test frames (25 per second) to the target the pipeline names.
fn decoder_arguments(frames: i32) -> impl FnOnce(&str) -> Result<Vec<String>> {
    move |raw_video_target: &str| {
        Ok([
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", &format!("testsrc2=size={WIDTH}x{HEIGHT}:rate=25"),
            "-frames:v", &frames.to_string(),
            "-f", "rawvideo", "-pix_fmt", "gray", raw_video_target,
        ]
        .map(str::to_string)
        .to_vec())
    }
}

/// Arguments that read grey frames from standard input and write a lossless file.
fn encoder_arguments(output_path: &str, codec: &str) -> raw_frame_pipeline::EncoderCommand {
    raw_frame_pipeline::EncoderCommand::movie([
        "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "gray", "-video_size", &format!("{WIDTH}x{HEIGHT}"), "-framerate", "25", "-i", "pipe:0",
        "-c:v", codec,
        "-progress", "pipe:1", "-nostats",
        "-f", "matroska", output_path,
    ]
    .map(str::to_string)
    .to_vec())
}

fn invert(source: &[u8], output: &mut [u8]) -> Result<()> {
    for (to, from) in output.iter_mut().zip(source) {
        *to = u8::MAX - from;
    }

    Ok(())
}

fn copy(source: &[u8], output: &mut [u8]) -> Result<()> {
    output.copy_from_slice(source);
    Ok(())
}

#[test]
fn failed_dpx_file_write_stops_the_encoder_and_returns_the_disk_error() {
    if skip_because_ffmpeg_is_missing("failed_dpx_file_write") { return; }
    let folder = ScratchFolder::new("dpx_disk_error");
    let command = raw_frame_pipeline::EncoderCommand {
        arguments: ["-v", "error", "-f", "rawvideo", "-pixel_format", "gray", "-video_size", "64x48",
            "-framerate", "25", "-i", "pipe:0", "-c:v", "dpx", "-f", "image2pipe", "pipe:1"]
            .map(str::to_string).to_vec(),
        dpx: Some(raw_frame_pipeline::DpxOutput {
            directory: folder.path_of("missing-directory"),
            name: "test".into(),
            first_picture: 1,
            frame_rate: crate::api::Rational::new(25, 1),
        }),
    };
    let error = raw_frame_pipeline::run_generated(ffmpeg_path(), &command, 1000, FRAME_BYTES,
        |frame| { frame.fill(7); Ok(()) }, None, &CancellationToken::none()).unwrap_err();
    assert!(matches!(error, Error::Io(ref io) if io.kind() == std::io::ErrorKind::NotFound), "{error}");
}

fn decode_to_grey(path: &str) -> Vec<u8> {
    let raw_path = format!("{path}.raw");
    ffmpeg_test_support::run_ffmpeg(&[
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", &raw_path,
    ]);
    std::fs::read(raw_path).unwrap()
}

#[test]
fn every_frame_is_transformed_once_in_order() {
    if skip_because_ffmpeg_is_missing("every_frame_is_transformed_once_in_order") {
        return;
    }

    const FRAMES: i32 = 23; // odd on purpose: both buffer slots end up holding a last frame
    let folder = ScratchFolder::new("raw_frame_pipeline");
    let output_path = folder.path_text_of("inverted.mkv");
    let plain_path = folder.path_text_of("plain.mkv");
    let mut progress: Option<FFmpegProgressSnapshot> = None;
    let mut remember = |value: &FFmpegProgressSnapshot| progress = Some(*value);

    let result: RawFramePipelineResult = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(FRAMES),
        &encoder_arguments(&output_path, "ffv1"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut invert,
        Some(&mut remember),
        &CancellationToken::none(),
    )
    .unwrap();
    let plain = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(FRAMES),
        &encoder_arguments(&plain_path, "ffv1"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut copy,
        None,
        &CancellationToken::none(),
    )
    .unwrap();

    assert_eq!(0, result.encoder.exit_code);
    assert_eq!(i64::from(FRAMES), result.frames_written);
    assert_eq!(i64::from(FRAMES), plain.frames_written);
    let progress = progress.unwrap();
    assert!(progress.is_end);
    assert_eq!(i64::from(FRAMES), progress.frame);

    // The codec is lossless: the inverted file is exactly the inverse of the plain one, frame by frame.
    let inverted = decode_to_grey(&output_path);
    let original = decode_to_grey(&plain_path);
    assert_eq!((FRAMES * FRAME_BYTES) as usize, inverted.len());
    assert_eq!(original.len(), inverted.len());
    for index in 0..inverted.len() {
        if inverted[index] != u8::MAX - original[index] {
            panic!("Byte {index} (frame {}) is not the inverse of the source.", index / FRAME_BYTES as usize);
        }
    }
}

#[test]
fn decoder_that_fails_gives_its_log_and_leaves_no_process_behind() {
    if skip_because_ffmpeg_is_missing("decoder_that_fails_gives_its_log_and_leaves_no_process_behind") {
        return;
    }

    let folder = ScratchFolder::new("raw_frame_pipeline");
    // This decoder exits before it ever opens its output.
    let missing_clip = folder.path_text_of("there is no such clip.mp4");
    let broken_decoder = |raw_video_target: &str| {
        Ok([
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-i", &missing_clip,
            "-f", "rawvideo", "-pix_fmt", "gray", raw_video_target,
        ]
        .map(str::to_string)
        .to_vec())
    };
    let output_path = folder.path_text_of("never.mkv");

    let error = raw_frame_pipeline::run(
        ffmpeg_path(),
        broken_decoder,
        &encoder_arguments(&output_path, "ffv1"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut invert,
        None,
        &CancellationToken::none(),
    )
    .unwrap_err();

    let (message, _, error_output) = error.as_ffmpeg_failed().expect("an FFmpegFailedException");
    assert!(message.contains("could not decode"), "{message}");
    assert!(error_output.contains("no such clip"), "{error_output}");

    // Both processes are gone: nothing holds the output file any more.
    if std::path::Path::new(&output_path).exists() {
        std::fs::remove_file(&output_path).unwrap();
    }
}

#[test]
fn encoder_that_fails_returns_its_exit_code_and_log_and_the_decoder_is_stopped() {
    if skip_because_ffmpeg_is_missing("encoder_that_fails_returns_its_exit_code_and_log_and_the_decoder_is_stopped") {
        return;
    }

    let folder = ScratchFolder::new("raw_frame_pipeline");
    let output_path = folder.path_text_of("refused.mkv");
    let watch = Instant::now();

    // An endless decoder: only stopping it lets the call return.
    let result = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(1_000_000),
        &encoder_arguments(&output_path, "no_such_codec"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut invert,
        None,
        &CancellationToken::none(),
    )
    .unwrap();

    assert_ne!(0, result.encoder.exit_code);
    assert!(result.encoder.standard_error.contains("no_such_codec"), "{}", result.encoder.standard_error);
    assert!(watch.elapsed() < Duration::from_secs(30), "The decoder was not stopped promptly.");
}

#[test]
fn decoder_ending_inside_a_frame_is_an_error() {
    if skip_because_ffmpeg_is_missing("decoder_ending_inside_a_frame_is_an_error") {
        return;
    }

    // The decoder delivers frames of 64 x 48, the pipeline is told to expect larger ones.
    let folder = ScratchFolder::new("raw_frame_pipeline");
    let output_path = folder.path_text_of("partial.mkv");

    let error = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(3),
        &encoder_arguments(&output_path, "ffv1"),
        FRAME_BYTES * 2,
        FRAME_BYTES,
        &mut |source: &[u8], output: &mut [u8]| {
            output.copy_from_slice(&source[..FRAME_BYTES as usize]);
            Ok(())
        },
        None,
        &CancellationToken::none(),
    )
    .unwrap_err();

    let (message, _, _) = error.as_ffmpeg_failed().expect("an FFmpegFailedException");
    assert!(message.contains("middle of a frame"), "{message}");
}

#[test]
fn cancellation_stops_both_processes_and_throws() {
    if skip_because_ffmpeg_is_missing("cancellation_stops_both_processes_and_throws") {
        return;
    }

    let folder = ScratchFolder::new("raw_frame_pipeline");
    let output_path = folder.path_text_of("cancelled.mkv");
    let cancellation = CancellationTokenSource::new();
    let mut frames_seen = 0;

    let mut cancel_after_some_frames = |source: &[u8], output: &mut [u8]| {
        output.copy_from_slice(source);
        frames_seen += 1;
        if frames_seen == 20 {
            cancellation.cancel();
        }

        Ok(())
    };

    let watch = Instant::now();
    let error = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(1_000_000),
        &encoder_arguments(&output_path, "ffv1"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut cancel_after_some_frames,
        None,
        &cancellation.token(),
    )
    .unwrap_err();
    assert!(error.is_cancelled(), "{error}");

    assert_eq!(20, frames_seen);
    assert!(watch.elapsed() < Duration::from_secs(30), "Cancellation did not stop the processes promptly.");

    // The encoder no longer holds its file.
    if std::path::Path::new(&output_path).exists() {
        std::fs::remove_file(&output_path).unwrap();
    }

    assert!(!std::path::Path::new(&output_path).exists());
}

#[test]
fn transform_that_throws_stops_both_processes_and_the_exception_comes_through() {
    if skip_because_ffmpeg_is_missing("transform_that_throws_stops_both_processes_and_the_exception_comes_through") {
        return;
    }

    let error = check_transform_failure(|| Error::not_supported("deliberate test failure"));
    assert!(matches!(&error, Error::NotSupported(message) if message == "deliberate test failure"), "{error:?}");
}

#[test]
fn transform_io_failure_is_rethrown_without_being_treated_as_a_broken_encoder_pipe() {
    if skip_because_ffmpeg_is_missing("transform_io_failure_is_rethrown_without_being_treated_as_a_broken_encoder_pipe") {
        return;
    }

    let error = check_transform_failure(|| Error::Io(std::io::Error::other("deliberate I/O failure")));
    assert!(matches!(&error, Error::Io(inner) if inner.to_string() == "deliberate I/O failure"), "{error:?}");
}

/// Runs the pipeline with a transform that fails on the fifth frame and returns what the pipeline
/// failed with (`Assert.Same(failure, exception)` in the C#: the callers compare it).
fn check_transform_failure(failure: impl Fn() -> Error) -> Error {
    let folder = ScratchFolder::new("raw_frame_pipeline");
    let output_path = folder.path_text_of("thrown.mkv");
    let mut frames_seen = 0;

    let mut throw_on_the_fifth_frame = |source: &[u8], output: &mut [u8]| {
        frames_seen += 1;
        if frames_seen == 5 {
            return Err(failure());
        }

        output.copy_from_slice(source);
        Ok(())
    };

    let error = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(1_000_000),
        &encoder_arguments(&output_path, "ffv1"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut throw_on_the_fifth_frame,
        None,
        &CancellationToken::none(),
    )
    .unwrap_err();

    if std::path::Path::new(&output_path).exists() {
        std::fs::remove_file(&output_path).unwrap();
    }

    error
}

#[test]
fn already_cancelled_token_starts_nothing() {
    if skip_because_ffmpeg_is_missing("already_cancelled_token_starts_nothing") {
        return;
    }

    let folder = ScratchFolder::new("raw_frame_pipeline");
    let cancellation = CancellationTokenSource::new();
    cancellation.cancel();
    let output_path = folder.path_text_of("not started.mkv");

    let error = raw_frame_pipeline::run(
        ffmpeg_path(),
        decoder_arguments(5),
        &encoder_arguments(&output_path, "ffv1"),
        FRAME_BYTES,
        FRAME_BYTES,
        &mut invert,
        None,
        &cancellation.token(),
    )
    .unwrap_err();
    assert!(error.is_cancelled(), "{error}");

    assert!(!std::path::Path::new(&output_path).exists());
}
