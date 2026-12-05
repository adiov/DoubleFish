//! Port of src/DoubleFish.Core/FFmpeg/RawFramePipeline.cs.
//!
//! Runs two FFmpeg processes with our own per-frame work between them:
//!
//! ```text
//! ffmpeg (decoder) --pipe--> read frame -> transform -> write frame --stdin--> ffmpeg (encoder)
//! ```
//!
//! **Flow and memory.** Three things overlap: while frame k is being transformed, frame k+1 is
//! being read from the decoder and frame k-1 is being written to the encoder. That takes two
//! source buffers and two output buffers, allocated once for the whole job, and nothing else that
//! grows with the clip. The pipes hold little (8 MB towards us, see `raw_video_output_channel`; a
//! few kilobytes towards the encoder), so a process that is ahead simply waits in its write (or
//! read) until the other side catches up: the slowest stage sets the pace and nothing piles up.
//!
//! **No deadlock.** Every pipe has its own reader or writer: both error streams and the encoder's
//! progress stream are drained by threads of their own from the moment the processes start, so a
//! process can never block on a full log pipe while we wait for its pictures.
//!
//! **Stopping.** Reads and writes on these pipes cannot be interrupted, so stopping always means
//! ending the processes, which ends the pipes:
//!
//! - Cancellation kills both process trees; the function fails with [`Error::Cancelled`] after
//!   both are gone.
//! - The encoder ending early (bad options, disk full) breaks its input pipe; the decoder is
//!   killed and the encoder's exit code and log are returned for the caller to report.
//! - The decoder failing ends the frames; the encoder is killed and `FFmpegFailed` carries the
//!   decoder's log.
//! - An error from the transform kills both and is returned.
//!
//! In every case both processes have exited before the function returns, so the output file is
//! no longer held open. Both are also tied to the lifetime of this program
//! (`child_process_lifetime`).
//!
//! **Threads (the C# uses tasks).** The transform runs on the calling thread. One thread reads
//! frames from the decoder and one writes frames to the encoder; each takes one buffer at a time
//! over a channel and hands it back with the outcome, so the calling thread owns every buffer
//! that is not being read into or written from. A "pending read" or "pending write" of the C# is
//! a buffer that is with its thread. Three more threads drain the two logs and the encoder's
//! progress stream; the progress callback is called on the last of them.

use std::io::{Read, Write};
use std::process::ChildStdin;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::time::{Duration, Instant};

use crate::{CancellationToken, CancellationTokenSource, TimeSpan};
use crate::metadata::dpx_metadata_writer;

use super::export_job_runner::EncodingProgress;
use super::ffmpeg_process::{self, FFmpegChild, FFmpegProgressSnapshot, FFmpegRunResult, ProcessTreeKiller};
use super::raw_video_output_channel::{RawVideoOutputChannel, RawVideoStream};
use super::{ffmpeg_errors, throw_if_cancellation_requested, Error, Result};

/// Outcome of [`run`] when both processes ran to their end.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RawFramePipelineResult {
    /// Exit code and log tail of the encoding process.
    pub(crate) encoder: FFmpegRunResult,
    /// Number of frames handed to the encoding process.
    pub(crate) frames_written: i64,
}

pub(crate) struct EncoderCommand {
    pub arguments: Vec<String>,
    pub dpx: Option<DpxOutput>,
}

pub(crate) struct DpxOutput {
    pub directory: std::path::PathBuf,
    pub name: String,
    pub first_picture: i32,
    pub frame_rate: crate::api::Rational,
}

impl EncoderCommand {
    pub fn movie(arguments: Vec<String>) -> Self {
        Self { arguments, dpx: None }
    }

    fn read_output(
        &self,
        output: Option<impl Read>,
        mut progress: Option<EncodingProgress<'_>>,
        token: &CancellationToken,
        stop: impl Fn(),
    ) -> Result<()> {
        let Some(sequence) = &self.dpx else { return read_progress(output, progress) };
        let output = output.ok_or_else(|| Error::invalid_operation("The DPX encoder output pipe is missing."))?;
        let started = Instant::now();
        let mut last_report = Duration::ZERO;
        let mut report = |frame: i64, is_end: bool| {
            let elapsed = started.elapsed();
            if frame == 1 || is_end || elapsed - last_report >= Duration::from_millis(250) {
                last_report = elapsed;
                if let Some(target) = progress.as_mut() {
                    target(&FFmpegProgressSnapshot {
                        frame,
                        fps: frame as f64 / elapsed.as_secs_f64().max(0.001),
                        out_time: TimeSpan::from_seconds(frame as f64 / sequence.frame_rate.to_double()),
                        is_end,
                    });
                }
            }
        };
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            let frames = dpx_metadata_writer::write_stream(output, &sequence.directory, &sequence.name, sequence.first_picture,
                token, |frame| report(frame, false))?;
            report(frames, true);
            Ok(())
        })).unwrap_or_else(|_| Err(Error::invalid_operation("The DPX output callback failed.")));
        // A failed disk write must unblock both the writer on stdin and any pending source read.
        if result.is_err() { stop(); }
        result
    }
}

/// Changes one raw frame into another. Called for one frame at a time, never concurrently; both
/// buffers are exactly one frame long and are reused for later frames, so nothing may be kept
/// from them.
///
/// The first argument is the frame the decoding process delivered; the second receives the frame
/// for the encoding process, and every byte of it must be written.
pub(crate) type RawFrameTransform<'transform> = dyn FnMut(&[u8], &mut [u8]) -> Result<()> + 'transform;

/// Runs the pipeline to its end.
///
/// - `ffmpeg_path`: full path of ffmpeg.
/// - `build_decoder_arguments`: gives the arguments of the process that writes raw frames of
///   `source_frame_bytes` bytes, for the output target it is handed (see
///   [`RawVideoOutputChannel::ffmpeg_target`]). An error of it leaves before anything is started.
/// - `encoder_arguments`: command that reads raw frames of `output_frame_bytes` bytes from stdin.
///   Movie output reports FFmpeg progress on stdout. DPX output streams encoded pictures there.
/// - `source_frame_bytes`: size of one frame from the decoder.
/// - `output_frame_bytes`: size of one frame for the encoder.
/// - `transform_frame`: the work done on each frame.
/// - `encoding_progress`: receives the encoder's progress blocks; may be `None`.
/// - `cancellation_token`: cancelling kills both processes.
///
/// Fails with `FFmpegNotFound` when ffmpeg could not be started, with `FFmpegFailed` when the
/// decoding process failed or delivered half a frame, with [`Error::InvalidOperation`] when the
/// progress callback panicked, and with [`Error::Cancelled`] when the token was cancelled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    ffmpeg_path: &str,
    build_decoder_arguments: impl FnOnce(&str) -> Result<Vec<String>>,
    encoder_arguments: &EncoderCommand,
    source_frame_bytes: i32,
    output_frame_bytes: i32,
    transform_frame: &mut RawFrameTransform<'_>,
    encoding_progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<RawFramePipelineResult> {
    throw_if_less_than_one(source_frame_bytes, "sourceFrameBytes")?;
    throw_if_less_than_one(output_frame_bytes, "outputFrameBytes")?;
    throw_if_cancellation_requested(cancellation_token)?;

    // Dropped last (declared first): after both processes are gone.
    let mut decoded_frames = RawVideoOutputChannel::create()?;
    let decoder_arguments = build_decoder_arguments(decoded_frames.ffmpeg_target())?;
    let mut decoder = ffmpeg_process::start(ffmpeg_path, &decoder_arguments, false)?;
    let mut encoder = match ffmpeg_process::start(ffmpeg_path, &encoder_arguments.arguments, true) {
        Ok(encoder) => encoder,
        Err(error) => {
            ffmpeg_process::kill_process_tree(&decoder);
            wait_for_exit(&mut decoder);
            return Err(error);
        }
    };

    let encoder_input = encoder.take_standard_input();
    let decoder_error = decoder.take_standard_error();
    let encoder_error = encoder.take_standard_error();
    let encoder_output = encoder.take_standard_output();
    let decoder_killer = decoder.killer();
    let encoder_killer = encoder.killer();
    let kill_both = || {
        decoder_killer.kill();
        encoder_killer.kill();
    };

    // The kill runs on a dedicated thread, so that the thread that cancels (often the UI thread)
    // is not held up by it.
    let kill_on_cancel = {
        let (decoder_killer, encoder_killer) = (decoder_killer.clone(), encoder_killer.clone());
        ffmpeg_process::register_cancellation_kill(cancellation_token, move || {
            decoder_killer.kill();
            encoder_killer.kill();
        })
    };

    let result = std::thread::scope(|scope| {
        let _kill_on_panic = KillOnPanic(vec![decoder_killer.clone(), encoder_killer.clone()]);
        let decoder_log_thread = scope.spawn(move || decoder_error.map(ffmpeg_process::read_tail).unwrap_or_default());
        let encoder_log_thread = scope.spawn(move || encoder_error.map(ffmpeg_process::read_tail).unwrap_or_default());
        let progress_thread = scope.spawn(|| encoder_arguments.read_output(encoder_output, encoding_progress, cancellation_token, kill_both));

        // A decoder that exits without opening its output has no frames: an empty stream, and
        // its exit code tells the rest.
        let mut from_decoder: Option<RawVideoStream> = decoded_frames.open(&mut decoder);
        let pumped = pump_frames(
            FrameSource::Read(Box::new(move |frame| Ok(read_frame(from_decoder.as_mut(), frame)))),
            encoder_input.as_ref(),
            source_frame_bytes,
            output_frame_bytes,
            transform_frame,
            &|| decoder_killer.kill(),
            &kill_both,
            cancellation_token,
        );
        let outcome = match pumped {
            Ok(outcome) => outcome,
            Err(error) => {
                if !cancellation_token.is_cancellation_requested() {
                    kill_both();
                }

                wait_for_exit(&mut decoder);
                wait_for_exit(&mut encoder);
                drop(encoder_input);
                let _ = decoder_log_thread.join();
                let _ = encoder_log_thread.join();
                let output_result = join_progress(progress_thread);
                throw_if_cancellation_requested(cancellation_token)?;
                if matches!(error, Error::Cancelled) { output_result?; }
                return Err(error);
            }
        };

        // The decoder has closed its output (or was stopped), so it is about to exit; its exit
        // code says whether the frames are complete.
        let decoder_exit_code = wait_for_exit(&mut decoder);
        let decoder_failed =
            !outcome.encoder_stopped_reading && (decoder_exit_code != 0 || outcome.decoder_ended_inside_a_frame);
        if decoder_failed {
            // No point in letting the encoder finish a truncated file.
            encoder_killer.kill();
        }

        // Closing the input tells the encoder that no more frames follow.
        drop(encoder_input);
        let encoder_exit_code = wait_for_exit(&mut encoder);

        let decoder_log = decoder_log_thread.join().unwrap_or_default();
        let encoder_log = encoder_log_thread.join().unwrap_or_default();

        // After a kill the progress thread still ends normally (end of stream).
        let progress_outcome = join_progress(progress_thread);
        throw_if_cancellation_requested(cancellation_token)?;
        progress_outcome?;

        if outcome.encoder_stopped_reading {
            // Normally the encoder failed and says why. If it claims success although it did
            // not take all frames, the file is incomplete all the same.
            const EXIT_CODE_FOR_INCOMPLETE_OUTPUT: i32 = 1;
            let exit_code = if encoder_exit_code != 0 { encoder_exit_code } else { EXIT_CODE_FOR_INCOMPLETE_OUTPUT };
            return Ok(RawFramePipelineResult {
                encoder: FFmpegRunResult { exit_code, standard_error: encoder_log },
                frames_written: outcome.frames_written,
            });
        }

        if decoder_exit_code != 0 {
            return Err(ffmpeg_errors::create("FFmpeg could not decode the clip", decoder_exit_code, &decoder_log));
        }

        if outcome.decoder_ended_inside_a_frame {
            return Err(ffmpeg_errors::failed(
                "FFmpeg stopped decoding in the middle of a frame; the clip may be damaged.",
                decoder_exit_code,
                decoder_log,
            ));
        }

        Ok(RawFramePipelineResult {
            encoder: FFmpegRunResult { exit_code: encoder_exit_code, standard_error: encoder_log },
            frames_written: outcome.frames_written,
        })
    });

    kill_on_cancel.finish();
    result
}

/// Uses the same frame pump with an indexed decoder outside FFmpeg.
///
/// `read_frame` fills the buffer with the next frame and returns true, or returns false when
/// there is no further frame. It runs on a thread of its own, one call at a time, and may be at
/// work on the next frame while `transform_frame` runs. The token it is handed is cancelled when
/// the caller's token is, and when the pipeline stops for another reason.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_from_source(
    ffmpeg_path: &str,
    encoder_arguments: &EncoderCommand,
    source_frame_bytes: i32,
    output_frame_bytes: i32,
    mut read_frame: impl FnMut(&mut [u8], &CancellationToken) -> Result<bool> + Send,
    transform_frame: &mut RawFrameTransform<'_>,
    encoding_progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<RawFramePipelineResult> {
    run_source_encoder(ffmpeg_path, encoder_arguments, source_frame_bytes, output_frame_bytes, |stop| {
        let token = stop.token();
        FrameSource::Read(Box::new(move |frame| {
            if cancellation_token.is_cancellation_requested() { stop.cancel(); }
            Ok(if read_frame(frame, &token)? { FrameRead::Complete } else { FrameRead::EndOfStream })
        }))
    }, transform_frame, encoding_progress, cancellation_token)
}

/// A producer that develops and projects on the same device writes the final frame directly
/// into one of the writer's two buffers. The previous frame may still be going to FFmpeg.
pub(crate) fn run_generated(
    ffmpeg_path: &str,
    encoder_arguments: &EncoderCommand,
    frame_count: i64,
    output_frame_bytes: i32,
    mut generate: impl FnMut(&mut [u8]) -> Result<()>,
    encoding_progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<RawFramePipelineResult> {
    run_source_encoder(ffmpeg_path, encoder_arguments, 0, output_frame_bytes, |_| FrameSource::Generated(frame_count),
        &mut |_, output| generate(output), encoding_progress, cancellation_token)
}

#[allow(clippy::too_many_arguments)]
fn run_source_encoder<'a>(
    ffmpeg_path: &str,
    encoder_arguments: &EncoderCommand,
    source_frame_bytes: i32,
    output_frame_bytes: i32,
    source: impl FnOnce(CancellationTokenSource) -> FrameSource<'a>,
    transform_frame: &mut RawFrameTransform<'_>,
    encoding_progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<RawFramePipelineResult> {
    throw_if_cancellation_requested(cancellation_token)?;
    // `CancellationTokenSource.CreateLinkedTokenSource`: the watcher below cancels it together
    // with the kill when the caller's token is cancelled.
    let decoder_cancellation = CancellationTokenSource::new();
    let mut encoder = ffmpeg_process::start(ffmpeg_path, &encoder_arguments.arguments, true)?;
    let encoder_input = encoder.take_standard_input();
    let encoder_error = encoder.take_standard_error();
    let encoder_output = encoder.take_standard_output();
    let encoder_killer = encoder.killer();
    let kill_on_cancel = {
        let (encoder_killer, decoder_cancellation) = (encoder_killer.clone(), decoder_cancellation.clone());
        ffmpeg_process::register_cancellation_kill(cancellation_token, move || {
            encoder_killer.kill();
            decoder_cancellation.cancel();
        })
    };

    let stop_pipeline = || {
        encoder_killer.kill();
        decoder_cancellation.cancel();
    };

    let result = std::thread::scope(|scope| {
        let _kill_on_panic = KillOnPanic(vec![encoder_killer.clone()]);
        let encoder_log_thread = scope.spawn(move || encoder_error.map(ffmpeg_process::read_tail).unwrap_or_default());
        let progress_thread = scope.spawn(|| encoder_arguments.read_output(encoder_output, encoding_progress, cancellation_token, stop_pipeline));

        let pumped = pump_frames(
            source(decoder_cancellation.clone()),
            encoder_input.as_ref(),
            source_frame_bytes,
            output_frame_bytes,
            transform_frame,
            &|| decoder_cancellation.cancel(),
            &stop_pipeline,
            cancellation_token,
        );
        let outcome = match pumped {
            Ok(outcome) => outcome,
            Err(error) => {
                if !cancellation_token.is_cancellation_requested() {
                    encoder_killer.kill();
                }

                wait_for_exit(&mut encoder);
                drop(encoder_input);
                let _ = encoder_log_thread.join();
                let output_result = join_progress(progress_thread);
                throw_if_cancellation_requested(cancellation_token)?;
                if matches!(error, Error::Cancelled) { output_result?; }
                return Err(error);
            }
        };

        drop(encoder_input);
        let encoder_exit_code = wait_for_exit(&mut encoder);
        let encoder_log = encoder_log_thread.join().unwrap_or_default();
        let progress_outcome = join_progress(progress_thread);
        throw_if_cancellation_requested(cancellation_token)?;
        progress_outcome?;
        let exit_code = if outcome.encoder_stopped_reading && encoder_exit_code == 0 { 1 } else { encoder_exit_code };
        Ok(RawFramePipelineResult {
            encoder: FFmpegRunResult { exit_code, standard_error: encoder_log },
            frames_written: outcome.frames_written,
        })
    });

    kill_on_cancel.finish();
    result
}

/// How the frame loop ended.
struct PumpOutcome {
    /// Frames completely handed to the encoder.
    frames_written: i64,
    /// The decoder's output ended with part of a frame.
    decoder_ended_inside_a_frame: bool,
    /// Writing to the encoder failed: it closed its input or exited.
    encoder_stopped_reading: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameRead {
    /// A whole frame is in the buffer.
    Complete,
    /// The stream ended exactly between two frames.
    EndOfStream,
    /// The stream ended after part of a frame.
    EndedInsideAFrame,
}

enum FrameSource<'a> {
    Read(Box<dyn FnMut(&mut [u8]) -> Result<FrameRead> + Send + 'a>),
    Generated(i64),
}

/// The frame loop. Buffers alternate between two "slots": frame k uses slot k mod 2, so the read
/// of the next frame and the write of the previous one always work on the other slot.
///
/// The reading and the writing thread live inside this function: both have ended when it returns.
#[allow(clippy::too_many_arguments)]
fn pump_frames(
    source: FrameSource<'_>,
    to_encoder: Option<&ChildStdin>,
    source_frame_bytes: i32,
    output_frame_bytes: i32,
    transform_frame: &mut RawFrameTransform<'_>,
    stop_decoder: &dyn Fn(),
    stop_pipeline: &dyn Fn(),
    cancellation_token: &CancellationToken,
) -> Result<PumpOutcome> {
    const SLOT_COUNT: i64 = 2;

    std::thread::scope(|scope| {
        // A buffer travels to its thread and comes back with the outcome.
        let (read_requests, read_requests_receiver): (Sender<Vec<u8>>, Receiver<Vec<u8>>) = channel();
        let (read_results_sender, read_results) = channel::<(Vec<u8>, Result<FrameRead>)>();
        let (write_requests, write_requests_receiver): (Sender<Vec<u8>>, Receiver<Vec<u8>>) = channel();
        let (write_results_sender, write_results) = channel::<(Vec<u8>, std::io::Result<()>)>();

        let generated = match source {
            FrameSource::Generated(count) => Some(count),
            FrameSource::Read(mut read_frame) => {
                scope.spawn(move || {
                    for mut frame in read_requests_receiver {
                        let read = read_frame(&mut frame);
                        if read_results_sender.send((frame, read)).is_err() { break; }
                    }
                });
                None
            }
        };
        scope.spawn(move || {
            for frame in write_requests_receiver {
                let written = write_frame(to_encoder, &frame);
                if write_results_sender.send((frame, written)).is_err() {
                    break;
                }
            }
        });

        // The source buffer that is neither being read into nor being transformed.
        let mut spare_source_buffer = generated.is_none().then(|| allocate_frame(source_frame_bytes));
        let mut output_buffers = [Some(allocate_frame(output_frame_bytes)), Some(allocate_frame(output_frame_bytes))];

        let mut frames_written: i64 = 0;
        let mut frames_started: i64 = 0;
        let mut pending_write = false;
        let mut pending_read = generated.is_none() && read_requests.send(allocate_frame(source_frame_bytes)).is_ok();

        let mut pump = || -> Result<PumpOutcome> {
            loop {
                let slot = (frames_started % SLOT_COUNT) as usize;
                let (source_frame, read) = if let Some(count) = generated {
                    (Vec::new(), Ok(if frames_started < count { FrameRead::Complete } else { FrameRead::EndOfStream }))
                } else {
                    read_results.recv().map_err(|_| reader_is_gone())?
                };
                pending_read = false;
                let read = read?;
                throw_if_cancellation_requested(cancellation_token)?;
                let mut output = output_buffers[slot].take().expect("the slot's last write has been waited for");
                if read == FrameRead::Complete {
                    if let Some(next_source_frame) = spare_source_buffer.take() {
                        pending_read = read_requests.send(next_source_frame).is_ok();
                    }

                    transform_frame(&source_frame, &mut output)?;
                    throw_if_cancellation_requested(cancellation_token)?;
                }

                if generated.is_none() {
                    spare_source_buffer = Some(source_frame);
                }

                // The previous frame must be completely with the encoder before this one
                // follows it.
                if pending_write {
                    let (written_frame, written) = write_results.recv().map_err(|_| writer_is_gone())?;
                    pending_write = false;
                    output_buffers[(slot + 1) % SLOT_COUNT as usize] = Some(written_frame);
                    if written.is_err() {
                        // The C# rethrows the write's failure when the token is cancelled, and
                        // its caller then reports the cancellation.
                        throw_if_cancellation_requested(cancellation_token)?;

                        // The encoder stopped reading. The decoder could otherwise wait on a full pipe.
                        stop_decoder();
                        if pending_read {
                            let _ = read_results.recv();
                            pending_read = false;
                        }

                        return Ok(PumpOutcome { frames_written, decoder_ended_inside_a_frame: false, encoder_stopped_reading: true });
                    }
                }

                throw_if_cancellation_requested(cancellation_token)?;
                frames_written = frames_started;
                if read != FrameRead::Complete {
                    return Ok(PumpOutcome {
                        frames_written,
                        decoder_ended_inside_a_frame: read == FrameRead::EndedInsideAFrame,
                        encoder_stopped_reading: false,
                    });
                }

                pending_write = write_requests.send(output).is_ok();
                frames_started += 1;
            }
        };

        let pumped = pump();
        if pumped.is_err() {
            // Cancellation already schedules both stops. For a transform failure, release both pipes here.
            if !cancellation_token.is_cancellation_requested() {
                stop_pipeline();
            }
        }

        // Ends both threads once the read and the write they are in have returned; the scope
        // waits for them (the C# observes the pending read and the pending write).
        drop(read_requests);
        drop(write_requests);
        pumped
    })
}

fn reader_is_gone() -> Error {
    Error::invalid_operation("The thread that reads the frames has ended.")
}

fn writer_is_gone() -> Error {
    Error::invalid_operation("The thread that writes the frames has ended.")
}

/// Fills the buffer with one frame. A broken pipe (the decoder was killed) counts as the end of
/// the stream; the caller learns the reason from the process's exit code or the cancellation
/// token.
fn read_frame(from_decoder: Option<&mut RawVideoStream>, frame: &mut [u8]) -> FrameRead {
    let mut filled = 0;
    if let Some(from_decoder) = from_decoder {
        while filled < frame.len() {
            match from_decoder.read(&mut frame[filled..]) {
                Ok(0) => break,
                Ok(read) => filled += read,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                // Treated like an end of stream at this position.
                Err(_) => break,
            }
        }
    }

    if filled == frame.len() {
        return FrameRead::Complete;
    }

    if filled == 0 {
        FrameRead::EndOfStream
    } else {
        FrameRead::EndedInsideAFrame
    }
}

fn write_frame(to_encoder: Option<&ChildStdin>, frame: &[u8]) -> std::io::Result<()> {
    let Some(mut to_encoder) = to_encoder else {
        return Err(std::io::ErrorKind::BrokenPipe.into());
    };
    to_encoder.write_all(frame)?;
    to_encoder.flush()
}

/// Frame buffers are filled completely before they are read. (The C# leaves them uninitialized;
/// here they start as zeros.)
fn allocate_frame(bytes: i32) -> Vec<u8> {
    vec![0_u8; bytes as usize]
}

/// `ArgumentOutOfRangeException.ThrowIfLessThan(value, 1)`.
fn throw_if_less_than_one(value: i32, parameter_name: &'static str) -> Result<()> {
    if value < 1 {
        return Err(Error::argument_out_of_range(
            format!("{parameter_name} ('{value}') must be greater than or equal to '1'."),
            parameter_name,
        ));
    }

    Ok(())
}

/// `await process.WaitForExitAsync(CancellationToken.None)` and `process.ExitCode`. A process
/// that cannot be waited for counts as failed.
fn wait_for_exit(process: &mut FFmpegChild) -> i32 {
    process.wait().unwrap_or(-1)
}

fn read_progress(output: Option<impl Read>, encoding_progress: Option<EncodingProgress<'_>>) -> Result<()> {
    let Some(output) = output else {
        return Ok(());
    };
    match encoding_progress {
        Some(progress) => {
            let mut forward = |snapshot: &FFmpegProgressSnapshot| progress(snapshot);
            ffmpeg_process::read_progress(output, Some(&mut forward))
        }
        None => ffmpeg_process::read_progress(output, None),
    }
}

fn join_progress(progress_thread: std::thread::ScopedJoinHandle<'_, Result<()>>) -> Result<()> {
    progress_thread.join().unwrap_or_else(|_| Err(Error::invalid_operation("The progress callback failed.")))
}

/// Ends the processes when the calling thread panics (in the transform), so that the threads on
/// their pipes end and the panic can travel on.
struct KillOnPanic(Vec<ProcessTreeKiller>);

impl Drop for KillOnPanic {
    fn drop(&mut self) {
        if std::thread::panicking() {
            for killer in &self.0 {
                killer.kill();
            }
        }
    }
}
