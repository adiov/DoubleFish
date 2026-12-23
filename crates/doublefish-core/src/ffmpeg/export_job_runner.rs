//! Port of src/DoubleFish.Core/FFmpeg/ExportJobRunner.cs.
//!
//! Runs the FFmpeg part of an export once everything has been decided: the clip is probed, the
//! request is validated and the geometry filter graph is built. `exporter` does those steps and
//! then calls this module; keeping them apart lets the process handling be tested with any graph.
//!
//! **Safe output.** FFmpeg writes to a temporary file next to the final one (see
//! [`create_temporary_output_path`]). Only a complete file, metadata included, is renamed to the
//! requested name. If the export is cancelled or fails the temporary file is deleted, so a file
//! with the requested name always is a finished export, and an existing file that was to be
//! overwritten survives a failed attempt.
//!
//! **One exception to "deleted on failure".** Once FFmpeg has finished, the temporary file is a
//! complete video that may have taken hours to encode. If only the last step fails because
//! another program holds a file (see `file_access_retry`; the step is retried for some seconds
//! first), the temporary file is kept and `ExportNotFinalized` names it.
//!
//! **Checked before FFmpeg starts,** so that the user does not wait for an encode that cannot be
//! saved: the output is not the source, and an existing output file that is to be overwritten is
//! not read-only or open in another program.
//!
//! The C# is asynchronous; here every function blocks. The metadata step, which the C# moves to
//! a thread-pool thread, runs on the calling thread.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::api::{
    self, AudioMode, ExportProgress, ExportRequest, ExportResult, FFmpegToolPaths, MediaInfo, SettingsProblem, VideoCodec,
    VideoOutputLayout,
};
use crate::metadata::{dpx_metadata_writer, dpx_wave_audio, frame_timecode_writer, movie_audio_presentation};
use crate::support::{dotnet_path, dotnet_text};
use crate::{CancellationToken, TimeSpan};

use super::export_progress_calculator::ExportProgressCalculator;
use super::exporter::ExportProgressCallback;
use super::ffmpeg_process::{self, FFmpegProgressSnapshot, FFmpegRunResult};
use super::precise_decode_command::throw_if_null_or_white_space;
use super::precise_frame_window::PreciseFrameWindow;
use super::{
    dpx_export_command, export_command_builder, export_start_timecode, ffmpeg_errors, file_access_retry, r5c_mp4_audio,
    throw_if_cancellation_requested, video_layout_filter, Error, Result,
};

/// What an encode step is handed to report the progress blocks of the FFmpeg process that
/// encodes (`IProgress<FFmpegProgressSnapshot>` in the C#). It is `Send`, so a step that reads
/// FFmpeg's output on a thread of its own may call it there; calls must come one at a time.
pub(crate) type EncodingProgress<'callback> = &'callback mut (dyn FnMut(&FFmpegProgressSnapshot) + Send + 'callback);

/// Marks the encoded (still temporary) file as VR180 (`Action<string>` in the C#). It is called
/// with the path of the file and may be called again after a failure that a lock caused.
pub(crate) type InjectVr180Metadata<'callback> = &'callback mut (dyn FnMut(&str) -> Result<()> + 'callback);

/// Encodes the clip, marks it as VR180 when requested, and moves the result into place.
///
/// - `tools`: located FFmpeg tools.
/// - `source`: the probed source clip.
/// - `request`: the validated job.
/// - `geometry_filter_graph`: graph from `projection::filter_graph_builder::build` for the
///   export purpose.
/// - `inject_vr180_metadata`: called with the path of the encoded (still temporary) file when
///   `EncoderOptions::inject_vr180_metadata` is set. In the engine this is
///   `metadata::vr180_metadata_injector::inject_with_layout`.
/// - `progress`: receives progress reports; may be `None`.
/// - `cancellation_token`: cancels the export and stops FFmpeg.
/// - `finish_retry_delays`: how long to wait between attempts when the finished file is locked
///   by another program; `None` for [`file_access_retry::PATIENT_DELAYS`]. Tests pass shorter
///   waits.
///
/// Fails with `InvalidSettings` when the output is the source clip or an existing output file
/// cannot be replaced, with `FFmpegFailed` when FFmpeg reported an error or wrote no video frame
/// (an empty trim range), with `ExportNotFinalized` when the encode is complete and kept but
/// could not be tagged or renamed because a file was locked, and with [`Error::Cancelled`] when
/// the token was cancelled.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    request: &ExportRequest,
    geometry_filter_graph: &str,
    inject_vr180_metadata: InjectVr180Metadata<'_>,
    progress: Option<ExportProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
    finish_retry_delays: Option<&[Duration]>,
) -> Result<ExportResult> {
    throw_if_null_or_white_space(geometry_filter_graph, "geometryFilterGraph")?;

    // Fast projection: one FFmpeg process decodes, remaps (the filter
    // graph) and encodes.
    let encode_with_one_process =
        |temporary_path: &str, encoding_progress: EncodingProgress<'_>, step_cancellation_token: &CancellationToken| {
            let arguments = export_command_builder::build(
                source,
                &request.settings,
                &request.encoder,
                &video_layout_filter::append(
                    geometry_filter_graph,
                    request.layout,
                    crate::api::ProjectionMode::Fast,
                    request.uses_half_height_stereo_360(Some(source)),
                    false,
                ),
                temporary_path,
            )?;
            ffmpeg_process::run(&tools.ffmpeg_path, &arguments, Some(encoding_progress), step_cancellation_token)
        };

    run_with_encode_step(
        source,
        request,
        encode_with_one_process,
        inject_vr180_metadata,
        progress,
        cancellation_token,
        finish_retry_delays,
        None,
    )
}

/// The same job with the encoding step supplied by the caller (the C# overload of `RunAsync`
/// that takes an `ExportEncodeStep`): everything around it (the checks before, the temporary
/// file, the "no frames" check, the VR180 marking, the rename, the clean-up) is identical for
/// every way of producing the pictures. Precise projection passes a step that runs two FFmpeg
/// processes with our own remap between them.
///
/// `encode` is the part of an export that produces the encoded video file. It is called once with
///
/// - the file to write (the job's temporary name; its extension chooses the container),
/// - the callback that must be fed with the progress blocks of the FFmpeg process that encodes
///   (the job's frame count comes from them),
/// - the token that cancels the step; every process it started must be gone before it returns
///   [`Error::Cancelled`],
///
/// and returns exit code and log tail of the encoding FFmpeg process. A non-zero exit code makes
/// the job fail with that log.
///
/// `exact_frame_count`: frame count when the decoder can name it before encoding. The other
/// arguments are those of [`run`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_with_encode_step(
    source: &MediaInfo,
    request: &ExportRequest,
    encode: impl FnOnce(&str, EncodingProgress<'_>, &CancellationToken) -> Result<FFmpegRunResult>,
    inject_vr180_metadata: InjectVr180Metadata<'_>,
    mut progress: Option<ExportProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
    finish_retry_delays: Option<&[Duration]>,
    exact_frame_count: Option<i64>,
) -> Result<ExportResult> {
    let output_path = get_full_path(&request.output_path)?;
    let image_sequence = request.encoder.codec == VideoCodec::DpxSequence;
    throw_if_output_is_the_input(&source.path, &output_path)?;
    if image_sequence {
        if dotnet_path::directory_exists(&output_path) || dotnet_path::file_exists(&output_path) {
            return Err(create_output_path_error("Choose a new directory name for the DPX sequence."));
        }
    } else if request.overwrite_existing_output {
        throw_if_existing_output_cannot_be_replaced(&output_path)?;
    } else if dotnet_path::file_exists(&output_path) {
        // Request validation reports this too; repeated here so that no
        // caller of this module encodes a clip that cannot be saved.
        return Err(create_output_path_error("The output file already exists. Confirm overwriting or choose another name."));
    }

    let retry_delays = finish_retry_delays.unwrap_or(file_access_retry::PATIENT_DELAYS);

    let temporary_path =
        if image_sequence { format!("{output_path}.partial-{}", new_guid_text()) } else { create_temporary_output_path(&output_path) };
    let _unfinished = UnfinishedOutput::new(&temporary_path);
    let stopwatch = Instant::now();
    let mut calculator = ExportProgressCalculator::new(
        ExportProgressCalculator::get_expected_duration(source, request.settings.trim),
        source.frame_rate_fps(),
        exact_frame_count,
    );

    let outcome = encode_and_finish(
        source,
        request,
        encode,
        inject_vr180_metadata,
        &mut progress,
        cancellation_token,
        retry_delays,
        &output_path,
        image_sequence,
        &temporary_path,
        &stopwatch,
        &mut calculator,
    );

    if let Err(error) = &outcome {
        if !matches!(error, Error::Api(api::Error::ExportNotFinalized { .. })) {
            if image_sequence {
                delete_partial_sequence(&temporary_path);
            } else {
                delete_if_present(&temporary_path);
            }
        }
    }

    outcome
}

/// The body of the C# `try` block of `RunAsync`: whatever it fails with (except
/// `ExportNotFinalized`) makes the caller delete the temporary output.
#[allow(clippy::too_many_arguments)]
fn encode_and_finish(
    source: &MediaInfo,
    request: &ExportRequest,
    encode: impl FnOnce(&str, EncodingProgress<'_>, &CancellationToken) -> Result<FFmpegRunResult>,
    inject_vr180_metadata: InjectVr180Metadata<'_>,
    progress: &mut Option<ExportProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
    retry_delays: &[Duration],
    output_path: &str,
    image_sequence: bool,
    temporary_path: &str,
    stopwatch: &Instant,
    calculator: &mut ExportProgressCalculator,
) -> Result<ExportResult> {
    if image_sequence {
        std::fs::create_dir_all(temporary_path)?;
    }

    let result = {
        // `EncodingProgressForwarder` in the C#: receives FFmpeg's progress blocks and passes
        // them on as `ExportProgress`. Calls arrive one at a time, in order, from the thread
        // that reads FFmpeg's output.
        let mut encoding_progress = |value: &FFmpegProgressSnapshot| {
            // The calculator is always fed, so that the frame count is right
            // even when nobody listens.
            let report = calculator.on_encoding_progress(value, elapsed(stopwatch));
            if let Some(target) = progress.as_mut() {
                target(&report);
            }
        };
        encode(temporary_path, &mut encoding_progress, cancellation_token)?
    };

    if result.exit_code != 0 {
        return Err(ffmpeg_errors::create("FFmpeg could not convert the clip", result.exit_code, &result.standard_error));
    }

    // FFmpeg reports success for a trim range without video frames
    // too, and then still writes a valid file holding only the audio
    // track. The frame count from its progress output tells the two
    // cases apart.
    let output_length = if image_sequence {
        sum_of_file_lengths(temporary_path)?
    } else if dotnet_path::file_exists(temporary_path) {
        file_length(temporary_path)?
    } else {
        0
    };
    let wrote_no_video =
        calculator.frames_done() == 0 || output_length == 0 || (image_sequence && !contains_a_dpx_file(temporary_path)?);
    if wrote_no_video {
        return Err(create_no_video_frames_error(result.exit_code, &result.standard_error));
    }

    let layout_metadata_written =
        !image_sequence && request.layout != VideoOutputLayout::MonoTheater && request.encoder.inject_vr180_metadata;
    let spherical_metadata_written = layout_metadata_written && !request.layout.is_theater();
    let write_frame_timecode =
        !image_sequence && source.start_timecode.is_some_and(|timecode| timecode.can_count_at(source.frame_rate));
    let exact_camera_audio = !image_sequence
        && r5c_mp4_audio::get_precise_movie_time_scale(source, &request.settings, &request.encoder, output_path).is_some();
    let limit_audio_tail = !image_sequence
        && source.has_audio
        && request.encoder.audio != AudioMode::None
        && (request.settings.trim.out.is_some() || exact_camera_audio);
    let lens_model = request.settings.lens_model.as_ref();
    let r5c_dual_fisheye = source.is_r5c_dual_fisheye(lens_model);
    if image_sequence {
        let dpx_window = PreciseFrameWindow::create(
            source.frame_rate,
            &request.settings.trim,
            source.video_time_base,
            source.video_start_time,
        )?;
        let first_dpx_timecode = if dpx_metadata_writer::supports_rate(source.frame_rate) {
            export_start_timecode::for_precise_export(source, &dpx_window)
        } else {
            None
        };
        report(progress, &calculator.on_writing_metadata(elapsed(stopwatch)))?;
        let written_pictures = dpx_metadata_writer::write_sequence(
            Path::new(temporary_path),
            first_dpx_timecode,
            source.frame_rate,
            cancellation_token,
            r5c_dual_fisheye,
            r5c_dual_fisheye.then_some(source.path.as_str()),
            dpx_export_command::first_picture_number(source, &request.settings, &request.encoder, &dpx_window),
        )?;
        if source.has_audio && request.encoder.audio == AudioMode::Copy {
            let first_frame =
                dpx_wave_audio::uses_exact_sample_window(source, lens_model).then_some(dpx_window.first_frame_index);
            dpx_wave_audio::limit_sequence_duration(
                Path::new(temporary_path),
                source.frame_rate,
                written_pictures,
                cancellation_token,
                first_frame,
            )?;
        }
    }

    if layout_metadata_written || write_frame_timecode || limit_audio_tail {
        throw_if_cancellation_requested(cancellation_token)?;
        report(progress, &calculator.on_writing_metadata(elapsed(stopwatch)))?;
        let frames_done = calculator.frames_done();
        inject_metadata_or_keep_encode(
            &mut |path: &str| -> Result<()> {
                if limit_audio_tail {
                    let extension = dotnet_path::get_extension(path);
                    let is_mov = dotnet_text::equals_ordinal_ignore_case(extension, ".mov");
                    let is_mp4 = dotnet_text::equals_ordinal_ignore_case(extension, ".mp4");
                    let interleaved_camera_pcm = source.is_r5c_dual_fisheye_mp4(lens_model)
                        && source.audio_codec.as_deref() == Some("pcm_s16le")
                        && source.audio_stream_count == 1
                        && source.audio_channel_count == 4;
                    let trim_pcm_samples = request.encoder.audio == AudioMode::Copy
                        && r5c_dual_fisheye
                        && ((is_mov && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c))
                            || ((is_mov || is_mp4) && (interleaved_camera_pcm || exact_camera_audio)));
                    let mut camera_sample_count: Option<u128> = None;
                    if exact_camera_audio {
                        let first_frame = PreciseFrameWindow::create(
                            source.frame_rate,
                            &request.settings.trim,
                            source.video_time_base,
                            source.video_start_time,
                        )?
                        .first_frame_index;
                        // Unchecked `long` and `UInt128` arithmetic in the C#.
                        camera_sample_count = Some(
                            r5c_mp4_audio::sample_at_frame(
                                source.frame_rate,
                                first_frame.wrapping_add(frames_done),
                                r5c_mp4_audio::SAMPLE_RATE,
                            )
                            .wrapping_sub(r5c_mp4_audio::sample_at_frame(
                                source.frame_rate,
                                first_frame,
                                r5c_mp4_audio::SAMPLE_RATE,
                            )),
                        );
                    }

                    movie_audio_presentation::limit_to_picture_end(
                        Path::new(path),
                        cancellation_token,
                        trim_pcm_samples,
                        camera_sample_count,
                    )?;
                }

                if write_frame_timecode {
                    frame_timecode_writer::expand(Path::new(path), cancellation_token)?;
                }

                if layout_metadata_written {
                    inject_vr180_metadata(path)?;
                }

                Ok(())
            },
            temporary_path,
            retry_delays,
        )?;
    }

    throw_if_cancellation_requested(cancellation_token)?;
    if image_sequence {
        move_sequence_into_place(temporary_path, output_path, retry_delays)?;
    } else {
        move_into_place_or_keep_encode(
            temporary_path,
            output_path,
            request.overwrite_existing_output,
            spherical_metadata_written,
            retry_delays,
        )?;
    }

    // `stopwatch.Stop()`: the time of the last report is the time of the result.
    let total_elapsed = elapsed(stopwatch);
    report(progress, &calculator.on_done(total_elapsed))?;

    Ok(ExportResult {
        output_path: output_path.to_string(),
        frames_written: calculator.frames_done(),
        elapsed: total_elapsed,
        file_size_bytes: if image_sequence { sum_of_file_lengths(output_path)? } else { file_length(output_path)? },
        vr180_metadata_written: spherical_metadata_written,
        // Not in the C#: the precise export of a Cinema RAW Light clip fills these in when its sink encoded.
        ..ExportResult::default()
    })
}

fn move_sequence_into_place(temporary_path: &str, output_path: &str, retry_delays: &[Duration]) -> Result<()> {
    file_access_retry::run(|| Ok(rename_new(temporary_path, output_path)?), retry_delays).map_err(|error| match error {
        // `IOException or UnauthorizedAccessException` in the C#.
        Error::Io(_) => export_not_finalized(
            format!("The DPX sequence was kept as '{temporary_path}' because it could not be moved to '{output_path}'."),
            temporary_path,
            false,
            Some(error),
        ),
        other => other,
    })
}

fn delete_partial_sequence(path: &str) {
    let delete = || -> std::io::Result<()> {
        if !dotnet_path::directory_exists(path) {
            return Ok(());
        }

        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            if is_file(&entry) {
                delete_if_present(&entry.path().to_string_lossy());
            }
        }

        std::fs::remove_dir(path)
    };

    // Preserve the export error if another application holds a partial file open.
    let _ = delete();
}

/// Finds out, before any encoding, whether the existing file at the output path can be replaced
/// at the end. Typical failures: the file is still open in a video player, or it is read-only.
/// Opening it for writing while allowing no other program to have it open is the same demand the
/// final rename makes. The file is not changed.
fn throw_if_existing_output_cannot_be_replaced(output_path: &str) -> Result<()> {
    if !dotnet_path::file_exists(output_path) {
        return Ok(());
    }

    // `File.GetAttributes(outputPath).HasFlag(FileAttributes.ReadOnly)`. (Off Windows .NET
    // reports the flag for a file this user may not write; here it is a file nobody may write.)
    if std::fs::metadata(output_path)?.permissions().readonly() {
        return Err(create_output_path_error(format!(
            "The existing output file is read-only and cannot be replaced: {output_path}"
        )));
    }

    // A scanner that happens to look at the file is given a moment.
    match file_access_retry::run(|| open_for_writing_alone(output_path), file_access_retry::BRIEF_DELAYS) {
        Ok(()) => Ok(()),
        Err(error) if file_access_retry::is_sharing_problem(&error) => Err(create_output_path_error(format!(
            "The existing output file is open in another program (a video player, for example) or may not be written, so it cannot be replaced: {output_path}. Close it there or choose another name."
        ))),
        Err(error) => Err(error),
    }
}

/// `new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.None).Dispose()`.
#[cfg(windows)]
fn open_for_writing_alone(path: &str) -> Result<()> {
    use std::os::windows::fs::OpenOptionsExt;

    std::fs::OpenOptions::new().write(true).share_mode(0).open(path)?;
    Ok(())
}

/// `new FileStream(path, FileMode.Open, FileAccess.Write, FileShare.None).Dispose()`. Off Windows
/// .NET asks for the exclusive advisory lock of the file without waiting; so does this.
#[cfg(not(windows))]
fn open_for_writing_alone(path: &str) -> Result<()> {
    let file = std::fs::OpenOptions::new().write(true).open(path)?;
    file.try_lock().map_err(std::io::Error::from)?;
    Ok(())
}

/// Writes the metadata of the encoded file (the VR180 marking, the timecode samples, the end of
/// the sound). A locked file is retried; if it stays locked the encode is kept, see
/// `ExportNotFinalized`. The writers leave the file as it was when they fail, so repeating them
/// is safe.
fn inject_metadata_or_keep_encode(
    write_metadata: &mut dyn FnMut(&str) -> Result<()>,
    temporary_path: &str,
    retry_delays: &[Duration],
) -> Result<()> {
    match file_access_retry::run(|| write_metadata(temporary_path), retry_delays) {
        Err(error) if file_access_retry::is_sharing_problem(&error) => Err(export_not_finalized(
            format!(
                "The clip was converted, but its metadata could not be written because another program is using the new file. The video was kept as: {temporary_path}"
            ),
            temporary_path,
            false,
            Some(error),
        )),
        other => other,
    }
}

/// Gives the finished file its requested name. A locked file is retried; if the rename stays
/// impossible the encode is kept under its temporary name, see `ExportNotFinalized`.
fn move_into_place_or_keep_encode(
    temporary_path: &str,
    output_path: &str,
    overwrite_existing_output: bool,
    metadata_written: bool,
    retry_delays: &[Duration],
) -> Result<()> {
    // The name was free when the export started (validation checked it).
    // If a file has appeared there since, waiting will not remove it.
    if !overwrite_existing_output && dotnet_path::file_exists(output_path) {
        return Err(export_not_finalized(
            format!(
                "The clip was converted, but a file named '{output_path}' appeared in the meantime and was not overwritten. The new video was kept as: {temporary_path}"
            ),
            temporary_path,
            metadata_written,
            None,
        ));
    }

    match file_access_retry::run(|| move_file(temporary_path, output_path, overwrite_existing_output), retry_delays) {
        Err(error) if file_access_retry::is_sharing_problem(&error) => Err(export_not_finalized(
            format!(
                "The clip was converted, but the result could not be saved as '{output_path}' because that file or the new one is in use by another program. The new video was kept as: {temporary_path}"
            ),
            temporary_path,
            metadata_written,
            Some(error),
        )),
        other => other,
    }
}

/// The failure reported when a job ends without a single video frame (an empty trim range).
pub(crate) fn create_no_video_frames_error(exit_code: i32, error_output: &str) -> Error {
    ffmpeg_errors::failed(
        "FFmpeg finished without writing any video frame. The trim range contains no frames: move the trim start earlier.",
        exit_code,
        error_output,
    )
}

fn create_output_path_error(message: impl Into<String>) -> Error {
    Error::Api(api::Error::invalid_settings(vec![SettingsProblem::error("OutputPath", message)]))
}

/// `new ExportNotFinalizedException(message, keptFilePath, vr180MetadataWritten, innerException)`.
fn export_not_finalized(message: String, kept_file_path: &str, vr180_metadata_written: bool, inner: Option<Error>) -> Error {
    Error::Api(api::Error::ExportNotFinalized {
        message,
        kept_file_path: kept_file_path.to_string(),
        vr180_metadata_written,
        inner: inner.map(|error| Box::new(error) as Box<dyn std::error::Error + Send + Sync>),
    })
}

/// The name FFmpeg writes to while the export runs: the final name with ".partial-XXXXXXXX"
/// (random hexadecimal digits) inserted before the extension, in the same folder. Same folder
/// means same disk, so the final rename is instant; keeping the extension keeps the container
/// type obvious to every tool that looks at the file.
/// Example: `D:\out\clip.mp4` becomes `D:\out\clip.partial-3fa9c1d2.mp4`.
pub(crate) fn create_temporary_output_path(output_path: &str) -> String {
    let folder = dotnet_path::get_directory_name(output_path).unwrap_or_default();
    let file_name = dotnet_path::get_file_name(output_path);
    let extension = dotnet_path::get_extension(output_path);
    // `Path.GetFileNameWithoutExtension`.
    let name_without_extension = match file_name.rfind('.') {
        Some(dot) => &file_name[..dot],
        None => file_name,
    };
    let random_part = &new_guid_text()[..8];
    // `Path.Combine`.
    Path::new(&folder).join(format!("{name_without_extension}.partial-{random_part}{extension}")).to_string_lossy().into_owned()
}

/// The names of the temporary outputs this process is writing to.
static UNFINISHED_OUTPUTS: Mutex<Vec<String>> = Mutex::new(Vec::new());

/// Names a temporary output as unfinished until it is dropped: then it was renamed, deleted or kept
/// for the user. Not in the C#.
pub(super) struct UnfinishedOutput(String);

impl UnfinishedOutput {
    pub(super) fn new(temporary_path: &str) -> UnfinishedOutput {
        let name = dotnet_path::get_file_name(temporary_path).to_string();
        UNFINISHED_OUTPUTS.lock().unwrap_or_else(PoisonError::into_inner).push(name.clone());
        UnfinishedOutput(name)
    }
}

impl Drop for UnfinishedOutput {
    fn drop(&mut self) {
        UNFINISHED_OUTPUTS.lock().unwrap_or_else(PoisonError::into_inner).retain(|name| *name != self.0);
    }
}

/// See [`super::exporter::is_unfinished_output`]. The name alone decides: its random part is unique, and
/// the folder can be written in more than one way.
pub(super) fn is_unfinished_output(path: &str) -> bool {
    let name = dotnet_path::get_file_name(path);
    UNFINISHED_OUTPUTS.lock().unwrap_or_else(PoisonError::into_inner).iter().any(|unfinished| unfinished == name)
}

/// Last line of defence against destroying the source clip. Request validation already reports
/// this case; the check is repeated here so that no caller of this module can skip it.
fn throw_if_output_is_the_input(input_path: &str, output_path: &str) -> Result<()> {
    let full_input_path = get_full_path(input_path)?;
    if dotnet_text::equals_ordinal_ignore_case(&full_input_path, output_path) {
        return Err(create_output_path_error("The output file must not be the source clip itself."));
    }

    Ok(())
}

/// Deletes the temporary file, trying a few times: right after FFmpeg is killed, a virus scanner
/// or the indexer may still hold the file for a moment. Never fails; a leftover ".partial" file
/// is harmless.
fn delete_if_present(path: &str) {
    const ATTEMPTS: u64 = 5;
    for attempt in 1..=ATTEMPTS {
        match std::fs::remove_file(path) {
            // `File.Delete` does not mind a file that is not there.
            Ok(()) => return,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(_) => {
                if attempt < ATTEMPTS {
                    std::thread::sleep(Duration::from_millis(100 * attempt));
                }
            }
        }
    }
}

// ---- what the C# takes from the base class library ----

/// `Path.GetFullPath`; the `ArgumentException` of a path that is not one is the error.
fn get_full_path(path: &str) -> Result<String> {
    dotnet_path::get_full_path(path).map_err(|message| Error::argument(message, ""))
}

/// `Stopwatch.Elapsed`.
fn elapsed(stopwatch: &Instant) -> TimeSpan {
    TimeSpan::from_ticks(i64::try_from(stopwatch.elapsed().as_nanos() / 100).unwrap_or(i64::MAX))
}

/// `progress?.Report(value)` outside the encoding step. A callback that panics makes the export
/// fail (and the temporary output go) like a callback that throws does in the C#.
fn report(progress: &mut Option<ExportProgressCallback<'_>>, value: &ExportProgress) -> Result<()> {
    let Some(target) = progress.as_mut() else {
        return Ok(());
    };

    catch_unwind(AssertUnwindSafe(|| target(value))).map_err(|_| Error::invalid_operation("The progress callback failed."))
}

/// `Guid.NewGuid().ToString("N")`: 32 hexadecimal digits that no other call returns.
fn new_guid_text() -> String {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};

    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanoseconds =
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |since_epoch| since_epoch.as_nanos());
    // Each `RandomState` has keys of its own, drawn from the system's random numbers.
    let half = || {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(nanoseconds);
        hasher.write_u32(std::process::id());
        hasher.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
        hasher.finish()
    };
    format!("{:016x}{:016x}", half(), half())
}

fn is_file(entry: &std::fs::DirEntry) -> bool {
    // Follows links, as `Directory.EnumerateFiles` does.
    entry.path().is_file()
}

/// `new FileInfo(path).Length`.
fn file_length(path: &str) -> Result<i64> {
    i64::try_from(std::fs::metadata(path)?.len()).map_err(|_| Error::Overflow)
}

/// `Directory.EnumerateFiles(directory).Sum(path => new FileInfo(path).Length)`.
fn sum_of_file_lengths(directory: &str) -> Result<i64> {
    let mut sum = 0_i64;
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        if is_file(&entry) {
            let length = i64::try_from(entry.metadata()?.len()).map_err(|_| Error::Overflow)?;
            sum = sum.checked_add(length).ok_or(Error::Overflow)?;
        }
    }

    Ok(sum)
}

/// `Directory.EnumerateFiles(directory, "*.dpx").Any()`. The pattern ignores case on Windows only.
fn contains_a_dpx_file(directory: &str) -> Result<bool> {
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        let matches = if cfg!(windows) { name.to_ascii_lowercase().ends_with(".dpx") } else { name.ends_with(".dpx") };
        if matches && is_file(&entry) {
            return Ok(true);
        }
    }

    Ok(false)
}

/// `File.Move(source, destination, overwrite)`.
pub fn move_file(source: &str, destination: &str, overwrite: bool) -> Result<()> {
    if overwrite {
        std::fs::rename(source, destination)?;
    } else {
        rename_new(source, destination)?;
    }
    Ok(())
}

/// Publish the completed export in a single rename. A separate existence check
/// followed by std::fs::rename could overwrite another export finishing at the same time.
#[cfg(windows)]
fn rename_new(source: &str, destination: &str) -> std::io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn MoveFileW(existing: *const u16, new: *const u16) -> i32;
    }

    let wide_path = |path: &str| -> std::io::Result<Vec<u16>> {
        let path = Path::new(path);
        let name = path.file_name().ok_or(std::io::ErrorKind::InvalidInput)?;
        // Both parents exist. canonicalize provides the extended-length Windows path prefix.
        let parent = std::fs::canonicalize(path.parent().ok_or(std::io::ErrorKind::InvalidInput)?)?;
        Ok(parent.join(name).as_os_str().encode_wide().chain([0]).collect())
    };
    let source = wide_path(source)?;
    let destination = wide_path(destination)?;
    // SAFETY: both buffers are live NUL-terminated UTF-16 paths for the duration of this call.
    if unsafe { MoveFileW(source.as_ptr(), destination.as_ptr()) } == 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn rename_new(source: &str, destination: &str) -> std::io::Result<()> {
    use std::ffi::{c_char, c_int, CString};
    extern "C" {
        fn renamex_np(from: *const c_char, to: *const c_char, flags: u32) -> c_int;
    }
    const RENAME_EXCL: u32 = 0x00000004;
    let source = CString::new(source)?;
    let destination = CString::new(destination)?;
    // SAFETY: both C strings live across the call and RENAME_EXCL refuses an occupied destination.
    if unsafe { renamex_np(source.as_ptr(), destination.as_ptr(), RENAME_EXCL) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(not(any(windows, target_os = "macos")))]
fn rename_new(source: &str, destination: &str) -> std::io::Result<()> {
    if std::fs::symlink_metadata(destination).is_ok() {
        return Err(std::io::ErrorKind::AlreadyExists.into());
    }
    std::fs::rename(source, destination)
}

#[cfg(all(test, any(windows, target_os = "macos")))]
#[test]
fn simultaneous_exports_publish_exactly_one_file_or_sequence() {
    use crate::color::tests::temporary_directory::TemporaryDirectory;
    use std::sync::Barrier;
    for sequence in [false, true] {
        let folder = TemporaryDirectory::new();
        let destination = folder.file_text("output");
        let ready = Barrier::new(4);
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4).map(|id| {
                let source = folder.file_text(&format!("job-{id}"));
                if sequence {
                    std::fs::create_dir(&source).unwrap();
                } else {
                    std::fs::write(&source, [id]).unwrap();
                }
                let (ready, destination) = (&ready, &destination);
                scope.spawn(move || {
                    ready.wait();
                    rename_new(&source, destination)
                })
            }).collect();
            let winners = workers.into_iter().map(|worker| worker.join().unwrap()).filter(|result| result.is_ok()).count();
            assert_eq!(winners, 1);
        });
    }
}
