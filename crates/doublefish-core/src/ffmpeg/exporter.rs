//! Port of src/DoubleFish.Core/FFmpeg/Exporter.cs.
//!
//! Public entry point: lives in the FFmpeg folder with its implementation (in the `Api`
//! namespace in the C#, so that applications need a single `using`).
//!
//! Converts a whole clip (or its trimmed part) and writes the output file.

use std::path::Path;

use crate::api::{self, ExportProgress, ExportRequest, ExportResult, ProjectionMode};
use crate::color::lut_provider;
use crate::metadata::vr180_metadata_injector;
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::remap::theater_lens_settings;
use crate::CancellationToken;

use super::{export_job_runner, ffmpeg_installation, media_probe, precise_export, throw_if_cancellation_requested, Result};

/// Receives the progress reports of an export (`IProgress<ExportProgress>` in the C#).
///
/// **Threading.** It is called on the thread that called [`run`], one call at a time and in
/// order. It is `Send` because precise projection may hand it to a thread of its own that reads
/// FFmpeg's output; calls never overlap there either.
///
/// **The callback must not panic.** If it does, FFmpeg is still left to finish (its output pipe
/// has to be read to the end), no further reports are made, and the export then fails with
/// [`Error::InvalidOperation`]; the output is deleted.
pub type ExportProgressCallback<'callback> = &'callback mut (dyn FnMut(&ExportProgress) + Send + 'callback);

/// Whether `path` names a file that an export of this process is still writing. A complete file that
/// could not get its final name is not one: it is kept for the user. Not in the C#.
pub fn is_unfinished_output(path: &str) -> bool {
    export_job_runner::is_unfinished_output(path)
}

/// Runs one conversion job to completion: decode, remap both eyes, apply colour, encode, then
/// mark the file as VR180 when `EncoderOptions::inject_vr180_metadata` is set.
///
/// `ConversionSettings::projection` chooses how the pictures are made. `ProjectionMode::Fast`:
/// one FFmpeg process does everything. `ProjectionMode::Precise`: FFmpeg decodes, the engine's
/// own resampler remaps each frame through the lens's factory model, and a second FFmpeg process
/// encodes. Sound, colour tags, encoder options, progress, the VR180 marking and the failure
/// rules below are the same in both. Where precise projection differs:
///
/// - **Frame timing.** It writes a constant frame rate, the clip's `MediaInfo::frame_rate`. A
///   clip that is not evenly spaced (variable frame rate, frames lost to damage, picture starting
///   later than the sound) is made so first, by repeating or dropping frames, so picture and
///   sound stay together to within a frame; only fast projection keeps a clip's original uneven
///   time stamps.
/// - **Trim.** It keeps exactly the frames whose time t satisfies IN <= t < OUT, the first of
///   them at time 0 of the output, and the sound starts at that frame's time. The fast export can
///   keep one frame more and start the picture a fraction of a frame late when IN falls between
///   two frames (seen at 23.976 frames per second: 58 frames against 57), and its sound can be up
///   to a frame longer at the head.
/// - **Colour transform.** Applied before the remap instead of after it.
/// - **Memory.** On top of what FFmpeg itself needs (several GB for 4K, about as much as in fast
///   projection), this process holds four frames and the remap maps whatever the clip's length:
///   about 0.25 GB for a 3840 x 2160 clip at its recommended output size, 0.8 GB for the same
///   clip written as 8192 x 4096, 1.1 GB for an 8192 x 4320 clip.
/// - **Refusals.** A clip without a stated frame rate, or with a frame larger than 32767 pixels
///   on a side or 2 GB as 16-bit planes, is reported by `ExportRequest::validate` as an error on
///   `Settings.Projection` (so: `InvalidSettings`).
///
/// **Timecode.** When the clip has a start timecode (`MediaInfo::start_timecode`), the output
/// gets a timecode track starting at the timecode of the first frame written: the source's,
/// advanced by the frames the trim start skips, counted in drop-frame when the source is (see
/// `Timecode::advanced_by`). Each mode uses the frame it really starts on. A clip without a
/// timecode, or with one that is no valid label at its frame rate, gives an output without. One
/// difference: for a clip whose picture starts later than its sound, precise projection repeats
/// the first picture from time zero and starts the timecode earlier by the number of repeats, so
/// that every real picture keeps its own timecode.
///
/// When the output is much smaller than the detail the clip holds, both modes reduce the picture
/// before the remap, so that fine detail is averaged instead of skipped.
///
/// Several exports may run at the same time, but each one already uses all CPU cores, so a queue
/// that runs them one after another is faster overall.
///
/// On cancellation or failure the incomplete output file is deleted, so a file at
/// `ExportRequest::output_path` always means a finished export. The one case in which a file is
/// left behind is `ExportNotFinalized`: the encode was complete and only the last step failed,
/// so the video is kept under a temporary name.
///
/// The C# method returns at once and works on thread-pool threads. This function blocks until
/// the export is done; a program with a user interface calls it on a thread of its own.
///
/// - `request`: the job. Validated first, see `ExportRequest::validate`.
/// - `progress`: receives progress a few times per second, ending with one report whose stage is
///   `ExportStage::Done` on success. May be `None`. See [`ExportProgressCallback`].
/// - `cancellation_token`: cancels the export and stops FFmpeg.
///
/// Returns facts about the finished file. Fails with
///
/// - `InvalidSettings` (in [`Error::Api`]): `request` has validation errors, or an existing
///   output file that was to be overwritten is read-only or open in another program (found before
///   encoding starts);
/// - `FFmpegNotFound`: ffmpeg or ffprobe could not be found;
/// - `FFmpegFailed`: FFmpeg reported an error while converting, the source could not be read, or
///   the trim range contains no video frame;
/// - [`Error::FileNotFound`]: the custom .cube LUT is missing;
/// - [`Error::InvalidData`]: the custom .cube LUT cannot be used (the message names the file and
///   line), or the source has no video stream;
/// - [`Error::NotSupported`]: the VR180 metadata could not be written into the encoded file (it
///   is then deleted);
/// - `ExportNotFinalized`: the clip was converted, but another program kept a file locked, so
///   the result could not be tagged or renamed. The encoded video is kept; see the error;
/// - [`Error::Io`]: another disk error, for example a built-in LUT could not be written to the
///   cache folder;
/// - [`Error::InvalidOperation`]: `progress` panicked;
/// - [`Error::Cancelled`]: `cancellation_token` was cancelled.
pub fn run(
    request: &ExportRequest,
    progress: Option<ExportProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<ExportResult> {
    // `Task.Run(..., cancellationToken)` does not start the work for a token that is cancelled.
    throw_if_cancellation_requested(cancellation_token)?;
    run_on_thread_pool(request, progress, cancellation_token)
}

fn run_on_thread_pool(
    request: &ExportRequest,
    progress: Option<ExportProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<ExportResult> {
    // First everything that can be judged without the clip. This reports
    // a missing source or a bad output name as a settings problem before
    // any process is started.
    api::Error::throw_if_any_error(&request.validate(None))?;

    let tools = ffmpeg_installation::locate()?;
    let source = media_probe::probe_with_tools(&tools, &request.input_path, cancellation_token)?;

    // Then again with the clip, which adds the checks on frame size,
    // length and audio codec.
    api::Error::throw_if_any_error(&request.validate(Some(&source)))?;

    let prepared_request;
    let mut request = request;
    if request.uses_estimated_theater_lens() {
        let prepared = theater_lens_settings::prepare(&source, &request.settings);
        api::Error::throw_if_any_error(&prepared.validate(Some(&source)))?;
        prepared_request = ExportRequest { settings: prepared, ..request.clone() };
        request = &prepared_request;
    }

    if request.settings.projection == ProjectionMode::Precise {
        return precise_export::run(&tools, &source, request, progress, cancellation_token);
    }

    let lut_path = lut_provider::get_lut_path(&request.settings.color)?;
    // The Fast graph projects both eyes and crops to mono afterwards. Keep the
    // reference eye on its original path without an unnecessary RGB round trip.
    let mut mono_settings;
    let settings = if request.layout.is_mono() && request.settings.eye_match.is_some() {
        mono_settings = request.settings.clone();
        mono_settings.eye_match = None;
        &mono_settings
    } else {
        &request.settings
    };
    let geometry_filter_graph = filter_graph_builder::build(
        &source,
        settings,
        FilterGraphPurpose::EXPORT,
        lut_path.as_deref(),
        lut_provider::expects_full_range_code_values(&request.settings.color),
    )?;

    let layout = request.layout;
    export_job_runner::run(
        &tools,
        &source,
        request,
        &geometry_filter_graph,
        &mut |path: &str| Ok(vr180_metadata_injector::inject_with_layout(Path::new(path), layout)?),
        progress,
        cancellation_token,
        None,
    )
}
