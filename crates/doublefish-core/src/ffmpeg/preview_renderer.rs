//! Port of src/DoubleFish.Core/FFmpeg/PreviewRenderer.cs.
//!
//! Public entry point: lives in the FFmpeg folder with its implementation; the C# class is in
//! the namespace `DoubleFish.Core.Api`.
//!
//! Renders single frames for the preview pane. A converted preview is built by the same code as
//! the export for a smaller output size (the same filter graph in fast projection, the same
//! remap engine in precise projection), so what the user sees is what the export produces.
//!
//! **Precise projection** (`ProjectionMode::Precise`): the remap maps of the last few geometries
//! are kept in memory, so another frame with the same settings (scrubbing, a colour change) skips
//! building them. Measured with the C# on the 3840 x 2160 sample two seconds into the clip
//! (8-core desktop processor, median per call): 1920 pixels wide, 0.49 s with the maps reused and
//! 0.67 s when every call has a new geometry (a slider being dragged); 4096 pixels wide, 0.57 s
//! and 0.63 s. Fast projection: 0.71 s and 1.43 s. Most of the time is FFmpeg's seek and decode.
//! At most two precise previews are rendered at the same time; further calls wait their turn
//! (each holds whole frames in memory), so cancel a call whose picture is no longer wanted.
//!
//! **Threads.** The C# methods return a task at once and do their work on thread-pool threads.
//! Here every function blocks until the picture is there (it checks the settings, may read a
//! custom LUT file, and runs FFmpeg), so a program with a user interface calls it from a worker
//! thread. All functions may run concurrently. For a responsive slider, cancel the previous
//! call's token before starting the next one: a cancelled call ends FFmpeg and returns
//! [`Error::Cancelled`].
//!
//! **Which frame.** A requested time shows the first frame at or after it; times past the end of
//! the clip show the last frame.

use super::cinema_raw_frame_source;
use super::ffmpeg_argument_format;
use super::ffmpeg_errors;
use super::ffmpeg_installation;
use super::ffmpeg_process;
use super::media_probe;
use super::precise_decode_command::throw_if_null_or_white_space;
use super::precise_frame_window::PreciseFrameWindow;
use super::precise_preview;
pub use super::preview_frame_cache::PreviewFrameCache;
use super::preview_command_builder;
use super::r5c_mp4_source_preview::R5CMp4SourcePreview;
use super::theater_preview::TheaterPreview;
use super::video_playback::{self, VideoPlayback};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{
    CinemaRawPreviewScale, ColorTransform, ConversionSettings, FFmpegToolPaths, FactoryLensModel, MediaInfo, ProjectionMode,
    TheaterCrop, TrimRange, VideoOutputLayout,
};
use crate::color::lut_provider;
use crate::imaging::png_encoder;
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::projection::pixel_format_family;
use crate::remap::NativeFisheyePreview;
use crate::support::{dotnet_path, dotnet_text};
use crate::{CancellationToken, TimeSpan};

/// Managed renderers deliver their RGB24 rows directly. FFmpeg filter graphs deliver a PNG.
#[derive(Debug)]
pub enum PreviewFrame {
    Rgb24 { width: i32, height: i32, rows: Vec<u8> },
    Png(Vec<u8>),
}

impl From<(i32, i32, Vec<u8>)> for PreviewFrame {
    fn from((width, height, rows): (i32, i32, Vec<u8>)) -> Self {
        Self::Rgb24 { width, height, rows }
    }
}

impl PreviewFrame {
    pub fn into_png(self) -> Result<Vec<u8>> {
        match self {
            Self::Rgb24 { width, height, rows } => precise_preview::encode_png(width, height, &rows),
            Self::Png(png) => Ok(png),
        }
    }
}

/// Geometry used for paused Cinema RAW Light previews.
#[derive(Clone, Copy, Debug)]
pub enum RawPreviewView {
    Projected,
    Source,
    NativeFisheye,
    FixedQuarter,
    Theater(VideoOutputLayout, TheaterCrop),
}

/// Renders the selected RAW geometry and development scale directly into RGB24.
#[allow(clippy::too_many_arguments)]
pub fn render_raw_preview(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    width: i32,
    view: RawPreviewView,
    scale: CinemaRawPreviewScale,
    lens: Option<&FactoryLensModel>,
    token: &CancellationToken,
) -> Result<PreviewFrame> {
    throw_if_cancellation_requested(token)?;
    let rows = match view {
        RawPreviewView::NativeFisheye => precise_preview::render_native_raw_fisheye_viewer(source, settings, time, width, scale, lens, token)?,
        RawPreviewView::FixedQuarter => precise_preview::render_fixed_quarter(source, settings, time, lens, token)?,
        RawPreviewView::Theater(layout, crop) => precise_preview::render_raw_at_scale(
            source, settings, time, width, false, scale, lens, token, Some(&TheaterPreview::new(layout, crop)),
        )?,
        RawPreviewView::Source | RawPreviewView::Projected => precise_preview::render_raw_at_scale(
            source, settings, time, width, matches!(view, RawPreviewView::Source), scale, lens, token, None,
        )?,
    };
    Ok(rows.into())
}

/// Whether the clip needs the Cinema RAW Light decoder.
pub fn is_cinema_raw(source: &MediaInfo) -> bool {
    cinema_raw_frame_source::is_cinema_raw(source)
}

/// Whether the external Cinema RAW decoding tools are available.
pub fn is_cinema_raw_decoder_available() -> bool {
    cinema_raw_frame_source::is_decoder_available()
}

/// Renders a paused CRM frame at the same processing scale used by playback.
/// (`optical_lens` defaults to null in the C#.)
#[allow(clippy::too_many_arguments)]
pub fn render_cinema_raw_frame(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    fisheye: bool,
    processing_scale: CinemaRawPreviewScale,
    cancellation_token: &CancellationToken,
    optical_lens: Option<&FactoryLensModel>,
) -> Result<Vec<u8>> {
    let view = if fisheye { RawPreviewView::Source } else { RawPreviewView::Projected };
    render_raw_preview(source, settings, time, max_width_pixels, view, processing_scale, optical_lens, cancellation_token)?.into_png()
}

/// The two physical fisheye halves of a Cinema RAW Light frame, as a PNG. (Internal in the C#;
/// the desktop application calls it.)
pub fn render_native_raw_fisheye_viewer(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    width: i32,
    processing_scale: CinemaRawPreviewScale,
    cancellation_token: &CancellationToken,
    optical_lens: Option<&FactoryLensModel>,
) -> Result<Vec<u8>> {
    render_raw_preview(source, settings, time, width, RawPreviewView::NativeFisheye, processing_scale, optical_lens, cancellation_token)?.into_png()
}

/// Width, height and RGB24 rows of a paused Cinema RAW Light frame. (Internal in the C#; the
/// desktop application calls it.)
pub fn render_native_raw_paused_rgb24(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    width: i32,
    native_fisheye: bool,
    optical_lens: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    throw_if_cancellation_requested(cancellation_token)?;
    precise_preview::render_native_raw_paused_rgb24(source, settings, time, width, native_fisheye, optical_lens, cancellation_token)
}

/// Renders a Cinema RAW Light frame using the selected Theater crop and RAW processing scale.
/// (`optical_lens` defaults to null in the C#.)
#[allow(clippy::too_many_arguments)]
pub fn render_cinema_raw_theater_frame(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    layout: VideoOutputLayout,
    crop: TheaterCrop,
    processing_scale: CinemaRawPreviewScale,
    cancellation_token: &CancellationToken,
    optical_lens: Option<&FactoryLensModel>,
) -> Result<Vec<u8>> {
    render_raw_preview(
        source, settings, time, max_width_pixels, RawPreviewView::Theater(layout, crop), processing_scale, optical_lens, cancellation_token,
    )?.into_png()
}

/// Renders the fixed native Quarter projection raster as a PNG for paused preview.
/// (`optical_lens` defaults to null in the C#.)
pub fn render_fixed_quarter_projection(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
    optical_lens: Option<&FactoryLensModel>,
) -> Result<Vec<u8>> {
    throw_if_cancellation_requested(cancellation_token)?;
    PreviewFrame::from(precise_preview::render_fixed_quarter(source, settings, time, optical_lens, cancellation_token)?).into_png()
}

/// Renders one converted (side-by-side half-equirectangular) frame as a PNG image. Probes the
/// clip first; when the caller already holds the clip's [`MediaInfo`], [`render_frame`] avoids
/// that step. (The C# overload `RenderFrameAsync(string, ...)`.)
///
/// - `path`: full path of the dual fisheye source clip.
/// - `settings`: the conversion settings to preview. `ConversionSettings::trim` is ignored:
///   `time` alone chooses the frame.
/// - `time`: time in the source clip, measured from its start. The first frame at or after it is
///   shown; times past the end give the last frame.
/// - `max_width_pixels`: largest width of the returned image, which shows both eyes side by side
///   with a 2:1 shape. The image is never larger than the export would be.
/// - `cancellation_token`: cancels the render and stops FFmpeg.
///
/// Returns the bytes of a PNG file (8 bit RGB).
///
/// # Errors
/// `InvalidSettings` when `settings` has validation errors; `FFmpegNotFound`; `FFmpegFailed`
/// when FFmpeg could not render the frame or the clip could not be read; [`Error::FileNotFound`]
/// when the clip, or the custom .cube LUT, does not exist; [`Error::InvalidData`] when the clip
/// has no video stream or the custom .cube LUT cannot be used (the message names the file and
/// line); [`Error::Io`] when a built-in LUT could not be written to the cache folder;
/// [`Error::Cancelled`].
pub fn render_frame_of_path(
    path: &str,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    throw_if_null_or_white_space(path, "path")?;

    throw_if_cancellation_requested(cancellation_token)?;
    let tools = ffmpeg_installation::locate()?;
    let source = media_probe::probe_with_tools(&tools, path, cancellation_token)?;
    render_frame_with_tools(&tools, &source, settings, time, max_width_pixels, cancellation_token, None, None)?.into_png()
}

/// Same as [`render_frame_of_path`], for a clip that has already been probed. Use this one while
/// the user drags a slider: it starts one process per frame instead of two.
///
/// - `source`: the clip, from `media_probe::probe`. Its `path` is the file that is read.
/// - `settings`: the conversion settings to preview.
/// - `time`: time in the source clip, measured from its start. The first frame at or after it is
///   shown; times past the end give the last frame.
/// - `max_width_pixels`: largest width of the returned side-by-side image.
/// - `cancellation_token`: cancels the render and stops FFmpeg.
///
/// Returns the bytes of a PNG file (8 bit RGB). Fails like [`render_frame_of_path`].
pub fn render_frame(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    render_preview(source, settings, time, max_width_pixels, None, cancellation_token)?.into_png()
}

/// Delivers native pixels to an in-process preview consumer whenever the renderer produces them.
pub fn render_preview(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    theater: Option<(VideoOutputLayout, TheaterCrop)>,
    cancellation_token: &CancellationToken,
) -> Result<PreviewFrame> {
    render_preview_with_cache(source, settings, time, max_width_pixels, theater, cancellation_token, None)
}

/// Reuse native decoded MP4 pixels while editing a paused frame, before applying colour or geometry.
pub fn render_preview_with_cache(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    theater: Option<(VideoOutputLayout, TheaterCrop)>,
    cancellation_token: &CancellationToken,
    cache: Option<&PreviewFrameCache>,
) -> Result<PreviewFrame> {
    throw_if_cancellation_requested(cancellation_token)?;
    let theater = theater.map(|(layout, crop)| TheaterPreview::new(layout, crop));
    render_frame_with_tools(&ffmpeg_installation::locate()?, source, settings, time, max_width_pixels, cancellation_token, theater, cache)
}

/// Renders a Theater preview with the same rectilinear framing as the exported movie.
pub fn render_theater_frame(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    layout: VideoOutputLayout,
    crop: TheaterCrop,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    render_preview(source, settings, time, max_width_pixels, Some((layout, crop)), cancellation_token)?.into_png()
}

/// Renders one frame of the **unconverted** source (the two fisheye circles as recorded) as a
/// PNG image, scaled down but otherwise untouched. Meant for the screen where the user positions
/// the image circles: multiply circle coordinates by (image width / source width) to draw them
/// over this image. (The C# overload `RenderSourceFrameAsync(string, ...)`.)
///
/// - `path`: full path of the source clip.
/// - `time`: time in the source clip, measured from its start. The first frame at or after it is
///   shown; times past the end give the last frame.
/// - `max_width_pixels`: largest width of the returned image; the source's aspect ratio is kept
///   and the image is never scaled up.
/// - `cancellation_token`: cancels the render and stops FFmpeg.
///
/// Returns the bytes of a PNG file (8 bit RGB).
///
/// # Errors
/// `FFmpegNotFound`; `FFmpegFailed` when FFmpeg could not decode the frame;
/// [`Error::FileNotFound`] when the clip does not exist; [`Error::Cancelled`].
pub fn render_source_frame_of_path(
    path: &str,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    throw_if_null_or_white_space(path, "path")?;
    crate::api::Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;

    throw_if_cancellation_requested(cancellation_token)?;
    render_source_frame_on_thread_pool(path, time, max_width_pixels, cancellation_token, None, None, None, false)?.into_png()
}

/// Renders the source view using the selected RAW development or calibrated R5 C MP4 preview colour.
pub fn render_source_frame(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    crate::api::Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;
    if is_cinema_raw(source) {
        throw_if_cancellation_requested(cancellation_token)?;
        PreviewFrame::from(precise_preview::render_raw_source(source, Some(settings), time, max_width_pixels, cancellation_token)?).into_png()
    } else {
        render_source_frame_with_lens(
            source,
            time,
            max_width_pixels,
            settings.lens_model.as_ref(),
            cancellation_token,
            Some(&settings.color),
            false,
        )
    }
}

/// Renders the source view of a probed clip, with the calibrated colour of an R5 C clip when a
/// lens model (and a colour) are given, and as the two physical fisheye halves when
/// `native_fisheye` is set. (The internal C# overload `RenderSourceFrameAsync(MediaInfo, TimeSpan,
/// int, FactoryLensModel?, CancellationToken, ColorTransform?, bool)`, where `color` defaults to
/// null and `native_fisheye` to false; the desktop application calls it.)
pub fn render_source_frame_with_lens(
    source: &MediaInfo,
    time: TimeSpan,
    max_width_pixels: i32,
    lens_model: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
    color: Option<&ColorTransform>,
    native_fisheye: bool,
) -> Result<Vec<u8>> {
    render_source_preview(source, time, max_width_pixels, lens_model, cancellation_token, color, native_fisheye)?.into_png()
}

/// Renders the same source frame as `render_source_frame_with_lens` in the renderer's native format.
pub fn render_source_preview(
    source: &MediaInfo,
    time: TimeSpan,
    max_width_pixels: i32,
    lens_model: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
    color: Option<&ColorTransform>,
    native_fisheye: bool,
) -> Result<PreviewFrame> {
    crate::api::Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;
    throw_if_cancellation_requested(cancellation_token)?;
    render_source_frame_on_thread_pool(
        &source.path,
        time,
        max_width_pixels,
        cancellation_token,
        Some(source),
        lens_model,
        color,
        native_fisheye,
    )
}

/// (`known_source`, `lens_model` and `color` default to null and `native_fisheye` to false in the C#.)
#[allow(clippy::too_many_arguments)]
fn render_source_frame_on_thread_pool(
    path: &str,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
    known_source: Option<&MediaInfo>,
    lens_model: Option<&FactoryLensModel>,
    color: Option<&ColorTransform>,
    native_fisheye: bool,
) -> Result<PreviewFrame> {
    let full_path = dotnet_path::get_full_path(path).map_err(|message| Error::argument(message, "path"))?;
    if !dotnet_path::file_exists(&full_path) {
        return Err(Error::FileNotFound { message: format!("The file was not found: {full_path}"), path: full_path });
    }

    let tools = ffmpeg_installation::locate()?;

    if dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&full_path), ".crm") {
        let probed;
        let raw_source = match known_source {
            Some(source) => source,
            None => {
                probed = media_probe::probe_with_tools(&tools, &full_path, cancellation_token)?;
                &probed
            }
        };
        return precise_preview::render_raw_source(raw_source, None, time, max_width_pixels, cancellation_token).map(PreviewFrame::from);
    }

    if let Some(known_source) = known_source {
        if native_fisheye {
            if let Some(preview) = NativeFisheyePreview::try_create(known_source, lens_model, max_width_pixels) {
                return render_managed_source_frame(
                    known_source,
                    time,
                    preview.width(),
                    preview.height(),
                    &mut |window| {
                        video_playback::open_native_fisheye_source(
                            known_source,
                            lens_model,
                            color,
                            preview.clone(),
                            window,
                            cancellation_token,
                        )
                    },
                    cancellation_token,
                );
            }
        }

        if let Some(picture) = R5CMp4SourcePreview::try_create(known_source, lens_model, color, max_width_pixels, cancellation_token) {
            let (width, height) = (picture.width(), picture.height());
            // The C# opens every attempt with the same picture. A session here takes its picture
            // with it, so a second attempt (the time was past the last frame) makes an equal one.
            let mut first_picture = Some(picture);
            return render_managed_source_frame(
                known_source,
                time,
                width,
                height,
                &mut |window| {
                    let picture = first_picture.take().or_else(|| {
                        R5CMp4SourcePreview::try_create(known_source, lens_model, color, max_width_pixels, cancellation_token)
                    });
                    match picture {
                        Some(picture) => video_playback::open_mp4_source(picture, window, cancellation_token),
                        None => Err(Error::invalid_operation("The source preview could not be created again.")),
                    }
                },
                cancellation_token,
            );
        }
    }

    // First attempt without probing: one process, which is what keeps a
    // slider responsive. FFmpeg writes nothing when the time is past the
    // last frame; only then is an unprobed clip checked for its last frame.
    let source_filter_prefix = match known_source {
        None => String::new(),
        Some(known_source) => preview_command_builder::get_source_filter_prefix(known_source, lens_model, color)?,
    };
    let png = run_single_frame(
        &tools,
        &preview_command_builder::build_source_frame_arguments(&full_path, time, max_width_pixels, &source_filter_prefix)?,
        cancellation_token,
    )?;
    if !png.is_empty() {
        return Ok(PreviewFrame::Png(png));
    }

    let probed;
    let source = match known_source {
        Some(source) => source,
        None => {
            probed = media_probe::probe_with_tools(&tools, &full_path, cancellation_token)?;
            &probed
        }
    };
    let last_frame_time = clamp_to_last_frame(source, time);
    let png = run_single_frame(
        &tools,
        &preview_command_builder::build_source_frame_arguments(&full_path, last_frame_time, max_width_pixels, &source_filter_prefix)?,
        cancellation_token,
    )?;
    if png.is_empty() {
        Err(create_no_frame_exception(&full_path, time))
    } else {
        Ok(PreviewFrame::Png(png))
    }
}

fn render_managed_source_frame(
    source: &MediaInfo,
    time: TimeSpan,
    width: i32,
    height: i32,
    open_playback: &mut dyn FnMut(&PreciseFrameWindow) -> Result<VideoPlayback>,
    cancellation_token: &CancellationToken,
) -> Result<PreviewFrame> {
    let pixel_bytes = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(png_encoder::BYTES_PER_PIXEL))
        .ok_or(Error::Overflow)?;
    let mut pixels = vec![0_u8; pixel_bytes as usize];
    let mut frame_time = time;
    if let Some(frame_count) = source.reported_video_frame_count.filter(|count| *count > 0) {
        if source.has_matching_video_frame_rates && source.video_start_time == TimeSpan::ZERO {
            let last = TimeSpan::from_seconds(f64::from(frame_count - 1) / source.frame_rate_fps());
            if frame_time > last {
                frame_time = last;
            }
        }
    }

    let mut read_frame = |requested_time: TimeSpan, pixels: &mut [u8]| -> Result<bool> {
        let window = PreciseFrameWindow {
            frame_count: Some(1),
            ..PreciseFrameWindow::create(
                source.frame_rate,
                &TrimRange::new(Some(requested_time), None),
                source.video_time_base,
                source.video_start_time,
            )?
        };
        let mut playback = open_playback(&window)?;
        playback.read_next_frame(pixels)
    };

    if !read_frame(frame_time, &mut pixels)? && !read_frame(clamp_to_last_frame(source, time), &mut pixels)? {
        return Err(create_no_frame_exception(&source.path, time));
    }
    throw_if_cancellation_requested(cancellation_token)?;
    Ok(PreviewFrame::Rgb24 { width, height, rows: pixels })
}

/// Renders one frame through an already built filter graph. This is the part of the converted
/// preview that involves FFmpeg; it is separate so that it can be tested with any graph.
///
/// - `tools`: located FFmpeg tools.
/// - `source`: the clip; its path is read, and its length limits `time`.
/// - `time`: requested position; times past the end give the last frame.
/// - `filter_graph`: graph text ending in `filter_graph_builder::OUTPUT_LABEL`.
/// - `cancellation_token`: cancels the render and stops FFmpeg.
/// - `graph_output_is_y_cb_cr`: false when the graph ends in RGB (after a LUT, or for an RGB
///   clip); see `preview_command_builder::build_converted_frame_arguments`. (True is the C# default.)
pub(crate) fn render_graph_frame(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    time: TimeSpan,
    filter_graph: &str,
    cancellation_token: &CancellationToken,
    graph_output_is_y_cb_cr: bool,
) -> Result<Vec<u8>> {
    let frame_time = clamp_to_last_frame(source, time);
    let png = run_single_frame(
        tools,
        &preview_command_builder::build_converted_frame_arguments(
            &source.path,
            frame_time,
            filter_graph,
            source.color_matrix.as_deref(),
            graph_output_is_y_cb_cr,
            source.is_still_image,
        )?,
        cancellation_token,
    )?;
    if png.is_empty() {
        Err(create_no_frame_exception(&source.path, time))
    } else {
        Ok(png)
    }
}

/// Limits a requested time to the clip: not before the start, and not after the last frame. The
/// last frame starts one frame duration before the end; aiming half a frame earlier than that
/// keeps rounding in the time stamps from skipping it. Clips of unknown length are not limited.
pub(crate) fn clamp_to_last_frame(source: &MediaInfo, time: TimeSpan) -> TimeSpan {
    if time < TimeSpan::ZERO {
        return TimeSpan::ZERO;
    }

    if source.duration <= TimeSpan::ZERO || !source.frame_rate.is_valid() {
        return time;
    }

    let frame_duration = TimeSpan::from_seconds(1.0 / source.frame_rate_fps());
    // `TimeSpan * double` rounds the product to whole ticks (`Math.Round`).
    let one_and_a_half_frames = TimeSpan::from_ticks((frame_duration.ticks() as f64 * 1.5).round_ties_even() as i64);
    let mut latest_safe_time = source.duration - one_and_a_half_frames;
    if latest_safe_time < TimeSpan::ZERO {
        latest_safe_time = TimeSpan::ZERO;
    }

    if time > latest_safe_time { latest_safe_time } else { time }
}

/// The private `RenderFrameAsync` of the C#. (`theater` defaults to null.)
#[allow(clippy::too_many_arguments)]
fn render_frame_with_tools(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
    theater: Option<TheaterPreview>,
    cache: Option<&PreviewFrameCache>,
) -> Result<PreviewFrame> {
    crate::api::Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;

    // The preview shows any frame of the clip, so the trim range plays no
    // part, not even in validation.
    let mut settings_without_trim = ConversionSettings { trim: TrimRange::WHOLE_CLIP, ..settings.clone() };
    if let Some(preview) = &theater {
        settings_without_trim = preview.prepare(source, &settings_without_trim)?;
    }
    settings_without_trim.eye_match = settings.projected_eye_match(theater.is_some_and(|view| view.mono()));
    crate::api::Error::throw_if_any_error(&settings_without_trim.validate(Some(source)))?;

    if settings_without_trim.projection == ProjectionMode::Precise {
        let frame_time = if is_cinema_raw(source) { time } else { clamp_to_last_frame(source, time) };
        let (width, height, mut rows) = precise_preview::render(
            tools,
            source,
            &settings_without_trim,
            frame_time,
            max_width_pixels,
            cancellation_token,
            None,
            theater.as_ref(),
            cache,
        )?;
        if rows.is_empty() {
            return Err(create_no_frame_exception(&source.path, time));
        }
        if let Some(correction) = settings_without_trim.eye_match {
            correction.apply_stereo_rgb24(&mut rows, width as usize);
        }
        return Ok(PreviewFrame::Rgb24 { width, height, rows });
    }

    let lut_path = lut_provider::get_lut_path(&settings_without_trim.color)?;
    let filter_graph = filter_graph_builder::build(
        source,
        &settings_without_trim,
        FilterGraphPurpose::preview(max_width_pixels)?,
        lut_path.as_deref(),
        lut_provider::expects_full_range_code_values(&settings_without_trim.color),
    )?;

    // Both the LUT and matching the eyes convert the Fast graph's output to RGB.
    let graph_output_is_y_cb_cr = settings_without_trim.eye_match.is_none()
        && lut_path.is_none() && pixel_format_family::is_y_cb_cr(Some(&source.pixel_format));
    render_graph_frame(tools, source, time, &filter_graph, cancellation_token, graph_output_is_y_cb_cr).map(PreviewFrame::Png)
}

/// Runs ffmpeg and returns the PNG it wrote; empty when it produced no frame.
fn run_single_frame(tools: &FFmpegToolPaths, arguments: &[String], cancellation_token: &CancellationToken) -> Result<Vec<u8>> {
    let result = ffmpeg_process::run_and_capture_output(&tools.ffmpeg_path, arguments, cancellation_token)?;

    if result.exit_code != 0 {
        return Err(ffmpeg_errors::create("FFmpeg could not render the preview frame", result.exit_code, &result.standard_error));
    }

    Ok(result.standard_output)
}

/// FFmpeg exited normally but wrote no picture. The time is written with a decimal point
/// whatever the user's regional settings, like every other number the engine prints.
fn create_no_frame_exception(path: &str, time: TimeSpan) -> Error {
    ffmpeg_errors::failed(format!("FFmpeg found no frame at {} s in '{path}'.", ffmpeg_argument_format::seconds(time)), 0, String::new())
}
