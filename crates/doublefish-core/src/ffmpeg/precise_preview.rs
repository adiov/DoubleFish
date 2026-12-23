//! Port of src/DoubleFish.Core/FFmpeg/PrecisePreview.cs.
//!
//! Renders one preview frame in precise projection (`ProjectionMode::Precise`), through the same
//! remap engine as the export:
//!
//! ```text
//! ffmpeg: seek, decode one frame, (reduce), colour transform, 16-bit RGB -> our memory
//! FrameResampler: both eyes at the preview size, lens mask
//! 16-bit RGB -> 8-bit RGB -> PNG (png_encoder)
//! ```
//!
//! **Same picture as the export.** The frame is decoded by the export's command
//! (`precise_decode_command`), reduced by the export's rule (`precise_decode_size`: only when the
//! picture shows less than 90 % of the source's detail) and remapped through maps built from the
//! same settings by the same code (`precise_remap_requests`), only for a smaller output. A
//! preview is the export of that smaller size, not a scaled-down export.
//!
//! **Colour.** The frame is converted to RGB by FFmpeg with the clip's matrix named (BT.709 for
//! an untagged clip, as everywhere in the engine) and exact rounding, before the remap; with a
//! colour transform the LUT is applied at that point, as in the precise export. Supported R5 C
//! AVC footage uses managed native-size source conversion and RGB24 sampling with colour assist
//! off or with the matching generated display assist. Black of the mask is RGB 0, 0, 0. (An
//! export without a colour transform remaps YCbCr instead; the two agree to within rounding.)
//!
//! **Speed.** The maps are kept in `RemapPlanCache::for_previews`, so only the first frame of a
//! geometry pays for building them (about 0.05 s per eye at 2048 pixels, less for smaller
//! previews; see `remap_map_builder`). The decoded frame arrives through a
//! `RawVideoOutputChannel`.
//!
//! **Memory.** A render holds the decoded frame, the remapped frame, the 8-bit rows and the PNG
//! at once: about 190 MB for a 4096 pixel wide preview of a 3840 x 2160 clip. At most
//! [`MAX_CONCURRENT_RENDERS`] renders run at the same time; further requests wait their turn, and
//! a request cancelled while waiting never allocates anything.
//!
//! The C# is asynchronous; here every function blocks its caller until the picture is there.

use std::sync::{Arc, OnceLock};

use super::cinema_raw_development_session::{self, CinemaRawDevelopmentSession};
use super::cinema_raw_frame_source;
use super::cinema_raw_playback::CinemaRawPlayback;
use super::concurrency_limiter::ConcurrencyLimiter;
use super::ffmpeg_errors;
use super::ffmpeg_process;
use super::nvdec_mp4_preview::{NvdecMp4Preview, PreviewConverter};
use super::precise_decode_command;
use super::precise_decode_size;
use super::precise_frame_format::{self, PreciseFrameFormat};
use super::precise_frame_window::PreciseFrameWindow;
use super::preview_command_builder;
use super::preview_frame_cache::PreviewFrameCache;
use super::r5c_mp4_source_preview;
use super::theater_preview::{self, TheaterPreview};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{
    CinemaRawPreviewScale, ConversionSettings, FFmpegToolPaths, FactoryLensModel, MediaInfo, Rotation, TrimRange,
};
use crate::color::lut_provider;
use crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
use crate::imaging::png_encoder;
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
use crate::remap::{
    precise_remap_requests, remap_map_builder, rgb24_preview_map, rgb24_preview_sampler, FrameResampler, RemapEyeRequest,
    RemapPlan, RemapPlanCache, Rgb24PreviewSample, TheaterGeometry,
};
use crate::{CancellationToken, TimeSpan};

/// How many previews may be decoding and remapping at the same time. Two lets a new request
/// start while a cancelled one is still winding down; more would only multiply the memory in use
/// (each render already uses all processor cores for its remap).
pub(crate) const MAX_CONCURRENT_RENDERS: i32 = 2;

/// `sizeof(ushort)`.
const WORD_BYTES: usize = 2;

/// `PngEncoder.BytesPerPixel` as a length.
const BYTES_PER_PIXEL: usize = png_encoder::BYTES_PER_PIXEL as usize;

fn render_slots() -> &'static ConcurrencyLimiter {
    static RENDER_SLOTS: OnceLock<ConcurrencyLimiter> = OnceLock::new();
    RENDER_SLOTS.get_or_init(|| ConcurrencyLimiter::new(MAX_CONCURRENT_RENDERS).expect("the limit is positive"))
}

/// An error of the Imaging folder as the error of this folder: the same .NET exception.
pub(crate) fn from_imaging_error(error: crate::imaging::Error) -> Error {
    use crate::imaging::Error as Imaging;
    match error {
        Imaging::Argument { message, parameter_name } => Error::argument(message, parameter_name),
        Imaging::ArgumentOutOfRange { message, parameter_name } => Error::argument_out_of_range(message, parameter_name),
    }
}

/// `PngEncoder.EncodeRgb` with this folder's error.
pub(crate) fn encode_png(width: i32, height: i32, rows: &[u8]) -> Result<Vec<u8>> {
    png_encoder::encode_rgb(width, height, rows).map_err(from_imaging_error)
}

/// A Cinema RAW Light frame at a processing scale. (`theater` defaults to null in the C#.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_raw_at_scale(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    max_width_pixels: i32,
    fisheye: bool,
    processing_scale: CinemaRawPreviewScale,
    optical_lens: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
    theater: Option<&TheaterPreview>,
) -> Result<(i32, i32, Vec<u8>)> {
    render_raw_playback(
        || match theater {
            Some(preview) => CinemaRawPlayback::open_theater(
                source,
                settings,
                max_width_pixels,
                preview.layout,
                preview.crop,
                processing_scale,
                optical_lens,
            ),
            None => CinemaRawPlayback::open_at_scale(source, settings, max_width_pixels, fisheye, processing_scale, optical_lens),
        },
        time,
        cancellation_token,
    )
}

pub(crate) fn render_fixed_quarter(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    optical_lens: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    render_raw_playback(
        || CinemaRawPlayback::open_fixed_quarter_projection(source, settings, optical_lens),
        time,
        cancellation_token,
    )
}

pub(crate) fn render_native_raw_fisheye_viewer(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    width: i32,
    processing_scale: CinemaRawPreviewScale,
    optical_lens: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    render_raw_playback(
        || CinemaRawPlayback::open_native_fisheye_viewer(source, settings, width, processing_scale, optical_lens, false),
        time,
        cancellation_token,
    )
}

/// The width, the height and the RGB24 rows of a paused Cinema RAW Light frame.
pub(crate) fn render_native_raw_paused_rgb24(
    source: &MediaInfo,
    settings: &ConversionSettings,
    time: TimeSpan,
    width: i32,
    native_fisheye: bool,
    optical_lens: Option<&FactoryLensModel>,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    render_raw_playback(
        || {
            if native_fisheye {
                CinemaRawPlayback::open_native_fisheye_viewer(source, settings, width, CinemaRawPreviewScale::Full, optical_lens, false)
            } else {
                CinemaRawPlayback::open_for_native_precise_pause(source, settings, width, optical_lens)
            }
        },
        time,
        cancellation_token,
    )
}

fn render_raw_playback(
    open: impl FnOnce() -> Result<CinemaRawPlayback>,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    render_slots().run(|| open()?.render_once(time, cancellation_token), cancellation_token)?
}

/// The unconverted picture of a Cinema RAW Light clip.
pub(crate) fn render_raw_source(
    source: &MediaInfo,
    settings: Option<&ConversionSettings>,
    time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    render_slots().run(
        || {
            let width = max_width_pixels.min(source.width);
            let height = 1.max((f64::from(width) * f64::from(source.height) / f64::from(source.width)).round_ties_even() as i32);
            let rows = decode_raw_source_rows(source, settings, time, width, height, cancellation_token)?;
            Ok((width, height, rows))
        },
        cancellation_token,
    )?
}

/// Renders the frame.
///
/// - `tools`: located FFmpeg tools.
/// - `source`: the probed clip.
/// - `settings`: validated settings in precise projection (they carry a lens model for the clip's frame size).
/// - `frame_time`: time of the frame, already limited to the clip.
/// - `max_width_pixels`: largest width of the side-by-side image.
/// - `cancellation_token`: cancels the render and stops FFmpeg.
/// - `plan_cache`: where the remap maps are kept between calls; `None` =
///   [`RemapPlanCache::for_previews`]. Tests pass their own, so that they can count what a render builds.
/// - `theater`: the selected Theater crop, when applicable.
/// - `frame_cache`: the editor's last native MP4 frame, if available.
///
/// Returns RGB24 rows, or an empty vector when FFmpeg found no frame at that time. Fails with
/// `FFmpegFailed` when FFmpeg could not decode the frame.
#[allow(clippy::too_many_arguments)]
pub(crate) fn render(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    settings: &ConversionSettings,
    frame_time: TimeSpan,
    max_width_pixels: i32,
    cancellation_token: &CancellationToken,
    plan_cache: Option<&RemapPlanCache>,
    theater: Option<&TheaterPreview>,
    frame_cache: Option<&PreviewFrameCache>,
) -> Result<(i32, i32, Vec<u8>)> {
    let cache = plan_cache.unwrap_or_else(|| RemapPlanCache::for_previews());
    render_slots().run(
        || render_rgb(tools, source, settings, frame_time, max_width_pixels, Some(cache), cancellation_token, theater, true, frame_cache),
        cancellation_token,
    )?
}

/// The full-size picture of a still: width, height and RGB24 rows (empty when there is no frame).
pub(crate) fn render_still_rgb(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    settings: &ConversionSettings,
    cancellation_token: &CancellationToken,
) -> Result<(i32, i32, Vec<u8>)> {
    // Full-size output maps belong to this render. Keep them out of the
    // preview cache so occasional large exports don't retain gigabytes.
    render_slots().run(
        || {
            render_rgb(
                tools,
                source,
                settings,
                TimeSpan::ZERO,
                settings.output_width_pixels(),
                None,
                cancellation_token,
                None,
                false,
                None,
            )
        },
        cancellation_token,
    )?
}

/// (`theater` defaults to null and `single_view` to true in the C#.)
#[allow(clippy::too_many_arguments)]
fn render_rgb(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    settings: &ConversionSettings,
    frame_time: TimeSpan,
    max_width_pixels: i32,
    plan_cache: Option<&RemapPlanCache>,
    cancellation_token: &CancellationToken,
    theater: Option<&TheaterPreview>,
    single_view: bool,
    frame_cache: Option<&PreviewFrameCache>,
) -> Result<(i32, i32, Vec<u8>)> {
    let model = settings
        .lens_model
        .as_ref()
        .ok_or_else(|| Error::invalid_operation("Precise projection needs settings that carry a lens model."))?;

    let eye_size_pixels = filter_graph_builder::get_output_eye_size_pixels(settings, FilterGraphPurpose::preview(max_width_pixels)?);
    let geometry = match theater {
        Some(theater) => Some(theater.get_geometry(settings, max_width_pixels)?),
        None => None,
    };
    let mono = theater.is_some_and(TheaterPreview::mono);
    if let Some(mut picture) = Mp4Projection::try_create(source, settings, eye_size_pixels, geometry.as_ref(), mono, cancellation_token)? {
        let window = PreciseFrameWindow {
            frame_count: Some(1),
            ..PreciseFrameWindow::create(
                source.frame_rate,
                &TrimRange::new(Some(frame_time), None),
                source.video_time_base,
                source.video_start_time,
            )?
        };
        let decode = || {
            read_video_frame(
                tools,
                to_frame_bytes(picture.source_frame_bytes())?,
                &|target| r5c_mp4_source_preview::build_decode_arguments(source, &window, target),
                cancellation_token,
            )
        };
        let input = match frame_cache {
            Some(cache) => cache.get_or_decode(source, frame_time, &tools.ffmpeg_path, cancellation_token, decode)?,
            None => Arc::new(decode()?),
        };
        if input.is_empty() {
            return Ok((0, 0, Vec::new()));
        }

        let row_bytes = picture
            .width()
            .checked_mul(picture.height())
            .and_then(|pixels| pixels.checked_mul(png_encoder::BYTES_PER_PIXEL))
            .ok_or(Error::Overflow)?;
        let mut rows = vec![0_u8; row_bytes as usize];
        picture.render(&input, &mut rows, window.first_frame_index)?;
        return Ok((picture.width(), picture.height(), rows));
    }

    let (frame_width_pixels, frame_height_pixels) = precise_decode_size::get_decode_size_pixels(
        source,
        model,
        match &geometry {
            None => eye_size_pixels,
            Some(geometry) => theater_preview::decode_eye_size(geometry),
        },
    );

    let decoded_video = if cinema_raw_frame_source::is_cinema_raw(source) {
        None
    } else {
        let frame = decode_video_frame(tools, source, settings, frame_time, frame_width_pixels, frame_height_pixels, cancellation_token)?;
        if frame.is_empty() {
            return Ok((0, 0, Vec::new()));
        }
        Some(frame)
    };

    let source_frame = cinema_raw_frame_source::get_preview_frame_index(source, frame_time);
    let stabilization = match &settings.stabilization {
        Some(path) => Some(path.get_correction(source_frame)?),
        None => None,
    };
    let mask_stabilization = match &settings.stabilization {
        Some(path) => path.get_mask_correction(source_frame)?,
        None => None,
    };
    let plans: Vec<Arc<RemapPlan>> = match &geometry {
        Some(projection) => precise_remap_requests::build_theater_plans(
            settings,
            projection,
            mono,
            frame_width_pixels,
            frame_height_pixels,
            cancellation_token,
            plan_cache,
            stabilization,
            mask_stabilization,
        )?,
        None => precise_remap_requests::build_plans(
            settings,
            eye_size_pixels,
            frame_width_pixels,
            frame_height_pixels,
            |eye_request: &RemapEyeRequest| match plan_cache {
                Some(cache) => cache.get_or_build(eye_request, cancellation_token),
                None => Ok(Arc::new(remap_map_builder::build(eye_request, 0, cancellation_token)?)),
            },
            stabilization,
            mask_stabilization,
            single_view,
        )?,
    };

    let resampler = FrameResampler::new(&plans, PreciseFrameFormat::Rgb.black_levels(), 0, None)?;
    let decoded_frame = match decoded_video {
        Some(frame) => frame,
        None => {
            let mut raw = open_raw_session(source, Some(settings), frame_width_pixels, frame_height_pixels)?;
            #[cfg(feature = "gpu")]
            if raw.can_attempt_resident_projection() || raw.can_attempt_resident_projection_through_lut() {
                if let Some(mut projector) = resampler.try_create_gpu_rgb24_projector() {
                    let mut rows = vec![0_u8; resampler.output_frame_bytes() / 2];
                    let mut planar = None;
                    if raw.read_planar_or_project(
                        source_frame, || planar.get_or_insert_with(|| vec![0; resampler.source_frame_bytes()]), cancellation_token,
                        Some(&mut |input| projector.try_project_resident_rgb24(input, &mut rows)),
                    )? {
                        throw_if_cancellation_requested(cancellation_token)?;
                        return Ok((resampler.output_width_pixels(), resampler.output_height_pixels(), rows));
                    }
                    return remap_preview(&resampler, &planar.expect("host frame filled"), cancellation_token);
                }
            }
            let mut planar = cinema_raw_development_session::allocate_frame(frame_width_pixels, frame_height_pixels)?;
            raw.read_planar_frame(source_frame, &mut planar, cancellation_token)?;
            planar
        }
    };
    remap_preview(&resampler, &decoded_frame, cancellation_token)
}

fn remap_preview(resampler: &FrameResampler, decoded_frame: &[u8], cancellation_token: &CancellationToken) -> Result<(i32, i32, Vec<u8>)> {
    let mut remapped = vec![0_u8; resampler.output_frame_bytes()];
    resampler.resample(decoded_frame, &mut remapped)?;
    throw_if_cancellation_requested(cancellation_token)?;

    let rgb_rows = convert_planar_rgb16_to_rows8(&remapped, resampler.output_width_pixels(), resampler.output_height_pixels());
    Ok((resampler.output_width_pixels(), resampler.output_height_pixels(), rgb_rows))
}

/// A frame length as the `int` the C# passes on.
fn to_frame_bytes(bytes: usize) -> Result<i32> {
    i32::try_from(bytes).map_err(|_| Error::Overflow)
}

/// The projection of a supported R5 C MP4 clip from its own decoded frames: conversion to RGB in
/// this program, then RGB24 sampling through a coordinate map.
pub(crate) struct Mp4Projection {
    source: MediaInfo,
    settings: ConversionSettings,
    eye_size: i32,
    theater: Option<TheaterGeometry>,
    mono: bool,
    keep_even_rows_only: bool,
    converter: R5CMp4RgbConverter,
    view_assist: Option<&'static R5CMp4ViewAssist>,
    /// Also the `ParallelOptions.CancellationToken` of the C#.
    cancellation_token: CancellationToken,
    planar: Option<Vec<u8>>,
    rgb: Option<Vec<u8>>,
    map: Option<Arc<Vec<Rgb24PreviewSample>>>,
    map_rotation: Option<Rotation>,
    map_mask: Option<Rotation>,
    width: i32,
    height: i32,
}

impl Mp4Projection {
    pub(crate) fn width(&self) -> i32 {
        self.width
    }

    pub(crate) fn height(&self) -> i32 {
        self.height
    }

    /// `SourceFrameBytes` (an `int` in the C#).
    pub(crate) fn source_frame_bytes(&self) -> usize {
        self.converter.source_frame_bytes()
    }

    /// The projection, or `None` for a clip or a colour the converter does not take. Fails with
    /// [`Error::Overflow`] where the C# constructor's `checked` width does.
    pub(crate) fn try_create(
        source: &MediaInfo,
        settings: &ConversionSettings,
        eye_size: i32,
        theater: Option<&TheaterGeometry>,
        mono: bool,
        cancellation_token: &CancellationToken,
    ) -> Result<Option<Mp4Projection>> {
        let (converter, view_assist) = r5c_mp4_source_preview::try_create_converter(
            source,
            settings.lens_model.as_ref(),
            Some(&settings.color),
            cancellation_token,
        );
        let Some(converter) = converter else {
            return Ok(None);
        };

        Ok(Some(Mp4Projection::new(source, settings, eye_size, theater, mono, false, converter, view_assist, cancellation_token)?))
    }

    /// The C# constructor: a projection through a converter the caller made (the precise export
    /// chooses its own). Fails with [`Error::Overflow`] where the C# constructor's `checked`
    /// width does.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        source: &MediaInfo,
        settings: &ConversionSettings,
        eye_size: i32,
        theater: Option<&TheaterGeometry>,
        mono: bool,
        keep_even_rows_only: bool,
        converter: R5CMp4RgbConverter,
        view_assist: Option<&'static R5CMp4ViewAssist>,
        cancellation_token: &CancellationToken,
    ) -> Result<Mp4Projection> {
        let width = theater.map_or(eye_size, TheaterGeometry::width).checked_mul(if mono { 1 } else { 2 }).ok_or(Error::Overflow)?;
        // Half-height Stereo360 retains rows 0, 2, ... at their original latitudes.
        // Only the stored height changes. The mapper still needs the full eye size.
        let height = theater.map_or(eye_size, TheaterGeometry::height) / if keep_even_rows_only { 2 } else { 1 };
        Ok(Mp4Projection {
            source: source.clone(),
            settings: settings.clone(),
            eye_size,
            theater: theater.cloned(),
            mono,
            keep_even_rows_only,
            converter,
            view_assist,
            cancellation_token: cancellation_token.clone(),
            planar: None,
            rgb: None,
            map: None,
            map_rotation: None,
            map_mask: None,
            width,
            height,
        })
    }

    /// `TryOpenDevicePreview`: the in-process NVIDIA decode of this projection, when it can be
    /// used: not for a Theater or mono picture, not with stabilization, and not on a machine
    /// without NVDEC. An error is the cancellation or a failure of the map's build.
    pub(crate) fn try_open_device_preview(&mut self, window: &PreciseFrameWindow) -> Result<Option<NvdecMp4Preview>> {
        if self.theater.is_some() || self.mono || self.settings.stabilization.is_some() {
            return Ok(None);
        }

        let (source, width, height, view_assist) = (self.source.clone(), self.width, self.height, self.view_assist);
        let cancellation_token = self.cancellation_token.clone();
        let converter = PreviewConverter::from(&self.converter);
        NvdecMp4Preview::try_create(
            &source,
            window,
            width,
            height,
            converter,
            view_assist,
            || self.get_map(window.first_frame_index),
            &cancellation_token,
        )
    }

    fn get_map(&mut self, frame: i64) -> Result<Arc<Vec<Rgb24PreviewSample>>> {
        let correction = match &self.settings.stabilization {
            Some(path) => Some(path.get_correction(frame)?),
            None => None,
        };
        let mask = match &self.settings.stabilization {
            Some(path) => path.get_mask_correction(frame)?,
            None => None,
        };
        if let Some(map) = &self.map {
            if self.map_rotation == correction && self.map_mask == mask {
                return Ok(Arc::clone(map));
            }
        }

        let mut requests = precise_remap_requests::create(
            &self.settings,
            self.theater.as_ref().map_or(self.eye_size, TheaterGeometry::width),
            self.source.width,
            self.source.height,
            correction,
            mask,
            self.theater.is_none(),
        )?;
        if self.mono {
            requests.truncate(1);
        }

        // The shared preview cache holds full-height maps. Keep a reduced map local to this export.
        let map = if self.settings.stabilization.is_none() && !self.keep_even_rows_only {
            rgb24_preview_map::get_or_build(&requests, self.theater.as_ref(), &self.cancellation_token)?
        } else {
            Arc::new(rgb24_preview_map::build(
                &requests, self.theater.as_ref(), &self.cancellation_token, self.keep_even_rows_only, None, 0, None,
            )?)
        };
        self.map = Some(Arc::clone(&map));
        self.map_rotation = correction;
        self.map_mask = mask;
        Ok(map)
    }

    /// Projects one decoded frame (`input`, the clip's own pixel format) to packed RGB24 rows.
    pub(crate) fn render(&mut self, input: &[u8], output: &mut [u8], frame: i64) -> Result<()> {
        let samples = self.get_map(frame)?;
        let rgb_bytes = self.converter.destination_frame_bytes() / WORD_BYTES;
        let rgb = self.rgb.get_or_insert_with(|| vec![0_u8; rgb_bytes]);
        if self.view_assist.is_none() && self.converter.can_convert_packed_rgb24() {
            self.converter.convert_packed_rgb24(input, rgb)?;
        } else {
            let planar_bytes = self.converter.destination_frame_bytes();
            let planar = self.planar.get_or_insert_with(|| vec![0_u8; planar_bytes]);
            self.converter.convert(input, planar)?;
            if let Some(view_assist) = self.view_assist {
                view_assist.apply_in_place(planar, self.source.width, self.source.height, &self.cancellation_token, false)?;
            }

            r5c_mp4_source_preview::pack_rgb24(planar, rgb, self.source.width, self.source.height, &self.cancellation_token)?;
        }

        rgb24_preview_sampler::resample(
            rgb,
            self.source.width,
            self.source.height,
            &samples,
            self.width,
            output,
            &self.cancellation_token,
            true,
        )?;
        Ok(())
    }
}

/// Decodes one frame of an ordinary clip by FFmpeg as 16-bit planar RGB of the given size; empty
/// when FFmpeg found no frame at that time.
pub(crate) fn decode_video_frame(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    settings: &ConversionSettings,
    frame_time: TimeSpan,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    let frame_bytes = precise_frame_format::get_frame_bytes(frame_width_pixels, frame_height_pixels)?;

    let lut_path = lut_provider::get_lut_path(&settings.color)?;
    let lut_expects_full_range_code_values = lut_provider::expects_full_range_code_values(&settings.color);
    let build_arguments = |raw_video_target: &str| {
        build_decode_arguments(
            source,
            frame_time,
            frame_width_pixels,
            frame_height_pixels,
            lut_path.as_deref(),
            lut_expects_full_range_code_values,
            raw_video_target,
            lut_provider::shares_input_chroma_pairs(source, &settings.color),
            settings.lens_model.as_ref(),
        )
    };

    read_video_frame(tools, frame_bytes, &build_arguments, cancellation_token)
}

/// Runs the decode and returns the frame: `frame_bytes` bytes, or none when FFmpeg wrote nothing.
///
/// The C# hands `buildArguments` to the process layer, which calls it once it knows the output
/// target; an exception of the builder then leaves before FFmpeg starts. Here the builder is
/// tried first with a placeholder target for the same effect (its outcome does not depend on the
/// target's text).
fn read_video_frame(
    tools: &FFmpegToolPaths,
    frame_bytes: i32,
    build_arguments: &dyn Fn(&str) -> Result<Vec<String>>,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    let with_placeholder_target = build_arguments("pipe:1")?;
    let decoded = ffmpeg_process::run_and_capture_raw_video(
        &tools.ffmpeg_path,
        |target| build_arguments(target).unwrap_or(with_placeholder_target),
        frame_bytes,
        cancellation_token,
    )?;
    if decoded.exit_code != 0 {
        return Err(ffmpeg_errors::create("FFmpeg could not render the preview frame", decoded.exit_code, &decoded.standard_error));
    }

    if !decoded.standard_output.is_empty() && decoded.standard_output.len() as i64 != i64::from(frame_bytes) {
        return Err(ffmpeg_errors::failed(
            format!(
                "FFmpeg delivered {} bytes for the preview frame where {frame_bytes} were expected.",
                decoded.standard_output.len()
            ),
            decoded.exit_code,
            decoded.standard_error,
        ));
    }

    Ok(decoded.standard_output)
}

/// Arguments that decode one frame and write it as raw 16-bit planar RGB (`gbrp16le`) of the
/// given size to `raw_video_target` (`RawVideoOutputChannel::ffmpeg_target`): the export's
/// decoding command (`precise_decode_command`) for a single frame, without its frame timing step.
///
/// (`share_input_chroma_pairs` defaults to false and `lens_model` to null in the C#.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_decode_arguments(
    source: &MediaInfo,
    frame_time: TimeSpan,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    lut_path: Option<&str>,
    lut_expects_full_range_code_values: bool,
    raw_video_target: &str,
    share_input_chroma_pairs: bool,
    lens_model: Option<&FactoryLensModel>,
) -> Result<Vec<String>> {
    let conversion = build_video_conversion(
        source,
        lens_model,
        frame_width_pixels,
        frame_height_pixels,
        lut_path,
        lut_expects_full_range_code_values,
        share_input_chroma_pairs,
    )?;

    const SINGLE_FRAME: i64 = 1;
    // Still pictures have no timeline. An input seek drops the only JPEG frame.
    let seek_time = if frame_time < TimeSpan::ZERO { TimeSpan::ZERO } else { frame_time };
    precise_decode_command::build(
        source,
        if source.is_still_image { None } else { Some(seek_time) },
        None,
        &conversion,
        Some(SINGLE_FRAME),
        PreciseFrameFormat::Rgb.pixel_format_name(),
        raw_video_target,
        false,
    )
}

pub(crate) fn build_video_conversion(
    source: &MediaInfo,
    lens_model: Option<&FactoryLensModel>,
    width: i32,
    height: i32,
    lut_path: Option<&str>,
    lut_expects_full_range_code_values: bool,
    share_input_chroma_pairs: bool,
) -> Result<String> {
    Ok(preview_command_builder::get_source_filter_prefix(source, lens_model, None)?
        + &precise_decode_command::build_conversion_to_raw_frames(
            source,
            PreciseFrameFormat::Rgb,
            lut_path,
            lut_expects_full_range_code_values,
            width,
            height,
            share_input_chroma_pairs,
        )?)
}

/// Turns a raw `gbrp16le` frame (three planes in the order green, blue, red; 16 bits per sample)
/// into rows of 8-bit red, green, blue triples.
///
/// A 16-bit code v becomes round(v / 256), limited to 255: FFmpeg's 16-bit RGB is 8-bit RGB with
/// eight more bits behind the point, white being 255 x 256
/// (`precise_frame_format::RGB_WHITE_CODE`). Dividing by 257 instead, as for a 0..65535 scale,
/// made every preview half a step darker than the export (limited-range white came out as 254).
pub(crate) fn convert_planar_rgb16_to_rows8(planar_frame: &[u8], width_pixels: i32, height_pixels: i32) -> Vec<u8> {
    let mut rows = vec![0_u8; (width_pixels.wrapping_mul(height_pixels).wrapping_mul(png_encoder::BYTES_PER_PIXEL)) as usize];
    copy_planar_rgb16_to_rows8(planar_frame, &mut rows, width_pixels, height_pixels, false);
    rows
}

/// (`truncate` defaults to false in the C#.)
///
/// # Panics
/// When a buffer is shorter than the picture (the C# throws from its span slices).
pub(crate) fn copy_planar_rgb16_to_rows8(planar_frame: &[u8], rows: &mut [u8], width_pixels: i32, height_pixels: i32, truncate: bool) {
    let pixel_count = width_pixels.wrapping_mul(height_pixels) as usize;
    let plane_bytes = pixel_count * WORD_BYTES;
    let green = &planar_frame[..plane_bytes];
    let blue = &planar_frame[plane_bytes..2 * plane_bytes];
    let red = &planar_frame[2 * plane_bytes..3 * plane_bytes];
    let rows = &mut rows[..pixel_count * BYTES_PER_PIXEL];
    let code = |plane: &[u8], pixel: usize| u16::from_le_bytes([plane[pixel * WORD_BYTES], plane[pixel * WORD_BYTES + 1]]);

    if truncate {
        for (pixel, target) in rows.chunks_exact_mut(BYTES_PER_PIXEL).enumerate() {
            target[0] = (code(red, pixel) >> 8) as u8;
            target[1] = (code(green, pixel) >> 8) as u8;
            target[2] = (code(blue, pixel) >> 8) as u8;
        }
        return;
    }

    for (pixel, target) in rows.chunks_exact_mut(BYTES_PER_PIXEL).enumerate() {
        target[0] = to_eight_bits(code(red, pixel));
        target[1] = to_eight_bits(code(green, pixel));
        target[2] = to_eight_bits(code(blue, pixel));
    }
}

/// round(code / 256), at most 255; see [`convert_planar_rgb16_to_rows8`].
fn to_eight_bits(code16: u16) -> u8 {
    const CODES_PER_EIGHT_BIT_STEP: i32 = precise_frame_format::RGB_WHITE_CODE / u8::MAX as i32;
    const HALF: i32 = CODES_PER_EIGHT_BIT_STEP / 2;
    i32::from(u8::MAX).min((i32::from(code16) + HALF) / CODES_PER_EIGHT_BIT_STEP) as u8
}

/// One sensor preview, averaging the developed 16-bit samples before rounding to RGB24.
fn decode_raw_source_rows(
    source: &MediaInfo,
    settings: Option<&ConversionSettings>,
    time: TimeSpan,
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
) -> Result<Vec<u8>> {
    let mut raw = open_raw_session(source, settings, width, height)?;
    let frame_index = cinema_raw_frame_source::get_preview_frame_index(source, time);
    #[cfg(feature = "gpu")]
    if raw.can_attempt_native_preview()
        && doublefish_gpu::PreviewProjector::supports_sensor(source.width as usize, source.height as usize, width as usize, height as usize)
    {
        use super::cinema_raw_full_development_session::DevelopedOutput;
        use crate::gpu::ProjectionInput;
        let row_bytes = precise_frame_format::get_frame_bytes(width, height)? as usize / 2;
        let mut rows = Vec::new();
        let mut project = |input: ProjectionInput<'_>| {
            let ProjectionInput::Resident(rgb) = input else { return false };
            let Some(context) = crate::gpu::context() else { return false };
            let map = doublefish_gpu::PreviewMap::Sensor { width: width as usize, height: height as usize };
            let Ok(mut projector) = doublefish_gpu::PreviewProjector::new(context, source.width as usize, source.height as usize, map)
                else { return false };
            rows.resize(row_bytes, 0);
            projector.project(rgb, &mut rows).is_ok()
        };
        match raw.develop_native_preview(frame_index, (source.width, source.height), cancellation_token, None, None, &mut project)? {
            Some(DevelopedOutput::Projected) => {
                throw_if_cancellation_requested(cancellation_token)?;
                #[cfg(test)]
                sensor_preview_tests::PROJECTED.set(true);
                return Ok(rows);
            }
            Some(DevelopedOutput::Pixels(rgb)) => {
                let mut planar = cinema_raw_development_session::allocate_frame(width, height)?;
                cinema_raw_development_session::write_planar_frame(
                    rgb, source.width, source.height, &mut planar, width, height, None, cancellation_token,
                )?;
                rows.resize(row_bytes, 0);
                copy_planar_rgb16_to_rows8(&planar, &mut rows, width, height, false);
                return Ok(rows);
            }
            None => {}
        }
    }
    let mut planar = cinema_raw_development_session::allocate_frame(width, height)?;
    raw.read_planar_frame(frame_index, &mut planar, cancellation_token)?;
    Ok(convert_planar_rgb16_to_rows8(&planar, width, height))
}

fn open_raw_session(source: &MediaInfo, settings: Option<&ConversionSettings>, width: i32, height: i32) -> Result<CinemaRawDevelopmentSession> {
    let development = settings.and_then(|settings| settings.raw_development.clone()).unwrap_or_default();
    let color = settings.map_or_else(crate::api::ColorTransform::none, |settings| settings.color.clone());
    let mut raw = CinemaRawDevelopmentSession::new(
        source,
        &development,
        &color,
        width,
        height,
        true,
        settings.and_then(|settings| settings.lens_model.as_ref()),
        None,
        false,
    )?;
    raw.use_rendering_calibration = true;
    Ok(raw)
}

#[cfg(all(test, feature = "gpu"))]
mod sensor_preview_tests {
    use super::*;
    use crate::ffmpeg::media_probe;
    use crate::gpu::ProcessorScope;
    use crate::sink::tests::sink_test_support;

    thread_local!(pub(super) static PROJECTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) });

    #[test]
    fn unprojected_raw_still_matches_the_cpu_png_at_an_odd_width() {
        let Ok(path) = std::env::var("DOUBLEFISH_TEST_R5C_CLIP") else { return };
        let _device = sink_test_support::gpu();
        if crate::gpu::context().is_none() { return; }
        let token = CancellationToken::none();
        let source = media_probe::probe(&path, &token).unwrap();
        let render = |cpu| {
            let _selection = ProcessorScope::new(cpu);
            PROJECTED.set(false);
            let (width, height, rows) = render_raw_source(&source, None, TimeSpan::ZERO, 901, &token).unwrap();
            assert_eq!(PROJECTED.get(), !cpu);
            encode_png(width, height, &rows).unwrap()
        };
        assert!(render(true) == render(false), "CPU and resident GPU sensor PNG differ");
    }
}
