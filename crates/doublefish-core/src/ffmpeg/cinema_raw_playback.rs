//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawPlayback.cs (the class is `DoubleFish.Core.Api.CinemaRawPlayback`).
//!
//! Indexed RGB24 preview frames from one persistent Cinema RAW Light development session. Call
//! [`CinemaRawPlayback::render`] sequentially. Copy its pixels before requesting another frame.
//!
//! The C# class guards against two renders at once and against disposal during a render with a
//! lock and two flags (`InvalidOperationException`, `ObjectDisposedException`); here every render
//! takes `&mut self`, so the compiler rules both out, and dropping the value is `Dispose`. The C#
//! renders on a thread-pool thread and returns a task; here the call blocks.
//!
//! Eligible projected previews sample the RAW developer's RGB16 buffer and read the final RGB24 display frame.

use std::sync::Arc;

use doublefish_crx::CrxScale;

use crate::api::{
    BuiltInColorTransform, CalibrationSource, CinemaRawPreviewScale, ColorTransformKind, ConversionSettings, FactoryLensModel,
    LensMaskMode, MediaInfo, ProjectionMode, RawColorSpace, RawDevelopmentSettings, RawGamma, RawWhiteBalanceMode, Rotation,
    TheaterCrop, VideoOutputLayout,
};
use crate::calibration::factory_lens_defaults;
use crate::color::raw_profile_lut::RawProfileLut;
use crate::projection::filter_graph_builder;
use crate::projection::filter_graph_purpose::FilterGraphPurpose;
#[cfg(feature = "gpu")]
use crate::remap::RemapEyeMapper;
use crate::remap::{
    precise_remap_requests, rgb24_preview_map, rgb24_preview_sampler, FrameResampler, NativeFisheyePreview, RemapEyeRequest,
    RemapPlanCache, Rgb24PreviewSample, TheaterGeometry,
};
use crate::{CancellationToken, TimeSpan};

use super::cinema_raw_development_session::CinemaRawDevelopmentSession;
use super::cinema_raw_frame_source;
use super::cinema_raw_full_development_session::{self, CinemaRawFullDevelopmentSession, TryOpenOptions};
use super::precise_decode_size;
use super::precise_frame_format::{self, PreciseFrameFormat};
use super::precise_preview;
use super::theater_preview::{self, TheaterPreview};
use super::{throw_if_cancellation_requested, Error, Result};

/// `Func<long, TimeSpan, long?> predictNextFrame`: the frame the player expects to show after the
/// given one, given how long the rest of this frame's work is expected to take.
pub type PredictNextPlaybackFrame<'callback> = &'callback mut dyn FnMut(i64, TimeSpan) -> Option<i64>;

/// The buffers of a render, kept between frames.
#[derive(Default)]
struct Buffers {
    decoded: Option<Vec<u8>>,
    remapped: Option<Vec<u8>>,
    reference_source_rgb: Option<Vec<u8>>,
}

/// Indexed RGB24 preview frames from one persistent Cinema RAW Light development session.
pub struct CinemaRawPlayback {
    source: MediaInfo,
    settings: ConversionSettings,
    development: CinemaRawDevelopmentSession,
    decode_width: i32,
    decode_height: i32,
    output_eye_size: i32,
    theater_geometry: Option<TheaterGeometry>,
    mono_theater: bool,
    decoded_bytes: i32,
    buffers: Buffers,
    rgb: Vec<u8>,
    rgb_length: usize,
    native_fisheye_packing: bool,
    fixed_quarter_projection: bool,
    use_native_paused_projection: bool,
    sequential_quarter_projection: bool,
    native_fisheye_viewer: Option<NativeFisheyePreview>,
    use_playback_prefetch: bool,
    try_resident_projection: bool,
    #[cfg(feature = "gpu")]
    resident_projector: Option<crate::remap::GpuRgbProjector>,
    /// The rotations of the picture and of the mask whose map the device built for `resident_projector`.
    /// `resampler` can then be the one of an earlier frame (`last_stabilization`).
    #[cfg(feature = "gpu")]
    device_map: Option<(Option<Rotation>, Option<Rotation>)>,
    #[cfg(feature = "gpu")]
    native_projector: Option<doublefish_gpu::PreviewProjector<'static>>,
    #[cfg(all(test, feature = "gpu"))]
    native_device_frames: i64,
    /// Makes the projection of this frame fail as a lost device does.
    #[cfg(all(test, feature = "gpu"))]
    pub(super) fail_projection_at_frame: Option<i64>,
    #[cfg(feature = "gpu")]
    device_tail_seconds: f64,
    rgb24_preview_map: Option<Arc<Vec<Rgb24PreviewSample>>>,
    resampler: Option<FrameResampler>,
    last_stabilization: Option<Rotation>,
    last_mask_stabilization: Option<Rotation>,
    width: i32,
    height: i32,
    fisheye: bool,
}

/// The optional arguments of `OpenCore`; the `Default` has the C# defaults.
#[derive(Clone, Copy, Default)]
struct OpenCoreOptions {
    fixed_quarter_projection: bool,
    theater: Option<TheaterPreview>,
    end_of_frames_in_order: Option<i64>,
    use_parallel_full_decode: bool,
    native_fisheye_viewer: bool,
    use_installed_paused_optics: bool,
}

/// `CudaRawSensorPreview.Supports`: the sizes of the reduced sensor view the device renders.
fn cuda_raw_sensor_preview_supports(source_width: i32, source_height: i32, width: i32, height: i32) -> bool {
    (source_width, source_height) == (8192, 4320) && matches!((width, height), (640, 338) | (1000, 527) | (1600, 844))
}

fn is_rf52mm_dual_fisheye(lens: &FactoryLensModel) -> bool {
    factory_lens_defaults::find_by_lens_name(Some(&lens.lens_name)) == Some(factory_lens_defaults::rf_52mm_dual_fisheye())
}

fn is_r5c_full_frame_12_bit(source: &MediaInfo) -> bool {
    source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
}

impl CinemaRawPlayback {
    /// Width of the native Quarter projected raster for the supported 8K R5 C clip format.
    pub const FIXED_QUARTER_PROJECTION_WIDTH: i32 = 2048;

    /// `CinemaRawFrameSource.GetPreviewFrameIndex(source, time)`: the frame a render at `time`
    /// shows. A public door for the desktop app's playback loop (the C# app sees the internal).
    pub fn preview_frame_index(source: &MediaInfo, time: TimeSpan) -> i64 {
        cinema_raw_frame_source::get_preview_frame_index(source, time)
    }

    #[allow(clippy::too_many_arguments)]
    fn new(
        source: &MediaInfo,
        settings: ConversionSettings,
        width: i32,
        fisheye: bool,
        processing_scale: Option<CinemaRawPreviewScale>,
        optical_lens: Option<&FactoryLensModel>,
        options: OpenCoreOptions,
    ) -> Result<CinemaRawPlayback> {
        let OpenCoreOptions {
            fixed_quarter_projection,
            theater,
            end_of_frames_in_order,
            use_parallel_full_decode,
            native_fisheye_viewer: use_native_fisheye_viewer,
            use_installed_paused_optics,
        } = options;
        let sequential_quarter_projection = fixed_quarter_projection && end_of_frames_in_order.is_some();
        let raw_settings = settings.raw_development.clone().unwrap_or_default();
        let decode_scale = processing_scale.map(|requested| Self::select_decode_scale(source, &raw_settings, requested));
        let no_color = settings.color.kind == ColorTransformKind::None;
        let lens_for_optics = optical_lens.or(settings.lens_model.as_ref());
        let use_native_paused_projection = use_installed_paused_optics
            && is_r5c_full_frame_12_bit(source)
            && lens_for_optics.is_some_and(|lens| {
                lens.source == CalibrationSource::ClipMetadata
                    && !lens.has_reference_parallax_correction
                    && source.is_r5c_dual_fisheye(Some(lens))
            })
            && (!settings.is_single_fisheye && settings.stabilization.is_none() && settings.lens_mask == LensMaskMode::Feathered && no_color)
            && settings.horizon == Rotation::NONE
            && (!raw_settings.quick_development
                && raw_settings.correct_peripheral_illumination
                && raw_settings.correct_chromatic_aberration
                && raw_settings.noise_reduction == 0)
            && !(raw_settings.sharpness_enabled && raw_settings.sharpness_strength > 0)
            && matches!(
                (raw_settings.color_space, raw_settings.gamma),
                (RawColorSpace::Bt709, RawGamma::Bt709) | (RawColorSpace::Bt2020, RawGamma::Hlg)
            )
            && RawProfileLut::for_r5c_output(raw_settings.color_space, raw_settings.gamma, true)?.uses_installed_data();
        let resident_color =
            if raw_settings.quick_development { no_color } else { supports_resident_hq_projection(source, &settings, &raw_settings) };
        let can_render_fisheye = use_native_fisheye_viewer && use_parallel_full_decode && !raw_settings.quick_development && no_color;
        let raster_width = source.width / decode_scale.unwrap_or(CrxScale::Full) as i32;
        let raster_height = source.height / decode_scale.unwrap_or(CrxScale::Full) as i32;
        let lens_model = || {
            settings.lens_model.as_ref().ok_or_else(|| Error::invalid_operation("Cinema RAW playback needs settings that carry a lens model."))
        };

        let mut native_fisheye_viewer = None;
        let mut theater_geometry = None;
        let mut mono_theater = false;
        let mut output_eye_size = 0;
        let (decode_width, decode_height, picture_width, picture_height) = if use_native_fisheye_viewer {
            let viewer = NativeFisheyePreview::new(raster_width, raster_height, lens_model()?, width);
            let picture = (viewer.width(), viewer.height());
            native_fisheye_viewer = Some(viewer);
            (raster_width, raster_height, picture.0, picture.1)
        } else if fisheye {
            let decode_width = width.min(raster_width);
            let decode_height =
                1.max((f64::from(decode_width) * f64::from(raster_height) / f64::from(raster_width)).round_ties_even() as i32);
            (decode_width, decode_height, decode_width, decode_height)
        } else {
            theater_geometry = match &theater {
                Some(theater) => Some(theater.get_geometry(&settings, width)?),
                None => None,
            };
            mono_theater = theater.is_some_and(|theater| theater.mono());
            output_eye_size = match &theater_geometry {
                Some(geometry) => geometry.width(),
                None if fixed_quarter_projection => Self::FIXED_QUARTER_PROJECTION_WIDTH / 2,
                None => filter_graph_builder::get_output_eye_size_pixels(&settings, FilterGraphPurpose::preview(width)?),
            };
            let picture_height = theater_geometry.as_ref().map_or(output_eye_size, TheaterGeometry::height);
            let picture_width = if mono_theater || (theater.is_none() && settings.is_single_fisheye) {
                output_eye_size
            } else {
                output_eye_size.checked_mul(2).ok_or(Error::Overflow)?
            };
            let (decode_width, decode_height) = if decode_scale.is_some() {
                (raster_width, raster_height)
            } else {
                precise_decode_size::get_decode_size_pixels(
                    source,
                    lens_model()?,
                    match &theater_geometry {
                        None => output_eye_size,
                        Some(geometry) => theater_preview::decode_eye_size(geometry),
                    },
                )
            };
            (decode_width, decode_height, picture_width, picture_height)
        };

        let can_reduce_sensor_view = fisheye
            && !use_native_fisheye_viewer
            && use_parallel_full_decode
            && processing_scale == Some(CinemaRawPreviewScale::Full)
            && !raw_settings.quick_development
            && no_color
            && cuda_raw_sensor_preview_supports(source.width, source.height, picture_width, picture_height);
        let try_resident_projection = (!fisheye || can_render_fisheye || can_reduce_sensor_view)
            && !fixed_quarter_projection
            && theater.is_none()
            && decode_scale == Some(CrxScale::Full)
            && (settings.projection == ProjectionMode::Precise && settings.stabilization.is_none())
            && raw_settings.color_space == RawColorSpace::CinemaGamut
            && resident_color
            && cinema_raw_full_development_session::can_consider(source, &raw_settings);
        let rgb_length = 3_i32.checked_mul(picture_width).and_then(|bytes| bytes.checked_mul(picture_height)).ok_or(Error::Overflow)?;
        let decoded_bytes = precise_frame_format::get_frame_bytes(decode_width, decode_height)?;
        // Native RAW previews deliver the high byte of every channel at the processing resolution.
        let recorded_rf52mm = settings
            .lens_model
            .as_ref()
            .is_some_and(|lens| lens.source == CalibrationSource::ClipMetadata && is_rf52mm_dual_fisheye(lens));
        let native_fisheye_packing = fisheye
            && decode_width == raster_width
            && decode_height == raster_height
            && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
            && no_color
            && recorded_rf52mm;
        // Not in the C#, which reads ahead only for a still projection without a look: a full-quality
        // projection also does it with a stabilization path or a look. The path only changes the map
        // and the look is one more stage on the device.
        let projects_developed_frames = try_resident_projection
            || (!fisheye
                && theater.is_none()
                && !raw_settings.quick_development
                && decode_scale == Some(CrxScale::Full)
                && settings.projection == ProjectionMode::Precise
                && cinema_raw_full_development_session::can_consider(source, &raw_settings));
        let use_finest_bands = use_parallel_full_decode
            && projects_developed_frames
            && processing_scale == Some(CinemaRawPreviewScale::Full)
            && end_of_frames_in_order.is_none()
            && is_r5c_full_frame_12_bit(source)
            && recorded_rf52mm;
        let use_playback_prefetch = use_finest_bands
            && (!raw_settings.quick_development && raw_settings.white_balance == RawWhiteBalanceMode::ShootingSettings)
            && std::thread::available_parallelism().map_or(1, |count| count.get()) >= 12;
        let mut development = CinemaRawDevelopmentSession::new(
            source,
            &raw_settings,
            &settings.color,
            decode_width,
            decode_height,
            false,
            lens_for_optics,
            decode_scale,
            false,
        )?;
        development.end_of_frames_in_order = end_of_frames_in_order;
        development.use_rendering_calibration = true;
        development.use_installed_paused_optics = use_installed_paused_optics;
        development.use_parallel_finest_bands = use_finest_bands;
        #[cfg(feature = "gpu")]
        let try_resident_projection = if fisheye && native_fisheye_viewer.is_none() && !native_fisheye_packing {
            let (w, h) = development.resident_raster_size();
            development.can_attempt_native_preview() && doublefish_gpu::PreviewProjector::supports_sensor(
                w as usize, h as usize, picture_width as usize, picture_height as usize)
        } else {
            (!fisheye || native_fisheye_packing)
                && (development.can_attempt_resident_projection()
                    || (!fixed_quarter_projection && development.can_attempt_resident_projection_through_lut()))
        };
        #[cfg(not(feature = "gpu"))]
        let try_resident_projection = false;
        Ok(CinemaRawPlayback {
            source: source.clone(),
            settings,
            development,
            decode_width,
            decode_height,
            output_eye_size,
            theater_geometry,
            mono_theater,
            decoded_bytes,
            buffers: Buffers::default(),
            rgb: Vec::new(),
            rgb_length: rgb_length as usize,
            native_fisheye_packing,
            fixed_quarter_projection,
            use_native_paused_projection,
            sequential_quarter_projection,
            native_fisheye_viewer,
            use_playback_prefetch,
            try_resident_projection,
            #[cfg(feature = "gpu")]
            resident_projector: None,
            #[cfg(feature = "gpu")]
            device_map: None,
            #[cfg(feature = "gpu")]
            native_projector: None,
            #[cfg(all(test, feature = "gpu"))]
            native_device_frames: 0,
            #[cfg(all(test, feature = "gpu"))]
            fail_projection_at_frame: None,
            #[cfg(feature = "gpu")]
            device_tail_seconds: 0.010,
            rgb24_preview_map: None,
            resampler: None,
            last_stabilization: None,
            last_mask_stabilization: None,
            width: picture_width,
            height: picture_height,
            fisheye,
        })
    }

    /// Width of the RGB24 preview in pixels.
    pub fn width(&self) -> i32 {
        self.width
    }

    /// Height of the RGB24 preview in pixels.
    pub fn height(&self) -> i32 {
        self.height
    }

    /// Whether this session displays the original fisheye view.
    pub fn fisheye(&self) -> bool {
        self.fisheye
    }

    #[cfg(all(test, feature = "gpu"))]
    pub(crate) fn resident_projected_frames(&self) -> i64 {
        self.native_device_frames + self.resident_projector.as_ref().map_or(0, |p| p.projected_frames())
    }

    #[cfg(all(windows, test, feature = "gpu"))]
    pub(crate) fn resident_paused_band_frame_count(&self) -> Option<i64> {
        self.use_native_paused_projection.then_some(self.native_device_frames)
    }

    pub fn has_two_frame_lookahead(&self) -> bool {
        self.try_resident_projection && self.development.has_two_frame_lookahead()
    }

    // Call after the last indexed render has returned, before releasing the session on the UI thread.
    pub fn discard_playback_prefetch(&mut self) -> Result<()> {
        self.development.discard_playback_prefetch()
    }

    /// Opens a session with fixed preview size, projection, and development settings.
    pub fn open(source: &MediaInfo, settings: &ConversionSettings, max_width_pixels: i32, fisheye: bool) -> Result<CinemaRawPlayback> {
        Self::open_core(source, settings, max_width_pixels, fisheye, None, None, OpenCoreOptions::default())
    }

    /// Opens a session with a processing scale independent of the displayed size. Half and quarter
    /// processing require Quick Development. The optical model can stay in effect while the
    /// projected parallax correction is toggled. (`optical_lens` defaults to null in the C#.)
    pub fn open_at_scale(
        source: &MediaInfo,
        settings: &ConversionSettings,
        max_width_pixels: i32,
        fisheye: bool,
        processing_scale: CinemaRawPreviewScale,
        optical_lens: Option<&FactoryLensModel>,
    ) -> Result<CinemaRawPlayback> {
        Self::open_core(source, settings, max_width_pixels, fisheye, Some(processing_scale), optical_lens, OpenCoreOptions::default())
    }

    pub fn open_for_playback(
        source: &MediaInfo,
        settings: &ConversionSettings,
        max_width_pixels: i32,
        fisheye: bool,
        processing_scale: CinemaRawPreviewScale,
        optical_lens: Option<&FactoryLensModel>,
    ) -> Result<CinemaRawPlayback> {
        Self::open_core(
            source,
            settings,
            max_width_pixels,
            fisheye,
            Some(processing_scale),
            optical_lens,
            OpenCoreOptions { use_parallel_full_decode: true, ..OpenCoreOptions::default() },
        )
    }

    pub(crate) fn open_for_native_precise_pause(
        source: &MediaInfo,
        settings: &ConversionSettings,
        width: i32,
        optical_lens: Option<&FactoryLensModel>,
    ) -> Result<CinemaRawPlayback> {
        Self::open_core(
            source,
            settings,
            width,
            false,
            Some(CinemaRawPreviewScale::Full),
            optical_lens,
            OpenCoreOptions {
                use_installed_paused_optics: width == 8192
                    && settings.projection == ProjectionMode::Precise
                    && settings.output_eye_size_pixels == 4096,
                ..OpenCoreOptions::default()
            },
        )
    }

    /// (`for_playback` defaults to false in the C#.)
    pub fn open_native_fisheye_viewer(
        source: &MediaInfo,
        settings: &ConversionSettings,
        width: i32,
        processing_scale: CinemaRawPreviewScale,
        optical_lens: Option<&FactoryLensModel>,
        for_playback: bool,
    ) -> Result<CinemaRawPlayback> {
        if !NativeFisheyePreview::supports_raw(source, settings.lens_model.as_ref()) {
            return Err(Error::not_supported(
                "This fisheye preview needs calibrated 8K 12-bit footage from an EOS R5 C with the RF 5.2mm lens.",
            ));
        }

        Self::open_core(
            source,
            settings,
            width,
            true,
            Some(processing_scale),
            optical_lens,
            OpenCoreOptions { use_parallel_full_decode: for_playback, native_fisheye_viewer: true, ..OpenCoreOptions::default() },
        )
    }

    /// Opens the selected Theater crop with an independent RAW processing scale. (`optical_lens`
    /// defaults to null in the C#.)
    pub fn open_theater(
        source: &MediaInfo,
        settings: &ConversionSettings,
        max_width_pixels: i32,
        layout: VideoOutputLayout,
        crop: TheaterCrop,
        processing_scale: CinemaRawPreviewScale,
        optical_lens: Option<&FactoryLensModel>,
    ) -> Result<CinemaRawPlayback> {
        Self::open_core(
            source,
            settings,
            max_width_pixels,
            false,
            Some(processing_scale),
            optical_lens,
            OpenCoreOptions { theater: Some(TheaterPreview::new(layout, crop)), ..OpenCoreOptions::default() },
        )
    }

    /// Opens the calibrated R5 C and RF 5.2mm Quarter preview at its fixed 2048x1024 projection size.
    /// Lens mask, saved parallax and RAW optics are independent, and the resulting RGB24 frame is
    /// ready for presentation. (`optical_lens` defaults to null in the C#.)
    pub fn open_fixed_quarter_projection(
        source: &MediaInfo,
        settings: &ConversionSettings,
        optical_lens: Option<&FactoryLensModel>,
    ) -> Result<CinemaRawPlayback> {
        Self::open_fixed_quarter_projection_in_order(source, settings, optical_lens, None)
    }

    /// `OpenFixedQuarterProjection(source, settings, opticalLens, endOfFramesInOrder)`.
    pub fn open_fixed_quarter_projection_in_order(
        source: &MediaInfo,
        settings: &ConversionSettings,
        optical_lens: Option<&FactoryLensModel>,
        end_of_frames_in_order: Option<i64>,
    ) -> Result<CinemaRawPlayback> {
        if !supports_fixed_quarter_settings(source, settings) {
            return Err(Error::not_supported("Quarter-resolution projection needs calibrated 8K R5 C footage from the RF 5.2mm lens. Use Quick development and Precise projection with horizon and stabilization adjustments off."));
        }

        Self::open_core(
            source,
            settings,
            Self::FIXED_QUARTER_PROJECTION_WIDTH,
            false,
            Some(CinemaRawPreviewScale::Quarter),
            optical_lens,
            OpenCoreOptions { fixed_quarter_projection: true, end_of_frames_in_order, ..OpenCoreOptions::default() },
        )
    }

    /// Checks the settings and the clip's camera calibration for the fixed Quarter projection.
    /// (`optical_lens` defaults to null in the C#.)
    pub fn can_open_fixed_quarter_projection(
        source: &MediaInfo,
        settings: &ConversionSettings,
        optical_lens: Option<&FactoryLensModel>,
        cancellation_token: &CancellationToken,
    ) -> Result<bool> {
        if !supports_fixed_quarter_settings(source, settings) || settings.validate(Some(source)).iter().any(|problem| problem.is_error()) {
            return Ok(false);
        }

        let Some(raw_development) = settings.raw_development.as_ref() else {
            return Ok(false);
        };
        let session = CinemaRawFullDevelopmentSession::try_open(
            source,
            raw_development,
            cancellation_token,
            TryOpenOptions {
                lens: optical_lens.or(settings.lens_model.as_ref()),
                processing_scale: CrxScale::Quarter,
                ..TryOpenOptions::default()
            },
        )?;
        Ok(session.is_some_and(|session| session.width() == Self::FIXED_QUARTER_PROJECTION_WIDTH && session.height() == 1080))
    }

    fn open_core(
        source: &MediaInfo,
        settings: &ConversionSettings,
        max_width_pixels: i32,
        fisheye: bool,
        processing_scale: Option<CinemaRawPreviewScale>,
        optical_lens: Option<&FactoryLensModel>,
        options: OpenCoreOptions,
    ) -> Result<CinemaRawPlayback> {
        crate::api::Error::throw_if_less_than(max_width_pixels, 2, "maxWidthPixels")?;
        if !cinema_raw_frame_source::is_cinema_raw(source) {
            return Err(Error::argument("Cinema RAW playback requires a CRM source.", "source"));
        }

        let settings = match &options.theater {
            Some(preview) => preview.prepare(source, settings)?,
            None => settings.clone(),
        };
        crate::api::Error::throw_if_any_error(&settings.validate(Some(source)))?;
        CinemaRawPlayback::new(source, settings, max_width_pixels, fisheye, processing_scale, optical_lens, options)
    }

    /// `CinemaRawPlayback.SelectDecodeScale`. (The C# rejects an undefined scale value; a Rust enum
    /// holds none.)
    pub(crate) fn select_decode_scale(
        source: &MediaInfo,
        settings: &RawDevelopmentSettings,
        processing_scale: CinemaRawPreviewScale,
    ) -> CrxScale {
        let divisor = processing_scale as i32;
        if settings.quick_development && source.width % divisor == 0 && source.height % divisor == 0 {
            CrxScale::from_divisor(divisor).unwrap_or(CrxScale::Full)
        } else {
            CrxScale::Full
        }
    }

    /// Renders a source frame by time into reusable, tightly packed RGB24 pixels.
    pub fn render(&mut self, time: TimeSpan, cancellation_token: &CancellationToken) -> Result<&[u8]> {
        self.render_into_own(time, None, cancellation_token, None)
    }

    /// A one-shot paused render gives its complete output buffer to the caller.
    pub(crate) fn render_once(mut self, time: TimeSpan, cancellation_token: &CancellationToken) -> Result<(i32, i32, Vec<u8>)> {
        self.render(time, cancellation_token)?;
        Ok((self.width, self.height, std::mem::take(&mut self.rgb)))
    }

    /// `RenderForPlaybackAsync`; `end_frame_exclusive` is null in the C# overload without it.
    pub fn render_for_playback(
        &mut self,
        time: TimeSpan,
        predict_next_frame: PredictNextPlaybackFrame<'_>,
        cancellation_token: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<&[u8]> {
        let predict = if self.use_playback_prefetch { Some(predict_next_frame) } else { None };
        self.render_into_own(time, predict, cancellation_token, end_frame_exclusive)
    }

    // The presenter owns this array until its synchronous bitmap write returns.
    pub fn render_for_playback_into(
        &mut self,
        time: TimeSpan,
        destination: &mut [u8],
        predict_next_frame: PredictNextPlaybackFrame<'_>,
        cancellation_token: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<()> {
        if destination.len() != self.rgb_length {
            return Err(Error::argument("A caller-owned frame must hold the complete RGB24 picture.", "destination"));
        }

        let predict = if self.use_playback_prefetch { Some(predict_next_frame) } else { None };
        self.render_core(time, destination, predict, cancellation_token, end_frame_exclusive)
    }

    fn render_into_own(
        &mut self,
        time: TimeSpan,
        predict_next_frame: Option<PredictNextPlaybackFrame<'_>>,
        cancellation_token: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<&[u8]> {
        let mut rgb = std::mem::take(&mut self.rgb);
        rgb.resize(self.rgb_length, 0);
        let outcome = self.render_core(time, &mut rgb, predict_next_frame, cancellation_token, end_frame_exclusive);
        self.rgb = rgb;
        outcome?;
        Ok(&self.rgb)
    }

    /// `RenderCoreAsync`.
    fn render_core(
        &mut self,
        time: TimeSpan,
        destination: &mut [u8],
        predict_next_frame: Option<PredictNextPlaybackFrame<'_>>,
        cancellation_token: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<()> {
        // Task.Run(..., cancellationToken): a cancelled token never starts the render.
        let mut buffers = std::mem::take(&mut self.buffers);
        let outcome = throw_if_cancellation_requested(cancellation_token).and_then(|()| {
            self.render_frame(time, destination, &mut buffers, predict_next_frame, cancellation_token, end_frame_exclusive)?;
            // Both the paused and streaming RAW renderers finish here, including GPU frames.
            if let Some(correction) = self.settings.projected_eye_match(self.fisheye || self.mono_theater) {
                correction.apply_stereo_rgb24(destination, self.width as usize);
            }
            Ok(())
        });
        self.buffers = buffers;
        match outcome {
            Err(Error::Cancelled) if cancellation_token.is_cancellation_requested() => {
                self.development.discard_playback_prefetch()?;
                Err(Error::Cancelled)
            }
            other => other,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_frame(
        &mut self,
        time: TimeSpan,
        destination: &mut [u8],
        buffers: &mut Buffers,
        predict_next_frame: Option<PredictNextPlaybackFrame<'_>>,
        cancellation_token: &CancellationToken,
        end_frame_exclusive: Option<i64>,
    ) -> Result<()> {
        let frame = cinema_raw_frame_source::get_preview_frame_index(&self.source, time);
        #[cfg(feature = "gpu")]
        let mut predict_next_frame = predict_next_frame;
        #[cfg(feature = "gpu")]
        if self.use_native_paused_projection && self.try_resident_projection
            && self.render_installed_pause_on_device(frame, destination, buffers, cancellation_token)? {
            return Ok(());
        }
        #[cfg(feature = "gpu")]
        if (self.fisheye || self.fixed_quarter_projection) && self.try_resident_projection
            && self.render_native_on_device(frame, destination, buffers, predict_next_frame.take(), end_frame_exclusive, cancellation_token)? {
            return Ok(());
        }
        let decoded_bytes = self.decoded_bytes as usize;
        let reference_bytes =
            self.decode_width.checked_mul(self.decode_height).and_then(|pixels| pixels.checked_mul(3)).ok_or(Error::Overflow)? as usize;
        if self.fixed_quarter_projection || self.use_native_paused_projection {
            let reference_source_rgb = buffers.reference_source_rgb.get_or_insert_with(|| vec![0_u8; reference_bytes]);
            let decoded = buffers.decoded.get_or_insert_with(|| vec![0_u8; decoded_bytes]);
            if self.development.try_read_calibrated_preview_rgb24(frame, reference_source_rgb, decoded, cancellation_token)? {
                if self.use_native_paused_projection {
                    self.render_native_paused_projection(reference_source_rgb, destination, cancellation_token)?;
                } else {
                    self.prepare_quarter_map(cancellation_token)?;
                    rgb24_preview_sampler::resample(
                        reference_source_rgb,
                        self.decode_width,
                        self.decode_height,
                        self.rgb24_preview_map.as_deref().expect("the map was built above"),
                        self.width,
                        destination,
                        cancellation_token,
                        self.sequential_quarter_projection,
                    )?;
                }

                return Ok(());
            }

            if self.fixed_quarter_projection {
                return Err(Error::invalid_data("Couldn\u{2019}t render this RAW frame at quarter resolution."));
            }
        }

        if self.native_fisheye_viewer.is_none() {
            return self.render_packed(frame, destination, buffers, cancellation_token, predict_next_frame, end_frame_exclusive);
        }

        let mut packed = buffers.reference_source_rgb.take().unwrap_or_else(|| vec![0_u8; reference_bytes]);
        let outcome = self.render_packed(frame, &mut packed, buffers, cancellation_token, None, None).and_then(|()| match &self.native_fisheye_viewer {
            Some(viewer) => Ok(viewer.render(&packed, destination, cancellation_token)?),
            None => Ok(()),
        });
        buffers.reference_source_rgb = Some(packed);
        outcome
    }

    /// Paused renders open a session per frame. Share the static geometry across sessions and
    /// keep a reference during playback so subsequent frames need no cache lookup.
    fn prepare_quarter_map(&mut self, token: &CancellationToken) -> Result<()> {
        if self.rgb24_preview_map.is_none() {
            let requests = precise_remap_requests::create(
                &self.settings, self.output_eye_size, self.decode_width, self.decode_height, None, None, true,
            )?;
            self.rgb24_preview_map = Some(rgb24_preview_map::get_or_build(&requests, None, token)?);
        }
        Ok(())
    }

    /// Fisheye truncates before sampling, while the sensor view averages full 16-bit values.
    #[cfg(feature = "gpu")]
    fn render_native_on_device(
        &mut self, frame: i64, destination: &mut [u8], buffers: &mut Buffers, mut predict: Option<PredictNextPlaybackFrame<'_>>,
        end: Option<i64>, token: &CancellationToken,
    ) -> Result<bool> {
        let reduced_sensor = self.fisheye && self.native_fisheye_viewer.is_none() && !self.native_fisheye_packing;
        let source = if reduced_sensor { self.development.resident_raster_size() } else { (self.decode_width, self.decode_height) };
        if self.native_projector.is_none() {
            let Some(context) = crate::gpu::context() else { self.try_resident_projection = false; return Ok(false) };
            let map = if self.fixed_quarter_projection {
                self.prepare_quarter_map(token)?;
                let samples = self.rgb24_preview_map.as_deref().expect("the quarter preview map was prepared");
                doublefish_gpu::PreviewMap::Raster(Rgb24PreviewSample::gpu_coordinates(samples))
            } else if let Some(viewer) = &self.native_fisheye_viewer {
                doublefish_gpu::PreviewMap::Separable { columns: viewer.source_columns(), rows: viewer.source_rows() }
            } else if reduced_sensor {
                doublefish_gpu::PreviewMap::Sensor { width: self.width as usize, height: self.height as usize }
            } else {
                doublefish_gpu::PreviewMap::HighBytes
            };
            self.native_projector = doublefish_gpu::PreviewProjector::new(context, source.0 as usize, source.1 as usize, map).ok();
        }
        let Some(projector) = self.native_projector.as_mut() else {
            self.try_resident_projection = false;
            return Ok(false);
        };
        let mut bayer_ready = None;
        let tail = self.device_tail_seconds;
        let predicted = predict.is_some();
        let mut predict_frame = |index| {
            bayer_ready = Some(std::time::Instant::now());
            predict.as_mut().and_then(|p| p(index, TimeSpan::from_seconds(tail)))
        };
        let outcome = self.development.develop_native_preview(frame, source, token, predicted.then_some(&mut predict_frame), end, &mut |input| {
            match input {
                crate::gpu::ProjectionInput::Resident(rgb) => projector.project(rgb, destination).is_ok(),
                crate::gpu::ProjectionInput::Planar(_) => false,
            }
        })?;
        if let Some(cinema_raw_full_development_session::DevelopedOutput::Projected) = outcome {
            if let Some(ready) = bayer_ready { self.device_tail_seconds = 0.65 * tail + 0.35 * ready.elapsed().as_secs_f64(); }
            #[cfg(test)]
            { self.native_device_frames += 1; }
            throw_if_cancellation_requested(token)?;
            return Ok(true);
        }
        self.try_resident_projection = false;
        self.native_projector = None;
        let Some(cinema_raw_full_development_session::DevelopedOutput::Pixels(rgb)) = outcome else {
            self.development.discard_playback_prefetch()?;
            return Ok(false);
        };
        if reduced_sensor {
            let planar = buffers.decoded.get_or_insert_with(|| vec![0; self.decoded_bytes as usize]);
            super::cinema_raw_development_session::write_planar_frame(rgb, source.0, source.1, planar,
                self.decode_width, self.decode_height, None, token)?;
            precise_preview::copy_planar_rgb16_to_rows8(planar, destination, self.width, self.height, false);
        } else if self.native_fisheye_viewer.is_some() || self.fixed_quarter_projection {
            let packed = buffers.reference_source_rgb.get_or_insert_with(|| vec![0; rgb.len()]);
            super::cinema_raw_development_session::copy_high_bytes(rgb, packed)?;
            if let Some(viewer) = &self.native_fisheye_viewer {
                viewer.render(packed, destination, token)?;
            } else {
                rgb24_preview_sampler::resample(packed, source.0, source.1,
                    self.rgb24_preview_map.as_deref().expect("the quarter preview map was prepared"), self.width,
                    destination, token, self.sequential_quarter_projection)?;
            }
        } else {
            super::cinema_raw_development_session::copy_high_bytes(rgb, destination)?;
        }
        self.development.discard_playback_prefetch()?;
        throw_if_cancellation_requested(token)?;
        Ok(true)
    }

    /// The part of `RenderFrameAsync` that fills `packed` with the RGB24 rows of the frame: the
    /// destination itself, or the source of the native fisheye viewer.
    fn render_packed(
        &mut self, frame: i64, packed: &mut [u8], buffers: &mut Buffers, cancellation_token: &CancellationToken,
        predict_next_frame: Option<PredictNextPlaybackFrame<'_>>, end_frame_exclusive: Option<i64>,
    ) -> Result<()> {
        let decoded_bytes = self.decoded_bytes as usize;
        if self.native_fisheye_packing {
            let decoded = buffers.decoded.get_or_insert_with(|| vec![0_u8; decoded_bytes]);
            if self.development.try_read_calibrated_preview_rgb24(frame, packed, decoded, cancellation_token)? {
                return Ok(());
            }
        }
        if !self.fisheye {
            self.get_resampler(frame, cancellation_token)?;
        }

        #[cfg(not(feature = "gpu"))]
        let _ = (predict_next_frame, end_frame_exclusive);
        #[cfg(feature = "gpu")]
        if let Some(projector) = self.resident_projector.as_mut() {
            let tail = self.device_tail_seconds;
            let mut bayer_ready = None;
            let mut predict = predict_next_frame;
            let prediction_enabled = predict.is_some();
            #[cfg(test)]
            let fails = self.fail_projection_at_frame == Some(frame);
            #[cfg(not(test))]
            let fails = false;
            let mut predict_frame = |index| {
                bayer_ready = Some(std::time::Instant::now());
                predict.as_mut().and_then(|p| p(index, TimeSpan::from_seconds(tail)))
            };
            let projected = self.development.read_planar_or_project_predicted(
                frame, || buffers.decoded.get_or_insert_with(|| vec![0_u8; decoded_bytes]), cancellation_token,
                prediction_enabled.then_some(&mut predict_frame), end_frame_exclusive,
                Some(&mut |input| !fails && projector.try_project_resident_rgb24(input, packed)),
            )?;
            if projected {
                if let Some(ready) = bayer_ready {
                    self.device_tail_seconds = 0.65 * tail + 0.35 * ready.elapsed().as_secs_f64();
                }
                return throw_if_cancellation_requested(cancellation_token);
            }
            // The developer already filled the CPU input for this exact frame.
            self.development.discard_playback_prefetch()?;
            self.try_resident_projection = false;
            self.resident_projector = None;
            // The device may have built the map of this frame, and the resampler belongs to an earlier one.
            self.get_resampler(frame, cancellation_token)?;
            return self.pack_decoded(packed, buffers, cancellation_token);
        }
        let planar = buffers.decoded.get_or_insert_with(|| vec![0_u8; decoded_bytes]);
        self.development.read_planar_frame(frame, planar, cancellation_token)?;
        self.pack_decoded(packed, buffers, cancellation_token)
    }

    fn pack_decoded(&self, packed: &mut [u8], buffers: &mut Buffers, cancellation_token: &CancellationToken) -> Result<()> {
        let mut planar = buffers.decoded.as_deref().expect("the frame was decoded into host memory");
        if !self.fisheye {
            let remapped_bytes = precise_frame_format::get_frame_bytes(self.width, self.height)? as usize;
            let remapped = buffers.remapped.get_or_insert_with(|| vec![0_u8; remapped_bytes]);
            self.resampler.as_ref().expect("the resampler was made above").resample(planar, remapped)?;
            planar = remapped;
        }
        throw_if_cancellation_requested(cancellation_token)?;
        precise_preview::copy_planar_rgb16_to_rows8(
            planar, packed, if self.fisheye { self.decode_width } else { self.width },
            if self.fisheye { self.decode_height } else { self.height }, false,
        );
        Ok(())
    }

    fn render_native_paused_projection(&self, source_rgb: &[u8], destination: &mut [u8], cancellation_token: &CancellationToken) -> Result<()> {
        let requests = precise_remap_requests::create(&self.settings, self.height, self.decode_width, self.decode_height, None, None, true)?;
        Self::visit_paused_bands(&requests, self.width, self.height, destination, cancellation_token, |map, band| {
            rgb24_preview_sampler::resample(source_rgb, self.decode_width, self.decode_height, map, self.width, band,
                cancellation_token, false)?;
            Ok(true)
        })?;
        Ok(())
    }

    /// Each CPU or GPU pass gets the same original 128-row coordinates and disjoint RGB24 destination.
    fn visit_paused_bands(
        requests: &[RemapEyeRequest], width: i32, height: i32, destination: &mut [u8], token: &CancellationToken,
        mut sample: impl FnMut(&[Rgb24PreviewSample], &mut [u8]) -> Result<bool>,
    ) -> Result<bool> {
        const ROWS: i32 = 128;
        let bytes_per_row = width as usize * 3;
        let mut map = Vec::new();
        for row in (0..height).step_by(ROWS as usize) {
            throw_if_cancellation_requested(token)?;
            let count = ROWS.min(height - row);
            map = rgb24_preview_map::build(requests, None, token, false, Some(map), row, Some(count))?;
            let band = destination.get_mut(row as usize * bytes_per_row..(row + count) as usize * bytes_per_row)
                .ok_or_else(|| Error::argument("The destination does not hold whole bands of the picture.", "destination"))?;
            if !sample(&map, band)? { return Ok(false); }
        }
        throw_if_cancellation_requested(token)?;
        Ok(true)
    }

    #[cfg(feature = "gpu")]
    fn render_installed_pause_on_device(
        &mut self, frame: i64, destination: &mut [u8], buffers: &mut Buffers, token: &CancellationToken,
    ) -> Result<bool> {
        let Some(context) = crate::gpu::context() else { self.try_resident_projection = false; return Ok(false) };
        let (width, height) = (self.width, self.height);
        let source = (self.decode_width, self.decode_height);
        let requests = precise_remap_requests::create(&self.settings, height, source.0, source.1, None, None, true)?;
        let projector = &mut self.native_projector;
        let mut band_error = None;
        let outcome = self.development.develop_native_preview(frame, source, token, None, None, &mut |input| {
            let crate::gpu::ProjectionInput::Resident(rgb) = input else { return false };
            let result = Self::visit_paused_bands(&requests, width, height, destination, token, |map, band| {
                let coordinates = Rgb24PreviewSample::gpu_coordinates(map);
                if let Some(projector) = projector.as_mut() {
                    if projector.set_map(coordinates).is_err() { return Ok(false); }
                } else {
                    *projector = doublefish_gpu::PreviewProjector::new(context, source.0 as usize, source.1 as usize,
                        doublefish_gpu::PreviewMap::Raster(coordinates)).ok();
                }
                Ok(projector.as_mut().is_some_and(|projector| projector.project(rgb, band).is_ok()))
            });
            match result {
                Ok(projected) => projected,
                Err(error) => {
                    // Terminate this frame without downloading RGB16 merely to rethrow a map error or cancellation.
                    band_error = Some(error);
                    true
                }
            }
        })?;
        if let Some(error) = band_error { return Err(error); }
        if let Some(cinema_raw_full_development_session::DevelopedOutput::Projected) = outcome {
            #[cfg(test)]
            { self.native_device_frames += 1; }
            throw_if_cancellation_requested(token)?;
            return Ok(true);
        }
        self.native_projector = None;
        self.try_resident_projection = false;
        let Some(cinema_raw_full_development_session::DevelopedOutput::Pixels(rgb)) = outcome else { return Ok(false) };
        // A later band can fail after earlier output was written. Refill the entire picture from this same frame.
        let packed = buffers.reference_source_rgb.get_or_insert_with(|| vec![0; rgb.len()]);
        super::cinema_raw_development_session::copy_high_bytes(rgb, packed)?;
        self.render_native_paused_projection(packed, destination, token)?;
        Ok(true)
    }

    /// `GetResampler`: makes [`Self::resampler`] the resampler of this frame.
    fn get_resampler(&mut self, frame: i64, cancellation_token: &CancellationToken) -> Result<()> {
        let stabilization = match &self.settings.stabilization {
            Some(path) => Some(path.get_correction(frame)?),
            None => None,
        };
        let mask_stabilization = match &self.settings.stabilization {
            Some(path) => path.get_mask_correction(frame)?,
            None => None,
        };
        #[cfg(feature = "gpu")]
        if self.try_resident_projection && self.builds_maps_on_device() && self.resident_projector.is_some() {
            if self.device_map == Some((stabilization, mask_stabilization))
                || self.try_build_device_map(stabilization, mask_stabilization, cancellation_token)?
            {
                return Ok(());
            }

            self.resident_projector = None;
            self.try_resident_projection = false;
        }
        if self.resampler.is_none() || stabilization != self.last_stabilization || mask_stabilization != self.last_mask_stabilization {
            let plans: Vec<Arc<crate::remap::RemapPlan>> = match &self.theater_geometry {
                Some(geometry) => precise_remap_requests::build_theater_plans(
                    &self.settings,
                    geometry,
                    self.mono_theater,
                    self.decode_width,
                    self.decode_height,
                    cancellation_token,
                    Some(RemapPlanCache::for_previews()),
                    stabilization,
                    mask_stabilization,
                )?,
                None => precise_remap_requests::build_plans(
                    &self.settings,
                    self.output_eye_size,
                    self.decode_width,
                    self.decode_height,
                    |request: &RemapEyeRequest| RemapPlanCache::for_previews().get_or_build(request, cancellation_token),
                    stabilization,
                    mask_stabilization,
                    true,
                )?,
            };
            let resampler = FrameResampler::new(&plans, PreciseFrameFormat::Rgb.black_levels(), 0, None)?;
            #[cfg(feature = "gpu")]
            if self.try_resident_projection {
                // Source and output dimensions are fixed for the session. A changing stabilization
                // map can reuse the pipelines, frame buffers and resident source binding.
                if let Some(projector) = &mut self.resident_projector {
                    if !projector.try_set_map(&resampler.dense_map()) {
                        self.resident_projector = None;
                    }
                } else if self.builds_maps_on_device() {
                    self.resident_projector = resampler.try_create_gpu_projector(true, None, None);
                    if self.resident_projector.is_some()
                        && !self.try_build_device_map(stabilization, mask_stabilization, cancellation_token)?
                    {
                        self.resident_projector = None;
                    }
                } else {
                    self.resident_projector = resampler.try_create_gpu_rgb24_projector();
                }
                self.try_resident_projection = self.resident_projector.is_some();
            }
            self.resampler = Some(resampler);
            self.last_stabilization = stabilization;
            self.last_mask_stabilization = mask_stabilization;
        }

        Ok(())
    }

    /// A stabilized projection has another map for every frame. The device builds the processor's map
    /// in a fraction of the processor's time ([`crate::remap::GpuRgbProjector::try_build_map`]).
    #[cfg(feature = "gpu")]
    fn builds_maps_on_device(&self) -> bool {
        self.settings.stabilization.is_some() && self.theater_geometry.is_none()
    }

    /// Gives `resident_projector` the map of these rotations. False when it cannot have it.
    #[cfg(feature = "gpu")]
    fn try_build_device_map(
        &mut self, stabilization: Option<Rotation>, mask_stabilization: Option<Rotation>, cancellation_token: &CancellationToken,
    ) -> Result<bool> {
        self.device_map = None;
        throw_if_cancellation_requested(cancellation_token)?;
        let Some(projector) = self.resident_projector.as_mut() else { return Ok(false) };
        let requests = precise_remap_requests::create(
            &self.settings, self.output_eye_size, self.decode_width, self.decode_height, stabilization, mask_stabilization, true,
        )?;
        let mappers = requests.iter().map(RemapEyeMapper::new).collect::<std::result::Result<Vec<_>, _>>()?;
        if projector.try_build_map(&requests, &mappers) {
            self.device_map = Some((stabilization, mask_stabilization));
        }
        Ok(self.device_map.is_some())
    }
}

fn supports_fixed_quarter_settings(source: &MediaInfo, settings: &ConversionSettings) -> bool {
    (source.width == 8192 && source.height == 4320 && source.bit_depth == 12)
        && cinema_raw_frame_source::is_cinema_raw(source)
        && settings.projection == ProjectionMode::Precise
        && settings.stabilization.is_none()
        && settings.horizon == Rotation::NONE
        && settings.recorded_equirectangular_orientation.is_none()
        && settings.lens_model.as_ref().is_some_and(|lens| {
            lens.source == CalibrationSource::ClipMetadata
                // `StartsWith("RF5.2mm", StringComparison.OrdinalIgnoreCase)`: the prefix is ASCII, and
                // no other character has one of its letters as its upper case.
                && lens.lens_name.as_bytes().get(..7).is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"RF5.2mm"))
        })
        && settings
            .raw_development
            .as_ref()
            .is_some_and(|raw| raw.quick_development && cinema_raw_full_development_session::can_consider(source, raw))
}

fn supports_resident_hq_projection(source: &MediaInfo, settings: &ConversionSettings, raw_settings: &RawDevelopmentSettings) -> bool {
    is_r5c_full_frame_12_bit(source)
        && settings.lens_model.as_ref().is_some_and(|lens| lens.source == CalibrationSource::ClipMetadata && is_rf52mm_dual_fisheye(lens))
        && (raw_settings.gamma == RawGamma::CanonLog2 && raw_settings.noise_reduction == 0)
        && (!raw_settings.sharpness_enabled || raw_settings.sharpness_strength == 0)
        && (settings.color.kind == ColorTransformKind::None
            || (settings.color.kind == ColorTransformKind::BuiltIn
                && settings.color.built_in == BuiltInColorTransform::CanonLog2CinemaGamutToRec709))
}
