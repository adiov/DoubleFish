//! Port of src/DoubleFish.Core/FFmpeg/PreciseExport.cs.
//!
//! The export in precise projection (`ProjectionMode::Precise`): FFmpeg decodes, our own
//! resampler remaps every frame through the lens's factory model, FFmpeg encodes.
//!
//! ```text
//! clip -> ffmpeg: decode, even frame timing, (reduce), colour transform, 16-bit planes -> pipe
//!      -> FrameResampler: both eyes, bicubic, lens mask      -> pipe
//!      -> ffmpeg: output format, colour tags, encode, sound from the clip -> file
//! ```
//!
//! Everything around the pictures is shared with the fast export through `export_job_runner`:
//! the checks before the start, the temporary ".partial" file, progress, the "no frames" failure,
//! the VR180 marking, the final rename and the clean-up on failure or cancellation.
//!
//! **Reduced source frames.** When the output shows much less detail than the clip holds (a small
//! `ConversionSettings::output_eye_size_pixels`), the decoder reduces the frames first and the
//! lens model is scaled to the reduced frame; see `precise_decode_size` for why. The preview
//! follows the same rule, so it shows what the export of its size produces.
//!
//! **Memory of this process.** Two source frames and two output frames of 16-bit planes (6 bytes
//! per pixel each) plus the two remap maps (at most 8 bytes per output pixel); it depends on both
//! sizes and not on the length of the clip. A 3840 x 2160 clip written as 4096 x 2048 (its
//! recommended size): 2 x 50 MB + 2 x 50 MB + 35 MB, about 235 MB; measured peak working set 270
//! to 285 MB. The same clip written as 8192 x 4096: 2 x 50 MB + 2 x 201 MB + up to 268 MB, about
//! 0.8 GB (not measured). An 8192 x 4320 clip written as 8192 x 4096: 2 x 212 MB + 2 x 201 MB +
//! up to 268 MB, about 1.1 GB; measured 1125 to 1146 MB. **The two FFmpeg processes come on top**
//! and need more than we do: measured peaks of 2.5 GB (decoder) and 1.0 to 2.6 GB (encoder) for
//! the 4K clip and 9.2 GB (decoder) for the 8K clip, about as much as the single FFmpeg process
//! of the fast export (3.4 GB and 10.2 GB). (All measured with the C#.)
//!
//! **Speed** (8-core desktop processor, NVENC H.265, the C#): 33 frames per second for the
//! 3840 x 2160 sample at 4096 x 2048 (the fast export: 22), and 5.6 frames per second for a
//! synthetic 8192 x 4320 clip at 8192 x 4096.
//!
//! **Time stamps** and the constant-frame-rate assumption are described on `PreciseFrameWindow`.
//!
//! **The encoder in this process.** A Cinema RAW Light clip written as 4:4:4 10-bit H.265 on the
//! hardware encoder with a target bit rate goes to the encoder sink (`precise_nvenc_export`,
//! `crate::sink`) when it opens, as in the C#; `ExportResult::encoder_road` says which road an
//! export took.
//!
//! **The device projectors** (`Cuda*` in the C#; the places are marked
//! `// GPU seam: doublefish-gpu`). With the cargo feature `gpu` the kernels of doublefish-gpu (wgpu)
//! do the remap where the C# asks a CUDA projector for it and a kernel exists:
//!
//! - a Cinema RAW Light clip through `FrameResampler` (`run_raw_pipeline`): `GpuRgbProjector` for
//!   `CudaRgbFrameProjector`, also for a stabilised clip (the map of each rotation is built on the
//!   device, `CudaRemapMapBuilder`) and, with the encoder of this process, straight to Y'CbCr;
//! - the exact DPX road of a RAW or decoded clip: `GpuDpxProjector` for `CudaRgb16DpxProjector`,
//!   with a fixed map or a map built on the device for each frame's rotations, to RGB16 or with a
//!   packing to Y'CbCr 4:4:4 in ten bits;
//! - a `.cube` table on a frame the developer left on the device (`CudaCubeLut`, in
//!   `cinema_raw_development_session`), before any of these projectors.
//!
//! Quick and HQ RAW sessions can project directly from the developed GPU buffer when its geometry
//! matches the projection and all colour and detail stages are complete. This also covers smaller
//! output sizes, static Theater maps and supported stabilised maps. Eight-bit RAW viewing uses
//! the preview sampler, which quantises the source before resampling. A moving Theater picture
//! uses the processor. A declined projection falls back on the same frame.
//! `ExportResult::gpu_projected_frames` counts successful device projections.

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use crate::api::{
    CalibrationSource, CanonLog3Mp4Gamut, ColorTransformKind, ConversionSettings, EncoderRoad, EncoderSpeed, ExportRequest, ExportResult,
    FFmpegToolPaths, LensMaskMode, MediaInfo, ProjectionMode, RateControlMode, Rational, RawColorSpace, RawDevelopmentSettings, RawGamma,
    RawWhiteBalanceMode, Rotation, StabilizationPath, TheaterCrop, TheaterDisplayMode, VideoCodec, VideoOutputLayout,
};
use crate::color::eye_match::EyeMatch;
use crate::color::lut_provider;
use crate::gpu::GpuUse;
use crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
use crate::metadata::vr180_metadata_injector;
use crate::remap::{
    precise_remap_requests, remap_map_builder, rgb24_preview_map, rgb24_preview_sampler, yuv_code, FrameResampler, Packing444,
    RemapEyeRequest, Rgb16DpxProjector, Rgb16DpxResampler, Rgb24PreviewSample, TheaterGeometry,
};
#[cfg(feature = "gpu")]
use crate::remap::{GpuMapBuilder, RemapEyeMapper};
use crate::sink::{VideoSink, VideoSinkResult};
use crate::support::{dotnet_path, dotnet_text};
use crate::CancellationToken;

use super::export_job_runner::{self, EncodingProgress};
use super::exporter::ExportProgressCallback;
use super::ffmpeg_process::{self, FFmpegRunResult};
use super::precise_export_command_builder::{self, EncoderArgumentOptions};
use super::precise_frame_format::{self, PreciseFrameFormat};
use super::precise_frame_window::PreciseFrameWindow;
use super::precise_preview::Mp4Projection;
use super::precise_stabilized_remap::{PreciseStabilizedRemap, StabilizedFrameProjector};
use super::raw_frame_pipeline::{self, RawFramePipelineResult, RawFrameTransform};
use super::cinema_raw_development_session::{self, CinemaRawDevelopmentSession};
use super::{
    cinema_raw_frame_source, dpx_export_command, dpx_storage, export_command_builder, ffmpeg_errors, precise_decode_size,
    precise_nvenc_export, r5c_mp4_source_preview, Error, Result,
};

/// Runs one precise-projection export.
///
/// - `tools`: located FFmpeg tools.
/// - `source`: the probed source clip.
/// - `request`: the validated job; its settings carry a lens model.
/// - `progress`: receives progress reports; may be `None`.
/// - `cancellation_token`: cancels the export and stops both FFmpeg processes.
///
/// Fails with `FFmpegFailed` when decoding or encoding failed, or the trim range holds no frame.
pub(crate) fn run(
    tools: &FFmpegToolPaths,
    source: &MediaInfo,
    request: &ExportRequest,
    progress: Option<ExportProgressCallback<'_>>,
    cancellation_token: &CancellationToken,
) -> Result<ExportResult> {
    // A clip without a frame rate, or without a lens model, was refused
    // by ConversionSettings.Validate(source) before this point.
    let settings = &request.settings;
    let model = settings
        .lens_model
        .as_ref()
        .ok_or_else(|| Error::invalid_operation("Precise projection needs settings that carry a lens model."))?;

    // Not in the C#, where the choice follows the operation by itself: the processor choice of
    // this thread, taken once for the export, and the frames the device did.
    let device = ExportDevice::of_this_thread();
    let mut gpu_developed_frames_of_the_export = 0_i64;
    let gpu_developed_frames = &mut gpu_developed_frames_of_the_export;

    let window = PreciseFrameWindow::create(source.frame_rate, &settings.trim, source.video_time_base, source.video_start_time)?;
    let raw_development: Option<RawDevelopmentSettings> =
        if cinema_raw_frame_source::is_cinema_raw(source) { Some(get_raw_export_settings(source, settings)) } else { None };
    let raw_frame_count: Option<i64> = raw_development.as_ref().map(|_| get_raw_frame_count(source, &window));
    let image_sequence = request.encoder.codec == VideoCodec::DpxSequence;
    let exact_dpx = image_sequence && source.is_r5c_dual_fisheye(Some(model));
    if exact_dpx {
        let mut available_pictures = raw_frame_count;
        if available_pictures.is_none() && source.has_matching_video_frame_rates && source.video_start_time == crate::TimeSpan::ZERO {
            if let Some(reported) = source.reported_video_frame_count {
                let remaining = 0.max(i64::from(reported) - window.first_frame_index);
                available_pictures = Some(window.frame_count.unwrap_or(remaining).min(remaining));
            }
        }

        if let Some(count) = available_pictures {
            dpx_storage::check_available_space(request, source, count)?;
        }
    }

    let half_height_stereo360 = request.uses_half_height_stereo_360(Some(source));
    let prequantized_rgb10 = exact_dpx && request.encoder.bit_depth == 10;
    let encoding_source: MediaInfo = match &raw_development {
        None => source.clone(),
        Some(raw_development) => cinema_raw_development_session::get_developed_media_info(source, raw_development),
    };
    let raw444_packing = get_raw444_packing(&encoding_source, request, raw_development.as_ref());
    let eye_match = settings.projected_eye_match(request.layout.is_mono());
    let mut decode_eye_size = settings.output_eye_size_pixels;
    let mut theater: Option<TheaterGeometry> = None;
    if request.layout.is_theater() {
        let (_, eye_height) = request.layout.get_dimensions(settings.output_eye_size_pixels, request.theater_crop);
        let geometry = TheaterGeometry::new(
            settings.output_eye_size_pixels,
            eye_height,
            request.theater_crop == TheaterCrop::Uncropped,
            &model.lens_name,
        );
        // This narrower view needs more source detail than a 180-degree eye of the same size.
        decode_eye_size = 2_i32.wrapping_mul(geometry.width().max(geometry.height()));
        theater = Some(geometry);
    }

    let neural_shader_path: Option<String> = request.active_neural_shader_path();
    let aligned_stereo_layout = match request.layout {
        VideoOutputLayout::Stereo180 | VideoOutputLayout::StereoTheater => true,
        // The left padding is half an eye wide and must start on a 4:2:0 chroma boundary.
        VideoOutputLayout::Stereo360 => settings.output_eye_size_pixels % 4 == 0,
        _ => false,
    };
    let encoder = &request.encoder;
    let viewing420 = aligned_stereo_layout
        && encoder.bit_depth == 8
        && !encoder.hevc444
        && matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H265Nvenc);
    let source_is_hevc422 = is_hevc422(source);
    let supported_geometry = source_is_hevc422
        && settings.recorded_equirectangular_orientation.is_none()
        && settings.get_lens_model_with_edits().as_ref() == Some(model);
    let uncorrected_projection = supported_geometry
        && settings.horizon == Rotation::NONE
        && !model.has_reference_parallax_correction
        && settings.stabilization.is_none();
    let has_stabilization_mask = has_mask_correction_at_its_first_frame(settings.stabilization.as_ref())?;
    let uhd = source.width == 3840 && source.height == 2160;
    let half_height_8k_log3_viewing = matches!(source.width, 7680 | 8192)
        && source.height == 4320
        && source.has_recorded_canon_log3_cinema_gamut
        && half_height_stereo360
        && settings.output_eye_size_pixels == 4096
        && (source.width == 8192 || (settings.stabilization.is_none() && settings.horizon == Rotation::NONE));
    let verified_uhd_hevc_viewing = uhd
        && (source.has_recorded_canon_log3_cinema_gamut || is(&source.color_transfer, "smpte2084"))
        && match request.layout {
            VideoOutputLayout::Stereo360 => !half_height_stereo360 && settings.output_eye_size_pixels == 2048,
            VideoOutputLayout::StereoTheater => {
                settings.output_eye_size_pixels == 1920 && matches!(request.theater_crop, TheaterCrop::Uncropped | TheaterCrop::Wide)
            }
            _ => false,
        };
    let hevc_viewing_encoder = matches!(encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc);
    let verified_uhd_hevc_corrected360 = supported_geometry
        && viewing420
        && hevc_viewing_encoder
        && request.layout == VideoOutputLayout::Stereo360
        && !half_height_stereo360
        && settings.output_eye_size_pixels == 2048
        && uhd
        && (source.has_recorded_canon_log3_cinema_gamut
            || is(&source.color_transfer, "arib-std-b67")
            || (encoder.codec == VideoCodec::H265
                && (is(&source.color_transfer, "smpte2084")
                    || source.recorded_canon_log3_mp4_gamut == Some(CanonLog3Mp4Gamut::Bt709))))
        && has_stabilization_mask;
    let verified_uhd_hevc_corrected_theater = supported_geometry
        && matches!(encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
        && encoder.bit_depth == 8
        && !encoder.hevc444
        && request.layout == VideoOutputLayout::StereoTheater
        && request.theater_crop == TheaterCrop::Wide
        && request.theater_mode == TheaterDisplayMode::Mode2
        && settings.output_eye_size_pixels == 1920
        && uhd
        && (is(&source.color_transfer, "smpte2084") || is(&source.color_transfer, "arib-std-b67"))
        && (if settings.stabilization.is_none() { model.has_reference_parallax_correction } else { has_stabilization_mask });
    let verified_8k_hevc_corrected360 = supported_geometry
        && viewing420
        && hevc_viewing_encoder
        && half_height_8k_log3_viewing
        && (if settings.stabilization.is_none() {
            model.has_reference_parallax_correction && (encoder.codec == VideoCodec::H265 || settings.horizon == Rotation::NONE)
        } else {
            has_stabilization_mask
        });
    // Verified against the reference GPU's RGB48-to-4:2:0 viewing export for these HEVC originals.
    let hevc_viewing = source_is_hevc422
        && source.has_standard_r5c_mp4_dimensions()
        && hevc_viewing_encoder
        && (request.layout == VideoOutputLayout::Stereo180
            || verified_uhd_hevc_corrected360
            || verified_8k_hevc_corrected360
            || verified_uhd_hevc_corrected_theater
            || (uncorrected_projection && (verified_uhd_hevc_viewing || half_height_8k_log3_viewing)));
    let log3_h264_stereo180 = source.has_standard_r5c_mp4_dimensions()
        && source.has_recorded_canon_log3_cinema_gamut
        && request.layout == VideoOutputLayout::Stereo180
        && settings.output_eye_size_pixels == 2048;
    let verified_h264_corrections = supported_geometry
        && match request.layout {
            VideoOutputLayout::Stereo180 => settings.output_eye_size_pixels == 2048,
            VideoOutputLayout::Stereo360 => !half_height_stereo360 && settings.output_eye_size_pixels == 2048,
            VideoOutputLayout::StereoTheater => {
                settings.output_eye_size_pixels == 1920
                    && matches!(request.theater_crop, TheaterCrop::Wide | TheaterCrop::Tall | TheaterCrop::Uncropped)
            }
            _ => false,
        }
        && (uhd || (log3_h264_stereo180 && settings.stabilization.is_none()))
        && (source.has_recorded_canon_log3 || is(&source.color_transfer, "smpte2084") || is(&source.color_transfer, "arib-std-b67"))
        && (if settings.stabilization.is_none() { model.has_reference_parallax_correction } else { has_stabilization_mask });
    // The H.264 writer receives an RGB24 projection and performs its own limited-range conversion.
    let project_hevc_as_rgb24 = aligned_stereo_layout
        && encoder.codec == VideoCodec::H264
        && (verified_h264_corrections
            || (uncorrected_projection && ((uhd && !half_height_stereo360) || half_height_8k_log3_viewing || log3_h264_stereo180)));
    let verified_theater_editing = is_verified_theater_editing(source, request)?;
    let supports_camera_rgb = neural_shader_path.is_none()
        && (settings.stabilization.is_none()
            || theater.is_none()
            || project_hevc_as_rgb24
            || verified_uhd_hevc_corrected_theater
            || verified_theater_editing)
        && source.is_r5c_dual_fisheye_mp4(Some(model));
    let camera_view_assist: Option<&'static R5CMp4ViewAssist> =
        if viewing420 && supports_camera_rgb && (source.video_codec == "h264" || hevc_viewing || project_hevc_as_rgb24) {
            R5CMp4ViewAssist::try_create(source, Some(&settings.color))
        } else {
            None
        };
    let wants_prepacked420 = viewing420
        && (camera_view_assist.is_some()
            || (is(&source.color_range, "tv")
                && is(&source.color_primaries, "bt709")
                && is(&source.color_transfer, "bt709")
                && is(&source.color_matrix, "bt709")
                && !source.has_recorded_canon_log3));
    let mp4_converter: Option<R5CMp4RgbConverter> = if supports_camera_rgb && (exact_dpx || encoder.hevc444 || wants_prepacked420) {
        camera_view_assist.and_then(|assist| assist.create_converter(source, cancellation_token)).or_else(|| {
            R5CMp4RgbConverter::try_create(source, &settings.color, cancellation_token, exact_dpx || encoder.hevc444, false, false)
        })
    } else {
        None
    };
    let prepacked420 = wants_prepacked420 && mp4_converter.is_some();
    let mp4_packing: Option<Packing444> = get_mp4_packing(source, request, mp4_converter.as_ref())?;
    // The camera converter already supplies RGB and performs its own final YUV conversion.
    // For ordinary decoded clips, request the full 16-bit RGB path only when needed.
    let format = if image_sequence || raw_development.is_some() || (eye_match.is_some() && mp4_converter.is_none()) {
        PreciseFrameFormat::Rgb
    } else {
        PreciseFrameFormat::for_export(source, &settings.color)
    };
    // The R5 C RGB DPX writer samples the fully developed 8K picture at these presets.
    let full_size_raw_dpx = exact_dpx
        && raw_development.is_some()
        && source.width == 8192
        && source.height == 4320
        && matches!(request.layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360)
        && matches!(encoder.bit_depth, 10 | 16)
        && matches!(settings.output_eye_size_pixels, 2048 | 2880 | 3072);
    // The R5 C software 4:4:4 editing presets also sample the fully developed raster.
    let full_size_raw444 = raw444_packing.is_some()
        && source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && matches!(settings.output_eye_size_pixels, 2048 | 2880 | 3072);
    let uncorrected_raw_viewing =
        settings.horizon == Rotation::NONE && !model.has_reference_parallax_correction && settings.stabilization.is_none();
    let raw = raw_development.as_ref();
    let full_raw_without_detail = raw.is_some_and(|raw| !raw.quick_development && !raw.sharpness_enabled && raw.noise_reduction == 0);
    let raw_optics_off = raw.is_some_and(|raw| !raw.correct_chromatic_aberration && !raw.correct_peripheral_illumination);
    let as_shot_raw_without_detail = full_raw_without_detail
        && raw.is_some_and(|raw| {
            raw.white_balance == RawWhiteBalanceMode::ShootingSettings
                && raw.white_balance_shift == 0.0
                && raw.iso_speed.is_none()
                && raw.brightness_stops == 0.0
        });
    let as_shot_raw_viewing = as_shot_raw_without_detail && raw_optics_off;
    let is_cinema_log2 = raw.is_some_and(|raw| raw.color_space == RawColorSpace::CinemaGamut && raw.gamma == RawGamma::CanonLog2);
    let as_shot_log2_raw_viewing = as_shot_raw_viewing && is_cinema_log2;
    let software_viewing_encoder =
        matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265) && encoder.bit_depth == 8 && !encoder.hevc444;
    let static_4k_raw_viewing_with_detail = !model.has_reference_parallax_correction
        && raw.is_some_and(|raw| !raw.quick_development)
        && is_cinema_log2
        && request.layout == VideoOutputLayout::Stereo180
        && software_viewing_encoder
        && settings.output_eye_size_pixels == 2048;
    let static_upright_raw_viewing = (full_raw_without_detail || static_4k_raw_viewing_with_detail)
        && settings.stabilization.is_none()
        && settings.recorded_equirectangular_orientation.is_none()
        && (raw_optics_off || !model.has_reference_parallax_correction);
    // A supplied motion mask selects the feathered remap regardless of the saved mask.
    let corrected_raw_viewing = (settings.lens_mask == LensMaskMode::Feathered || has_stabilization_mask)
        && (static_upright_raw_viewing || (as_shot_raw_viewing && (settings.stabilization.is_none() || has_stabilization_mask)));
    let reflected_static_raw_viewing = request.layout == VideoOutputLayout::Stereo180
        && corrected_raw_viewing
        && settings.stabilization.is_none()
        && settings.recorded_equirectangular_orientation.as_ref().is_some_and(|orientation| orientation.reflect_output);
    let larger_raw_hevc_viewing = uncorrected_raw_viewing
        && request.layout == VideoOutputLayout::Stereo180
        && encoder.codec == VideoCodec::H265
        && matches!(settings.output_eye_size_pixels, 2880 | 3072 | 4096)
        && settings.recorded_equirectangular_orientation.is_none()
        && as_shot_raw_viewing;
    let raw_theater_viewing = as_shot_raw_viewing
        && request.layout == VideoOutputLayout::StereoTheater
        && matches!(settings.output_eye_size_pixels, 960 | 1920)
        && settings.recorded_equirectangular_orientation.is_none()
        && (uncorrected_raw_viewing || (corrected_raw_viewing && settings.stabilization.is_some()));
    let raw_viewing_size = if request.layout == VideoOutputLayout::StereoTheater {
        raw_theater_viewing
    } else {
        settings.output_eye_size_pixels == 2048 || larger_raw_hevc_viewing
    };
    let raw_nvenc_viewing = as_shot_raw_viewing
        && request.layout == VideoOutputLayout::Stereo180
        && encoder.codec == VideoCodec::H265Nvenc
        && settings.recorded_equirectangular_orientation.is_none()
        && ((uncorrected_raw_viewing && matches!(settings.output_eye_size_pixels, 2048 | 2880 | 3072 | 4096))
            || (settings.output_eye_size_pixels == 2048 && settings.stabilization.is_some() && corrected_raw_viewing));
    let larger_corrected_raw_viewing = as_shot_raw_viewing
        && corrected_raw_viewing
        && request.layout == VideoOutputLayout::Stereo180
        && matches!(encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
        && matches!(settings.output_eye_size_pixels, 2880 | 3072 | 4096)
        && settings.stabilization.is_some()
        && settings.recorded_equirectangular_orientation.is_none();
    let raw_4k_software_viewing = request.layout == VideoOutputLayout::Stereo180
        && matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265)
        && settings.output_eye_size_pixels == 2048;
    let additional_4k_raw_viewing = raw_4k_software_viewing && static_upright_raw_viewing;
    let raw_padded_hevc_viewing =
        uncorrected_raw_viewing && as_shot_raw_viewing && uses_raw_padded_hevc_viewing(request, source.frame_rate);
    let corrected_intermediate_padded_size = matches!(settings.output_eye_size_pixels, 2880 | 3072)
        && settings.lens_mask == LensMaskMode::Feathered
        && source.frame_rate == Rational::new(60000, 1001)
        && as_shot_log2_raw_viewing;
    let corrected_raw_padded_viewing = request.layout == VideoOutputLayout::Stereo360
        && settings.recorded_equirectangular_orientation.is_none()
        && has_stabilization_mask
        && (matches!(settings.output_eye_size_pixels, 2048 | 4096) || corrected_intermediate_padded_size)
        && ((as_shot_raw_without_detail && encoder.codec == VideoCodec::H265)
            || matches_raw_viewing_nvenc(source, request, as_shot_log2_raw_viewing));
    let additional_raw_viewing_profile = raw.is_some_and(|raw| {
        matches!(
            (raw.color_space, raw.gamma),
            (RawColorSpace::Bt709, RawGamma::WideDr) | (RawColorSpace::Bt2020, RawGamma::Pq) | (RawColorSpace::CinemaGamut, RawGamma::CanonLog3)
        )
    });
    let additional_8k_raw_viewing =
        larger_raw_hevc_viewing && settings.output_eye_size_pixels == 4096 && additional_raw_viewing_profile;
    let additional_reflected_4k_raw_viewing =
        raw_4k_software_viewing && reflected_static_raw_viewing && additional_raw_viewing_profile;
    let raw_viewing420 = (is_cinema_log2 || additional_4k_raw_viewing || additional_reflected_4k_raw_viewing || additional_8k_raw_viewing)
        && source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && source.is_r5c_dual_fisheye(Some(model))
        && matches!(request.layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360 | VideoOutputLayout::StereoTheater)
        && encoder.bit_depth == 8
        && !encoder.hevc444
        && ((matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265) && raw_viewing_size)
            || raw_nvenc_viewing
            || raw_padded_hevc_viewing
            || larger_corrected_raw_viewing
            || corrected_raw_padded_viewing)
        && export_command_builder::get_container_format(&request.output_path) == "mp4"
        && settings.color.kind == ColorTransformKind::None
        && (matches!(settings.lens_mask, LensMaskMode::Off | LensMaskMode::HardEdge | LensMaskMode::Feathered)
            || (settings.lens_mask == LensMaskMode::Automatic && has_stabilization_mask))
        && (settings.recorded_equirectangular_orientation.is_none() || reflected_static_raw_viewing)
        && (uncorrected_raw_viewing
            || (request.layout == VideoOutputLayout::Stereo180 && corrected_raw_viewing)
            || corrected_raw_padded_viewing
            || raw_theater_viewing
            || additional_4k_raw_viewing)
        && model.source == CalibrationSource::ClipMetadata
        && settings.get_lens_model_with_edits().as_ref() == Some(model);
    let stabilized_raw_viewing = raw_viewing420
        && has_stabilization_mask
        && ((request.layout == VideoOutputLayout::Stereo180 && matches!(settings.output_eye_size_pixels, 2048 | 2880 | 3072 | 4096))
            || corrected_raw_padded_viewing);
    let verified_raw_viewing_input = as_shot_log2_raw_viewing && (uncorrected_raw_viewing || stabilized_raw_viewing);
    let raw_viewing_nvenc_level: Option<&'static str> = get_raw_viewing_nvenc_level(source, request, verified_raw_viewing_input);
    let raw_viewing_nvenc_gop = raw_viewing420 && uses_raw_viewing_nvenc_gop(source, request, verified_raw_viewing_input);
    let (frame_width_pixels, frame_height_pixels) = if neural_shader_path.is_some() {
        (source.width.wrapping_mul(2), source.height.wrapping_mul(2))
    } else if full_size_raw_dpx || full_size_raw444 || raw_viewing420 {
        (source.width, source.height)
    } else {
        precise_decode_size::get_decode_size_pixels(source, model, decode_eye_size)
    };
    let lut_path: Option<String> = if raw_development.is_none() && (camera_view_assist.is_none() || mp4_converter.is_none()) {
        lut_provider::get_lut_path(&settings.color)?
    } else {
        None
    };
    let lut_expects_full_range_code_values =
        raw_development.is_none() && lut_provider::expects_full_range_code_values(&settings.color);
    let build_decoder_arguments = |raw_video_target: &str| {
        precise_export_command_builder::build_decoder_arguments(
            source,
            format,
            &window,
            lut_path.as_deref(),
            lut_expects_full_range_code_values,
            frame_width_pixels,
            frame_height_pixels,
            raw_video_target,
            neural_shader_path.as_deref(),
            lut_provider::shares_input_chroma_pairs(source, &settings.color),
        )
    };

    // Not in the C#: what the encoder sink of this process reported, when it wrote the pictures.
    let mut sink_result_of_the_export: Option<VideoSinkResult> = None;
    let sink_result = &mut sink_result_of_the_export;
    let remap_between_two_processes = |temporary_path: &str,
                                       encoding_progress: EncodingProgress<'_>,
                                       step_cancellation_token: &CancellationToken|
     -> Result<FFmpegRunResult> {
        if window.frame_count == Some(0) {
            return Err(export_job_runner::create_no_video_frames_error(0, ""));
        }

        if neural_shader_path.is_some() {
            let capabilities = ffmpeg_process::run_and_capture_output(
                &tools.ffmpeg_path,
                &["-hide_banner".to_string(), "-h".to_string(), "filter=libplacebo".to_string()],
                step_cancellation_token,
            )?;
            if capabilities.exit_code != 0 || !String::from_utf8_lossy(&capabilities.standard_output).contains("custom_shader_path") {
                return Err(ffmpeg_errors::failed(
                    "Neural upscaling requires an FFmpeg build with libplacebo and Vulkan.",
                    capabilities.exit_code,
                    capabilities.standard_error,
                ));
            }
        }

        let encoder_arguments = if image_sequence {
            dpx_export_command::build(
                &encoding_source,
                settings,
                &request.encoder,
                &window,
                temporary_path,
                dotnet_path::get_file_name(&request.output_path),
                request.layout,
                request.theater_crop,
                prequantized_rgb10,
            )?
        } else {
            raw_frame_pipeline::EncoderCommand::movie(precise_export_command_builder::build_encoder_arguments(
                &encoding_source,
                settings,
                &request.encoder,
                format,
                &window,
                temporary_path,
                &EncoderArgumentOptions {
                    layout: request.layout,
                    theater_crop: request.theater_crop,
                    theater_mode: request.theater_mode,
                    prepacked420: prepacked420 || raw_viewing420,
                    half_height_stereo360,
                    prepacked444: raw444_packing.is_some() || mp4_packing.is_some(),
                    raw_viewing_nvenc_level: raw_viewing_nvenc_level.map(str::to_string),
                    raw_viewing_nvenc_gop,
                    raw_frame_count,
                },
            )?)
        };

        let run_decoded_pipeline = |encoding_progress: EncodingProgress<'_>| -> Result<RawFramePipelineResult> {
            let mut mp4_converter = mp4_converter;
            if project_hevc_as_rgb24 && camera_view_assist.is_some() && mp4_converter.is_some() {
                let converter = mp4_converter.take().expect("checked just above");
                let mut projection = Mp4Projection::new(
                    source,
                    settings,
                    settings.output_eye_size_pixels,
                    theater.as_ref(),
                    false,
                    half_height_stereo360,
                    converter,
                    camera_view_assist,
                    step_cancellation_token,
                )?;
                let (width, height) = (projection.width(), projection.height());
                let pixels = width.checked_mul(height).ok_or(Error::Overflow)?;
                let rgb_bytes = pixels.checked_mul(3).ok_or(Error::Overflow)?;
                let mut projected_rgb = vec![0_u8; rgb_bytes as usize];
                let output_bytes = rgb_bytes / 2;
                let mut source_frame = window.first_frame_index;
                let source_frame_bytes = to_frame_bytes(projection.source_frame_bytes())?;
                return raw_frame_pipeline::run(
                    &tools.ffmpeg_path,
                    |target| precise_export_command_builder::build_source_yuv_decoder_arguments(source, &window, target),
                    &encoder_arguments,
                    source_frame_bytes,
                    output_bytes,
                    &mut |input: &[u8], output: &mut [u8]| {
                        projection.render(input, &mut projected_rgb, source_frame)?;
                        if let Some(correction) = eye_match {
                            correction.apply_stereo_rgb24(&mut projected_rgb, width as usize);
                        }
                        source_frame = source_frame.wrapping_add(1);
                        // The projection has already selected the rows the encoder takes.
                        yuv_code::from_packed_rgb24_to_limited_420(&projected_rgb, output, width, height, step_cancellation_token, false)?;
                        Ok(())
                    },
                    Some(encoding_progress),
                    step_cancellation_token,
                );
            }

            if mp4_converter.is_some() || (exact_dpx && (settings.stabilization.is_none() || theater.is_none())) {
                let frame_count = window.frame_count.unwrap_or_else(|| get_remaining_frame_count(source, &window));
                // The calibrated MP4 colour conversion takes the decoder's original raster and chroma layout.
                // Leave the existing FFmpeg conversion and prefilter in place for LUTs and other input formats.
                let decode_width = if mp4_converter.is_none() { frame_width_pixels } else { source.width };
                let decode_height = if mp4_converter.is_none() { frame_height_pixels } else { source.height };
                let mut exact_resampler = Rgb16DpxResampler::new(
                    settings,
                    theater.clone(),
                    request.layout.is_mono(),
                    decode_width,
                    decode_height,
                    step_cancellation_token,
                    window.first_frame_index,
                    frame_count,
                    mp4_packing.filter(|_| eye_match.is_none()),
                    verified_uhd_hevc_corrected_theater || verified_theater_editing,
                )?;
                let use_device = theater.is_none()
                    && settings.output_eye_size_pixels == 4096
                    && (settings.stabilization.is_none() || PreciseStabilizedRemap::device_road_allowed());
                // GPU seam: doublefish-gpu (`using CudaRgb16DpxProjector? projector = useDevice ?
                // exactResampler.TryCreateCudaProjector() : null`). With the cargo feature `gpu` there is a
                // projector without a packing, for a fixed map and for rotations that change from frame to
                // frame; in every other case it is `None`, as on a machine without CUDA, and every frame is
                // resampled on the processor.
                let mut projector = if use_device { try_create_device_dpx_projector(&device, &exact_resampler) } else { None };
                let (output_width, output_height) = (exact_resampler.output_width_pixels(), exact_resampler.output_height_pixels());
                let mut output_bytes = to_frame_bytes(exact_resampler.output_frame_bytes())?;
                let source_frame_bytes = to_frame_bytes(match &mp4_converter {
                    Some(converter) => converter.source_frame_bytes(),
                    None => exact_resampler.source_frame_bytes(),
                })?;
                let mut render: Box<RawFrameTransform<'_>> = match &mp4_converter {
                    None => Box::new(|input: &[u8], output: &mut [u8]| {
                        exact_resampler.resample(input, output, as_dpx_projector(&mut projector))?;
                        match_planar_eyes(eye_match, output, output_width);
                        Ok(())
                    }),
                    Some(converter) => {
                        let mut converted = vec![0_u8; converter.destination_frame_bytes()];
                        if prepacked420 {
                            let mut projected = vec![0_u8; output_bytes as usize];
                            // One 8-bit luma plane and two quarter-size chroma planes.
                            output_bytes /= 4;
                            if half_height_stereo360 {
                                output_bytes /= 2;
                            }

                            Box::new(move |input: &[u8], output: &mut [u8]| {
                                converter.convert(input, &mut converted)?;
                                if let Some(assist) = camera_view_assist {
                                    assist.apply_in_place(&mut converted, source.width, source.height, step_cancellation_token, hevc_viewing)?;
                                }

                                exact_resampler.resample(&converted, &mut projected, as_dpx_projector(&mut projector))?;
                                match_planar_eyes(eye_match, &mut projected, output_width);
                                yuv_code::from_planar_rgb_to_limited_420(
                                    &projected,
                                    output,
                                    output_width,
                                    output_height,
                                    step_cancellation_token,
                                    half_height_stereo360,
                                )?;
                                Ok(())
                            })
                        } else {
                            let yuv: Option<[i64; 12]> = if image_sequence || mp4_packing.is_some() {
                                None
                            } else {
                                Some(yuv_code::get_matrix(converter.matrix_coefficients(), is(&source.color_range, "pc"), false, true)?)
                            };
                            Box::new(move |input: &[u8], output: &mut [u8]| {
                                converter.convert(input, &mut converted)?;
                                exact_resampler.resample(&converted, output, as_dpx_projector(&mut projector))?;
                                match_planar_eyes(eye_match, output, output_width);
                                // Matching needs the RGB projection before the usual fused 4:4:4 packing.
                                if let Some(packing) = mp4_packing.filter(|_| eye_match.is_some()) {
                                    yuv_code::from_planar_rgb_to_444(
                                        output, output_width, output_height, packing.matrix_coefficients(),
                                        packing.full_range(), step_cancellation_token, false,
                                    )?;
                                }
                                if let Some(yuv) = &yuv {
                                    yuv_code::from_planar_rgb_in_place(output, output_width, output_height, yuv)?;
                                }

                                Ok(())
                            })
                        }
                    }
                };
                let mut transform = |input: &[u8], output: &mut [u8]| {
                    render(input, output)?;
                    if prequantized_rgb10 { truncate_dpx_rgb_to_10_bits(output); }
                    Ok(())
                };
                return raw_frame_pipeline::run(
                    &tools.ffmpeg_path,
                    |target| match &mp4_converter {
                        Some(_) => precise_export_command_builder::build_source_yuv_decoder_arguments(source, &window, target),
                        None => build_decoder_arguments(target),
                    },
                    &encoder_arguments,
                    source_frame_bytes,
                    output_bytes,
                    &mut transform,
                    Some(encoding_progress),
                    step_cancellation_token,
                );
            }

            let resampler =
                create_resampler(request, theater.as_ref(), format, frame_width_pixels, frame_height_pixels, step_cancellation_token, None, None)?;
            let source_frame_bytes = to_frame_bytes(resampler.source_frame_bytes())?;
            let output_frame_bytes = to_frame_bytes(resampler.output_frame_bytes())?;
            let mut render: Box<RawFrameTransform<'_>> = match &settings.stabilization {
                Some(stabilization) => {
                    let mut stabilized_remap = PreciseStabilizedRemap::new(
                        stabilization.clone(),
                        window.first_frame_index,
                        resampler,
                        Box::new(|correction, mask| {
                            create_resampler(
                                request,
                                theater.as_ref(),
                                format,
                                frame_width_pixels,
                                frame_height_pixels,
                                step_cancellation_token,
                                Some(correction),
                                mask,
                            )
                        }),
                    );
                    Box::new(move |input: &[u8], output: &mut [u8]| stabilized_remap.transform(input, output))
                }
                None => Box::new(move |input: &[u8], output: &mut [u8]| Ok(resampler.resample(input, output)?)),
            };
            let mut transform = |input: &[u8], output: &mut [u8]| {
                render(input, output)?;
                finish_planar_frame(output, settings.output_width_pixels(), eye_match, prequantized_rgb10)
            };
            raw_frame_pipeline::run(
                &tools.ffmpeg_path,
                |target| build_decoder_arguments(target),
                &encoder_arguments,
                source_frame_bytes,
                output_frame_bytes,
                &mut transform,
                Some(encoding_progress),
                step_cancellation_token,
            )
        };

        let result = match &raw_development {
            None => run_decoded_pipeline(encoding_progress)?,
            Some(raw_development) => {
                // `CreateRawSink`.
                let (sink, yuv_matrix) = if request.layout == VideoOutputLayout::Stereo180 {
                    precise_nvenc_export::try_open_sink(
                        &tools.ffmpeg_path,
                        &encoding_source,
                        settings,
                        &request.encoder,
                        &window,
                        temporary_path,
                        raw_frame_count.unwrap_or(0),
                        step_cancellation_token,
                    )?
                } else {
                    (None, *yuv_code::bt709_full_range_10())
                };
                run_raw_pipeline(
                    &tools.ffmpeg_path,
                    source,
                    raw_development,
                    request,
                    theater.as_ref(),
                    &window,
                    &encoder_arguments,
                    sink,
                    frame_width_pixels,
                    frame_height_pixels,
                    Some(encoding_progress),
                    step_cancellation_token,
                    &yuv_matrix,
                    prequantized_rgb10,
                    raw444_packing,
                    raw_viewing420,
                    half_height_stereo360,
                    &mut *sink_result,
                    &device,
                    &mut *gpu_developed_frames,
                )?
            }
        };

        // An encoder that received no frame may fail in its own words;
        // the real reason is the empty range.
        if result.frames_written == 0 {
            return Err(export_job_runner::create_no_video_frames_error(result.encoder.exit_code, &result.encoder.standard_error));
        }

        Ok(result.encoder)
    };

    let layout = request.layout;
    let mut result = export_job_runner::run_with_encode_step(
        source,
        request,
        remap_between_two_processes,
        &mut |path: &str| Ok(vr180_metadata_injector::inject_with_layout(Path::new(path), layout)?),
        progress,
        cancellation_token,
        None,
        raw_frame_count.or(window.frame_count),
    )?;

    // Not in the C#: which encoder wrote the pictures.
    if let Some(sink_result) = sink_result_of_the_export {
        result.encoder_road = EncoderRoad::Sink;
        result.encoder_description = sink_result.description;
        result.encoder_notes = sink_result.notes;
    }
    #[cfg(feature = "gpu")]
    if device.gpu_use.resident_pipe_frames() > 0 {
        result.encoder_notes.push(format!("RAW frames projected from GPU-resident RGB16: {}/{}", device.gpu_use.resident_pipe_frames(), result.frames_written));
    }

    // Not in the C#, which reports `LastDevelopmentUsedCuda` and its like per frame: what the
    // device did of this export.
    result.gpu_projected_frames = device.gpu_use.projected_frames();
    result.gpu_developed_frames = gpu_developed_frames_of_the_export;
    if result.gpu_projected_frames > 0 || result.gpu_developed_frames > 0 {
        result.gpu_device = crate::gpu::device_description();
    }

    Ok(result)
}

pub(crate) fn uses_raw_padded_hevc_viewing(request: &ExportRequest, frame_rate: Rational) -> bool {
    let settings = &request.settings;
    request.layout == VideoOutputLayout::Stereo360
        && matches!(request.encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
        && settings.recorded_equirectangular_orientation.is_none()
        && (matches!(settings.output_eye_size_pixels, 2880 | 3072 | 4096)
            || (request.encoder.codec == VideoCodec::H265Nvenc
                && request.encoder.rate_control == RateControlMode::ConstantQuality
                && settings.output_eye_size_pixels == 2048
                && settings.lens_mask == LensMaskMode::Feathered
                && frame_rate == Rational::new(60000, 1001)))
}

pub(crate) fn uses_raw_viewing_nvenc_gop(source: &MediaInfo, request: &ExportRequest, verified_raw_viewing_input: bool) -> bool {
    matches!(request.layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360)
        && matches!(request.settings.output_eye_size_pixels, 2048 | 2880 | 3072 | 4096)
        && matches_raw_viewing_nvenc(source, request, verified_raw_viewing_input)
}

fn matches_raw_viewing_nvenc(source: &MediaInfo, request: &ExportRequest, verified_raw_viewing_input: bool) -> bool {
    let settings = &request.settings;
    let model = settings.lens_model.as_ref();
    verified_raw_viewing_input
        && cinema_raw_frame_source::is_cinema_raw(source)
        && source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && source.frame_rate == Rational::new(60000, 1001)
        && source.is_r5c_dual_fisheye(model)
        && model.is_some_and(|model| model.source == CalibrationSource::ClipMetadata)
        && settings.get_lens_model_with_edits().as_ref() == model
        && request.encoder.codec == VideoCodec::H265Nvenc
        && request.encoder.bit_depth == 8
        && !request.encoder.hevc444
        && request.encoder.rate_control == RateControlMode::ConstantQuality
        && settings.projection == ProjectionMode::Precise
        && settings.lens_mask == LensMaskMode::Feathered
        && settings.recorded_equirectangular_orientation.is_none()
        && settings.color.kind == ColorTransformKind::None
        && export_command_builder::get_container_format(&request.output_path) == "mp4"
        && request.active_neural_shader_path().is_none()
}

pub(crate) fn get_raw_viewing_nvenc_level(
    source: &MediaInfo,
    request: &ExportRequest,
    verified_raw_viewing_input: bool,
) -> Option<&'static str> {
    if !matches_raw_viewing_nvenc(source, request, verified_raw_viewing_input) {
        return None;
    }

    // Stereo360 stacks the eyes vertically, with alternate rows dropped at the large preset.
    // Select the level using the coded shape, even when the RGB pipe goes through FFmpeg's conversion.
    let (width, height) = request.get_encoded_dimensions(Some(source));
    match (request.layout, width, height) {
        (VideoOutputLayout::Stereo180, 4096, 2048) => Some("5.1"),
        (VideoOutputLayout::Stereo360, 4096, 4096) => Some("6.0"),
        (VideoOutputLayout::Stereo180, 5760, 2880) => Some("6.0"),
        (VideoOutputLayout::Stereo360, 5760, 5760) => Some("6.1"),
        (VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360, 8192, 4096) => Some("6.1"),
        _ => None,
    }
}

pub(crate) fn get_raw_export_settings(source: &MediaInfo, settings: &ConversionSettings) -> RawDevelopmentSettings {
    let raw = settings.raw_development.clone().unwrap_or_default();
    let mut noise_reduction = raw.noise_reduction;
    if noise_reduction > 0 && source.is_r5c_dual_fisheye(settings.lens_model.as_ref()) {
        // The reference exporter sends the saved value to the SDK directly. Its preview adds one.
        noise_reduction -= 1;
    }

    RawDevelopmentSettings { quick_development: false, noise_reduction, ..raw }
}

fn get_remaining_frame_count(source: &MediaInfo, window: &PreciseFrameWindow) -> i64 {
    0.max(source.reported_video_frame_count.map_or_else(|| source.estimated_frame_count(), i64::from) - window.first_frame_index)
}

/// The matrix code and the range (`(MatrixCoefficients, FullRange)`) of a developed Cinema RAW
/// Light clip that is handed to the encoder as 4:4:4 Y'CbCr packed here, or `None`.
pub(crate) fn get_raw444_packing(
    developed_source: &MediaInfo,
    request: &ExportRequest,
    raw_development: Option<&RawDevelopmentSettings>,
) -> Option<(i32, bool)> {
    let model = request.settings.lens_model.as_ref();
    let raw_development = raw_development?;
    if !cinema_raw_frame_source::is_cinema_raw(developed_source)
        || !RawDevelopmentSettings::is_gamma_available(raw_development.color_space, raw_development.gamma)
        || !(request.layout == VideoOutputLayout::Stereo180
            && request.encoder.codec == VideoCodec::H265
            && request.encoder.hevc444
            && request.encoder.bit_depth == 10)
        || request.settings.color.kind != ColorTransformKind::None
        || !model.is_some_and(|model| model.source == CalibrationSource::ClipMetadata)
        || !developed_source.is_r5c_dual_fisheye(model)
    {
        return None;
    }

    match (developed_source.color_matrix.as_deref(), developed_source.color_range.as_deref()) {
        (Some("bt709"), Some("pc")) => Some((1, true)),
        (Some("bt709"), Some("tv")) => Some((1, false)),
        (Some("bt2020nc"), Some("pc")) => Some((9, true)),
        _ => None,
    }
}

/// How the frames of a supported R5 C MP4 clip are packed here as 4:4:4 Y'CbCr for the encoder,
/// or `None` when FFmpeg converts them.
pub(crate) fn get_mp4_packing(
    source: &MediaInfo,
    request: &ExportRequest,
    converter: Option<&R5CMp4RgbConverter>,
) -> Result<Option<Packing444>> {
    let Some(converter) = converter else {
        return Ok(None);
    };
    if !source.is_r5c_dual_fisheye_mp4(request.settings.lens_model.as_ref())
        || !source.has_standard_r5c_mp4_dimensions()
        || !(matches!(request.encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
            && request.encoder.hevc444
            && request.encoder.bit_depth == 10)
        || request.settings.color.kind != ColorTransformKind::None
    {
        return Ok(None);
    }

    let hdr_uhd_profile = is_hdr_profile(source);
    let output_is_mp4 = dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&request.output_path), ".mp4");
    if request.layout == VideoOutputLayout::Stereo180 && request.encoder.codec == VideoCodec::H265Nvenc {
        let settings = &request.settings;
        let hdr_uhd = source.width == 3840 && source.height == 2160 && hdr_uhd_profile;
        let cinema_log3 = is(&source.color_range, "pc")
            && source.color_primaries.is_none()
            && is(&source.color_matrix, "bt709")
            && source.color_transfer.is_none()
            && source.has_recorded_canon_log3_cinema_gamut;
        let qualified_profile = match &settings.stabilization {
            Some(motion) => {
                (hdr_uhd || (cinema_log3 && source.width == 8192 && source.height == 4320))
                    && settings.lens_mask == LensMaskMode::Feathered
                    && motion.get_mask_correction(motion.first_source_frame())?.is_some()
            }
            None => cinema_log3 || (hdr_uhd && is(&source.color_transfer, "smpte2084")),
        };
        let eye_size = if source.height == 2160 { 2048 } else { 4096 };
        if !qualified_profile
            || !is_hevc422(source)
            || settings.output_eye_size_pixels != eye_size
            || settings.horizon != Rotation::NONE
            || settings.recorded_equirectangular_orientation.is_some()
            || settings.lens_model.as_ref().is_none_or(|model| model.has_reference_parallax_correction)
            || settings.get_lens_model_with_edits() != settings.lens_model
            || !output_is_mp4
        {
            return Ok(None);
        }
    }

    let supported_layout = match request.layout {
        VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360 => matches!(request.settings.output_eye_size_pixels, 2048 | 4096),
        VideoOutputLayout::StereoTheater => is_verified_theater_editing(source, request)?,
        _ => false,
    };
    if !supported_layout {
        return Ok(None);
    }

    if request.layout == VideoOutputLayout::Stereo360 {
        let settings = &request.settings;
        let verified_size_and_profile = if source.width == 3840 && source.height == 2160 && hdr_uhd_profile {
            settings.output_eye_size_pixels == 2048
        } else if source.width == 8192
            && source.height == 4320
            && is(&source.color_range, "pc")
            && source.color_primaries.is_none()
            && is(&source.color_matrix, "bt709")
            && source.color_transfer.is_none()
            && source.has_recorded_canon_log3
            && source.has_recorded_canon_log3_cinema_gamut
        {
            request.uses_half_height_stereo_360(Some(source))
        } else {
            false
        };
        let unverified_nvenc_corrections = request.encoder.codec == VideoCodec::H265Nvenc
            && (settings.lens_mask != LensMaskMode::Feathered
                || settings.horizon != Rotation::NONE
                || settings.lens_model.as_ref().is_none_or(|model| model.has_reference_parallax_correction));
        if !verified_size_and_profile
            || unverified_nvenc_corrections
            || !is_hevc422(source)
            || settings.recorded_equirectangular_orientation.is_some()
            || settings.get_lens_model_with_edits() != settings.lens_model
            || !has_mask_correction_at_its_first_frame(settings.stabilization.as_ref())?
            || !output_is_mp4
        {
            return Ok(None);
        }
    }

    let packing = if is(&source.color_range, "tv")
        && is(&source.color_primaries, "bt709")
        && is(&source.color_matrix, "bt709")
        && is(&source.color_transfer, "bt709")
        && !source.has_recorded_canon_log3
    {
        Some(Packing444::new(1, false)?)
    } else if hdr_uhd_profile {
        Some(Packing444::new(9, false)?)
    } else if is(&source.color_range, "pc")
        && matches!(source.recorded_canon_log3_mp4_gamut, Some(CanonLog3Mp4Gamut::Bt709 | CanonLog3Mp4Gamut::Bt2020))
    {
        Some(Packing444::new(converter.matrix_coefficients(), true)?)
    } else if is(&source.color_range, "pc")
        && source.color_primaries.is_none()
        && is(&source.color_matrix, "bt709")
        && source.color_transfer.is_none()
        && source.has_recorded_canon_log3
    {
        Some(Packing444::new(1, true)?)
    } else {
        None
    };
    Ok(packing)
}

/// `{ ColorRange: "tv", ColorPrimaries: "bt2020", ColorMatrix: "bt2020nc", ColorTransfer:
/// "smpte2084" or "arib-std-b67", HasRecordedCanonLog3: false }`.
fn is_hdr_profile(source: &MediaInfo) -> bool {
    is(&source.color_range, "tv")
        && is(&source.color_primaries, "bt2020")
        && is(&source.color_matrix, "bt2020nc")
        && (is(&source.color_transfer, "smpte2084") || is(&source.color_transfer, "arib-std-b67"))
        && !source.has_recorded_canon_log3
}

/// `{ VideoCodec: "hevc", PixelFormat: "yuv422p10le", BitDepth: 10 }`.
fn is_hevc422(source: &MediaInfo) -> bool {
    source.video_codec == "hevc" && source.pixel_format == "yuv422p10le" && source.bit_depth == 10
}

/// `tag == value` for a tag that may be missing.
fn is(tag: &Option<String>, value: &str) -> bool {
    tag.as_deref() == Some(value)
}

/// `path is { } motion && motion.GetMaskCorrection(motion.FirstSourceFrame) is not null`.
fn has_mask_correction_at_its_first_frame(path: Option<&StabilizationPath>) -> Result<bool> {
    Ok(match path {
        Some(motion) => motion.get_mask_correction(motion.first_source_frame())?.is_some(),
        None => false,
    })
}

fn is_verified_theater_editing(source: &MediaInfo, request: &ExportRequest) -> Result<bool> {
    let settings = &request.settings;
    Ok(request.layout == VideoOutputLayout::StereoTheater
        && request.theater_crop == TheaterCrop::Wide
        && request.theater_mode == TheaterDisplayMode::Mode1
        && matches!(request.encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
        && request.encoder.hevc444
        && request.encoder.bit_depth == 10
        && source.width == 3840
        && source.height == 2160
        && is_hevc422(source)
        && is_hdr_profile(source)
        && (request.encoder.codec == VideoCodec::H265 || settings.lens_mask == LensMaskMode::Feathered)
        && settings.color.kind == ColorTransformKind::None
        && settings.output_eye_size_pixels == 1920
        && settings.recorded_equirectangular_orientation.is_none()
        && settings.get_lens_model_with_edits() == settings.lens_model
        && has_mask_correction_at_its_first_frame(settings.stabilization.as_ref())?
        && dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&request.output_path), ".mp4"))
}

fn get_raw_frame_count(source: &MediaInfo, window: &PreciseFrameWindow) -> i64 {
    let available = 0.max(source.estimated_frame_count() - window.first_frame_index);
    available.min(window.frame_count.unwrap_or(available))
}

/// The pipeline of a Cinema RAW Light clip: the frames come from the development session
/// instead of a decoding FFmpeg process.
///
/// One method in the C#. Here its start (the session) and its rest ([`run_raw_frames`]) are two
/// functions, so that the session can be asked afterwards what the device developed.
#[allow(clippy::too_many_arguments)]
fn run_raw_pipeline(
    ffmpeg_path: &str,
    source: &MediaInfo,
    raw_development: &RawDevelopmentSettings,
    request: &ExportRequest,
    theater: Option<&TheaterGeometry>,
    window: &PreciseFrameWindow,
    encoder_arguments: &raw_frame_pipeline::EncoderCommand,
    sink: Option<Box<dyn VideoSink>>,
    mut width: i32,
    mut height: i32,
    progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
    yuv_matrix: &[i64; 12],
    prequantized_rgb10: bool,
    raw444_packing: Option<(i32, bool)>,
    raw_viewing420: bool,
    half_height_stereo360: bool,
    // Not in the C#: receives what the sink reported, when the sink wrote the pictures.
    sink_result: &mut Option<VideoSinkResult>,
    // Not in the C#: the processor choice of the export and its count of device frames.
    device: &ExportDevice,
    // Not in the C#: receives the number of frames the device developed.
    gpu_developed_frames: &mut i64,
) -> Result<RawFramePipelineResult> {
    let settings = &request.settings;
    // `using Sink.VideoSink? ownedSink = sink;`: the sink is dropped (disposed) on every way out.
    let sink_packing: Option<Packing444> =
        sink.as_ref().and_then(|_| precise_nvenc_export::get_verified_raw_packing(source, request, raw_development));
    if sink_packing.is_some() && settings.output_eye_size_pixels < 4096 {
        // These NVIDIA editing sizes sample the original developed raster before packing.
        (width, height) = (source.width, source.height);
    }

    let mut raw = {
        // The session takes the processor choice of the thread that opens it.
        #[cfg(test)]
        let _development = test_state::development_scope();
        CinemaRawDevelopmentSession::new(source, raw_development, &settings.color, width, height, false, settings.lens_model.as_ref(), None, true)?
    };
    raw.end_of_frames_in_order = Some(window.first_frame_index + get_raw_frame_count(source, window));
    // Only the encoder in this process is faster than the four frames decoded at once, and not at its slowest preset.
    raw.decode_for_fast_encoder = sink.is_some() && request.encoder.speed != EncoderSpeed::Slow;
    raw.use_rendering_calibration = true;
    let result = run_raw_frames(
        &mut raw,
        ffmpeg_path,
        source,
        raw_development,
        request,
        theater,
        window,
        encoder_arguments,
        sink,
        sink_packing,
        width,
        height,
        progress,
        cancellation_token,
        yuv_matrix,
        prequantized_rgb10,
        raw444_packing,
        raw_viewing420,
        half_height_stereo360,
        sink_result,
        device,
    )?;
    *gpu_developed_frames = raw.device_developed_frames();
    Ok(result)
}

/// The rest of `RunRawPipelineAsync`, after the development session was opened.
#[allow(clippy::too_many_arguments)]
fn run_raw_frames(
    raw: &mut CinemaRawDevelopmentSession,
    ffmpeg_path: &str,
    source: &MediaInfo,
    raw_development: &RawDevelopmentSettings,
    request: &ExportRequest,
    theater: Option<&TheaterGeometry>,
    window: &PreciseFrameWindow,
    encoder_arguments: &raw_frame_pipeline::EncoderCommand,
    sink: Option<Box<dyn VideoSink>>,
    sink_packing: Option<Packing444>,
    width: i32,
    height: i32,
    progress: Option<EncodingProgress<'_>>,
    cancellation_token: &CancellationToken,
    yuv_matrix: &[i64; 12],
    prequantized_rgb10: bool,
    raw444_packing: Option<(i32, bool)>,
    raw_viewing420: bool,
    half_height_stereo360: bool,
    sink_result: &mut Option<VideoSinkResult>,
    device: &ExportDevice,
) -> Result<RawFramePipelineResult> {
    let settings = &request.settings;
    let eye_match = settings.projected_eye_match(request.layout.is_mono());
    let mut next_frame = window.first_frame_index;
    let last_frame_exclusive = next_frame + get_raw_frame_count(source, window);

    #[cfg(feature = "gpu")]
    let can_project_resident = raw.can_attempt_resident_projection();
    // With a LUT the developed frame goes through the table on the device first (`CudaCubeLut`).
    #[cfg(feature = "gpu")]
    let can_project_through_lut = raw.can_attempt_resident_projection_through_lut();
    let read_frame = |frame: &mut [u8], token: &CancellationToken| -> Result<bool> {
        if next_frame >= last_frame_exclusive {
            return Ok(false);
        }

        let frame_index = next_frame;
        next_frame += 1;
        raw.read_planar_frame(frame_index, frame, token)?;
        Ok(true)
    };

    if raw_viewing420 {
        let eye = settings.output_eye_size_pixels;
        let output_width = settings.output_width_pixels();
        let mut output_height = theater.map_or(eye, TheaterGeometry::height);
        if half_height_stereo360 {
            output_height /= 2;
        }

        let pixels = output_width.checked_mul(output_height).ok_or(Error::Overflow)?;
        let packed_frame_bytes = pixels.checked_mul(3).ok_or(Error::Overflow)? / 2;
        let limited_range = raw_development.color_space == RawColorSpace::Bt709
            && matches!(raw_development.gamma, RawGamma::Bt709 | RawGamma::WideDr | RawGamma::Cmt709 | RawGamma::Canon709);
        let matrix_coefficients = if raw_development.color_space == RawColorSpace::Bt2020 { 9 } else { 1 };
        let mut source_rgb: Option<Vec<u8>> = None;
        let mut projected = vec![0_u8; pixels.checked_mul(3).ok_or(Error::Overflow)? as usize];
        let path: Option<&StabilizationPath> = settings.stabilization.as_ref();
        let mut map: Option<Arc<Vec<Rgb24PreviewSample>>> = None;
        let mut map_picture: Option<Rotation> = None;
        let mut map_mask: Option<Rotation> = None;

        let mut map_for = |frame: i64| -> Result<(Arc<Vec<Rgb24PreviewSample>>, bool)> {
            let picture = path.map(|path| path.get_correction(frame)).transpose()?;
            let mask = path.map(|path| path.get_mask_correction(frame)).transpose()?.flatten();
            let changed = map.is_none() || map_picture != picture || map_mask != mask;
            if changed {
                let requests = precise_remap_requests::create(settings, eye, width, height, picture, mask, theater.is_none())?;
                map = Some(if path.is_none() && !half_height_stereo360 {
                    rgb24_preview_map::get_or_build(&requests, theater, cancellation_token)?
                } else {
                    let previous = map.take().and_then(|samples| Arc::try_unwrap(samples).ok());
                    Arc::new(rgb24_preview_map::build(&requests, theater, cancellation_token, half_height_stereo360, previous, 0, None)?)
                });
                map_picture = picture;
                map_mask = mask;
            }
            Ok((Arc::clone(map.as_ref().expect("the preview map was prepared")), changed))
        };
        #[cfg(feature = "gpu")]
        let mut viewing_projector = if can_project_resident && window.first_frame_index < last_frame_exclusive {
            let _selection = crate::gpu::ProcessorScope::with(device.selection);
            if let Some(context) = crate::gpu::context() {
                let (samples, _) = map_for(window.first_frame_index)?;
                let coordinates = doublefish_gpu::PreviewMap::Raster(Rgb24PreviewSample::gpu_coordinates(&samples));
                doublefish_gpu::PreviewProjector::new(context, width as usize, height as usize, coordinates).ok()
            } else { None }
        } else { None };
        let source_frame_bytes = precise_frame_format::get_frame_bytes(width, height)?;
        let mut project_cpu = |input: &[u8], samples: &[Rgb24PreviewSample], projected: &mut [u8]| -> Result<()> {
            let source_rgb = source_rgb.get_or_insert_with(|| vec![0; source_frame_bytes as usize / 2]);
            r5c_mp4_source_preview::pack_rgb24(input, source_rgb, width, height, cancellation_token)?;
            Ok(rgb24_preview_sampler::resample(source_rgb, width, height, samples, output_width, projected, cancellation_token, true)?)
        };
        let pack = |projected: &mut [u8], output: &mut [u8]| -> Result<()> {
            if let Some(correction) = eye_match {
                correction.apply_stereo_rgb24(projected, output_width as usize);
            }
            if limited_range {
                yuv_code::from_packed_rgb24_to_limited_420(projected, output, output_width, output_height, cancellation_token, false)?;
            } else {
                yuv_code::from_packed_rgb24_to_full_420(projected, output, output_width, output_height, cancellation_token, matrix_coefficients)?;
            }
            Ok(())
        };
        let mut source_frame = window.first_frame_index;
        // A stabilized clip has another map for every frame. Not in the C#: the device builds it.
        #[cfg(feature = "gpu")]
        let mut map_builder = if path.is_some() && theater.is_none() && !half_height_stereo360 && PreciseStabilizedRemap::device_road_allowed() {
            viewing_projector.as_ref().and_then(|projector| GpuMapBuilder::try_create_for_preview(projector, eye))
        } else {
            None
        };
        #[cfg(feature = "gpu")]
        if viewing_projector.is_some() {
            let mut fallback_input = None;
            // Whether the projector holds the map `map_for` gave last.
            let mut map_is_uploaded = true;
            return raw_frame_pipeline::run_generated(ffmpeg_path, encoder_arguments, last_frame_exclusive - source_frame,
                packed_frame_bytes, |output| {
                    let frame = source_frame;
                    source_frame += 1;
                    let built = match (&mut map_builder, path) {
                        (Some(builder), Some(path)) if viewing_projector.is_some() => {
                            let (picture, mask) = (path.get_correction(frame)?, path.get_mask_correction(frame)?);
                            let requests = precise_remap_requests::create(settings, eye, width, height, Some(picture), mask, true)?;
                            let mappers = requests.iter().map(RemapEyeMapper::new).collect::<std::result::Result<Vec<_>, _>>()?;
                            builder.try_build(&mappers, cancellation_token)
                        }
                        _ => false,
                    };
                    map_is_uploaded &= map_builder.is_none();
                    if !built && viewing_projector.is_some() {
                        let (samples, changed) = map_for(frame)?;
                        if (changed || !map_is_uploaded)
                            && viewing_projector.as_mut().is_some_and(|p| p.set_map(Rgb24PreviewSample::gpu_coordinates(&samples)).is_err())
                        {
                            viewing_projector = None;
                        }
                        map_is_uploaded = true;
                    }
                    let has_projector = viewing_projector.is_some();
                    let mut project = |input: crate::gpu::ProjectionInput<'_>| match input {
                        crate::gpu::ProjectionInput::Resident(rgb) => viewing_projector.as_mut().is_some_and(|p| p.project(rgb, &mut projected).is_ok()),
                        crate::gpu::ProjectionInput::Planar(_) => false,
                    };
                    let resident = raw.read_planar_or_project(frame,
                        || fallback_input.get_or_insert_with(|| vec![0; source_frame_bytes as usize]).as_mut_slice(),
                        cancellation_token, has_projector.then_some(&mut project))?;
                    if resident {
                        device.gpu_use.count_projected();
                        device.gpu_use.count_resident_pipe_frame();
                    } else {
                        viewing_projector = None;
                        let (samples, _) = map_for(frame)?;
                        project_cpu(fallback_input.as_deref().expect("development filled the fallback frame"), &samples, &mut projected)?;
                    }
                    pack(&mut projected, output)
                }, progress, cancellation_token);
        }

        return raw_frame_pipeline::run_from_source(
            ffmpeg_path, encoder_arguments, source_frame_bytes, packed_frame_bytes, read_frame,
            &mut |input, output| {
                let (samples, _) = map_for(source_frame)?;
                project_cpu(input, &samples, &mut projected)?;
                source_frame += 1;
                pack(&mut projected, output)
            },
            progress,
            cancellation_token,
        );
    }

    let stabilized = settings.stabilization.is_some();
    // Some smaller editing and DPX presets also sample the original sensor raster. The same
    // projection can consume that resident frame, with the preset's own map and packing.
    #[cfg(feature = "gpu")]
    let full_raster_projection = can_project_resident;
    #[cfg(not(feature = "gpu"))]
    let full_raster_projection = false;
    let device_projection = ((settings.output_eye_size_pixels == 4096 && theater.is_none()) || full_raster_projection)
        && (!stabilized || (theater.is_none() && PreciseStabilizedRemap::device_road_allowed()));
    // GPU seam: doublefish-gpu. `deviceProjection` decides whether the C# asks for a device
    // projector (`exactResampler.TryCreateCudaProjector()`, `resampler.TryCreateCudaProjector(
    // cancellationToken, mapPerFrame: stabilized, yuvMatrix: yuvMatrix, packing: sinkPacking)`).
    // With the cargo feature `gpu` the projectors of `remap::gpu_projectors` answer; without it,
    // and whenever they answer `None`, every frame is projected on the processor, as on a machine
    // without CUDA.
    let supports_exact_dpx = prequantized_rgb10
        || (request.encoder.codec == VideoCodec::DpxSequence
            && request.encoder.bit_depth == 16
            && source.is_r5c_dual_fisheye(settings.lens_model.as_ref()));
    if supports_exact_dpx && (!stabilized || theater.is_none()) {
        let mut exact_resampler = Rgb16DpxResampler::new(
            settings,
            theater.cloned(),
            request.layout.is_mono(),
            width,
            height,
            cancellation_token,
            window.first_frame_index,
            last_frame_exclusive - window.first_frame_index,
            None,
            false,
        )?;
        let source_frame_bytes = to_frame_bytes(exact_resampler.source_frame_bytes())?;
        let output_frame_bytes = to_frame_bytes(exact_resampler.output_frame_bytes())?;
        // `using CudaRgb16DpxProjector? exactProjector = deviceProjection ? exactResampler.TryCreateCudaProjector() : null;`
        let mut exact_projector = if device_projection { try_create_device_dpx_projector(device, &exact_resampler) } else { None };
        #[cfg(feature = "gpu")]
        if can_project_resident || can_project_through_lut {
            if let Some(projector) = exact_projector.take() {
                let projector = RefCell::new(projector);
                let exact_resampler = RefCell::new(exact_resampler);
                return run_projected_raw(
                    raw, window.first_frame_index..last_frame_exclusive, source_frame_bytes, output_frame_bytes, ffmpeg_path, encoder_arguments,
                    // A frame the device refuses (or whose rotations cannot be made) goes to `resample` below, which says why.
                    |_| Ok(()), |source, output| {
                        exact_resampler.borrow_mut().try_resample_resident(source, output, &mut **projector.borrow_mut()).unwrap_or(false)
                    },
                    &mut |input, output| Ok(exact_resampler.borrow_mut().resample(input, output, Some(&mut **projector.borrow_mut()))?),
                    |output| finish_planar_frame(output, settings.output_width_pixels(), eye_match, prequantized_rgb10),
                    device, progress, cancellation_token,
                );
            }
        }
        return raw_frame_pipeline::run_from_source(
            ffmpeg_path,
            encoder_arguments,
            source_frame_bytes,
            output_frame_bytes,
            read_frame,
            &mut |input, output| {
                exact_resampler.resample(input, output, as_dpx_projector(&mut exact_projector))?;
                finish_planar_frame(output, settings.output_width_pixels(), eye_match, prequantized_rgb10)
            },
            progress,
            cancellation_token,
        );
    }

    let resampler = create_resampler(request, theater, PreciseFrameFormat::Rgb, width, height, cancellation_token, None, None)?;
    let source_frame_bytes = to_frame_bytes(resampler.source_frame_bytes())?;
    let output_frame_bytes = to_frame_bytes(resampler.output_frame_bytes())?;
    let (output_width, output_height) = (resampler.output_width_pixels(), resampler.output_height_pixels());
    // `using CudaRgbFrameProjector? projector = deviceProjection ? resampler.TryCreateCudaProjector(cancellationToken,
    // mapPerFrame: stabilized, yuvMatrix: yuvMatrix, packing: sinkPacking) : null;`
    let projector: Option<Box<dyn StabilizedFrameProjector + Send>> = if device_projection {
        let pipe_packing = raw444_packing.map(|(matrix, full)| Packing444::new(matrix, full)).transpose()?;
        try_create_device_projector(device, &resampler, stabilized, yuv_matrix, sink_packing.or(pipe_packing), pipe_packing.is_none(), eye_match, cancellation_token)
    } else {
        None
    };
    // `PreciseStabilizedRemap? stabilizedRemap`: shared by the transform and, on the sink road, `SelectFrame`.
    let mut shared_stabilized_remap: Option<Rc<RefCell<PreciseStabilizedRemap<'_>>>> = None;
    // The projector of a clip without a path: shared by the transform and, on the sink road, `TryProjectYuv`.
    let mut shared_projector: Option<Rc<RefCell<Box<dyn StabilizedFrameProjector + Send>>>> = None;
    let mut transform: Box<RawFrameTransform<'_>> = match &settings.stabilization {
        Some(stabilization) => {
            // The projector, when there is one, gets the map of each frame from the path; see PreciseStabilizedRemap.
            let stabilized_remap = PreciseStabilizedRemap::with_projector(
                stabilization.clone(),
                window.first_frame_index,
                resampler,
                projector,
                Some(Box::new(move |correction, mask_correction| {
                    export_eye_requests(request, width, height, correction, mask_correction)
                })),
                Box::new(move |correction, mask_correction| {
                    create_resampler(
                        request,
                        theater,
                        PreciseFrameFormat::Rgb,
                        width,
                        height,
                        cancellation_token,
                        Some(correction),
                        mask_correction,
                    )
                }),
            );
            let stabilized_remap = Rc::new(RefCell::new(stabilized_remap));
            shared_stabilized_remap = Some(Rc::clone(&stabilized_remap));
            Box::new(move |input: &[u8], output: &mut [u8]| stabilized_remap.borrow_mut().transform(input, output))
        }
        None => match projector {
            // `transform = (input, output) => { if (!projector.TryProject(input, output)) resampler.Resample(input, output); };`
            Some(projector) => {
                let projector = Rc::new(RefCell::new(projector));
                shared_projector = Some(Rc::clone(&projector));
                Box::new(move |input: &[u8], output: &mut [u8]| {
                    if !projector.borrow_mut().try_project(input, output) {
                        resampler.resample(input, output)?;
                    }

                    Ok(())
                })
            }
            None => Box::new(move |input: &[u8], output: &mut [u8]| Ok(resampler.resample(input, output)?)),
        },
    };

    let mut select_frame = shared_stabilized_remap.as_ref()
        .map(|map| move |frame| map.borrow_mut().select_frame(frame));
    let mut device_project_yuv: Option<Box<crate::gpu::ProjectFrame<'_>>> =
        match (&shared_stabilized_remap, &shared_projector) {
            (Some(map), _) if map.borrow().has_projector() => {
                Some(Box::new(move |input, output| map.borrow_mut().try_project_yuv(input, output)))
            }
            (None, Some(projector)) => {
                Some(Box::new(move |input, output| projector.borrow_mut().try_project_yuv(input, output)))
            }
            _ => None,
        };
    // The device matches the eyes between the projection and the packing. A frame it refuses
    // comes from `transform`, whose RGB has to be corrected before it is packed.
    if eye_match.is_some() && (sink.is_some() || raw444_packing.is_some()) {
        let mut project = transform;
        transform = Box::new(move |input, output| {
            project(input, output)?;
            match_planar_eyes(eye_match, output, output_width);
            Ok(())
        });
    }
    if let Some(sink) = sink {
        let (result, finished_sink) = precise_nvenc_export::run(
            sink,
            raw,
            &mut *transform,
            source_frame_bytes as usize,
            output_frame_bytes as usize,
            output_width,
            output_height,
            window.first_frame_index,
            last_frame_exclusive,
            source.frame_rate_fps(),
            progress,
            cancellation_token,
            select_frame.as_mut().map(|select_frame| select_frame as &mut dyn FnMut(i64) -> Result<()>),
            Some(yuv_matrix),
            sink_packing,
            device_project_yuv.as_deref_mut(),
        )?;
        *sink_result = Some(finished_sink);
        return Ok(result);
    }

    // Software HEVC consumes the same 4:4:4 samples as the hardware path in low-aligned words.
    // Fuse resampling and packing on the device for either a resident or a host-developed frame.
    if let Some((matrix, full_range)) = raw444_packing {
        let mut remap = transform;
        transform = Box::new(move |input, output| {
            remap(input, output)?;
            Ok(yuv_code::from_planar_rgb_to_444(output, output_width, output_height, matrix, full_range, cancellation_token, false)?)
        });
        #[cfg(feature = "gpu")]
        if let Some(project_yuv) = device_project_yuv.as_mut() {
            use crate::gpu::{ProjectionInput, YuvDestination, YuvProjection};
            let mut select = |frame| select_frame.as_mut().map_or(Ok(()), |select| select(frame));
            if can_project_resident || can_project_through_lut {
                return run_projected_raw(
                    raw, window.first_frame_index..last_frame_exclusive, source_frame_bytes, output_frame_bytes, ffmpeg_path, encoder_arguments,
                    select, |source, output| matches!(project_yuv(ProjectionInput::Resident(source), YuvDestination::Host(output)), YuvProjection::Host),
                    &mut *transform, |_| Ok(()), device, progress, cancellation_token,
                );
            }
            let mut frame = window.first_frame_index;
            return raw_frame_pipeline::run_from_source(
                ffmpeg_path, encoder_arguments, source_frame_bytes, output_frame_bytes, read_frame,
                &mut |input, output| {
                    select(frame)?;
                    frame += 1;
                    if matches!(project_yuv(ProjectionInput::Planar(input), YuvDestination::Host(output)), YuvProjection::Host) {
                        Ok(())
                    } else { transform(input, output) }
                }, progress, cancellation_token,
            );
        }
    }

    #[cfg(feature = "gpu")]
    if (can_project_resident || can_project_through_lut) && device_project_yuv.is_some() {
        return run_projected_raw(
            raw, window.first_frame_index..last_frame_exclusive, source_frame_bytes, output_frame_bytes, ffmpeg_path, encoder_arguments,
            |frame| shared_stabilized_remap.as_ref().map_or(Ok(()), |map| map.borrow_mut().select_frame(frame)),
            |source, output| match &shared_stabilized_remap {
                Some(map) => map.borrow_mut().try_project_resident(source, output),
                None => shared_projector.as_ref().is_some_and(|projector| projector.borrow_mut().try_project_resident(source, output)),
            },
            &mut *transform,
            |output| finish_planar_frame(output, output_width, eye_match, prequantized_rgb10),
            device, progress, cancellation_token,
        );
    }

    raw_frame_pipeline::run_from_source(
        ffmpeg_path,
        encoder_arguments,
        source_frame_bytes,
        output_frame_bytes,
        read_frame,
        &mut |input, output| {
            transform(input, output)?;
            // A packed frame was corrected inside the transform, before YUV conversion.
            finish_planar_frame(output, output_width, eye_match.filter(|_| raw444_packing.is_none()), prequantized_rgb10)
        },
        progress,
        cancellation_token,
    )
}

/// Develop and project in one GPU queue, then hand the final host frame to FFmpeg's writer.
/// The planar source buffer is only allocated if development or projection declines a frame.
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
fn run_projected_raw(
    raw: &mut CinemaRawDevelopmentSession,
    mut frames: std::ops::Range<i64>,
    source_bytes: i32,
    output_bytes: i32,
    ffmpeg: &str,
    arguments: &raw_frame_pipeline::EncoderCommand,
    mut select: impl FnMut(i64) -> Result<()>,
    mut project: impl FnMut(doublefish_gpu::ResidentRgb16<'_>, &mut [u8]) -> bool,
    transform: &mut RawFrameTransform<'_>,
    mut finish: impl FnMut(&mut [u8]) -> Result<()>,
    device: &ExportDevice,
    progress: Option<EncodingProgress<'_>>,
    token: &CancellationToken,
) -> Result<RawFramePipelineResult> {
    let mut planar = None;
    raw_frame_pipeline::run_generated(ffmpeg, arguments, frames.end - frames.start, output_bytes, |output| {
        let index = frames.next().expect("one output per source frame");
        select(index)?;
        let resident = raw.read_planar_or_project(
            index,
            || planar.get_or_insert_with(|| vec![0; source_bytes as usize]).as_mut_slice(),
            token,
            Some(&mut |source| match source {
                crate::gpu::ProjectionInput::Resident(rgb) => project(rgb, output),
                crate::gpu::ProjectionInput::Planar(_) => false,
            }),
        )?;
        if resident {
            device.gpu_use.count_resident_pipe_frame();
        } else {
            transform(planar.as_deref().expect("development filled the fallback frame"), output)?;
        }
        finish(output)
    }, progress, token)
}

/// For the tests that tell the stages of an export apart: the development of a Cinema RAW Light
/// clip on the processor for the exports of one thread, whatever projects the frames.
#[cfg(test)]
pub(crate) mod test_state {
    use std::cell::Cell;

    use crate::gpu::ProcessorScope;

    thread_local! {
        static DEVELOP_ON_THE_PROCESSOR: Cell<bool> = const { Cell::new(false) };
    }

    pub(super) fn development_scope() -> Option<ProcessorScope> {
        DEVELOP_ON_THE_PROCESSOR.with(Cell::get).then(|| ProcessorScope::new(true))
    }

    /// While it lives, the exports this thread runs develop on the processor.
    pub(crate) struct DevelopOnTheProcessor(());

    impl DevelopOnTheProcessor {
        pub(crate) fn on_this_thread() -> DevelopOnTheProcessor {
            DEVELOP_ON_THE_PROCESSOR.with(|develop| develop.set(true));
            DevelopOnTheProcessor(())
        }
    }

    impl Drop for DevelopOnTheProcessor {
        fn drop(&mut self) {
            DEVELOP_ON_THE_PROCESSOR.with(|develop| develop.set(false));
        }
    }
}

/// Not in the C#, where the choice follows the operation by itself (an `AsyncLocal`): the
/// processor choice of the thread that started the export, taken once, and the count of the
/// frames the device did.
struct ExportDevice {
    #[cfg(feature = "gpu")]
    selection: crate::gpu::ProcessorSelection,
    gpu_use: Arc<GpuUse>,
}

impl ExportDevice {
    fn of_this_thread() -> ExportDevice {
        ExportDevice {
            #[cfg(feature = "gpu")]
            selection: crate::gpu::processor_selection(),
            gpu_use: Arc::new(GpuUse::default()),
        }
    }
}

/// `resampler.TryCreateCudaProjector(cancellationToken, mapPerFrame, yuvMatrix, packing)`: the
/// device projector of a resampler, or `None` when its frames stay on the processor.
#[cfg(feature = "gpu")]
fn try_create_device_projector(
    device: &ExportDevice,
    resampler: &FrameResampler,
    map_per_frame: bool,
    yuv_matrix: &[i64; 12],
    packing: Option<Packing444>,
    left_aligned: bool,
    eye_match: Option<EyeMatch>,
    cancellation_token: &CancellationToken,
) -> Option<Box<dyn StabilizedFrameProjector + Send>> {
    let _selection = crate::gpu::ProcessorScope::with(device.selection);
    let mut projector = if map_per_frame {
        resampler.try_create_gpu_projector(true, Some(yuv_matrix), packing)?
    } else {
        resampler.try_create_static_gpu_projector(Some(yuv_matrix), packing)?
    };
    projector.set_yuv444_left_aligned(left_aligned);
    if let Some(eye_match) = eye_match {
        projector.set_eye_match(eye_match);
    }
    Some(Box::new(projector.count_in(Arc::clone(&device.gpu_use)).with_cancellation(cancellation_token)))
}

/// Without the cargo feature `gpu` there is no device projector, as on a machine without CUDA.
#[cfg(not(feature = "gpu"))]
fn try_create_device_projector(
    _device: &ExportDevice,
    _resampler: &FrameResampler,
    _map_per_frame: bool,
    _yuv_matrix: &[i64; 12],
    _packing: Option<Packing444>,
    _left_aligned: bool,
    _eye_match: Option<EyeMatch>,
    _cancellation_token: &CancellationToken,
) -> Option<Box<dyn StabilizedFrameProjector + Send>> {
    None
}

/// `exactResampler.TryCreateCudaProjector()`: the device projector of an exact resampler, or
/// `None` when its frames stay on the processor.
#[cfg(feature = "gpu")]
fn try_create_device_dpx_projector(device: &ExportDevice, resampler: &Rgb16DpxResampler) -> Option<Box<dyn Rgb16DpxProjector>> {
    let _selection = crate::gpu::ProcessorScope::with(device.selection);
    let projector = resampler.try_create_gpu_projector()?;
    Some(Box::new(projector.count_in(Arc::clone(&device.gpu_use))))
}

/// Without the cargo feature `gpu` there is no device projector, as on a machine without CUDA.
#[cfg(not(feature = "gpu"))]
fn try_create_device_dpx_projector(_device: &ExportDevice, _resampler: &Rgb16DpxResampler) -> Option<Box<dyn Rgb16DpxProjector>> {
    None
}

/// The projector for one call of `Rgb16DpxResampler::resample`.
fn as_dpx_projector(projector: &mut Option<Box<dyn Rgb16DpxProjector>>) -> Option<&mut dyn Rgb16DpxProjector> {
    match projector {
        Some(projector) => Some(&mut **projector),
        None => None,
    }
}

/// Apply clip-wide gains to the right half of each projected G, B, R plane, before
/// padding, 360 stacking, YUV conversion or DPX reduction. The slice may be unaligned.
fn match_planar_eyes(correction: Option<EyeMatch>, pixels: &mut [u8], width: i32) {
    use rayon::prelude::*;
    let Some(correction) = correction else { return };
    let [red, green, blue] = correction.gains();
    let gains = [green, blue, red];
    let row_bytes = width as usize * 2;
    let height = pixels.len() / (3 * row_bytes);
    debug_assert_eq!(pixels.len(), 3 * row_bytes * height);
    pixels.par_chunks_exact_mut(row_bytes).enumerate().with_min_len(8).for_each(|(y, row)| {
        let gain = gains[y / height];
        for sample in row[row_bytes / 2..].chunks_exact_mut(2) {
            let before = u16::from_le_bytes([sample[0], sample[1]]);
            let after = (f32::from(before) * gain + 0.5) as u16;
            sample.copy_from_slice(&after.to_le_bytes());
        }
    });
}

/// Finish the RGB projection before any reduction to the DPX writer's ten-bit words.
fn finish_planar_frame(output: &mut [u8], width: i32, eye_match: Option<EyeMatch>, prequantized_rgb10: bool) -> Result<()> {
    match_planar_eyes(eye_match, output, width);
    if prequantized_rgb10 {
        truncate_dpx_rgb_to_10_bits(output);
    }

    Ok(())
}

pub(crate) fn truncate_dpx_rgb_to_10_bits(frame: &mut [u8]) {
    // Packed DPX retains the upper ten bits of each developed 16-bit channel.
    for word in frame.chunks_exact_mut(2) {
        let reduced = u16::from_le_bytes([word[0], word[1]]) >> 6;
        word.copy_from_slice(&reduced.to_le_bytes());
    }
}

/// Equirectangular output eyes in viewing order, after the user's eye swap and lens edits.
fn export_eye_requests(
    request: &ExportRequest,
    width: i32,
    height: i32,
    correction: Option<Rotation>,
    mask: Option<Rotation>,
) -> Result<Vec<RemapEyeRequest>> {
    let settings = &request.settings;
    let mut eyes = precise_remap_requests::create(settings, settings.output_eye_size_pixels, width, height, correction, mask, true)?;
    if request.layout.is_mono() {
        eyes.truncate(1);
    }
    Ok(eyes)
}

/// Builds the remap maps of the output eyes, from frames of the given (possibly reduced) size to the
/// export size, and the resampler that applies them. Takes a few tenths of a second, once per
/// export.
///
/// (`stabilization` and `mask_stabilization` default to null in the C#.)
#[allow(clippy::too_many_arguments)]
fn create_resampler(
    request: &ExportRequest,
    theater: Option<&TheaterGeometry>,
    format: PreciseFrameFormat,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    cancellation_token: &CancellationToken,
    stabilization: Option<Rotation>,
    mask_stabilization: Option<Rotation>,
) -> Result<FrameResampler> {
    let settings = &request.settings;
    if let Some(theater) = theater {
        let theater_plans = precise_remap_requests::build_theater_plans(
            settings,
            theater,
            request.layout == VideoOutputLayout::MonoTheater,
            frame_width_pixels,
            frame_height_pixels,
            cancellation_token,
            None,
            stabilization,
            mask_stabilization,
        )?;
        return Ok(FrameResampler::new(&theater_plans, format.black_levels(), 0, None)?);
    }

    let eyes = export_eye_requests(request, frame_width_pixels, frame_height_pixels, stabilization, mask_stabilization)?;
    let plans = eyes.iter().map(|eye| remap_map_builder::build(eye, 0, cancellation_token).map(Arc::new))
        .collect::<crate::remap::Result<Vec<_>>>()?;

    Ok(FrameResampler::new(&plans, format.black_levels(), 0, None)?)
}

/// A frame length as the `int` the C# passes on.
fn to_frame_bytes(bytes: usize) -> Result<i32> {
    i32::try_from(bytes).map_err(|_| Error::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::EncoderOptions;
    use crate::calibration::{calibrated_settings, factory_lens_defaults};

    #[test]
    fn eye_match_preserves_left_eye_and_corrects_right_in_gbr_order_before_quantization() {
        let correction = EyeMatch::new([1.25, 1.0, 0.875]).unwrap();
        let settings = ConversionSettings { eye_match: Some(correction), ..Default::default() };
        assert_eq!(settings.projected_eye_match(true), None);
        assert_eq!(ConversionSettings { is_single_fisheye: true, ..settings.clone() }.projected_eye_match(false), None);
        assert_eq!(ConversionSettings { eye_match: EyeMatch::new([1.0; 3]), ..settings.clone() }.projected_eye_match(false), None);

        let mut pixels = [0_u16, 60000, 0, 60000, 40, 100, 40, 100].repeat(3)
            .into_iter().flat_map(u16::to_le_bytes).collect::<Vec<_>>();
        match_planar_eyes(settings.projected_eye_match(false), &mut pixels, 4);
        let values = pixels.chunks_exact(2).map(|p| u16::from_le_bytes([p[0], p[1]])).collect::<Vec<_>>();
        assert_eq!(values, [
            0, 60000, 0, 60000, 40, 100, 40, 100,
            0, 60000, 0, 52500, 40, 100, 35, 88,
            0, 60000, 0, 65535, 40, 100, 50, 125,
        ]);
    }

    #[test]
    fn precise_mono_retains_every_sample_of_the_selected_eye() {
        let source = MediaInfo { width: 128, height: 64, ..Default::default() };
        let lens = factory_lens_defaults::create_model(
            factory_lens_defaults::rf_s_39mm_dual_fisheye(), source.width, source.height, None, None,
        ).unwrap();
        let settings = ConversionSettings {
            output_eye_size_pixels: 32,
            ..calibrated_settings::create(&source, &lens, ProjectionMode::Precise).unwrap()
        };
        let mut request = ExportRequest::new("source.mp4", "out.mp4", settings, EncoderOptions::default());
        let source_frame: Vec<u8> = (0..source.width * source.height * 3)
            .flat_map(|i| ((i * 1789) as u16).to_le_bytes()).collect();
        let render = |request: &ExportRequest| {
            let resampler = create_resampler(
                request, None, PreciseFrameFormat::Rgb, source.width, source.height, &CancellationToken::none(),
                Some(Rotation::new(1.75, -0.5, 0.25)), Some(Rotation::new(0.5, 0.25, 0.0)),
            ).unwrap();
            let mut projected = vec![0; resampler.output_frame_bytes()];
            resampler.resample(&source_frame, &mut projected).unwrap();
            projected
        };
        let mut mono_eyes = Vec::new();
        for swap in [false, true] {
            request.settings.swap_eyes = swap;
            request.layout = VideoOutputLayout::Stereo180;
            let stereo = render(&request);
            let eye_row_bytes = 2 * request.settings.output_eye_size_pixels as usize;
            let expected: Vec<u8> = stereo.chunks_exact(2 * eye_row_bytes)
                .flat_map(|row| row[..eye_row_bytes].iter().copied()).collect();
            for layout in [VideoOutputLayout::Mono180, VideoOutputLayout::Mono360] {
                request.layout = layout;
                assert_eq!(render(&request), expected, "{layout:?}, swap={swap}");
            }
            mono_eyes.push(expected);
        }
        assert_ne!(mono_eyes[0], mono_eyes[1]);
    }
}
