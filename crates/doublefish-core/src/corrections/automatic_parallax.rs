//! Port of src/DoubleFish.Core/Corrections/AutomaticParallax.cs,
//! src/DoubleFish.Core/Corrections/AutomaticParallax.Raw.cs,
//! src/DoubleFish.Core/Corrections/AutomaticParallax.Video.cs and
//! src/DoubleFish.Core/Corrections/AutomaticParallax.Still.cs (the partial class `AutomaticParallax`).
//!
//! Estimates the right eye's alignment by comparing the same scene features in the two eyes of a
//! developed frame. It retains real horizontal disparity from scene depth.
//!
//! A still and a clip that is not Cinema RAW Light are decoded by FFmpeg. A Cinema RAW Light clip
//! is developed by the sessions of the FFmpeg folder, named through the traits of `super::seams`
//! so that the tests can hand out frames of their own.

use std::sync::Arc;

use rayon::prelude::*;

use super::alignment_inspection::AlignmentInspection;
use super::parallax_fit::{self, ParallaxObservation};
use super::parallax_search::{self, StereoParallaxFit};
use super::raw_analysis_frame_reader::RawAnalysisFrameReader;
use super::seams::{CinemaRawSessions, FFmpegSessions, FullDevelopmentOptions};
use super::{
    parallax_descriptor, parallax_feature_grid, parallax_image_matcher, raw_analysis_frame_reader,
    throw_if_cancellation_requested, Error, Result,
};
use crate::api::conversion_settings::is_cinema_raw;
use crate::api::{
    CalibrationSource, ColorTransform, FactoryEyeModel, FactoryLensModel, MediaInfo, RawColorSpace, RawDevelopmentSettings,
    RawGamma, SourcePixel, ViewerEye,
};
use crate::calibration::factory_eye_rotation;
use crate::color::colour_model::ColourModel;
use crate::color::raw_profile_lut::RawProfileLut;
use crate::color::{r5c_avc_vertical_filter, r5c_mp4_display_assist};
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::view_direction::{angles, ViewDirection};
use crate::support::{cmath, dotnet_math};
use crate::{CancellationToken, TimeSpan};

/// An automatic stereo alignment and its median epipolar error.
#[derive(Clone, Debug, PartialEq)]
pub struct AutomaticParallaxResult {
    /// Corrected geometry in the original source resolution.
    pub lens_model: FactoryLensModel,

    /// Number of cross-checked feature correspondences.
    pub matched_features: i32,

    /// Median absolute epipolar error of the factory model.
    pub before_degrees: f64,

    /// Median absolute epipolar error after alignment.
    pub after_degrees: f64,

    /// Diagnostics when the result came from the reference reprojection search.
    pub reference_quality: Option<ParallaxSearchQuality>,

    /// Image and matched points for interactive review. Saved corrections can omit this image.
    pub inspection: Option<Arc<AlignmentInspection>>,

    pub analysis_version: i32,
}

impl AutomaticParallaxResult {
    /// Creates a result without reference diagnostics (the positional constructor of the C# record).
    pub fn new(lens_model: FactoryLensModel, matched_features: i32, before_degrees: f64, after_degrees: f64) -> AutomaticParallaxResult {
        AutomaticParallaxResult {
            lens_model,
            matched_features,
            before_degrees,
            after_degrees,
            reference_quality: None,
            inspection: None,
            analysis_version: 0,
        }
    }
}

/// Diagnostics for the reference reprojection search on independently matched features.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParallaxSearchQuality {
    /// Zero-based source frame used for the selected fit.
    pub source_frame: i64,

    /// Whether the fit passed the reference score and reprojection thresholds.
    pub passed_gate: bool,

    /// Usable pairs per two grid slots.
    pub detection_ratio: f64,

    /// The reference-normalized four-pixel inlier score.
    pub score: f64,

    /// RMS source-pixel error over matches below the 16-pixel cutoff.
    pub reprojection_error_pixels: f64,
}

// ---- AutomaticParallax.cs ----

const ANALYSIS_WIDTH: i32 = 2048;
const RECTIFIED_SIZE: i32 = 512;
const MINIMUM_MATCHES: usize = 24;
const ALREADY_ALIGNED_DEGREES: f64 = 0.08;

/// Estimates a correction from one developed frame. Pass its contiguous 16-bit luma or green
/// plane in source frame order, and the original lens geometry. An uncropped, proportionally
/// resized analysis frame is also accepted.
///
/// `None` when the scene provides too few reliable matches or the fit does not generalize to the
/// held-out matches.
pub fn estimate(
    luma: &[u16],
    width: i32,
    height: i32,
    factory_model: &FactoryLensModel,
    cancellation_token: &CancellationToken,
) -> Result<Option<AutomaticParallaxResult>> {
    Error::throw_if_less_than(width, 1, "width")?;
    Error::throw_if_less_than(height, 1, "height")?;
    if i64::from(width) * i64::from(height) != luma.len() as i64 {
        return Err(Error::argument("A complete contiguous source plane is required.", "luma"));
    }

    throw_if_cancellation_requested(cancellation_token)?;
    if width < 512 || height < 256 || factory_model.source != CalibrationSource::ClipMetadata {
        return Ok(None);
    }

    let proxy_width = ANALYSIS_WIDTH.min(width);
    let proxy_height = (f64::from(height) * f64::from(proxy_width) / f64::from(width)).round_ties_even() as i32;
    let source = raw_analysis_frame_reader::build_proxy(
        luma,
        width,
        height,
        proxy_width,
        proxy_height,
        1,
        0,
        cancellation_token,
        raw_analysis_frame_reader::LOG_SCALE,
    )?;
    estimate_proxy(&source, proxy_width, proxy_height, factory_model, 0, None, cancellation_token)
}

fn estimate_proxy(
    source: &[f32],
    proxy_width: i32,
    proxy_height: i32,
    factory_model: &FactoryLensModel,
    source_frame: i64,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
) -> Result<Option<AutomaticParallaxResult>> {
    let proxy = factory_model.scale_to(proxy_width, proxy_height)?;
    let rectification = Rectification::new(&proxy);
    let left = rectification.build_eye(source, ViewerEye::Left, cancellation_token)?;
    let right = rectification.build_eye(source, ViewerEye::Right, cancellation_token)?;
    let pairs = parallax_image_matcher::r#match(
        &left,
        &right,
        RECTIFIED_SIZE,
        RECTIFIED_SIZE,
        rectification.disparity_search_pixels(),
        rectification.small_search_pixels(),
        cancellation_token,
    )?;
    if pairs.len() < MINIMUM_MATCHES {
        return Ok(None);
    }

    let spread = |value: fn(&parallax_image_matcher::StereoMatch) -> i32| {
        let largest = pairs.iter().map(value).max().unwrap_or(0);
        let smallest = pairs.iter().map(value).min().unwrap_or(0);
        largest - smallest
    };
    if spread(|pair| pair.left_x) < RECTIFIED_SIZE / 4 || spread(|pair| pair.left_y) < RECTIFIED_SIZE / 4 {
        return Ok(None);
    }

    let mut training: Vec<ParallaxObservation> = Vec::new();
    let mut validation: Vec<ParallaxObservation> = Vec::new();
    for (index, pair) in pairs.iter().enumerate() {
        let point = rectification.source_point(pair.right_x, pair.right_y, ViewerEye::Right);
        let observation = ParallaxObservation::new(point, rectification.row_angle(f64::from(pair.left_y)), pair.quality);
        let list = if index % 4 == 0 { &mut validation } else { &mut training };
        list.push(observation);
    }

    let before = median_error(&proxy, &validation);
    let make_result = |lens, after| {
        let to_native = |p: SourcePixel| SourcePixel::new(
            p.x_pixels * f64::from(factory_model.frame_width_pixels) / f64::from(proxy_width),
            p.y_pixels * f64::from(factory_model.frame_height_pixels) / f64::from(proxy_height),
            p.field_angle_degrees,
        );
        let points = pairs.iter().map(|pair| [
            to_native(rectification.source_point(f64::from(pair.left_x), f64::from(pair.left_y), ViewerEye::Left)),
            to_native(rectification.source_point(pair.right_x, pair.right_y, ViewerEye::Right)),
        ]).collect();
        AutomaticParallaxResult {
            inspection: Some(Arc::new(AlignmentInspection::from_luma(source_frame, points, source, proxy_width, proxy_height, 0))),
            ..AutomaticParallaxResult::new(lens, pairs.len() as i32, before, after)
        }
    };
    if let Some(saved) = saved {
        return Ok(Some(make_result(saved.lens_model.clone(), saved.after_degrees)));
    }
    if before <= ALREADY_ALIGNED_DEGREES {
        return Ok(Some(make_result(factory_model.clone(), before)));
    }

    let Some(fitted) = parallax_fit::estimate(&proxy, &training, cancellation_token)? else {
        return Ok(None);
    };

    let after = median_error(&fitted, &validation);
    if after > 0.25 || after >= 0.75 * before {
        return Ok(None);
    }

    let corrected = FactoryLensModel {
        right_eye: FactoryEyeModel {
            center_x_pixels: factory_model.right_eye.center_x_pixels
                + (fitted.right_eye.center_x_pixels - proxy.right_eye.center_x_pixels) * f64::from(factory_model.frame_width_pixels)
                    / f64::from(proxy_width),
            center_y_pixels: factory_model.right_eye.center_y_pixels
                + (fitted.right_eye.center_y_pixels - proxy.right_eye.center_y_pixels) * f64::from(factory_model.frame_height_pixels)
                    / f64::from(proxy_height),
            yaw_degrees: fitted.right_eye.yaw_degrees,
            pitch_degrees: fitted.right_eye.pitch_degrees,
            roll_degrees: fitted.right_eye.roll_degrees,
            ..factory_model.right_eye
        },
        ..factory_model.clone()
    };
    Ok(Some(make_result(corrected, after)))
}

fn median_error(model: &FactoryLensModel, pairs: &[ParallaxObservation]) -> f64 {
    let mut errors: Vec<f64> = pairs.iter().map(|pair| parallax_fit::residual(model, pair).abs()).collect();
    // `Array.Sort(double[])` puts values that are not numbers first; `total_cmp` puts them last.
    errors.sort_by(|first, second| match (first.is_nan(), second.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Less,
        (false, true) => std::cmp::Ordering::Greater,
        (false, false) => first.total_cmp(second),
    });
    (errors[(errors.len() - 1) / 2] + errors[errors.len() / 2]) / 2.0
}

struct Rectification<'model> {
    model: &'model FactoryLensModel,
    step: f64,
    left_rotation: RotationMatrix,
    right_rotation: RotationMatrix,
}

impl<'model> Rectification<'model> {
    fn new(model: &'model FactoryLensModel) -> Rectification<'model> {
        Rectification {
            model,
            step: dotnet_math::min(140.0, 0.9 * model.fov_degrees) / f64::from(RECTIFIED_SIZE),
            left_rotation: factory_eye_rotation::to_matrix(&model.left_eye),
            right_rotation: factory_eye_rotation::to_matrix(&model.right_eye),
        }
    }

    fn disparity_search_pixels(&self) -> i32 {
        // `Math.Clamp(int, int, int)`.
        (((2.0 * angles::to_degrees(cmath::atan(self.model.baseline_millimetres / 300.0)) + 6.0) / self.step).ceil() as i32)
            .clamp(30, RECTIFIED_SIZE / 3)
    }

    fn small_search_pixels(&self) -> i32 {
        ((6.0 / self.step).ceil() as i32).clamp(6, RECTIFIED_SIZE / 10)
    }

    fn row_angle(&self, y: f64) -> f64 {
        (f64::from(RECTIFIED_SIZE) / 2.0 - y - 0.5) * self.step
    }

    fn source_point(&self, x: f64, y: f64, eye: ViewerEye) -> SourcePixel {
        // Rotate about the same left/right baseline for the row axis.
        // Cameras separated by that baseline share this angle, regardless of depth.
        let horizontal = angles::to_radians((x + 0.5 - f64::from(RECTIFIED_SIZE) / 2.0) * self.step);
        let vertical = angles::to_radians(self.row_angle(y));
        let lateral = cmath::cos(horizontal);
        let rig = ViewDirection::new(cmath::sin(horizontal), lateral * cmath::sin(vertical), lateral * cmath::cos(vertical));
        let lens = if eye == ViewerEye::Left { self.left_rotation } else { self.right_rotation }.apply(rig);
        self.model.project_lens_direction_to_source(eye, lens.right, lens.up, lens.forward)
    }

    fn build_eye(&self, source: &[f32], eye: ViewerEye, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
        let width = self.model.frame_width_pixels;
        let height = self.model.frame_height_pixels;
        let mut image = vec![0_f32; (RECTIFIED_SIZE * RECTIFIED_SIZE) as usize];
        for y in 0..RECTIFIED_SIZE {
            throw_if_cancellation_requested(cancellation_token)?;
            for x in 0..RECTIFIED_SIZE {
                let location = self.source_point(f64::from(x), f64::from(y), eye);
                let px = location.x_pixel_index();
                let py = location.y_pixel_index();
                if !(px >= 0.0 && px < f64::from(width - 1) && py >= 0.0 && py < f64::from(height - 1))
                    || location.field_angle_degrees > self.model.fov_degrees / 2.0
                {
                    continue;
                }

                let ox = px as i32;
                let oy = py as i32;
                let offset = (oy * width + ox) as usize;
                let stride = width as usize;
                let fx = px - f64::from(ox);
                let fy = py - f64::from(oy);
                // The differences are single precision; they are widened for the products.
                let top = f64::from(source[offset]) + f64::from(source[offset + 1] - source[offset]) * fx;
                let bottom = f64::from(source[offset + stride])
                    + f64::from(source[offset + stride + 1] - source[offset + stride]) * fx;
                image[(y * RECTIFIED_SIZE + x) as usize] = (top + (bottom - top) * fy) as f32;
            }
        }

        Ok(image)
    }
}

// ---- AutomaticParallax.Raw.cs ----

const REFERENCE_ANALYSIS_WIDTH: i32 = 4096;
const INSTALLED_R5C_RAW_RASTER_VERSION: i32 = 16;
const MODEL_RAW_RASTER_VERSION: i32 = 32;
const ANALYSIS_PROVIDER_VERSION_MASK: i32 = 48;
const INDEPENDENT_ANALYSIS_VERSION_MASK: i32 = 15;

/// Estimates stereo alignment from a JPEG still or from the middle, third and quarter source
/// frames of a video (`EstimateAsync` in the C#). The supplied time is used for independent RAW
/// alignment when the reference search is unavailable.
pub fn estimate_for(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> Result<Option<AutomaticParallaxResult>> {
    estimate_for_with_sessions(source, native_factory_model, time, cancellation_token, &FFmpegSessions)
}

/// Re-detect the correspondences on the original analysis frame for a previously saved fit.
/// The caller's fitted geometry and edit settings are never replaced.
pub fn inspect_saved(
    source: &MediaInfo,
    factory: &FactoryLensModel,
    saved: &AutomaticParallaxResult,
    analysis_time: Option<TimeSpan>,
    token: &CancellationToken,
) -> Result<Option<Arc<AlignmentInspection>>> {
    if saved.reference_quality.is_none() && analysis_time.is_none() && !source.is_still_image {
        return Ok(None);
    }
    let restored = estimate_clip(source, factory, analysis_time.unwrap_or(TimeSpan::ZERO), Some(saved), token, &FFmpegSessions)?;
    Ok(restored.and_then(|result| result.inspection))
}

/// [`estimate_for`] with the Cinema RAW Light classes it develops a clip with (see `super::seams`).
pub(crate) fn estimate_for_with_sessions(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<AutomaticParallaxResult>> {
    // `ArgumentOutOfRangeException.ThrowIfLessThan(time, TimeSpan.Zero)`.
    if time < TimeSpan::ZERO {
        return Err(Error::argument_out_of_range(
            format!("time ('{}') must be greater than or equal to '00:00:00'.", time_span_text(time)),
            "time",
        ));
    }

    throw_if_cancellation_requested(cancellation_token)?;
    if native_factory_model.source != CalibrationSource::ClipMetadata || source.width < 512 || source.height < 256 {
        return Ok(None);
    }

    let estimate = estimate_clip(source, native_factory_model, time, None, cancellation_token, cinema_raw)?;
    Ok(estimate.map(|result| AutomaticParallaxResult {
        analysis_version: result.analysis_version | get_independent_analysis_version(source, native_factory_model),
        ..result
    }))
}

/// `TimeSpan.ToString()`: `[-][d.]hh:mm:ss[.fffffff]`.
fn time_span_text(time: TimeSpan) -> String {
    const TICKS_PER_SECOND: u64 = 10_000_000;
    let ticks = time.ticks().unsigned_abs();
    let (seconds, fraction) = (ticks / TICKS_PER_SECOND, ticks % TICKS_PER_SECOND);
    let (days, hours, minutes, seconds) = (seconds / 86_400, seconds / 3_600 % 24, seconds / 60 % 60, seconds % 60);
    let mut text = String::new();
    if time.ticks() < 0 {
        text.push('-');
    }

    if days != 0 {
        text.push_str(&format!("{days}."));
    }

    text.push_str(&format!("{hours:02}:{minutes:02}:{seconds:02}"));
    if fraction != 0 {
        text.push_str(&format!(".{fraction:07}"));
    }

    text
}

/// `EstimateClipAsync`.
fn estimate_clip(
    source: &MediaInfo,
    native_factory_model: &FactoryLensModel,
    time: TimeSpan,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<AutomaticParallaxResult>> {
    if source.is_still_image {
        return estimate_still(source, native_factory_model, saved, cancellation_token);
    }

    if !is_cinema_raw(source) {
        return estimate_video(source, native_factory_model, saved, cancellation_token);
    }

    if !source.frame_rate.is_valid() {
        return Ok(None);
    }

    if parallax_search::supports(native_factory_model) && saved.is_none_or(|fit| fit.reference_quality.is_some()) {
        let (supported, canonical) =
            try_estimate_from_calibrated_development(source, native_factory_model, saved, cancellation_token, cinema_raw)?;
        if supported {
            return Ok(canonical);
        }

        if source.estimated_frame_count() > 0 {
            if let Some(reference) =
                estimate_from_reduced_development(source, native_factory_model, saved, cancellation_token, cinema_raw)?
            {
                return Ok(Some(reference));
            }
        }
    }

    if saved.is_some_and(|fit| fit.reference_quality.is_some()) {
        return Ok(None);
    }
    let mut reader = RawAnalysisFrameReader::open(source, ANALYSIS_WIDTH, cancellation_token, cinema_raw)?;
    let frame_index = cinema_raw.get_preview_frame_index(source, time);
    let proxy = reader.read(frame_index, cancellation_token)?;
    estimate_proxy(&proxy, reader.width(), reader.height(), native_factory_model, frame_index, saved, cancellation_token)
}

/// `TryEstimateFromCalibratedDevelopmentAsync`, as (supported, result).
fn try_estimate_from_calibrated_development(
    source: &MediaInfo,
    model: &FactoryLensModel,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<(bool, Option<AutomaticParallaxResult>)> {
    if source.width != model.frame_width_pixels || source.height != model.frame_height_pixels {
        return Ok((false, None));
    }

    let mut table = get_installed_raw_parallax_table(source, model);
    let mut raster_version = if table.is_some() { INSTALLED_R5C_RAW_RASTER_VERSION } else { 0 };
    if table.is_none() {
        if let Some(colour_model) = get_raw_parallax_colour_model(source, model) {
            // A cold model can take several seconds to build its table. (The C# keeps it off the desktop dispatcher.)
            table = RawProfileLut::model_output(RawColorSpace::Bt709, RawGamma::Bt709, &colour_model)?;
            throw_if_cancellation_requested(cancellation_token)?;
            if table.is_some() {
                raster_version = get_raw_parallax_colour_model_version(&colour_model);
            }
        }
    }

    let use_full_quality_forward_response = table.is_some();
    let session = cinema_raw.try_open_full_development(
        source,
        &RawDevelopmentSettings::default(),
        cancellation_token,
        &FullDevelopmentOptions {
            lens: if use_full_quality_forward_response { Some(model) } else { None },
            use_rendering_calibration: use_full_quality_forward_response,
            ..FullDevelopmentOptions::default()
        },
    )?;
    let Some(mut session) = session else {
        return Ok((false, None));
    };

    let table = match table {
        Some(table) => table,
        None => RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::Bt709)?,
    };
    let (first_row, end_row) = parallax_feature_grid::native_analysis_rows(source.width, source.height);
    let frame_count = i64::from(session.frame_count());
    // `ReadLumaAsync`.
    let read_luma = |frame_index: i64, luma: &mut Vec<f32>| -> Result<bool> {
        let Some(developed) = session.try_develop(frame_index, cancellation_token)? else {
            return Ok(false);
        };

        // `luma ??= new float[source.Width * (endRow - firstRow)]`.
        luma.resize((source.width * (end_row - first_row)) as usize, 0.0);
        fill_calibrated_analysis_luma(developed.rgb, luma, source.width, first_row, end_row, &table, cancellation_token)?;
        Ok(true)
    };
    let estimate =
        estimate_reference(frame_count, source.width, source.height, model, read_luma, true, cancellation_token, first_row, saved)?;
    Ok(match estimate {
        (supported, Some(result)) if raster_version != 0 => {
            (supported, Some(AutomaticParallaxResult { analysis_version: raster_version, ..result }))
        }
        estimate => estimate,
    })
}

/// `EstimateFromReducedDevelopmentAsync`.
fn estimate_from_reduced_development(
    source: &MediaInfo,
    model: &FactoryLensModel,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
    cinema_raw: &dyn CinemaRawSessions,
) -> Result<Option<AutomaticParallaxResult>> {
    let (width, height) = reduced_development_size(source);
    let mut session =
        cinema_raw.open_reduced_development(source, &RawDevelopmentSettings::default(), &ColorTransform::none(), width, height)?;
    let mut frame = cinema_raw.allocate_frame(width, height)?;
    // `ReadLumaAsync`.
    let read_luma = |frame_index: i64, luma: &mut Vec<f32>| -> Result<bool> {
        session.read_planar_frame(frame_index, &mut frame, cancellation_token)?;
        *luma = reference_luma(&frame, width, height, cancellation_token)?;
        Ok(true)
    };
    let estimate =
        estimate_reference(source.estimated_frame_count(), width, height, model, read_luma, false, cancellation_token, 0, saved)?;
    Ok(estimate.1)
}

/// The size of the reduced development of `EstimateFromReducedDevelopmentAsync`, as (width, height).
fn reduced_development_size(source: &MediaInfo) -> (i32, i32) {
    let width = REFERENCE_ANALYSIS_WIDTH.min(source.width);
    let height = (f64::from(source.height) * f64::from(width) / f64::from(source.width)).round_ties_even() as i32;
    (width, height)
}

fn get_installed_raw_parallax_table(source: &MediaInfo, model: &FactoryLensModel) -> Option<Arc<RawProfileLut>> {
    if is_r5c_raw_parallax_eligible(source, model) {
        RawProfileLut::installed_r5c_parallax_table()
    } else {
        None
    }
}

fn get_raw_parallax_colour_model(source: &MediaInfo, model: &FactoryLensModel) -> Option<Arc<ColourModel>> {
    if is_r5c_raw_parallax_eligible(source, model) {
        RawProfileLut::compatible_output_colour_model(RawColorSpace::Bt709, RawGamma::Bt709)
            .expect("BT.709 with the BT.709 gamma has an R5 C calibration")
    } else {
        None
    }
}

fn get_raw_parallax_provider_version(source: &MediaInfo, model: &FactoryLensModel) -> i32 {
    if get_installed_raw_parallax_table(source, model).is_some() {
        INSTALLED_R5C_RAW_RASTER_VERSION
    } else if let Some(colour_model) = get_raw_parallax_colour_model(source, model) {
        get_raw_parallax_colour_model_version(&colour_model)
    } else {
        0
    }
}

fn get_raw_parallax_colour_model_version(model: &ColourModel) -> i32 {
    // Keep the lower six bits for the analysis algorithm and provider. The rest holds a stable model fingerprint.
    const MODEL_FINGERPRINT_MASK: u32 = 0x01ff_ffff;
    let model_fingerprint = u32::from_str_radix(&model.identity()[..8], 16)
        .expect("the identity of a model is hexadecimal digits")
        & MODEL_FINGERPRINT_MASK;
    ((model_fingerprint as i32) << 6) | MODEL_RAW_RASTER_VERSION
}

fn is_r5c_raw_parallax_eligible(source: &MediaInfo, model: &FactoryLensModel) -> bool {
    !source.is_still_image
        && source.width == 8192
        && source.height == 4320
        && source.bit_depth == 12
        && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
        && source.frame_rate.is_valid()
        && is_cinema_raw(source)
        && model.source == CalibrationSource::ClipMetadata
        && model.is_eos_r5c
        && model.frame_width_pixels == 8192
        && model.frame_height_pixels == 4320
        && source.is_r5c_dual_fisheye(Some(model))
        && parallax_search::supports(model)
}

/// `EstimateReferenceAsync`: the reference search on up to three frames of the clip, as
/// (supported, result).
///
/// `read_luma(frame_index, luma)` puts the linear luma of a frame into `luma` (the plane, or with
/// `first_luma_row` its rows from that row on) and returns false where the C# callback returns
/// null, which ends the estimate as unsupported. The buffer is kept between frames, so a reader
/// can fill it in place.
#[allow(clippy::too_many_arguments)]
fn estimate_reference(
    frame_count: i64,
    width: i32,
    height: i32,
    model: &FactoryLensModel,
    mut read_luma: impl FnMut(i64, &mut Vec<f32>) -> Result<bool>,
    allow_low_quality_result: bool,
    cancellation_token: &CancellationToken,
    first_luma_row: i32,
    saved: Option<&AutomaticParallaxResult>,
) -> Result<(bool, Option<AutomaticParallaxResult>)> {
    let mut chosen: Option<(f64, AutomaticParallaxResult)> = None;
    let mut linear_luma: Vec<f32> = Vec::new();
    for attempt in 0..3 {
        let frame_index = saved.and_then(|fit| fit.reference_quality).map_or_else(
            || reference_frame(frame_count, attempt), |quality| quality.source_frame,
        );
        if saved.is_some() && (frame_index < 0 || (frame_count > 0 && frame_index >= frame_count)) {
            return Ok((true, None));
        }
        if !read_luma(frame_index, &mut linear_luma)? {
            return Ok((false, None));
        }

        let matches = parallax_feature_grid::r#match(&linear_luma, width, height, model, cancellation_token, first_luma_row)?;
        if let Some(saved) = saved {
            return Ok((true, reinspect_reference(saved, &matches, &linear_luma, width, height, first_luma_row, frame_index)));
        }
        let Some(candidate) =
            parallax_search::estimate(model, &matches.pairs, matches.cell_count, attempt == 2, cancellation_token)?
        else {
            continue;
        };

        // The full-size reference can apply its best low-score fit as Result=2.
        // The reduced-resolution matcher requires epipolar agreement on a failing fit.
        if !allow_low_quality_result
            && !candidate.passed_gate
            && !(candidate.after_degrees <= 0.35 && candidate.after_degrees <= candidate.before_degrees + 0.05)
        {
            continue;
        }

        let passed_gate = candidate.passed_gate;
        if passed_gate || chosen.as_ref().is_none_or(|(error, _)| candidate.error16 < *error) {
            let inspection = AlignmentInspection::from_luma(frame_index, matches.matched_points(), &linear_luma, width, height, first_luma_row);
            chosen = Some((candidate.error16, create_reference_result(&candidate, inspection)));
        }

        if passed_gate {
            break;
        }
    }

    Ok((true, chosen.map(|(_, result)| result)))
}

fn reinspect_reference(
    saved: &AutomaticParallaxResult,
    matches: &parallax_feature_grid::ParallaxFeatures,
    luma: &[f32],
    width: i32,
    height: i32,
    first_row: i32,
    frame: i64,
) -> Option<AutomaticParallaxResult> {
    let points = matches.matched_points();
    if points.is_empty() {
        return None;
    }
    let inspection = AlignmentInspection::from_luma(frame, points, luma, width, height, first_row);
    Some(AutomaticParallaxResult { inspection: Some(Arc::new(inspection)), ..saved.clone() })
}

fn create_reference_result(fit: &StereoParallaxFit, inspection: AlignmentInspection) -> AutomaticParallaxResult {
    AutomaticParallaxResult {
        reference_quality: Some(ParallaxSearchQuality {
            source_frame: inspection.source_frame,
            passed_gate: fit.passed_gate,
            detection_ratio: fit.detection_ratio,
            score: fit.score,
            reprojection_error_pixels: fit.error16,
        }),
        inspection: Some(Arc::new(inspection)),
        ..AutomaticParallaxResult::new(
            FactoryLensModel { has_reference_parallax_correction: true, ..fit.lens_model.clone() },
            fit.feature_count,
            fit.before_degrees,
            fit.after_degrees,
        )
    }
}

/// The frame of the given attempt: the middle, the third and the quarter of the clip.
pub(crate) fn reference_frame(frame_count: i64, attempt: i32) -> i64 {
    frame_count / i64::from(attempt + 2)
}

/// `FillCalibratedAnalysisLuma`: the linear luma of the rows `first_row..end_row` of a developed
/// frame of packed RGB (16 bits per channel) through an output table, into `luma` (whose first
/// row is `first_row`).
fn fill_calibrated_analysis_luma(
    packed_rgb: &[u16],
    luma: &mut [f32],
    width: i32,
    first_row: i32,
    end_row: i32,
    table: &RawProfileLut,
    cancellation_token: &CancellationToken,
) -> Result<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    if end_row <= first_row {
        return Ok(());
    }

    let stride = width as usize;
    let rows = (end_row - first_row) as usize;
    luma[..rows * stride].par_chunks_mut(stride).enumerate().try_for_each(|(offset, row_luma)| {
        throw_if_cancellation_requested(cancellation_token)?;
        let row = first_row as usize + offset;
        let rgb = &packed_rgb[row * stride * 3..(row + 1) * stride * 3];
        let mut mapped = [0_u16; 3];
        for (x, output) in row_luma.iter_mut().enumerate() {
            let pixel = x * 3;
            table.sample(rgb[pixel], rgb[pixel + 1], rgb[pixel + 2], &mut mapped);
            *output = parallax_descriptor::linear_luma(
                i32::from(mapped[0] >> 8),
                i32::from(mapped[1] >> 8),
                i32::from(mapped[2] >> 8),
            );
        }

        Ok(())
    })
}

/// `ReferenceLuma`: the linear luma of a planar frame of 16-bit words in the order G, B, R.
fn reference_luma(planar: &[u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
    let samples = (width * height) as usize;
    let mut luma = vec![0_f32; samples];
    // `MemoryMarshal.Cast<byte, ushort>` on the little-endian machines the engine runs on.
    let word = |index: usize| i32::from(u16::from_le_bytes([planar[2 * index], planar[2 * index + 1]]));
    for_luma_rows(&mut luma, width, height, cancellation_token, |index| {
        let red = (word(2 * samples + index) + 128) / 257;
        let green = (word(index) + 128) / 257;
        let blue = (word(samples + index) + 128) / 257;
        parallax_descriptor::linear_luma(red, green, blue)
    })?;
    Ok(luma)
}

/// `Parallel.For(0, height, options, row => ...)` over the rows of a luma plane, where every
/// sample depends only on its index.
fn for_luma_rows(
    luma: &mut [f32],
    width: i32,
    height: i32,
    cancellation_token: &CancellationToken,
    sample: impl Fn(usize) -> f32 + Send + Sync,
) -> Result<()> {
    throw_if_cancellation_requested(cancellation_token)?;
    if width <= 0 || height <= 0 {
        return Ok(());
    }

    let stride = width as usize;
    luma.par_chunks_mut(stride).enumerate().try_for_each(|(row, output)| {
        throw_if_cancellation_requested(cancellation_token)?;
        let first = row * stride;
        for (column, value) in output.iter_mut().enumerate() {
            *value = sample(first + column);
        }

        Ok(())
    })
}

// ---- AutomaticParallax.Video.cs ----

/// Whether the clip can be analyzed using its ordinary decoded video frames.
pub fn supports_video(source: &MediaInfo, model: &FactoryLensModel) -> bool {
    !source.is_still_image
        && !is_cinema_raw(source)
        && source.width >= 512
        && source.height >= 256
        && source.frame_rate.is_valid()
        && source.estimated_frame_count() > 0
        && model.frame_width_pixels == source.width
        && model.frame_height_pixels == source.height
        && model.source == CalibrationSource::ClipMetadata
        && parallax_search::supports(model)
}

pub(crate) fn get_analysis_version(source: &MediaInfo, model: &FactoryLensModel) -> i32 {
    get_independent_analysis_version(source, model) | get_raw_parallax_provider_version(source, model)
}

pub fn can_restore_analysis_version(
    source: &MediaInfo,
    model: &FactoryLensModel,
    version: i32,
    explicitly_imported: bool,
) -> bool {
    let independent = get_independent_analysis_version(source, model);
    let current = independent | get_raw_parallax_provider_version(source, model);
    // Provider selection changes how the fit was found. The imported eye geometry uses the same contract.
    let provider = version & !INDEPENDENT_ANALYSIS_VERSION_MASK;
    version == current
        || (explicitly_imported
            && is_r5c_raw_parallax_eligible(source, model)
            && (version & INDEPENDENT_ANALYSIS_VERSION_MASK) == independent
            && (provider == 0
                || provider == INSTALLED_R5C_RAW_RASTER_VERSION
                || (version >= 0 && (provider & ANALYSIS_PROVIDER_VERSION_MASK) == MODEL_RAW_RASTER_VERSION)))
}

fn get_independent_analysis_version(source: &MediaInfo, model: &FactoryLensModel) -> i32 {
    const NATIVE_SERIAL_TIE_VERSION: i32 = 4;
    const QUANTIZED_MP4_RASTER_VERSION: i32 = 8;
    let raster_version = if r5c_mp4_display_assist::resolve(source, Some(model)).is_some() {
        QUANTIZED_MP4_RASTER_VERSION
    } else if source.is_r5c_dual_fisheye_mp4(Some(model)) && r5c_avc_vertical_filter::matches_source(source) {
        3
    } else {
        0
    };
    if parallax_search::uses_native_serial_tie_order(model) {
        NATIVE_SERIAL_TIE_VERSION | raster_version
    } else {
        raster_version
    }
}

/// `EstimateVideoAsync`.
fn estimate_video(
    source: &MediaInfo,
    model: &FactoryLensModel,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
) -> Result<Option<AutomaticParallaxResult>> {
    use super::recorded_log_parallax_raster;
    use crate::color::lut_provider;
    use crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter;
    use crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist;
    use crate::ffmpeg::precise_frame_format::PreciseFrameFormat;
    use crate::ffmpeg::{precise_decode_command, precise_frame_window};

    if !supports_video(source, model) {
        return Ok(None);
    }

    let use_recorded_log_raster = recorded_log_parallax_raster::supports(source, cancellation_token)?;
    let display_transform = r5c_mp4_display_assist::resolve(source, Some(model));
    let mp4_assist = display_transform.and_then(|look| R5CMp4ViewAssist::try_create(source, Some(&ColorTransform::from_built_in(look))));
    let mut mp4_converter = mp4_assist.and_then(|assist| assist.create_converter(source, cancellation_token));
    if mp4_converter.is_none()
        && source.color_transfer.as_deref() == Some("bt709")
        && !source.has_recorded_canon_log3
        && source.is_r5c_dual_fisheye_mp4(Some(model))
    {
        mp4_converter = R5CMp4RgbConverter::try_create(source, &ColorTransform::none(), cancellation_token, true, false, false);
    }

    let mut display_filter: Option<String> = None;
    if mp4_converter.is_none() {
        if let Some(built_in) = display_transform {
            let assist = ColorTransform::from_built_in(built_in);
            display_filter = Some(
                precise_decode_command::build_conversion_to_raw_frames(
                    source,
                    PreciseFrameFormat::Rgb,
                    lut_provider::get_lut_path(&assist)?.as_deref(),
                    lut_provider::expects_full_range_code_values(&assist),
                    source.width,
                    source.height,
                    lut_provider::shares_input_chroma_pairs(source, &assist),
                )? + ",format=rgb24",
            );
        }
    }

    // `ReadLumaAsync`.
    let read_luma = |frame_index: i64, luma: &mut Vec<f32>| -> Result<bool> {
        let frame_seek = source.video_start_time + TimeSpan::from_seconds((frame_index as f64 - 0.5) / source.frame_rate_fps());
        let seek = if frame_seek <= TimeSpan::ZERO {
            None
        } else {
            Some(precise_frame_window::at_or_after_on_the_video_clock(frame_seek, source.video_time_base)?)
        };
        if use_recorded_log_raster {
            if let Some(raster) = recorded_log_parallax_raster::try_read(source, seek, cancellation_token)? {
                *luma = raster;
                return Ok(true);
            }
        }

        *luma = match &mp4_converter {
            Some(mp4_converter) => read_r5c_mp4_luma(source, seek, mp4_converter, mp4_assist, cancellation_token)?,
            None => read_decoded_luma(source, seek, cancellation_token, display_filter.as_deref())?,
        };
        Ok(true)
    };
    let estimate = estimate_reference(
        source.estimated_frame_count(),
        source.width,
        source.height,
        model,
        read_luma,
        true,
        cancellation_token,
        0,
        saved,
    )?;
    Ok(estimate.1)
}

/// `ReadR5CMp4LumaAsync`.
fn read_r5c_mp4_luma(
    source: &MediaInfo,
    seek: Option<TimeSpan>,
    converter: &crate::color::r5c_mp4_rgb_converter::R5CMp4RgbConverter,
    assist: Option<&crate::color::r5c_mp4_view_assist::R5CMp4ViewAssist>,
    cancellation_token: &CancellationToken,
) -> Result<Vec<f32>> {
    use crate::ffmpeg::{ffmpeg_errors, ffmpeg_installation, ffmpeg_process, precise_decode_command};

    let pixel_format = format!("+{}", source.pixel_format);
    let mut command_error = None;
    let frame = ffmpeg_process::run_and_capture_raw_video(
        &ffmpeg_installation::locate()?.ffmpeg_path,
        |output| match precise_decode_command::build(source, seek, None, "null", Some(1), &pixel_format, output, false) {
            Ok(arguments) => arguments,
            // The C# builder throws inside the call; the run then has nothing to decode.
            Err(error) => {
                command_error = Some(error);
                vec!["-version".to_string()]
            }
        },
        converter.source_frame_bytes() as i32,
        cancellation_token,
    )?;
    if let Some(error) = command_error {
        return Err(error.into());
    }

    if frame.exit_code != 0 {
        return Err(ffmpeg_errors::create(
            "FFmpeg could not decode the frame for parallax analysis",
            frame.exit_code,
            &frame.standard_error,
        )
        .into());
    }

    if frame.standard_output.len() != converter.source_frame_bytes() {
        return Err(Error::invalid_data("FFmpeg did not decode a complete camera frame for parallax analysis."));
    }

    let mut rgb = vec![0_u8; converter.destination_frame_bytes()];
    converter.convert(&frame.standard_output, &mut rgb)?;
    if let Some(assist) = assist {
        assist.apply_in_place(&mut rgb, source.width, source.height, cancellation_token, false)?;
    }

    r5c_mp4_luma(&rgb, source.width, source.height, cancellation_token)
}

/// The loop at the end of `ReadR5CMp4LumaAsync`: the linear luma of a planar frame of
/// little-endian 16-bit words in the order G, B, R.
fn r5c_mp4_luma(rgb: &[u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
    let pixels = (width * height) as usize;
    let mut luma = vec![0_f32; pixels];
    // `MemoryMarshal.Cast<byte, ushort>` on the little-endian machines the engine runs on.
    let plane = |index: usize| i32::from(u16::from_le_bytes([rgb[2 * index], rgb[2 * index + 1]]));
    for_luma_rows(&mut luma, width, height, cancellation_token, |pixel| {
        // The stereo fitter consumes the high byte of each packed camera component.
        parallax_descriptor::linear_luma(plane(2 * pixels + pixel) >> 8, plane(pixel) >> 8, plane(pixels + pixel) >> 8)
    })?;
    Ok(luma)
}

// ---- AutomaticParallax.Still.cs ----

/// `EstimateStillAsync`.
fn estimate_still(
    source: &MediaInfo,
    model: &FactoryLensModel,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
) -> Result<Option<AutomaticParallaxResult>> {
    if !parallax_search::supports(model) {
        return Ok(None);
    }

    let luma = read_decoded_luma(source, None, cancellation_token, None)?;
    estimate_still_luma(&luma, source, model, saved, cancellation_token)
}

/// The part of `EstimateStillAsync` after the picture was decoded.
fn estimate_still_luma(
    luma: &[f32],
    source: &MediaInfo,
    model: &FactoryLensModel,
    saved: Option<&AutomaticParallaxResult>,
    cancellation_token: &CancellationToken,
) -> Result<Option<AutomaticParallaxResult>> {
    let matches = parallax_feature_grid::r#match(luma, source.width, source.height, model, cancellation_token, 0)?;
    if let Some(saved) = saved {
        return Ok(reinspect_reference(saved, &matches, luma, source.width, source.height, 0, 0));
    }
    // The still path analyzes the one picture and uses the best fit even if the quality gate fails.
    let fit = parallax_search::estimate(model, &matches.pairs, matches.cell_count, true, cancellation_token)?;
    Ok(fit.map(|fit| {
        let inspection = AlignmentInspection::from_luma(0, matches.matched_points(), luma, source.width, source.height, 0);
        create_reference_result(&fit, inspection)
    }))
}

/// `ReadDecodedLumaAsync` (`display_filter` is null by default in the C#).
fn read_decoded_luma(
    source: &MediaInfo,
    seek: Option<TimeSpan>,
    cancellation_token: &CancellationToken,
    display_filter: Option<&str>,
) -> Result<Vec<f32>> {
    use crate::ffmpeg::{ffmpeg_argument_format, ffmpeg_errors, ffmpeg_installation, ffmpeg_process};
    use crate::projection::{pixel_format_family, scale_filter_color_matrix};

    let expected_bytes = source.width.checked_mul(source.height).and_then(|pixels| pixels.checked_mul(3)).ok_or(Error::Overflow)?;
    let seek_arguments: Vec<String> = match seek {
        Some(start) => vec!["-ss".to_string(), ffmpeg_argument_format::seconds(start)],
        None => Vec::new(),
    };
    let matrix = if !source.is_still_image && pixel_format_family::is_y_cb_cr(Some(&source.pixel_format)) {
        scale_filter_color_matrix::for_conversion_to_rgb(source.color_matrix.as_deref())
            .map(|name| format!("in_color_matrix={name}:"))
            .unwrap_or_default()
    } else {
        String::new()
    };
    let filter = match display_filter {
        Some(display_filter) => display_filter.to_string(),
        None => format!("scale={matrix}flags=bilinear+accurate_rnd+full_chroma_int"),
    };
    // A single 8K comparison frame does not need the decoder's default frame queue.
    let decoder_arguments: &[&str] = if display_filter.is_some() && source.height == 4320 { &["-threads:v", "4"] } else { &[] };
    let tools = ffmpeg_installation::locate()?;
    let frame = ffmpeg_process::run_and_capture_raw_video(
        &tools.ffmpeg_path,
        |output| {
            let mut arguments: Vec<String> =
                ["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-noautorotate"].map(str::to_string).to_vec();
            arguments.extend(seek_arguments);
            arguments.extend(decoder_arguments.iter().map(|argument| argument.to_string()));
            arguments.extend(
                [
                    "-i",
                    source.path.as_str(),
                    "-map",
                    "0:v:0",
                    "-frames:v",
                    "1",
                    "-vf",
                    filter.as_str(),
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-threads:v",
                    "1",
                    output,
                ]
                .map(str::to_string),
            );
            arguments
        },
        expected_bytes,
        cancellation_token,
    )?;
    if frame.exit_code != 0 {
        return Err(ffmpeg_errors::create(
            "FFmpeg could not decode the frame for parallax analysis",
            frame.exit_code,
            &frame.standard_error,
        )
        .into());
    }

    if frame.standard_output.len() as i64 != i64::from(expected_bytes) {
        return Err(Error::invalid_data(format!(
            "FFmpeg decoded {} image bytes for parallax analysis where {expected_bytes} were expected.",
            frame.standard_output.len()
        )));
    }

    decoded_luma(&frame.standard_output, source.width, source.height, cancellation_token)
}

/// The loop at the end of `ReadDecodedLumaAsync`: the linear luma of a packed RGB frame of 8 bits
/// per channel.
fn decoded_luma(rgb: &[u8], width: i32, height: i32, cancellation_token: &CancellationToken) -> Result<Vec<f32>> {
    let mut luma = vec![0_f32; (width * height) as usize];
    for_luma_rows(&mut luma, width, height, cancellation_token, |pixel| {
        let channel = pixel * 3;
        parallax_descriptor::linear_luma(i32::from(rgb[channel]), i32::from(rgb[channel + 1]), i32::from(rgb[channel + 2]))
    })?;
    Ok(luma)
}

/// The independent path against reference files written by the C# engine (see
/// `tests/parallax_oracle_tests.rs`), on a plane the C# decoded from a recorded picture.
#[cfg(test)]
mod oracle_tests {
    use super::*;
    use crate::corrections::tests::parallax_test_support::oracle::{self, Comparison};

    #[test]
    fn alignment_inspection_recovers_the_selected_frame_and_detector_locations() {
        use super::super::parallax_reprojection::ParallaxPair;
        use crate::corrections::tests::parallax_test_support::design_52mm;
        let model = design_52mm();
        let mut saved = AutomaticParallaxResult::new(model.clone(), 1, 0.6, 0.05);
        saved.reference_quality = Some(ParallaxSearchQuality {
            source_frame: 17, passed_gate: true, detection_ratio: 0.7, score: 0.8, reprojection_error_pixels: 0.5,
        });
        let mut visited = Vec::new();
        estimate_reference(100, 8, 4, &model, |frame, _| {
            visited.push(frame);
            Ok(false)
        }, false, &CancellationToken::none(), 0, Some(&saved)).unwrap();
        assert_eq!(visited, [17], "inspection must revisit the exact stored frame");

        let feature = ParallaxPair::new(SourcePixel::new(5853.25, 1978.75, 0.0), SourcePixel::new(1791.5, 1949.0, 0.0), 0);
        let matches = parallax_feature_grid::ParallaxFeatures { pairs: vec![feature], cell_count: 1 };
        let result = reinspect_reference(&saved, &matches, &[0.0, 1.0], 2, 1, 0, 17).unwrap();
        let image = result.inspection.unwrap();
        assert_eq!(image.source_frame, 17);
        assert_eq!(image.matches, [[feature.left, feature.right]]);
        assert_eq!(image.gray, [0, 255]);
        assert_eq!(result.lens_model, saved.lens_model);
    }

    fn result_numbers(result: Option<&AutomaticParallaxResult>) -> Vec<f64> {
        let Some(result) = result else {
            return vec![0.0];
        };
        let mut numbers = vec![1.0];
        numbers.extend_from_slice(&oracle::eye(&result.lens_model.right_eye));
        numbers.extend_from_slice(&[f64::from(result.matched_features), result.before_degrees, result.after_degrees]);
        numbers
    }

    #[test]
    fn still_independent_estimate_is_that_of_the_csharp_engine() {
        const NAME: &str = "still_independent_estimate_is_that_of_the_csharp_engine";
        let Some((folder, luma, width, height, model)) = oracle::still(NAME) else {
            return;
        };
        let token = CancellationToken::none();
        let plane: Vec<u16> = luma.iter().map(|value| ((value * 65535.0_f32 + 0.5_f32) as i32).clamp(0, 65535) as u16).collect();
        let recorded = FactoryLensModel { source: CalibrationSource::ClipMetadata, ..model };
        let mut comparison = Comparison::default();

        let proxy_width = ANALYSIS_WIDTH.min(width);
        let proxy_height = (f64::from(height) * f64::from(proxy_width) / f64::from(width)).round_ties_even() as i32;
        let proxy_plane = raw_analysis_frame_reader::build_proxy(
            &plane,
            width,
            height,
            proxy_width,
            proxy_height,
            1,
            0,
            &token,
            raw_analysis_frame_reader::LOG_SCALE,
        )
        .unwrap();
        comparison.f32s("proxy", &oracle::read_f32(&folder, "still_proxy.bin"), &proxy_plane);

        let proxy = recorded.scale_to(proxy_width, proxy_height).unwrap();
        let rectification = Rectification::new(&proxy);
        let left = rectification.build_eye(&proxy_plane, ViewerEye::Left, &token).unwrap();
        let right = rectification.build_eye(&proxy_plane, ViewerEye::Right, &token).unwrap();
        comparison.f32s("left rectified eye", &oracle::read_f32(&folder, "still_rectified_left.bin"), &left);
        comparison.f32s("right rectified eye", &oracle::read_f32(&folder, "still_rectified_right.bin"), &right);

        let disparity = rectification.disparity_search_pixels();
        let tolerance = rectification.small_search_pixels();
        let matches =
            parallax_image_matcher::r#match(&left, &right, RECTIFIED_SIZE, RECTIFIED_SIZE, disparity, tolerance, &token).unwrap();
        let mut match_numbers = vec![f64::from(disparity), f64::from(tolerance), matches.len() as f64];
        for pair in &matches {
            match_numbers.extend_from_slice(&[
                f64::from(pair.left_x),
                f64::from(pair.left_y),
                pair.right_x,
                pair.right_y,
                pair.quality,
            ]);
        }

        comparison.f64s("patch matches", &oracle::read_f64(&folder, "still_matches.bin"), &match_numbers);
        println!("{NAME}: {} patch matches", matches.len());
        assert!(matches.len() > 100);

        let estimated = estimate(&plane, width, height, &recorded, &token).unwrap();
        comparison.f64s("estimate", &oracle::read_f64(&folder, "still_estimate.bin"), &result_numbers(estimated.as_ref()));
        assert!(estimated.is_some());

        // A second, shifted model gives the fit other work.
        let shifted = FactoryLensModel {
            right_eye: FactoryEyeModel {
                center_x_pixels: recorded.right_eye.center_x_pixels + 14.0,
                center_y_pixels: recorded.right_eye.center_y_pixels - 9.0,
                yaw_degrees: recorded.right_eye.yaw_degrees + 0.4,
                pitch_degrees: recorded.right_eye.pitch_degrees - 0.3,
                ..recorded.right_eye
            },
            ..recorded.clone()
        };
        let estimated = estimate(&plane, width, height, &shifted, &token).unwrap();
        comparison.f64s(
            "shifted estimate",
            &oracle::read_f64(&folder, "still_estimate_shifted.bin"),
            &result_numbers(estimated.as_ref()),
        );
        assert!(estimated.is_some());
        comparison.finish(NAME);
    }

    #[test]
    fn the_luma_loops_are_those_of_the_csharp_engine() {
        const NAME: &str = "the_luma_loops_are_those_of_the_csharp_engine";
        let Some(folder) = oracle::folder(NAME, "reference_luma.bin") else {
            return;
        };
        // x = 1664525 x + 1013904223 (mod 2^32), the top sixteen bits of each: as in the oracle.
        const WIDTH: i32 = 64;
        const HEIGHT: i32 = 32;
        let mut state = 20_260_608_u32;
        let planar: Vec<u16> = (0..WIDTH * HEIGHT * 3)
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 16) as u16
            })
            .collect();
        let bytes: Vec<u8> = planar.iter().flat_map(|word| word.to_le_bytes()).collect();
        let token = CancellationToken::none();
        let mut comparison = Comparison::default();
        comparison.f32s(
            "reference luma",
            &oracle::read_f32(&folder, "reference_luma.bin"),
            &reference_luma(&bytes, WIDTH, HEIGHT, &token).unwrap(),
        );
        let mut filled = vec![0_f32; (WIDTH * (27 - 5)) as usize];
        let table = RawProfileLut::for_output(RawColorSpace::Bt709, RawGamma::Bt709).unwrap();
        fill_calibrated_analysis_luma(&planar, &mut filled, WIDTH, 5, 27, &table, &token).unwrap();
        comparison.f32s("calibrated luma", &oracle::read_f32(&folder, "calibrated_luma.bin"), &filled);

        // The loops of the two FFmpeg readers have no counterpart to call in the C#; they are the
        // same formula on other layouts of the same samples.
        let pixels = (WIDTH * HEIGHT) as usize;
        let high_bytes = r5c_mp4_luma(&bytes, WIDTH, HEIGHT, &token).unwrap();
        let packed: Vec<u8> =
            (0..pixels).flat_map(|pixel| [2 * pixels + pixel, pixel, pixels + pixel].map(|index| (planar[index] >> 8) as u8)).collect();
        assert_eq!(high_bytes, decoded_luma(&packed, WIDTH, HEIGHT, &token).unwrap());
        comparison.finish(NAME);
    }

    #[test]
    fn still_reference_frames_are_chosen_as_in_the_csharp_engine() {
        const NAME: &str = "still_reference_frames_are_chosen_as_in_the_csharp_engine";
        let Some((folder, luma, width, height, model)) = oracle::still(NAME) else {
            return;
        };
        if !folder.join("reference_runs.bin").is_file() {
            println!("{NAME} skipped: reference_runs.bin was not found.");
            return;
        }

        /// One call of `estimate_reference`, with the frames it asked for and its result as numbers.
        fn run_into<'plane>(
            numbers: &mut Vec<f64>,
            model: &FactoryLensModel,
            run_width: i32,
            run_height: i32,
            read: &dyn Fn(i64) -> Option<&'plane [f32]>,
            allow_low_quality: bool,
            first_luma_row: i32,
        ) {
            let token = CancellationToken::none();
            let mut frames: Vec<f64> = Vec::new();
            let (supported, result) = estimate_reference(
                1050,
                run_width,
                run_height,
                model,
                |frame, buffer| {
                    frames.push(frame as f64);
                    Ok(match read(frame) {
                        Some(plane) => {
                            buffer.clear();
                            buffer.extend_from_slice(plane);
                            true
                        }
                        None => false,
                    })
                },
                allow_low_quality,
                &token,
                first_luma_row,
                None,
            )
            .unwrap();
            numbers.push(f64::from(u8::from(supported)));
            numbers.push(frames.len() as f64);
            numbers.extend_from_slice(&frames);
            match result {
                None => numbers.push(0.0),
                Some(result) => {
                    let quality = result.reference_quality.expect("a reference result has its diagnostics");
                    let inspection = result.inspection.as_ref().expect("the selected fit keeps its analysis frame");
                    assert_eq!(inspection.source_frame, quality.source_frame);
                    assert_eq!(inspection.matches.len(), result.matched_features as usize);
                    numbers.push(1.0);
                    numbers.extend_from_slice(&oracle::eye(&result.lens_model.right_eye));
                    numbers.extend_from_slice(&[
                        f64::from(u8::from(result.lens_model.has_reference_parallax_correction)),
                        f64::from(result.matched_features),
                        result.before_degrees,
                        result.after_degrees,
                        f64::from(result.analysis_version),
                        quality.source_frame as f64,
                        f64::from(u8::from(quality.passed_gate)),
                        quality.detection_ratio,
                        quality.score,
                        quality.reprojection_error_pixels,
                    ]);
                }
            }
        }

        let mut numbers: Vec<f64> = Vec::new();

        let stride = width as usize;
        run_into(&mut numbers, &model, width, height, &|_| Some(&luma), true, 0);
        let (first, end) = parallax_feature_grid::native_analysis_rows(width, height);
        let band = &luma[first as usize * stride..end as usize * stride];
        run_into(&mut numbers, &model, width, height, &|_| Some(band), true, first);
        let blank = vec![0_f32; luma.len()];
        run_into(&mut numbers, &model, width, height, &|frame| Some(if frame == 525 { &blank } else { &luma }), true, 0);
        run_into(&mut numbers, &model, width, height, &|frame| if frame == 350 { None } else { Some(&blank) }, true, 0);
        run_into(&mut numbers, &model, width, height, &|_| Some(&blank), true, 0);
        let half_width = width / 2;
        let half_height = height / 2;
        let mut reduced = vec![0_f32; (half_width * half_height) as usize];
        for y in 0..half_height {
            for x in 0..half_width {
                let index = (2 * y * width + 2 * x) as usize;
                reduced[(y * half_width + x) as usize] =
                    (luma[index] + luma[index + 1] + luma[index + stride] + luma[index + stride + 1]) * 0.25;
            }
        }

        run_into(&mut numbers, &model, half_width, half_height, &|_| Some(&reduced), false, 0);
        // A picture turned upside down in one half gives the search nothing it accepts.
        let mut flipped = vec![0_f32; luma.len()];
        let half = stride / 2;
        for y in 0..height as usize {
            let mirrored = height as usize - 1 - y;
            flipped[mirrored * stride..mirrored * stride + half].copy_from_slice(&luma[y * stride..y * stride + half]);
            flipped[y * stride + half..(y + 1) * stride].copy_from_slice(&luma[y * stride + half..(y + 1) * stride]);
        }

        run_into(&mut numbers, &model, width, height, &|frame| Some(if frame == 262 { &luma } else { &flipped }), true, 0);
        run_into(&mut numbers, &model, width, height, &|_| Some(&flipped), false, 0);

        let mut comparison = Comparison::default();
        comparison.f64s("reference runs", &oracle::read_f64(&folder, "reference_runs.bin"), &numbers);
        comparison.finish(NAME);
    }
}
