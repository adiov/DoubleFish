//! Port of src/DoubleFish.Core/Calibration/CalibratedSettings.cs.
//!
//! Makes [`ConversionSettings`] from a factory lens model, so that a conversion uses the camera's
//! own calibration. Public entry point: it lives in the Calibration folder with its
//! implementation, but in the `Api` namespace in the C#.
//!
//! The settings it returns work in both projection modes, and switching mode later
//! (`ConversionSettings { projection: ..., ..settings }`) needs nothing else:
//!
//! - [`ProjectionMode::Fast`] (FFmpeg, ideal fisheye). What carries over exactly: the optical
//!   centres, each eye's factory yaw, pitch and roll, and which half of the frame is which eye.
//!   What is approximated: the lens's real radial law is replaced by the closest ideal
//!   equidistant fisheye (see `FactoryLensModel::equivalent_ideal_fisheye`), which leaves a smooth
//!   radial error of a few source pixels.
//! - [`ProjectionMode::Precise`] (our own remap). The same centres and angles, with the model's
//!   real radial law and per-unit magnification (`ConversionSettings::get_lens_model_with_edits`).

use super::Result;
use crate::api::{ConversionSettings, FactoryLensModel, MediaInfo, ProjectionMode};

/// Builds starting settings for a clip from a factory lens model: circles, field of view and
/// per-eye angles from the model, eye swap from the model's layout, the model itself (scaled to
/// the clip) in `ConversionSettings::lens_model`, the requested projection mode, no horizon
/// correction, the default lens mask (`LensMaskMode::Automatic`), no colour processing, no trim,
/// and the camera's standard movie output size when known, otherwise the size that
/// `ConversionSettings::recommend_output_eye_size_pixels` proposes.
///
/// Everything is filled in consistently for both modes: the per-eye angles in
/// `ConversionSettings::left_eye` and `right_eye` are the factory angles (from then on they are
/// the complete per-eye rotation, see `ConversionSettings::lens_model`), and the circle centres
/// are the model's optical centres. With [`ProjectionMode::Fast`] the picture is exactly the one
/// this function produced before lens models were kept in the settings.
///
/// Remember that `ConversionSettings::left_eye` means "the circle in the left half of the frame":
/// with the usual crossed layout it receives the model's **right** eye, and
/// `ConversionSettings::swap_eyes` is true.
///
/// To level the picture from the camera's recorded attitude, call
/// `ConversionSettings::with_auto_horizon` on the result. For a soft edge like the camera maker's
/// "lens mask", set `ConversionSettings::lens_mask` to `LensMaskMode::Feathered`.
///
/// * `info`: the clip, from `MediaProbe.ProbeAsync`.
/// * `model`: the lens model, from `clip_calibration::read` or `factory_lens_defaults::create_model`.
///   If it was made for another frame size of the same shape it is scaled to the clip's.
/// * `projection`: the projection mode to start in. The C# default is [`ProjectionMode::Fast`].
///
/// Fails with `Argument` when the model was made for a frame of a different shape than the clip
/// (more than a rounding pixel off in proportion; see `FactoryLensModel::scale_to`). A cropped or
/// padded copy, such as 1920 x 1088 for a 1080-line picture, is refused.
pub fn create(info: &MediaInfo, model: &FactoryLensModel, projection: ProjectionMode) -> Result<ConversionSettings> {
    let fitted = model.scale_to(info.width, info.height)?;

    let left_half = fitted.equivalent_ideal_fisheye(fitted.eye_in_left_half_of_frame());
    let right_half = fitted.equivalent_ideal_fisheye(fitted.eye_in_right_half_of_frame());

    Ok(ConversionSettings {
        left_eye: left_half,
        right_eye: right_half,
        is_single_fisheye: fitted.is_single_fisheye,
        swap_eyes: fitted.left_eye_is_right_half_of_frame,
        output_eye_size_pixels: get_calibrated_mp4_eye_size(info, Some(&fitted))
            .unwrap_or_else(|| ConversionSettings::recommend_output_eye_size_pixels(&left_half, &right_half)),
        lens_model: Some(fitted),
        projection,
        ..ConversionSettings::default()
    })
}

pub(crate) fn get_calibrated_mp4_eye_size(source: &MediaInfo, model: Option<&FactoryLensModel>) -> Option<i32> {
    if !source.is_r5c_dual_fisheye_mp4(model) {
        return None;
    }

    match (source.width, source.height) {
        (3840 | 4096, 2160) => Some(2048),
        (7680 | 8192, 4320) => Some(4096),
        _ => None,
    }
}
