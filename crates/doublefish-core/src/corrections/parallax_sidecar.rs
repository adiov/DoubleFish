//! Port of src/DoubleFish.Core/Corrections/ParallaxSidecar.cs.
//!
//! Reads an enabled parallax result from the EOS VR Utility clip information file beside a source clip.

use super::eos_vr_clip_sidecar::{self, try_parse_double, try_parse_i32};
use super::{throw_if_cancellation_requested, Error, Result};
use crate::api::{CalibrationSource, FactoryEyeModel, FactoryLensModel};
use crate::calibration::factory_eye_rotation;
use crate::projection::view_direction::angles;
use crate::support::dotnet_text;
use crate::support::dotnet_xml::XElement;
use crate::support::cmath;
use crate::CancellationToken;

/// A lens model corrected using the parallax result saved alongside the clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ImportedParallax {
    /// The corrected geometry, in the source frame's native resolution.
    pub lens_model: FactoryLensModel,

    /// Result code from the clip information file.
    pub result_code: i32,

    /// The analysis frame index, when the sidecar recorded it.
    pub source_frame: Option<i64>,

    /// Whether projection used the saved result.
    pub enabled: bool,
}

impl ImportedParallax {
    /// Creates a result that projection used (`enabled` is true, the C# default).
    pub fn new(lens_model: FactoryLensModel, result_code: i32, source_frame: Option<i64>) -> ImportedParallax {
        ImportedParallax { lens_model, result_code, source_frame, enabled: true }
    }
}

const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
const MILLIDEGREES_PER_DEGREE: f64 = 1000.0;
const MAXIMUM_OFFSET_NANOMETRES: f64 = 1_000_000.0;
const MAXIMUM_ANGLE_MILLIDEGREES: f64 = 5_000.0;

/// Reads `source_path` plus the .XML suffix. Pass the original, unscaled factory model from
/// `ClipCalibration.ReadAsync`. The sidecar supplies the centre offsets and pan and tilt for each
/// eye. Roll, magnification and recorded camera attitude still come from the clip.
/// (`ParallaxSidecar.ReadAsync` in the C#.)
///
/// `None` if the file is missing or has no supported, enabled parallax result.
pub fn read(
    source_path: &str,
    factory_model: &FactoryLensModel,
    cancellation_token: &CancellationToken,
) -> Result<Option<ImportedParallax>> {
    let saved = read_saved(source_path, factory_model, cancellation_token)?;
    Ok(saved.filter(|saved| saved.enabled))
}

/// Reads an accepted saved result even when projection parallax was disabled.
/// The source preview uses those saved optical centres. (`ParallaxSidecar.ReadSavedAsync` in the C#.)
pub fn read_saved(
    source_path: &str,
    factory_model: &FactoryLensModel,
    cancellation_token: &CancellationToken,
) -> Result<Option<ImportedParallax>> {
    // `ArgumentException.ThrowIfNullOrWhiteSpace(sourcePath)`.
    if source_path.is_empty() {
        return Err(Error::argument("The value cannot be an empty string.", "sourcePath"));
    }

    if dotnet_text::is_null_or_white_space(Some(source_path)) {
        return Err(Error::argument("The value cannot be an empty string or composed entirely of whitespace.", "sourcePath"));
    }

    throw_if_cancellation_requested(cancellation_token)?;
    if factory_model.source != CalibrationSource::ClipMetadata
        || factory_model.left_design_centre_nanometres.is_none()
        || factory_model.right_design_centre_nanometres.is_none()
    {
        return Ok(None);
    }

    let configuration = eos_vr_clip_sidecar::read_configuration(source_path);
    Ok(read_saved_from(configuration.as_ref(), factory_model))
}

/// The internal `ReadSaved(XElement? configuration, FactoryLensModel factoryModel)` of the C#.
pub(crate) fn read_saved_from(configuration: Option<&XElement>, factory_model: &FactoryLensModel) -> Option<ImportedParallax> {
    if factory_model.source != CalibrationSource::ClipMetadata {
        return None;
    }

    let left_origin = factory_model.left_design_centre_nanometres?;
    let right_origin = factory_model.right_design_centre_nanometres?;

    let correction = configuration?.element("ParallaxCorrection")?;
    let status = read_text(correction, "Status").unwrap_or_else(|| "ON".to_owned());
    if !(status == "ON" || status == "OFF") || read_text(correction, "Version").as_deref() != Some("1") {
        return None;
    }

    let result_code = try_parse_i32(&read_text(correction, "Result")?)?;
    if !(result_code == 1 || result_code == 2) {
        return None;
    }

    let mut parameters = [0.0_f64; 8];
    for (index, parameter) in parameters.iter_mut().enumerate() {
        let name = format!("Param{}", index + 1);
        let limit = if index < 4 { MAXIMUM_OFFSET_NANOMETRES } else { MAXIMUM_ANGLE_MILLIDEGREES };
        let value = try_parse_double(&read_text(correction, &name)?)?;
        if !value.is_finite() || value.abs() > limit {
            return None;
        }

        *parameter = value;
    }

    let left = correct_eye(
        factory_model,
        &factory_model.left_eye,
        left_origin,
        parameters[0],
        parameters[1],
        parameters[4],
        parameters[5],
    );
    let right = correct_eye(
        factory_model,
        &factory_model.right_eye,
        right_origin,
        parameters[2],
        parameters[3],
        parameters[6],
        parameters[7],
    );
    if !fits_original_half(factory_model, &factory_model.left_eye, &left)
        || !fits_original_half(factory_model, &factory_model.right_eye, &right)
    {
        return None;
    }

    let frame = read_text(correction, "Frame")
        .and_then(|text| dotnet_text::try_parse_i64(&text))
        .filter(|parsed_frame| *parsed_frame >= 0);
    Some(ImportedParallax {
        lens_model: FactoryLensModel {
            left_eye: left,
            right_eye: right,
            has_reference_parallax_correction: true,
            ..factory_model.clone()
        },
        result_code,
        source_frame: frame,
        enabled: status == "ON",
    })
}

fn read_text(element: &XElement, name: &str) -> Option<String> {
    eos_vr_clip_sidecar::read_text(Some(element), name)
}

fn correct_eye(
    model: &FactoryLensModel,
    eye: &FactoryEyeModel,
    origin: (i32, i32),
    offset_x: f64,
    offset_y: f64,
    pan: f64,
    tilt: f64,
) -> FactoryEyeModel {
    let sensor_width = model.sensor_width_millimetres * NANOMETRES_PER_MILLIMETRE;
    let sensor_height = model.sensor_height_millimetres * NANOMETRES_PER_MILLIMETRE;
    let pitch = sensor_width / f64::from(model.frame_width_pixels);

    // The camera's matrix is Rz(roll) * Rx(tilt) * Ry(pan).
    // Its second column is independent of pan; extract the camera's roll
    // from it so that replacing the other two angles preserves roll exactly.
    let factory_rotation = factory_eye_rotation::to_matrix(eye);
    let roll = angles::to_degrees(cmath::atan2(-factory_rotation.get(0, 1), factory_rotation.get(1, 1)));
    let rotation = factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(
        pan / MILLIDEGREES_PER_DEGREE,
        tilt / MILLIDEGREES_PER_DEGREE,
        roll,
    ));

    FactoryEyeModel {
        center_x_pixels: (sensor_width / 2.0 + f64::from(origin.0) + offset_x) / pitch,
        center_y_pixels: (sensor_height / 2.0 - f64::from(origin.1) - offset_y) / pitch,
        yaw_degrees: rotation.yaw_degrees,
        pitch_degrees: rotation.pitch_degrees,
        roll_degrees: rotation.roll_degrees,
        ..*eye
    }
}

fn fits_original_half(model: &FactoryLensModel, before: &FactoryEyeModel, after: &FactoryEyeModel) -> bool {
    let frame_width = f64::from(model.frame_width_pixels);
    after.center_x_pixels > 0.0
        && after.center_x_pixels < frame_width
        && after.center_y_pixels > 0.0
        && after.center_y_pixels < f64::from(model.frame_height_pixels)
        && (before.center_x_pixels > frame_width / 2.0) == (after.center_x_pixels > frame_width / 2.0)
}
