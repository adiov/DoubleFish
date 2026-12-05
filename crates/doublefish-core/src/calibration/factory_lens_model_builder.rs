//! Port of src/DoubleFish.Core/Calibration/FactoryLensModelBuilder.cs.
//!
//! Converts lens data in physical units ([`LensDataBlock`]) into a [`FactoryLensModel`] in pixels
//! for one frame size.
//!
//! **The conversion.** The frame of W pixels covers a sensor area that is A nanometres wide, so
//! one pixel is `pitch = A / W` nanometres (the same pitch is used vertically; pixels are
//! square). Positions on the sensor are measured from the centre of that area with y upwards,
//! pixel rows count downwards from the top, hence for each eye
//!
//! ```text
//! centreX = (areaWidth  / 2 + designCentreX + unitOffsetX) / pitch
//! centreY = (areaHeight / 2 - designCentreY - unitOffsetY) / pitch
//! radius90 = circleDiameter x 90 / fieldOfViewDegrees / pitch
//! ```
//!
//! The first two lines are distances from the left and top *edge* of the recorded sensor area
//! divided by the pixel size, so the centres come out as frame coordinates counted from the
//! frame's top-left corner (first pixel centre at 0.5), the convention of [`FactoryEyeModel`] and
//! `EyeCircle`. No half pixel is added or removed anywhere. The last line: the stated diameter
//! spans the stated field of view under the ideal "radius proportional to angle" law, so half of
//! it corresponds to half the field of view, and 90 degrees to proportionally more.

use super::lens_data_block::LensDataBlock;
use super::{factory_eye_rotation, Result};
use crate::api::{self, CalibrationSource, DistortionCoefficients, FactoryEyeModel, FactoryLensModel};

const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
const MILLIDEGREES_PER_DEGREE: f64 = 1_000.0;

/// The field angle that `FactoryEyeModel::radius_90_pixels` refers to.
const QUARTER_TURN_DEGREES: f64 = 90.0;

/// Builds the model.
///
/// * `block`: lens data, already validated.
/// * `lens_name`: name to store in the model.
/// * `sensor_width_nanometres`, `sensor_height_nanometres`: size of the sensor area covered by the frame. Positive.
/// * `frame_width_pixels`, `frame_height_pixels`: frame size. Positive.
/// * `source`: where the lens data came from.
/// * `camera_roll_degrees`, `camera_tilt_degrees`: recorded camera attitude, or `None`.
///
/// Fails with `ArgumentOutOfRange` for a frame or sensor area without positive size, and with
/// `Argument` when the block does not hold six finite distortion coefficients.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build(
    block: &LensDataBlock,
    lens_name: &str,
    sensor_width_nanometres: f64,
    sensor_height_nanometres: f64,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    source: CalibrationSource,
    camera_roll_degrees: Option<f64>,
    camera_tilt_degrees: Option<f64>,
) -> Result<FactoryLensModel> {
    api::Error::throw_if_less_than(frame_width_pixels, 1, "frameWidthPixels")?;
    api::Error::throw_if_less_than(frame_height_pixels, 1, "frameHeightPixels")?;
    // The C# test is `!(width > 0.0) || !(height > 0.0)`: not-a-number is refused too.
    if sensor_width_nanometres.is_nan()
        || sensor_width_nanometres <= 0.0
        || sensor_height_nanometres.is_nan()
        || sensor_height_nanometres <= 0.0
    {
        return Err(api::Error::ArgumentOutOfRange {
            message: "The sensor area must have a positive size.".to_string(),
            parameter_name: "sensorWidthNanometres",
        }
        .into());
    }

    let pitch_nanometres_per_pixel = sensor_width_nanometres / f64::from(frame_width_pixels);
    let fov_degrees = f64::from(block.fov_millidegrees) / MILLIDEGREES_PER_DEGREE;
    let radius_90_pixels =
        f64::from(block.image_circle_diameter_nanometres) * QUARTER_TURN_DEGREES / fov_degrees / pitch_nanometres_per_pixel;

    let left_eye = build_eye(
        sensor_width_nanometres,
        sensor_height_nanometres,
        pitch_nanometres_per_pixel,
        radius_90_pixels,
        block.left_circle_center_x_nanometres,
        block.left_circle_center_y_nanometres,
        block.left_center_offset_x_nanometres,
        block.left_center_offset_y_nanometres,
        block.left_magnify_horizontal_raw,
        block.left_magnify_vertical_raw,
        block.left_lambda_millidegrees,
        block.left_psi_millidegrees,
        block.left_roll_millidegrees,
    );

    let right_eye = build_eye(
        sensor_width_nanometres,
        sensor_height_nanometres,
        pitch_nanometres_per_pixel,
        radius_90_pixels,
        block.right_circle_center_x_nanometres,
        block.right_circle_center_y_nanometres,
        block.right_center_offset_x_nanometres,
        block.right_center_offset_y_nanometres,
        block.right_magnify_horizontal_raw,
        block.right_magnify_vertical_raw,
        block.right_lambda_millidegrees,
        block.right_psi_millidegrees,
        block.right_roll_millidegrees,
    );

    Ok(FactoryLensModel {
        lens_name: lens_name.to_string(),
        fov_degrees,
        distortion_percent_coefficients: DistortionCoefficients::new(&block.distortion_percent_coefficients)?,
        left_eye,
        right_eye,
        left_eye_is_right_half_of_frame: left_eye.center_x_pixels > right_eye.center_x_pixels,
        sensor_width_millimetres: sensor_width_nanometres / NANOMETRES_PER_MILLIMETRE,
        sensor_height_millimetres: sensor_height_nanometres / NANOMETRES_PER_MILLIMETRE,
        left_design_centre_nanometres: Some((block.left_circle_center_x_nanometres, block.left_circle_center_y_nanometres)),
        right_design_centre_nanometres: Some((block.right_circle_center_x_nanometres, block.right_circle_center_y_nanometres)),
        left_calibration_shift_nanometres: block.left_calibration_shift_nanometres,
        right_calibration_shift_nanometres: block.right_calibration_shift_nanometres,
        baseline_millimetres: f64::from(block.baseline_nanometres) / NANOMETRES_PER_MILLIMETRE,
        camera_roll_degrees,
        camera_tilt_degrees,
        source,
        frame_width_pixels,
        frame_height_pixels,
        ..FactoryLensModel::default()
    })
}

#[allow(clippy::too_many_arguments)]
fn build_eye(
    sensor_width_nanometres: f64,
    sensor_height_nanometres: f64,
    pitch_nanometres_per_pixel: f64,
    radius_90_pixels: f64,
    design_center_x_nanometres: i32,
    design_center_y_nanometres: i32,
    unit_offset_x_nanometres: i32,
    unit_offset_y_nanometres: i32,
    magnify_horizontal_raw: u32,
    magnify_vertical_raw: u32,
    lambda_millidegrees: i32,
    psi_millidegrees: i32,
    roll_millidegrees: i32,
) -> FactoryEyeModel {
    let center_x_pixels = ((sensor_width_nanometres / 2.0) + f64::from(design_center_x_nanometres) + f64::from(unit_offset_x_nanometres))
        / pitch_nanometres_per_pixel;

    // Sensor y points up, pixel rows count down: subtract.
    let center_y_pixels = ((sensor_height_nanometres / 2.0) - f64::from(design_center_y_nanometres) - f64::from(unit_offset_y_nanometres))
        / pitch_nanometres_per_pixel;

    let camera_rotation = factory_eye_rotation::from_camera_angles(
        f64::from(lambda_millidegrees) / MILLIDEGREES_PER_DEGREE,
        f64::from(psi_millidegrees) / MILLIDEGREES_PER_DEGREE,
        f64::from(roll_millidegrees) / MILLIDEGREES_PER_DEGREE,
    );
    let contract_angles = factory_eye_rotation::to_contract_angles(&camera_rotation);

    FactoryEyeModel::new(
        center_x_pixels,
        center_y_pixels,
        radius_90_pixels,
        f64::from(magnify_horizontal_raw) / f64::from(LensDataBlock::MAGNIFY_UNITY),
        f64::from(magnify_vertical_raw) / f64::from(LensDataBlock::MAGNIFY_UNITY),
        contract_angles.yaw_degrees,
        contract_angles.pitch_degrees,
        contract_angles.roll_degrees,
    )
}
