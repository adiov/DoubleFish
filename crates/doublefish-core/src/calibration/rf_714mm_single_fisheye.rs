//! Port of src/DoubleFish.Core/Calibration/Rf714mmSingleFisheye.cs.
//!
//! The RF 7–14mm lens's measured radial projection at its 7mm setting.

use super::sensor_area_tag::SensorAreaTag;
use crate::api::{CalibrationSource, DistortionCoefficients, FactoryEyeModel, FactoryLensModel};

const FIELD_OF_VIEW_DEGREES: f64 = 190.0;
const NANOMETRES_PER_MILLIMETRE: f64 = 1_000_000.0;
const EQUIDISTANT_SLOPE_MILLIMETRES: f64 = 10.556896736842;

/// Fit to reference output ray coordinates for t = field angle / 90 degrees.
const RADIAL_CORRECTION: [f64; DistortionCoefficients::COEFFICIENT_COUNT] =
    [0.000481065024, -0.858989179181, 1.139375329126, -5.567115783826, 10.567535400475, -6.449439525626];

pub(crate) fn create(lens_name: &str, sensor: &SensorAreaTag, width: i32, height: i32) -> FactoryLensModel {
    let sensor_width = sensor.sensor_width_nanometres as f64 / NANOMETRES_PER_MILLIMETRE;
    let sensor_height = sensor.sensor_height_nanometres as f64 / NANOMETRES_PER_MILLIMETRE;
    let horizontal_pixels_per_millimetre = f64::from(width) / sensor_width;
    let vertical_pixels_per_millimetre = f64::from(height) / sensor_height;
    let eye = FactoryEyeModel::new(
        f64::from(width) / 2.0,
        f64::from(height) / 2.0,
        EQUIDISTANT_SLOPE_MILLIMETRES * horizontal_pixels_per_millimetre,
        1.0,
        vertical_pixels_per_millimetre / horizontal_pixels_per_millimetre,
        0.0,
        0.0,
        0.0,
    );

    FactoryLensModel {
        lens_name: lens_name.to_string(),
        is_single_fisheye: true,
        fov_degrees: FIELD_OF_VIEW_DEGREES,
        distortion_percent_coefficients: DistortionCoefficients::new(&RADIAL_CORRECTION).expect("six finite coefficients"),
        left_eye: eye,
        right_eye: eye,
        left_eye_is_right_half_of_frame: false,
        sensor_width_millimetres: sensor_width,
        sensor_height_millimetres: sensor_height,
        baseline_millimetres: 0.0,
        camera_roll_degrees: sensor.camera_roll_degrees,
        camera_tilt_degrees: sensor.camera_tilt_degrees,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: width,
        frame_height_pixels: height,
        ..FactoryLensModel::default()
    }
}
