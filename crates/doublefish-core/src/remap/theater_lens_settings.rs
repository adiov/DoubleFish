//! Port of src/DoubleFish.Core/Remap/TheaterLensSettings.cs.

use crate::api::{
    CalibrationSource, ConversionSettings, DistortionCoefficients, FactoryEyeModel, FactoryLensModel, MediaInfo,
    ProjectionMode,
};

/// True for a single-fisheye source without a lens model: its edited circle is the lens estimate.
pub fn uses_estimate(settings: &ConversionSettings) -> bool {
    settings.is_single_fisheye && settings.lens_model.is_none()
}

/// Uses the edited single-fisheye circle as an equidistant lens for the rectilinear remapper.
pub fn prepare(source: &MediaInfo, settings: &ConversionSettings) -> ConversionSettings {
    if !uses_estimate(settings) {
        return settings.clone();
    }

    let circle = settings.left_eye;
    let optics = FactoryEyeModel::new(
        circle.center_x_pixels,
        circle.center_y_pixels,
        circle.radius_pixels * 180.0 / circle.fov_degrees,
        1.0,
        1.0,
        circle.yaw_degrees,
        circle.pitch_degrees,
        circle.roll_degrees,
    );
    const NORMALIZED_SENSOR_WIDTH_MILLIMETRES: f64 = 36.0;

    ConversionSettings {
        projection: ProjectionMode::Precise,
        right_eye: circle,
        swap_eyes: false,
        lens_model: Some(FactoryLensModel {
            lens_name: "Estimated single fisheye".to_string(),
            is_single_fisheye: true,
            fov_degrees: circle.fov_degrees,
            distortion_percent_coefficients: DistortionCoefficients::NONE,
            left_eye: optics,
            right_eye: optics,
            left_eye_is_right_half_of_frame: false,
            sensor_width_millimetres: NORMALIZED_SENSOR_WIDTH_MILLIMETRES,
            sensor_height_millimetres: NORMALIZED_SENSOR_WIDTH_MILLIMETRES * f64::from(source.height)
                / f64::from(source.width),
            baseline_millimetres: 0.0,
            source: CalibrationSource::LensDefault,
            frame_width_pixels: source.width,
            frame_height_pixels: source.height,
            ..FactoryLensModel::default()
        }),
        ..settings.clone()
    }
}
