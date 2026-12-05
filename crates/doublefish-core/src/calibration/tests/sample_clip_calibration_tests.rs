//! Port of tests/DoubleFish.Core.Tests/Calibration/SampleClipCalibrationTests.cs.
//!
//! The calibration reader on a real camera original (a publicly available 3840 x 2160 original
//! shot with an RF-S 3.9mm dual fisheye lens). The expected numbers are the ones established in
//! the reference notes for this clip (pixel pitch 5812.5 nm; per-unit centres; field-angle table)
//! and by our own independent Python statement of the model.
//!
//! The clip is not part of the repository; when it is not on this machine each test prints a note
//! and returns (the C# `[SampleClipFact]` reports it as skipped).

use std::f64::consts::PI;

use super::synthetic_clip::{self, assert_near, ANGLE_TOLERANCE_DEGREES};
use crate::api::{CalibrationSource, ClipCalibrationResult, FactoryLensModel, ProjectionMode, ViewerEye};
use crate::calibration::{calibrated_settings, clip_calibration};
use crate::support::test_support::assert_equal_precision;
use crate::support::cmath;
use crate::CancellationToken;

/// Finds the sample clip (the C# class `SampleClip`).
pub(crate) mod sample_clip {
    /// Environment variable that may hold the full path of the sample clip.
    pub(crate) const PATH_VARIABLE: &str = "DOUBLEFISH_SAMPLE_CLIP";

    /// Full path of the sample clip, or `None` when it is not available.
    pub(crate) fn path() -> Option<String> {
        crate::support::test_support::file(PATH_VARIABLE).map(|p| p.to_string_lossy().into_owned())
    }

    /// The C# `[SampleClipFact]` skip: the path, or `None` after printing a note, and the calling
    /// test then returns early.
    pub(crate) fn path_or_skip(test_name: &str) -> Option<String> {
        let path = path();
        if path.is_none() {
            println!(
                "{test_name} skipped: set {PATH_VARIABLE} to the public sample clip."
            );
        }

        path
    }
}

fn read_sample(path: &str) -> ClipCalibrationResult {
    clip_calibration::read(path, &synthetic_clip::info(path, 3840, 2160), &CancellationToken::none()).unwrap()
}

#[test]
fn sample_clip_gives_this_units_factory_calibration() {
    let Some(path) = sample_clip::path_or_skip("sample_clip_gives_this_units_factory_calibration") else {
        return;
    };
    let result = read_sample(&path);

    assert_eq!(CalibrationSource::ClipMetadata, result.source);
    assert!(result.notes.is_empty(), "{:?}", result.notes);
    assert_eq!(Some("RF-S3.9mm F3.5 STM DUAL FISHEYE"), result.lens_name.as_deref());
    assert_eq!(Some("Canon EOS R50 V"), result.camera_model_name.as_deref());

    let model = result.model.expect("a model");
    assert_eq!(140.0, model.fov_degrees);
    assert!(model.left_eye_is_right_half_of_frame);
    assert_equal_precision(22.32, model.sensor_width_millimetres, 6);
    assert_equal_precision(12.55128, model.sensor_height_millimetres, 6);
    assert_equal_precision(60.0, model.baseline_millimetres, 6);

    // Per-unit optical centres and scale.
    assert_equal_precision(2887.65, model.left_eye.center_x_pixels, 2);
    assert_equal_precision(1055.72, model.left_eye.center_y_pixels, 2);
    assert_equal_precision(902.65, model.right_eye.center_x_pixels, 2);
    assert_equal_precision(1089.92, model.right_eye.center_y_pixels, 2);
    assert_equal_precision(1043.069, model.left_eye.radius_90_pixels, 3);
    assert_equal_precision(1.02570, model.left_eye.magnify_horizontal, 5);
    assert_equal_precision(1.02618, model.left_eye.magnify_vertical, 5);
    assert_equal_precision(1.02344, model.right_eye.magnify_horizontal, 5);
    assert_equal_precision(1.02344, model.right_eye.magnify_vertical, 5);

    // Factory per-eye rotation: camera (lambda, psi, roll) = (3, 304, -93) and (-79, 502, -82) thousandths of a degree.
    assert_near(-0.003, model.left_eye.yaw_degrees, ANGLE_TOLERANCE_DEGREES);
    assert_near(0.304, model.left_eye.pitch_degrees, ANGLE_TOLERANCE_DEGREES);
    assert_near(-0.093, model.left_eye.roll_degrees, ANGLE_TOLERANCE_DEGREES);
    assert_near(0.079, model.right_eye.yaw_degrees, ANGLE_TOLERANCE_DEGREES);
    assert_near(0.502, model.right_eye.pitch_degrees, ANGLE_TOLERANCE_DEGREES);
    assert_near(-0.082, model.right_eye.roll_degrees, ANGLE_TOLERANCE_DEGREES);

    // Camera attitude: recorded roll 359.8 degrees = -0.2, tilt 0; levelling is a roll of +0.2.
    assert_equal_precision(-0.2, model.camera_roll_degrees.unwrap(), 9);
    assert_equal_precision(0.0, model.camera_tilt_degrees.unwrap(), 9);
    let horizon = model.get_auto_horizon(true, true).expect("a levelling rotation");
    assert_equal_precision(0.0, horizon.yaw_degrees, 9);
    assert_equal_precision(0.0, horizon.pitch_degrees, 9);
    assert_equal_precision(0.2, horizon.roll_degrees, 9);
}

#[test]
fn sample_clip_distortion_and_radii_match_the_field_angle_table() {
    let Some(path) = sample_clip::path_or_skip("sample_clip_distortion_and_radii_match_the_field_angle_table") else {
        return;
    };
    let model = read_sample(&path).model.expect("a model");
    let k = model.distortion_percent_coefficients;

    assert_near(0.99321, k.distortion_factor(30.0 / 90.0), 1e-5);
    assert_near(0.97812, k.distortion_factor(60.0 / 90.0), 1e-5);
    assert_near(0.97377, k.distortion_factor(70.0 / 90.0), 1e-5);
    assert_near(0.97116, k.distortion_factor(1.0), 1e-5);

    // Image radius from the polynomial alone...
    assert_near(345.33, model.image_radius_pixels(ViewerEye::Left, 30.0), 0.01);
    assert_near(680.17, model.image_radius_pixels(ViewerEye::Left, 60.0), 0.01);
    assert_near(789.99, model.image_radius_pixels(ViewerEye::Left, 70.0), 0.01);

    // ...and with the left eye's horizontal magnification, measured along the lens's own horizontal axis.
    let left = model.left_eye;
    let horizontal_radius = |field_angle_degrees: f64| {
        let radians = field_angle_degrees * PI / 180.0;
        let pixel = model.project_lens_direction_to_source(ViewerEye::Left, cmath::sin(radians), 0.0, cmath::cos(radians));
        assert_equal_precision(left.center_y_pixels, pixel.y_pixels, 9);
        assert_equal_precision(field_angle_degrees, pixel.field_angle_degrees, 9);
        pixel.x_pixels - left.center_x_pixels
    };
    assert_near(354.20, horizontal_radius(30.0), 0.01);
    assert_near(697.65, horizontal_radius(60.0), 0.01);
    assert_near(810.29, horizontal_radius(70.0), 0.01);
}

/// Whole-chain check (eye rotation, polynomial, magnification, centre) against numbers from our
/// independent projection calculation on the public sample.
#[test]
fn sample_clip_projection_matches_the_independent_check() {
    let Some(path) = sample_clip::path_or_skip("sample_clip_projection_matches_the_independent_check") else {
        return;
    };
    let model = read_sample(&path).model.expect("a model");

    assert_projects(&model, ViewerEye::Left, 0.0, 0.0, 2887.6177, 1052.1007, 0.3040);
    assert_projects(&model, ViewerEye::Left, 20.0, 10.0, 3122.2643, 931.7527, 22.4069);
    assert_projects(&model, ViewerEye::Left, -35.0, -25.0, 2504.2725, 1363.5831, 41.8745);
    assert_projects(&model, ViewerEye::Left, 60.0, 5.0, 3583.3855, 984.4054, 60.1538);
    assert_projects(&model, ViewerEye::Left, 0.0, 68.0, 2888.9150, 264.1569, 68.3040);
    assert_projects(&model, ViewerEye::Right, 0.0, 0.0, 903.5931, 1083.9691, 0.5082);
    assert_projects(&model, ViewerEye::Right, 20.0, 10.0, 1137.7235, 963.9904, 22.5725);
    assert_projects(&model, ViewerEye::Right, -35.0, -25.0, 521.2377, 1394.9194, 41.6866);
    assert_projects(&model, ViewerEye::Right, 60.0, 5.0, 1597.8495, 1017.2496, 60.2561);
    assert_projects(&model, ViewerEye::Right, 0.0, 68.0, 904.2201, 298.2563, 68.5020);
}

#[test]
fn sample_clip_settings_for_the_fast_path_are_valid() {
    let Some(path) = sample_clip::path_or_skip("sample_clip_settings_for_the_fast_path_are_valid") else {
        return;
    };
    let info = synthetic_clip::info(&path, 3840, 2160);
    let model = clip_calibration::read(&path, &info, &CancellationToken::none()).unwrap().model.expect("a model");

    let settings = calibrated_settings::create(&info, &model, ProjectionMode::Fast).unwrap();

    assert!(settings.validate(Some(&info)).is_empty());
    assert!(settings.swap_eyes);

    // Left half of the frame = the viewer's right eye.
    assert_equal_precision(902.65, settings.left_eye.center_x_pixels, 2);
    assert_equal_precision(1089.92, settings.left_eye.center_y_pixels, 2);
    assert_equal_precision(2887.65, settings.right_eye.center_x_pixels, 2);
    assert_equal_precision(1055.72, settings.right_eye.center_y_pixels, 2);
    assert_eq!(140.0, settings.left_eye.fov_degrees);
    assert!((811.0..=820.0).contains(&settings.left_eye.radius_pixels));
    assert!((811.0..=820.0).contains(&settings.right_eye.radius_pixels));
    assert_near(0.502, settings.left_eye.pitch_degrees, ANGLE_TOLERANCE_DEGREES);
    assert_near(0.304, settings.right_eye.pitch_degrees, ANGLE_TOLERANCE_DEGREES);
}

#[track_caller]
fn assert_projects(
    model: &FactoryLensModel,
    eye: ViewerEye,
    longitude_degrees: f64,
    latitude_degrees: f64,
    expected_x: f64,
    expected_y: f64,
    expected_field_angle_degrees: f64,
) {
    let pixel = model.project_to_source(eye, longitude_degrees, latitude_degrees);
    assert_near(expected_x, pixel.x_pixels, 0.001);
    assert_near(expected_y, pixel.y_pixels, 0.001);
    assert_near(expected_field_angle_degrees, pixel.field_angle_degrees, 0.0002);
}
