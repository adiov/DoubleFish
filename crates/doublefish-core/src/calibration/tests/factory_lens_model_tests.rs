//! Port of tests/DoubleFish.Core.Tests/Calibration/FactoryLensModelTests.cs.
//!
//! Pure-maths tests of the factory lens model, with values that can be checked by hand.

use std::f64::consts::PI;

use crate::api::{
    self, CalibrationSource, DistortionCoefficients, FactoryEyeModel, FactoryLensModel, Rotation, SourcePixel, ViewerEye,
};
use crate::calibration::{camera_attitude, factory_eye_rotation};
use crate::projection::view_direction::ViewDirection;
use crate::support::cmath;
use crate::support::test_support::assert_equal_precision;

const RADIANS_PER_DEGREE: f64 = PI / 180.0;

fn default_left_eye() -> FactoryEyeModel {
    FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.0, 1.0, 0.0, 0.0, 0.0)
}

/// An easy model: 1000 px at 90 degrees, both centres on round numbers, no rotation, no
/// magnification, and the given distortion. (The C# defaults: no distortion, the eye of
/// [`default_left_eye`], 180 degrees.)
fn simple_model(distortion: DistortionCoefficients, left_eye: FactoryEyeModel, fov_degrees: f64) -> FactoryLensModel {
    FactoryLensModel {
        lens_name: "Test lens".to_string(),
        fov_degrees,
        distortion_percent_coefficients: distortion,
        left_eye,
        right_eye: FactoryEyeModel::new(1000.0, 1000.0, 1000.0, 1.0, 1.0, 0.0, 0.0, 0.0),
        left_eye_is_right_half_of_frame: true,
        sensor_width_millimetres: 24.0,
        sensor_height_millimetres: 12.0,
        baseline_millimetres: 60.0,
        source: CalibrationSource::LensDefault,
        frame_width_pixels: 4000,
        frame_height_pixels: 2000,
        ..FactoryLensModel::default()
    }
}

/// `SimpleModel()` with every argument at its default.
fn plain_model() -> FactoryLensModel {
    simple_model(DistortionCoefficients::NONE, default_left_eye(), 180.0)
}

fn coefficients(values: [f64; 6]) -> DistortionCoefficients {
    DistortionCoefficients::new(&values).unwrap()
}

#[test]
fn distortion_factor_is_one_plus_polynomial_in_percent() {
    let coefficients = coefficients([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

    // t = 1: 1 + (1+2+3+4+5+6)/100. t = 0.5: 1 + (0.5 + 0.5 + 0.375 + 0.25 + 0.15625 + 0.09375)/100.
    assert_equal_precision(1.21, coefficients.distortion_factor(1.0), 12);
    assert_equal_precision(1.01875, coefficients.distortion_factor(0.5), 12);
    assert_equal_precision(1.0, coefficients.distortion_factor(0.0), 12);
}

#[test]
fn distortion_coefficients_compare_by_value_and_reject_wrong_counts() {
    let first = coefficients([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let same = coefficients([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let other = coefficients([1.0, 2.0, 3.0, 4.0, 5.0, 6.5]);

    assert_eq!(first, same);
    // The C# also compares `GetHashCode()`; the Rust type holds `f64` values and has no hash.
    assert_ne!(first, other);
    assert_eq!("[1, 2, 3, 4, 5, 6]", first.to_string());
    assert!(matches!(DistortionCoefficients::new(&[1.0, 2.0]), Err(api::Error::Argument { .. })));
    assert!(matches!(
        DistortionCoefficients::new(&[1.0, 2.0, 3.0, 4.0, 5.0, f64::NAN]),
        Err(api::Error::Argument { .. })
    ));

    // Records that hold the list keep value equality.
    assert_eq!(simple_model(first, default_left_eye(), 180.0), simple_model(same, default_left_eye(), 180.0));
    assert_ne!(simple_model(first, default_left_eye(), 180.0), simple_model(other, default_left_eye(), 180.0));
}

#[test]
fn without_distortion_the_lens_is_equidistant() {
    let model = plain_model();

    // 45 degrees to the right: half of the 90 degree radius, to the right of the centre.
    let right = model.project_to_source(ViewerEye::Left, 45.0, 0.0);
    assert_equal_precision(3500.0, right.x_pixels, 9);
    assert_equal_precision(1000.0, right.y_pixels, 9);
    assert_equal_precision(45.0, right.field_angle_degrees, 9);

    // 30 degrees up: a third of the radius, and "up" is a smaller row number.
    let up = model.project_to_source(ViewerEye::Right, 0.0, 30.0);
    assert_equal_precision(1000.0, up.x_pixels, 9);
    assert_equal_precision(1000.0 - 333.33333333333, up.y_pixels, 8);
}

#[test]
fn distortion_scales_the_radius() {
    // k1 = -10 %: D(0.5) = 1 - 0.10 x 0.5 = 0.95, so 45 degrees lands at 1000 x 0.5 x 0.95 = 475.
    let distortion = coefficients([-10.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    let model = simple_model(distortion, default_left_eye(), 180.0);

    assert_equal_precision(475.0, model.image_radius_pixels(ViewerEye::Left, 45.0), 9);
    assert_equal_precision(3475.0, model.project_to_source(ViewerEye::Left, 45.0, 0.0).x_pixels, 9);
}

#[test]
fn magnification_scales_each_axis_separately() {
    let eye = FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.1, 0.9, 0.0, 0.0, 0.0);
    let model = simple_model(DistortionCoefficients::NONE, eye, 180.0);

    assert_equal_precision(3000.0 + (500.0 * 1.1), model.project_to_source(ViewerEye::Left, 45.0, 0.0).x_pixels, 9);
    assert_equal_precision(1000.0 - (500.0 * 0.9), model.project_to_source(ViewerEye::Left, 0.0, 45.0).y_pixels, 9);
}

#[test]
fn eye_angles_follow_the_application_convention() {
    // Looking straight ahead through an eye that points 9 degrees right
    // samples 9 degrees right of the lens axis: 100 px right of centre.
    let yawed = simple_model(
        DistortionCoefficients::NONE,
        FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.0, 1.0, 9.0, 0.0, 0.0),
        180.0,
    );
    let yaw_sample = yawed.project_to_source(ViewerEye::Left, 0.0, 0.0);
    assert_equal_precision(3100.0, yaw_sample.x_pixels, 9);
    assert_equal_precision(1000.0, yaw_sample.y_pixels, 9);

    // Positive pitch = looks up = samples above the centre (smaller y).
    let pitched = simple_model(
        DistortionCoefficients::NONE,
        FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.0, 1.0, 0.0, 9.0, 0.0),
        180.0,
    );
    let pitch_sample = pitched.project_to_source(ViewerEye::Left, 0.0, 0.0);
    assert_equal_precision(3000.0, pitch_sample.x_pixels, 9);
    assert_equal_precision(900.0, pitch_sample.y_pixels, 9);

    // Positive roll = picture turns clockwise: what the lens has above its
    // centre appears to the right of the viewer's centre.
    let rolled = simple_model(
        DistortionCoefficients::NONE,
        FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.0, 1.0, 0.0, 0.0, 90.0),
        180.0,
    );
    let roll_sample = rolled.project_to_source(ViewerEye::Left, 9.0, 0.0);
    assert_equal_precision(3000.0, roll_sample.x_pixels, 9);
    assert_equal_precision(900.0, roll_sample.y_pixels, 9);
}

#[test]
fn camera_angles_map_to_yaw_pitch_roll_with_the_documented_signs() {
    // Positive lambda (pan) samples to the left.
    let panned = factory_eye_rotation::from_camera_angles(1.0, 0.0, 0.0).apply(ViewDirection::STRAIGHT_AHEAD);
    assert_equal_precision(-cmath::sin(RADIANS_PER_DEGREE), panned.right, 12);
    assert_equal_precision(0.0, panned.up, 12);

    // Positive psi (tilt) samples higher.
    let tilted = factory_eye_rotation::from_camera_angles(0.0, 1.0, 0.0).apply(ViewDirection::STRAIGHT_AHEAD);
    assert_equal_precision(cmath::sin(RADIANS_PER_DEGREE), tilted.up, 12);
    assert_equal_precision(0.0, tilted.right, 12);

    // Each alone becomes the matching application angle.
    let contract_angles_of = |lambda: f64, psi: f64, roll: f64| {
        factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(lambda, psi, roll))
    };
    assert_angles(contract_angles_of(1.0, 0.0, 0.0), -1.0, 0.0, 0.0);
    assert_angles(contract_angles_of(0.0, 1.0, 0.0), 0.0, 1.0, 0.0);
    assert_angles(contract_angles_of(0.0, 0.0, 1.0), 0.0, 0.0, 1.0);
}

#[test]
fn converted_angles_reproduce_the_cameras_rotation() {
    for (lambda_millidegrees, psi_millidegrees, roll_millidegrees) in
        [(3.0, 304.0, -93.0), (-79.0, 502.0, -82.0), (4000.0, -3000.0, 2500.0)]
    {
        let lambda: f64 = lambda_millidegrees / 1000.0;
        let psi: f64 = psi_millidegrees / 1000.0;
        let roll: f64 = roll_millidegrees / 1000.0;

        let contract = factory_eye_rotation::to_contract_angles(&factory_eye_rotation::from_camera_angles(lambda, psi, roll));
        let eye = FactoryEyeModel::new(0.0, 0.0, 1.0, 1.0, 1.0, contract.yaw_degrees, contract.pitch_degrees, contract.roll_degrees);
        let ours = factory_eye_rotation::to_matrix(&eye);

        // Independent statement of the camera's rule, in the camera's own
        // axes (x right, y up, looking along -z): d = Rz(roll) Rx(psi) Ry(lambda) v.
        for (lon, lat) in [(0.0, 0.0), (20.0, 10.0), (-35.0, -25.0), (60.0, 5.0)] {
            let v = [
                cmath::sin(lon * RADIANS_PER_DEGREE) * cmath::cos(lat * RADIANS_PER_DEGREE),
                cmath::sin(lat * RADIANS_PER_DEGREE),
                -cmath::cos(lon * RADIANS_PER_DEGREE) * cmath::cos(lat * RADIANS_PER_DEGREE),
            ];
            let d = rotate_z(roll, rotate_x(psi, rotate_y(lambda, v)));

            let actual = ours.apply(ViewDirection::from_longitude_latitude(lon, lat));
            assert_equal_precision(d[0], actual.right, 12);
            assert_equal_precision(d[1], actual.up, 12);
            assert_equal_precision(-d[2], actual.forward, 12);
        }
    }
}

#[test]
fn unproject_is_the_inverse_of_project() {
    let distortion = coefficients([0.002968, -6.548597, 0.381183, 2.281880, 1.585225, -0.586418]);
    let eye = FactoryEyeModel::new(2887.6, 1055.7, 1043.07, 1.0257, 1.0262, -0.003, 0.304, -0.093);
    let model = simple_model(distortion, eye, 140.0);

    for (lon, lat) in [(0.0, 0.0), (20.0, 10.0), (-35.0, -25.0), (60.0, 5.0), (3.0, -66.0)] {
        let pixel = model.project_to_source(ViewerEye::Left, lon, lat);
        let (back_lon, back_lat) =
            model.try_unproject_from_source(ViewerEye::Left, pixel.x_pixels, pixel.y_pixels).expect("the pixel is inside the image");
        assert_equal_precision(lon, back_lon, 8);
        assert_equal_precision(lat, back_lat, 8);
    }

    // Far outside the image circle there is no direction to return.
    assert!(model.try_unproject_from_source(ViewerEye::Left, 2887.6 + 2000.0, 1055.7).is_none());
}

#[test]
fn field_angle_is_held_beyond_the_modelled_field() {
    // FOV 140 + 8 margin: the model follows the lens to 74 degrees and holds the radius there.
    let model = simple_model(DistortionCoefficients::NONE, default_left_eye(), 140.0);
    let radius_at_74 = 1000.0 * 74.0 / 90.0;

    let beyond = model.project_to_source(ViewerEye::Left, 85.0, 0.0);
    assert_equal_precision(3000.0 + radius_at_74, beyond.x_pixels, 9);
    assert_equal_precision(85.0, beyond.field_angle_degrees, 9);
    // The frame spans 0 to 4000 and 0 to 2000 in frame coordinates, edges included.
    assert!(model.is_inside_frame(SourcePixel::new(4000.0, 2000.0, 0.0)));
    assert!(model.is_inside_frame(SourcePixel::new(0.0, 0.0, 0.0)));
    assert!(!model.is_inside_frame(SourcePixel::new(4000.1, 10.0, 0.0)));
    assert!(!model.is_inside_frame(SourcePixel::new(-0.1, 10.0, 0.0)));
    assert!(!model.is_inside_frame(SourcePixel::new(10.0, 2000.1, 0.0)));
    assert!(model.is_inside_frame(SourcePixel::new(3999.4, 10.0, 0.0)));
}

#[test]
fn equivalent_ideal_fisheye_of_an_ideal_lens_is_that_lens() {
    let eye = FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.0, 1.0, 0.1, 0.2, 0.3);
    let model = simple_model(DistortionCoefficients::NONE, eye, 144.0);

    let calibration = model.equivalent_ideal_fisheye(ViewerEye::Left);

    // The model's centres already are frame coordinates (from the frame corner), like EyeCalibration's.
    assert_equal_precision(3000.0, calibration.center_x_pixels, 9);
    assert_equal_precision(1000.0, calibration.center_y_pixels, 9);
    assert_equal_precision(1000.0 * 72.0 / 90.0, calibration.radius_pixels, 6);
    assert_eq!(144.0, calibration.fov_degrees);
    assert_eq!(0.1, calibration.yaw_degrees);
    assert_eq!(0.2, calibration.pitch_degrees);
    assert_eq!(0.3, calibration.roll_degrees);
}

#[test]
fn equivalent_ideal_fisheye_balances_the_largest_errors() {
    let distortion = coefficients([0.002968, -6.548597, 0.381183, 2.281880, 1.585225, -0.586418]);
    let eye = FactoryEyeModel::new(2887.6, 1055.7, 1043.07, 1.0257, 1.0262, 0.0, 0.0, 0.0);
    let model = simple_model(distortion, eye, 140.0);

    let calibration = model.equivalent_ideal_fisheye(ViewerEye::Left);
    let pixels_per_degree = calibration.radius_pixels / 70.0;
    let mean_magnification = (1.0257 + 1.0262) / 2.0;

    let mut largest_positive: f64 = 0.0;
    let mut largest_negative: f64 = 0.0;
    for tenths in 1..=700 {
        let angle = f64::from(tenths) / 10.0;
        let error = (model.image_radius_pixels(ViewerEye::Left, angle) * mean_magnification) - (pixels_per_degree * angle);
        largest_positive = largest_positive.max(error);
        largest_negative = largest_negative.min(error);
    }

    // The best single scale makes the two extremes equal and opposite; for this lens under 5 px.
    assert_equal_precision(largest_positive, -largest_negative, 2);
    assert!((4.0..=5.0).contains(&largest_positive));
}

#[test]
fn scale_to_scales_about_the_frame_corner_and_keeps_angles_and_sensor() {
    let eye = FactoryEyeModel::new(3000.0, 1000.0, 1000.0, 1.02, 1.03, 0.1, 0.2, 0.3);
    let model = simple_model(DistortionCoefficients::NONE, eye, 180.0);

    let half = model.scale_to(2000, 1000).unwrap();

    // Frame coordinates count from the corner the picture scales about: everything simply halves.
    assert_equal_precision(1500.0, half.left_eye.center_x_pixels, 9);
    assert_equal_precision(500.0, half.left_eye.center_y_pixels, 9);
    assert_equal_precision(500.0, half.left_eye.radius_90_pixels, 9);
    assert_eq!(1.02, half.left_eye.magnify_horizontal);
    assert_eq!(1.03, half.left_eye.magnify_vertical);
    assert_eq!(0.3, half.left_eye.roll_degrees);
    assert_eq!(2000, half.frame_width_pixels);
    assert_eq!(1000, half.frame_height_pixels);
    assert_eq!(model.sensor_width_millimetres, half.sensor_width_millimetres);

    // The same picture point: a direction lands on the scaled position.
    let full = model.project_to_source(ViewerEye::Left, 20.0, 10.0);
    let scaled = half.project_to_source(ViewerEye::Left, 20.0, 10.0);
    assert_equal_precision(full.x_pixels / 2.0, scaled.x_pixels, 9);
    assert_equal_precision(full.y_pixels / 2.0, scaled.y_pixels, 9);

    // The C# returns the same instance (`Assert.Same`); the Rust function returns an equal copy.
    assert_eq!(model, model.scale_to(4000, 2000).unwrap());
    assert!(matches!(model.scale_to(2000, 1500), Err(api::Error::Argument { .. })));
}

#[test]
fn auto_horizon_undoes_the_cameras_roll_and_tilt() {
    // Camera rolled by -0.2 degrees (recorded as 359.8): the correction is roll +0.2, nothing else.
    let rolled = FactoryLensModel { camera_roll_degrees: Some(-0.2), camera_tilt_degrees: Some(0.0), ..plain_model() };
    assert_angles(rolled.get_auto_horizon(true, true).unwrap(), 0.0, 0.0, 0.2);

    // Camera tilted by 2 degrees: the correction is pitch -2.
    let tilted = FactoryLensModel { camera_roll_degrees: Some(0.0), camera_tilt_degrees: Some(2.0), ..plain_model() };
    assert_angles(tilted.get_auto_horizon(true, true).unwrap(), 0.0, -2.0, 0.0);

    // The toggles zero one component each.
    let both = FactoryLensModel { camera_roll_degrees: Some(3.0), camera_tilt_degrees: Some(2.0), ..plain_model() };
    assert_angles(both.get_auto_horizon(false, true).unwrap(), 0.0, 0.0, -3.0);
    assert_angles(both.get_auto_horizon(true, false).unwrap(), 0.0, -2.0, 0.0);
    assert!(both.get_auto_horizon(false, false).unwrap().is_none());
}

#[test]
fn auto_horizon_matches_the_quaternion_formula() {
    const ROLL_DEGREES: f64 = 12.0;
    const TILT_DEGREES: f64 = -7.0;
    let r = ROLL_DEGREES * RADIANS_PER_DEGREE;
    let t = TILT_DEGREES * RADIANS_PER_DEGREE;

    // The quaternion written out as a matrix in the camera's axes (x right, y up, looking along -z).
    let w = ((1.0 + (cmath::cos(r) * cmath::cos(t))) / 2.0).sqrt();
    let x = -cmath::sin(t) / (2.0 * w);
    let z = -cmath::sin(r) * cmath::cos(t) / (2.0 * w);
    let q = [
        [1.0 - (2.0 * z * z), -2.0 * z * w, 2.0 * x * z],
        [2.0 * z * w, 1.0 - (2.0 * ((x * x) + (z * z))), -2.0 * x * w],
        [2.0 * x * z, 2.0 * x * w, 1.0 - (2.0 * x * x)],
    ];

    let ours = camera_attitude::levelling_matrix(ROLL_DEGREES, TILT_DEGREES);
    for (lon, lat) in [(0.0, 0.0), (30.0, 20.0), (-50.0, 10.0)] {
        let direction = ViewDirection::from_longitude_latitude(lon, lat);
        let v = [direction.right, direction.up, -direction.forward];
        let actual = ours.apply(direction);

        assert_equal_precision((q[0][0] * v[0]) + (q[0][1] * v[1]) + (q[0][2] * v[2]), actual.right, 12);
        assert_equal_precision((q[1][0] * v[0]) + (q[1][1] * v[1]) + (q[1][2] * v[2]), actual.up, 12);
        assert_equal_precision(-((q[2][0] * v[0]) + (q[2][1] * v[1]) + (q[2][2] * v[2])), actual.forward, 12);
    }

    // The correction never pans: levelling a camera that is only rolled leaves straight ahead where it was.
    let ahead = camera_attitude::levelling_matrix(ROLL_DEGREES, 0.0).apply(ViewDirection::STRAIGHT_AHEAD);
    assert_equal_precision(0.0, ahead.right, 12);
    assert_equal_precision(0.0, ahead.up, 12);
}

#[test]
fn auto_horizon_is_not_offered_without_attitude_or_upside_down() {
    assert!(plain_model().get_auto_horizon(true, true).is_none());

    let upside_down = FactoryLensModel { camera_roll_degrees: Some(179.0), camera_tilt_degrees: Some(0.0), ..plain_model() };
    assert!(upside_down.camera_is_upside_down());
    assert!(upside_down.get_auto_horizon(true, true).is_none());

    let upright = FactoryLensModel { camera_roll_degrees: Some(-45.0), camera_tilt_degrees: Some(0.0), ..plain_model() };
    assert!(!upright.camera_is_upside_down());
}

#[test]
fn signed_degrees_wrap_into_plus_minus_half_a_turn() {
    for (degrees, expected) in [(359.8, -0.2), (0.0, 0.0), (180.0, 180.0), (180.1, -179.9), (-0.5, -0.5)] {
        assert_equal_precision(expected, camera_attitude::to_signed_degrees(degrees), 9);
    }
}

#[track_caller]
fn assert_angles(actual: Rotation, yaw: f64, pitch: f64, roll: f64) {
    assert_equal_precision(yaw, actual.yaw_degrees, 9);
    assert_equal_precision(pitch, actual.pitch_degrees, 9);
    assert_equal_precision(roll, actual.roll_degrees, 9);
}

fn rotate_x(degrees: f64, v: [f64; 3]) -> [f64; 3] {
    let c = cmath::cos(degrees * RADIANS_PER_DEGREE);
    let s = cmath::sin(degrees * RADIANS_PER_DEGREE);
    [v[0], (c * v[1]) - (s * v[2]), (s * v[1]) + (c * v[2])]
}

fn rotate_y(degrees: f64, v: [f64; 3]) -> [f64; 3] {
    let c = cmath::cos(degrees * RADIANS_PER_DEGREE);
    let s = cmath::sin(degrees * RADIANS_PER_DEGREE);
    [(c * v[0]) + (s * v[2]), v[1], (-s * v[0]) + (c * v[2])]
}

fn rotate_z(degrees: f64, v: [f64; 3]) -> [f64; 3] {
    let c = cmath::cos(degrees * RADIANS_PER_DEGREE);
    let s = cmath::sin(degrees * RADIANS_PER_DEGREE);
    [(c * v[0]) - (s * v[1]), (s * v[0]) + (c * v[1]), v[2]]
}
