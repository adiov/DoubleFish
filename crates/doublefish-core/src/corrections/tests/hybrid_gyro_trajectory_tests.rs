//! Port of tests/DoubleFish.Core.Tests/Calibration/HybridGyroTrajectoryTests.cs.

use crate::api::Rational;
use crate::calibration::factory_lens_defaults;
use crate::corrections::hybrid_gyro_trajectory::HybridGyroTrajectory;
use crate::corrections::hybrid_optical_analysis;
use crate::corrections::image_motion_fit::{fit_hybrid, Angles, Match, ObjectiveSample};
use crate::corrections::numerics::Vector3;
use crate::support::cmath;
use crate::support::test_support::assert_equal_precision;
use crate::CancellationToken;

#[test]
fn hybrid_optics_measures_vertical_eye_offsets_from_the_frame_midpoint() {
    // (sensorHeight, expectedOffset)
    for (sensor_height, expected_offset) in [(12.555, 0.0), (12.55128, 0.32), (12.55872, -0.32)] {
        let model = factory_lens_defaults::create_model(
            factory_lens_defaults::rf_s_39mm_dual_fisheye(),
            3840,
            2160,
            Some(22.32),
            Some(sensor_height),
        )
        .unwrap();
        let adjusted = hybrid_optical_analysis::with_frame_based_vertical_eye_centers(&model);

        assert_equal_precision(model.left_eye.center_y_pixels + expected_offset, adjusted.left_eye.center_y_pixels, 10);
        assert_equal_precision(model.right_eye.center_y_pixels + expected_offset, adjusted.right_eye.center_y_pixels, 10);
        assert_eq!(model.left_eye.center_x_pixels, adjusted.left_eye.center_x_pixels);
        assert_eq!(model.right_eye.center_x_pixels, adjusted.right_eye.center_x_pixels);
    }
}

#[test]
fn hybrid_fits_use_their_refinement_evaluation_budgets() {
    // (longInterval, expectedEvaluations)
    for (long_interval, expected_evaluations) in [(false, 160), (true, 100)] {
        let matches = [
            Match::new(1.0, 0.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0),
            Match::new(0.0, 1.0, 3.0, 0.0, 1.0, 3.0, 1.0, std::f64::consts::PI / 2.0),
            Match::new(1.0, 1.0, 4.0, 1.0, 1.0, 4.0, 1.0, std::f64::consts::PI / 4.0),
        ];
        let mut evaluations = 0;
        let mut count = |_: Angles, _: ObjectiveSample| evaluations += 1;
        fit_hybrid(
            &matches,
            matches.len() as i32,
            Angles::default(),
            30000.0 / 1001.0,
            long_interval,
            &CancellationToken::none(),
            Some(&mut count),
        )
        .unwrap();

        assert_eq!(expected_evaluations, evaluations);
    }
}

#[test]
fn hybrid_second_short_search_uses_the_full_grid_at_verified_rates() {
    // (fps, expectedSecondPan)
    for (fps, expected_second_pan) in [(30000.0 / 1001.0, 4.0 / 7.0), (30.0, 3.996 / 7.0), (60000.0 / 1001.0, 4.0 / 7.0)] {
        const RADIANS_PER_DEGREE: f64 = std::f64::consts::PI / 180.0;
        let (sin, cos) = cmath::sin_cos(0.57 * RADIANS_PER_DEGREE);
        let pair = |x: f64, y: f64, z: f64| Match::new(x, y, z, x * cos + z * sin, y, -x * sin + z * cos, 1.0, cmath::atan2(y, x));
        let matches = [pair(1.0, 0.04, 3.0), pair(0.4, 0.09, 4.0), pair(0.3, 0.03, 2.5)];
        let mut candidates: Vec<Angles> = Vec::new();
        let mut collect = |angles: Angles, _: ObjectiveSample| candidates.push(angles);
        fit_hybrid(
            &matches,
            matches.len() as i32,
            Angles::default(),
            fps,
            false,
            &CancellationToken::none(),
            Some(&mut collect),
        )
        .unwrap();

        assert_equal_precision(3.996 / 7.0, candidates[0].pan / RADIANS_PER_DEGREE, 12);
        assert_equal_precision(expected_second_pan, candidates[80].pan / RADIANS_PER_DEGREE, 12);
    }
}

#[test]
fn removes_constant_gyroscope_bias_across_all_intervals() {
    let mut position = [Vector3::ZERO; 17];
    let rate = Vector3::new(0.125, -0.25, 0.5);
    for (frame, value) in position.iter_mut().enumerate() {
        *value = frame as f32 * rate;
    }

    let bias = Angles::from_degrees(f64::from(rate.x), f64::from(rate.y), f64::from(rate.z));
    let mut analysis = HybridGyroTrajectory::new(
        &position,
        Rational::new(60000, 1001),
        10,
        Some(bias),
        Some(bias),
        Some(bias),
        &CancellationToken::none(),
    )
    .unwrap();

    check_angles(analysis.debiased_interval_angle(0, 10).unwrap(), 0.0, 0.0, 0.0);
    check_angles(analysis.debiased_interval_angle(10, 16).unwrap(), 0.0, 0.0, 0.0);
    analysis.add_optical_fit(10, Angles::default()).unwrap();
    analysis.add_optical_fit(16, Angles::default()).unwrap();
    for &value in analysis.to_trajectory().unwrap().path_roll() {
        assert_equal_precision(0.0, value, 12);
    }
}

#[test]
fn long_fits_respect_image_weights_and_carry_offsets_into_the_partial_interval() {
    let mut analysis = HybridGyroTrajectory::new(
        &[Vector3::ZERO; 6],
        Rational::new(30000, 1001),
        2,
        None,
        None,
        None,
        &CancellationToken::none(),
    )
    .unwrap();
    analysis.add_optical_fit(2, Angles::from_degrees(0.04, 4.0, 0.0)).unwrap();
    check_angles(analysis.fused_interval_angle(0, 2).unwrap(), 0.04, 0.0, 0.0);
    analysis.apply_long_fit(0, 2, Angles::from_degrees(0.08, 1.0, 0.0)).unwrap();

    analysis.add_optical_fit(4, Angles::from_degrees(0.02, 0.0, 0.04)).unwrap();
    check_angles(analysis.fused_interval_angle(2, 4).unwrap(), 0.02, 0.0, 0.04);
    analysis.apply_long_fit(2, 4, Angles::from_degrees(0.04, 0.0, 0.02)).unwrap();
    analysis.add_optical_fit(5, Angles::from_degrees(0.0, 0.0, 0.01)).unwrap();

    let result = analysis.to_trajectory().unwrap();
    let expected_pan = [0.0, 0.04, 0.08, 0.10, 0.12, 0.12];
    let expected_roll = [0.0, 0.0, 0.0, 0.01, 0.02, 0.03];
    for frame in 0..result.frame_count() {
        assert_equal_precision(expected_pan[frame], result.path_pan()[frame], 12);
        assert_equal_precision(0.0, result.path_tilt()[frame], 12);
        assert_equal_precision(expected_roll[frame], result.path_roll()[frame], 12);
    }
}

fn check_angles(actual: Angles, pan: f64, tilt: f64, roll: f64) {
    const DEGREES: f64 = 180.0 / std::f64::consts::PI;
    assert_equal_precision(pan, actual.pan * DEGREES, 12);
    assert_equal_precision(tilt, actual.tilt * DEGREES, 12);
    assert_equal_precision(roll, actual.roll * DEGREES, 12);
}
