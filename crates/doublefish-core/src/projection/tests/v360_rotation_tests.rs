//! Port of tests/DoubleFish.Core.Tests/Projection/V360RotationTests.cs.

use crate::api::{EyeCalibration, Rotation};
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::v360_rotation::V360Rotation;
use crate::projection::view_direction::ViewDirection;
use crate::support::test_support::assert_equal_precision;

const TOLERANCE: f64 = 1e-9;

fn assert_same_matrix(expected: &RotationMatrix, actual: &RotationMatrix, tolerance: f64) {
    for row in 0..3 {
        for column in 0..3 {
            assert!(
                (expected.get(row, column) - actual.get(row, column)).abs() < tolerance,
                "Element [{row},{column}]: expected {}, actual {}.",
                expected.get(row, column),
                actual.get(row, column)
            );
        }
    }
}

#[test]
fn contract_yaw_turns_straight_ahead_to_the_right() {
    let lens_direction = RotationMatrix::from_contract_angles(30.0, 0.0, 0.0).apply(ViewDirection::STRAIGHT_AHEAD);

    assert_equal_precision(30.0, lens_direction.longitude_degrees(), 9);
    assert_equal_precision(0.0, lens_direction.latitude_degrees(), 9);
}

#[test]
fn contract_pitch_turns_straight_ahead_upwards() {
    let lens_direction = RotationMatrix::from_contract_angles(0.0, 30.0, 0.0).apply(ViewDirection::STRAIGHT_AHEAD);

    assert_equal_precision(0.0, lens_direction.longitude_degrees(), 9);
    assert_equal_precision(30.0, lens_direction.latitude_degrees(), 9);
}

#[test]
fn contract_roll_shows_at_the_top_of_the_picture_what_the_lens_saw_up_and_to_the_left() {
    // Picture turned clockwise by 90 degrees: what the lens had on its
    // left is now at the top.
    let top_of_output = ViewDirection::new(0.0, 1.0, 0.0);

    let lens_direction = RotationMatrix::from_contract_angles(0.0, 0.0, 90.0).apply(top_of_output);

    assert_equal_precision(-1.0, lens_direction.right, 9);
    assert_equal_precision(0.0, lens_direction.up, 9);
}

#[test]
fn v360_roll_has_the_opposite_sign_of_contract_roll_yaw_and_pitch_are_the_same() {
    let converted = V360Rotation::from_matrix(&RotationMatrix::from_contract_angles(10.0, 20.0, 30.0));

    assert_equal_precision(10.0, converted.yaw_degrees, 9);
    assert_equal_precision(20.0, converted.pitch_degrees, 9);
    assert_equal_precision(-30.0, converted.roll_degrees, 9);
}

#[test]
fn from_matrix_recovers_angles_that_rebuild_the_same_matrix() {
    for (yaw, pitch, roll) in
        [(0.0, 0.0, 0.0), (25.0, -35.0, 50.0), (-170.0, 80.0, -120.0), (179.0, -89.0, 179.0), (0.001, -0.002, 0.003)]
    {
        let original = V360Rotation::new(yaw, pitch, roll).to_matrix();

        let recovered = V360Rotation::from_matrix(&original);

        assert_same_matrix(&original, &recovered.to_matrix(), TOLERANCE);
        assert_equal_precision(yaw, recovered.yaw_degrees, 6);
        assert_equal_precision(pitch, recovered.pitch_degrees, 6);
        assert_equal_precision(roll, recovered.roll_degrees, 6);
    }
}

#[test]
fn from_matrix_looking_straight_up_or_down_still_rebuilds_the_same_matrix() {
    for pitch in [90.0, -90.0] {
        let original = V360Rotation::new(40.0, pitch, 25.0).to_matrix();

        let recovered = V360Rotation::from_matrix(&original);

        assert_same_matrix(&original, &recovered.to_matrix(), 1e-7);
        assert_eq!(0.0, recovered.roll_degrees);
    }
}

#[test]
fn for_eye_with_only_a_horizon_is_that_horizon_in_v360_angles() {
    let eye = EyeCalibration::new(100.0, 100.0, 50.0, 190.0);

    let rotation = V360Rotation::for_eye(&eye, &Rotation::new(5.0, -3.0, 7.0));

    assert_equal_precision(5.0, rotation.yaw_degrees, 9);
    assert_equal_precision(-3.0, rotation.pitch_degrees, 9);
    assert_equal_precision(-7.0, rotation.roll_degrees, 9);
}

#[test]
fn for_eye_with_no_rotation_at_all_is_negligible() {
    let eye = EyeCalibration::new(100.0, 100.0, 50.0, 190.0);

    assert!(V360Rotation::for_eye(&eye, &Rotation::NONE).is_negligible());
}

#[test]
fn for_eye_angles_about_the_same_axis_do_add() {
    let eye = EyeCalibration { yaw_degrees: 4.0, ..EyeCalibration::new(100.0, 100.0, 50.0, 190.0) };

    let rotation = V360Rotation::for_eye(&eye, &Rotation::new(6.0, 0.0, 0.0));

    assert_equal_precision(10.0, rotation.yaw_degrees, 9);
    assert_equal_precision(0.0, rotation.pitch_degrees, 9);
    assert_equal_precision(0.0, rotation.roll_degrees, 9);
}

#[test]
fn for_eye_combines_as_eye_offset_times_horizon_which_is_not_the_sum_of_the_angles() {
    let eye = EyeCalibration {
        yaw_degrees: 12.0,
        pitch_degrees: -8.0,
        roll_degrees: 15.0,
        ..EyeCalibration::new(100.0, 100.0, 50.0, 190.0)
    };
    let horizon = Rotation::new(-20.0, 10.0, 25.0);

    let combined = V360Rotation::for_eye(&eye, &horizon);

    // Definition: trace an output direction back through the horizon
    // rotation, then through the eye offset.
    let eye_offset = RotationMatrix::from_contract_angles(12.0, -8.0, 15.0);
    let horizon_matrix = RotationMatrix::from_contract_angles(-20.0, 10.0, 25.0);
    let output_direction = ViewDirection::from_longitude_latitude(33.0, -21.0);
    let expected = eye_offset.apply(horizon_matrix.apply(output_direction));
    let actual = combined.to_matrix().apply(output_direction);
    assert_equal_precision(expected.right, actual.right, 9);
    assert_equal_precision(expected.up, actual.up, 9);
    assert_equal_precision(expected.forward, actual.forward, 9);

    // The naive sum would be yaw -8, pitch 2, roll -40 (v360 sign). The
    // exact result is measurably different.
    let difference_from_sum =
        (combined.yaw_degrees - (-8.0)).abs() + (combined.pitch_degrees - 2.0).abs() + (combined.roll_degrees - (-40.0)).abs();
    assert!(difference_from_sum > 1.0, "Combined angles {combined:?} are suspiciously close to the plain sum.");
}

#[test]
fn inverse_undoes_the_rotation() {
    let rotation = RotationMatrix::from_contract_angles(25.0, -35.0, 50.0);

    assert_same_matrix(&RotationMatrix::IDENTITY, &rotation.multiply(&rotation.inverse()), TOLERANCE);
}
