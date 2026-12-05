//! Port of tests/DoubleFish.Core.Tests/Calibration/AutoTiltSignTests.cs.
//!
//! Levelling cancels a camera tilt by pitching the view through the opposite angle.

use crate::calibration::camera_attitude;
use crate::support::test_support::assert_equal_precision;

const TOLERANCE_DEGREES: f64 = 1e-9;

#[test]
fn positive_camera_tilt_is_corrected_by_looking_down_by_the_same_angle() {
    let levelling = camera_attitude::levelling_rotation(0.0, 2.5);

    assert_equal_precision(-2.5, levelling.pitch_degrees, 9);
    assert!((-TOLERANCE_DEGREES..=TOLERANCE_DEGREES).contains(&levelling.yaw_degrees));
    assert!((-TOLERANCE_DEGREES..=TOLERANCE_DEGREES).contains(&levelling.roll_degrees));
}

#[test]
fn negative_camera_tilt_is_corrected_by_looking_up() {
    let levelling = camera_attitude::levelling_rotation(0.0, -2.5);

    assert_equal_precision(2.5, levelling.pitch_degrees, 9);
}
