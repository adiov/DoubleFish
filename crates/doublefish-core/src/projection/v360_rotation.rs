//! Port of src/DoubleFish.Core/Projection/V360Rotation.cs.

use super::eye_crop_plan::EyeCropPlan;
use super::rotation_matrix::RotationMatrix;
use super::view_direction::angles;
use crate::api::{EyeCalibration, Rotation};
use crate::support::{cmath, dotnet_math};

/// Below this many degrees an angle makes no difference to the picture.
const NEGLIGIBLE_DEGREES: f64 = 1e-6;

/// A rotation in the convention of FFmpeg's `v360` filter with `rorder=ypr`: the same yaw and
/// pitch as the contract's [`Rotation`], the opposite roll sign.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct V360Rotation {
    pub(crate) yaw_degrees: f64,
    pub(crate) pitch_degrees: f64,
    pub(crate) roll_degrees: f64,
}

impl V360Rotation {
    /// The value of v360's `rorder` option that these angles are meant for.
    pub(crate) const ROTATION_ORDER: &'static str = "ypr";

    pub(crate) const fn new(yaw_degrees: f64, pitch_degrees: f64, roll_degrees: f64) -> V360Rotation {
        V360Rotation { yaw_degrees, pitch_degrees, roll_degrees }
    }

    /// True when all three angles are too small to matter, so the options can be left out.
    pub(crate) fn is_negligible(&self) -> bool {
        self.yaw_degrees.abs() < NEGLIGIBLE_DEGREES
            && self.pitch_degrees.abs() < NEGLIGIBLE_DEGREES
            && self.roll_degrees.abs() < NEGLIGIBLE_DEGREES
    }

    /// The matrix these angles stand for.
    pub(crate) fn to_matrix(self) -> RotationMatrix {
        RotationMatrix::look_right(self.yaw_degrees)
            .multiply(&RotationMatrix::look_up(self.pitch_degrees))
            .multiply(&RotationMatrix::tilt_head_right(self.roll_degrees))
    }

    /// Reads yaw, pitch and roll back out of a rotation matrix.
    pub(crate) fn from_matrix(matrix: &RotationMatrix) -> V360Rotation {
        let sin_pitch = dotnet_math::clamp(matrix.get(1, 2), -1.0, 1.0);
        let pitch_degrees = angles::to_degrees(cmath::asin(sin_pitch));

        // Looking straight up or down, yaw and roll turn about the same axis
        // and only their combination is defined ("gimbal lock"). Then the
        // right column and middle row above are all zeros; put the whole turn
        // into yaw and read it from the left column instead.
        const GIMBAL_LOCK_THRESHOLD: f64 = 1e-9;
        let looking_straight_up_or_down =
            matrix.get(0, 2).abs() < GIMBAL_LOCK_THRESHOLD && matrix.get(2, 2).abs() < GIMBAL_LOCK_THRESHOLD;
        if looking_straight_up_or_down {
            let yaw_only_degrees = angles::to_degrees(cmath::atan2(-matrix.get(2, 0), matrix.get(0, 0)));
            return V360Rotation::new(yaw_only_degrees, pitch_degrees, 0.0);
        }

        let yaw_degrees = angles::to_degrees(cmath::atan2(matrix.get(0, 2), matrix.get(2, 2)));
        let roll_degrees = angles::to_degrees(cmath::atan2(-matrix.get(1, 0), matrix.get(1, 1)));
        V360Rotation::new(yaw_degrees, pitch_degrees, roll_degrees)
    }

    /// The rotation for one eye: its own offsets and the horizon on top.
    pub(crate) fn for_eye(eye: &EyeCalibration, horizon: &Rotation) -> V360Rotation {
        Self::from_matrix(&Self::combine_eye_and_horizon(eye, horizon))
    }

    /// Like [`Self::for_eye`], and also makes up for the fraction of a pixel by which the true
    /// circle centre lies off the centre of the crop (see [`EyeCropPlan`]).
    pub(crate) fn for_eye_with_crop(eye: &EyeCalibration, horizon: &Rotation, crop: &EyeCropPlan) -> V360Rotation {
        let centring = RotationMatrix::look_right(crop.axis_offset_right_degrees())
            .multiply(&RotationMatrix::look_up(-crop.axis_offset_down_degrees()));
        Self::from_matrix(&centring.multiply(&Self::combine_eye_and_horizon(eye, horizon)))
    }

    /// How far, in degrees, the centre of the output looks away from the lens axis. Rolling does
    /// not move the centre, so only yaw and pitch count.
    pub(crate) fn axis_tilt_degrees(&self) -> f64 {
        angles::to_degrees(cmath::acos(dotnet_math::clamp(
            cmath::cos(angles::to_radians(self.yaw_degrees)) * cmath::cos(angles::to_radians(self.pitch_degrees)),
            -1.0,
            1.0,
        )))
    }

    /// The eye's own rotation times the horizon rotation: an output direction is traced back
    /// through the horizon first, then through the eye offset.
    pub(crate) fn combine_eye_and_horizon(eye: &EyeCalibration, horizon: &Rotation) -> RotationMatrix {
        let eye_offset = RotationMatrix::from_contract_angles(eye.yaw_degrees, eye.pitch_degrees, eye.roll_degrees);
        let horizon_correction = RotationMatrix::from_contract(horizon);
        eye_offset.multiply(&horizon_correction)
    }
}
