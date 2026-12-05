//! Port of src/DoubleFish.Core/Calibration/CameraAttitude.cs.
//!
//! Turns the camera body's recorded roll and tilt into the rotation that levels the picture
//! ("automatic horizon").
//!
//! **Geometry.** A camera that is rolled by r and tilted by t sees the world's vertical leaning.
//! The correction is the shortest turn that brings that vertical back upright. Such a turn has
//! its axis in the horizontal plane of the picture and the viewing axis, so it has no pan
//! component: the view keeps pointing where the camera pointed.
//!
//! In the camera's own axes (x right, y up, looking along -z) the turn is the unit quaternion
//!
//! ```text
//! w  = sqrt((1 + cos r x cos t) / 2)
//! qx = -sin t / (2 w)
//! qy = 0
//! qz = -sin r x cos t / (2 w)
//! ```
//!
//! For small angles this is "roll back by r, then tilt back by t". The inverted equirectangular
//! view also uses the recorded orientation sign to turn the whole output and exchange its source
//! eyes.

use super::{factory_eye_rotation, factory_lens_defaults};
use crate::api::{CalibrationSource, FactoryLensModel, MediaInfo, Rotation};
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::view_direction::angles;
use crate::support::cmath;

/// The recorded orientation of an inverted camera: the levelling turn, and whether the output is
/// reflected. (`CameraAttitude.Orientation`; `internal` in the C#. It is public only because it is
/// the type of a hidden public field of `ConversionSettings`.)
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Orientation {
    pub levelling: Rotation,
    pub reflect_output: bool,
}

impl Orientation {
    pub(crate) fn compose(&self, manual: &Rotation) -> Rotation {
        self.levelling.compose(&if self.reflect_output {
            Rotation::new(-manual.yaw_degrees, -manual.pitch_degrees, manual.roll_degrees)
        } else {
            *manual
        })
    }
}

/// The camera reports its angles in tenths of a degree.
pub(crate) const DEGREES_PER_RAW_UNIT: f64 = 0.1;

/// Raw roll values run from 0 to this (a full turn in tenths of a degree).
pub(crate) const RAW_FULL_TURN: i32 = 3600;

/// Below this length of the quaternion's axis part (the sine of half the turn angle) the camera
/// counts as level and no turn is made: the axis direction would be rounding noise. It
/// corresponds to about 1e-13 degrees.
const NO_TURN_AXIS_LENGTH: f64 = 1e-15;

/// Brings an angle in degrees into the range -180 (exclusive) to 180, so that the camera's 359.8
/// reads as -0.2.
pub(crate) fn to_signed_degrees(degrees: f64) -> f64 {
    const FULL_TURN_DEGREES: f64 = 360.0;
    const HALF_TURN_DEGREES: f64 = 180.0;
    let mut wrapped = degrees % FULL_TURN_DEGREES;
    if wrapped > HALF_TURN_DEGREES {
        wrapped -= FULL_TURN_DEGREES;
    } else if wrapped <= -HALF_TURN_DEGREES {
        wrapped += FULL_TURN_DEGREES;
    }

    wrapped
}

/// The levelling rotation for an upright camera, in the application's convention, to be used as
/// `ConversionSettings::horizon`.
///
/// `camera_roll_degrees` is the recorded camera roll in degrees (signed), `camera_tilt_degrees`
/// the recorded camera tilt in degrees.
pub(crate) fn levelling_rotation(camera_roll_degrees: f64, camera_tilt_degrees: f64) -> Rotation {
    let exact = factory_eye_rotation::to_contract_angles(&levelling_matrix(camera_roll_degrees, camera_tilt_degrees));
    Rotation::new(
        remove_rounding_dust(exact.yaw_degrees),
        remove_rounding_dust(exact.pitch_degrees),
        remove_rounding_dust(exact.roll_degrees),
    )
}

/// Turns an angle that is zero but for floating point rounding (such as 1e-17) into exactly zero,
/// so that "no correction" really is [`Rotation::is_none`]. A billionth of a degree is far below
/// anything visible.
fn remove_rounding_dust(degrees: f64) -> f64 {
    const NEGLIGIBLE_DEGREES: f64 = 1e-9;
    if degrees.abs() < NEGLIGIBLE_DEGREES { 0.0 } else { degrees }
}

/// The same rotation as a matrix on our (right, up, forward) vectors.
pub(crate) fn levelling_matrix(camera_roll_degrees: f64, camera_tilt_degrees: f64) -> RotationMatrix {
    let roll = angles::to_radians(camera_roll_degrees);
    let tilt = angles::to_radians(camera_tilt_degrees);

    let w = ((1.0 + (cmath::cos(roll) * cmath::cos(tilt))) / 2.0).sqrt();
    let qx = -cmath::sin(tilt) / (2.0 * w);
    let qz = -cmath::sin(roll) * cmath::cos(tilt) / (2.0 * w);

    levelling_matrix_of_quaternion(w, qx, qz)
}

pub fn supports_inverted_r5c(source: Option<&MediaInfo>, lens: Option<&FactoryLensModel>) -> bool {
    let Some(lens) = lens else {
        return false;
    };

    lens.source == CalibrationSource::ClipMetadata
        && lens.camera_is_upside_down()
        && lens.camera_tilt_degrees.is_some()
        && (source.is_some_and(|source| source.is_r5c_dual_fisheye_mp4(Some(lens)))
            || (source.is_some_and(|source| source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c))
                && factory_lens_defaults::find_by_lens_name(Some(&lens.lens_name))
                    == Some(factory_lens_defaults::rf_52mm_dual_fisheye())))
}

/// The orientation of an inverted camera.
///
/// # Panics
/// When a switch is on and the model lacks that recorded angle (the C# reads `.Value` of a null).
/// [`supports_inverted_r5c`] is true only for models that have both.
pub(crate) fn resolve_inverted(lens: &FactoryLensModel, level_tilt: bool, level_roll: bool) -> Orientation {
    let roll = if level_roll {
        cmath::tan(angles::to_radians(lens.camera_roll_degrees.expect("the lens model has a recorded camera roll")))
    } else {
        0.0
    };
    let tilt = if level_tilt {
        cmath::tan(angles::to_radians(lens.camera_tilt_degrees.expect("the lens model has a recorded camera tilt")))
    } else {
        0.0
    };
    let tilt_norm = (1.0 + tilt * tilt).sqrt();
    let gravity = 1.0 / ((1.0 + roll * roll).sqrt() * tilt_norm);
    let reflect = gravity >= 0.173;
    let sign: f64 = if reflect { -1.0 } else { 1.0 };
    let w = ((1.0 - sign * gravity) / 2.0).sqrt();
    let qx = -sign * tilt / (tilt_norm * 2.0 * w);
    let qz = sign * roll * gravity / (2.0 * w);
    let levelling = factory_eye_rotation::to_contract_angles(&levelling_matrix_of_quaternion(w, qx, qz));
    Orientation { levelling, reflect_output: reflect }
}

/// The private C# overload `LevellingMatrix(double w, double qx, double qz)`.
fn levelling_matrix_of_quaternion(w: f64, qx: f64, qz: f64) -> RotationMatrix {
    // A quaternion (w, qx, 0, qz) is a turn by the angle 2 acos(w) about
    // the axis (qx, 0, qz). Our matrix class only offers turns about the
    // three main axes, so the turn is built in three steps: swing the
    // axis onto the camera's x axis (a turn about y), do the turn there,
    // and swing back.
    let axis_length = ((qx * qx) + (qz * qz)).sqrt();
    if axis_length < NO_TURN_AXIS_LENGTH {
        return RotationMatrix::IDENTITY;
    }

    let turn_degrees = angles::to_degrees(2.0 * cmath::atan2(axis_length, w));

    // Angle of the axis within the camera's x-z plane, measured from +x
    // towards +z. In our vectors the third axis is "forward" = -z.
    let axis_heading_degrees = angles::to_degrees(cmath::atan2(qz, qx));

    // In the camera's axes: Ry(-heading) x Rx(turn) x Ry(heading) turns
    // about the axis (cos heading, 0, sin heading). Translated to our
    // vectors with Ry(a) = LookRight(-a) and Rx(a) = LookUp(a):
    RotationMatrix::look_right(axis_heading_degrees)
        .multiply(&RotationMatrix::look_up(turn_degrees))
        .multiply(&RotationMatrix::look_right(-axis_heading_degrees))
}
