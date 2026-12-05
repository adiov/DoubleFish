//! Port of src/DoubleFish.Core/Calibration/FactoryEyeRotation.cs.
//!
//! Translates the camera's per-eye rotation angles into the application's convention and back
//! into a matrix.
//!
//! **The camera's convention.** Directions are vectors (x right, y up) with the lens looking
//! along **-z**. Each eye has three angles: lambda (pan), psi (tilt) and roll. A rig direction v
//! is turned into the lens direction by the standard right-handed axis rotations in this order:
//!
//! ```text
//! lensDirection = Rz(roll) x Rx(psi) x Ry(lambda) x v
//! ```
//!
//! **Ours** (see [`RotationMatrix`]): vectors are (right, up, forward), i.e. the same x and y but
//! the third axis flipped, and
//! `lensDirection = LookRight(yaw) x LookUp(pitch) x TiltHeadRight(-roll) x v`.
//!
//! Flipping the third axis turns the camera's elementary rotations into ours like this (write
//! each matrix out and negate the third row and column): `Ry(a) = LookRight(-a)`,
//! `Rx(a) = LookUp(a)`, `Rz(a) = TiltHeadRight(-a)`. So the camera's rotation is, in our vectors,
//! `TiltHeadRight(-roll) x LookUp(psi) x LookRight(-lambda)`: yaw = -lambda, pitch = +psi,
//! roll = +roll, but multiplied in the opposite order from ours. For real lenses the order
//! changes the angles by about a thousandth of a degree at most (the product of two small
//! angles), which is little but not nothing, so we convert exactly: build that matrix and read
//! our three angles out of it.

use crate::api::{FactoryEyeModel, Rotation};
use crate::projection::rotation_matrix::RotationMatrix;
use crate::projection::v360_rotation::V360Rotation;

/// The camera's per-eye rotation as a matrix on our (right, up, forward) vectors.
///
/// `lambda_degrees` is the camera pan angle of the eye, `psi_degrees` its tilt angle and
/// `roll_degrees` its roll angle, all in degrees.
pub(crate) fn from_camera_angles(lambda_degrees: f64, psi_degrees: f64, roll_degrees: f64) -> RotationMatrix {
    RotationMatrix::tilt_head_right(-roll_degrees)
        .multiply(&RotationMatrix::look_up(psi_degrees))
        .multiply(&RotationMatrix::look_right(-lambda_degrees))
}

/// Reads the application's yaw, pitch and roll (see [`Rotation`]) out of a rotation matrix, so
/// that [`RotationMatrix::from_contract`] of the result is the same matrix again.
pub(crate) fn to_contract_angles(matrix: &RotationMatrix) -> Rotation {
    // FFmpeg's v360 uses our yaw and pitch but the opposite roll sign; its
    // decomposition is already written and tested, so reuse it.
    let angles = V360Rotation::from_matrix(matrix);
    Rotation::new(angles.yaw_degrees, angles.pitch_degrees, -angles.roll_degrees)
}

/// The rotation matrix of an eye's stored yaw, pitch and roll: rig direction to lens direction.
pub(crate) fn to_matrix(eye: &FactoryEyeModel) -> RotationMatrix {
    RotationMatrix::from_contract_angles(eye.yaw_degrees, eye.pitch_degrees, eye.roll_degrees)
}
