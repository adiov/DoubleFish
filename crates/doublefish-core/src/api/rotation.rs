//! Port of src/DoubleFish.Core/Api/Rotation.cs.

use crate::calibration::factory_eye_rotation;
use crate::projection::rotation_matrix::RotationMatrix;

/// A change of viewing direction, in degrees. Used for horizon levelling
/// (`ConversionSettings::horizon`), where it applies to both eyes.
///
/// Sign convention, which is part of the contract. Imagine the viewer wearing the headset and
/// looking at the centre of the output picture:
///
/// - **Positive yaw** = look right. Scenery that was to the right of centre moves to the centre, so the picture content shifts left.
/// - **Positive pitch** = look up. Scenery that was above centre moves to the centre, so the picture content shifts down.
/// - **Positive roll** = the picture turns clockwise as the viewer sees it. A horizon that slopes down to the left (left end low) is levelled with positive roll.
///
/// Order: yaw is applied first, then pitch, then roll, the way a head turns, then nods, then
/// tilts. For the small angles used in levelling the order makes almost no visible difference,
/// but it is fixed so that results are reproducible. The Projection module translates this
/// convention into FFmpeg's own; callers never deal with FFmpeg's signs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rotation {
    /// Turn left/right, positive = look right. Valid range -180 to 180.
    pub yaw_degrees: f64,

    /// Turn up/down, positive = look up. Valid range -90 to 90.
    pub pitch_degrees: f64,

    /// Turn about the viewing direction, positive = picture turns clockwise. Valid range -180 to 180.
    pub roll_degrees: f64,
}

impl Rotation {
    /// No rotation: all three angles are zero.
    pub const NONE: Rotation = Rotation::new(0.0, 0.0, 0.0);

    /// Creates a rotation from yaw, pitch and roll in degrees.
    pub const fn new(yaw_degrees: f64, pitch_degrees: f64, roll_degrees: f64) -> Rotation {
        Rotation { yaw_degrees, pitch_degrees, roll_degrees }
    }

    /// True when all three angles are exactly zero, so the rotation step can be skipped.
    pub fn is_none(&self) -> bool {
        self.yaw_degrees == 0.0 && self.pitch_degrees == 0.0 && self.roll_degrees == 0.0
    }

    /// Combines the rotations of an output ray, applying `inner` first and this rotation second.
    /// For example, camera levelling composes around manual horizon edits.
    pub fn compose(&self, inner: &Rotation) -> Rotation {
        if inner.is_none() {
            return *self;
        }

        if self.is_none() {
            return *inner;
        }

        let combined = RotationMatrix::from_contract(self).multiply(&RotationMatrix::from_contract(inner));
        factory_eye_rotation::to_contract_angles(&combined)
    }
}
