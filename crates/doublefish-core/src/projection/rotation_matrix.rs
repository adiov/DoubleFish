//! Port of src/DoubleFish.Core/Projection/RotationMatrix.cs.

use super::view_direction::{angles, ViewDirection};
use crate::api::Rotation;
use crate::support::cmath;

/// A 3 x 3 rotation matrix acting on [`ViewDirection`] vectors (right, up, forward). Applied to
/// an output direction it gives the direction to look in before the rotation, which is the
/// direction remapping needs: "which source direction shows up here?".
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RotationMatrix {
    elements: [[f64; 3]; 3],
}

impl RotationMatrix {
    /// No rotation.
    pub(crate) const IDENTITY: RotationMatrix =
        RotationMatrix { elements: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] };

    /// Half a turn about the viewing direction: right becomes left and up becomes down.
    pub(crate) const HALF_TURN_AROUND_VIEW: RotationMatrix =
        RotationMatrix { elements: [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]] };

    /// The element in a row and column (the C# indexer).
    pub(crate) fn get(&self, row: usize, column: usize) -> f64 {
        self.elements[row][column]
    }

    /// Turns the view to the right by `degrees`: straight ahead becomes a direction to the right.
    pub(crate) fn look_right(degrees: f64) -> RotationMatrix {
        let cos = cmath::cos(angles::to_radians(degrees));
        let sin = cmath::sin(angles::to_radians(degrees));
        RotationMatrix { elements: [[cos, 0.0, sin], [0.0, 1.0, 0.0], [-sin, 0.0, cos]] }
    }

    /// Turns the view upwards by `degrees`.
    pub(crate) fn look_up(degrees: f64) -> RotationMatrix {
        let cos = cmath::cos(angles::to_radians(degrees));
        let sin = cmath::sin(angles::to_radians(degrees));
        RotationMatrix { elements: [[1.0, 0.0, 0.0], [0.0, cos, sin], [0.0, -sin, cos]] }
    }

    /// Tilts the head to the right by `degrees` (the picture turns anticlockwise for the viewer).
    pub(crate) fn tilt_head_right(degrees: f64) -> RotationMatrix {
        let cos = cmath::cos(angles::to_radians(degrees));
        let sin = cmath::sin(angles::to_radians(degrees));
        RotationMatrix { elements: [[cos, sin, 0.0], [-sin, cos, 0.0], [0.0, 0.0, 1.0]] }
    }

    /// The matrix of the contract's yaw, pitch and roll (see [`Rotation`]): yaw first, then
    /// pitch, then roll.
    pub(crate) fn from_contract_angles(yaw_degrees: f64, pitch_degrees: f64, roll_degrees: f64) -> RotationMatrix {
        // Picture clockwise = head tilted to the left, hence the minus sign.
        Self::look_right(yaw_degrees).multiply(&Self::look_up(pitch_degrees)).multiply(&Self::tilt_head_right(-roll_degrees))
    }

    /// The matrix of a contract [`Rotation`].
    pub(crate) fn from_contract(rotation: &Rotation) -> RotationMatrix {
        Self::from_contract_angles(rotation.yaw_degrees, rotation.pitch_degrees, rotation.roll_degrees)
    }

    /// The matrix product `self x other`: `other` is applied to a direction first.
    pub(crate) fn multiply(&self, other: &RotationMatrix) -> RotationMatrix {
        let mut product = [[0.0_f64; 3]; 3];
        for (row, product_row) in product.iter_mut().enumerate() {
            for (column, element) in product_row.iter_mut().enumerate() {
                let mut sum = 0.0;
                for k in 0..3 {
                    sum += self.elements[row][k] * other.elements[k][column];
                }

                *element = sum;
            }
        }

        RotationMatrix { elements: product }
    }

    /// The opposite rotation (the transpose).
    pub(crate) fn inverse(&self) -> RotationMatrix {
        let mut transposed = [[0.0_f64; 3]; 3];
        for (row, transposed_row) in transposed.iter_mut().enumerate() {
            for (column, element) in transposed_row.iter_mut().enumerate() {
                *element = self.elements[column][row];
            }
        }

        RotationMatrix { elements: transposed }
    }

    /// Rotates a direction.
    pub(crate) fn apply(&self, direction: ViewDirection) -> ViewDirection {
        let elements = &self.elements;
        ViewDirection::new(
            (elements[0][0] * direction.right) + (elements[0][1] * direction.up) + (elements[0][2] * direction.forward),
            (elements[1][0] * direction.right) + (elements[1][1] * direction.up) + (elements[1][2] * direction.forward),
            (elements[2][0] * direction.right) + (elements[2][1] * direction.up) + (elements[2][2] * direction.forward),
        )
    }
}
