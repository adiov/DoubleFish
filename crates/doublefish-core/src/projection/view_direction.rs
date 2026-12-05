//! Port of src/DoubleFish.Core/Projection/ViewDirection.cs.

use crate::support::{cmath, dotnet_math};

/// A direction in space as seen by the viewer (or by a lens): how far it points to the right,
/// upwards and forwards. The length does not matter.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct ViewDirection {
    pub(crate) right: f64,
    pub(crate) up: f64,
    pub(crate) forward: f64,
}

impl ViewDirection {
    /// The centre of the view.
    pub(crate) const STRAIGHT_AHEAD: ViewDirection = ViewDirection::new(0.0, 0.0, 1.0);

    pub(crate) const fn new(right: f64, up: f64, forward: f64) -> ViewDirection {
        ViewDirection { right, up, forward }
    }

    /// The direction of a point of an equirectangular picture: `longitude_degrees` to the right
    /// of straight ahead, `latitude_degrees` above the horizon.
    pub(crate) fn from_longitude_latitude(longitude_degrees: f64, latitude_degrees: f64) -> ViewDirection {
        let longitude = angles::to_radians(longitude_degrees);
        let latitude = angles::to_radians(latitude_degrees);
        ViewDirection::new(
            cmath::cos(latitude) * cmath::sin(longitude),
            cmath::sin(latitude),
            cmath::cos(latitude) * cmath::cos(longitude),
        )
    }

    /// Angle to the right of straight ahead, in degrees.
    pub(crate) fn longitude_degrees(&self) -> f64 {
        angles::to_degrees(cmath::atan2(self.right, self.forward))
    }

    /// Angle above the horizon, in degrees; 0 for a vector without length.
    pub(crate) fn latitude_degrees(&self) -> f64 {
        let length = ((self.right * self.right) + (self.up * self.up) + (self.forward * self.forward)).sqrt();
        if length > 0.0 { angles::to_degrees(cmath::asin(dotnet_math::clamp(self.up / length, -1.0, 1.0))) } else { 0.0 }
    }
}

/// The C# static class `Angles`: degrees and radians, with the C#'s order of operations.
pub(crate) mod angles {
    use std::f64::consts::PI;

    pub(crate) fn to_radians(degrees: f64) -> f64 {
        degrees * PI / 180.0
    }

    pub(crate) fn to_degrees(radians: f64) -> f64 {
        radians * 180.0 / PI
    }
}
