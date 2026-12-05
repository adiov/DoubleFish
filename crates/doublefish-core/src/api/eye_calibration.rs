//! Port of src/DoubleFish.Core/Api/EyeCalibration.cs.

use super::EyeCircle;

/// Everything needed to remap one fisheye image circle: where the circle is in the source frame,
/// how wide an angle it covers, and a small per-eye pointing correction.
///
/// **Lens model.** The circle is treated as an equidistant fisheye: the distance of a point from
/// the circle centre is proportional to its angle from the optical axis. The rim of the circle
/// (`radius_pixels` from the centre) is `fov_degrees` / 2 away from the axis.
///
/// **Pixel coordinates** are in the whole source frame, origin top-left, x to the right, y
/// downwards (see [`EyeCircle`]).
///
/// **Per-eye angles** (`yaw_degrees`, `pitch_degrees`, `roll_degrees`) use the same sign
/// convention as `Rotation`: positive yaw = look right, positive pitch = look up, positive roll =
/// picture turns clockwise as seen by the viewer. They describe where this one lens points
/// relative to the rig and are applied before `ConversionSettings::horizon`. Their main use is
/// parallax correction: opposite yaw on the two eyes moves the distance at which the two views
/// converge, and opposite pitch or roll removes vertical mismatch between the eyes that makes VR
/// uncomfortable.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeCalibration {
    /// Circle centre x in the whole source frame.
    pub center_x_pixels: f64,

    /// Circle centre y in the source frame.
    pub center_y_pixels: f64,

    /// Circle radius in source pixels; the rim corresponds to half of `fov_degrees`.
    pub radius_pixels: f64,

    /// Full angle covered by the circle diameter, for example 190. Valid range is above 0 and at most 360.
    pub fov_degrees: f64,

    /// Per-eye yaw offset, positive = this eye looks right.
    pub yaw_degrees: f64,

    /// Per-eye pitch offset, positive = this eye looks up.
    pub pitch_degrees: f64,

    /// Per-eye roll offset, positive = this eye's picture turns clockwise.
    pub roll_degrees: f64,
}

impl EyeCalibration {
    /// A calibration with no angle offsets (the C# constructor with its default arguments).
    pub const fn new(center_x_pixels: f64, center_y_pixels: f64, radius_pixels: f64, fov_degrees: f64) -> EyeCalibration {
        EyeCalibration {
            center_x_pixels,
            center_y_pixels,
            radius_pixels,
            fov_degrees,
            yaw_degrees: 0.0,
            pitch_degrees: 0.0,
            roll_degrees: 0.0,
        }
    }

    /// The position and size part of this calibration as an [`EyeCircle`].
    pub fn to_circle(&self) -> EyeCircle {
        EyeCircle::new(self.center_x_pixels, self.center_y_pixels, self.radius_pixels)
    }

    /// Returns a copy with the circle position and size replaced, keeping the field of view and
    /// the angle offsets. Use it to apply a detected circle.
    pub fn with_circle(&self, circle: &EyeCircle) -> EyeCalibration {
        EyeCalibration {
            center_x_pixels: circle.center_x_pixels,
            center_y_pixels: circle.center_y_pixels,
            radius_pixels: circle.radius_pixels,
            ..*self
        }
    }

    /// Builds a calibration from a circle and a field of view, with no angle offsets.
    pub fn from_circle(circle: &EyeCircle, fov_degrees: f64) -> EyeCalibration {
        EyeCalibration::new(circle.center_x_pixels, circle.center_y_pixels, circle.radius_pixels, fov_degrees)
    }
}
