//! Port of src/DoubleFish.Core/Remap/OutputEyeGeometry.cs.
//!
//! The layout of one eye of a VR180 picture: a square of N x N pixels that spans 180 degrees of
//! longitude (left to right) and 180 degrees of latitude (top to bottom), with equal angle steps
//! per pixel in both directions ("half-equirectangular").
//!
//! **Pixel-centre convention.** The picture's edges are at -90 and +90 degrees; each pixel covers
//! 180 / N degrees and is represented by the direction of its *centre*. Column 0 is therefore
//! centred half a pixel inside the left edge:
//!
//! ```text
//! longitude(column) = (column - (N/2 - 0.5)) x 180 / N      (positive = right)
//! latitude(row)     = ((N/2 - 0.5) - row)    x 180 / N      (positive = up; row 0 is the top)
//! ```
//!
//! Straight ahead (0, 0) falls on the corner shared by the four middle pixels, not on a pixel centre.

/// Angle spanned by the picture in each direction, in degrees.
pub const SPAN_DEGREES: f64 = 180.0;

/// Longitude of the centre of a pixel column, in degrees, positive to the right of straight
/// ahead. `column` is the index within the eye's picture, 0 = leftmost, and may be fractional;
/// `eye_size_pixels` is the width (= height) of the eye's picture.
pub fn longitude_degrees(column: f64, eye_size_pixels: i32) -> f64 {
    let centre_column = (f64::from(eye_size_pixels) / 2.0) - 0.5;
    (column - centre_column) * SPAN_DEGREES / f64::from(eye_size_pixels)
}

/// Latitude of the centre of a pixel row, in degrees, positive above the horizon. `row` is the
/// index within the eye's picture, 0 = top, and may be fractional.
pub fn latitude_degrees(row: f64, eye_size_pixels: i32) -> f64 {
    let centre_row = (f64::from(eye_size_pixels) / 2.0) - 0.5;
    (centre_row - row) * SPAN_DEGREES / f64::from(eye_size_pixels)
}
