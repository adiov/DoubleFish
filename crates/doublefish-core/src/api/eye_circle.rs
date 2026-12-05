//! Port of src/DoubleFish.Core/Api/EyeCircle.cs.

/// Position and size of one fisheye image circle inside the source frame.
///
/// Coordinates are in pixels of the **whole** source frame (not of one half), with the origin at
/// the top-left corner of the frame, x growing to the right and y growing downwards. The centre
/// of the top-left pixel is at (0.5, 0.5). Fractional values are allowed.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeCircle {
    /// Horizontal position of the circle centre, measured from the left edge of the whole frame.
    pub center_x_pixels: f64,

    /// Vertical position of the circle centre, measured from the top edge of the frame.
    pub center_y_pixels: f64,

    /// Radius of the image circle. The circle may extend past the top or bottom of the frame when the sensor crops it.
    pub radius_pixels: f64,
}

impl EyeCircle {
    /// Creates a circle from its centre and radius.
    pub const fn new(center_x_pixels: f64, center_y_pixels: f64, radius_pixels: f64) -> EyeCircle {
        EyeCircle { center_x_pixels, center_y_pixels, radius_pixels }
    }
}

/// The two image circles of a dual fisheye frame, as found by circle detection or produced from
/// a `LensPreset`.
///
/// "Left" and "Right" always refer to the **position in the source frame** (left half, right
/// half), never to the viewer's eyes. Which half holds which eye is decided separately by
/// `ConversionSettings::swap_eyes`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EyeCircles {
    /// The circle in the left half of the source frame.
    pub left: EyeCircle,

    /// The circle in the right half of the source frame.
    pub right: EyeCircle,
}

impl EyeCircles {
    /// Creates the pair from the circle of each frame half.
    pub const fn new(left: EyeCircle, right: EyeCircle) -> EyeCircles {
        EyeCircles { left, right }
    }
}

/// An image circle expressed relative to the frame size, so that one lens preset fits every
/// recording resolution with the same aspect ratio.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NormalizedEyeCircle {
    /// Circle centre x divided by the whole frame width. 0 is the left edge, 1 the right edge; a left-half circle is near 0.25.
    pub center_x_fraction: f64,

    /// Circle centre y divided by the frame height. 0 is the top edge, 1 the bottom edge.
    pub center_y_fraction: f64,

    /// Circle radius divided by the whole frame **width**. Width is used for both axes of the
    /// radius so that the circle stays round whatever the frame aspect ratio is.
    pub radius_fraction_of_width: f64,
}

impl NormalizedEyeCircle {
    /// Creates a circle from its three fractions.
    pub const fn new(center_x_fraction: f64, center_y_fraction: f64, radius_fraction_of_width: f64) -> NormalizedEyeCircle {
        NormalizedEyeCircle { center_x_fraction, center_y_fraction, radius_fraction_of_width }
    }

    /// Converts the fractions to pixels for a source frame of the given size.
    pub fn to_pixels(&self, frame_width_pixels: i32, frame_height_pixels: i32) -> EyeCircle {
        EyeCircle::new(
            self.center_x_fraction * f64::from(frame_width_pixels),
            self.center_y_fraction * f64::from(frame_height_pixels),
            self.radius_fraction_of_width * f64::from(frame_width_pixels),
        )
    }
}
