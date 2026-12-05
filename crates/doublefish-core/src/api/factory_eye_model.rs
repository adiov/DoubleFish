//! Port of src/DoubleFish.Core/Api/FactoryEyeModel.cs.

use super::FactoryLensModel;

/// The optics of one eye of a dual lens as the manufacturer describes them: where the optical
/// centre falls on the frame, how large the image is, and how this eye's lens is turned relative
/// to the rig. Part of a [`FactoryLensModel`], which also holds what both eyes share (the field
/// of view and the distortion polynomial) and does the projection.
///
/// **Named by eye, not by frame half.** `FactoryLensModel::left_eye` is the lens whose picture
/// the viewer's left eye must see, wherever it is in the frame.
///
/// **Pixel coordinates.** The centre is a *frame coordinate* of the whole source frame, measured
/// from the **top-left corner** of the frame: x grows to the right, y grows downwards, the frame
/// spans 0 to its width and 0 to its height, and the centre of the first pixel is at (0.5, 0.5).
/// This is the same convention as `EyeCircle` and `EyeCalibration`, and it is what the lens data
/// means physically: a distance on the sensor from the edge of the recorded area, divided by the
/// size of a pixel. Positions therefore scale in plain proportion with the frame size. A
/// resampler that looks pixels up by index subtracts
/// [`FactoryLensModel::PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS`] (see
/// [`SourcePixel::x_pixel_index`]). The convention was settled by rendering: with it our own
/// remap of the sample clip lies within 0.02 pixels of the camera maker's export, half a pixel
/// closer than when the numbers are read as pixel indices.
///
/// **Angles** use the application's convention (see `Rotation`): positive yaw = this eye looks
/// right, positive pitch = it looks up, positive roll = its picture turns clockwise for the
/// viewer; yaw is applied first, then pitch, then roll. They mean: to find what the viewer sees
/// in direction d, look through this lens in direction `yaw x pitch x roll x d`. How they are
/// derived from the lens data:
///
/// - The lens data holds three angles per eye in thousandths of a degree: a pan, a tilt and a
///   roll (written lambda, psi and roll in our formulas). They combine in the order "pan first,
///   then tilt, then roll" as seen from the output ray, with the camera looking along -z.
/// - Positive pan (lambda) makes the lens sample further to the **left**, so it contributes `yaw = -lambda`.
/// - Positive tilt (psi) makes the lens sample **higher**, so it contributes `pitch = +psi`.
/// - Positive camera roll turns the sampled picture clockwise, so it contributes `roll = +roll`.
/// - Because the camera's order of the three turns is the reverse of ours, the three values
///   stored here are obtained by building the camera's rotation exactly and reading our yaw,
///   pitch and roll back out of it. For the fraction-of-a-degree angles found in real lenses they
///   differ from the simple sign rules above by about a thousandth of a degree at most.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FactoryEyeModel {
    /// Optical centre x in the whole source frame, in pixels from the frame's left edge (the first pixel's centre is at 0.5). Includes this unit's measured offset when the model comes from the clip.
    pub center_x_pixels: f64,

    /// Optical centre y, in pixels from the frame's top edge, growing downwards. Includes this unit's measured offset when the model comes from the clip.
    pub center_y_pixels: f64,

    /// Distance from the optical centre, in source pixels, at which an ideal equidistant fisheye
    /// of this focal length would image a ray 90 degrees off axis. It is the scale of the lens
    /// before distortion and magnification: the ideal focal length is `radius_90_pixels / (pi / 2)`
    /// pixels per radian.
    pub radius_90_pixels: f64,

    /// Per-unit scale factor applied to the horizontal (x) distance from the centre; 1 = design size.
    pub magnify_horizontal: f64,

    /// Per-unit scale factor applied to the vertical (y) distance from the centre; 1 = design size.
    pub magnify_vertical: f64,

    /// Factory pointing of this eye, positive = looks right.
    pub yaw_degrees: f64,

    /// Factory pointing of this eye, positive = looks up.
    pub pitch_degrees: f64,

    /// Factory rotation of this eye about its axis, positive = its picture turns clockwise for the viewer.
    pub roll_degrees: f64,
}

impl FactoryEyeModel {
    /// Creates the model from its eight values, in the order of the C# record.
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        center_x_pixels: f64,
        center_y_pixels: f64,
        radius_90_pixels: f64,
        magnify_horizontal: f64,
        magnify_vertical: f64,
        yaw_degrees: f64,
        pitch_degrees: f64,
        roll_degrees: f64,
    ) -> FactoryEyeModel {
        FactoryEyeModel {
            center_x_pixels,
            center_y_pixels,
            radius_90_pixels,
            magnify_horizontal,
            magnify_vertical,
            yaw_degrees,
            pitch_degrees,
            roll_degrees,
        }
    }
}

/// A position in the source frame produced by [`FactoryLensModel`], in frame coordinates: pixels
/// from the frame's top-left corner, the same convention as [`FactoryEyeModel`] and `EyeCircle`.
/// The centre of the pixel with index (i, j) is at (i + 0.5, j + 0.5); use
/// [`Self::x_pixel_index`] and [`Self::y_pixel_index`] to look pixels up.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SourcePixel {
    /// Distance from the frame's left edge, in pixels.
    pub x_pixels: f64,

    /// Distance from the frame's top edge, in pixels, growing downwards.
    pub y_pixels: f64,

    /// Angle between the ray and the lens axis, in degrees (0 = centre of the image circle),
    /// before any clamping. Compare it with `FactoryLensModel::fov_degrees` / 2 to know whether
    /// the lens really sees that direction.
    pub field_angle_degrees: f64,
}

impl SourcePixel {
    /// Creates a position from its three values.
    pub const fn new(x_pixels: f64, y_pixels: f64, field_angle_degrees: f64) -> SourcePixel {
        SourcePixel { x_pixels, y_pixels, field_angle_degrees }
    }

    /// The same x as a continuous pixel index, where a whole number is the centre of a pixel:
    /// `x_pixels` minus [`FactoryLensModel::PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS`]. This
    /// is the number a resampler interpolates at.
    pub fn x_pixel_index(&self) -> f64 {
        self.x_pixels - FactoryLensModel::PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS
    }

    /// The same y as a continuous pixel index (whole number = pixel centre), growing downwards.
    pub fn y_pixel_index(&self) -> f64 {
        self.y_pixels - FactoryLensModel::PIXEL_INDEX_TO_FRAME_COORDINATE_OFFSET_PIXELS
    }
}
