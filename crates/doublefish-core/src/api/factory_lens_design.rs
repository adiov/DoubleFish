//! Port of src/DoubleFish.Core/Api/FactoryLensDesign.cs.

use super::DistortionCoefficients;

/// The design values of one dual lens **type**, in physical units: what is true of every unit of
/// that lens, without any per-unit measurement. See `FactoryLensDefaults` (Calibration) for the
/// built-in list and for turning a design into a `FactoryLensModel`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FactoryLensDesign {
    /// Lens name as the camera writes it into clips, for example "RF-S3.9mm F3.5 STM DUAL FISHEYE".
    pub lens_name: String,

    /// Distance of each image circle centre from the middle of the sensor, in millimetres. The
    /// **left eye's** circle is this far to the **right** of the middle, the right eye's the same
    /// distance to the left (the optical paths cross); both are at mid height.
    pub circle_center_offset_millimetres: f64,

    /// Diameter of the image circle at `fov_degrees` under the ideal equidistant law, in millimetres on the sensor.
    pub image_circle_diameter_millimetres: f64,

    /// Full field of view the lens is specified for, in degrees.
    pub fov_degrees: f64,

    /// The six percent coefficients of the distortion polynomial.
    pub distortion_percent_coefficients: DistortionCoefficients,

    /// Distance between the two lens axes, in millimetres.
    pub baseline_millimetres: f64,

    /// Width of the sensor area a full-width recording covers on the camera bodies this lens is
    /// made for, in millimetres. Only used when a clip names the lens but does not say which
    /// sensor area it recorded; a cropped recording mode would then be mis-scaled.
    pub typical_sensor_width_millimetres: f64,
}
