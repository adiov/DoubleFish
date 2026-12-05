//! Port of src/DoubleFish.Core/Api/ProjectionMode.cs.

/// Which lens geometry turns the fisheye circles into the VR180 picture
/// (`ConversionSettings::projection`).
///
/// Both modes read the same settings in the same way: the circle centres and the per-eye yaw,
/// pitch and roll of `ConversionSettings::left_eye` and `right_eye`, `horizon` and `swap_eyes`.
/// They differ only in the law that links "angle from the lens axis" to "distance from the
/// circle centre".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum ProjectionMode {
    /// The lens is treated as an ideal equidistant fisheye (distance from the centre proportional
    /// to the angle), remapped by FFmpeg's `v360` filter. Uses each eye's
    /// `EyeCalibration::radius_pixels` and `fov_degrees`. Works with or without a
    /// `ConversionSettings::lens_model`. With a real lens a smooth radial error of a few source
    /// pixels remains (about 5 px on the RF-S 3.9mm at 3840 wide). This is the default.
    #[default]
    Fast = 0,

    /// The lens is described by its full factory model (distortion polynomial and per-unit
    /// magnification of `ConversionSettings::lens_model`) and remapped by our own resampler.
    /// Needs `lens_model`; `ConversionSettings::validate` reports an error without it. The radius
    /// and field of view of the two `EyeCalibration` values are not used (see
    /// `ConversionSettings::get_lens_model_with_edits`).
    Precise = 1,
}
