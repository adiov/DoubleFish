//! Port of src/DoubleFish.Core/Color/BradfordAdaptation.cs.
//!
//! Bradford chromatic adaptation: re-expresses CIE XYZ colours seen under one white point as the
//! colours that look the same under another white point.
//!
//! It is only needed when a source and a destination colour space have different white points.
//! Every colour space the engine ships today uses D65, so the built-in conversions never call
//! this; it exists so that `RgbColorSpace::create_conversion_matrix` stays correct if a colour
//! space with another white (for example a D60 or DCI white) is added.
//!
//! Source of the cone response matrix: Lam, K. M. (1985), "Metamerism and colour constancy"
//! (University of Bradford); the same matrix is used by the ICC profile specification for its
//! chromatic adaptation tag.

use super::matrix3x3::Matrix3x3;
use super::rgb_color_space::Chromaticity;

/// The Bradford matrix: CIE XYZ to "sharpened" cone-like responses. These nine numbers define
/// the method and cannot be derived from anything simpler.
const XYZ_TO_CONE_RESPONSE: Matrix3x3 =
    Matrix3x3::new(0.8951, 0.2664, -0.1614, -0.7502, 1.7135, 0.0367, 0.0389, -0.0685, 1.0296);

/// Creates the XYZ to XYZ matrix that adapts colours from `source_white` to `destination_white`.
///
/// Method (von Kries scaling in the Bradford cone space): convert to cone responses, scale each
/// response by destination white / source white, convert back. The source white therefore maps
/// exactly onto the destination white.
pub(crate) fn create_matrix(source_white: Chromaticity, destination_white: Chromaticity) -> Matrix3x3 {
    let source_cone = XYZ_TO_CONE_RESPONSE.transform(source_white.to_xyz_with_unit_luminance());
    let destination_cone = XYZ_TO_CONE_RESPONSE.transform(destination_white.to_xyz_with_unit_luminance());

    let cone_scaling = Matrix3x3::diagonal(
        destination_cone.x / source_cone.x,
        destination_cone.y / source_cone.y,
        destination_cone.z / source_cone.z,
    );

    XYZ_TO_CONE_RESPONSE.inverted().multiply(cone_scaling).multiply(XYZ_TO_CONE_RESPONSE)
}
