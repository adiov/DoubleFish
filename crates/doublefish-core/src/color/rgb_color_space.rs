//! Port of src/DoubleFish.Core/Color/RgbColorSpace.cs.

use super::bradford_adaptation;
use super::matrix3x3::{Matrix3x3, Vector3};

/// A colour's position in the CIE 1931 xy chromaticity diagram (hue and saturation without brightness).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Chromaticity {
    /// CIE x coordinate.
    pub(crate) x: f64,
    /// CIE y coordinate.
    pub(crate) y: f64,
}

impl Chromaticity {
    pub(crate) const fn new(x: f64, y: f64) -> Chromaticity {
        Chromaticity { x, y }
    }

    /// Converts to CIE XYZ with luminance Y = 1: X = x / y, Y = 1, Z = (1 - x - y) / y.
    pub(crate) fn to_xyz_with_unit_luminance(self) -> Vector3 {
        Vector3::new(self.x / self.y, 1.0, (1.0 - self.x - self.y) / self.y)
    }
}

/// The colorimetry of an RGB encoding: where its red, green and blue primaries and its white
/// sit in the CIE xy diagram. Everything else (the RGB to XYZ matrix, gamut conversions) is
/// derived from these four points in code, so no pre-computed matrices appear in the source.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RgbColorSpace {
    /// Human-readable name, used in LUT titles and error messages.
    pub(crate) name: &'static str,
    /// Chromaticity of the red primary.
    pub(crate) red: Chromaticity,
    /// Chromaticity of the green primary.
    pub(crate) green: Chromaticity,
    /// Chromaticity of the blue primary.
    pub(crate) blue: Chromaticity,
    /// Chromaticity of the white point (R = G = B).
    pub(crate) white: Chromaticity,
}

impl RgbColorSpace {
    /// CIE standard illuminant D65 as rounded in the ITU-R recommendations
    /// (x = 0.3127, y = 0.3290). All three colour spaces below use it.
    pub(crate) const D65: Chromaticity = Chromaticity::new(0.3127, 0.3290);

    /// HDTV primaries. Source: Recommendation ITU-R BT.709-6, table 1
    /// "Picture characteristics", item 1.3/1.4.
    pub(crate) const BT709: RgbColorSpace = RgbColorSpace {
        name: "BT.709",
        red: Chromaticity::new(0.640, 0.330),
        green: Chromaticity::new(0.300, 0.600),
        blue: Chromaticity::new(0.150, 0.060),
        white: RgbColorSpace::D65,
    };

    /// UHDTV wide gamut primaries. Source: Recommendation ITU-R BT.2020-2, table 3 "System colorimetry".
    pub(crate) const BT2020: RgbColorSpace = RgbColorSpace {
        name: "BT.2020",
        red: Chromaticity::new(0.708, 0.292),
        green: Chromaticity::new(0.170, 0.797),
        blue: Chromaticity::new(0.131, 0.046),
        white: RgbColorSpace::D65,
    };

    /// Canon's Cinema Gamut. The green and blue primaries lie outside the spectral locus (y above
    /// 1, y below 0): they are mathematical corner points chosen so the triangle encloses
    /// everything the sensor can see, not real colours.
    ///
    /// Source: Canon, "EOS C500 Firmware Update" notes (2014), which introduced Cinema Gamut; the
    /// same values are tabulated in the open source colour-science library (canon_cinema_gamut
    /// dataset), which is where they were read for this project. White point D65.
    pub(crate) const CINEMA_GAMUT: RgbColorSpace = RgbColorSpace {
        name: "Cinema Gamut",
        red: Chromaticity::new(0.740, 0.270),
        green: Chromaticity::new(0.170, 1.140),
        blue: Chromaticity::new(0.080, -0.100),
        white: RgbColorSpace::D65,
    };

    /// Derives the matrix that turns linear RGB in this colour space into CIE XYZ, scaled so that
    /// RGB (1, 1, 1) gives the white point with Y = 1.
    ///
    /// Method (the standard one, e.g. SMPTE RP 177): put the XYZ of the three primaries (each at
    /// unit luminance) into the columns of a matrix P. The primaries' real brightnesses are
    /// unknown scale factors S = (Sr, Sg, Sb); they follow from requiring P * S = XYZ of white.
    /// The result is P with each column multiplied by its scale factor.
    ///
    /// # Panics
    /// When the three primaries lie on one line (the C# throws `InvalidOperationException`); no
    /// colour space of the engine does.
    pub(crate) fn create_rgb_to_xyz_matrix(&self) -> Matrix3x3 {
        let primaries_at_unit_luminance = Matrix3x3::from_columns(
            self.red.to_xyz_with_unit_luminance(),
            self.green.to_xyz_with_unit_luminance(),
            self.blue.to_xyz_with_unit_luminance(),
        );

        let white_xyz = self.white.to_xyz_with_unit_luminance();
        let primary_scales = primaries_at_unit_luminance.inverted().transform(white_xyz);

        primaries_at_unit_luminance.multiply(Matrix3x3::diagonal(primary_scales.x, primary_scales.y, primary_scales.z))
    }

    /// Derives the matrix that turns CIE XYZ into linear RGB in this colour space.
    ///
    /// # Panics
    /// As [`RgbColorSpace::create_rgb_to_xyz_matrix`].
    pub(crate) fn create_xyz_to_rgb_matrix(&self) -> Matrix3x3 {
        self.create_rgb_to_xyz_matrix().inverted()
    }

    /// Derives the matrix that converts linear RGB from one colour space to another: source RGB
    /// to XYZ, then (only when the two white points differ) a Bradford chromatic adaptation, then
    /// XYZ to destination RGB. Colours outside the destination gamut come out with negative
    /// components; clipping them is the caller's decision.
    ///
    /// # Panics
    /// As [`RgbColorSpace::create_rgb_to_xyz_matrix`].
    pub(crate) fn create_conversion_matrix(source: &RgbColorSpace, destination: &RgbColorSpace) -> Matrix3x3 {
        let source_to_xyz = source.create_rgb_to_xyz_matrix();
        let xyz_to_destination = destination.create_xyz_to_rgb_matrix();

        if source.white == destination.white {
            return xyz_to_destination.multiply(source_to_xyz);
        }

        let adaptation = bradford_adaptation::create_matrix(source.white, destination.white);
        xyz_to_destination.multiply(adaptation).multiply(source_to_xyz)
    }
}
