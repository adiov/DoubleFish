//! Port of tests/DoubleFish.Core.Tests/Color/RgbColorSpaceTests.cs.
//!
//! Checks the matrices derived from primaries against numbers printed in the standards, and the
//! algebraic properties any such matrix must have.

use crate::color::bradford_adaptation;
use crate::color::matrix3x3::{Matrix3x3, Vector3};
use crate::color::rgb_color_space::{Chromaticity, RgbColorSpace};
use crate::color::Error;

const ALL_COLOR_SPACES: [RgbColorSpace; 3] = [RgbColorSpace::BT709, RgbColorSpace::BT2020, RgbColorSpace::CINEMA_GAMUT];

/// xUnit's `Assert.Equal(expected, actual, tolerance)` for doubles.
#[track_caller]
fn assert_equal_tolerance(expected: f64, actual: f64, tolerance: f64) {
    assert!(
        expected == actual || (expected - actual).abs() <= tolerance,
        "expected {expected}, actual {actual}, tolerance {tolerance}"
    );
}

#[track_caller]
fn assert_close(expected: Vector3, actual: Vector3, tolerance: f64) {
    assert_equal_tolerance(expected.x, actual.x, tolerance);
    assert_equal_tolerance(expected.y, actual.y, tolerance);
    assert_equal_tolerance(expected.z, actual.z, tolerance);
}

#[track_caller]
fn assert_has_chromaticity(expected: Chromaticity, xyz: Vector3) {
    let sum = xyz.x + xyz.y + xyz.z;
    assert_equal_tolerance(expected.x, xyz.x / sum, 1e-12);
    assert_equal_tolerance(expected.y, xyz.y / sum, 1e-12);
}

#[test]
fn bt709_rgb_to_xyz_matches_the_matrix_printed_in_the_srgb_standard() {
    // IEC 61966-2-1 (sRGB, same primaries and white as BT.709) prints the matrix to four decimals.
    let matrix = RgbColorSpace::BT709.create_rgb_to_xyz_matrix();

    assert_close(Vector3::new(0.4124, 0.2126, 0.0193), matrix.transform(Vector3::new(1.0, 0.0, 0.0)), 1e-4);
    assert_close(Vector3::new(0.3576, 0.7152, 0.1192), matrix.transform(Vector3::new(0.0, 1.0, 0.0)), 1e-4);
    assert_close(Vector3::new(0.1805, 0.0722, 0.9505), matrix.transform(Vector3::new(0.0, 0.0, 1.0)), 1e-4);
}

#[test]
fn bt2020_luminance_row_matches_the_luma_coefficients_in_the_recommendation() {
    // BT.2020 derives its luma equation Y = 0.2627 R + 0.6780 G + 0.0593 B from the primaries;
    // the middle row of our matrix must reproduce it.
    let matrix = RgbColorSpace::BT2020.create_rgb_to_xyz_matrix();

    assert_equal_tolerance(0.2627, matrix.m21, 1e-4);
    assert_equal_tolerance(0.6780, matrix.m22, 1e-4);
    assert_equal_tolerance(0.0593, matrix.m23, 1e-4);
}

#[test]
fn rgb_to_xyz_sends_white_to_the_white_point_and_each_primary_to_its_chromaticity() {
    for space in ALL_COLOR_SPACES {
        let matrix = space.create_rgb_to_xyz_matrix();

        assert_close(space.white.to_xyz_with_unit_luminance(), matrix.transform(Vector3::new(1.0, 1.0, 1.0)), 1e-12);
        assert_has_chromaticity(space.red, matrix.transform(Vector3::new(1.0, 0.0, 0.0)));
        assert_has_chromaticity(space.green, matrix.transform(Vector3::new(0.0, 1.0, 0.0)));
        assert_has_chromaticity(space.blue, matrix.transform(Vector3::new(0.0, 0.0, 1.0)));
    }
}

#[test]
fn xyz_to_rgb_is_the_inverse_of_rgb_to_xyz() {
    for space in ALL_COLOR_SPACES {
        let round_trip = space.create_xyz_to_rgb_matrix().multiply(space.create_rgb_to_xyz_matrix());

        let probe = Vector3::new(0.2, 0.5, 0.9);
        assert_close(probe, round_trip.transform(probe), 1e-12);
    }
}

#[test]
fn conversion_to_bt709_keeps_greys_grey() {
    for space in ALL_COLOR_SPACES {
        // All three spaces share the D65 white, so R = G = B must stay R = G = B.
        let matrix = RgbColorSpace::create_conversion_matrix(&space, &RgbColorSpace::BT709);
        assert_close(Vector3::new(0.18, 0.18, 0.18), matrix.transform(Vector3::new(0.18, 0.18, 0.18)), 1e-12);
    }
}

#[test]
fn conversion_between_the_same_space_is_the_identity() {
    let matrix = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::BT2020, &RgbColorSpace::BT2020);
    let probe = Vector3::new(0.1, 0.6, 0.3);
    assert_close(probe, matrix.transform(probe), 1e-12);
}

#[test]
fn wide_gamut_green_falls_outside_bt709_and_comes_out_with_negative_red_and_blue() {
    let matrix = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::BT2020, &RgbColorSpace::BT709);
    let result = matrix.transform(Vector3::new(0.0, 1.0, 0.0));

    assert!(result.x < 0.0, "BT.2020 green needs negative BT.709 red.");
    assert!(result.y > 1.0, "BT.2020 green is more saturated than BT.709 green.");
    assert!(result.z < 0.0, "BT.2020 green needs negative BT.709 blue.");
}

#[test]
fn wider_gamuts_contain_bt709_so_bt709_primaries_convert_to_positive_values() {
    for wide in [RgbColorSpace::BT2020, RgbColorSpace::CINEMA_GAMUT] {
        let matrix = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::BT709, &wide);
        for primary in [Vector3::new(1.0, 0.0, 0.0), Vector3::new(0.0, 1.0, 0.0), Vector3::new(0.0, 0.0, 1.0)] {
            let result = matrix.transform(primary);
            assert!(result.x >= 0.0 && result.y >= 0.0 && result.z >= 0.0, "BT.709 lies inside {}.", wide.name);
        }
    }
}

#[test]
fn bradford_adaptation_moves_the_source_white_exactly_onto_the_destination_white() {
    let d50 = Chromaticity::new(0.3457, 0.3585);
    let adaptation = bradford_adaptation::create_matrix(RgbColorSpace::D65, d50);

    assert_close(
        d50.to_xyz_with_unit_luminance(),
        adaptation.transform(RgbColorSpace::D65.to_xyz_with_unit_luminance()),
        1e-12,
    );
}

#[test]
fn bradford_adaptation_between_equal_whites_is_the_identity() {
    let adaptation = bradford_adaptation::create_matrix(RgbColorSpace::D65, RgbColorSpace::D65);
    let probe = Vector3::new(0.3, 0.4, 0.5);
    assert_close(probe, adaptation.transform(probe), 1e-12);
}

#[test]
fn conversion_adapts_the_white_point_when_the_two_spaces_disagree() {
    // A copy of BT.709 with a D50 white: white must still map to white.
    let bt709_with_d50_white =
        RgbColorSpace { name: "BT.709 D50", white: Chromaticity::new(0.3457, 0.3585), ..RgbColorSpace::BT709 };
    let matrix = RgbColorSpace::create_conversion_matrix(&bt709_with_d50_white, &RgbColorSpace::BT709);

    assert_close(Vector3::new(1.0, 1.0, 1.0), matrix.transform(Vector3::new(1.0, 1.0, 1.0)), 1e-12);
}

#[test]
fn invert_of_a_singular_matrix_throws() {
    let singular = Matrix3x3::new(1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 0.0, 0.0, 1.0);
    assert!(matches!(singular.invert(), Err(Error::InvalidOperation(_))));
}
