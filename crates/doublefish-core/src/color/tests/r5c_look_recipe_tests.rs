//! Port of tests/DoubleFish.Core.Tests/Color/R5CLookRecipeTests.cs.
//!
//! The tone looks, the clip to the visible colours and the working space as measured on the tables
//! (reference note 09, 4.8 to 4.12).

use crate::api::{RawColorSpace, RawGamma};
use crate::color::log_curves::{self, LogCurve};
use crate::color::matrix3x3::Vector3;
use crate::color::r5c_gamut_compression::R5CGamutCompression;
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distance, installed_table, r5c_output};
use crate::color::rgb_color_space::RgbColorSpace;
use crate::support::dotnet_math;
use crate::support::test_support::assert_equal_precision;

/// xUnit's `Assert.NotEqual(expected, actual, precision)`: different after rounding both to `precision` decimals.
#[track_caller]
fn assert_not_equal_precision(expected: f64, actual: f64, precision: i32) {
    let scale = 10_f64.powi(precision);
    let round = |value: f64| (value * scale).round_ties_even() / scale;
    assert!(round(expected) != round(actual), "{expected} and {actual} are equal within {precision} decimals");
}

#[test]
fn restoring_the_hue_keeps_the_tone_mapped_intensity_and_chroma() {
    let original = Vector3::new(0.74, 0.40, 0.55);
    let mapped = Vector3::new(0.546, 0.371, 0.456);

    let restored = R5CGamutCompression::try_restore_hue(original, mapped, None).expect("both colours are visible");
    let again = R5CGamutCompression::try_restore_hue(restored, restored, None).expect("the colour is visible");
    // A colour that already has its own hue is left as it is.
    assert_equal_precision(restored.x, again.x, 9);
    assert_equal_precision(restored.y, again.y, 9);
    assert_equal_precision(restored.z, again.z, 9);

    // The hue is that of the original: restoring toward the original from either colour agrees.
    let same = R5CGamutCompression::try_restore_hue(original, restored, None).expect("both colours are visible");
    assert_equal_precision(restored.x, same.x, 9);
    assert_equal_precision(restored.y, same.y, 9);
    assert_equal_precision(restored.z, same.z, 9);
    assert_not_equal_precision(mapped.y, restored.y, 4);
}

#[test]
fn colours_outside_the_visible_range_are_left_to_the_caller() {
    assert!(R5CGamutCompression::try_restore_hue(Vector3::new(0.05, 0.05, 6.0), Vector3::new(0.1, 0.1, 1.0), None)
        .is_none());
}

#[test]
fn the_wide_dr_neutral_axis_is_the_makers_own_curve_up_to_super_white() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::WideDr);
    let nodes = fitted.worker_tables().0;
    // Node 18 is 90 % white (x = 1.0019): 4096 + 56064 * 0.7995. Node 25 is above 100 %.
    assert_distance(nodes[neutral(18)], 48919, 2);
    assert_distance(nodes[neutral(25)], 65181, 2);

    fn neutral(node: usize) -> usize {
        (node * 33 * 33 + node * 33 + node) * 3
    }
}

#[test]
fn colours_outside_the_visible_ones_are_clipped_to_the_spectral_locus_toward_white() {
    let to_xyz = RgbColorSpace::CINEMA_GAMUT.create_rgb_to_xyz_matrix();

    // The blue primary of Cinema Gamut lies outside the visible colours; the tables bring it to 457 nm.
    let blue = Vector3::new(0.0, 0.0, 0.06);
    let clipped = R5CGamutCompression::try_clip_to_visible(blue).expect("the colour has light");
    let before = to_xyz.transform(blue);
    let mut after = to_xyz.transform(clipped);
    let mut sum = after.x + after.y + after.z;
    assert_equal_precision(before.x + before.y + before.z, sum, 12);
    assert_equal_precision(0.1481, after.x / sum, 3);
    assert_equal_precision(0.0256, after.y / sum, 3);

    // The green primary comes to 541 nm.
    let clipped = R5CGamutCompression::try_clip_to_visible(Vector3::new(0.0, 0.08, 0.0)).expect("the colour has light");
    after = to_xyz.transform(clipped);
    sum = after.x + after.y + after.z;
    assert_equal_precision(0.2392, after.x / sum, 3);
    assert_equal_precision(0.7464, after.y / sum, 3);
}

#[test]
fn visible_colours_are_not_clipped() {
    let skin = Vector3::new(0.45, 0.30, 0.22);
    assert_eq!(Some(skin), R5CGamutCompression::try_clip_to_visible(skin));
    assert!(R5CGamutCompression::try_clip_to_visible(Vector3::new(0.0, 0.0, 0.0)).is_none());
}

#[test]
fn a_compressed_colour_keeps_its_hue_and_a_colour_inside_the_gate_is_left_alone() {
    let to_bt709 = RgbColorSpace::create_conversion_matrix(&RgbColorSpace::CINEMA_GAMUT, &RgbColorSpace::BT709);
    let compression = R5CGamutCompression::new(
        to_bt709,
        |scene| log_curves::encode(LogCurve::CanonLog2, scene * 0.9),
        log_curves::decode(LogCurve::CanonLog2, 1.0) / 0.9,
        log_curves::decode(LogCurve::CanonLog2, 0.0) / 0.9,
        f64::INFINITY,
        f64::NAN,
    );

    // A saturated visible red outside BT.709: the compression moves it along the line to its focus, so
    // the result already has the hue of the original (note 09, 4.12).
    let red = Vector3::new(0.9, 0.12, 0.05);
    let (destination, compressed) = compression.try_map(red).expect("the colour is visible");
    assert!(compressed);
    assert!(
        dotnet_math::min(destination.x, dotnet_math::min(destination.y, destination.z))
            >= log_curves::decode(LogCurve::CanonLog2, 0.0) / 0.9 - 1e-9
    );
    let mapped = to_bt709.invert().unwrap().transform(destination);
    let same = R5CGamutCompression::try_restore_hue(red, mapped, None).expect("both colours are visible");
    assert_equal_precision(mapped.x, same.x, 7);
    assert_equal_precision(mapped.y, same.y, 7);
    assert_equal_precision(mapped.z, same.z, 7);

    // A skin tone is far inside the gate: the plain matrix result.
    let skin = Vector3::new(0.45, 0.30, 0.22);
    let (destination, compressed) = compression.try_map(skin).expect("the colour is visible");
    assert!(!compressed);
    assert_eq!(to_bt709.transform(skin), destination);
}

// Mean absolute node error against the user's own tables, in 16-bit codes, with about 3 % headroom over the
// values of 2026-11-29 in the ICtCp space (note 09, 4.12 to 4.16). Needs an installed EOS VR Utility; DoubleFish ships none of its files.
#[test]
fn the_formula_profiles_stay_within_the_measured_distance_of_the_users_own_tables() {
    let _state = test_state::shared();
    for (space, gamma, limit) in [
        (RawColorSpace::Bt709, RawGamma::CanonLog2, 1823.0),
        (RawColorSpace::Bt709, RawGamma::Bt709, 319.0),
        (RawColorSpace::Bt709, RawGamma::CanonLog3, 863.0),
        (RawColorSpace::Bt709, RawGamma::WideDr, 632.0),
        (RawColorSpace::Bt709, RawGamma::Cmt709, 1502.0),
        (RawColorSpace::Bt709, RawGamma::Canon709, 1490.0),
        (RawColorSpace::Bt2020, RawGamma::CanonLog2, 1251.0),
        (RawColorSpace::Bt2020, RawGamma::CanonLog3, 611.0),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 271.0),
        (RawColorSpace::Bt2020, RawGamma::WideDr, 541.0),
        (RawColorSpace::Bt2020, RawGamma::Pq, 1424.0),
        (RawColorSpace::Bt2020, RawGamma::Hlg, 547.0),
        (RawColorSpace::DciP3, RawGamma::CanonLog2, 1854.0),
        (RawColorSpace::DciP3, RawGamma::CanonLog3, 809.0),
        (RawColorSpace::DciP3, RawGamma::Dci, 1076.0),
    ] {
        let Some(table) = installed_table(
            "the_formula_profiles_stay_within_the_measured_distance_of_the_users_own_tables",
            space,
            gamma,
        ) else {
            continue;
        };

        let expected = table.worker_tables().0;
        let formulas = r5c_output(space, gamma);
        let actual = formulas.worker_tables().0;
        assert_eq!(expected.len(), actual.len());
        let mut sum = 0.0_f64;
        for index in 0..expected.len() {
            sum += f64::from((i32::from(expected[index]) - i32::from(actual[index])).abs());
        }

        let mean = sum / expected.len() as f64;
        println!("  {space:?} {gamma:?}: mean difference {mean}, limit {limit}");
        assert!(mean >= 0.0 && mean <= limit, "{space:?} {gamma:?}: {mean}");
    }
}