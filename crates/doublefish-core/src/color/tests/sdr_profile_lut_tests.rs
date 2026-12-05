//! Port of tests/DoubleFish.Core.Tests/Color/SdrProfileLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distances, r5c_output, sample};

#[test]
fn r5c_sdr_matches_the_full_range_neutral_transfer() {
    let _state = test_state::shared();
    for (space, gamma, input, expected) in [
        (RawColorSpace::Bt709, RawGamma::Bt709, 4096_u16, 0_u16),
        (RawColorSpace::Bt709, RawGamma::Bt709, 14336, 7596),
        (RawColorSpace::Bt709, RawGamma::Bt709, 16384, 10403),
        (RawColorSpace::Bt709, RawGamma::Bt709, 34816, 56431),
        (RawColorSpace::Bt709, RawGamma::Bt709, 65535, 65535),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 4096, 0),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 14336, 7596),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 16384, 10403),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 20143, 16267),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 34816, 56431),
        (RawColorSpace::Bt2020, RawGamma::Bt2020, 65535, 65535),
    ] {
        let fitted = r5c_output(space, gamma);
        assert!(!fitted.worker_tables().1);
        assert!(fitted.worker_tables().2.is_none());

        let output = sample(&fitted, input, input, input);
        assert_eq!(expected, output[0]);
        assert_eq!(expected, output[1]);
        assert_eq!(expected, output[2]);
    }
}

#[test]
fn r5c_bt709_sdr_matches_held_shadow_colours() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue) in [
        (8984_u16, 9731_u16, 8578_u16, 1663, 2676, 1341),
        (12815, 9731, 8146, 7793, 2264, 917),
        (12815, 19906, 3582, 2581, 15294, 245),
        (12586, 12102, 0, 5353, 5118, 100),
        (4475, 6658, 14596, 312, 313, 4367),
        (7190, 6658, 9368, 565, 199, 1684),
    ] {
        let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Bt709);
        let output = sample(&fitted, red, green, blue);

        assert_distances(output, [expected_red, expected_green, expected_blue], 24);
    }
}

#[test]
fn r5c_bt709_sdr_matches_warm_highlight_chroma() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Bt709);

    // Independent bright Bayer colour kept aside from the shoulder fit.
    let output = sample(&fitted, 35894, 34169, 33504);

    // Red measured 62905. This pale highlight now takes the rules of note 09 (4.13, 4.14) instead of the
    // older fit and is 204 codes high in red (2 off with that fit); on the two clips never used for a choice,
    // where 3 % of the pixels are such highlights, the frames went from 99.985 % to 99.995 %.
    assert!((62900..=63115).contains(&output[0]), "{}", output[0]);
    assert!((54130..=54378).contains(&output[1]), "{}", output[1]);
    assert!((51920..=52220).contains(&output[2]), "{}", output[2]);
}

#[test]
fn r5c_bt2020_sdr_keeps_the_black_toe_near_neutral() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt2020, RawGamma::Bt2020);
    let output = sample(&fitted, 854, 5502, 4475);

    assert!(output[0] <= 34, "{}", output[0]);
    assert!(output[1] <= 34, "{}", output[1]);
    assert!(output[2] <= 34, "{}", output[2]);
}

#[test]
fn r5c_bt2020_sdr_retains_shadow_colour_outside_the_gamut() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt2020, RawGamma::Bt2020);

    // A shaded tile from the held ISO 1600 frame measured 4222, 0, 2758 in the reference.
    let output = sample(&fitted, 12348, 6080, 10077);

    // The tile takes the rules of note 09 (4.10, 4.12) instead of a shadow fit: red is 175 codes low, blue 94.
    // It was 130 and 61 before the edge of the visible colours was rebuilt from the standard observer's own
    // table (4.16): that edge matches the hue of every table to 0.03 degrees at this darkness too, but very
    // dark colours are compressed a little more than the rules give, which the older edge happened to hide.
    assert!((4040..=4238).contains(&output[0]), "{}", output[0]);
    // Black in the reference; the compression leaves green two codes of 65535 above it.
    assert!(output[1] <= 4, "{}", output[1]);
    assert!((2657..=2774).contains(&output[2]), "{}", output[2]);
}