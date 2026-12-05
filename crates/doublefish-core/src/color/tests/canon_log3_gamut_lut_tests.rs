//! Port of tests/DoubleFish.Core.Tests/Color/CanonLog3GamutLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distances, r5c_output, sample};

#[test]
fn r5c_log3_gamut_retains_the_signed_normalized_transfer() {
    let _state = test_state::shared();
    for (space, input, expected) in [
        (RawColorSpace::Bt709, 0_u16, 6086_u16),
        (RawColorSpace::Bt709, 4475, 7788),
        (RawColorSpace::Bt709, 6080, 8196),
        (RawColorSpace::Bt709, 20143, 16069),
        (RawColorSpace::Bt2020, 0, 6086),
        (RawColorSpace::Bt2020, 4475, 7788),
        (RawColorSpace::Bt2020, 6080, 8196),
        (RawColorSpace::Bt2020, 20143, 16069),
    ] {
        let fitted = r5c_output(space, RawGamma::CanonLog3);
        assert!(!fitted.worker_tables().1);
        assert!(fitted.worker_tables().2.is_none());
        let output = sample(&fitted, input, input, input);

        assert_eq!(expected, output[0]);
        assert_eq!(expected, output[1]);
        assert_eq!(expected, output[2]);
    }
}

#[test]
fn r5c_log3_gamut_approximates_a_held_shadow() {
    let _state = test_state::shared();
    for (space, measured_red, measured_green, measured_blue) in
        [(RawColorSpace::Bt709, 6171, 7145, 7057), (RawColorSpace::Bt2020, 6430, 7108, 7077)]
    {
        let output = sample(&r5c_output(space, RawGamma::CanonLog3), 578, 2429, 2429);

        assert_distances(output, [measured_red, measured_green, measured_blue], 32);
    }
}

#[test]
fn r5c_bt709_log3_approximates_a_held_colour_at_black() {
    let _state = test_state::shared();
    let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3), 7190, 6080, 11582);

    let total_error = (i32::from(output[0]) - 8613).abs()
        + (i32::from(output[1]) - 7927).abs()
        + (i32::from(output[2]) - 10362).abs();
    assert!((0..=250).contains(&total_error), "{total_error}");
}

#[test]
fn r5c_bt709_log3_matches_a_positive_shadow_tile() {
    let _state = test_state::shared();
    let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::CanonLog3), 18580, 21912, 24359);

    assert_eq!(9631, output[0]);
    assert_eq!(17442, output[1]);
    assert_eq!(21487, output[2]);
}