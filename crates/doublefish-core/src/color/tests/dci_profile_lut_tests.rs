//! Port of tests/DoubleFish.Core.Tests/Color/DciProfileLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distance, r5c_output, sample};

#[test]
fn r5c_dci_expands_video_range_after_interpolating_the_signed_toe() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::DciP3, RawGamma::Dci);
    assert!(fitted.worker_tables().1);

    let output = sample(&fitted, 6060, 6060, 6060);
    assert_eq!(0, output[0]);
    assert_eq!(output[0], output[1]);
    assert_eq!(output[0], output[2]);

    let output = sample(&fitted, 7685, 7685, 7685);
    assert!((955..=959).contains(&output[0]), "{}", output[0]);
    assert_eq!(output[0], output[1]);
    assert_eq!(output[0], output[2]);
}

#[test]
fn r5c_dci_approximates_a_held_colour() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::DciP3, RawGamma::Dci);
    let output = sample(&fitted, 20520, 17752, 14052);

    assert_distance(output[0], 19835, 100);
    assert_distance(output[1], 14462, 100);
    assert_distance(output[2], 4045, 100);
}

#[test]
fn r5c_dci_retains_a_separate_diffuse_colour() {
    let _state = test_state::shared();
    let output = sample(&r5c_output(RawColorSpace::DciP3, RawGamma::Dci), 26094, 23652, 20878);

    assert_distance(output[0], 33537, 80);
    assert_distance(output[1], 25175, 60);
    assert_distance(output[2], 16400, 210);
}

#[test]
fn r5c_dci_approximates_held_warm_bayer_colours() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue) in [
        (16174_u16, 14137_u16, 10814_u16, 10996, 8694, 2363),
        (21284, 16553, 13038, 21500, 12336, 502),
        (24884, 22432, 15865, 29270, 23711, 542),
    ] {
        let output = sample(&r5c_output(RawColorSpace::DciP3, RawGamma::Dci), red, green, blue);

        assert_distance(output[0], expected_red, 170);
        assert_distance(output[1], expected_green, 170);
        assert_distance(output[2], expected_blue, 200);
    }
}

#[test]
fn r5c_dci_recovers_colour_in_held_signed_highlights() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue, tolerance) in [
        (36110_u16, 43927_u16, 48087_u16, 44671, 59482, 65535, 19_500),
        (29750, 35696, 40881, 30179, 47870, 60493, 23_500),
    ] {
        let output = sample(&r5c_output(RawColorSpace::DciP3, RawGamma::Dci), red, green, blue);

        let total_error = (i32::from(output[0]) - expected_red).abs()
            + (i32::from(output[1]) - expected_green).abs()
            + (i32::from(output[2]) - expected_blue).abs();
        assert!((0..=tolerance).contains(&total_error), "{total_error}");
    }
}