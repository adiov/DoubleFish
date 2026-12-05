//! Port of tests/DoubleFish.Core.Tests/Color/Cmt709ProfileLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distance, assert_distances, r5c_output, sample};

fn total_error(output: [u16; 3], expected: [i32; 3]) -> i32 {
    (i32::from(output[0]) - expected[0]).abs()
        + (i32::from(output[1]) - expected[1]).abs()
        + (i32::from(output[2]) - expected[2]).abs()
}

#[test]
fn r5c_cmt709_has_a_monotone_neutral_axis() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Cmt709);
    let mut previous = 0_u16;
    for code in (0..=i32::from(u16::MAX)).step_by(31) {
        let grey = code as u16;
        let output = sample(&fitted, grey, grey, grey);
        assert_eq!(output[0], output[1]);
        assert_eq!(output[0], output[2]);
        assert!(output[0] >= previous);
        previous = output[0];
    }

    let output = sample(&fitted, 2083, 2083, 2083);
    assert!(output[0] <= 16);
}

#[test]
fn r5c_cmt709_approximates_a_held_shadow_colour() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Cmt709);
    let output = sample(&fitted, 16286, 14052, 13861);

    assert_distance(output[0], 10698, 80);
    assert_distance(output[1], 5847, 80);
    assert_distance(output[2], 6023, 80);
}

#[test]
fn r5c_cmt709_keeps_signed_source_shadows_near_the_measured_toe() {
    let _state = test_state::shared();
    for (red, green, blue, measured_red, measured_green, measured_blue, tolerance) in
        [(4096_u16, 2048_u16, 2048_u16, 0, 0, 0, 1), (6329, 3924, 3563, 1427, 1255, 1270, 45)]
    {
        let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::Cmt709), red, green, blue);

        assert_distances(output, [measured_red, measured_green, measured_blue], tolerance);
    }
}

#[test]
fn r5c_cmt709_corrects_luminance_on_a_held_midtone_tile() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Cmt709);
    let output = sample(&fitted, 29595, 33658, 31022);

    let total = total_error(output, [25091, 43239, 32729]);
    assert!((0..=3300).contains(&total), "{total}");
}

#[test]
fn r5c_cmt709_matches_held_positive_gamut_colours() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue, tolerance) in
        [(29976_u16, 32401_u16, 28763_u16, 29649, 40841, 27637, 650), (32543, 30086, 26094, 43515, 34434, 22147, 325)]
    {
        let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Cmt709);
        let output = sample(&fitted, red, green, blue);

        let total = total_error(output, [expected_red, expected_green, expected_blue]);
        assert!((0..=tolerance).contains(&total), "{total}");
    }
}

#[test]
fn r5c_cmt709_recovers_warm_bayer_highlight_red() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue) in [
        (42780_u16, 38665_u16, 35093_u16, 65136, 49295, 39470),
        (38057, 33701, 29575, 58048, 39952, 27902),
        (37621, 33840, 29750, 56234, 40616, 28213),
    ] {
        let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::Cmt709), red, green, blue);

        // Since the look follows the table's own recipe (note 09, 4.8) these bright warm samples sit in the
        // zone where its highlight chroma is still approximate. With the look's white shared with Canon 709 (note 09,
        // 4.14) the brightest of them, the first, went from 682, 227 and 820 codes off to 77, 16 and 108; the other two are up to 720
        // codes off here, while six developed frames went from 99.84 % to 99.97 % parity.
        assert_distance(output[0], expected_red, 720);
        assert_distance(output[1], expected_green, 265);
        assert_distance(output[2], expected_blue, 720);
    }
}