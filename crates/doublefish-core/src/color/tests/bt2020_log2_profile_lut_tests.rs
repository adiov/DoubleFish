//! Port of tests/DoubleFish.Core.Tests/Color/Bt2020Log2ProfileLutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_profile_lut::test_support::{assert_distances, r5c_output, sample};
use crate::color::raw_profile_lut::RawProfileLut;

#[test]
fn r5c_rendering_approximates_held_bayer_colours() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue, tolerance) in [
        (4475_u16, 2083_u16, 3582_u16, 4575, 2413, 4252, 2),
        (2429, 2083, 4475, 2580, 2372, 4997, 8),
        (23970, 22263, 13861, 24555, 23280, 7140, 32),
    ] {
        let rendering = r5c_output(RawColorSpace::Bt2020, RawGamma::CanonLog2);
        let output = sample(&rendering, red, green, blue);

        assert_distances(output, [expected_red, expected_green, expected_blue], tolerance);
    }
}

#[test]
fn r5c_rendering_preserves_the_neutral_transfer() {
    let _state = test_state::shared();
    let rendering = r5c_output(RawColorSpace::Bt2020, RawGamma::CanonLog2);
    let generic = RawProfileLut::for_output(RawColorSpace::Bt2020, RawGamma::CanonLog2).unwrap();
    assert!(!rendering.worker_tables().1);
    assert!(rendering.worker_tables().2.is_none());

    for i in (0..=i32::from(u16::MAX)).step_by(31) {
        let input = i as u16;
        let expected = sample(&generic, input, input, input);
        let actual = sample(&rendering, input, input, input);
        assert!(expected == actual, "Neutral input {i} changed.");
    }
}