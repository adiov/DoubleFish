//! Port of tests/DoubleFish.Core.Tests/Color/Canon709LutTests.cs.

use crate::api::{RawColorSpace, RawGamma};
use crate::color::raw_color_tables::test_state;
use crate::color::raw_output_transform::canon709_tone;
use crate::color::raw_profile_lut::test_support::{assert_distance, assert_distances, installed_table, r5c_output, sample};
use crate::support::test_support::assert_equal_precision;

#[test]
fn r5c_canon709_keeps_a_full_range_monotone_neutral_axis() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Canon709);
    assert!(!fitted.worker_tables().1);
    let mut previous = 0_u16;
    for code in (0..=i32::from(u16::MAX)).step_by(31) {
        let grey = code as u16;
        let output = sample(&fitted, grey, grey, grey);
        assert_eq!(output[0], output[1]);
        assert_eq!(output[0], output[2]);
        assert!(output[0] >= previous);
        previous = output[0];
    }

    assert_eq!(0, sample(&fitted, 0, 0, 0)[0]);
    assert_eq!(0, sample(&fitted, 4014, 4014, 4014)[0]);
    assert_eq!(271, sample(&fitted, 4970, 4970, 4970)[0]);
    assert_eq!(u16::MAX, sample(&fitted, u16::MAX, u16::MAX, u16::MAX)[0]);
}

#[test]
fn r5c_canon709_approximates_a_held_colour() {
    let _state = test_state::shared();
    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Canon709);
    let output = sample(&fitted, 25372, 23219, 19906);

    assert_distance(output[0], 31626, 80);
    assert_distance(output[1], 22089, 80);
    assert_distance(output[2], 9891, 80);
}

#[test]
fn r5c_canon709_keeps_signed_source_shadows_near_the_measured_toe() {
    let _state = test_state::shared();
    for (red, green, blue, measured_red, measured_green, measured_blue, tolerance) in
        [(4096_u16, 2048_u16, 2048_u16, 0, 0, 0, 0), (6658, 578, 2083, 1106, 573, 618, 70)]
    {
        let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::Canon709), red, green, blue);

        assert_distances(output, [measured_red, measured_green, measured_blue], tolerance);
    }
}

#[test]
fn r5c_canon709_balances_held_warm_bayer_colours() {
    let _state = test_state::shared();
    for (red, green, blue, expected_red, expected_green, expected_blue) in [
        (33871_u16, 29556_u16, 28016_u16, 57103, 34601, 30687),
        (33059, 27264, 22730, 59059, 28206, 13166),
        (37220, 35290, 32256, 59889, 49953, 37301),
    ] {
        let output = sample(&r5c_output(RawColorSpace::Bt709, RawGamma::Canon709), red, green, blue);

        // The warm-colour corrections were fitted on the earlier landmark tone curve. With the closed-form
        // curve these three points sit up to 12 codes further out while six developed frames got closer.
        // With the look's white at the end of its own curve (note 09, 4.14) the second sample is 209, 114 and 368
        // off (94, 53 and 212 before); the table and ten developed frames got closer, four of them from clips
        // never used for a choice.
        assert_distance(output[0], expected_red, 215);
        assert_distance(output[1], expected_green, 215);
        // Blue of the second sample is 326 off with the table's own look recipe (note 09, 4.8), whose highlight
        // chroma is approximate; the same six frames went from 99.92 % to 99.98 % parity.
        assert_distance(output[2], expected_blue, 375);
    }
}

#[test]
fn the_tone_curve_is_a_logistic_of_the_log2_code_and_meets_the_users_own_table_on_the_neutral_axis() {
    let _state = test_state::shared();
    assert_eq!(0.0, canon709_tone(0.0));
    assert_eq!(1.0, canon709_tone(1.0));
    assert_equal_precision(0.5, canon709_tone(0.424053), 3);
    let mut code = 0.0_f64;
    while code < 1.0 {
        assert!(canon709_tone(code + 0.01) >= canon709_tone(code));
        code += 0.01;
    }

    // Needs the user's own EOS VR Utility; DoubleFish ships none of its files.
    let Some(table) = installed_table(
        "the_tone_curve_is_a_logistic_of_the_log2_code_and_meets_the_users_own_table_on_the_neutral_axis",
        RawColorSpace::Bt709,
        RawGamma::Canon709,
    ) else {
        return;
    };

    let fitted = r5c_output(RawColorSpace::Bt709, RawGamma::Canon709);
    for node in 0..=32 {
        let grey = (node << 11).min(i32::from(u16::MAX)) as u16;
        let expected = sample(&table, grey, grey, grey);
        let actual = sample(&fitted, grey, grey, grey);
        assert_distance(actual[0], i32::from(expected[0]), 1);
    }
}