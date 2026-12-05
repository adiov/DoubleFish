//! Port of tests/DoubleFish.Core.Tests/Color/LogToRec709LookTests.cs.
//!
//! Checks the pieces of the display rendering (Rec.709 curve, highlight roll-off) and the
//! complete log-to-Rec.709 look.

use super::lut_provider_tests::ALL_BUILT_INS;
use crate::api::BuiltInColorTransform;
use crate::color::log_curves::{self, LogCurve};
use crate::color::log_to_rec709_look::{LogSourceFormat, LogToRec709Look};
use crate::color::matrix3x3::Vector3;
use crate::color::rgb_color_space::RgbColorSpace;
use crate::color::{bt709_transfer_function, built_in_luts, highlight_roll_off};
use crate::support::cmath;

/// The C# `AllBuiltIns`: every built-in transform that is not a view assist.
fn all_built_ins() -> impl Iterator<Item = BuiltInColorTransform> {
    ALL_BUILT_INS.into_iter().filter(|built_in| !built_in_luts::is_view_assist(*built_in))
}

fn grey(value: f64) -> Vector3 {
    Vector3::new(value, value, value)
}

/// xUnit's `Assert.Equal(expected, actual, tolerance)` for doubles.
#[track_caller]
fn assert_equal_tolerance(expected: f64, actual: f64, tolerance: f64) {
    assert!(
        expected == actual || (expected - actual).abs() <= tolerance,
        "expected {expected}, actual {actual}, tolerance {tolerance}"
    );
}

/// xUnit's `Assert.InRange(actual, low, high)`.
#[track_caller]
fn assert_in_range(actual: f64, low: f64, high: f64) {
    assert!(low <= actual && actual <= high, "{actual} is not in the range {low} to {high}");
}

// ---- Rec.709 transfer function ----

#[test]
fn bt709_encode_matches_the_recommendations_formula() {
    // BT.709: V = 1.099 * L^0.45 - 0.099 above the toe, V = 4.5 * L in it.
    // The engine carries 1.099 and 0.099 to more digits, hence the 0.0005 slack
    // (half a 10-bit code).
    assert_equal_tolerance(1.099 * cmath::pow(0.18, 0.45) - 0.099, bt709_transfer_function::encode(0.18), 5e-4);
    assert_equal_tolerance(4.5 * 0.01, bt709_transfer_function::encode(0.01), 1e-12);
    assert_equal_tolerance(0.0, bt709_transfer_function::encode(0.0), 1e-12);
    assert_equal_tolerance(1.0, bt709_transfer_function::encode(1.0), 1e-12);
}

#[test]
fn bt709_has_no_jump_at_the_end_of_the_toe() {
    const TOE_END: f64 = 0.018053968510807;
    let below = bt709_transfer_function::encode(TOE_END - 1e-12);
    let above = bt709_transfer_function::encode(TOE_END + 1e-12);
    assert_equal_tolerance(below, above, 1e-9);
}

#[test]
fn bt709_decode_undoes_encode() {
    let mut linear = 0.0;
    while linear <= 4.0 {
        assert_equal_tolerance(
            linear,
            bt709_transfer_function::decode(bt709_transfer_function::encode(linear)),
            1e-9,
        );
        linear += 0.001;
    }
}

// ---- Highlight roll-off ----

#[test]
fn roll_off_leaves_everything_below_the_knee_untouched() {
    let mut signal = 0.0;
    while signal <= highlight_roll_off::KNEE_START_SIGNAL {
        assert_eq!(signal, highlight_roll_off::apply(signal));
        signal += 0.01;
    }
}

#[test]
fn roll_off_leaves_the_knee_with_slope_one_so_there_is_no_kink() {
    const STEP: f64 = 1e-6;
    let knee = highlight_roll_off::KNEE_START_SIGNAL;
    let slope_just_above = (highlight_roll_off::apply(knee + STEP) - highlight_roll_off::apply(knee)) / STEP;
    assert_equal_tolerance(1.0, slope_just_above, 1e-4);
}

#[test]
fn roll_off_keeps_rising_but_never_reaches_one() {
    let mut previous = highlight_roll_off::apply(highlight_roll_off::KNEE_START_SIGNAL);
    let mut signal = highlight_roll_off::KNEE_START_SIGNAL + 0.01;
    while signal <= 20.0 {
        let current = highlight_roll_off::apply(signal);
        assert!(current > previous, "Roll-off must increase at signal {signal}.");
        assert!(current < 1.0, "Roll-off must stay below 1.0 at signal {signal}.");
        previous = current;
        signal += 0.01;
    }
}

// ---- The complete look ----

#[test]
fn mid_grey_lands_where_a_rec709_camera_puts_it() {
    for built_in in all_built_ins() {
        let source = built_in_luts::get_source_format(built_in).unwrap();
        let look = LogToRec709Look::new(&source);
        let mid_grey_code = log_curves::encode(source.curve, 0.18);

        let output = look.convert(grey(mid_grey_code));

        // About 0.409: below the knee, so exactly the Rec.709 encoding of 18%.
        let expected = bt709_transfer_function::encode(0.18);
        assert_equal_tolerance(expected, output.x, 1e-9);
        assert_equal_tolerance(expected, output.y, 1e-9);
        assert_equal_tolerance(expected, output.z, 1e-9);
        assert_in_range(expected, 0.40, 0.42);
    }
}

#[test]
fn grey_ramp_stays_neutral_is_monotonic_and_stays_inside_zero_to_one() {
    for built_in in all_built_ins() {
        let look = LogToRec709Look::new(&built_in_luts::get_source_format(built_in).unwrap());
        let mut previous = -1.0;

        for ten_bit_code in 0..=1023 {
            let output = look.convert(grey(f64::from(ten_bit_code) / 1023.0));

            assert_equal_tolerance(output.x, output.y, 1e-9);
            assert_equal_tolerance(output.x, output.z, 1e-9);
            assert_in_range(output.y, 0.0, 1.0);
            assert!(output.y >= previous, "Output must not decrease at 10-bit code {ten_bit_code}.");
            previous = output.y;
        }
    }
}

#[test]
fn black_code_and_below_give_black_and_the_top_code_gives_near_white_without_clipping() {
    for built_in in all_built_ins() {
        let source = built_in_luts::get_source_format(built_in).unwrap();
        let look = LogToRec709Look::new(&source);
        let black_code = log_curves::encode(source.curve, 0.0);

        assert_equal_tolerance(0.0, look.convert(grey(black_code)).y, 1e-9);
        assert_eq!(0.0, look.convert(grey(0.0)).y);

        let top = look.convert(grey(1.0)).y;
        assert_in_range(top, 0.95, 1.0);
        assert!(top < 1.0, "The brightest recordable value is compressed, not clipped.");
    }
}

#[test]
fn white_card_is_compressed_by_the_knee_but_stays_brighter_than_mid_tones() {
    let look = LogToRec709Look::new(&LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::BT709));
    let white_card_code = log_curves::encode(LogCurve::CanonLog3, 0.90);

    let output = look.convert(grey(white_card_code)).y;

    assert!(output < bt709_transfer_function::encode(0.90), "A 90% card sits above the knee and is compressed.");
    assert_in_range(output, 0.80, 0.92);
}

#[test]
fn colours_outside_bt709_are_clipped_into_range() {
    let look = LogToRec709Look::new(&LogSourceFormat::new(LogCurve::CanonLog3, RgbColorSpace::CINEMA_GAMUT));

    // Strong green signal with red and blue at black level: far outside BT.709.
    let black = log_curves::encode(LogCurve::CanonLog3, 0.0);
    let bright = log_curves::encode(LogCurve::CanonLog3, 0.5);
    let output = look.convert(Vector3::new(black, bright, black));

    assert_eq!(0.0, output.x);
    assert_in_range(output.y, 0.5, 1.0);
    assert_eq!(0.0, output.z);
}

#[test]
fn with_bt709_gamut_channels_are_independent_tone_curve_only() {
    let look = LogToRec709Look::new(&LogSourceFormat::new(LogCurve::CanonLog, RgbColorSpace::BT709));

    let colour = look.convert(Vector3::new(0.3, 0.5, 0.7));

    assert_equal_tolerance(look.convert(grey(0.3)).x, colour.x, 1e-9);
    assert_equal_tolerance(look.convert(grey(0.5)).y, colour.y, 1e-9);
    assert_equal_tolerance(look.convert(grey(0.7)).z, colour.z, 1e-9);
}
