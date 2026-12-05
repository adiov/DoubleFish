//! Port of tests/DoubleFish.Core.Tests/Color/LogCurvesTests.cs.
//!
//! Checks the log transfer functions against the anchor points Canon publishes (10-bit code
//! values for black, mid-grey and white cards) and against their own inverses.
//!
//! Not ported: `UnknownCurve_IsRejected` casts 99 to `LogCurve`; a Rust `LogCurve` is always one
//! of the three curves.

use crate::color::log_curves::{self, LogCurve};
use crate::support::{cmath, dotnet_math};

const MAX_TEN_BIT_CODE: f64 = 1023.0;

const ALL_CURVES: [LogCurve; 3] = [LogCurve::CanonLog, LogCurve::CanonLog2, LogCurve::CanonLog3];

/// xUnit's `Assert.Equal(expected, actual, tolerance)` for doubles.
#[track_caller]
fn assert_equal_tolerance(expected: f64, actual: f64, tolerance: f64) {
    assert!(
        expected == actual || (expected - actual).abs() <= tolerance,
        "expected {expected}, actual {actual}, tolerance {tolerance}"
    );
}

fn to_ten_bit_code(curve: LogCurve, reflectance: f64) -> i32 {
    (log_curves::encode(curve, reflectance) * MAX_TEN_BIT_CODE).round() as i32
}

#[test]
fn stabilization_log3_preserves_the_camera_scale_and_precision() {
    for (code, bits) in [
        (99, 0xbc6b1f26_u32),
        (100, 0xbc630084),
        (128, 0x00000000),
        (156, 0x3c630088),
        (157, 0x3c6b1f26),
        (849, 0x40b224c4),
    ] {
        let expected = f32::from_bits(bits);
        let actual = log_curves::decode_canon_log3_camera_luma(code as f32 / 1023_f32);

        assert!(
            expected.next_down() <= actual && actual <= expected.next_up(),
            "code {code}: expected {expected:e}, actual {actual:e}"
        );
    }
}

#[test]
fn encode_matches_published_ten_bit_code_values() {
    for (curve, reflectance, expected_code) in [
        // Original Canon Log: 0% / 18% / 90% reflectance = code 128 / 351 / 614
        // (table in L. Thorpe, "Canon-Log Transfer Characteristic", 2012).
        (LogCurve::CanonLog, 0.00, 128),
        (LogCurve::CanonLog, 0.18, 351),
        (LogCurve::CanonLog, 0.90, 614),
        // Canon Log 3: black at code 128 (Canon's "Canon Log Gamma Curves" white
        // paper, 2018), 18% grey at 34.3% = code 351 (Canon C70 gamma/gamut guide).
        (LogCurve::CanonLog3, 0.00, 128),
        (LogCurve::CanonLog3, 0.18, 351),
        // Canon Log 2: black at code 95 (same white paper), 18% grey at 39.8% =
        // code 407 (same guide).
        (LogCurve::CanonLog2, 0.00, 95),
        (LogCurve::CanonLog2, 0.18, 407),
    ] {
        assert_eq!(expected_code, to_ten_bit_code(curve, reflectance), "{curve:?} at {reflectance}");
    }
}

#[test]
fn canon_log_equals_the_2012_formula_expressed_as_video_level() {
    for reflectance in [0.0, 0.02, 0.18, 0.90, 7.20] {
        // The 2012 white paper writes the curve as a fraction of video level
        // ("IRE"): 0.529136 * log10(10.1596 * x + 1) + 0.0730597, x = reflectance / 0.9,
        // and maps video level to 10-bit codes as level * 876 + 64.
        // The engine uses the later full-range form; both must describe the same curve.
        let video_level = 0.529136 * cmath::log10(10.1596 * (reflectance / 0.9) + 1.0) + 0.0730597;
        let expected_code = video_level * 876.0 + 64.0;

        let actual_code = log_curves::encode(LogCurve::CanonLog, reflectance) * MAX_TEN_BIT_CODE;

        assert_equal_tolerance(expected_code, actual_code, 0.01);
    }
}

#[test]
fn decode_undoes_encode_from_below_black_to_bright_highlights() {
    for curve in ALL_CURVES {
        // -0.05 exercises the mirrored branch below black; 16.0 is more than
        // six stops above mid-grey.
        let mut scene_linear = -0.05;
        while scene_linear <= 16.0 {
            let code = log_curves::encode(curve, scene_linear);
            let round_tripped = log_curves::decode(curve, code);

            // The published constants have 8 significant digits, so the
            // segments of Canon Log 3 meet to about 1e-8, not exactly.
            assert_equal_tolerance(scene_linear, round_tripped, 1e-6 * dotnet_math::max(1.0, scene_linear.abs()));
            scene_linear += 0.003;
        }
    }
}

#[test]
fn encode_undoes_decode_over_the_whole_code_range() {
    for curve in ALL_CURVES {
        for ten_bit_code in 0..=1023 {
            let code = f64::from(ten_bit_code) / MAX_TEN_BIT_CODE;
            let round_tripped = log_curves::encode(curve, log_curves::decode(curve, code));
            assert_equal_tolerance(code, round_tripped, 1e-7);
        }
    }
}

#[test]
fn decode_is_strictly_increasing() {
    for curve in ALL_CURVES {
        let mut previous = log_curves::decode(curve, 0.0);
        for ten_bit_code in 1..=1023 {
            let current = log_curves::decode(curve, f64::from(ten_bit_code) / MAX_TEN_BIT_CODE);
            assert!(current > previous, "Decode must increase at 10-bit code {ten_bit_code}.");
            previous = current;
        }
    }
}

#[test]
fn canon_log3_has_no_jump_where_the_straight_segment_meets_the_log_segments() {
    for breakpoint_scene_linear in [0.014 * 0.9, -0.014 * 0.9] {
        const STEP: f64 = 1e-9;
        let below = log_curves::encode(LogCurve::CanonLog3, breakpoint_scene_linear - STEP);
        let above = log_curves::encode(LogCurve::CanonLog3, breakpoint_scene_linear + STEP);

        // Far less than one 16-bit code (1.5e-5).
        assert_equal_tolerance(below, above, 1e-7);
    }
}

#[test]
fn decode_of_black_code_is_zero() {
    for curve in ALL_CURVES {
        let black_code = log_curves::encode(curve, 0.0);
        assert_equal_tolerance(0.0, log_curves::decode(curve, black_code), 1e-12);
    }
}
