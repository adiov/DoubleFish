//! Helpers shared by the ported test files: what xUnit's assertions do.

/// `Math.Round(value, digits)` of .NET (ties to even on the scaled value).
pub(crate) fn round_to(value: f64, digits: i32) -> f64 {
    if value.abs() < 1e16 {
        let power = 10f64.powi(digits);
        (value * power).round_ties_even() / power
    } else {
        value
    }
}

/// xUnit `Assert.Equal(expected, actual, precision)` for doubles: both values rounded to `precision` decimals
/// must be equal.
#[track_caller]
pub(crate) fn assert_equal_precision(expected: f64, actual: f64, precision: i32) {
    let (e, a) = (round_to(expected, precision), round_to(actual, precision));
    assert!(
        e == a || (e.is_nan() && a.is_nan()),
        "expected {expected} (rounded {e}), actual {actual} (rounded {a}), precision {precision}"
    );
}

/// True when the environment variable STAB_LONG is "1" (the long run of the C# tests).
pub(crate) fn long_tests_enabled() -> bool {
    std::env::var("STAB_LONG").is_ok_and(|v| v == "1")
}
