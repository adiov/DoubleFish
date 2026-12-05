//! Ports of tests/DoubleFish.Core.Tests/Lenses.

mod circle_detector_ffmpeg_tests;
mod circle_finder_tests;
mod lens_presets_tests;

/// xUnit's `Assert.InRange(actual, low, high)`.
#[track_caller]
fn assert_in_range(actual: f64, low: f64, high: f64) {
    assert!(low <= actual && actual <= high, "{actual} is not in the range {low} to {high}");
}
