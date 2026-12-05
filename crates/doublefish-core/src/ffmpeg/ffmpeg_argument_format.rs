//! Port of src/DoubleFish.Core/FFmpeg/FFmpegArgumentFormat.cs.
//!
//! Formats values for FFmpeg's command line. Everything is written with the invariant culture:
//! FFmpeg expects a decimal point even on a computer whose regional settings use a decimal comma.

use crate::support::dotnet_text;
use crate::TimeSpan;

/// A time or duration as seconds with up to six decimals (microseconds, FFmpeg's own
/// resolution), for `-ss` and `-t`. Example: 1.5 seconds becomes "1.5".
pub(crate) fn seconds(time: TimeSpan) -> String {
    dotnet_text::format_double_custom(time.total_seconds(), 6)
}

/// A bitrate in kilobits per second with FFmpeg's "k" suffix, for example "256k".
pub(crate) fn kilobits(kilobits_per_second: i32) -> String {
    format!("{kilobits_per_second}k")
}

/// A whole number, for example a CRF value.
pub(crate) fn integer(value: i32) -> String {
    value.to_string()
}
