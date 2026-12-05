//! Port of src/DoubleFish.Core/Projection/FilterGraphText.cs.
//!
//! How numbers and paths are written inside an FFmpeg filter graph. `Number(int)` and
//! `Number(double)` are `number_i32` and `number` here.

use super::{Error, Result};
use crate::support::dotnet_text;

/// A whole number, in plain ASCII digits whatever the user's regional settings.
pub(crate) fn number_i32(value: i32) -> String {
    value.to_string()
}

/// A number with at most six decimals, a decimal point, no exponent and no negative zero
/// (the C# format "0.######").
pub(crate) fn number(value: f64) -> String {
    let text = dotnet_text::format_double_custom(value, 6);
    if text == "-0" { "0".to_string() } else { text }
}

/// A file path as the value of a filter option (for example `lut3d=file=...`). FFmpeg reads such
/// a value twice: the graph parser takes quotes and backslashes, the filter's option parser takes
/// colons. So: forward slashes instead of backslashes, the drive colon escaped, the whole value
/// in single quotes, and an apostrophe in the path written outside the quotes.
pub(crate) fn quote_path_for_filter_option(path: &str) -> Result<String> {
    if path.is_empty() {
        return Err(Error::argument("The value cannot be an empty string.", "path"));
    }

    let escaped = path.replace('\\', "/").replace(':', r"\:").replace('\'', r"'\\\''");
    Ok(format!("'{escaped}'"))
}
