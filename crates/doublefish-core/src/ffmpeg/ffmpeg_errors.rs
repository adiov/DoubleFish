//! Port of src/DoubleFish.Core/FFmpeg/FFmpegErrors.cs.
//!
//! Builds `FFmpegFailedException` values with a readable headline. FFmpeg's log is technical, but
//! its last line usually names the cause ("No such filter", "No capable devices found", "No space
//! left on device"), so the headline quotes that line and the full tail goes into the error output.

use crate::support::dotnet_text;

use super::Error;

/// Creates the error for a run that ended with a non-zero exit code.
///
/// `what_failed` is what the engine was doing, as the start of a sentence, for example "FFmpeg
/// could not convert the clip"; `standard_error_tail` is the kept part of the error stream.
pub(crate) fn create(what_failed: &str, exit_code: i32, standard_error_tail: &str) -> Error {
    let message = match find_last_meaningful_line(standard_error_tail) {
        None => format!("{what_failed} (exit code {exit_code})."),
        Some(last_line) => format!("{what_failed} (exit code {exit_code}): {last_line}"),
    };
    Error::Api(crate::api::Error::FFmpegFailed { message, exit_code, error_output: standard_error_tail.to_string() })
}

/// `new FFmpegFailedException(message, exitCode, errorOutput)`.
pub(crate) fn failed(message: impl Into<String>, exit_code: i32, error_output: impl Into<String>) -> Error {
    Error::Api(crate::api::Error::FFmpegFailed { message: message.into(), exit_code, error_output: error_output.into() })
}

/// The last non-blank line of the log, trimmed, or `None` when the log is empty.
pub(crate) fn find_last_meaningful_line(standard_error_tail: &str) -> Option<&str> {
    standard_error_tail.split(['\r', '\n']).rev().map(dotnet_text::trim).find(|line| !line.is_empty())
}
