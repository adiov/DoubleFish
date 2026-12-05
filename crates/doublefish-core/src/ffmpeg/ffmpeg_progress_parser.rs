//! Port of src/DoubleFish.Core/FFmpeg/FFmpegProgressParser.cs.

use crate::support::dotnet_text;
use crate::TimeSpan;

use super::ffmpeg_process::FFmpegProgressSnapshot;

/// Turns the text FFmpeg prints for `-progress pipe:1` into [`FFmpegProgressSnapshot`] values.
///
/// FFmpeg prints one `key=value` pair per line, in blocks. Every block ends with the line
/// `progress=continue`, or `progress=end` for the last one (observed with FFmpeg 7.1.1):
///
/// ```text
/// frame=120
/// fps=57.30
/// out_time_us=3933333
/// ...
/// progress=continue
/// ```
///
/// Before the first frame is written, `out_time_us` is `N/A`; such values count as zero.
#[derive(Debug, Default)]
pub(crate) struct FFmpegProgressParser {
    frame: i64,
    fps: f64,
    out_time: TimeSpan,
}

impl FFmpegProgressParser {
    pub(crate) fn new() -> FFmpegProgressParser {
        FFmpegProgressParser::default()
    }

    /// Feeds one line of FFmpeg's progress output (without its line break). Returns a snapshot
    /// when the line completes a block (it is a `progress=` line); otherwise `None`.
    pub(crate) fn add_line(&mut self, line: Option<&str>) -> Option<FFmpegProgressSnapshot> {
        if dotnet_text::is_null_or_white_space(line) {
            return None;
        }

        let line = line?;
        let separator_index = line.find('=')?;
        if separator_index == 0 {
            return None;
        }

        let key = dotnet_text::trim(&line[..separator_index]);
        let value = dotnet_text::trim(&line[separator_index + 1..]);

        match key {
            "frame" => {
                if let Some(parsed_frame) = dotnet_text::try_parse_i64(value) {
                    self.frame = parsed_frame;
                }

                None
            }
            "fps" => {
                if let Some(parsed_fps) = try_parse_float(value) {
                    self.fps = parsed_fps;
                }

                None
            }
            "out_time_us" => {
                // Microseconds. A TimeSpan tick is 100 nanoseconds, so 10 ticks per microsecond.
                // (The C# product is unchecked and wraps.)
                if let Some(microseconds) = dotnet_text::try_parse_i64(value).filter(|microseconds| *microseconds >= 0) {
                    self.out_time = TimeSpan::from_ticks(microseconds.wrapping_mul(10));
                }

                None
            }
            "progress" => Some(FFmpegProgressSnapshot {
                frame: self.frame,
                fps: self.fps,
                out_time: self.out_time,
                is_end: value == "end",
            }),
            _ => None,
        }
    }
}

/// `double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value)`: optional
/// white space on both sides, an optional sign, digits with an optional decimal point and an
/// optional exponent; also "NaN", "Infinity" and "-Infinity" (any letter case). No thousands
/// separators, no hexadecimal.
pub(crate) fn try_parse_float(text: &str) -> Option<f64> {
    let text = text.trim_end_matches('\0');
    let text = text.trim_matches(|character: char| matches!(character, '\u{09}'..='\u{0d}' | ' '));
    try_parse_float_body(text, true)
}

/// The number itself, without surrounding white space. `allow_sign_and_exponent` is false for
/// `NumberStyles.AllowDecimalPoint`.
pub(crate) fn try_parse_float_body(text: &str, allow_sign_and_exponent: bool) -> Option<f64> {
    if text.is_empty() {
        return None;
    }

    if allow_sign_and_exponent {
        let (negative, unsigned) = match text.as_bytes()[0] {
            b'-' => (true, &text[1..]),
            b'+' => (false, &text[1..]),
            _ => (false, text),
        };
        // .NET Core 3.0 and later also take the symbols with a sign in front.
        if unsigned.eq_ignore_ascii_case("nan") {
            return Some(f64::NAN);
        }

        if unsigned.eq_ignore_ascii_case("infinity") {
            return Some(if negative { f64::NEG_INFINITY } else { f64::INFINITY });
        }
    }

    // What remains must be [sign] digits [. digits] [e [sign] digits] with at least one digit.
    let bytes = text.as_bytes();
    let mut index = 0;
    if allow_sign_and_exponent && matches!(bytes.first(), Some(b'+' | b'-')) {
        index += 1;
    }

    let mut digit_count = 0;
    while index < bytes.len() && bytes[index].is_ascii_digit() {
        index += 1;
        digit_count += 1;
    }

    if index < bytes.len() && bytes[index] == b'.' {
        index += 1;
        while index < bytes.len() && bytes[index].is_ascii_digit() {
            index += 1;
            digit_count += 1;
        }
    }

    if digit_count == 0 {
        return None;
    }

    if allow_sign_and_exponent && index < bytes.len() && matches!(bytes[index], b'e' | b'E') {
        let mut exponent_index = index + 1;
        if matches!(bytes.get(exponent_index), Some(b'+' | b'-')) {
            exponent_index += 1;
        }

        let exponent_digits_start = exponent_index;
        while exponent_index < bytes.len() && bytes[exponent_index].is_ascii_digit() {
            exponent_index += 1;
        }

        if exponent_index == exponent_digits_start {
            return None;
        }

        index = exponent_index;
    }

    if index != bytes.len() {
        return None;
    }

    // Rust reads the same grammar and rounds correctly, as .NET Core 3.0 and later do.
    text.parse::<f64>().ok()
}
