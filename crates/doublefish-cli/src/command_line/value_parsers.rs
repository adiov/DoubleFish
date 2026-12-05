//! Port of src/DoubleFish.Cli/CommandLine/ValueParsers.cs.
//!
//! Turns option values (text) into engine types. Numbers always use a decimal point, whatever the
//! regional settings of the machine, so that a command line works the same everywhere.

use doublefish_core::api::{
    AudioMode, BuiltInColorTransform, ColorTransform, EncoderSpeed, EyeCircle, LensMaskMode, ProjectionMode, Rotation,
    VideoCodec,
};
use doublefish_core::support::{dotnet_path, dotnet_text};
use doublefish_core::TimeSpan;

use crate::{CliError, Result};

/// Parses a whole number.
///
/// # Errors
/// [`CliError::Usage`] when the text is not a whole number.
pub fn parse_integer(option_name: &str, text: &str) -> Result<i32> {
    // `int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out int value)`.
    dotnet_text::try_parse_i64(text)
        .and_then(|value| i32::try_from(value).ok())
        .ok_or_else(|| CliError::usage(format!("{option_name}: '{text}' is not a whole number.")))
}

/// Parses a number with an optional decimal point.
///
/// # Errors
/// [`CliError::Usage`] when the text is not a finite number.
pub fn parse_number(option_name: &str, text: &str) -> Result<f64> {
    try_parse_double(text, NumberStyle::Float)
        .filter(|value| value.is_finite())
        .ok_or_else(|| CliError::usage(format!("{option_name}: '{text}' is not a number.")))
}

/// Parses a position in the clip: plain seconds ("12.5") or hours:minutes:seconds ("0:01:12.5",
/// "1:12.5").
///
/// # Errors
/// [`CliError::Usage`] when the text is not a time, or is negative.
pub fn parse_time(option_name: &str, text: &str) -> Result<TimeSpan> {
    let parts: Vec<&str> = text.split(':').collect();
    if (1..=3).contains(&parts.len()) {
        // Each part to the left is worth 60 times more: seconds, minutes, hours.
        let mut total_seconds = 0.0_f64;
        let mut all_parts_are_numbers = true;
        for part in parts {
            let Some(part_value) = try_parse_double(part, NumberStyle::AllowDecimalPoint) else {
                all_parts_are_numbers = false;
                break;
            };

            total_seconds = (total_seconds * 60.0) + part_value;
        }

        if all_parts_are_numbers && total_seconds.is_finite() {
            // `TimeSpan.FromSeconds` throws OverflowException for a time beyond its range.
            return TimeSpan::try_from_seconds(total_seconds).ok_or_else(|| CliError::Unhandled {
                exception: "System.OverflowException",
                message: "TimeSpan overflowed because the duration is too long.".to_string(),
            });
        }
    }

    Err(CliError::usage(format!("{option_name}: '{text}' is not a time. Use seconds (12.5) or h:mm:ss (0:01:12.5).")))
}

/// Parses "yaw,pitch,roll" in degrees (see [`Rotation`] for the directions).
///
/// # Errors
/// [`CliError::Usage`] when the text is not three numbers separated by commas.
pub fn parse_rotation(option_name: &str, text: &str) -> Result<Rotation> {
    let numbers = parse_three_numbers(option_name, text, "yaw,pitch,roll in degrees")?;
    Ok(Rotation::new(numbers[0], numbers[1], numbers[2]))
}

/// Parses "centreX,centreY,radius" in source pixels.
///
/// # Errors
/// [`CliError::Usage`] when the text is not three numbers separated by commas.
pub fn parse_circle(option_name: &str, text: &str) -> Result<EyeCircle> {
    let numbers = parse_three_numbers(option_name, text, "centreX,centreY,radius in source pixels")?;
    Ok(EyeCircle::new(numbers[0], numbers[1], numbers[2]))
}

/// Parses "none", a built-in colour conversion, or the path of a .cube file.
///
/// # Errors
/// [`CliError::Usage`] when the text is neither a known name nor a .cube path.
pub fn parse_color(option_name: &str, text: &str) -> Result<ColorTransform> {
    let built_in = match text.to_lowercase().as_str() {
        "none" => return Ok(ColorTransform::none()),
        "clog" => Some(BuiltInColorTransform::CanonLogRec709ToRec709),
        "clog2" => Some(BuiltInColorTransform::CanonLog2CinemaGamutToRec709),
        "clog3" => Some(BuiltInColorTransform::CanonLog3CinemaGamutToRec709),
        "clog3-assist" => Some(BuiltInColorTransform::CanonLog3CinemaGamutViewAssist),
        "clog3-bt2020" => Some(BuiltInColorTransform::CanonLog3Rec2020ToRec709),
        "clog3-bt2020-assist" => Some(BuiltInColorTransform::CanonLog3Rec2020ViewAssist),
        "clog3-bt709" => Some(BuiltInColorTransform::CanonLog3Rec709ToRec709),
        "clog3-bt709-assist" => Some(BuiltInColorTransform::CanonLog3Rec709ViewAssist),
        "pq" => Some(BuiltInColorTransform::Bt2020PqToRec709),
        "hlg" => Some(BuiltInColorTransform::Bt2020HlgToRec709),
        _ => None,
    };
    if let Some(built_in) = built_in {
        return Ok(ColorTransform::from_built_in(built_in));
    }

    if ends_with_ordinal_ignore_case(text, ".cube") {
        return Ok(ColorTransform::from_cube_lut(&get_full_path(text)?)?);
    }

    Err(CliError::usage(format!(
        "{option_name}: '{text}' is not none, clog, clog2, clog3, clog3-assist, clog3-bt2020, clog3-bt709, \
         clog3-bt2020-assist, clog3-bt709-assist, pq, hlg or a .cube file."
    )))
}

/// Parses the video codec name.
///
/// # Errors
/// [`CliError::Usage`] when the name is unknown.
pub fn parse_codec(option_name: &str, text: &str) -> Result<VideoCodec> {
    match text.to_lowercase().as_str() {
        "h264" => Ok(VideoCodec::H264),
        "h265" | "hevc" => Ok(VideoCodec::H265),
        "h265-nvenc" | "hevc-nvenc" => Ok(VideoCodec::H265Nvenc),
        "prores" => Ok(VideoCodec::ProRes422HQ),
        "dpx" => Ok(VideoCodec::DpxSequence),
        _ => Err(CliError::usage(format!("{option_name}: '{text}' is not h264, h265, h265-nvenc, prores or dpx."))),
    }
}

/// Parses the audio mode name.
///
/// # Errors
/// [`CliError::Usage`] when the name is unknown.
pub fn parse_audio(option_name: &str, text: &str) -> Result<AudioMode> {
    match text.to_lowercase().as_str() {
        "copy" => Ok(AudioMode::Copy),
        "aac" => Ok(AudioMode::Aac),
        "none" => Ok(AudioMode::None),
        _ => Err(CliError::usage(format!("{option_name}: '{text}' is not copy, aac or none."))),
    }
}

/// Parses the encoder speed name.
///
/// # Errors
/// [`CliError::Usage`] when the name is unknown.
pub fn parse_speed(option_name: &str, text: &str) -> Result<EncoderSpeed> {
    match text.to_lowercase().as_str() {
        "fast" => Ok(EncoderSpeed::Fast),
        "balanced" => Ok(EncoderSpeed::Balanced),
        "slow" => Ok(EncoderSpeed::Slow),
        _ => Err(CliError::usage(format!("{option_name}: '{text}' is not fast, balanced or slow."))),
    }
}

/// Parses "x,y" in source pixels (a circle centre).
///
/// # Errors
/// [`CliError::Usage`] when the text is not two numbers separated by a comma.
pub fn parse_center(option_name: &str, text: &str) -> Result<(f64, f64)> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 2 {
        return Err(CliError::usage(format!(
            "{option_name}: '{text}' must be two numbers separated by a comma (centreX,centreY in source pixels)."
        )));
    }

    Ok((parse_number(option_name, parts[0])?, parse_number(option_name, parts[1])?))
}

/// Parses the projection mode name.
///
/// # Errors
/// [`CliError::Usage`] when the name is unknown.
pub fn parse_projection(option_name: &str, text: &str) -> Result<ProjectionMode> {
    match text.to_lowercase().as_str() {
        "fast" => Ok(ProjectionMode::Fast),
        "precise" => Ok(ProjectionMode::Precise),
        _ => Err(CliError::usage(format!("{option_name}: '{text}' is not fast or precise."))),
    }
}

/// Parses the lens mask name.
///
/// # Errors
/// [`CliError::Usage`] when the name is unknown.
pub fn parse_lens_mask(option_name: &str, text: &str) -> Result<LensMaskMode> {
    match text.to_lowercase().as_str() {
        "auto" => Ok(LensMaskMode::Automatic),
        "off" => Ok(LensMaskMode::Off),
        "feather" => Ok(LensMaskMode::Feathered),
        "hard" => Ok(LensMaskMode::HardEdge),
        _ => Err(CliError::usage(format!("{option_name}: '{text}' is not auto, off, feather or hard."))),
    }
}

/// True when the text is a value of `--auto-horizon`: the words "tilt" and "roll" in any order,
/// separated by a comma, each at most once.
pub fn is_auto_horizon_axes(text: &str) -> bool {
    try_parse_auto_horizon_axes(text).is_some()
}

/// Parses the value of `--auto-horizon`: which of the camera's two recorded angles to level
/// (tilt, roll). An empty text (the option given alone) means both.
///
/// # Errors
/// [`CliError::Usage`] when the text is not "tilt", "roll" or "tilt,roll".
pub fn parse_auto_horizon_axes(option_name: &str, text: &str) -> Result<(bool, bool)> {
    if text.is_empty() {
        return Ok((true, true));
    }

    try_parse_auto_horizon_axes(text)
        .ok_or_else(|| CliError::usage(format!("{option_name}: '{text}' is not tilt, roll or tilt,roll.")))
}

fn try_parse_auto_horizon_axes(text: &str) -> Option<(bool, bool)> {
    let mut level_tilt = false;
    let mut level_roll = false;
    for word in text.to_lowercase().split(',') {
        match word {
            "tilt" if !level_tilt => level_tilt = true,
            "roll" if !level_roll => level_roll = true,
            _ => return None,
        }
    }

    Some((level_tilt, level_roll))
}

fn parse_three_numbers(option_name: &str, text: &str, expected: &str) -> Result<[f64; 3]> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 3 {
        return Err(CliError::usage(format!(
            "{option_name}: '{text}' must be three numbers separated by commas ({expected})."
        )));
    }

    Ok([parse_number(option_name, parts[0])?, parse_number(option_name, parts[1])?, parse_number(option_name, parts[2])?])
}

/// `Path.GetFullPath(path)`. The error is the `ArgumentException` .NET throws (an empty path, a
/// NUL character), which no `catch` of the C# takes.
pub(crate) fn get_full_path(path: &str) -> Result<String> {
    dotnet_path::get_full_path(path)
        .map_err(|message| CliError::Unhandled { exception: "System.ArgumentException", message })
}

/// `text.EndsWith(suffix, StringComparison.OrdinalIgnoreCase)` for an ASCII suffix.
pub(crate) fn ends_with_ordinal_ignore_case(text: &str, suffix: &str) -> bool {
    text.len() >= suffix.len()
        && text.is_char_boundary(text.len() - suffix.len())
        && text[text.len() - suffix.len()..].eq_ignore_ascii_case(suffix)
}

/// The two `NumberStyles` the C# reads a `double` with.
#[derive(Clone, Copy, PartialEq, Eq)]
enum NumberStyle {
    /// `NumberStyles.Float`: white space on both sides, a leading sign, a decimal point, an exponent.
    Float,
    /// `NumberStyles.AllowDecimalPoint`: digits and one decimal point, nothing else.
    AllowDecimalPoint,
}

/// `double.TryParse(text, style, CultureInfo.InvariantCulture, out double value)` for the numbers
/// both sides read the same way.
///
/// .NET also reads the words "Infinity", "-Infinity" and "NaN" with either style. Every caller
/// refuses a value that is not finite with the same message as text that is no number, so this
/// answers `None` for those words. A number too large for a `double` is infinity in .NET and here.
fn try_parse_double(text: &str, style: NumberStyle) -> Option<f64> {
    // .NET ignores NUL characters at the very end.
    let mut text = text.trim_end_matches('\0');
    if style == NumberStyle::Float {
        // The white space of .NET's number parser: tab to carriage return, and the space.
        text = text.trim_matches(|character: char| matches!(character, '\u{9}'..='\u{D}' | ' '));
    }

    let bytes = text.as_bytes();
    let mut position = 0;
    if style == NumberStyle::Float && matches!(bytes.first(), Some(b'+' | b'-')) {
        position += 1;
    }

    let mut digits = 0;
    while bytes.get(position).is_some_and(u8::is_ascii_digit) {
        position += 1;
        digits += 1;
    }

    if bytes.get(position) == Some(&b'.') {
        position += 1;
        while bytes.get(position).is_some_and(u8::is_ascii_digit) {
            position += 1;
            digits += 1;
        }
    }

    if digits == 0 {
        return None;
    }

    if style == NumberStyle::Float && matches!(bytes.get(position), Some(b'e' | b'E')) {
        position += 1;
        if matches!(bytes.get(position), Some(b'+' | b'-')) {
            position += 1;
        }

        // An exponent without digits is not part of the number, and what follows a number is an error.
        if !bytes.get(position).is_some_and(u8::is_ascii_digit) {
            return None;
        }

        while bytes.get(position).is_some_and(u8::is_ascii_digit) {
            position += 1;
        }
    }

    if position != bytes.len() {
        return None;
    }

    // Rust reads these forms ("1.", ".5", "+1", "1e5") and rounds correctly, like .NET.
    text.parse::<f64>().ok()
}
