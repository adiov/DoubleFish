//! Port of src/DoubleFish.Core/Color/CubeLutWriter.cs.
//!
//! Writes a [`CubeLut`] as .cube text (the plain-text 3D LUT format introduced by Adobe/IRIDAS
//! and read by FFmpeg's lut3d filter).
//!
//! Layout produced: an optional TITLE line, LUT_3D_SIZE, DOMAIN_MIN and DOMAIN_MAX, then one
//! "R G B" row per grid point with red changing fastest. The DOMAIN lines come AFTER the size
//! line on purpose: FFmpeg 7.1.1 ignores DOMAIN lines that appear before LUT_3D_SIZE (found by
//! experiment). Numbers always use '.' as the decimal separator and lines end with a single line
//! feed, so the same table always gives the same bytes.

use std::fmt::Write as _;

use super::cube_lut::{throw_if_null_or_white_space, CubeLut};
use super::matrix3x3::Vector3;
use super::Result;
use crate::support::dotnet_text;

// Digits after the decimal point: the C# format is "F6". Six gives steps of 0.000001, far finer
// than one 16-bit code (0.000015), without bloating the file.

/// Renders the table as .cube text.
pub(crate) fn to_text(lut: &CubeLut) -> String {
    // About 27 characters per row.
    let mut text = String::with_capacity(lut.entry_count() as usize * 28 + 256);

    if let Some(title) = lut.title().filter(|title| !dotnet_text::is_null_or_white_space(Some(title))) {
        // The title sits between double quotes, so it cannot contain one itself.
        let safe_title = title.replace('"', "'").replace(['\r', '\n'], " ");
        text.push_str("TITLE \"");
        text.push_str(&safe_title);
        text.push_str("\"\n");
    }

    text.push_str("LUT_3D_SIZE ");
    text.push_str(&lut.size().to_string());
    text.push('\n');
    text.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
    text.push_str("DOMAIN_MAX ");
    append_triple(&mut text, lut.domain_max());

    for row in 0..lut.entry_count() {
        append_triple(&mut text, lut.get_entry_at(row));
    }

    text
}

/// Writes the table to a file as ASCII text, replacing any existing file.
///
/// # Errors
/// [`super::Error::Argument`] for an empty path, [`super::Error::Io`] when the file cannot be written.
pub(crate) fn write(path: &str, lut: &CubeLut) -> Result<()> {
    throw_if_null_or_white_space(path, "path")?;
    std::fs::write(path, to_ascii_bytes(&to_text(lut)))?;
    Ok(())
}

/// `Encoding.ASCII.GetBytes(text)`: every UTF-16 unit outside ASCII becomes one '?', so a
/// character outside the Basic Multilingual Plane becomes two (measured with .NET 10).
pub(crate) fn to_ascii_bytes(text: &str) -> Vec<u8> {
    if text.is_ascii() {
        return text.as_bytes().to_vec();
    }

    let mut bytes = Vec::with_capacity(text.len());
    for character in text.chars() {
        if character.is_ascii() {
            bytes.push(character as u8);
        } else {
            bytes.extend(std::iter::repeat_n(b'?', character.len_utf16()));
        }
    }

    bytes
}

fn append_triple(text: &mut String, triple: Vector3) {
    append_number(text, triple.x);
    text.push(' ');
    append_number(text, triple.y);
    text.push(' ');
    append_number(text, triple.z);
    text.push('\n');
}

/// `value.ToString("F6", CultureInfo.InvariantCulture)`.
fn append_number(text: &mut String, value: f64) {
    if value.is_nan() {
        text.push_str("NaN");
    } else if value.is_infinite() {
        text.push_str(if value > 0.0 { "Infinity" } else { "-Infinity" });
    } else {
        // Writing to a String cannot fail.
        let _ = write!(text, "{value:.6}");
    }
}
