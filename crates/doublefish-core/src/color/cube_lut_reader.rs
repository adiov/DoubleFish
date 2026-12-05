//! Port of src/DoubleFish.Core/Color/CubeLutReader.cs.
//!
//! Reads and validates .cube 3D LUT files.
//!
//! The point of validating here, instead of letting FFmpeg find out, is the error message: FFmpeg
//! reports a broken LUT as "Invalid data found when processing input" in the middle of an export,
//! or, worse, accepts a file and renders wrong colours. This reader accepts exactly the files
//! FFmpeg's lut3d filter will render correctly and explains every rejection with the file name
//! and line number.
//!
//! Rules, each one checked against FFmpeg 7.1.1 by experiment:
//!
//! - Blank lines and lines starting with '#' are ignored. TITLE may appear anywhere.
//! - LUT_3D_SIZE N is required, once, with N from 2 to 256, before the first data row.
//! - There must be exactly N*N*N data rows of three numbers. (FFmpeg stops with "Unexpected EOF"
//!   on too few rows and silently renders garbage when the size line does not match the row count.)
//! - DOMAIN_MIN must be 0 0 0, because FFmpeg ignores DOMAIN_MIN altogether.
//! - DOMAIN_MAX must be 1 or more per channel, because FFmpeg ignores smaller values; and a
//!   DOMAIN_MAX other than 1 1 1 must come after LUT_3D_SIZE, because FFmpeg ignores DOMAIN lines
//!   before it.
//! - 1D LUTs (LUT_1D_SIZE) and any other keyword are rejected: FFmpeg's lut3d fails on them or
//!   cannot apply them. The one exception is the harmless "LUT_3D_INPUT_RANGE 0 1" some tools
//!   write before the size line.
//! - A UTF-8 byte-order mark directly in front of LUT_3D_SIZE is rejected: FFmpeg then does not
//!   recognise the size line ("3D LUT is empty").

use std::path::PathBuf;

use super::cube_lut::{throw_if_null_or_white_space, CubeLut};
use super::matrix3x3::Vector3;
use super::{Error, Result};
use crate::support::{dotnet_path, dotnet_text};

/// How a UTF-8 byte-order mark looks when the file is read as Latin-1. The file is read as
/// Latin-1 on purpose: every byte becomes one character, so the reader sees the same bytes
/// FFmpeg's parser sees.
const UTF8_BYTE_ORDER_MARK_AS_LATIN1: &str = "\u{ef}\u{bb}\u{bf}";

const TOKEN_SEPARATORS: [char; 2] = [' ', '\t'];

/// Reads a .cube file from disk.
///
/// # Errors
/// [`Error::FileNotFound`] when the file does not exist; [`Error::InvalidData`] when the file is
/// not a 3D .cube LUT that FFmpeg can apply (the message says why and where).
pub(crate) fn read(path: &str) -> Result<CubeLut> {
    throw_if_null_or_white_space(path, "path")?;
    if !dotnet_path::file_exists(path) {
        return Err(Error::FileNotFound {
            message: format!("The LUT file '{path}' does not exist."),
            path: PathBuf::from(path),
        });
    }

    // Latin-1: every byte is the character with the same number.
    let bytes = std::fs::read(path)?;
    let text: String = bytes.iter().map(|byte| char::from(*byte)).collect();
    parse(&text, dotnet_path::get_file_name(path))
}

/// Parses .cube text that is already in memory.
///
/// `display_name`: name to mention in error messages, normally the file name (the C# default is "LUT").
///
/// # Errors
/// [`Error::InvalidData`] when the text is not a 3D .cube LUT that FFmpeg can apply.
pub(crate) fn parse(cube_text: &str, display_name: &str) -> Result<CubeLut> {
    let mut state = ParseState::new(display_name);

    let lines = Lines { rest: cube_text };
    for raw_line in lines {
        state.line_number += 1;
        let mut line = dotnet_text::trim(raw_line);

        if state.line_number == 1 && line.starts_with(UTF8_BYTE_ORDER_MARK_AS_LATIN1) {
            line = dotnet_text::trim(&line[UTF8_BYTE_ORDER_MARK_AS_LATIN1.len()..]);
            if line.starts_with("LUT_3D_SIZE") {
                return Err(state.error(
                    "the file starts with a UTF-8 byte-order mark directly before LUT_3D_SIZE, which FFmpeg cannot read. \
                     Save the file as plain ASCII/UTF-8 without BOM.",
                ));
            }
        }

        let Some(first_character) = line.chars().next() else {
            continue;
        };
        if first_character == '#' {
            continue;
        }

        if is_letter(first_character) {
            read_keyword_line(line, &mut state)?;
        } else {
            read_data_row(line, &mut state)?;
        }
    }

    state.finish()
}

/// `TextReader.ReadLine`: lines end with a line feed, a carriage return or the two together; the
/// text after the last line end is a line only when it is not empty.
struct Lines<'text> {
    rest: &'text str,
}

impl<'text> Iterator for Lines<'text> {
    type Item = &'text str;

    fn next(&mut self) -> Option<&'text str> {
        if self.rest.is_empty() {
            return None;
        }

        let Some(end) = self.rest.find(['\r', '\n']) else {
            return Some(std::mem::take(&mut self.rest));
        };
        let line = &self.rest[..end];
        let after = &self.rest[end..];
        self.rest = after.strip_prefix("\r\n").unwrap_or(&after[1..]);
        Some(line)
    }
}

/// `char.IsLetter` of the first UTF-16 unit of a line.
///
/// Exact for every character a file can hold (files are read as Latin-1) and for ASCII. For
/// other text handed to [`parse`]: a character outside the Basic Multilingual Plane starts with a
/// surrogate in the C#, which is no letter; inside the plane Rust's "alphabetic" also counts the
/// letter-like numbers and marks (Unicode categories Nl, Mn, Mc) that .NET does not call letters.
/// Such a line is rejected either way, only with the message of the other branch.
fn is_letter(character: char) -> bool {
    if character.is_ascii() {
        return character.is_ascii_alphabetic();
    }

    u32::from(character) <= 0xFFFF && character.is_alphabetic()
}

fn split_tokens(line: &str) -> Vec<&str> {
    line.split(TOKEN_SEPARATORS).filter(|token| !token.is_empty()).collect()
}

fn read_keyword_line(line: &str, state: &mut ParseState) -> Result<()> {
    let tokens = split_tokens(line);
    let keyword = tokens[0];

    match keyword {
        "TITLE" => {
            state.title = Some(dotnet_text::trim(&line["TITLE".len()..]).trim_matches('"').to_string());
        }
        "LUT_3D_SIZE" => state.set_size(&tokens)?,
        "DOMAIN_MIN" => {
            let domain_min = read_triple(&tokens, 1, "DOMAIN_MIN", state)?;
            if domain_min != Vector3::new(0.0, 0.0, 0.0) {
                return Err(state.error(
                    "DOMAIN_MIN must be 0 0 0. FFmpeg ignores other values, so this LUT would be applied with wrong colours.",
                ));
            }
        }
        "DOMAIN_MAX" => {
            let domain_max = read_triple(&tokens, 1, "DOMAIN_MAX", state)?;
            state.set_domain_max(domain_max)?;
        }
        "LUT_1D_SIZE" => {
            return Err(state.error(
                "this is a 1D LUT (LUT_1D_SIZE), or a 3D LUT with a 1D shaper. Only plain 3D .cube LUTs (LUT_3D_SIZE) are supported.",
            ));
        }
        "LUT_3D_INPUT_RANGE" => state.check_input_range_line(&tokens)?,
        _ => {
            return Err(state.error(&format!(
                "unknown keyword '{keyword}'. Supported lines are TITLE, LUT_3D_SIZE, DOMAIN_MIN, DOMAIN_MAX, '#' comments and rows of three numbers."
            )));
        }
    }

    Ok(())
}

fn read_data_row(line: &str, state: &mut ParseState) -> Result<()> {
    if state.size.is_none() {
        return Err(state.error("found a data row before the LUT_3D_SIZE line. The size line must come first."));
    }

    let tokens = split_tokens(line);
    if tokens.len() != 3 {
        return Err(state.error(&format!(
            "expected three numbers (R G B) but found {} value(s): '{line}'.",
            tokens.len()
        )));
    }

    let row = read_triple(&tokens, 0, "a data row", state)?;
    state.add_row(row)
}

/// Parses three numbers starting at `first_token_index`; '.' is the only decimal separator.
fn read_triple(tokens: &[&str], first_token_index: usize, what: &str, state: &ParseState) -> Result<Vector3> {
    if tokens.len() != first_token_index + 3 {
        return Err(state.error(&format!("{what} needs exactly three numbers.")));
    }

    let mut numbers = [0.0; 3];
    for (index, number) in numbers.iter_mut().enumerate() {
        let token = tokens[first_token_index + index];
        match try_parse_finite_double(token) {
            Some(parsed) => *number = parsed,
            None => {
                return Err(
                    state.error(&format!("'{token}' in {what} is not a number (use '.' as the decimal separator)."))
                );
            }
        }
    }

    Ok(Vector3::new(numbers[0], numbers[1], numbers[2]))
}

/// `double.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out value) &&
/// double.IsFinite(value)`.
///
/// What .NET accepts with `NumberStyles.Float`: optional white space (tab, line feed, vertical
/// tab, form feed, carriage return, space), an optional '+' or '-', ASCII digits with at most
/// one '.' anywhere among them (at least one digit), an optional exponent ('e' or 'E', optional
/// sign, at least one digit), optional white space, and then any number of NUL characters. The
/// words "Infinity" and "NaN", which .NET also reads, and numbers too large for a double give
/// values that are not finite, so they are `None` here.
fn try_parse_finite_double(text: &str) -> Option<f64> {
    fn is_number_white_space(character: char) -> bool {
        matches!(character, '\u{09}'..='\u{0d}' | ' ')
    }

    let text = text.trim_end_matches('\0');
    let text = text.trim_matches(is_number_white_space);
    let bytes = text.as_bytes();
    let mut position = 0;

    let negative = match bytes.first() {
        Some(b'-') => {
            position += 1;
            true
        }
        Some(b'+') => {
            position += 1;
            false
        }
        _ => false,
    };

    let mut whole_digits = String::new();
    let mut fraction_digits = String::new();
    let mut has_decimal_point = false;
    while let Some(byte) = bytes.get(position) {
        if byte.is_ascii_digit() {
            if has_decimal_point { &mut fraction_digits } else { &mut whole_digits }.push(char::from(*byte));
        } else if *byte == b'.' && !has_decimal_point {
            has_decimal_point = true;
        } else {
            break;
        }

        position += 1;
    }

    if whole_digits.is_empty() && fraction_digits.is_empty() {
        return None;
    }

    let mut exponent = String::new();
    if matches!(bytes.get(position), Some(b'e' | b'E')) {
        let mut exponent_position = position + 1;
        let exponent_sign = match bytes.get(exponent_position) {
            Some(b'-') => {
                exponent_position += 1;
                "-"
            }
            Some(b'+') => {
                exponent_position += 1;
                ""
            }
            _ => "",
        };
        let digits_start = exponent_position;
        while bytes.get(exponent_position).is_some_and(u8::is_ascii_digit) {
            exponent_position += 1;
        }

        // An 'e' without digits is not part of the number (and then fails as a trailing character).
        if exponent_position > digits_start {
            exponent = format!("{exponent_sign}{}", &text[digits_start..exponent_position]);
            position = exponent_position;
        }
    }

    if position != bytes.len() {
        return None;
    }

    // Both .NET (since Core 3.0) and Rust round the decimal text correctly to the nearest double.
    let normalized = format!(
        "{}{}.{}e{}",
        if negative { "-" } else { "" },
        if whole_digits.is_empty() { "0" } else { &whole_digits },
        if fraction_digits.is_empty() { "0" } else { &fraction_digits },
        if exponent.is_empty() { "0" } else { &exponent },
    );
    let value: f64 = normalized.parse().ok()?;
    value.is_finite().then_some(value)
}

/// `int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value)`: ASCII digits
/// only; like .NET, NUL characters at the very end are ignored.
fn try_parse_size(text: &str) -> Option<i32> {
    dotnet_text::try_parse_digits_i32(text.trim_end_matches('\0'))
}

/// Everything the parser has learned so far, plus the helpers that need the current line number.
struct ParseState<'name> {
    display_name: &'name str,
    lut: Option<CubeLut>,
    row_count: i32,
    domain_max: Vector3,
    /// 1-based number of the line being read; 0 before the first line.
    line_number: i32,
    size: Option<i32>,
    title: Option<String>,
}

impl<'name> ParseState<'name> {
    fn new(display_name: &'name str) -> ParseState<'name> {
        ParseState {
            display_name,
            lut: None,
            row_count: 0,
            domain_max: Vector3::new(1.0, 1.0, 1.0),
            line_number: 0,
            size: None,
            title: None,
        }
    }

    fn expected_row_count(&self) -> i32 {
        self.size.map_or(0, |size| size * size * size)
    }

    fn error(&self, problem: &str) -> Error {
        Error::InvalidData(format!("{}, line {}: {problem}", self.display_name, self.line_number))
    }

    fn set_size(&mut self, tokens: &[&str]) -> Result<()> {
        if self.size.is_some() {
            return Err(self.error("LUT_3D_SIZE appears more than once."));
        }

        let size = if tokens.len() == 2 { try_parse_size(tokens[1]) } else { None }
            .filter(|size| (CubeLut::MIN_SIZE..=CubeLut::MAX_SIZE).contains(size));
        let Some(size) = size else {
            return Err(self.error(&format!(
                "LUT_3D_SIZE must be followed by one whole number from {} to {}.",
                CubeLut::MIN_SIZE,
                CubeLut::MAX_SIZE
            )));
        };

        self.size = Some(size);
        self.lut = Some(CubeLut::new(size, None)?);
        Ok(())
    }

    fn set_domain_max(&mut self, domain_max: Vector3) -> Result<()> {
        if domain_max.x < 1.0 || domain_max.y < 1.0 || domain_max.z < 1.0 {
            return Err(self.error(
                "DOMAIN_MAX must be 1 or more for every channel. FFmpeg ignores smaller values, so this LUT would be applied with wrong colours.",
            ));
        }

        let is_default = domain_max == Vector3::new(1.0, 1.0, 1.0);
        if !is_default && self.size.is_none() {
            return Err(self.error(
                "a DOMAIN_MAX other than 1 1 1 must come after the LUT_3D_SIZE line. FFmpeg ignores DOMAIN lines placed before it.",
            ));
        }

        self.domain_max = domain_max;
        Ok(())
    }

    fn check_input_range_line(&self, tokens: &[&str]) -> Result<()> {
        // A value that is not finite is neither 0 nor 1, so the finite parse decides the same.
        let is_default_range = tokens.len() == 3
            && try_parse_finite_double(tokens[1]) == Some(0.0)
            && try_parse_finite_double(tokens[2]) == Some(1.0);
        if !is_default_range {
            return Err(self.error("LUT_3D_INPUT_RANGE other than '0 1' is not supported by FFmpeg."));
        }

        if self.size.is_some() {
            return Err(self.error(
                "FFmpeg cannot read a LUT_3D_INPUT_RANGE line placed after LUT_3D_SIZE. Remove the line (0 to 1 is the default anyway).",
            ));
        }

        Ok(())
    }

    fn add_row(&mut self, row: Vector3) -> Result<()> {
        let expected_row_count = self.expected_row_count();
        let (Some(size), Some(lut)) = (self.size, self.lut.as_mut()) else {
            // The caller has checked that the size line was read.
            unreachable!("a data row is only added after the size line");
        };
        if self.row_count >= expected_row_count {
            return Err(Error::InvalidData(format!(
                "{}, line {}: there are more data rows than LUT_3D_SIZE {size} allows ({expected_row_count} = {size} x {size} x {size}).",
                self.display_name, self.line_number
            )));
        }

        lut.set_entry_at(self.row_count, row);
        self.row_count += 1;
        Ok(())
    }

    fn finish(self) -> Result<CubeLut> {
        let expected_row_count = self.expected_row_count();
        let (Some(size), Some(mut lut)) = (self.size, self.lut) else {
            return Err(Error::InvalidData(format!(
                "{}: no LUT_3D_SIZE line found. This does not look like a 3D .cube LUT file.",
                self.display_name
            )));
        };

        if self.row_count != expected_row_count {
            return Err(Error::InvalidData(format!(
                "{}: the file ends after {} data rows, but LUT_3D_SIZE {size} needs {expected_row_count} \
                 ({size} x {size} x {size}). The file is incomplete or its size line is wrong.",
                self.display_name, self.row_count
            )));
        }

        lut.set_title(self.title.as_deref());
        lut.set_domain_max(self.domain_max);
        Ok(lut)
    }
}
