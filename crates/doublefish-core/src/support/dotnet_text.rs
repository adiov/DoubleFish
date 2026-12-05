//! Number and text conventions of .NET (invariant culture) that the engine's output depends on:
//! how a `double` is written, what counts as white space, how an integer is read.
//!
//! The expected values in the tests of this file were produced by .NET 10.

/// `double.ToString(CultureInfo.InvariantCulture)` and `ToString("R", ...)`: the shortest text
/// that reads back as the same number. Plain digits while the number has at most 17 digits before
/// the decimal point and at most four zeros after it; otherwise `d.dddE+XX`.
pub fn format_double(value: f64) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }

    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }

    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0");
    }

    // Rust's `{:e}` gives the same shortest digits; only the layout differs.
    let scientific = format!("{:e}", value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` always writes an exponent");
    let digits: String = mantissa.chars().filter(|character| *character != '.').collect();
    let exponent: i32 = exponent.parse().expect("`{:e}` writes a decimal exponent");

    // .NET's "scale": the position of the decimal point relative to the first digit.
    let scale = exponent + 1;
    const MAX_ROUND_TRIP_DIGITS: i32 = 17;
    if !(-3..=MAX_ROUND_TRIP_DIGITS).contains(&scale) {
        let mut text = format!("{sign}{}", &digits[..1]);
        if digits.len() > 1 {
            text.push('.');
            text.push_str(&digits[1..]);
        }

        let exponent_sign = if exponent < 0 { '-' } else { '+' };
        text.push_str(&format!("E{exponent_sign}{:02}", exponent.abs()));
        return text;
    }

    format!("{sign}{}", layout_digits(&digits, scale))
}

/// `value.ToString("0.###", CultureInfo.InvariantCulture)` with `max_decimals` hash signs (zero
/// for the format `"0"`): at least one digit before the point, at most `max_decimals` after it,
/// no trailing zeros, never an exponent.
///
/// .NET rounds twice, and so does this: first to 15 significant digits (ties to even), then that
/// decimal number to the wanted decimals with halves away from zero. A negative number that
/// rounds to zero keeps its sign ("-0").
pub fn format_double_custom(value: f64, max_decimals: usize) -> String {
    if value.is_nan() {
        return "NaN".to_string();
    }

    if value.is_infinite() {
        return if value > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }

    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value == 0.0 {
        return format!("{sign}0");
    }

    // 15 significant digits: one before the point and 14 after it.
    const CUSTOM_FORMAT_PRECISION: usize = 15;
    let scientific = format!("{:.*e}", CUSTOM_FORMAT_PRECISION - 1, value.abs());
    let (mantissa, exponent) = scientific.split_once('e').expect("`{:e}` always writes an exponent");
    let mut digits: Vec<u8> = mantissa.bytes().filter(|byte| *byte != b'.').collect();
    let mut scale = exponent.parse::<i64>().expect("`{:e}` writes a decimal exponent") + 1;

    // Number of leading digits that survive: those before the point plus the wanted decimals.
    let keep = scale + max_decimals as i64;
    if keep < 0 {
        digits.clear();
    } else if (keep as usize) < digits.len() {
        let keep = keep as usize;
        let round_up = digits[keep] >= b'5';
        digits.truncate(keep);
        if round_up {
            let mut index = digits.len();
            while index > 0 && digits[index - 1] == b'9' {
                index -= 1;
            }

            digits.truncate(index);
            if index > 0 {
                digits[index - 1] += 1;
            } else {
                digits.push(b'1');
                scale += 1;
            }
        }
    }

    while digits.last() == Some(&b'0') {
        digits.pop();
    }

    if digits.is_empty() {
        return format!("{sign}0");
    }

    let digits = String::from_utf8(digits).expect("only ASCII digits");
    format!("{sign}{}", layout_digits(&digits, scale as i32))
}

/// Writes the decimal number `0.digits x 10^scale` without an exponent.
fn layout_digits(digits: &str, scale: i32) -> String {
    let mut text = String::new();
    if scale > 0 {
        let whole = scale as usize;
        if digits.len() >= whole {
            text.push_str(&digits[..whole]);
            if digits.len() > whole {
                text.push('.');
                text.push_str(&digits[whole..]);
            }
        } else {
            text.push_str(digits);
            text.extend(std::iter::repeat_n('0', whole - digits.len()));
        }
    } else {
        text.push_str("0.");
        text.extend(std::iter::repeat_n('0', (-scale) as usize));
        text.push_str(digits);
    }

    text
}

/// `char.IsWhiteSpace`. Differs from Rust's `char::is_whitespace` in the four separator control
/// characters U+001C to U+001F, which .NET counts as white space.
pub fn is_white_space(character: char) -> bool {
    character.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&character)
}

/// `string.Trim()`.
pub fn trim(text: &str) -> &str {
    text.trim_matches(is_white_space)
}

/// `string.IsNullOrWhiteSpace`.
pub fn is_null_or_white_space(text: Option<&str>) -> bool {
    text.is_none_or(|text| text.chars().all(is_white_space))
}

/// `string.IsNullOrEmpty`.
pub fn is_null_or_empty(text: Option<&str>) -> bool {
    text.is_none_or(str::is_empty)
}

/// `long.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out value)`:
/// optional white space (tab, line feed, vertical tab, form feed, carriage return, space) on both
/// sides, an optional `+` or `-`, then ASCII digits. Like .NET, NUL characters at the very end
/// are ignored.
pub fn try_parse_i64(text: &str) -> Option<i64> {
    fn is_number_white_space(character: char) -> bool {
        matches!(character, '\u{09}'..='\u{0d}' | ' ')
    }

    let text = text.trim_end_matches('\0');
    let text = text.trim_matches(is_number_white_space);
    let (negative, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text[1..]),
        Some(b'+') => (false, &text[1..]),
        _ => (false, text),
    };
    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    // Accumulate on the negative side so that long.MinValue parses.
    let mut value: i64 = 0;
    for byte in digits.bytes() {
        value = value.checked_mul(10)?.checked_sub(i64::from(byte - b'0'))?;
    }

    if negative { Some(value) } else { value.checked_neg() }
}

/// `int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out value)`: ASCII digits
/// only, no sign, no spaces.
pub fn try_parse_digits_i32(text: &str) -> Option<i32> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    let mut value: i32 = 0;
    for byte in text.bytes() {
        value = value.checked_mul(10)?.checked_add(i32::from(byte - b'0'))?;
    }

    Some(value)
}

/// `string.Equals(a, b, StringComparison.OrdinalIgnoreCase)`.
pub fn equals_ordinal_ignore_case(first: &str, second: &str) -> bool {
    first.chars().flat_map(char::to_uppercase).eq(second.chars().flat_map(char::to_uppercase))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_double_matches_dotnet_round_trip_text() {
        for (value, expected) in [
            (1e15, "1000000000000000"),
            (1e14, "100000000000000"),
            (123456789012345.6, "123456789012345.6"),
            (1e-5, "1E-05"),
            (1e-4, "0.0001"),
            (0.00012345, "0.00012345"),
            (1.5e-7, "1.5E-07"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "Infinity"),
            (f64::NEG_INFINITY, "-Infinity"),
            (-0.0, "-0"),
            (0.0, "0"),
            (0.002968, "0.002968"),
            (-6.548597, "-6.548597"),
            (1e16, "10000000000000000"),
            (1.2345678901234568e17, "1.2345678901234568E+17"),
            (5e-324, "5E-324"),
            (1.7976931348623157e308, "1.7976931348623157E+308"),
            (100000.0, "100000"),
            (-7.5, "-7.5"),
            (190.0, "190"),
        ] {
            assert_eq!(expected, format_double(value));
        }
    }

    // 0.12345649999999999 is written out on purpose: it is the same double as 0.1234565.
    #[allow(clippy::excessive_precision)]
    #[test]
    fn format_double_custom_matches_dotnet_custom_formats() {
        // (value, "0.######", "0.##", "0.###", "0")
        for (value, six, two, three, none) in [
            (-0.0000001, "-0", "-0", "-0", "-0"),
            (-0.0, "-0", "-0", "-0", "-0"),
            (0.0, "0", "0", "0", "0"),
            (1e-15, "0", "0", "0", "0"),
            (0.1234567891, "0.123457", "0.12", "0.123", "0"),
            (0.1234565, "0.123457", "0.12", "0.123", "0"),
            (0.12345649999999999, "0.123457", "0.12", "0.123", "0"),
            (2.5, "2.5", "2.5", "2.5", "3"),
            (0.125, "0.125", "0.13", "0.125", "0"),
            (0.0000005, "0.000001", "0", "0", "0"),
            (0.00000049, "0", "0", "0", "0"),
            (-7.5, "-7.5", "-7.5", "-7.5", "-8"),
            (190.0, "190", "190", "190", "190"),
            (1e20, "100000000000000000000", "100000000000000000000", "100000000000000000000", "100000000000000000000"),
            (123456789012345678.0, "123456789012346000", "123456789012346000", "123456789012346000", "123456789012346000"),
            (189.812623, "189.812623", "189.81", "189.813", "190"),
            (999999.9999995, "1000000", "1000000", "1000000", "1000000"),
            (0.5, "0.5", "0.5", "0.5", "1"),
        ] {
            assert_eq!(six, format_double_custom(value, 6), "{value} with 0.######");
            assert_eq!(two, format_double_custom(value, 2), "{value} with 0.##");
            assert_eq!(three, format_double_custom(value, 3), "{value} with 0.###");
            assert_eq!(none, format_double_custom(value, 0), "{value} with 0");
        }
    }

    #[test]
    fn integers_parse_like_dotnet() {
        assert_eq!(Some(25), try_parse_i64(" 25 "));
        assert_eq!(Some(25), try_parse_i64("+25"));
        assert_eq!(Some(0), try_parse_i64("-0"));
        assert_eq!(Some(25), try_parse_i64("\t25\n"));
        assert_eq!(Some(25), try_parse_i64("25\0"));
        assert_eq!(Some(i64::MIN), try_parse_i64("-9223372036854775808"));
        assert_eq!(None, try_parse_i64("9223372036854775808"));
        assert_eq!(None, try_parse_i64(""));
        assert_eq!(None, try_parse_i64("1_0"));
        assert_eq!(None, try_parse_i64("\u{663}"));
        assert_eq!(Some(1), try_parse_digits_i32("01"));
        assert_eq!(None, try_parse_digits_i32("\u{663}\u{663}"));
        assert_eq!(None, try_parse_digits_i32("-1"));
    }

    #[test]
    fn white_space_is_what_dotnet_calls_white_space() {
        assert_eq!("x", trim("\u{a0} x\u{2003}\n"));
        assert!(is_null_or_white_space(Some("\u{a0}\u{2003}\u{1f}")));
        assert!(is_null_or_white_space(None));
        assert!(!is_null_or_white_space(Some(" a ")));
    }
}
