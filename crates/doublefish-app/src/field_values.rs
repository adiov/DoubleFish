//! Port of `src/DoubleFish.App/FieldValues.cs`: the text of number fields.
//!
//! The C# formats and parses with the current culture and falls back to the invariant one. This
//! app always writes the invariant form (a decimal point) and also reads a decimal comma, so a
//! value typed on a machine with either convention is understood.

/// .NET's `value.ToString("0.###")`: at most three decimals, no trailing zeros.
pub fn format(value: f64) -> String {
    format_decimals(value, 3)
}

/// At most `decimals` decimals without trailing zeros (`0.###`, `0.######`, `0.##`).
pub fn format_decimals(value: f64, decimals: usize) -> String {
    let mut text = format!("{value:.decimals$}");
    if text.contains('.') {
        while text.ends_with('0') {
            text.pop();
        }
        if text.ends_with('.') {
            text.pop();
        }
    }
    if text == "-0" {
        text = "0".to_owned();
    }
    text
}

/// A whole number with thousands separators (`N0` of the invariant culture).
pub fn format_count(value: i64) -> String {
    let digits = value.unsigned_abs().to_string();
    let mut text = String::new();
    for (index, digit) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            text.push(',');
        }
        text.push(digit);
    }
    if value < 0 {
        text.insert(0, '-');
    }
    text
}

/// The number in a field; the text shown for `original` reads back as exactly `original`.
pub fn number_or_original(text: &str, name: &str, original: f64) -> Result<f64, String> {
    if text == format(original) {
        Ok(original)
    } else {
        number(text, name)
    }
}

pub fn number(text: &str, name: &str) -> Result<f64, String> {
    try_number(text).ok_or_else(|| format!("Enter a number for {name}."))
}

pub fn try_number(text: &str) -> Option<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed = trimmed.parse::<f64>().ok().or_else(|| {
        // A decimal comma, when it is the only separator.
        (trimmed.matches(',').count() == 1 && !trimmed.contains('.'))
            .then(|| trimmed.replace(',', ".").parse::<f64>().ok())
            .flatten()
    })?;
    parsed.is_finite().then_some(parsed)
}

pub fn try_integer(text: &str) -> Option<i32> {
    text.trim().parse::<i32>().ok()
}

pub fn even_size(text: &str) -> Result<i32, String> {
    match try_integer(text) {
        Some(value) if value >= 2 && value % 2 == 0 => Ok(value),
        _ => Err("Enter a positive even number for the width per eye in pixels.".to_owned()),
    }
}

/// `ExportPanel.ReadInteger`.
pub fn integer_in_range(text: &str, label: &str, minimum: i32, maximum: i32) -> Result<i32, String> {
    match try_integer(text) {
        Some(value) if value >= minimum && value <= maximum => Ok(value),
        _ if maximum == i32::MAX => Err(format!("Enter a whole number of at least {minimum} for {label}.")),
        _ => Err(format!("Enter a whole number from {minimum} to {maximum} for {label}.")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_drops_trailing_zeros() {
        assert_eq!(format(1.0), "1");
        assert_eq!(format(1.5), "1.5");
        assert_eq!(format(-0.0004), "0");
        assert_eq!(format(1234.5678), "1234.568");
        assert_eq!(format_decimals(29.97002997, 2), "29.97");
        assert_eq!(format_decimals(1.25, 6), "1.25");
    }

    #[test]
    fn count_has_thousands_separators() {
        assert_eq!(format_count(0), "0");
        assert_eq!(format_count(999), "999");
        assert_eq!(format_count(1000), "1,000");
        assert_eq!(format_count(1234567), "1,234,567");
        assert_eq!(format_count(-12345), "-12,345");
    }

    #[test]
    fn numbers_parse_with_point_or_comma() {
        assert_eq!(try_number("1.5"), Some(1.5));
        assert_eq!(try_number(" 2,25 "), Some(2.25));
        assert_eq!(try_number("1e3"), Some(1000.0));
        assert_eq!(try_number(""), None);
        assert_eq!(try_number("abc"), None);
        assert_eq!(try_number("inf"), None);
        assert_eq!(try_number("NaN"), None);
    }

    #[test]
    fn unchanged_field_text_reads_back_the_original() {
        let original = 1919.123456;
        assert_eq!(number_or_original(&format(original), "x", original), Ok(original));
        assert_eq!(number_or_original("1919.2", "x", original), Ok(1919.2));
        assert_eq!(number_or_original("?", "left centre", original), Err("Enter a number for left centre.".to_owned()));
    }

    #[test]
    fn even_size_and_ranges() {
        assert_eq!(even_size("4096"), Ok(4096));
        assert!(even_size("4095").is_err());
        assert!(even_size("0").is_err());
        assert_eq!(integer_in_range("18", "quality", 0, 51), Ok(18));
        assert_eq!(
            integer_in_range("52", "quality", 0, 51),
            Err("Enter a whole number from 0 to 51 for quality.".to_owned())
        );
        assert_eq!(
            integer_in_range("0", "video bitrate", 1, i32::MAX),
            Err("Enter a whole number of at least 1 for video bitrate.".to_owned())
        );
    }
}
