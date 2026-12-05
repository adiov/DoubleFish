//! Port of src/DoubleFish.Core/Api/Rational.cs.

use std::fmt;

use crate::support::dotnet_text;

/// An exact fraction, used for frame rates. Video frame rates such as 30000/1001 (29.97 fps)
/// cannot be stored exactly as a floating point number, and passing the exact fraction back to
/// FFmpeg avoids audio/video drift on long clips.
///
/// The default is 0/0, "unknown".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Rational {
    /// Top of the fraction, for example 30000.
    pub numerator: i64,

    /// Bottom of the fraction, for example 1001. Zero means "unknown".
    pub denominator: i64,
}

impl Rational {
    /// Creates the fraction `numerator / denominator`.
    pub const fn new(numerator: i64, denominator: i64) -> Rational {
        Rational { numerator, denominator }
    }

    /// True when numerator and denominator are both positive, so the value is a usable rate.
    pub fn is_valid(&self) -> bool {
        self.numerator > 0 && self.denominator > 0
    }

    /// The fraction as a floating point number, or 0 when `denominator` is zero.
    pub fn to_double(&self) -> f64 {
        if self.denominator == 0 { 0.0 } else { self.numerator as f64 / self.denominator as f64 }
    }

    /// Parses the "numerator/denominator" form that ffprobe prints (for example "30000/1001"),
    /// or a plain integer ("25"). `None` when `text` has neither form.
    pub fn try_parse(text: &str) -> Option<Rational> {
        if dotnet_text::is_null_or_white_space(Some(text)) {
            return None;
        }

        let parts: Vec<&str> = dotnet_text::trim(text).split('/').collect();
        if parts.len() > 2 {
            return None;
        }

        let numerator = dotnet_text::try_parse_i64(parts[0])?;
        let denominator = if parts.len() == 2 { dotnet_text::try_parse_i64(parts[1])? } else { 1 };
        Some(Rational::new(numerator, denominator))
    }
}

/// "numerator/denominator", the form FFmpeg accepts for options such as `-r`.
impl fmt::Display for Rational {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/{}", self.numerator, self.denominator)
    }
}
