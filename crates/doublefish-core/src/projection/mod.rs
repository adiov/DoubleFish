//! Port of `src/DoubleFish.Core/Projection`: the fast projection. Builds the FFmpeg filter graph
//! (crop each circle, `v360` fisheye to half-equirectangular with the combined rotation, lens
//! mask, stack the eyes, apply the LUT) and holds the rotation arithmetic the rest of the engine
//! shares.

use std::fmt;

pub(crate) mod eye_crop_plan;
pub(crate) mod filter_graph_builder;
pub(crate) mod filter_graph_purpose;
pub(crate) mod filter_graph_text;
pub(crate) mod lens_mask;
pub(crate) mod mask_pixel_format;
pub(crate) mod pixel_format_family;
pub(crate) mod rotation_matrix;
pub(crate) mod scale_filter_color_matrix;
pub(crate) mod v360_rotation;
pub(crate) mod view_direction;

/// What the functions of this module fail with.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// .NET's `ArgumentException`.
    Argument {
        /// The message without the parameter suffix.
        message: String,
        /// Name of the C# parameter.
        parameter_name: &'static str,
    },

    /// .NET's `ArgumentOutOfRangeException`.
    ArgumentOutOfRange {
        /// The message without the parameter suffix.
        message: String,
        /// Name of the C# parameter.
        parameter_name: &'static str,
    },

    /// .NET's `OverflowException` from a `checked` conversion: a pixel number that does not fit 32 bits.
    Overflow,
}

impl Error {
    pub(crate) fn argument(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::Argument { message: message.into(), parameter_name }
    }

    /// `ArgumentOutOfRangeException.ThrowIfLessThan(value, minimum)`.
    pub(crate) fn throw_if_less_than(value: i32, minimum: i32, parameter_name: &'static str) -> Result<()> {
        if value < minimum {
            return Err(Error::ArgumentOutOfRange {
                message: format!("{parameter_name} ('{value}') must be greater than or equal to '{minimum}'."),
                parameter_name,
            });
        }

        Ok(())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Argument { message, parameter_name } | Error::ArgumentOutOfRange { message, parameter_name } => {
                write!(formatter, "{message} (Parameter '{parameter_name}')")
            }
            Error::Overflow => formatter.write_str("Arithmetic operation resulted in an overflow."),
        }
    }
}

impl std::error::Error for Error {}

/// Result of the Projection functions that throw in the C#.
pub type Result<T> = std::result::Result<T, Error>;

#[cfg(test)]
mod tests;
