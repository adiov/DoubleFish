//! Port of `src/DoubleFish.Core/Imaging`: a small PNG writer for preview frames.

use std::fmt;

pub(crate) mod png_encoder;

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
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Argument { message, parameter_name } | Error::ArgumentOutOfRange { message, parameter_name } => {
                write!(formatter, "{message} (Parameter '{parameter_name}')")
            }
        }
    }
}

impl std::error::Error for Error {}
