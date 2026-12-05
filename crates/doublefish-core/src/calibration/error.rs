//! The error type of the `calibration` module: the exceptions the C# Calibration folder throws.

use std::fmt;

/// What the Calibration functions fail with.
#[derive(Debug)]
pub enum Error {
    /// .NET's `OperationCanceledException`: the caller's token was cancelled.
    Cancelled,

    /// .NET's `IOException` and its relatives (a file that cannot be opened or read).
    Io(std::io::Error),

    /// An error of the Api contract (`ArgumentException`, `InvalidSettingsException`, ...).
    Api(crate::api::Error),

    /// .NET's `InvalidDataException` / `InvalidOperationException` / `FormatException`: the data
    /// is not what the reader expects. The message is the C# message.
    InvalidData {
        /// What is wrong, in words fit to show to the user.
        message: String,
    },
}

impl Error {
    pub(crate) fn invalid_data(message: impl Into<String>) -> Error {
        Error::InvalidData { message: message.into() }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Cancelled => formatter.write_str("The operation was canceled."),
            Error::Io(error) => error.fmt(formatter),
            Error::Api(error) => error.fmt(formatter),
            Error::InvalidData { message } => formatter.write_str(message),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            Error::Api(error) => Some(error),
            Error::Cancelled | Error::InvalidData { .. } => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        Error::Io(error)
    }
}

impl From<crate::api::Error> for Error {
    fn from(error: crate::api::Error) -> Error {
        Error::Api(error)
    }
}