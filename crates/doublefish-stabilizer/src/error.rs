//! The error type of the crate: one variant per exception class the C# module throws
//! (modules/DoubleFish.Stabilizer/src/DoubleFish.Stabilizer).

use std::fmt;

/// An error returned by a frame provider; passed on unchanged in [`StabilizerError::Provider`].
pub type ProviderError = Box<dyn std::error::Error + Send + Sync + 'static>;

/// Every failure of this crate.
#[derive(Debug)]
pub enum StabilizerError {
    /// C# `ArgumentException` (exactly that class).
    Argument(String),
    /// C# `ArgumentOutOfRangeException`.
    ArgumentOutOfRange(String),
    /// C# `OverflowException` of a `checked` expression.
    Overflow(String),
    /// C# `InvalidDataException`.
    InvalidData(String),
    /// C# `ClipTooShortException`: the clip fails the length rule of note 05 section 3.
    ClipTooShort(String),
    /// C# `OperationCanceledException` raised by the cancellation token of the analysis.
    Canceled,
    /// C# `IOException` of a file operation.
    Io(std::io::Error),
    /// An error returned by the frame provider, unchanged.
    Provider(ProviderError),
}

impl StabilizerError {
    /// True for the variants that are `ArgumentException` or a subclass of it in the C#.
    pub fn is_argument(&self) -> bool {
        matches!(
            self,
            StabilizerError::Argument(_) | StabilizerError::ArgumentOutOfRange(_)
        )
    }

    /// The message text (what `Exception.Message` holds in the C#).
    pub fn message(&self) -> String {
        match self {
            StabilizerError::Argument(m)
            | StabilizerError::ArgumentOutOfRange(m)
            | StabilizerError::Overflow(m)
            | StabilizerError::InvalidData(m)
            | StabilizerError::ClipTooShort(m) => m.clone(),
            StabilizerError::Canceled => "The operation was canceled.".to_string(),
            StabilizerError::Io(e) => e.to_string(),
            StabilizerError::Provider(e) => e.to_string(),
        }
    }
}

impl fmt::Display for StabilizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for StabilizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            StabilizerError::Io(e) => Some(e),
            StabilizerError::Provider(e) => Some(e.as_ref()),
            _ => None,
        }
    }
}

impl From<std::io::Error> for StabilizerError {
    fn from(e: std::io::Error) -> Self {
        StabilizerError::Io(e)
    }
}

pub(crate) fn argument<T>(message: impl Into<String>) -> Result<T, StabilizerError> {
    Err(StabilizerError::Argument(message.into()))
}

pub(crate) fn out_of_range<T>(message: impl Into<String>) -> Result<T, StabilizerError> {
    Err(StabilizerError::ArgumentOutOfRange(message.into()))
}

pub(crate) fn invalid_data<T>(message: impl Into<String>) -> Result<T, StabilizerError> {
    Err(StabilizerError::InvalidData(message.into()))
}
