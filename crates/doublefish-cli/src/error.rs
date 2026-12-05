//! The failures `Program.Main` of src/DoubleFish.Cli/Program.cs tells apart, as one error enum.
//!
//! The C# catches by exception type: `UsageException`, `OperationCanceledException`,
//! `InvalidSettingsException`, `FFmpegFailedException`, the "expected failures"
//! (`IsExpectedFailure`), and it lets everything else crash. The engine modules each have their own
//! error enum with one case per .NET exception type; the `From` implementations below sort those
//! cases the way the C# `catch` clauses do.

use std::fmt;

use doublefish_core::api::SettingsProblem;

/// What a command fails with.
#[derive(Debug)]
pub enum CliError {
    /// `UsageException`: the command line could not be understood. The message is shown to the
    /// user and the process ends with [`crate::exit_codes::USAGE_ERROR`].
    Usage(String),

    /// `OperationCanceledException`: the user pressed Ctrl+C.
    Cancelled,

    /// `InvalidSettingsException`: everything validation reported, warnings included.
    InvalidSettings(Vec<SettingsProblem>),

    /// `FFmpegFailedException`: the summary and the last lines FFmpeg wrote to its error stream.
    FFmpegFailed {
        /// A one-sentence summary.
        message: String,
        /// The last lines of FFmpeg's error stream.
        error_output: String,
    },

    /// A failure the engine reports with a message meant for the user (`IsExpectedFailure`):
    /// missing or unreadable files, FFmpeg not installed, a broken LUT, a file layout the metadata
    /// writer cannot handle.
    Failed(String),

    /// Anything else. In the C# this "is a bug and is left to crash with a stack trace".
    Unhandled {
        /// The .NET exception type the engine's error case stands for.
        exception: &'static str,
        /// The exception message.
        message: String,
    },
}

/// Result of the functions of this crate.
pub type Result<T> = std::result::Result<T, CliError>;

impl CliError {
    /// `new UsageException(message)`.
    pub fn usage(message: impl Into<String>) -> CliError {
        CliError::Usage(message.into())
    }

    /// The message of a [`CliError::Usage`], for tests that look at it.
    pub fn usage_message(&self) -> Option<&str> {
        match self {
            CliError::Usage(message) => Some(message),
            _ => None,
        }
    }

    /// True for `UsageException`.
    pub fn is_usage(&self) -> bool {
        matches!(self, CliError::Usage(_))
    }

    /// A part of the command line that this build cannot run: the engine piece it needs is not
    /// reachable from the command-line crate yet. An expected failure (exit code 1), never a
    /// silent wrong result.
    pub fn unimplemented_in_port(what: &str) -> CliError {
        CliError::Failed(format!("{what} is not available in this build of the Rust port (unimplemented_in_port)."))
    }

    /// A file-system failure on a path the command line knows, with the message .NET gives it
    /// (`IOException` and `UnauthorizedAccessException` are expected failures). Rust's own text for
    /// the same failure is the system's ("The system cannot find the path specified. (os error 3)").
    pub fn io_failure(error: &std::io::Error, path: &str) -> CliError {
        use std::io::ErrorKind;

        // Windows tells a missing folder (3) from a missing file (2); elsewhere .NET looks whether
        // the folder exists.
        let folder_is_missing = if cfg!(windows) {
            error.raw_os_error() == Some(3)
        } else {
            std::path::Path::new(path).parent().is_some_and(|folder| !folder.as_os_str().is_empty() && !folder.exists())
        };
        let message = match error.kind() {
            ErrorKind::NotFound if folder_is_missing => format!("Could not find a part of the path '{path}'."),
            ErrorKind::NotFound => format!("Could not find file '{path}'."),
            ErrorKind::PermissionDenied => format!("Access to the path '{path}' is denied."),
            _ if cfg!(windows) && error.raw_os_error() == Some(32) => {
                format!("The process cannot access the file '{path}' because it is being used by another process.")
            }
            _ => {
                // The system's message without Rust's " (os error N)", then the path, as in .NET.
                let text = error.to_string();
                let system_message = text.rfind(" (os error ").map_or(text.as_str(), |end| &text[..end]);
                format!("{system_message} : '{path}'")
            }
        };
        CliError::Failed(message)
    }

    fn unhandled(exception: &'static str, message: impl fmt::Display) -> CliError {
        CliError::Unhandled { exception, message: message.to_string() }
    }
}

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CliError::Usage(message) | CliError::Failed(message) | CliError::FFmpegFailed { message, .. } => {
                formatter.write_str(message)
            }
            CliError::Cancelled => formatter.write_str("The operation was canceled."),
            CliError::InvalidSettings(problems) => {
                let errors: Vec<&str> =
                    problems.iter().filter(|problem| problem.is_error()).map(|problem| problem.message.as_str()).collect();
                formatter.write_str(&errors.join(" "))
            }
            CliError::Unhandled { exception, message } => write!(formatter, "{exception}: {message}"),
        }
    }
}

impl std::error::Error for CliError {}

/// The exceptions of the Api contract.
impl From<doublefish_core::api::Error> for CliError {
    fn from(error: doublefish_core::api::Error) -> CliError {
        use doublefish_core::api::Error as Api;
        match error {
            Api::FFmpegFailed { message, error_output, .. } => CliError::FFmpegFailed { message, error_output },
            Api::InvalidSettings { problems } => CliError::InvalidSettings(problems),
            // FFmpegNotFoundException; ExportNotFinalizedException is an IOException;
            // CircleNotFoundException is named by IsExpectedFailure.
            error @ (Api::FFmpegNotFound { .. } | Api::ExportNotFinalized { .. } | Api::CircleNotFound { .. }) => {
                CliError::Failed(error.to_string())
            }
            error @ Api::Argument { .. } => CliError::unhandled("System.ArgumentException", error),
            error @ Api::ArgumentOutOfRange { .. } => CliError::unhandled("System.ArgumentOutOfRangeException", error),
        }
    }
}

impl From<doublefish_core::ffmpeg::Error> for CliError {
    fn from(error: doublefish_core::ffmpeg::Error) -> CliError {
        use doublefish_core::ffmpeg::Error as FFmpeg;
        match error {
            FFmpeg::Api(error) => CliError::from(error),
            FFmpeg::Cancelled => CliError::Cancelled,
            // InvalidDataException, IOException (FileNotFoundException and EndOfStreamException
            // derive from it) and NotSupportedException are expected failures.
            FFmpeg::InvalidData(message)
            | FFmpeg::FileNotFound { message, .. }
            | FFmpeg::EndOfStream(message)
            | FFmpeg::NotSupported(message) => CliError::Failed(message),
            FFmpeg::Io(error) => CliError::Failed(error.to_string()),
            FFmpeg::InvalidOperation(message) => CliError::unhandled("System.InvalidOperationException", message),
            error @ FFmpeg::Overflow => CliError::unhandled("System.OverflowException", error),
        }
    }
}

impl From<doublefish_core::calibration::Error> for CliError {
    fn from(error: doublefish_core::calibration::Error) -> CliError {
        use doublefish_core::calibration::Error as Calibration;
        match error {
            Calibration::Cancelled => CliError::Cancelled,
            Calibration::Io(error) => CliError::Failed(error.to_string()),
            Calibration::Api(error) => CliError::from(error),
            Calibration::InvalidData { message } => CliError::Failed(message),
        }
    }
}

impl From<doublefish_core::corrections::Error> for CliError {
    fn from(error: doublefish_core::corrections::Error) -> CliError {
        use doublefish_core::corrections::Error as Corrections;
        match error {
            Corrections::Cancelled => CliError::Cancelled,
            Corrections::Api(error) => CliError::from(error),
            Corrections::InvalidData(message) => CliError::Failed(message),
            Corrections::Io(error) => CliError::Failed(error.to_string()),
            // The decoder reports a file it cannot read: InvalidDataException in the C#.
            Corrections::Crx(error) => CliError::Failed(error.to_string()),
            error @ Corrections::Argument { .. } => CliError::unhandled("System.ArgumentException", error),
            error @ Corrections::ArgumentOutOfRange { .. } => {
                CliError::unhandled("System.ArgumentOutOfRangeException", error)
            }
            Corrections::InvalidOperation(message) => CliError::unhandled("System.InvalidOperationException", message),
            error @ Corrections::Overflow => CliError::unhandled("System.OverflowException", error),
            Corrections::Stabilizer(error) => CliError::unhandled("System.Exception", error),
        }
    }
}

impl From<doublefish_core::color::Error> for CliError {
    fn from(error: doublefish_core::color::Error) -> CliError {
        use doublefish_core::color::Error as Color;
        match error {
            Color::Cancelled => CliError::Cancelled,
            Color::InvalidData(message) | Color::FileNotFound { message, .. } | Color::NotSupported(message) => {
                CliError::Failed(message)
            }
            Color::Io(error) => CliError::Failed(error.to_string()),
            Color::Argument(message) => CliError::unhandled("System.ArgumentException", message),
            Color::ArgumentOutOfRange(message) => CliError::unhandled("System.ArgumentOutOfRangeException", message),
            Color::InvalidOperation(message) => CliError::unhandled("System.InvalidOperationException", message),
            error @ Color::Overflow => CliError::unhandled("System.OverflowException", error),
        }
    }
}

impl From<doublefish_core::metadata::Error> for CliError {
    fn from(error: doublefish_core::metadata::Error) -> CliError {
        use doublefish_core::metadata::Error as Metadata;
        match error {
            Metadata::Cancelled => CliError::Cancelled,
            Metadata::InvalidData(message)
            | Metadata::NotSupported(message)
            | Metadata::FileNotFound { message, .. }
            | Metadata::EndOfStream(message) => CliError::Failed(message),
            Metadata::Io(error) => CliError::Failed(error.to_string()),
            Metadata::Argument(message) => CliError::unhandled("System.ArgumentException", message),
            Metadata::ArgumentOutOfRange(message) => CliError::unhandled("System.ArgumentOutOfRangeException", message),
            error @ Metadata::Overflow => CliError::unhandled("System.OverflowException", error),
        }
    }
}

/// `IOException` and `UnauthorizedAccessException` of the file system calls the commands make
/// themselves: expected failures.
impl From<std::io::Error> for CliError {
    fn from(error: std::io::Error) -> CliError {
        CliError::Failed(error.to_string())
    }
}
