//! Port of src/DoubleFish.Core/Api/Exceptions.cs.
//!
//! The C# exception classes are the cases of one error enum. The two .NET argument exceptions
//! that Api members throw are cases too.

use std::fmt;

use super::SettingsProblem;

/// What the engine's entry points fail with.
#[derive(Debug)]
pub enum Error {
    /// `FFmpegNotFoundException`: ffmpeg or ffprobe cannot be found in any of the search
    /// locations. The application should tell the user how to install FFmpeg or let them pick
    /// its folder.
    FFmpegNotFound {
        /// What was looked for and where.
        message: String,
    },

    /// `FFmpegFailedException`: ffmpeg or ffprobe ran but reported failure (damaged source, an
    /// encoder that is not available, a full disk, ...).
    FFmpegFailed {
        /// A one-sentence summary suitable for showing to the user.
        message: String,
        /// The exit code of the process. Zero when FFmpeg reported success but did not deliver
        /// what was asked for (no frame at the preview time, an empty trim range).
        exit_code: i32,
        /// The last lines FFmpeg wrote to its error stream; for a "details" box or a log file.
        error_output: String,
    },

    /// `ExportNotFinalizedException`: the clip was converted completely but the last step failed
    /// because another program held on to a file. The encoded video is not deleted; it is left
    /// beside the requested output under the temporary name in `kept_file_path`. (An
    /// `IOException` in the C#.)
    ExportNotFinalized {
        /// What could not be done, with the path of the kept file, suitable for the user.
        message: String,
        /// Full path of the complete encoded file that was left on disk (its name contains ".partial-").
        kept_file_path: String,
        /// True when the kept file already carries the VR180 metadata.
        vr180_metadata_written: bool,
        /// The file error that stopped the export.
        inner: Option<Box<dyn std::error::Error + Send + Sync>>,
    },

    /// `CircleNotFoundException`: a frame shows no usable image circle. The message says which
    /// half and why, in words fit to show to the user. (An `InvalidOperationException` in the C#.)
    CircleNotFound {
        /// Which half of the frame failed and why.
        message: String,
    },

    /// `InvalidSettingsException`: the settings contain errors. Call `validate` first to show the
    /// problems to the user without an error.
    InvalidSettings {
        /// Everything validation reported, warnings included. At least one entry is an error.
        problems: Vec<SettingsProblem>,
    },

    /// .NET's `ArgumentException`.
    Argument {
        /// The message without the parameter suffix.
        message: String,
        /// Name of the C# parameter, as .NET reports it.
        parameter_name: &'static str,
    },

    /// .NET's `ArgumentOutOfRangeException`.
    ArgumentOutOfRange {
        /// The message without the parameter suffix.
        message: String,
        /// Name of the C# parameter, as .NET reports it.
        parameter_name: &'static str,
    },
}

impl Error {
    /// `new InvalidSettingsException(problems)`.
    pub fn invalid_settings(problems: Vec<SettingsProblem>) -> Error {
        Error::InvalidSettings { problems }
    }

    /// `InvalidSettingsException.ThrowIfAnyError`: an error when `problems` contains at least one
    /// error, nothing otherwise. Engine entry points call this before starting work.
    pub fn throw_if_any_error(problems: &[SettingsProblem]) -> Result<(), Error> {
        if problems.iter().any(SettingsProblem::is_error) {
            return Err(Error::invalid_settings(problems.to_vec()));
        }

        Ok(())
    }

    pub(crate) fn argument(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::Argument { message: message.into(), parameter_name }
    }

    /// `ArgumentOutOfRangeException.ThrowIfLessThan(value, minimum)`.
    pub(crate) fn throw_if_less_than(value: i32, minimum: i32, parameter_name: &'static str) -> Result<(), Error> {
        if value < minimum {
            return Err(Error::ArgumentOutOfRange {
                message: format!("{parameter_name} ('{value}') must be greater than or equal to '{minimum}'."),
                parameter_name,
            });
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfGreaterThan(value, maximum)`.
    pub(crate) fn throw_if_greater_than(value: i32, maximum: i32, parameter_name: &'static str) -> Result<(), Error> {
        if value > maximum {
            return Err(Error::ArgumentOutOfRange {
                message: format!("{parameter_name} ('{value}') must be less than or equal to '{maximum}'."),
                parameter_name,
            });
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfNegative(value)`.
    pub(crate) fn throw_if_negative(value: i32, parameter_name: &'static str) -> Result<(), Error> {
        if value < 0 {
            return Err(Error::ArgumentOutOfRange {
                message: format!("{parameter_name} ('{value}') must be a non-negative value."),
                parameter_name,
            });
        }

        Ok(())
    }

    fn build_message(problems: &[SettingsProblem]) -> String {
        let error_lines: Vec<String> = problems
            .iter()
            .filter(|problem| problem.is_error())
            .map(|problem| format!("{}: {}", problem.field, problem.message))
            .collect();
        format!("The settings cannot be used. {}", error_lines.join(" "))
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::FFmpegNotFound { message }
            | Error::FFmpegFailed { message, .. }
            | Error::ExportNotFinalized { message, .. }
            | Error::CircleNotFound { message } => formatter.write_str(message),
            Error::InvalidSettings { problems } => formatter.write_str(&Error::build_message(problems)),
            Error::Argument { message, parameter_name } | Error::ArgumentOutOfRange { message, parameter_name } => {
                write!(formatter, "{message} (Parameter '{parameter_name}')")
            }
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::ExportNotFinalized { inner: Some(inner), .. } => Some(inner.as_ref()),
            _ => None,
        }
    }
}
