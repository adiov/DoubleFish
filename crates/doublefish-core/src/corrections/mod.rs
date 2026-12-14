//! Port of `src/DoubleFish.Core/Corrections`: automatic parallax (the per-clip refinement of the
//! optical centres and lens angles), automatic image stabilization, and the readers of the clip
//! information file that EOS VR Utility writes beside a recording.
//!
//! One file per C# file. A C# static class is a module of free functions here; a C# class with
//! instances is a struct. The C# is asynchronous (`Task`); here every function blocks until it is
//! done. Several C# types of this folder are in the namespace `DoubleFish.Core.Api`
//! (`AutomaticParallax`, `AutomaticStabilization`, `ParallaxSidecar`, `StabilizationPath`); they
//! are public here: the three static classes as the public modules [`automatic_parallax`],
//! [`automatic_stabilization`] and [`parallax_sidecar`] (`AutomaticParallax.Estimate` is
//! `corrections::automatic_parallax::estimate`), their public types also under this module's own
//! name. `StabilizationPath` is compiled as part of `api` (the settings carry it) and re-exported.
//!
//! The numbers of this module were matched against the reference application. `acos`, `asin`
//! and `atan2` of the stabilization come from [`stabilization_math`] (the old `msvcrt.dll` on
//! Windows), everything else from `support::cmath`.
//!
//! Where the frames come from: all of them come through the `ffmpeg` module, which the cargo
//! feature of this module switches on (`corrections = [.., "ffmpeg", ..]`): the entry points
//! ([`automatic_parallax::estimate_for`], [`automatic_stabilization::analyze`],
//! [`automatic_stabilization::analyze_both`], [`automatic_stabilization::analyze_both_with_detection`])
//! have the parameters of the C#.
//!
//! - A JPEG still and every clip that is not Cinema RAW Light are decoded by FFmpeg.
//! - A Cinema RAW Light clip is developed by the sessions of the FFmpeg folder
//!   (`CinemaRawFullDevelopmentSession`, `CinemaRawDevelopmentSession`, `CinemaRawFrameSource`).
//!   The analysis names them through the crate-internal traits of `seams`, whose implementation
//!   for the entry points is the sessions themselves (`seams::FFmpegSessions`); the tests put
//!   frames of their own behind the same traits (see `seams`).
//! - The C# paths that keep a frame in the memory of the graphics card are marked
//!   `GPU seam: doublefish-gpu`; the processor path beside each is ported.

use std::fmt;

pub(crate) mod parallel;
pub(crate) mod seams;

pub mod automatic_stabilization;
pub(crate) mod parallax_descriptor;
pub(crate) mod parallax_detector;
pub(crate) mod stabilization_keypoint_order;
pub(crate) mod stabilization_math;

pub use crate::api::StabilizationPath;
pub use automatic_stabilization::{StabilizationDetectionMode, StabilizationStrength};

// The parallax file group.
pub mod alignment_inspection;
pub mod stereo_comfort;
pub mod automatic_parallax;
pub mod eos_vr_clip_sidecar;
pub(crate) mod parallax_feature_grid;
pub(crate) mod parallax_fit;
pub(crate) mod parallax_image_matcher;
pub(crate) mod parallax_matcher;
pub(crate) mod parallax_reprojection;
pub(crate) mod parallax_search;
pub mod parallax_sidecar;
pub(crate) mod raw_analysis_frame_reader;
pub(crate) mod raw_bayer_analysis;
pub(crate) mod recorded_log_parallax_raster;

pub use automatic_parallax::{AutomaticParallaxResult, ParallaxSearchQuality};
pub use parallax_sidecar::ImportedParallax;

// The stabilization file group.
pub(crate) mod eos_movie_gyro;
pub(crate) mod hybrid_gyro_trajectory;
pub(crate) mod hybrid_optical_analysis;
pub(crate) mod image_motion_fit;
pub(crate) mod image_stabilization_geometry;
pub mod mp4_stabilization_luma;
pub(crate) mod numerics;
pub(crate) mod optical_rotation;
pub(crate) mod recorded_log_stabilization_luma;
pub(crate) mod stabilization_analysis;
pub(crate) mod stabilization_features;
pub mod stabilization_luma;
pub(crate) mod stabilization_matcher;
pub(crate) mod stabilization_ranking;

#[cfg(test)]
mod tests;

/// What the functions of this module fail with: one case per .NET exception type the C# throws.
#[derive(Debug)]
pub enum Error {
    /// .NET's `ArgumentException`.
    Argument {
        /// The message without the parameter suffix.
        message: String,
        /// Name of the C# parameter; empty when the C# gives none.
        parameter_name: &'static str,
    },

    /// .NET's `ArgumentOutOfRangeException`.
    ArgumentOutOfRange {
        /// The message without the parameter suffix.
        message: String,
        /// Name of the C# parameter.
        parameter_name: &'static str,
    },

    /// .NET's `InvalidOperationException`.
    InvalidOperation(String),

    /// .NET's `InvalidDataException`: a file or a decoded frame is not what the reader expects.
    InvalidData(String),

    /// .NET's `OverflowException` from a `checked` conversion or product.
    Overflow,

    /// .NET's `OperationCanceledException`: the caller's token was cancelled.
    Cancelled,

    /// .NET's `IOException` and the other exceptions of the file system.
    Io(std::io::Error),

    /// An error of the Api contract that is not one of the argument errors above
    /// (`FFmpegFailedException`, `InvalidSettingsException`, ...).
    Api(crate::api::Error),

    /// An error of the stabilizer library that has no case above (`ClipTooShortException`, an
    /// error of a frame provider).
    Stabilizer(doublefish_stabilizer::StabilizerError),

    /// An error of the Cinema RAW Light decoder.
    Crx(doublefish_crx::CrxError),
}

impl Error {
    /// `new ArgumentException(message, parameterName)`.
    pub(crate) fn argument(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::Argument { message: message.into(), parameter_name }
    }

    /// `new ArgumentOutOfRangeException(parameterName, message)`.
    pub(crate) fn argument_out_of_range(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::ArgumentOutOfRange { message: message.into(), parameter_name }
    }

    /// `new ArgumentOutOfRangeException(parameterName)`, with the message .NET gives it.
    pub(crate) fn argument_out_of_range_named(parameter_name: &'static str) -> Error {
        Error::argument_out_of_range("Specified argument was out of the range of valid values.", parameter_name)
    }

    pub(crate) fn invalid_operation(message: impl Into<String>) -> Error {
        Error::InvalidOperation(message.into())
    }

    pub(crate) fn invalid_data(message: impl Into<String>) -> Error {
        Error::InvalidData(message.into())
    }

    /// `ArgumentOutOfRangeException.ThrowIfLessThan(value, minimum)`.
    pub(crate) fn throw_if_less_than<T: PartialOrd + fmt::Display>(
        value: T,
        minimum: T,
        parameter_name: &'static str,
    ) -> Result<()> {
        if value < minimum {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be greater than or equal to '{minimum}'."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(value, limit)`.
    pub(crate) fn throw_if_less_than_or_equal<T: PartialOrd + fmt::Display>(
        value: T,
        limit: T,
        parameter_name: &'static str,
    ) -> Result<()> {
        // Not `value <= limit`: .NET compares with `CompareTo`, where not-a-number is less than everything.
        if !(value > limit) {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be greater than '{limit}'."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfGreaterThan(value, maximum)`.
    pub(crate) fn throw_if_greater_than<T: PartialOrd + fmt::Display>(
        value: T,
        maximum: T,
        parameter_name: &'static str,
    ) -> Result<()> {
        if value > maximum {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be less than or equal to '{maximum}'."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfNegative(value)`.
    pub(crate) fn throw_if_negative(value: i64, parameter_name: &'static str) -> Result<()> {
        if value < 0 {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be a non-negative value."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value)`.
    pub(crate) fn throw_if_negative_or_zero(value: i64, parameter_name: &'static str) -> Result<()> {
        if value <= 0 {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be a non-negative and non-zero value."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfNotEqual(value, other)`.
    pub(crate) fn throw_if_not_equal<T: PartialEq + fmt::Display>(
        value: T,
        other: T,
        parameter_name: &'static str,
    ) -> Result<()> {
        if value != other {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be equal to '{other}'."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// True for the two argument errors (`ArgumentOutOfRangeException` derives from `ArgumentException`).
    pub fn is_argument(&self) -> bool {
        matches!(self, Error::Argument { .. } | Error::ArgumentOutOfRange { .. })
    }

    /// True for `OperationCanceledException`.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Error::Cancelled)
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Argument { message, parameter_name } | Error::ArgumentOutOfRange { message, parameter_name } => {
                if parameter_name.is_empty() {
                    formatter.write_str(message)
                } else {
                    write!(formatter, "{message} (Parameter '{parameter_name}')")
                }
            }
            Error::InvalidOperation(message) | Error::InvalidData(message) => formatter.write_str(message),
            Error::Overflow => formatter.write_str("Arithmetic operation resulted in an overflow."),
            Error::Cancelled => formatter.write_str("The operation was canceled."),
            Error::Io(error) => error.fmt(formatter),
            Error::Api(error) => error.fmt(formatter),
            Error::Stabilizer(error) => error.fmt(formatter),
            Error::Crx(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            Error::Api(error) => Some(error),
            Error::Stabilizer(error) => Some(error),
            _ => None,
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
        match error {
            crate::api::Error::Argument { message, parameter_name } => Error::Argument { message, parameter_name },
            crate::api::Error::ArgumentOutOfRange { message, parameter_name } => {
                Error::ArgumentOutOfRange { message, parameter_name }
            }
            other => Error::Api(other),
        }
    }
}

/// The errors of the Metadata folder as the .NET exceptions they stand for.
impl From<crate::metadata::Error> for Error {
    fn from(error: crate::metadata::Error) -> Error {
        use crate::metadata::Error as Metadata;
        match error {
            Metadata::InvalidData(message) | Metadata::NotSupported(message) | Metadata::EndOfStream(message) => {
                Error::InvalidData(message)
            }
            Metadata::FileNotFound { message, .. } => Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, message)),
            Metadata::Io(error) => Error::Io(error),
            // The messages already end with the parameter suffix.
            Metadata::Argument(message) => Error::argument(message, ""),
            Metadata::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, ""),
            Metadata::Overflow => Error::Overflow,
            Metadata::Cancelled => Error::Cancelled,
        }
    }
}

/// The errors of the FFmpeg folder as the .NET exceptions they stand for (the cases this module
/// has no name for are kept by their message, as for the Metadata folder).
impl From<crate::ffmpeg::Error> for Error {
    fn from(error: crate::ffmpeg::Error) -> Error {
        use crate::ffmpeg::Error as FFmpeg;
        match error {
            FFmpeg::Api(error) => Error::from(error),
            FFmpeg::Cancelled => Error::Cancelled,
            FFmpeg::InvalidData(message) | FFmpeg::NotSupported(message) | FFmpeg::EndOfStream(message) => {
                Error::InvalidData(message)
            }
            FFmpeg::FileNotFound { message, .. } => Error::Io(std::io::Error::new(std::io::ErrorKind::NotFound, message)),
            FFmpeg::InvalidOperation(message) => Error::InvalidOperation(message),
            FFmpeg::Overflow => Error::Overflow,
            FFmpeg::Io(error) => Error::Io(error),
        }
    }
}

impl From<crate::calibration::Error> for Error {
    fn from(error: crate::calibration::Error) -> Error {
        use crate::calibration::Error as Calibration;
        match error {
            Calibration::Cancelled => Error::Cancelled,
            Calibration::Io(error) => Error::Io(error),
            Calibration::Api(error) => Error::from(error),
            Calibration::InvalidData { message } => Error::InvalidData(message),
        }
    }
}

impl From<crate::color::Error> for Error {
    fn from(error: crate::color::Error) -> Error {
        use crate::color::Error as Color;
        match error {
            Color::InvalidData(message) | Color::FileNotFound { message, .. } | Color::NotSupported(message) => {
                Error::InvalidData(message)
            }
            Color::Io(error) => Error::Io(error),
            // The colour messages already end with the parameter suffix.
            Color::Argument(message) => Error::argument(message, ""),
            Color::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, ""),
            Color::InvalidOperation(message) => Error::InvalidOperation(message),
            Color::Overflow => Error::Overflow,
            Color::Cancelled => Error::Cancelled,
        }
    }
}

impl From<crate::remap::Error> for Error {
    fn from(error: crate::remap::Error) -> Error {
        use crate::remap::Error as Remap;
        match error {
            Remap::Argument { message, parameter_name } => Error::Argument { message, parameter_name },
            Remap::ArgumentOutOfRange { message, parameter_name } => Error::ArgumentOutOfRange { message, parameter_name },
            Remap::InvalidOperation { message } => Error::InvalidOperation(message),
            Remap::Overflow => Error::Overflow,
            Remap::OperationCanceled => Error::Cancelled,
            Remap::Api(error) => Error::from(error),
        }
    }
}

impl From<doublefish_stabilizer::StabilizerError> for Error {
    fn from(error: doublefish_stabilizer::StabilizerError) -> Error {
        use doublefish_stabilizer::StabilizerError as Stabilizer;
        match error {
            // The stabilizer's messages already end with the parameter suffix.
            Stabilizer::Argument(message) => Error::argument(message, ""),
            Stabilizer::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, ""),
            Stabilizer::Overflow(_) => Error::Overflow,
            Stabilizer::InvalidData(message) => Error::InvalidData(message),
            Stabilizer::Canceled => Error::Cancelled,
            Stabilizer::Io(error) => Error::Io(error),
            other => Error::Stabilizer(other),
        }
    }
}

impl From<doublefish_crx::CrxError> for Error {
    fn from(error: doublefish_crx::CrxError) -> Error {
        Error::Crx(error)
    }
}

/// Result of the functions of this module.
pub type Result<T> = std::result::Result<T, Error>;

/// `CancellationToken.ThrowIfCancellationRequested`.
pub(crate) fn throw_if_cancellation_requested(cancellation_token: &crate::CancellationToken) -> Result<()> {
    if cancellation_token.is_cancellation_requested() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

/// `IProgress<double>?` for a callee, leaving it to the caller for later reports.
pub(crate) fn reborrow_progress<'borrow>(
    progress: &'borrow mut Option<&mut dyn FnMut(f64)>,
) -> Option<&'borrow mut dyn FnMut(f64)> {
    match progress {
        Some(progress) => Some(&mut **progress),
        None => None,
    }
}
