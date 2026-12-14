//! Port of `src/DoubleFish.Core/Color`: colour mathematics, the 3D LUT files, the RAW colour
//! science of the Canon cameras and the processor path of the frame developers.
//!
//! One file per C# file. A C# static class is a module of free functions here; a C# class with
//! instances is a struct. The kernels of `Color/Cuda` live in the crate `doublefish-gpu`; with the
//! cargo feature `gpu`, `device_frame_developers` is the host side of the two frame developers
//! (`CudaHqFrameDeveloper`, `CudaQuickFrameDeveloper`). The other places where the C# picks a
//! `Cuda*` class are marked `// GPU seam: doublefish-gpu`.

pub(crate) mod numeric;
pub mod eye_match;

// Colour mathematics without dependencies.
pub(crate) mod bradford_adaptation;
pub(crate) mod bt709_transfer_function;
pub(crate) mod highlight_roll_off;
pub(crate) mod log_curves;
pub(crate) mod matrix3x3;
pub(crate) mod monotone_curve;
pub(crate) mod raw_exposure;
pub(crate) mod raw_profile_lut;
pub(crate) mod raw_transfer;
pub(crate) mod rgb_color_space;

// 3D LUT files and the built-in looks.
pub(crate) mod built_in_luts;
pub(crate) mod cube_lut;
pub(crate) mod cube_lut_reader;
pub(crate) mod cube_lut_writer;
pub(crate) mod hdr_view_assist_lut_generator;
pub(crate) mod log3_view_assist_lut_generator;
pub(crate) mod log_to_rec709_look;
pub(crate) mod log_to_rec709_lut_generator;
pub(crate) mod lut_cache;
pub(crate) mod lut_provider;

// The measured output colour of the EOS R5 C.
pub(crate) mod r5c_bt709_gamut;
pub(crate) mod r5c_bt709_highlights;
pub(crate) mod r5c_bt709_shadows;
pub(crate) mod r5c_dci_gamut;
pub(crate) mod r5c_dci_gamut_coefficients;
pub(crate) mod r5c_gamut_compression;
pub(crate) mod r5c_output_color;

// The RAW output transform.
pub(crate) mod r5_mark_ii_analysis_gamut;
pub(crate) mod raw_output_transform;

// The output tables, the colour model and the colour development that uses them.
pub(crate) mod colour_model;
pub(crate) mod raw_color_development;
pub mod raw_color_tables;

// Frame processing that needs no calibration tables.
pub(crate) mod high_quality_chroma;
pub(crate) mod hq_chroma_median;
pub(crate) mod hq_color_differences;
pub(crate) mod hq_green_interpolation;
pub(crate) mod hq_noise_pyramid;
pub(crate) mod hq_sharpness;
pub(crate) mod quick_demosaic;

// The EOS R5 C MP4 path.
pub(crate) mod r5c_avc_vertical_filter;
pub(crate) mod r5c_hdr_display_response;
pub(crate) mod r5c_log3_display_response;
pub mod r5c_mp4_display_assist;
pub(crate) mod r5c_mp4_rgb_converter;
pub(crate) mod r5c_mp4_view_assist;

// Frame processing that needs the calibration tables.
pub(crate) mod hq_color_recipe;
pub(crate) mod hq_frame_developer;
pub(crate) mod hq_noise_reduction;
pub(crate) mod linear_hq_bayer;
pub(crate) mod quick_color_recipe;
pub(crate) mod raw_white_balance;

// The host side of the developers on the device (`Color/Cuda/Cuda*FrameDeveloper.cs`).
#[cfg(feature = "gpu")]
pub(crate) mod device_frame_developers;

// `pub(crate)`: the tests of `corrections` use `tests::temporary_directory` too.
#[cfg(test)]
pub(crate) mod tests;

use std::path::PathBuf;

/// What can go wrong in this module: one case per .NET exception type the C# throws.
#[derive(Debug)]
pub enum Error {
    /// `InvalidDataException`: a file (a .cube LUT, a table, the colour model) is malformed.
    InvalidData(String),
    /// `FileNotFoundException`.
    FileNotFound {
        /// The exception message.
        message: String,
        /// `FileNotFoundException.FileName`.
        path: PathBuf,
    },
    /// `IOException` and the other exceptions of the file system.
    Io(std::io::Error),
    /// `ArgumentException`.
    Argument(String),
    /// `ArgumentOutOfRangeException`.
    ArgumentOutOfRange(String),
    /// `InvalidOperationException`.
    InvalidOperation(String),
    /// `NotSupportedException`.
    NotSupported(String),
    /// `OverflowException` from a C# `checked(...)` conversion or sum.
    Overflow,
    /// `OperationCanceledException` from `CancellationToken.ThrowIfCancellationRequested`.
    Cancelled,
}

impl Error {
    /// `new ArgumentOutOfRangeException(nameof(parameter))`, with the message .NET gives it.
    pub(crate) fn argument_out_of_range(parameter_name: &str) -> Error {
        Error::ArgumentOutOfRange(format!(
            "Specified argument was out of the range of valid values. (Parameter '{parameter_name}')"
        ))
    }

    /// `ArgumentOutOfRangeException.ThrowIfNegativeOrZero(value)`.
    pub(crate) fn throw_if_negative_or_zero(value: i32, parameter_name: &str) -> Result<()> {
        if value <= 0 {
            return Err(Error::ArgumentOutOfRange(format!(
                "{parameter_name} ('{value}') must be a non-negative and non-zero value. (Parameter '{parameter_name}')"
            )));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfNegative(value)`.
    pub(crate) fn throw_if_negative(value: i32, parameter_name: &str) -> Result<()> {
        if value < 0 {
            return Err(Error::ArgumentOutOfRange(format!(
                "{parameter_name} ('{value}') must be a non-negative value. (Parameter '{parameter_name}')"
            )));
        }

        Ok(())
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidData(message)
            | Error::FileNotFound { message, .. }
            | Error::Argument(message)
            | Error::ArgumentOutOfRange(message)
            | Error::InvalidOperation(message)
            | Error::NotSupported(message) => formatter.write_str(message),
            Error::Io(error) => error.fmt(formatter),
            Error::Overflow => formatter.write_str("Arithmetic operation resulted in an overflow."),
            Error::Cancelled => formatter.write_str("The operation was canceled."),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Error {
        Error::Io(error)
    }
}

/// The exceptions of the calibration module, as this module's error.
impl From<crate::calibration::Error> for Error {
    fn from(error: crate::calibration::Error) -> Error {
        use crate::calibration::Error as Calibration;
        match error {
            Calibration::Cancelled => Error::Cancelled,
            Calibration::Io(error) => Error::Io(error),
            Calibration::Api(error @ crate::api::Error::ArgumentOutOfRange { .. }) => Error::ArgumentOutOfRange(error.to_string()),
            Calibration::Api(error @ crate::api::Error::Argument { .. }) => Error::Argument(error.to_string()),
            Calibration::Api(error) => Error::InvalidOperation(error.to_string()),
            // The calibration module reports a failed `checked(...)` this way.
            Calibration::InvalidData { message } if message == "Arithmetic operation resulted in an overflow." => Error::Overflow,
            Calibration::InvalidData { message } => Error::InvalidData(message),
        }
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
