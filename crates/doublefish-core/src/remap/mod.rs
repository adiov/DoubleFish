//! Port of `src/DoubleFish.Core/Remap`: the precise projection. For every output pixel the source
//! position through the factory lens model ([`remap_eye_mapper`]), the lens mask ([`remap_mask`]),
//! the packed map ([`remap_plan`], [`remap_map_builder`]), the bicubic kernel
//! ([`bicubic_kernel`]) and the resamplers ([`frame_resampler`], [`rgb16_dpx_resampler`],
//! [`rgb24_preview_sampler`]).
//!
//! The C# types of this folder are `internal`. Here they are `pub`, because the integration layer
//! that hands maps, kernel weights and matrices to the `doublefish-gpu` crate lives outside this
//! crate. The folder `Remap/Cuda` is not ported: its replacement is `doublefish-gpu`. Every place
//! where the C# calls a `Cuda*` class is marked `// GPU seam: doublefish-gpu`. With the cargo
//! feature `gpu`, `gpu_projectors` stands for `CudaRgbFrameProjector`, `CudaRgb24FrameProjector`,
//! `CudaRgb16DpxProjector` (both of its kernels, with a fixed or a moving map) and
//! `CudaRemapMapBuilder`.

use std::fmt;

pub mod bicubic_kernel;
pub mod float_rgba;
pub mod frame_resampler;
#[cfg(feature = "gpu")]
pub mod gpu_projectors;
pub mod native_fisheye_preview;
pub mod output_eye_geometry;
pub mod plane_black_levels;
pub mod precise_remap_requests;
pub mod remap_eye_mapper;
pub mod remap_eye_request;
pub mod remap_map_builder;
pub mod remap_mask;
pub mod remap_plan;
pub mod remap_plan_cache;
pub mod remap_sample;
pub mod rgb16_dpx_resampler;
pub mod rgb24_preview_map;
pub mod rgb24_preview_sampler;
pub mod theater_geometry;
pub mod theater_lens_settings;
pub mod yuv_code;

mod parallel;

pub use bicubic_kernel::BicubicKernel;
pub use frame_resampler::FrameResampler;
#[cfg(feature = "gpu")]
pub use gpu_projectors::{GpuDpxProjector, GpuMapBuilder, GpuRgbProjector};
pub use native_fisheye_preview::NativeFisheyePreview;
pub use plane_black_levels::PlaneBlackLevels;
pub use remap_eye_mapper::RemapEyeMapper;
pub use remap_eye_request::RemapEyeRequest;
pub use remap_mask::RemapMaskMode;
pub use remap_plan::{RemapPlan, RemapRow};
pub use remap_plan_cache::RemapPlanCache;
pub use remap_sample::{RemapSample, RemapSourcePosition};
pub use rgb16_dpx_resampler::{DpxSample, Rgb16DpxProjector, Rgb16DpxResampler};
pub use rgb24_preview_sampler::Rgb24PreviewSample;
pub use theater_geometry::TheaterGeometry;
pub use yuv_code::Packing444;

/// What the functions of this module fail with.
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
    InvalidOperation {
        /// What could not be done.
        message: String,
    },

    /// .NET's `OverflowException` from a `checked` conversion or product.
    Overflow,

    /// .NET's `OperationCanceledException`: the cancellation token was cancelled.
    OperationCanceled,

    /// An error of the Api folder that is not one of the argument errors above.
    Api(crate::api::Error),
}

impl Error {
    pub(crate) fn argument(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::Argument { message: message.into(), parameter_name }
    }

    pub(crate) fn argument_out_of_range(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::ArgumentOutOfRange { message: message.into(), parameter_name }
    }

    pub(crate) fn invalid_operation(message: impl Into<String>) -> Error {
        Error::InvalidOperation { message: message.into() }
    }

    /// `ArgumentOutOfRangeException.ThrowIfLessThan(value, minimum)`.
    pub(crate) fn throw_if_less_than(value: i64, minimum: i64, parameter_name: &'static str) -> Result<()> {
        if value < minimum {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be greater than or equal to '{minimum}'."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfGreaterThan(value, maximum)`.
    pub(crate) fn throw_if_greater_than(value: i64, maximum: i64, parameter_name: &'static str) -> Result<()> {
        if value > maximum {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be less than or equal to '{maximum}'."),
                parameter_name,
            ));
        }

        Ok(())
    }

    /// `ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(value, limit)`.
    pub(crate) fn throw_if_greater_than_or_equal(value: i64, limit: i64, parameter_name: &'static str) -> Result<()> {
        if value >= limit {
            return Err(Error::argument_out_of_range(
                format!("{parameter_name} ('{value}') must be less than '{limit}'."),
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

    /// True for the two argument errors (`ArgumentOutOfRangeException` derives from `ArgumentException`).
    pub fn is_argument(&self) -> bool {
        matches!(self, Error::Argument { .. } | Error::ArgumentOutOfRange { .. })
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
            Error::InvalidOperation { message } => formatter.write_str(message),
            Error::Overflow => formatter.write_str("Arithmetic operation resulted in an overflow."),
            Error::OperationCanceled => formatter.write_str("The operation was canceled."),
            Error::Api(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Api(error) => Some(error),
            _ => None,
        }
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

/// Result of the Remap functions that throw in the C#.
pub type Result<T> = std::result::Result<T, Error>;

pub(crate) use crate::support::dotnet_math::fused_multiply_add_f32;

/// C#'s `(ushort)value` for a `float`: the conversion to a 32-bit integer (truncating, saturating,
/// not-a-number to 0, as .NET 9 and later do on every processor), then the low 16 bits.
#[inline]
pub(crate) fn float_to_u16(value: f32) -> u16 {
    (value as i32) as u16
}

/// `Math.Clamp(float, float, float)`: a value that is not a number stays not a number.
#[inline]
pub(crate) fn clamp_f32(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

// `pub(crate)`: the tests of `corrections` use `tests::remap_test_support` too.
#[cfg(test)]
pub(crate) mod tests;
