//! Port of `src/DoubleFish.Core/FFmpeg`: finding and running ffmpeg and ffprobe, probing clips,
//! the command lines of the fast path and of the precise pipeline, and the exports and previews
//! built on them.
//!
//! One file per C# file. A C# static class is a module of free functions here; a C# class with
//! instances is a struct. The C# is asynchronous (`Task`); here every function blocks until it
//! is done, and where the C# runs pipelines side by side this module uses threads and channels.
//!
//! A moving Theater picture exported as exact DPX still uses the CPU path.
//!
//! With the `gpu` feature, precise export can use the device for RAW development, projection,
//! map generation, and `.cube` tables (`precise_export`, `remap::gpu_projectors`).
//!
//! The places are marked `// GPU seam: doublefish-gpu`.
//!
//! The in-process NVIDIA decode for previews (`nvdec_*`, `hevc_preview_packets`) is Windows only,
//! like the C#; it runs the C#'s own CUDA kernel in the decoder's CUDA context, not a kernel of
//! doublefish-gpu (see `nvdec_cuda_program`). Elsewhere it answers "not available" and its callers
//! decode by FFmpeg. The optional in-process RAW library (`cinema_raw_native_decoder`) is Windows
//! only too.
//!
//! Not in the C#: the hardware encoders of macOS. `export_command_builder::EncoderPlatform` says
//! which encoders the codec choices stand for on a system (hevc_nvenc and prores_ks as in the C#,
//! or VideoToolbox's), and `precise_nvenc_export::sink_kinds` which sink the precise RAW export
//! opens. The VideoToolbox names live in `sink::video_toolbox`; none of that has run on a Mac.

// A number of internal members of this module have no caller in the library yet. They are ported
// members whose callers are behind the GPU seam (the device frames and switches), in the front ends that are not
// ported yet (`doublefish-cli`, `doublefish-app`: the playback sessions' lookahead members) or in
// `corrections` (the analysis members of `CinemaRawFrameSource`), and members only the tests call,
// as in the C#. Listing them one by one would put an attribute in 18 files.
#![allow(dead_code)]

use std::fmt;

pub(crate) mod bounded_text_tail;
pub(crate) mod child_process_lifetime;
pub(crate) mod cinema_raw_frame_source;
pub(crate) mod cinema_raw_native_decoder;
pub(crate) mod cinema_raw_sample_format;
pub(crate) mod concurrency_limiter;
pub(crate) mod export_progress_calculator;
pub(crate) mod ffmpeg_argument_format;
pub(crate) mod ffmpeg_errors;
pub mod ffmpeg_installation;
pub(crate) mod ffmpeg_locator;
pub mod ffmpeg_process;
pub(crate) mod ffmpeg_progress_parser;
pub(crate) mod ffprobe_json_parser;
pub(crate) mod file_access_retry;
pub mod managed;
pub mod media_probe;
pub(crate) mod output_color_tags;
pub(crate) mod raw_video_output_channel;
pub(crate) mod video_layout_filter;

// The command builders and the small helpers they share.
pub(crate) mod dpx_export_command;
pub mod dpx_storage;
pub(crate) mod export_command_builder;
pub(crate) mod export_start_timecode;
pub(crate) mod precise_decode_command;
pub(crate) mod precise_decode_size;
pub(crate) mod precise_export_command_builder;
pub(crate) mod precise_frame_format;
pub(crate) mod precise_frame_window;
pub(crate) mod precise_nvenc_export;
pub(crate) mod precise_stabilized_remap;
pub(crate) mod preview_command_builder;
pub(crate) mod r5c_mp4_audio;
pub(crate) mod theater_preview;

// The export runner.
pub(crate) mod export_job_runner;
pub use export_job_runner::move_file;
pub mod exporter;

// The previews and stills.
pub(crate) mod hevc_preview_packets;
pub(crate) mod jpeg_still_encoder;
#[cfg(windows)]
mod nvdec_cuda_program;
pub(crate) mod nvdec_mp4_preview;
#[cfg(windows)]
mod nvdec_native;
pub(crate) mod nvdec_preview_decoder;
pub(crate) mod precise_preview;
mod preview_frame_cache;
pub mod preview_renderer;

/// Frame count shared by portable edits and Resolve links. A RAW container owns its frame count.
pub fn recording_frame_count(media: &crate::api::MediaInfo) -> Option<i64> {
    if preview_renderer::is_cinema_raw(media) {
        doublefish_crx::CrmFile::open_with(&media.path, true).ok().map(|file| i64::from(file.frame_count()))
    } else {
        media.reported_video_frame_count.filter(|_| media.has_matching_video_frame_rates).map(i64::from)
    }
}
pub(crate) mod r5c_mp4_source_preview;
pub mod still_image_exporter;
pub(crate) mod theater_still_renderer;
pub mod video_playback;
pub(crate) mod windows_jpeg_still_encoder;

// The precise export.
pub(crate) mod precise_export;
pub(crate) mod raw_frame_pipeline;

// Cinema RAW Light.
pub(crate) mod cinema_raw_decode_ahead;
pub(crate) mod cinema_raw_development_session;
pub(crate) mod cinema_raw_dng_levels;
pub(crate) mod cinema_raw_full_development_session;
pub mod cinema_raw_playback;
pub(crate) mod cinema_raw_playback_prefetch;

#[cfg(test)]
mod tests;

/// What the functions of this module fail with: one case per .NET exception type the C# throws.
/// The exceptions of the Api folder (`FFmpegNotFoundException`, `FFmpegFailedException`,
/// `InvalidSettingsException`, the argument exceptions, ...) are in [`Error::Api`].
#[derive(Debug)]
pub enum Error {
    /// An exception of the Api contract.
    Api(crate::api::Error),

    /// .NET's `OperationCanceledException`: the caller's token was cancelled.
    Cancelled,

    /// .NET's `InvalidDataException`: a file or a piece of text is not what the reader expects.
    InvalidData(String),

    /// .NET's `FileNotFoundException`.
    FileNotFound {
        /// The exception message.
        message: String,
        /// `FileNotFoundException.FileName`.
        path: String,
    },

    /// .NET's `EndOfStreamException`: a stream ended before the bytes that were asked for.
    EndOfStream(String),

    /// .NET's `NotSupportedException`.
    NotSupported(String),

    /// .NET's `InvalidOperationException`.
    InvalidOperation(String),

    /// .NET's `OverflowException` from a `checked` conversion or sum.
    Overflow,

    /// .NET's `IOException` and the other exceptions of the file system.
    Io(std::io::Error),
}

impl Error {
    pub(crate) fn invalid_data(message: impl Into<String>) -> Error {
        Error::InvalidData(message.into())
    }

    pub(crate) fn invalid_operation(message: impl Into<String>) -> Error {
        Error::InvalidOperation(message.into())
    }

    pub(crate) fn not_supported(message: impl Into<String>) -> Error {
        Error::NotSupported(message.into())
    }

    /// `new FFmpegNotFoundException(message)`.
    pub(crate) fn ffmpeg_not_found(message: impl Into<String>) -> Error {
        Error::Api(crate::api::Error::FFmpegNotFound { message: message.into() })
    }

    /// `new ArgumentException(message, parameterName)`.
    pub(crate) fn argument(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::Api(crate::api::Error::Argument { message: message.into(), parameter_name })
    }

    /// `new ArgumentOutOfRangeException(parameterName, message)`.
    pub(crate) fn argument_out_of_range(message: impl Into<String>, parameter_name: &'static str) -> Error {
        Error::Api(crate::api::Error::ArgumentOutOfRange { message: message.into(), parameter_name })
    }

    /// True for `OperationCanceledException`.
    pub fn is_cancelled(&self) -> bool {
        matches!(self, Error::Cancelled)
    }

    /// The `FFmpegFailedException` parts (message, exit code, error output), when this is one.
    pub fn as_ffmpeg_failed(&self) -> Option<(&str, i32, &str)> {
        match self {
            Error::Api(crate::api::Error::FFmpegFailed { message, exit_code, error_output }) => {
                Some((message, *exit_code, error_output))
            }
            _ => None,
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Api(error) => error.fmt(formatter),
            Error::Cancelled => formatter.write_str("The operation was canceled."),
            Error::InvalidData(message)
            | Error::FileNotFound { message, .. }
            | Error::EndOfStream(message)
            | Error::NotSupported(message)
            | Error::InvalidOperation(message) => formatter.write_str(message),
            Error::Overflow => formatter.write_str("Arithmetic operation resulted in an overflow."),
            Error::Io(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Api(error) => Some(error),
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

impl From<crate::api::Error> for Error {
    fn from(error: crate::api::Error) -> Error {
        Error::Api(error)
    }
}

impl From<crate::metadata::Error> for Error {
    fn from(error: crate::metadata::Error) -> Error {
        use crate::metadata::Error as Metadata;
        match error {
            Metadata::InvalidData(message) => Error::InvalidData(message),
            Metadata::NotSupported(message) => Error::NotSupported(message),
            Metadata::FileNotFound { message, path } => {
                Error::FileNotFound { message, path: path.to_string_lossy().into_owned() }
            }
            Metadata::EndOfStream(message) => Error::EndOfStream(message),
            Metadata::Io(error) => Error::Io(error),
            Metadata::Argument(message) => Error::argument(message, ""),
            Metadata::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, ""),
            Metadata::Overflow => Error::Overflow,
            Metadata::Cancelled => Error::Cancelled,
        }
    }
}

impl From<crate::calibration::Error> for Error {
    fn from(error: crate::calibration::Error) -> Error {
        use crate::calibration::Error as Calibration;
        match error {
            Calibration::Cancelled => Error::Cancelled,
            Calibration::Io(error) => Error::Io(error),
            Calibration::Api(error) => Error::Api(error),
            Calibration::InvalidData { message } => Error::InvalidData(message),
        }
    }
}

impl From<crate::remap::Error> for Error {
    fn from(error: crate::remap::Error) -> Error {
        use crate::remap::Error as Remap;
        match error {
            Remap::Argument { message, parameter_name } => Error::argument(message, parameter_name),
            Remap::ArgumentOutOfRange { message, parameter_name } => Error::argument_out_of_range(message, parameter_name),
            Remap::InvalidOperation { message } => Error::InvalidOperation(message),
            Remap::Overflow => Error::Overflow,
            Remap::OperationCanceled => Error::Cancelled,
            Remap::Api(error) => Error::Api(error),
        }
    }
}

impl From<crate::projection::Error> for Error {
    fn from(error: crate::projection::Error) -> Error {
        use crate::projection::Error as Projection;
        match error {
            Projection::Argument { message, parameter_name } => Error::argument(message, parameter_name),
            Projection::ArgumentOutOfRange { message, parameter_name } => Error::argument_out_of_range(message, parameter_name),
            Projection::Overflow => Error::Overflow,
        }
    }
}

impl From<crate::color::Error> for Error {
    fn from(error: crate::color::Error) -> Error {
        use crate::color::Error as Color;
        match error {
            Color::InvalidData(message) => Error::InvalidData(message),
            Color::FileNotFound { message, path } => Error::FileNotFound { message, path: path.to_string_lossy().into_owned() },
            Color::Io(error) => Error::Io(error),
            Color::Argument(message) => Error::argument(message, ""),
            Color::ArgumentOutOfRange(message) => Error::argument_out_of_range(message, ""),
            Color::InvalidOperation(message) => Error::InvalidOperation(message),
            Color::NotSupported(message) => Error::NotSupported(message),
            Color::Overflow => Error::Overflow,
            Color::Cancelled => Error::Cancelled,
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
