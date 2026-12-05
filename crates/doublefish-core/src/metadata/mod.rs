//! Port of `src/DoubleFish.Core/Metadata`: the MP4/MOV box parser and writer, the VR180
//! (Spherical Video V2) metadata injector and reader, the DPX header writer, PCM tail trimming
//! and the timecode track expansion.
//!
//! One file per C# file. A C# static class is a module of free functions here.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub(crate) mod box_header;
pub(crate) mod box_parser;
pub(crate) mod box_writer;
pub(crate) mod chunk_offset_table;
pub(crate) mod dpx_metadata_writer;
pub(crate) mod dpx_wave_audio;
pub(crate) mod frame_timecode_writer;
pub(crate) mod jpeg_still_metadata;
pub(crate) mod movie_audio_presentation;
pub(crate) mod movie_box_editor;
pub(crate) mod movie_box_navigator;
pub(crate) mod movie_file_layout;
pub(crate) mod movie_frame_metadata_track;
pub(crate) mod pcm_movie_tail;
pub(crate) mod spherical_video_boxes;
pub mod spherical_video_metadata;
// Reads the source Exif block through `calibration::tiff_reader`, so it needs that module.
#[cfg(feature = "calibration")]
pub(crate) mod still_exif_writer;
pub(crate) mod visual_sample_entry;
pub(crate) mod vr180_metadata_injector;
pub mod vr180_metadata_reader;
pub use vr180_metadata_injector::read_vr180_stream_init;

#[cfg(test)]
mod tests;

/// What can go wrong in this module: one case per .NET exception type the C# throws.
#[derive(Debug)]
pub enum Error {
    /// `InvalidDataException`: the file or box tree is malformed.
    InvalidData(String),
    /// `NotSupportedException`: a well-formed file that this code refuses to change.
    NotSupported(String),
    /// `FileNotFoundException`.
    FileNotFound {
        /// The exception message.
        message: String,
        /// `FileNotFoundException.FileName`.
        path: PathBuf,
    },
    /// `EndOfStreamException`: a file ended before the bytes that were asked for.
    EndOfStream(String),
    /// `IOException` and the other exceptions of the file system.
    Io(std::io::Error),
    /// `ArgumentException`.
    Argument(String),
    /// `ArgumentOutOfRangeException`.
    ArgumentOutOfRange(String),
    /// `OverflowException` from a C# `checked(...)` conversion or sum.
    Overflow,
    /// `OperationCanceledException` from `CancellationToken.ThrowIfCancellationRequested`.
    Cancelled,
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::InvalidData(message)
            | Error::NotSupported(message)
            | Error::FileNotFound { message, .. }
            | Error::EndOfStream(message)
            | Error::Argument(message)
            | Error::ArgumentOutOfRange(message) => formatter.write_str(message),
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

/// Result of the functions of this module.
pub type Result<T> = std::result::Result<T, Error>;

/// `CancellationToken.ThrowIfCancellationRequested`.
fn throw_if_cancellation_requested(cancellation_token: &crate::CancellationToken) -> Result<()> {
    if cancellation_token.is_cancellation_requested() {
        Err(Error::Cancelled)
    } else {
        Ok(())
    }
}

/// `Stream.ReadExactly`: fills the whole buffer, or fails with [`Error::EndOfStream`] when the
/// stream ends first.
fn read_exactly<R: Read + ?Sized>(stream: &mut R, buffer: &mut [u8]) -> Result<()> {
    stream.read_exact(buffer).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::EndOfStream("Unable to read beyond the end of the stream.".to_string())
        } else {
            Error::Io(error)
        }
    })
}

/// `Stream.Length`. Leaves the position at the end of the stream; every caller sets the position
/// before it reads or writes.
fn stream_length<S: Seek + ?Sized>(stream: &mut S) -> Result<i64> {
    let length = stream.seek(SeekFrom::End(0))?;
    i64::try_from(length).map_err(|_| Error::Overflow)
}

/// `Stream.Position = position`. A negative position fails like .NET's `ArgumentOutOfRangeException`.
fn set_position<S: Seek + ?Sized>(stream: &mut S, position: i64) -> Result<()> {
    let position = u64::try_from(position)
        .map_err(|_| Error::ArgumentOutOfRange("Non-negative number required. (Parameter 'value')".to_string()))?;
    stream.seek(SeekFrom::Start(position))?;
    Ok(())
}

/// `FileStream.SetLength`.
fn set_length(file: &File, length: i64) -> Result<()> {
    let length = u64::try_from(length)
        .map_err(|_| Error::ArgumentOutOfRange("Non-negative number required. (Parameter 'value')".to_string()))?;
    file.set_len(length)?;
    Ok(())
}

/// `File.OpenRead`: a missing file is [`Error::FileNotFound`], like .NET's `FileNotFoundException`.
fn open_for_reading(path: &Path) -> Result<File> {
    File::open(path).map_err(|error| file_open_error(error, path))
}

/// `new FileStream(path, FileMode.Open, FileAccess.ReadWrite, FileShare.None)`: no other program
/// may open the file while it is being rewritten. Only Windows can refuse the others; elsewhere
/// .NET takes an advisory lock that other programs are free to ignore, so nothing is done there.
fn open_for_rewriting(path: &Path) -> Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true).write(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        options.share_mode(0);
    }

    options.open(path).map_err(|error| file_open_error(error, path))
}

fn file_open_error(error: std::io::Error, path: &Path) -> Error {
    if error.kind() == std::io::ErrorKind::NotFound && path.parent().is_none_or(|folder| folder.as_os_str().is_empty() || folder.is_dir()) {
        let full_path = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        Error::FileNotFound { message: format!("Could not find file '{}'.", full_path.display()), path: full_path }
    } else {
        Error::Io(error)
    }
}

/// `Encoding.Latin1.GetString`: every byte is the character with the same number.
fn latin1_string(bytes: &[u8]) -> String {
    bytes.iter().map(|&byte| char::from(byte)).collect()
}

// `System.Buffers.Binary.BinaryPrimitives`: each reads or writes at the start of the given slice.
// Like the C#, they fail (here: panic) when the slice is too short; callers check lengths first.

fn read_u16_be(bytes: &[u8]) -> u16 {
    u16::from_be_bytes([bytes[0], bytes[1]])
}

fn read_i16_be(bytes: &[u8]) -> i16 {
    i16::from_be_bytes([bytes[0], bytes[1]])
}

fn read_u32_be(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn read_i32_be(bytes: &[u8]) -> i32 {
    read_u32_be(bytes) as i32
}

fn read_u64_be(bytes: &[u8]) -> u64 {
    u64::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7]])
}

fn read_i64_be(bytes: &[u8]) -> i64 {
    read_u64_be(bytes) as i64
}

fn read_u16_le(bytes: &[u8]) -> u16 {
    u16::from_le_bytes([bytes[0], bytes[1]])
}

fn read_u32_le(bytes: &[u8]) -> u32 {
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn write_u32_be(bytes: &mut [u8], value: u32) {
    bytes[..4].copy_from_slice(&value.to_be_bytes());
}

fn write_u64_be(bytes: &mut [u8], value: u64) {
    bytes[..8].copy_from_slice(&value.to_be_bytes());
}

fn write_u32_le(bytes: &mut [u8], value: u32) {
    bytes[..4].copy_from_slice(&value.to_le_bytes());
}
