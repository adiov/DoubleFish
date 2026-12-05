//! Port of src/DoubleFish.Core/Calibration/JpegExifLocator.cs.
//!
//! Finds the Exif metadata inside a JPEG picture.
//!
//! A JPEG file is a list of segments. Each starts with the byte FF and a marker byte; most are
//! followed by a two-byte big-endian length that counts itself but not the marker. Exif data sits
//! in an "APP1" segment whose content starts with the six bytes `Exif\0\0`, followed by
//! TIFF-structured data (see `tiff_reader`). The search stops at the first segment of picture data.

use std::io::{Read, Seek, SeekFrom};

use super::{Error, Result};
use crate::CancellationToken;

/// Every marker starts with this byte.
const MARKER_PREFIX: u8 = 0xFF;

/// Second byte of the "start of image" marker that opens every JPEG.
const START_OF_IMAGE: u8 = 0xD8;

/// Second byte of the "end of image" marker.
const END_OF_IMAGE: u8 = 0xD9;

/// Second byte of the "start of scan" marker: compressed picture data follows.
const START_OF_SCAN: u8 = 0xDA;

/// Second byte of the application segment that carries Exif.
const APP1: u8 = 0xE1;

/// Size of the length field at the start of a segment (it counts itself).
const SEGMENT_LENGTH_FIELD_SIZE_BYTES: usize = 2;

/// What an Exif APP1 segment starts with.
const EXIF_IDENTIFIER: &[u8] = b"Exif\0\0";

/// True when the bytes open with the JPEG start marker.
pub(crate) fn starts_with_jpeg(header: &[u8]) -> bool {
    header.len() >= 2 && header[0] == MARKER_PREFIX && header[1] == START_OF_IMAGE
}

/// Reads only the Exif segment of a standalone JPEG, after its start marker.
///
/// `header_limit` is `long.MaxValue` by default in the C#. The result is empty when no Exif
/// segment is found (the C# returns `default`).
pub(crate) fn read_exif_after_start<S: Read + Seek + ?Sized>(
    jpeg: &mut S,
    cancellation_token: &CancellationToken,
    header_limit: i64,
) -> Result<Vec<u8>> {
    throw_if_cancellation_requested(cancellation_token)?;
    let header_end = stream_length(jpeg)?.min(header_limit);
    let mut marker_bytes = [0_u8; 2];
    while position(jpeg)? <= header_end - marker_bytes.len() as i64
        && read_at_least(jpeg, &mut marker_bytes, cancellation_token)? == marker_bytes.len()
        && marker_bytes[0] == MARKER_PREFIX
    {
        let mut marker = marker_bytes[1];
        while marker == MARKER_PREFIX {
            if position(jpeg)? >= header_end || read_at_least(jpeg, &mut marker_bytes[..1], cancellation_token)? == 0 {
                return Ok(Vec::new());
            }

            marker = marker_bytes[0];
        }

        if marker == START_OF_SCAN
            || marker == END_OF_IMAGE
            || position(jpeg)? > header_end - SEGMENT_LENGTH_FIELD_SIZE_BYTES as i64
            || read_at_least(jpeg, &mut marker_bytes, cancellation_token)? < SEGMENT_LENGTH_FIELD_SIZE_BYTES
        {
            break;
        }

        let content_length = i32::from(u16::from_be_bytes(marker_bytes)) - SEGMENT_LENGTH_FIELD_SIZE_BYTES as i32;
        if content_length < 0 || i64::from(content_length) > header_end - position(jpeg)? {
            break;
        }

        if marker != APP1 {
            jpeg.seek(SeekFrom::Current(i64::from(content_length)))?;
            continue;
        }

        let mut segment = vec![0_u8; content_length as usize];
        if read_at_least(jpeg, &mut segment, cancellation_token)? < segment.len() {
            break;
        }

        if segment.starts_with(EXIF_IDENTIFIER) {
            segment.drain(..EXIF_IDENTIFIER.len());
            return Ok(segment);
        }
    }

    Ok(Vec::new())
}

/// Returns the TIFF-structured Exif data of a JPEG: the Exif data without the `Exif\0\0` prefix;
/// positions inside it count from its first byte.
///
/// `jpeg` is the whole JPEG file. `None` when the bytes are not a JPEG, are damaged, or carry no
/// Exif.
pub(crate) fn try_find_exif(jpeg: &[u8]) -> Option<&[u8]> {
    if !starts_with_jpeg(jpeg) {
        return None;
    }

    let mut position = 2;
    while position + 2 <= jpeg.len() {
        if jpeg[position] != MARKER_PREFIX {
            return None;
        }

        let marker = jpeg[position + 1];
        if marker == MARKER_PREFIX {
            // Fill byte: markers may be preceded by any number of FF bytes.
            position += 1;
            continue;
        }

        if marker == START_OF_SCAN || marker == END_OF_IMAGE {
            return None;
        }

        let length_field_position = position + 2;
        if length_field_position + SEGMENT_LENGTH_FIELD_SIZE_BYTES > jpeg.len() {
            return None;
        }

        let segment_length =
            usize::from(u16::from_be_bytes([jpeg[length_field_position], jpeg[length_field_position + 1]]));
        if segment_length < SEGMENT_LENGTH_FIELD_SIZE_BYTES || length_field_position + segment_length > jpeg.len() {
            return None;
        }

        let content_position = length_field_position + SEGMENT_LENGTH_FIELD_SIZE_BYTES;
        let content_length = segment_length - SEGMENT_LENGTH_FIELD_SIZE_BYTES;
        let content = &jpeg[content_position..content_position + content_length];
        if marker == APP1 && content.starts_with(EXIF_IDENTIFIER) {
            return Some(&content[EXIF_IDENTIFIER.len()..]);
        }

        // The length is at least 2, so the position always moves forward.
        position = length_field_position + segment_length;
    }

    None
}

/// `CancellationToken.ThrowIfCancellationRequested`.
fn throw_if_cancellation_requested(cancellation_token: &CancellationToken) -> Result<()> {
    if cancellation_token.is_cancellation_requested() { Err(Error::Cancelled) } else { Ok(()) }
}

/// `Stream.Length`, leaving the position where it was.
fn stream_length<S: Seek + ?Sized>(stream: &mut S) -> Result<i64> {
    let position = stream.stream_position()?;
    let length = stream.seek(SeekFrom::End(0))?;
    stream.seek(SeekFrom::Start(position))?;
    Ok(length as i64)
}

/// `Stream.Position`.
fn position<S: Seek + ?Sized>(stream: &mut S) -> Result<i64> {
    Ok(stream.stream_position()? as i64)
}

/// `Stream.ReadAtLeastAsync(buffer, buffer.Length, throwOnEndOfStream: false, cancellationToken)`:
/// fills the buffer unless the stream ends first, and returns the number of bytes read.
fn read_at_least<S: Read + ?Sized>(
    stream: &mut S,
    buffer: &mut [u8],
    cancellation_token: &CancellationToken,
) -> Result<usize> {
    throw_if_cancellation_requested(cancellation_token)?;
    let mut bytes_read = 0;
    while bytes_read < buffer.len() {
        match stream.read(&mut buffer[bytes_read..]) {
            Ok(0) => break,
            Ok(count) => bytes_read += count,
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(error) => return Err(Error::Io(error)),
        }
    }

    Ok(bytes_read)
}
