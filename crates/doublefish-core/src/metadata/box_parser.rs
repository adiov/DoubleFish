//! Port of src/DoubleFish.Core/Metadata/BoxParser.cs.
//!
//! Reads box headers, either straight from a file (top-level boxes, where the payload may be many
//! gigabytes and must not be loaded) or from a byte buffer that holds one fully loaded box such as
//! `moov`. Parsing is strict: a size that does not fit its container is [`Error::InvalidData`],
//! because writing into a file we have misread would corrupt it.

use std::io::{Read, Seek};

use super::box_header::{BoxHeader, FourCharacterCode};
use super::{read_u32_be, read_u64_be, set_position, stream_length, Error, Result};

/// Size of the usual header: 32-bit size + four character type.
pub(crate) const COMPACT_HEADER_SIZE_BYTES: i32 = 8;

/// Size of a header that carries a 64-bit "largesize" after the type.
pub(crate) const LARGE_HEADER_SIZE_BYTES: i32 = 16;

/// Value of the 32-bit size field that means "the real size is in the 64-bit field".
pub(crate) const SIZE_FIELD_MEANING_LARGE_SIZE: u32 = 1;

/// Value of the 32-bit size field that means "this box runs to the end of its container".
pub(crate) const SIZE_FIELD_MEANING_TO_END_OF_CONTAINER: u32 = 0;

/// Decodes one box header.
///
/// * `header_bytes`: the first bytes of the box: at least 8, and 16 when the box uses a largesize.
/// * `offset`: position of the box in its file or buffer; stored in the result.
/// * `container_end_offset`: position just past the enclosing container (or the file length); the
///   box must end at or before it.
///
/// [`Error::InvalidData`] when the header is truncated or its size does not fit the container.
pub(crate) fn parse_header(header_bytes: &[u8], offset: i64, container_end_offset: i64) -> Result<BoxHeader> {
    let available_bytes = container_end_offset.wrapping_sub(offset);
    if available_bytes < i64::from(COMPACT_HEADER_SIZE_BYTES) || header_bytes.len() < COMPACT_HEADER_SIZE_BYTES as usize {
        return Err(Error::InvalidData(format!(
            "Truncated box header at offset {offset}: fewer than {COMPACT_HEADER_SIZE_BYTES} bytes remain."
        )));
    }

    let size_field = read_u32_be(header_bytes);
    let box_type = FourCharacterCode::from_bytes(&header_bytes[4..8]);

    let mut header_size_bytes = COMPACT_HEADER_SIZE_BYTES;
    let total_size_bytes = if size_field == SIZE_FIELD_MEANING_LARGE_SIZE {
        if available_bytes < i64::from(LARGE_HEADER_SIZE_BYTES) || header_bytes.len() < LARGE_HEADER_SIZE_BYTES as usize {
            return Err(Error::InvalidData(format!("Truncated 64-bit box header for '{box_type}' at offset {offset}.")));
        }

        header_size_bytes = LARGE_HEADER_SIZE_BYTES;
        let large_size = read_u64_be(&header_bytes[8..16]);
        i64::try_from(large_size)
            .map_err(|_| Error::InvalidData(format!("Box '{box_type}' at offset {offset} declares an impossible size.")))?
    } else if size_field == SIZE_FIELD_MEANING_TO_END_OF_CONTAINER {
        available_bytes
    } else {
        i64::from(size_field)
    };

    if total_size_bytes < i64::from(header_size_bytes) || total_size_bytes > available_bytes {
        return Err(Error::InvalidData(format!(
            "Box '{box_type}' at offset {offset} declares {total_size_bytes} bytes but its container has {available_bytes} bytes left."
        )));
    }

    Ok(BoxHeader { box_type, offset, header_size_bytes, total_size_bytes })
}

/// Lists the top-level boxes of a file by reading only their headers and seeking over the
/// payloads. `file` is a seekable stream positioned anywhere; its position is changed.
///
/// [`Error::InvalidData`] when the stream is not a well-formed sequence of boxes.
pub(crate) fn read_top_level_boxes<S: Read + Seek + ?Sized>(file: &mut S) -> Result<Vec<BoxHeader>> {
    let mut boxes = Vec::new();
    let file_length = stream_length(file)?;
    let mut header_bytes = [0_u8; LARGE_HEADER_SIZE_BYTES as usize];

    let mut offset = 0_i64;
    while offset < file_length {
        set_position(file, offset)?;

        // `Stream.ReadAtLeast(..., throwOnEndOfStream: false)`: as many of the 16 bytes as the file has.
        let mut bytes_read = 0;
        while bytes_read < header_bytes.len() {
            match file.read(&mut header_bytes[bytes_read..]) {
                Ok(0) => break,
                Ok(count) => bytes_read += count,
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(Error::Io(error)),
            }
        }

        let header = parse_header(&header_bytes[..bytes_read], offset, file_length)?;
        boxes.push(header);
        offset = header.end_offset();
    }

    Ok(boxes)
}

/// Lists the boxes stored back to back in `buffer` between two positions. They must fill that
/// range exactly. Header offsets in the result index into `buffer`.
pub(crate) fn read_boxes(buffer: &[u8], start_offset: i64, end_offset: i64) -> Result<Vec<BoxHeader>> {
    if start_offset < 0 || end_offset > buffer.len() as i64 || start_offset > end_offset {
        return Err(Error::InvalidData("A box range lies outside the data that was read.".to_string()));
    }

    let mut boxes = Vec::new();
    let mut offset = start_offset;
    while offset < end_offset {
        let header_bytes_available = i64::from(LARGE_HEADER_SIZE_BYTES).min(end_offset - offset) as usize;
        let start = offset as usize;
        let header = parse_header(&buffer[start..start + header_bytes_available], offset, end_offset)?;
        boxes.push(header);
        offset = header.end_offset();
    }

    Ok(boxes)
}

/// Lists the boxes directly inside a pure container box such as `moov` or `trak`.
pub(crate) fn read_children(buffer: &[u8], container: BoxHeader) -> Result<Vec<BoxHeader>> {
    read_boxes(buffer, container.payload_offset(), container.end_offset())
}

/// Returns the first direct child of `container` with the given type, or `None`.
pub(crate) fn find_child(buffer: &[u8], container: BoxHeader, box_type: &str) -> Result<Option<BoxHeader>> {
    Ok(read_children(buffer, container)?.into_iter().find(|child| child.box_type == box_type))
}

/// The bytes of a box (header included) as a slice of the buffer it was parsed from.
///
/// # Panics
/// When the header does not lie inside `buffer` (the C# throws `ArgumentOutOfRangeException`);
/// a header parsed from this buffer always does.
pub(crate) fn slice_box(buffer: &[u8], header: BoxHeader) -> &[u8] {
    &buffer[header.offset as usize..header.end_offset() as usize]
}

/// The payload bytes of a box as a slice of the buffer it was parsed from.
///
/// # Panics
/// Like [`slice_box`].
pub(crate) fn slice_payload(buffer: &[u8], header: BoxHeader) -> &[u8] {
    &buffer[header.payload_offset() as usize..header.end_offset() as usize]
}
