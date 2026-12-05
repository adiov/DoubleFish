//! Port of src/DoubleFish.Core/Metadata/BoxWriter.cs.
//!
//! Builds small boxes in memory and adjusts the size field of existing ones.

use super::box_parser;
use super::{read_u32_be, read_u64_be, write_u32_be, write_u64_be, Error, Result};

/// Builds a box with a compact 8-byte header whose payload is the given parts joined in order.
/// Parts can be raw fields or already built child boxes.
///
/// * `box_type`: four character code (Latin-1).
/// * `payload_parts`: payload pieces, concatenated.
///
/// [`Error::Argument`] when the type is not exactly four characters.
pub(crate) fn build_box(box_type: &str, payload_parts: &[&[u8]]) -> Result<Vec<u8>> {
    // `string.Length` counts UTF-16 code units.
    if box_type.encode_utf16().count() != 4 {
        return Err(Error::Argument("A box type is exactly four characters. (Parameter 'type')".to_string()));
    }

    let mut total_size_bytes = box_parser::COMPACT_HEADER_SIZE_BYTES as usize;
    for part in payload_parts {
        total_size_bytes += part.len();
    }

    let mut built = Vec::with_capacity(total_size_bytes);
    built.extend_from_slice(&(total_size_bytes as u32).to_be_bytes());

    // `Encoding.Latin1.GetBytes`: a character outside Latin-1 becomes a question mark.
    built.extend(box_type.encode_utf16().map(|unit| u8::try_from(unit).unwrap_or(b'?')));

    for part in payload_parts {
        built.extend_from_slice(part);
    }

    Ok(built)
}

/// Adds `delta_bytes` to the size stored in the box header at `header_offset`. Used on every
/// ancestor of a box that grew or shrank. A size field of 0 ("runs to the end of the container")
/// is left alone: such a box follows its container automatically.
///
/// [`Error::NotSupported`] when the new size does not fit the 32-bit size field.
pub(crate) fn add_to_box_size(buffer: &mut [u8], header_offset: i64, delta_bytes: i64) -> Result<()> {
    let header = &mut buffer[header_offset as usize..];
    let size_field = read_u32_be(header);

    if size_field == box_parser::SIZE_FIELD_MEANING_TO_END_OF_CONTAINER {
        return Ok(());
    }

    if size_field == box_parser::SIZE_FIELD_MEANING_LARGE_SIZE {
        let large_size_field = &mut header[8..16];
        let large_size = read_u64_be(large_size_field);
        write_u64_be(large_size_field, (large_size as i64).wrapping_add(delta_bytes) as u64);
        return Ok(());
    }

    let new_size = i64::from(size_field).wrapping_add(delta_bytes);
    if new_size > i64::from(u32::MAX) || new_size < i64::from(box_parser::COMPACT_HEADER_SIZE_BYTES) {
        return Err(Error::NotSupported(
            "A box would no longer fit its 32-bit size field after adding the VR180 metadata.".to_string(),
        ));
    }

    write_u32_be(header, new_size as u32);
    Ok(())
}
