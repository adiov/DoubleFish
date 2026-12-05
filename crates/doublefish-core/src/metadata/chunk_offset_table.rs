//! Port of src/DoubleFish.Core/Metadata/ChunkOffsetTable.cs.
//!
//! Edits a chunk offset table. Samples (frames, audio packets) are stored in runs called chunks,
//! and the table lists the ABSOLUTE FILE POSITION of every chunk. Payload of both variants:
//! version and flags (4 bytes), entry count (uint32), then one offset per chunk: uint32 in `stco`,
//! uint64 in `co64`.

use super::box_header::BoxHeader;
use super::{read_u32_be, read_u64_be, write_u32_be, write_u64_be, Error, Result};

/// Type of the table with 32-bit offsets.
pub(crate) const OFFSETS_32_BOX_TYPE: &str = "stco";

/// Type of the table with 64-bit offsets.
pub(crate) const OFFSETS_64_BOX_TYPE: &str = "co64";

/// Adds `delta_bytes` to every chunk offset that points at or beyond `first_moved_file_offset`,
/// i.e. to every chunk that sits after the place where the file grew. Chunks before that place
/// did not move and are left alone.
///
/// * `buffer`: buffer that holds the table box.
/// * `table`: header of a `stco` or `co64` box inside `buffer`.
/// * `first_moved_file_offset`: file position from which on all data moves.
/// * `delta_bytes`: how far that data moves; negative when the file shrinks.
///
/// [`Error::NotSupported`] when a shifted offset no longer fits the 32 bits of an `stco` entry;
/// [`Error::InvalidData`] when the table is shorter than its entry count says.
pub(crate) fn shift_offsets(buffer: &mut [u8], table: BoxHeader, first_moved_file_offset: i64, delta_bytes: i64) -> Result<()> {
    let is_64_bit = table.box_type == OFFSETS_64_BOX_TYPE;
    let entry_size_bytes: usize = if is_64_bit { 8 } else { 4 };

    let payload = &mut buffer[table.payload_offset() as usize..table.end_offset() as usize];
    if payload.len() < 8 {
        return Err(Error::InvalidData(format!("The '{}' chunk offset table is truncated.", table.box_type)));
    }

    let entry_count = read_u32_be(&payload[4..8]);
    let entries = &mut payload[8..];
    if i64::from(entry_count) * entry_size_bytes as i64 > entries.len() as i64 {
        return Err(Error::InvalidData(format!(
            "The '{}' chunk offset table declares {entry_count} entries but is too short to hold them.",
            table.box_type
        )));
    }

    for index in 0..entry_count as usize {
        let entry = &mut entries[index * entry_size_bytes..(index + 1) * entry_size_bytes];
        let chunk_file_offset = if is_64_bit { read_u64_be(entry) as i64 } else { i64::from(read_u32_be(entry)) };

        if chunk_file_offset < first_moved_file_offset {
            continue;
        }

        let shifted_offset = chunk_file_offset.wrapping_add(delta_bytes);
        if is_64_bit {
            write_u64_be(entry, shifted_offset as u64);
        } else if shifted_offset > i64::from(u32::MAX) {
            return Err(Error::NotSupported(
                "Adding the VR180 metadata would push media data past the 4 GB limit of this file's 32-bit chunk offset table ('stco'). \
                 Write the file with its index at the end (no 'faststart') and add the metadata before any faststart step."
                    .to_string(),
            ));
        } else {
            write_u32_be(entry, shifted_offset as u32);
        }
    }

    Ok(())
}
