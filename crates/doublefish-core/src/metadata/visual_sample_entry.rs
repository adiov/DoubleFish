//! Port of src/DoubleFish.Core/Metadata/VisualSampleEntry.cs.
//!
//! Reads and edits one video sample entry: the box inside `stsd` that describes how the video is
//! coded (`avc1`, `hvc1`, `hev1`, `apch`, ...). After its header every such box has the same 78
//! bytes of fixed fields (data reference index, width, height, resolution, compressor name,
//! depth, colour table id), and after those a list of child boxes such as `avcC`, `hvcC`, `colr`,
//! `pasp`. Canon RAW entries add two 16-bit flags before that list. The Spherical Video V2 boxes
//! go into the child list.

use super::box_header::BoxHeader;
use super::{box_parser, box_writer, read_i16_be, read_u16_be, read_u32_be, Error, Result};

/// Size of the standard fields after the box header. This includes 8 bytes common to all sample
/// entries and 70 bytes of video fields.
pub(crate) const FIXED_FIELDS_SIZE_BYTES: i32 = 78;

const CRX_VISUAL_EXTENSION_SIZE_BYTES: i32 = 4;

/// The coded width and height of a video sample entry inside `buffer`.
pub(crate) fn read_coded_size(buffer: &[u8], entry: BoxHeader) -> Result<(i32, i32)> {
    let payload = box_parser::slice_payload(buffer, entry);
    if payload.len() < FIXED_FIELDS_SIZE_BYTES as usize {
        return Err(Error::InvalidData("The video sample entry is too short to contain a coded size.".to_string()));
    }

    Ok((i32::from(read_u16_be(&payload[24..])), i32::from(read_u16_be(&payload[26..]))))
}

/// Lists the child boxes of a video sample entry.
///
/// `entry_box` is exactly the bytes of the sample entry, header first. Offsets in the result
/// index into it. The second value (the C# `out int trailingBytesOffset`) is the position just
/// past the last child box. QuickTime writers may leave up to 7 zero bytes there (a 4-byte
/// "terminator atom" is common); new boxes must be inserted before them, not after.
///
/// [`Error::InvalidData`]: the entry is too short or its child list is malformed.
/// [`Error::NotSupported`]: the entry uses a QuickTime feature this code does not understand.
pub(crate) fn read_child_boxes(entry_box: &[u8]) -> Result<(Vec<BoxHeader>, i32)> {
    let entry = box_parser::parse_header(entry_box, 0, entry_box.len() as i64)?;
    let first_child_offset = get_first_child_offset(entry);
    if first_child_offset > entry.end_offset() {
        return Err(Error::InvalidData(format!(
            "The video sample entry '{}' is shorter than its required fixed fields.",
            entry.box_type
        )));
    }

    // The last fixed field is the QuickTime colour table id: -1 means "no
    // table" (MP4 always stores -1), 0 means a colour table is embedded
    // right here, before the child boxes. Only old palettised QuickTime
    // files do that.
    let color_table_offset = (entry.payload_offset() as i32 + FIXED_FIELDS_SIZE_BYTES) as usize - size_of::<i16>();
    let color_table_id = read_i16_be(&entry_box[color_table_offset..color_table_offset + size_of::<i16>()]);
    if color_table_id == 0 {
        return Err(Error::NotSupported(format!(
            "The video sample entry '{}' embeds a QuickTime colour table, which is not supported.",
            entry.box_type
        )));
    }

    let end_offset = entry.end_offset();
    let mut children = Vec::new();
    let mut offset = first_child_offset;
    while end_offset - offset >= i64::from(box_parser::COMPACT_HEADER_SIZE_BYTES) {
        let rest = &entry_box[offset as usize..end_offset as usize];
        if read_u32_be(rest) == box_parser::SIZE_FIELD_MEANING_TO_END_OF_CONTAINER {
            if rest.iter().all(|&byte| byte == 0) {
                break; // zero padding, checked below
            }

            return Err(Error::NotSupported(format!(
                "A child box of the video sample entry '{}' has no explicit size, so nothing can be added after it.",
                entry.box_type
            )));
        }

        let child = box_parser::parse_header(rest, offset, end_offset)?;
        children.push(child);
        offset = child.end_offset();
    }

    let trailing_bytes = &entry_box[offset as usize..end_offset as usize];
    if trailing_bytes.iter().any(|&byte| byte != 0) {
        return Err(Error::InvalidData(format!(
            "The video sample entry '{}' ends with bytes that are neither a box nor zero padding.",
            entry.box_type
        )));
    }

    Ok((children, offset as i32))
}

/// Returns a copy of a video sample entry in which every child box whose type is in
/// `types_to_remove` is dropped and `boxes_to_append` is added after the remaining children. The
/// size in the entry header is updated. Removing first is what makes injecting twice give the
/// same bytes as injecting once.
///
/// * `entry_box`: exactly the bytes of the sample entry, header first.
/// * `types_to_remove`: types of child boxes to drop.
/// * `boxes_to_append`: complete boxes, back to back, to add as the last children.
pub(crate) fn replace_child_boxes(entry_box: &[u8], types_to_remove: &[&str], boxes_to_append: &[u8]) -> Result<Vec<u8>> {
    let (children, trailing_bytes_offset) = read_child_boxes(entry_box)?;
    let entry = box_parser::parse_header(entry_box, 0, entry_box.len() as i64)?;
    let first_child_offset = get_first_child_offset(entry) as usize;

    let mut rebuilt_entry = Vec::with_capacity(entry_box.len() + boxes_to_append.len());
    rebuilt_entry.extend_from_slice(&entry_box[..first_child_offset]);
    for child in children {
        if !types_to_remove.iter().any(|&box_type| child.box_type == box_type) {
            rebuilt_entry.extend_from_slice(box_parser::slice_box(entry_box, child));
        }
    }

    rebuilt_entry.extend_from_slice(boxes_to_append);
    rebuilt_entry.extend_from_slice(&entry_box[trailing_bytes_offset as usize..]);

    let delta_bytes = rebuilt_entry.len() as i64 - entry_box.len() as i64;
    box_writer::add_to_box_size(&mut rebuilt_entry, 0, delta_bytes)?;
    Ok(rebuilt_entry)
}

fn get_first_child_offset(entry: BoxHeader) -> i64 {
    entry.payload_offset()
        + i64::from(FIXED_FIELDS_SIZE_BYTES)
        + if entry.box_type == "CRAW" { i64::from(CRX_VISUAL_EXTENSION_SIZE_BYTES) } else { 0 }
}
