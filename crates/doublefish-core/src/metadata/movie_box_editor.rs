//! Port of src/DoubleFish.Core/Metadata/MovieBoxEditor.cs.
//!
//! Produces a new `moov` box that carries the VR180 boxes, from a `moov` box loaded into memory.
//! Pure in-memory work: the file itself is handled by `vr180_metadata_injector`.

use super::box_header::BoxHeader;
use super::{
    box_parser, box_writer, chunk_offset_table, movie_box_navigator, read_u32_be, spherical_video_boxes, visual_sample_entry, Error,
    Result,
};

const SAMPLE_DESCRIPTION_PREFIX_SIZE_BYTES: i32 = 8;

/// Child boxes of the video sample entry that are replaced by the ones we write.
const REPLACED_BOX_TYPES: [&str; 2] = [spherical_video_boxes::STEREO_BOX_TYPE, spherical_video_boxes::SPHERICAL_BOX_TYPE];

/// Returns a copy of `movie_box` in which every sample entry of the first video track ends with
/// one `st3d` and one `sv3d` box (existing ones are replaced, so the result of a second call
/// equals the result of the first).
///
/// Three things are kept consistent:
/// 1. the size of the sample entry and of `stsd`;
/// 2. the size of every enclosing box (`stbl`, `minf`, `mdia`, `trak`, `moov`);
/// 3. the chunk offsets of every track: a chunk stored AFTER the `moov` box in the file
///    ("faststart" layout) moves by the number of bytes `moov` grew, a chunk stored before it
///    does not move.
///
/// * `movie_box`: exactly the bytes of the `moov` box. Not modified.
/// * `movie_box_file_offset`: position of the `moov` box in the file. Chunk offsets at or past
///   the END of the box (this position plus its length) point at data behind `moov` and are
///   shifted.
///
/// [`Error::InvalidData`]: the box tree is malformed or has no video track.
/// [`Error::NotSupported`]: the movie is fragmented, compressed, or a 32-bit offset would overflow.
pub(crate) fn add_vr180_boxes(movie_box: &[u8], movie_box_file_offset: i64) -> Result<Vec<u8>> {
    add_spherical_boxes(movie_box, movie_box_file_offset, &spherical_video_boxes::build_vr180_side_by_side_boxes(), false)
}

/// [`add_vr180_boxes`] with the given boxes, and with the Spherical Video V1 `uuid` box of a
/// packed stereo 360° movie when `include_stereo_360_v1` is set (an old one is dropped either way).
pub(crate) fn add_spherical_boxes(
    movie_box: &[u8],
    movie_box_file_offset: i64,
    boxes: &[u8],
    include_stereo_360_v1: bool,
) -> Result<Vec<u8>> {
    movie_box_navigator::throw_if_unsupported(movie_box)?;
    let result = tag_video_sample_entries(movie_box, boxes)?;
    let mut result = replace_spherical_v1_box(result, include_stereo_360_v1)?;

    // Use the net change in movie size for all chunk offsets, even when a
    // replacement grows one box and shrinks another.
    let delta_bytes = result.len() as i64 - movie_box.len() as i64;
    if delta_bytes != 0 {
        for chunk_offset_box in movie_box_navigator::find_chunk_offset_boxes(&result)? {
            chunk_offset_table::shift_offsets(
                &mut result,
                chunk_offset_box,
                movie_box_file_offset.wrapping_add(movie_box.len() as i64),
                delta_bytes,
            )?;
        }
    }

    Ok(result)
}

/// Update the video sample entries and their enclosing box sizes. The caller owns any
/// file-level offset adjustments needed for its particular MP4 layout.
pub(super) fn tag_video_sample_entries(movie_box: &[u8], boxes: &[u8]) -> Result<Vec<u8>> {
    let location = movie_box_navigator::find_first_video_sample_description(movie_box)?;
    let description = location.sample_description_box;
    let tagged = add_spherical_boxes_to_sample_description(box_parser::slice_box(movie_box, description), boxes)?;
    replace_box(movie_box, description, &tagged, &location.ancestors)
}

fn replace_spherical_v1_box(movie_box: Vec<u8>, include_stereo_360_v1: bool) -> Result<Vec<u8>> {
    let location = movie_box_navigator::find_first_video_sample_description(&movie_box)?;
    let track = location.ancestors[1];
    let children = box_parser::read_children(&movie_box, track)?;
    let kept_children: Vec<BoxHeader> = children
        .iter()
        .copied()
        .filter(|&child| {
            child.box_type != spherical_video_boxes::USER_TYPE_BOX
                || !spherical_video_boxes::is_spherical_v1(box_parser::slice_payload(&movie_box, child))
        })
        .collect();
    if !include_stereo_360_v1 && kept_children.len() == children.len() {
        return Ok(movie_box);
    }

    let mut replacement = Vec::new();
    replacement.extend_from_slice(&movie_box[track.offset as usize..track.payload_offset() as usize]);
    for child in kept_children {
        let mut child_bytes = box_parser::slice_box(&movie_box, child);
        if include_stereo_360_v1 && read_u32_be(child_bytes) == box_parser::SIZE_FIELD_MEANING_TO_END_OF_CONTAINER {
            replacement.extend_from_slice(&(child.total_size_bytes as u32).to_be_bytes());
            child_bytes = &child_bytes[size_of::<u32>()..];
        }

        replacement.extend_from_slice(child_bytes);
    }

    // Write the UUID after the normal track metadata so readers can interpret
    // the XML using the video sample entry's coded size.
    if include_stereo_360_v1 {
        let description = location.sample_description_box;
        let entry_offset = description.payload_offset() + i64::from(SAMPLE_DESCRIPTION_PREFIX_SIZE_BYTES);
        let entry = box_parser::parse_header(&movie_box[entry_offset as usize..], entry_offset, description.end_offset())?;
        let (width, height) = visual_sample_entry::read_coded_size(&movie_box, entry)?;
        replacement.extend_from_slice(&spherical_video_boxes::build_stereo_360_v1_box(width, height));
    }

    let delta_bytes = replacement.len() as i64 - track.total_size_bytes;
    box_writer::add_to_box_size(&mut replacement, 0, delta_bytes)?;
    replace_box(&movie_box, track, &replacement, &[location.ancestors[0]])
}

fn replace_box(movie_box: &[u8], old_box: BoxHeader, replacement: &[u8], ancestors: &[BoxHeader]) -> Result<Vec<u8>> {
    let delta_bytes = replacement.len() as i64 - old_box.total_size_bytes;
    let mut result = Vec::with_capacity((movie_box.len() as i64 + delta_bytes) as usize);
    result.extend_from_slice(&movie_box[..old_box.offset as usize]);
    result.extend_from_slice(replacement);
    result.extend_from_slice(&movie_box[old_box.end_offset() as usize..]);
    for ancestor in ancestors {
        box_writer::add_to_box_size(&mut result, ancestor.offset, delta_bytes)?;
    }

    Ok(result)
}

/// Rebuilds an `stsd` box with the VR180 boxes in each of its sample entries. Payload of `stsd`:
/// version and flags (4 bytes), entry count (uint32), then the sample entries, each a box. A
/// video track nearly always has exactly one entry.
///
/// `sample_description_box` is exactly the bytes of the `stsd` box, header first.
pub(crate) fn add_vr180_boxes_to_sample_description(sample_description_box: &[u8]) -> Result<Vec<u8>> {
    add_spherical_boxes_to_sample_description(sample_description_box, &spherical_video_boxes::build_vr180_side_by_side_boxes())
}

fn add_spherical_boxes_to_sample_description(sample_description_box: &[u8], boxes: &[u8]) -> Result<Vec<u8>> {
    let sample_description = box_parser::parse_header(sample_description_box, 0, sample_description_box.len() as i64)?;
    if sample_description.payload_size_bytes() < i64::from(SAMPLE_DESCRIPTION_PREFIX_SIZE_BYTES) {
        return Err(Error::InvalidData("The 'stsd' box of the video track is truncated.".to_string()));
    }

    let first_entry_offset = sample_description.payload_offset() + i64::from(SAMPLE_DESCRIPTION_PREFIX_SIZE_BYTES);
    let entries = box_parser::read_boxes(sample_description_box, first_entry_offset, sample_description.end_offset())?;
    let declared_entry_count = read_u32_be(&sample_description_box[sample_description.payload_offset() as usize + 4..]);
    if entries.is_empty() || entries.len() as i64 != i64::from(declared_entry_count) {
        return Err(Error::InvalidData(format!(
            "The 'stsd' box of the video track declares {declared_entry_count} sample entries but holds {}.",
            entries.len()
        )));
    }

    let mut rebuilt_box = Vec::new();
    rebuilt_box.extend_from_slice(&sample_description_box[..first_entry_offset as usize]);
    for entry in entries {
        rebuilt_box.extend_from_slice(&visual_sample_entry::replace_child_boxes(
            box_parser::slice_box(sample_description_box, entry),
            &REPLACED_BOX_TYPES,
            boxes,
        )?);
    }

    let delta_bytes = rebuilt_box.len() as i64 - sample_description_box.len() as i64;
    box_writer::add_to_box_size(&mut rebuilt_box, 0, delta_bytes)?;
    Ok(rebuilt_box)
}
