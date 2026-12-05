//! Port of src/DoubleFish.Core/Metadata/Vr180MetadataReader.cs.
//!
//! Reads back the Spherical Video V2 boxes (`st3d`, `sv3d`) of the first video track of an MP4
//! or MOV file. The counterpart of `vr180_metadata_injector`; used by tests and by the
//! command-line "inspect" command.

use std::path::Path;

use super::movie_file_layout::MovieFileLayout;
use super::spherical_video_metadata::SphericalVideoMetadata;
use super::{box_parser, movie_box_navigator, open_for_reading, spherical_video_boxes, visual_sample_entry, Error, Result};

/// Reads the metadata of an MP4 or MOV file. A file without the boxes gives a result whose
/// `stereo_mode_code` is `None` and `has_spherical_box` is false.
///
/// [`Error::FileNotFound`]: the file does not exist. [`Error::InvalidData`]: the file is not a
/// readable MP4/MOV file or has no video track. [`Error::NotSupported`]: the file is fragmented
/// or uses another unsupported layout.
pub fn read(path: &Path) -> Result<SphericalVideoMetadata> {
    let mut file = open_for_reading(path)?;
    let layout = MovieFileLayout::read(&mut file)?;
    read_from_movie_box(&layout.read_movie_box(&mut file)?)
}

/// Reads the metadata from a `moov` box that is already in memory (`movie_box` is exactly its
/// bytes). When the video track has several sample entries the first one is reported.
pub(crate) fn read_from_movie_box(movie_box: &[u8]) -> Result<SphericalVideoMetadata> {
    let location = movie_box_navigator::find_first_video_sample_description(movie_box)?;
    let sample_description = location.sample_description_box;

    // Skip version and flags (4 bytes) and the entry count (4 bytes).
    let first_entry_offset = sample_description.payload_offset() + 8;
    if first_entry_offset > sample_description.end_offset() {
        return Err(Error::InvalidData("The 'stsd' box of the video track is truncated.".to_string()));
    }

    let entries = box_parser::read_boxes(movie_box, first_entry_offset, sample_description.end_offset())?;
    let Some(&first_entry) = entries.first() else {
        return Err(Error::InvalidData("The 'stsd' box of the video track has no sample entry.".to_string()));
    };

    let entry_box = box_parser::slice_box(movie_box, first_entry);
    let (children, _) = visual_sample_entry::read_child_boxes(entry_box)?;
    spherical_video_boxes::decode(entry_box, &children, &first_entry.box_type.to_string())
}
