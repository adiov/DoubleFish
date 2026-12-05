//! Port of src/DoubleFish.Core/Metadata/MovieBoxNavigator.cs.
//!
//! Finds things inside a `moov` box that has been loaded into memory. All offsets are relative to
//! the start of that buffer (the `moov` header is at offset 0). The path walked is
//! `moov / trak / mdia / minf / stbl / stsd`.

use super::box_header::{BoxHeader, FourCharacterCode};
use super::{box_parser, chunk_offset_table, Error, Result};

/// Where the sample description of the first video track sits inside a loaded `moov` box.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VideoSampleDescriptionLocation {
    /// The boxes that enclose the sample description, outermost first: `moov`, `trak`, `mdia`,
    /// `minf`, `stbl`. When the sample description changes size, each of these must change size
    /// with it.
    pub(crate) ancestors: Vec<BoxHeader>,

    /// The `stsd` box of that track.
    pub(crate) sample_description_box: BoxHeader,
}

/// Type of the movie box, which holds all the indexes of a file.
pub(crate) const MOVIE_BOX_TYPE: &str = "moov";

/// Handler type that marks a track as video.
pub(crate) const VIDEO_HANDLER_TYPE: &str = "vide";

/// Parses the header of the loaded `moov` box and checks that the buffer holds exactly that box.
pub(crate) fn parse_movie_box(movie_box: &[u8]) -> Result<BoxHeader> {
    let movie = box_parser::parse_header(movie_box, 0, movie_box.len() as i64)?;
    if movie.box_type != MOVIE_BOX_TYPE || movie.total_size_bytes != movie_box.len() as i64 {
        return Err(Error::InvalidData("The data is not exactly one 'moov' box.".to_string()));
    }

    Ok(movie)
}

/// Fails when the movie uses a structure whose indexes this code does not know how to keep
/// consistent, so that the file is refused instead of corrupted.
///
/// [`Error::NotSupported`] when the movie is fragmented or has a compressed movie box.
pub(crate) fn throw_if_unsupported(movie_box: &[u8]) -> Result<()> {
    let movie = parse_movie_box(movie_box)?;
    for child in box_parser::read_children(movie_box, movie)? {
        if child.box_type == "mvex" {
            return Err(Error::NotSupported(
                "The file is a fragmented MP4 (it has an 'mvex' box). VR180 metadata can only be added to non-fragmented files."
                    .to_string(),
            ));
        }

        if child.box_type == "cmov" {
            return Err(Error::NotSupported("The file has a compressed movie box ('cmov'), which is not supported.".to_string()));
        }
    }

    Ok(())
}

/// Locates the `stsd` box of the first track whose handler type is video.
///
/// [`Error::InvalidData`] when there is no video track, or its boxes are incomplete.
pub(crate) fn find_first_video_sample_description(movie_box: &[u8]) -> Result<VideoSampleDescriptionLocation> {
    find_first_sample_description(movie_box, VIDEO_HANDLER_TYPE)?
        .ok_or_else(|| Error::InvalidData("The file has no video track.".to_string()))
}

/// Locates the `stsd` box of the first track with the given handler type, or `None`.
pub(crate) fn find_first_sample_description(movie_box: &[u8], handler_type: &str) -> Result<Option<VideoSampleDescriptionLocation>> {
    let movie = parse_movie_box(movie_box)?;
    for track in box_parser::read_children(movie_box, movie)? {
        if track.box_type != "trak" {
            continue;
        }

        let Some(media) = box_parser::find_child(movie_box, track, "mdia")? else {
            continue;
        };
        if !read_handler_type(movie_box, media)?.is_some_and(|handler| handler == handler_type) {
            continue;
        }

        let media_information = require_child(movie_box, media, "minf")?;
        let sample_table = require_child(movie_box, media_information, "stbl")?;
        let sample_description = require_child(movie_box, sample_table, "stsd")?;

        return Ok(Some(VideoSampleDescriptionLocation {
            ancestors: vec![movie, track, media, media_information, sample_table],
            sample_description_box: sample_description,
        }));
    }

    Ok(None)
}

/// Lists the chunk offset tables (`stco` with 32-bit offsets, `co64` with 64-bit offsets) of
/// EVERY track: video, audio, timecode and so on. Each entry is an absolute file position of a
/// run of samples, so all of them go stale when media data moves.
pub(crate) fn find_chunk_offset_boxes(movie_box: &[u8]) -> Result<Vec<BoxHeader>> {
    let mut chunk_offset_boxes = Vec::new();
    let movie = parse_movie_box(movie_box)?;
    for track in box_parser::read_children(movie_box, movie)? {
        if track.box_type != "trak" {
            continue;
        }

        let Some(media) = box_parser::find_child(movie_box, track, "mdia")? else {
            continue;
        };
        let Some(media_information) = box_parser::find_child(movie_box, media, "minf")? else {
            continue;
        };
        let Some(sample_table) = box_parser::find_child(movie_box, media_information, "stbl")? else {
            continue;
        };

        for child in box_parser::read_children(movie_box, sample_table)? {
            if child.box_type == chunk_offset_table::OFFSETS_32_BOX_TYPE || child.box_type == chunk_offset_table::OFFSETS_64_BOX_TYPE {
                chunk_offset_boxes.push(child);
            }
        }
    }

    Ok(chunk_offset_boxes)
}

/// Reads the handler type of a track from its `mdia/hdlr` box: "vide" for video, "soun" for
/// audio, "tmcd" for timecode, ... The payload is version and flags (4 bytes), a predefined field
/// (4 bytes; QuickTime stores "mhlr" there), then the handler type.
pub(crate) fn read_handler_type(movie_box: &[u8], media: BoxHeader) -> Result<Option<FourCharacterCode>> {
    let Some(handler) = box_parser::find_child(movie_box, media, "hdlr")? else {
        return Ok(None);
    };
    if handler.payload_size_bytes() < 12 {
        return Ok(None);
    }

    Ok(Some(FourCharacterCode::from_bytes(&box_parser::slice_payload(movie_box, handler)[8..12])))
}

fn require_child(movie_box: &[u8], container: BoxHeader, box_type: &str) -> Result<BoxHeader> {
    box_parser::find_child(movie_box, container, box_type)?
        .ok_or_else(|| Error::InvalidData(format!("The track has no '{box_type}' box inside '{}'.", container.box_type)))
}
