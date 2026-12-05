//! Port of src/DoubleFish.Core/Metadata/MovieFileLayout.cs.

use std::io::{Read, Seek};

use super::box_header::BoxHeader;
use super::{box_parser, movie_box_navigator, read_exactly, set_position, stream_length, Error, Result};

/// The top-level structure of an MP4 or MOV file: which boxes it has and where the `moov` box
/// (all indexes) sits relative to the media data (`mdat`). Only box headers are read; media data
/// is never loaded.
///
/// Two layouts matter. Encoders normally write `ftyp, mdat, moov` (index last); with "faststart"
/// they write `ftyp, moov, mdat` (index first, good for streaming). Growing `moov` is cheap in
/// the first layout and moves all media data in the second.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct MovieFileLayout {
    /// All top-level boxes in file order.
    pub(crate) top_level_boxes: Vec<BoxHeader>,

    /// The one `moov` box; its offsets are file positions.
    pub(crate) movie_box: BoxHeader,

    /// Length of the file when it was read.
    pub(crate) file_length_bytes: i64,
}

impl MovieFileLayout {
    /// Largest `moov` box this code loads into memory. Real ones are a few megabytes even for
    /// hour-long clips; anything near this limit means the file was misread.
    pub(crate) const MAX_MOVIE_BOX_SIZE_BYTES: i64 = 1 << 30;

    /// True when nothing follows the `moov` box. Then it can change size without anything else in
    /// the file moving.
    pub(crate) fn movie_box_is_last(&self) -> bool {
        self.movie_box.end_offset() == self.file_length_bytes
    }

    /// Reads the top-level box headers of a file (a seekable stream over the whole file) and
    /// checks that it is a plain (non-fragmented) movie file with exactly one `moov` box.
    ///
    /// [`Error::InvalidData`]: not a well-formed MP4/MOV file, or no (or more than one) `moov`
    /// box. [`Error::NotSupported`]: a fragmented file, or a layout whose indexes this code cannot
    /// keep consistent.
    pub(crate) fn read<S: Read + Seek + ?Sized>(file: &mut S) -> Result<MovieFileLayout> {
        let top_level_boxes = match box_parser::read_top_level_boxes(file) {
            Err(Error::InvalidData(message)) => {
                return Err(Error::InvalidData(format!("The file is not a readable MP4 or MOV file. {message}")));
            }
            other => other?,
        };

        let mut movie_box: Option<BoxHeader> = None;
        for top_level_box in &top_level_boxes {
            let box_type = top_level_box.box_type;
            if box_type == "moof" || box_type == "sidx" || box_type == "mfra" {
                return Err(Error::NotSupported(format!(
                    "The file is a fragmented MP4 (it has a '{box_type}' box). VR180 metadata can only be added to non-fragmented files."
                )));
            } else if box_type == "meta" {
                // A top-level 'meta' box can hold item locations ('iloc')
                // that are absolute file positions we would not update.
                return Err(Error::NotSupported("The file has a top-level 'meta' box, a layout that is not supported.".to_string()));
            } else if box_type == movie_box_navigator::MOVIE_BOX_TYPE {
                if movie_box.is_some() {
                    return Err(Error::InvalidData("The file has more than one 'moov' box.".to_string()));
                }

                movie_box = Some(*top_level_box);
            }
        }

        let Some(movie_box) = movie_box else {
            return Err(Error::InvalidData("The file is not a finished MP4 or MOV file: it has no 'moov' box.".to_string()));
        };

        if movie_box.total_size_bytes > Self::MAX_MOVIE_BOX_SIZE_BYTES {
            return Err(Error::NotSupported("The 'moov' box of the file is implausibly large; refusing to load it.".to_string()));
        }

        let file_length_bytes = stream_length(file)?;
        Ok(MovieFileLayout { top_level_boxes, movie_box, file_length_bytes })
    }

    /// Loads the whole `moov` box (header included) into memory.
    pub(crate) fn read_movie_box<S: Read + Seek + ?Sized>(&self, file: &mut S) -> Result<Vec<u8>> {
        let mut movie_box_bytes = vec![0_u8; self.movie_box.total_size_bytes as usize];
        set_position(file, self.movie_box.offset)?;
        read_exactly(file, &mut movie_box_bytes)?;
        Ok(movie_box_bytes)
    }
}
