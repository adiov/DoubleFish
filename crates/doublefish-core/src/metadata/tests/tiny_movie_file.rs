//! Port of tests/DoubleFish.Core.Tests/Metadata/TinyMovieFile.cs.
//!
//! A hand-built movie file of a few hundred bytes with an audio track (one chunk) and a video
//! track (two chunks). Each chunk is an 8 character marker inside `mdat`, so a test can follow
//! the chunk offsets of a rewritten file and check that they still land on the right bytes.

use std::io::Cursor;

use super::test_boxes;
use crate::metadata::movie_file_layout::MovieFileLayout;
use crate::metadata::{box_parser, latin1_string, movie_box_navigator, read_u32_be, read_u64_be};

/// The markers in the order [`read_chunk_markers`] returns them: audio track first, then video.
pub(crate) const EXPECTED_CHUNK_MARKERS: [&str; 3] = ["AUDIO-01", "VIDEO-01", "VIDEO-02"];

const MARKER_SIZE_BYTES: usize = 8;

/// The parameters of the C# `TinyMovieFile.Build`, with its defaults as `Default`.
#[derive(Clone, Debug, Default)]
pub(crate) struct TinyMovieFile {
    /// True for the "faststart" layout ftyp, moov, mdat; false for ftyp, mdat, moov.
    pub(crate) movie_box_first: bool,
    /// True to write `co64` tables instead of `stco`.
    pub(crate) use_64_bit_chunk_offsets: bool,
    /// True to give `moov` a 16-byte header with a 64-bit size.
    pub(crate) large_size_movie_header: bool,
    /// An extra box put inside `moov`, e.g. `mvex` to fake a fragmented file.
    pub(crate) extra_movie_child: Option<Vec<u8>>,
    /// Child boxes of the video sample entry; default is one codec configuration box.
    pub(crate) video_sample_entry_children: Option<Vec<Vec<u8>>>,
    /// Boxes appended directly to the video track.
    pub(crate) extra_video_track_children: Option<Vec<u8>>,
}

impl TinyMovieFile {
    pub(crate) fn build(&self) -> Vec<u8> {
        let file_type = test_boxes::box_of("ftyp", &[&test_boxes::ascii("isom")]);
        let media_data = test_boxes::box_of("mdat", &[&test_boxes::ascii("AUDIO-01VIDEO-01VIDEO-02")]);

        let build_movie_box = |first_marker_file_offset: i64| -> Vec<u8> {
            let audio = first_marker_file_offset as u64;
            let video1 = audio + MARKER_SIZE_BYTES as u64;
            let video2 = video1 + MARKER_SIZE_BYTES as u64;

            let audio_offsets = if self.use_64_bit_chunk_offsets {
                test_boxes::chunk_offsets_64(&[audio])
            } else {
                test_boxes::chunk_offsets_32(&[audio as u32])
            };
            let video_offsets = if self.use_64_bit_chunk_offsets {
                test_boxes::chunk_offsets_64(&[video1, video2])
            } else {
                test_boxes::chunk_offsets_32(&[video1 as u32, video2 as u32])
            };

            let default_children = vec![test_boxes::codec_configuration()];
            let sample_entry_children: Vec<&[u8]> =
                self.video_sample_entry_children.as_ref().unwrap_or(&default_children).iter().map(Vec::as_slice).collect();
            let mut video_track = test_boxes::video_track(&video_offsets, &sample_entry_children);
            if let Some(extra_video_track_children) = &self.extra_video_track_children {
                video_track = test_boxes::box_of("trak", &[&video_track[8..], extra_video_track_children]);
            }

            let children: [&[u8]; 4] = [
                &test_boxes::box_of("mvhd", &[&[0; 12]]),
                &test_boxes::audio_track(&audio_offsets),
                &video_track,
                self.extra_movie_child.as_deref().unwrap_or(&[]),
            ];

            if self.large_size_movie_header {
                test_boxes::large_size_box("moov", &children)
            } else {
                test_boxes::box_of("moov", &children)
            }
        };

        // The size of moov does not depend on the offset values, so build it once to learn its size.
        let movie_box_size_bytes = build_movie_box(0).len();
        const MEDIA_DATA_HEADER_SIZE_BYTES: usize = 8;
        let first_marker_offset =
            file_type.len() + if self.movie_box_first { movie_box_size_bytes } else { 0 } + MEDIA_DATA_HEADER_SIZE_BYTES;
        let movie_box = build_movie_box(first_marker_offset as i64);

        if self.movie_box_first {
            test_boxes::concat(&[&file_type, &movie_box, &media_data])
        } else {
            test_boxes::concat(&[&file_type, &media_data, &movie_box])
        }
    }
}

/// `TinyMovieFile.Build(movieBoxFirst)` with every other parameter at its default.
pub(crate) fn build(movie_box_first: bool) -> Vec<u8> {
    TinyMovieFile { movie_box_first, ..TinyMovieFile::default() }.build()
}

/// Returns the `moov` box of a file image.
pub(crate) fn extract_movie_box(file: &[u8]) -> Vec<u8> {
    let mut stream = Cursor::new(file);
    let layout = MovieFileLayout::read(&mut stream).unwrap();
    layout.read_movie_box(&mut stream).unwrap()
}

/// Follows every chunk offset of every track into the file and returns the 8 characters found
/// there, track by track.
pub(crate) fn read_chunk_markers(file: &[u8]) -> Vec<String> {
    let movie_box = extract_movie_box(file);
    let mut markers = Vec::new();

    for table in movie_box_navigator::find_chunk_offset_boxes(&movie_box).unwrap() {
        let payload = box_parser::slice_payload(&movie_box, table);
        let entry_size_bytes = if table.box_type == "co64" { 8 } else { 4 };
        let entry_count = read_u32_be(&payload[4..]);

        for index in 0..entry_count as usize {
            let entry = &payload[8 + index * entry_size_bytes..8 + (index + 1) * entry_size_bytes];
            let chunk_offset = if entry_size_bytes == 8 { read_u64_be(entry) as usize } else { read_u32_be(entry) as usize };
            markers.push(latin1_string(&file[chunk_offset..chunk_offset + MARKER_SIZE_BYTES]));
        }
    }

    markers
}
