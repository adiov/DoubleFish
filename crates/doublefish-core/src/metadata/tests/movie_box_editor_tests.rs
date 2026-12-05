//! Port of tests/DoubleFish.Core.Tests/Metadata/MovieBoxEditorTests.cs.
//!
//! In-memory editing of a `moov` box: sizes of all ancestors, chunk offsets of all tracks,
//! idempotence, refusals.

use super::tiny_movie_file::TinyMovieFile;
use super::{test_boxes, tiny_movie_file};
use crate::metadata::{movie_box_editor, Error};

/// Size of st3d (13 bytes) plus sv3d (91 bytes) as written by DoubleFish.
const VR180_BOXES_SIZE_BYTES: usize = 104;

const FILE_OFFSET_OF_MOVIE_BOX_IN_TINY_FILE: i64 = 12; // right after the 12-byte ftyp when moov comes first

#[test]
fn add_vr180_boxes_grows_every_ancestor_and_the_result_reads_back_as_vr180() {
    let movie_box = tiny_movie_file::extract_movie_box(&tiny_movie_file::build(false));

    let result = movie_box_editor::add_vr180_boxes(&movie_box, 44).unwrap();

    assert_eq!(movie_box.len() + VR180_BOXES_SIZE_BYTES, result.len());
    let metadata = test_boxes::read_metadata_strictly(&result);
    assert!(metadata.is_vr180_side_by_side());
    assert_eq!("avc1", metadata.sample_entry_type);
}

#[test]
fn add_vr180_boxes_does_not_modify_its_input() {
    let movie_box = tiny_movie_file::extract_movie_box(&tiny_movie_file::build(true));
    let copy = movie_box.clone();

    movie_box_editor::add_vr180_boxes(&movie_box, FILE_OFFSET_OF_MOVIE_BOX_IN_TINY_FILE).unwrap();

    assert_eq!(copy, movie_box);
}

#[test]
fn add_vr180_boxes_twice_equals_once() {
    let movie_box = tiny_movie_file::extract_movie_box(&tiny_movie_file::build(true));

    let once = movie_box_editor::add_vr180_boxes(&movie_box, FILE_OFFSET_OF_MOVIE_BOX_IN_TINY_FILE).unwrap();
    let twice = movie_box_editor::add_vr180_boxes(&once, FILE_OFFSET_OF_MOVIE_BOX_IN_TINY_FILE).unwrap();

    assert_eq!(once, twice);
}

#[test]
fn add_vr180_boxes_updates_a_64_bit_movie_box_header() {
    let movie_box = tiny_movie_file::extract_movie_box(
        &TinyMovieFile { movie_box_first: false, large_size_movie_header: true, ..TinyMovieFile::default() }.build(),
    );

    let result = movie_box_editor::add_vr180_boxes(&movie_box, 44).unwrap();

    assert_eq!(test_boxes::uint32(1), result[..4]);
    assert_eq!(test_boxes::uint64((movie_box.len() + VR180_BOXES_SIZE_BYTES) as u64), result[8..16]);
    assert!(test_boxes::read_metadata_strictly(&result).is_vr180_side_by_side());
}

#[test]
fn add_vr180_boxes_tags_every_sample_entry_of_the_video_track() {
    let two_entries = test_boxes::sample_description(&[
        &test_boxes::video_sample_entry("avc1", &[&test_boxes::codec_configuration()]),
        &test_boxes::video_sample_entry("hvc1", &[&test_boxes::codec_configuration()]),
    ]);

    let result = movie_box_editor::add_vr180_boxes_to_sample_description(&two_entries).unwrap();

    assert_eq!(two_entries.len() + 2 * VR180_BOXES_SIZE_BYTES, result.len());
    assert_eq!(test_boxes::uint32(result.len() as u32), result[..4]);
}

#[test]
fn add_vr180_boxes_refuses_32_bit_chunk_offsets_that_would_pass_4_gigabytes() {
    let movie_box = test_boxes::box_of(
        "moov",
        &[&test_boxes::video_track(&test_boxes::chunk_offsets_32(&[u32::MAX - 50]), &[&test_boxes::codec_configuration()])],
    );

    match movie_box_editor::add_vr180_boxes(&movie_box, 12) {
        Err(Error::NotSupported(message)) => assert!(message.contains("stco"), "{message}"),
        other => panic!("expected NotSupported, got {other:?}"),
    }
}

#[test]
fn add_vr180_boxes_leaves_chunks_stored_before_the_movie_box_alone_even_near_4_gigabytes() {
    let chunk_offsets = test_boxes::chunk_offsets_32(&[u32::MAX - 50]);
    let movie_box = test_boxes::box_of("moov", &[&test_boxes::video_track(&chunk_offsets, &[&test_boxes::codec_configuration()])]);

    let result = movie_box_editor::add_vr180_boxes(&movie_box, i64::from(u32::MAX)).unwrap();

    assert!(
        result.windows(chunk_offsets.len()).any(|window| window == chunk_offsets),
        "the chunk offset table must be unchanged"
    );
}

#[test]
fn add_vr180_boxes_refuses_a_fragmented_movie() {
    let movie_box = tiny_movie_file::extract_movie_box(
        &TinyMovieFile {
            movie_box_first: true,
            extra_movie_child: Some(test_boxes::box_of("mvex", &[&[0; 8]])),
            ..TinyMovieFile::default()
        }
        .build(),
    );

    assert!(matches!(
        movie_box_editor::add_vr180_boxes(&movie_box, FILE_OFFSET_OF_MOVIE_BOX_IN_TINY_FILE),
        Err(Error::NotSupported(_))
    ));
}

#[test]
fn add_vr180_boxes_refuses_a_movie_without_a_video_track() {
    let movie_box = test_boxes::box_of("moov", &[&test_boxes::audio_track(&test_boxes::chunk_offsets_32(&[100]))]);

    match movie_box_editor::add_vr180_boxes(&movie_box, 12) {
        Err(Error::InvalidData(message)) => assert!(message.contains("no video track"), "{message}"),
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[test]
fn add_vr180_boxes_refuses_a_sample_description_whose_entry_count_is_wrong() {
    let bad_sample_description = test_boxes::box_of(
        "stsd",
        &[&[0; 4], &test_boxes::uint32(3), &test_boxes::video_sample_entry("avc1", &[&test_boxes::codec_configuration()])],
    );

    assert!(matches!(
        movie_box_editor::add_vr180_boxes_to_sample_description(&bad_sample_description),
        Err(Error::InvalidData(_))
    ));
}
