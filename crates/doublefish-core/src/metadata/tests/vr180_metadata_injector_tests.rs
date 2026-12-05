//! Port of tests/DoubleFish.Core.Tests/Metadata/Vr180MetadataInjectorTests.cs.
//!
//! File-level behaviour of the injector on hand-built files: both layouts, chunk offsets still
//! pointing at the right bytes, idempotence, and files that must be refused without being
//! touched. No FFmpeg needed.

use std::path::PathBuf;

use super::tiny_movie_file::{TinyMovieFile, EXPECTED_CHUNK_MARKERS};
use super::{test_boxes, tiny_movie_file};
use crate::api::VideoOutputLayout;
use crate::metadata::{box_parser, movie_box_navigator, vr180_metadata_injector, vr180_metadata_reader, Error};
use crate::support::test_support::ScratchFolder;

#[test]
fn live_init_updates_extended_box_sizes_and_leaves_the_first_fragment_unread() {
    let prefix = test_boxes::large_size_box("ftyp", &[b"iso6"]);
    let video = test_boxes::video_track(&test_boxes::chunk_offsets_32(&[]), &[&test_boxes::codec_configuration()]);
    let movie = test_boxes::large_size_box("moov", &[&video, &test_boxes::box_of("mvex", &[])]);
    let fragment = test_boxes::box_of("moof", &[]);
    let stream = test_boxes::concat(&[&prefix, &movie, &fragment]);
    let mut input = stream.as_slice();
    let init = vr180_metadata_injector::read_vr180_stream_init(&mut input).unwrap();
    assert_eq!(input, fragment);
    assert_eq!(init[..prefix.len()], prefix);
    assert!(test_boxes::read_metadata_strictly(&init[prefix.len()..]).is_vr180_side_by_side());
    assert_eq!(vr180_metadata_injector::read_vr180_stream_init(&mut init.as_slice()).unwrap(), init);
}

#[test]
fn live_init_rejects_unbounded_boxes_and_movies_with_absolute_chunk_positions() {
    let indexed = TinyMovieFile {
        movie_box_first: true,
        extra_movie_child: Some(test_boxes::box_of("mvex", &[])),
        ..TinyMovieFile::default()
    }.build();
    for invalid in [indexed.as_slice(), b"\0\0\0\0moov".as_slice(), b"\xff\xff\xff\xffmoov", b"\0\0\0\x08moof"] {
        assert!(matches!(vr180_metadata_injector::read_vr180_stream_init(&mut &*invalid), Err(Error::InvalidData(_))));
    }
}

/// The folder of one test (the C# test class creates a temporary folder per test and deletes it
/// afterwards).
struct TestFolder {
    folder: ScratchFolder,
}

impl TestFolder {
    fn new(test_name: &str) -> TestFolder {
        TestFolder { folder: ScratchFolder::new(test_name) }
    }

    fn write_file(&self, content: &[u8]) -> PathBuf {
        self.write_file_named(content, "clip.mp4")
    }

    fn write_file_named(&self, content: &[u8], name: &str) -> PathBuf {
        let path = self.folder.path_of(name);
        std::fs::write(&path, content).unwrap();
        path
    }

    fn assert_no_temporary_file_left(&self) {
        let left: Vec<_> = std::fs::read_dir(self.folder.folder_path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .filter(|name| name.ends_with(vr180_metadata_injector::TEMPORARY_FILE_SUFFIX))
            .collect();
        assert!(left.is_empty(), "{left:?}");
    }
}

#[test]
fn inject_tags_the_file_and_chunk_offsets_still_point_at_their_chunks() {
    for (movie_box_first, use_64_bit_chunk_offsets) in [(false, false), (false, true), (true, false), (true, true)] {
        let folder = TestFolder::new("Inject_tags_the_file_and_chunk_offsets_still_point_at_their_chunks");
        let original = TinyMovieFile { movie_box_first, use_64_bit_chunk_offsets, ..TinyMovieFile::default() }.build();
        assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&original)); // the fixture itself is sound
        let path = folder.write_file(&original);

        vr180_metadata_injector::inject(&path).unwrap();

        let injected = std::fs::read(&path).unwrap();
        assert_eq!(original.len() + 104, injected.len());
        assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&injected));
        assert!(vr180_metadata_reader::read(&path).unwrap().is_vr180_side_by_side());
        folder.assert_no_temporary_file_left();
    }
}

#[test]
fn inject_with_the_movie_box_last_leaves_everything_before_it_byte_identical() {
    let folder = TestFolder::new("Inject_with_the_movie_box_last_leaves_everything_before_it_byte_identical");
    let original = tiny_movie_file::build(false);
    let path = folder.write_file(&original);
    const MOVIE_BOX_OFFSET: usize = 12 + 32; // ftyp, then mdat with three 8-byte markers

    vr180_metadata_injector::inject(&path).unwrap();

    let injected = std::fs::read(&path).unwrap();
    assert_eq!(original[..MOVIE_BOX_OFFSET], injected[..MOVIE_BOX_OFFSET]);
}

#[test]
fn inject_twice_gives_the_same_bytes_as_once() {
    for movie_box_first in [false, true] {
        let folder = TestFolder::new("Inject_twice_gives_the_same_bytes_as_once");
        let path = folder.write_file(&tiny_movie_file::build(movie_box_first));

        vr180_metadata_injector::inject(&path).unwrap();
        let once = std::fs::read(&path).unwrap();
        vr180_metadata_injector::inject(&path).unwrap();
        let twice = std::fs::read(&path).unwrap();

        assert_eq!(once, twice, "{movie_box_first}");
    }
}

#[test]
fn stereo360_replaces_v1_metadata_and_preserves_the_media_payload() {
    for (movie_box_first, use_64_bit_chunk_offsets, width, height) in
        [(false, false, 4096_u16, 4096_u16), (true, false, 4096, 4096), (false, true, 8192, 4096), (true, true, 8192, 4096)]
    {
        let folder = TestFolder::new("Stereo360_replaces_V1_metadata_and_preserves_the_media_payload");
        let spherical_id: [u8; 16] = [0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93, 0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd];
        let foreign_uuid = test_boxes::box_of("uuid", &[&[0; 16], &[7, 6, 5, 4]]);
        let old_spherical = test_boxes::box_of("uuid", &[&spherical_id, &test_boxes::ascii("Old spherical metadata")]);
        let duplicate_spherical = test_boxes::box_of("uuid", &[&spherical_id, &[0; 1200]]);
        let padding: [u8; 4] = [0, 1, 2, 3];
        let mut original = TinyMovieFile {
            movie_box_first,
            use_64_bit_chunk_offsets,
            extra_video_track_children: Some(test_boxes::concat(&[
                &old_spherical,
                &foreign_uuid,
                &duplicate_spherical,
                &test_boxes::to_end_box("free", &[&padding]),
            ])),
            ..TinyMovieFile::default()
        }
        .build();
        let top_level_boxes = box_parser::read_boxes(&original, 0, original.len() as i64).unwrap();
        let movie = *top_level_boxes.iter().find(|header| header.box_type == "moov").unwrap();
        let location =
            movie_box_navigator::find_first_video_sample_description(&tiny_movie_file::extract_movie_box(&original)).unwrap();
        let entry_offset = (movie.offset + location.sample_description_box.payload_offset() + 8) as usize;
        let fields_offset = entry_offset + 8;
        original[fields_offset + 24..fields_offset + 26].copy_from_slice(&width.to_be_bytes());
        original[fields_offset + 26..fields_offset + 28].copy_from_slice(&height.to_be_bytes());
        let path = folder.write_file(&original);

        vr180_metadata_injector::inject_with_layout(&path, VideoOutputLayout::Stereo360).unwrap();

        let injected = std::fs::read(&path).unwrap();
        assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&injected));
        let movie_box = tiny_movie_file::extract_movie_box(&injected);
        let track = movie_box_navigator::find_first_video_sample_description(&movie_box).unwrap().ancestors[1];
        let track_children = box_parser::read_children(&movie_box, track).unwrap();
        let free_boxes: Vec<_> = track_children.iter().filter(|header| header.box_type == "free").collect();
        assert_eq!(1, free_boxes.len());
        assert_eq!(padding, box_parser::slice_payload(&movie_box, *free_boxes[0]));
        let uuid_boxes: Vec<&[u8]> = track_children
            .iter()
            .filter(|header| header.box_type == "uuid")
            .map(|header| box_parser::slice_box(&movie_box, *header))
            .collect();
        assert_eq!(2, uuid_boxes.len());
        let spherical_boxes: Vec<&[u8]> = uuid_boxes.iter().copied().filter(|bytes| bytes[8..].starts_with(&spherical_id)).collect();
        assert_eq!(1, spherical_boxes.len());
        let spherical = spherical_boxes[0];
        assert!(uuid_boxes.contains(&foreign_uuid.as_slice()));

        // The C# test reads the XML with XElement; here the elements are looked up as text.
        let xml = std::str::from_utf8(&spherical[24..]).unwrap();
        assert!(xml.starts_with("<?xml version=\"1.0\"?>"), "{xml}");
        assert!(xml.contains("xmlns:GSpherical=\"http://ns.google.com/videos/1.0/spherical/\""), "{xml}");
        assert!(xml.trim_end().ends_with("</rdf:SphericalVideo>"), "{xml}");
        assert_eq!(Some("true"), element(xml, "Spherical"));
        assert_eq!(Some("true"), element(xml, "Stitched"));
        assert_eq!(Some("DoubleFish"), element(xml, "StitchingSoftware"));
        assert_eq!(Some("equirectangular"), element(xml, "ProjectionType"));
        assert_eq!(Some("top-bottom"), element(xml, "StereoMode"));
        assert_eq!(Some(i32::from(width)), integer_element(xml, "FullPanoWidthPixels"));
        assert_eq!(Some(i32::from(height)), integer_element(xml, "FullPanoHeightPixels"));
        assert_eq!(Some(i32::from(width)), integer_element(xml, "CroppedAreaImageWidthPixels"));
        assert_eq!(Some(i32::from(height)), integer_element(xml, "CroppedAreaImageHeightPixels"));
        assert_eq!(Some(0), integer_element(xml, "CroppedAreaLeftPixels"));
        assert_eq!(Some(0), integer_element(xml, "CroppedAreaTopPixels"));
        let metadata = test_boxes::read_metadata_strictly(&movie_box);
        assert_eq!(Some(1), metadata.stereo_mode_code);
        assert_eq!(Some("equi"), metadata.projection_type.as_deref());
        assert_eq!(Some(0.0), metadata.bounds_left_fraction);
        assert_eq!(Some(0.0), metadata.bounds_right_fraction);

        vr180_metadata_injector::inject_with_layout(&path, VideoOutputLayout::Stereo360).unwrap();
        assert_eq!(injected, std::fs::read(&path).unwrap());

        vr180_metadata_injector::inject_with_layout(&path, VideoOutputLayout::Stereo180).unwrap();
        let retagged = std::fs::read(&path).unwrap();
        assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&retagged));
        let retagged_movie = tiny_movie_file::extract_movie_box(&retagged);
        let retagged_track = movie_box_navigator::find_first_video_sample_description(&retagged_movie).unwrap().ancestors[1];
        let remaining_uuid: Vec<_> = box_parser::read_children(&retagged_movie, retagged_track)
            .unwrap()
            .into_iter()
            .filter(|header| header.box_type == "uuid")
            .collect();
        assert_eq!(1, remaining_uuid.len());
        assert_eq!(foreign_uuid, box_parser::slice_box(&retagged_movie, remaining_uuid[0]));
        assert!(vr180_metadata_reader::read(&path).unwrap().is_vr180_side_by_side());
        vr180_metadata_injector::inject_with_layout(&path, VideoOutputLayout::Stereo360).unwrap();
        assert_eq!(injected, std::fs::read(&path).unwrap());
        folder.assert_no_temporary_file_left();
    }
}

/// The text of the one `GSpherical:<name>` element of the XML, or `None` when there is not
/// exactly one.
fn element<'xml>(xml: &'xml str, name: &str) -> Option<&'xml str> {
    let open = format!("<GSpherical:{name}>");
    let close = format!("</GSpherical:{name}>");
    if xml.matches(&open).count() != 1 {
        return None;
    }

    let start = xml.find(&open)? + open.len();
    let length = xml[start..].find(&close)?;
    Some(&xml[start..start + length])
}

fn integer_element(xml: &str, name: &str) -> Option<i32> {
    element(xml, name)?.parse().ok()
}

#[test]
fn inject_replaces_metadata_written_by_another_tool_even_when_the_file_shrinks() {
    for movie_box_first in [false, true] {
        let folder = TestFolder::new("Inject_replaces_metadata_written_by_another_tool_even_when_the_file_shrinks");
        let foreign_children = vec![
            test_boxes::box_of("st3d", &[&[0; 4], &[1]]), // top-bottom
            test_boxes::codec_configuration(),
            test_boxes::box_of(
                "sv3d",
                &[
                    &test_boxes::box_of(
                        "svhd",
                        &[&[0; 4], &test_boxes::ascii("A tool with a much longer name than ours, version 12.34"), &[0; 1]],
                    ),
                    &test_boxes::box_of(
                        "proj",
                        &[&test_boxes::box_of("prhd", &[&[0; 4], &[0; 12]]), &test_boxes::box_of("equi", &[&[0; 4], &[0; 16]])],
                    ),
                ],
            ),
        ];
        let original =
            TinyMovieFile { movie_box_first, video_sample_entry_children: Some(foreign_children), ..TinyMovieFile::default() }.build();
        let path = folder.write_file(&original);

        vr180_metadata_injector::inject(&path).unwrap();

        let injected = std::fs::read(&path).unwrap();
        assert!(injected.len() < original.len());
        assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&injected));
        let metadata = vr180_metadata_reader::read(&path).unwrap();
        assert!(metadata.is_vr180_side_by_side());
        assert_eq!(Some("DoubleFish"), metadata.metadata_source.as_deref());
    }
}

#[test]
fn inject_handles_a_movie_box_with_a_64_bit_header_in_front_of_the_media_data() {
    let folder = TestFolder::new("Inject_handles_a_movie_box_with_a_64_bit_header_in_front_of_the_media_data");
    let path = folder
        .write_file(&TinyMovieFile { movie_box_first: true, large_size_movie_header: true, ..TinyMovieFile::default() }.build());

    vr180_metadata_injector::inject(&path).unwrap();

    assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&std::fs::read(&path).unwrap()));
    assert!(vr180_metadata_reader::read(&path).unwrap().is_vr180_side_by_side());
}

#[test]
fn inject_handles_a_trailing_box_after_the_movie_box() {
    let folder = TestFolder::new("Inject_handles_a_trailing_box_after_the_movie_box");
    // ftyp, mdat, moov, free: moov is not last, so the copy path runs, but no chunk moves.
    let original = test_boxes::concat(&[&tiny_movie_file::build(false), &test_boxes::box_of("free", &[&[0; 20]])]);
    let path = folder.write_file(&original);

    vr180_metadata_injector::inject(&path).unwrap();

    let injected = std::fs::read(&path).unwrap();
    assert_eq!(EXPECTED_CHUNK_MARKERS.to_vec(), tiny_movie_file::read_chunk_markers(&injected));
    assert_eq!(original[original.len() - 28..], injected[injected.len() - 28..]);
    folder.assert_no_temporary_file_left();
}

#[test]
fn inject_refuses_a_fragmented_file_and_leaves_it_untouched() {
    let folder = TestFolder::new("Inject_refuses_a_fragmented_file_and_leaves_it_untouched");
    let original = test_boxes::concat(&[
        &TinyMovieFile {
            movie_box_first: true,
            extra_movie_child: Some(test_boxes::box_of("mvex", &[&[0; 8]])),
            ..TinyMovieFile::default()
        }
        .build(),
        &test_boxes::box_of("moof", &[&[0; 16]]),
    ]);
    let path = folder.write_file(&original);

    assert!(matches!(vr180_metadata_injector::inject(&path), Err(Error::NotSupported(_))));

    assert_eq!(original, std::fs::read(&path).unwrap());
    folder.assert_no_temporary_file_left();
}

#[test]
fn inject_refuses_a_file_that_is_not_a_movie_and_leaves_it_untouched() {
    let folder = TestFolder::new("Inject_refuses_a_file_that_is_not_a_movie_and_leaves_it_untouched");
    let original = test_boxes::ascii("This is a plain text file, not a movie. It is long enough to hold a header.");
    let path = folder.write_file_named(&original, "notes.mp4");

    assert!(matches!(vr180_metadata_injector::inject(&path), Err(Error::InvalidData(_))));

    assert_eq!(original, std::fs::read(&path).unwrap());
}

#[test]
fn inject_refuses_a_file_without_a_movie_box() {
    let folder = TestFolder::new("Inject_refuses_a_file_without_a_movie_box");
    let path = folder.write_file(&test_boxes::concat(&[
        &test_boxes::box_of("ftyp", &[&test_boxes::ascii("isom")]),
        &test_boxes::box_of("mdat", &[&[0; 64]]),
    ]));

    match vr180_metadata_injector::inject(&path) {
        Err(Error::InvalidData(message)) => assert!(message.contains("moov"), "{message}"),
        other => panic!("expected InvalidData, got {other:?}"),
    }
}

#[test]
fn inject_throws_file_not_found_exception_for_a_missing_file() {
    let folder = TestFolder::new("Inject_throws_FileNotFoundException_for_a_missing_file");

    assert!(matches!(vr180_metadata_injector::inject(&folder.folder.path_of("missing.mp4")), Err(Error::FileNotFound { .. })));
}

#[test]
fn read_on_an_untagged_file_reports_no_boxes() {
    let folder = TestFolder::new("Read_on_an_untagged_file_reports_no_boxes");
    let path = folder.write_file(&tiny_movie_file::build(false));

    let metadata = vr180_metadata_reader::read(&path).unwrap();

    assert_eq!(None, metadata.stereo_mode_code);
    assert!(!metadata.has_spherical_box);
    assert!(!metadata.is_vr180_side_by_side());
}
