//! Port of tests/DoubleFish.Core.Tests/Metadata/VisualSampleEntryTests.cs.
//!
//! Editing the child box list that follows the 78 fixed bytes of a video sample entry.

use super::test_boxes;
use crate::metadata::{visual_sample_entry, Error};

const VR180_TYPES: [&str; 2] = ["st3d", "sv3d"];

fn new_boxes() -> Vec<u8> {
    test_boxes::box_of("st3d", &[&[0; 5]])
}

#[test]
fn read_child_boxes_starts_after_the_78_fixed_bytes() {
    let entry = test_boxes::video_sample_entry("avc1", &[&test_boxes::codec_configuration(), &test_boxes::box_of("pasp", &[&[0; 8]])]);

    let (children, trailing_bytes_offset) = visual_sample_entry::read_child_boxes(&entry).unwrap();

    assert_eq!(vec!["avcC", "pasp"], children.iter().map(|child| child.box_type.to_string()).collect::<Vec<_>>());
    assert_eq!(8 + 78, children[0].offset);
    assert_eq!(entry.len() as i32, trailing_bytes_offset);
}

#[test]
fn replace_child_boxes_appends_after_existing_children_and_updates_the_entry_size() {
    let codec_configuration = test_boxes::codec_configuration();
    let entry = test_boxes::video_sample_entry("avc1", &[&codec_configuration]);

    let result = visual_sample_entry::replace_child_boxes(&entry, &VR180_TYPES, &new_boxes()).unwrap();

    assert_eq!(test_boxes::video_sample_entry("avc1", &[&codec_configuration, &new_boxes()]), result);
}

#[test]
fn crx_raw_entry_preserves_its_four_byte_extension_before_the_child_boxes() {
    let flags: [u8; 4] = [0, 1, 0, 1];
    let compression = test_boxes::box_of("CMP1", &[&[0; 84]]);
    let entry = test_boxes::video_sample_entry("CRAW", &[&flags, &compression]);

    let (children, trailing_bytes_offset) = visual_sample_entry::read_child_boxes(&entry).unwrap();
    assert_eq!(1, children.len());
    let child = children[0];
    let result = visual_sample_entry::replace_child_boxes(&entry, &VR180_TYPES, &new_boxes()).unwrap();

    assert_eq!(child.box_type, "CMP1");
    assert_eq!(90, child.offset);
    assert_eq!(entry.len() as i32, trailing_bytes_offset);
    assert_eq!(test_boxes::video_sample_entry("CRAW", &[&flags, &compression, &new_boxes()]), result);
}

#[test]
fn replace_child_boxes_drops_old_boxes_of_the_replaced_types_wherever_they_are() {
    let codec_configuration = test_boxes::codec_configuration();
    let colour = test_boxes::box_of("colr", &[&[0; 10]]);
    let entry = test_boxes::video_sample_entry(
        "avc1",
        &[&test_boxes::box_of("st3d", &[&[0; 5]]), &codec_configuration, &test_boxes::box_of("sv3d", &[&[0; 200]]), &colour],
    );

    let result = visual_sample_entry::replace_child_boxes(&entry, &VR180_TYPES, &new_boxes()).unwrap();

    assert_eq!(test_boxes::video_sample_entry("avc1", &[&codec_configuration, &colour, &new_boxes()]), result);
}

#[test]
fn replace_child_boxes_keeps_a_quicktime_zero_terminator_at_the_very_end() {
    let codec_configuration = test_boxes::codec_configuration();
    let terminator = [0_u8; 4];
    let entry = test_boxes::video_sample_entry("apch", &[&codec_configuration, &terminator]);

    let result = visual_sample_entry::replace_child_boxes(&entry, &VR180_TYPES, &new_boxes()).unwrap();

    assert_eq!(test_boxes::video_sample_entry("apch", &[&codec_configuration, &new_boxes(), &terminator]), result);
}

#[test]
fn replace_child_boxes_works_on_an_entry_with_a_64_bit_header() {
    let entry =
        test_boxes::large_size_box("avc1", &[&test_boxes::video_sample_entry_fixed_fields(-1), &test_boxes::codec_configuration()]);

    let result = visual_sample_entry::replace_child_boxes(&entry, &VR180_TYPES, &new_boxes()).unwrap();

    assert_eq!(
        test_boxes::large_size_box(
            "avc1",
            &[&test_boxes::video_sample_entry_fixed_fields(-1), &test_boxes::codec_configuration(), &new_boxes()]
        ),
        result
    );
}

#[test]
fn read_child_boxes_refuses_trailing_bytes_that_are_not_zero() {
    let entry = test_boxes::video_sample_entry("avc1", &[&test_boxes::codec_configuration(), &[0, 0, 7]]);

    assert!(matches!(visual_sample_entry::read_child_boxes(&entry), Err(Error::InvalidData(_))));
}

#[test]
fn read_child_boxes_refuses_an_entry_shorter_than_the_fixed_fields() {
    let entry = test_boxes::box_of("avc1", &[&[0; 40]]);

    assert!(matches!(visual_sample_entry::read_child_boxes(&entry), Err(Error::InvalidData(_))));
}

#[test]
fn read_child_boxes_refuses_an_embedded_quicktime_colour_table() {
    let entry = test_boxes::box_of("rle ", &[&test_boxes::video_sample_entry_fixed_fields(0), &[0; 32]]);

    assert!(matches!(visual_sample_entry::read_child_boxes(&entry), Err(Error::NotSupported(_))));
}
