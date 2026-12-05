//! Port of tests/DoubleFish.Core.Tests/Metadata/BoxParserTests.cs.
//!
//! Box header parsing: compact, 64-bit and "to end of container" sizes, and refusal of malformed data.

use std::io::Cursor;

use super::test_boxes;
use crate::metadata::{box_parser, box_writer, Error};

#[test]
fn parse_header_reads_a_compact_header() {
    let bytes = test_boxes::box_of("free", &[&[0; 5]]);

    let header = box_parser::parse_header(&bytes, 100, 100 + bytes.len() as i64).unwrap();

    assert_eq!(header.box_type, "free");
    assert_eq!(100, header.offset);
    assert_eq!(8, header.header_size_bytes);
    assert_eq!(13, header.total_size_bytes);
    assert_eq!(108, header.payload_offset());
    assert_eq!(113, header.end_offset());
    assert_eq!(5, header.payload_size_bytes());
}

#[test]
fn parse_header_reads_a_64_bit_largesize_header() {
    let bytes = test_boxes::large_size_box("mdat", &[&[0; 10]]);

    let header = box_parser::parse_header(&bytes, 0, bytes.len() as i64).unwrap();

    assert_eq!(header.box_type, "mdat");
    assert_eq!(16, header.header_size_bytes);
    assert_eq!(26, header.total_size_bytes);
    assert_eq!(10, header.payload_size_bytes());
}

#[test]
fn parse_header_resolves_size_zero_to_the_end_of_the_container() {
    let bytes = test_boxes::to_end_box("mdat", &[&[0; 40]]);

    let header = box_parser::parse_header(&bytes, 0, bytes.len() as i64).unwrap();

    assert_eq!(8, header.header_size_bytes);
    assert_eq!(48, header.total_size_bytes);
}

#[test]
fn parse_header_refuses_a_box_larger_than_its_container() {
    let bytes = test_boxes::box_of("free", &[&[0; 5]]);

    assert!(matches!(box_parser::parse_header(&bytes, 0, bytes.len() as i64 - 1), Err(Error::InvalidData(_))));
}

#[test]
fn parse_header_refuses_a_size_smaller_than_the_header() {
    let bytes = test_boxes::concat(&[&test_boxes::uint32(4), &test_boxes::ascii("free")]);

    assert!(matches!(box_parser::parse_header(&bytes, 0, bytes.len() as i64), Err(Error::InvalidData(_))));
}

#[test]
fn parse_header_refuses_a_truncated_header() {
    assert!(matches!(box_parser::parse_header(&[0, 0, 0, 8, 0x66], 0, 5), Err(Error::InvalidData(_))));
}

#[test]
fn read_top_level_boxes_walks_mixed_header_kinds_without_reading_payloads() {
    let file = test_boxes::concat(&[
        &test_boxes::box_of("ftyp", &[&test_boxes::ascii("isom")]),
        &test_boxes::large_size_box("mdat", &[&[0; 100]]),
        &test_boxes::box_of("moov", &[&test_boxes::box_of("mvhd", &[&[0; 4]])]),
        &test_boxes::to_end_box("free", &[&[0; 3]]),
    ]);

    let boxes = box_parser::read_top_level_boxes(&mut Cursor::new(&file)).unwrap();

    assert_eq!(vec!["ftyp", "mdat", "moov", "free"], boxes.iter().map(|header| header.box_type.to_string()).collect::<Vec<_>>());
    assert_eq!(vec![0_i64, 12, 128, 148], boxes.iter().map(|header| header.offset).collect::<Vec<_>>());
    assert_eq!(file.len() as i64, boxes[boxes.len() - 1].end_offset());
}

#[test]
fn read_top_level_boxes_refuses_trailing_garbage() {
    let file = test_boxes::concat(&[&test_boxes::box_of("ftyp", &[&test_boxes::ascii("isom")]), &[1, 2, 3]]);

    assert!(matches!(box_parser::read_top_level_boxes(&mut Cursor::new(&file)), Err(Error::InvalidData(_))));
}

#[test]
fn find_child_returns_the_first_child_of_that_type_or_null() {
    let container = test_boxes::box_of("moov", &[&test_boxes::box_of("mvhd", &[&[0; 4]]), &test_boxes::box_of("trak", &[&[0; 2]])]);
    let movie = box_parser::parse_header(&container, 0, container.len() as i64).unwrap();

    assert_eq!(20, box_parser::find_child(&container, movie, "trak").unwrap().unwrap().offset);
    assert_eq!(None, box_parser::find_child(&container, movie, "udta").unwrap());
}

#[test]
fn add_to_box_size_updates_compact_and_large_headers_and_leaves_size_zero_alone() {
    let mut compact = test_boxes::box_of("stbl", &[&[0; 4]]);
    let mut large = test_boxes::large_size_box("moov", &[&[0; 4]]);
    let mut to_end = test_boxes::to_end_box("moov", &[&[0; 4]]);

    box_writer::add_to_box_size(&mut compact, 0, 90).unwrap();
    box_writer::add_to_box_size(&mut large, 0, 90).unwrap();
    box_writer::add_to_box_size(&mut to_end, 0, 90).unwrap();

    assert_eq!(test_boxes::uint32(102), compact[..4]);
    assert_eq!(test_boxes::uint32(1), large[..4]);
    assert_eq!(test_boxes::uint64(110), large[8..16]);
    assert_eq!(test_boxes::uint32(0), to_end[..4]);
}
