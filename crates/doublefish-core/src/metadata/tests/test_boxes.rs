//! Port of tests/DoubleFish.Core.Tests/Metadata/TestBoxes.cs.
//!
//! Hand-builds tiny box trees for the metadata tests, independently of the production
//! `box_writer`, so a bug there cannot hide itself.

use crate::metadata::spherical_video_metadata::SphericalVideoMetadata;
use crate::metadata::{movie_box_navigator, vr180_metadata_reader};

pub(crate) fn concat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

pub(crate) fn uint32(value: u32) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

pub(crate) fn uint64(value: u64) -> Vec<u8> {
    value.to_be_bytes().to_vec()
}

/// `Encoding.Latin1.GetBytes` (the C# helper is called `Ascii` too).
pub(crate) fn ascii(text: &str) -> Vec<u8> {
    text.chars().map(|character| u8::try_from(u32::from(character)).unwrap_or(b'?')).collect()
}

/// A box with the usual 8-byte header (`TestBoxes.Box`; `box` is a reserved word in Rust).
pub(crate) fn box_of(box_type: &str, payload_parts: &[&[u8]]) -> Vec<u8> {
    let payload = concat(payload_parts);
    concat(&[&uint32((8 + payload.len()) as u32), &ascii(box_type), &payload])
}

/// A box with a 16-byte header: size field 1, then a 64-bit size.
pub(crate) fn large_size_box(box_type: &str, payload_parts: &[&[u8]]) -> Vec<u8> {
    let payload = concat(payload_parts);
    concat(&[&uint32(1), &ascii(box_type), &uint64((16 + payload.len()) as u64), &payload])
}

/// A box whose size field is 0: it runs to the end of its container.
pub(crate) fn to_end_box(box_type: &str, payload_parts: &[&[u8]]) -> Vec<u8> {
    concat(&[&uint32(0), &ascii(box_type), &concat(payload_parts)])
}

/// An `hdlr` box with the given handler type ("vide", "soun").
pub(crate) fn handler(handler_type: &str) -> Vec<u8> {
    box_of("hdlr", &[&[0; 8], &ascii(handler_type), &[0; 12], &[0; 1]])
}

/// A video sample entry: 78 fixed bytes (colour table id -1 at the end, like every real file),
/// then the given child boxes.
pub(crate) fn video_sample_entry(box_type: &str, child_boxes_and_trailer: &[&[u8]]) -> Vec<u8> {
    box_of(box_type, &[&video_sample_entry_fixed_fields(-1), &concat(child_boxes_and_trailer)])
}

/// (`color_table_id` defaults to -1 in the C#.)
pub(crate) fn video_sample_entry_fixed_fields(color_table_id: i16) -> Vec<u8> {
    let mut fixed_fields = vec![0_u8; 78];
    fixed_fields[7] = 1; // data reference index
    fixed_fields[24..26].copy_from_slice(&256_u16.to_be_bytes()); // width
    fixed_fields[26..28].copy_from_slice(&128_u16.to_be_bytes()); // height
    fixed_fields[74..76].copy_from_slice(&24_u16.to_be_bytes()); // depth
    fixed_fields[76..78].copy_from_slice(&color_table_id.to_be_bytes());
    fixed_fields
}

/// A made-up codec configuration child box, standing in for avcC/hvcC.
pub(crate) fn codec_configuration() -> Vec<u8> {
    box_of("avcC", &[&[1, 2, 3, 4, 5, 6, 7]])
}

pub(crate) fn sample_description(entries: &[&[u8]]) -> Vec<u8> {
    box_of("stsd", &[&[0; 4], &uint32(entries.len() as u32), &concat(entries)])
}

pub(crate) fn chunk_offsets_32(offsets: &[u32]) -> Vec<u8> {
    let entries: Vec<u8> = offsets.iter().flat_map(|&offset| uint32(offset)).collect();
    box_of("stco", &[&[0; 4], &uint32(offsets.len() as u32), &entries])
}

pub(crate) fn chunk_offsets_64(offsets: &[u64]) -> Vec<u8> {
    let entries: Vec<u8> = offsets.iter().flat_map(|&offset| uint64(offset)).collect();
    box_of("co64", &[&[0; 4], &uint32(offsets.len() as u32), &entries])
}

/// A `trak` with the path trak/mdia/(hdlr, minf/stbl/(stsd, chunk offsets)).
pub(crate) fn track(handler_type: &str, sample_description: &[u8], chunk_offsets: &[u8]) -> Vec<u8> {
    box_of(
        "trak",
        &[
            &box_of("tkhd", &[&[0; 12]]),
            &box_of(
                "mdia",
                &[
                    &box_of("mdhd", &[&[0; 12]]),
                    &handler(handler_type),
                    &box_of("minf", &[&box_of("stbl", &[sample_description, chunk_offsets])]),
                ],
            ),
        ],
    )
}

/// An audio track; its sample entry is opaque to the code under test.
pub(crate) fn audio_track(chunk_offsets: &[u8]) -> Vec<u8> {
    track("soun", &sample_description(&[&box_of("mp4a", &[&[0; 28]])]), chunk_offsets)
}

pub(crate) fn video_track(chunk_offsets: &[u8], sample_entry_children: &[&[u8]]) -> Vec<u8> {
    track("vide", &sample_description(&[&video_sample_entry("avc1", sample_entry_children)]), chunk_offsets)
}

/// Fails the test if the box tree is not consistent all the way down to the video sample entry.
pub(crate) fn read_metadata_strictly(movie_box: &[u8]) -> SphericalVideoMetadata {
    // Every level is parsed strictly (children must fill their parent exactly), so a size that
    // was not updated on any ancestor makes this fail.
    for chunk_offset_box in movie_box_navigator::find_chunk_offset_boxes(movie_box).unwrap() {
        assert!(chunk_offset_box.end_offset() <= movie_box.len() as i64);
    }

    vr180_metadata_reader::read_from_movie_box(movie_box).unwrap()
}
