//! Port of src/DoubleFish.Core/Metadata/FrameTimecodeWriter.cs.
//!
//! Expands an FFmpeg start-only timecode track on a constant-rate camera export.

use std::fs::File;
use std::io::{Seek, Write};
use std::path::Path;

use super::box_header::BoxHeader;
use super::movie_box_navigator::VideoSampleDescriptionLocation;
use super::movie_file_layout::MovieFileLayout;
use super::{
    box_parser, box_writer, chunk_offset_table, movie_box_navigator, open_for_rewriting, read_exactly, read_i32_be, read_i64_be,
    read_u32_be, set_length, set_position, throw_if_cancellation_requested, Error, Result,
};
use crate::CancellationToken;

const FRAME_NUMBER_BYTES: u32 = size_of::<i32>() as u32;
const TIMECODE_HANDLER: &str = "tmcd";

/// QuickTime file format and Apple Technical Note TN2174. A timecode media sample holds a
/// big-endian signed frame count, including for drop-frame labels. FFmpeg supplies the first
/// count and the track reference. A second mdat holds the new samples without moving media.
pub(crate) fn expand(path: &Path, cancellation_token: &CancellationToken) -> Result<()> {
    let mut file = open_for_rewriting(path)?;
    let layout = MovieFileLayout::read(&mut file)?;
    if !layout.movie_box_is_last() {
        return Ok(());
    }

    let original_movie = layout.read_movie_box(&mut file)?;
    let Some(timecode) = movie_box_navigator::find_first_sample_description(&original_movie, TIMECODE_HANDLER)? else {
        return Ok(());
    };

    let table = timecode.ancestors[timecode.ancestors.len() - 1];
    let Some((timecode_samples, track_duration)) = try_read_timing(&original_movie, table)? else {
        return Ok(());
    };
    if timecode_samples != 1 {
        return Ok(());
    }

    let video = movie_box_navigator::find_first_video_sample_description(&original_movie)?;
    let Some((frame_count, video_frame_step)) = try_read_timing(&original_movie, video.ancestors[video.ancestors.len() - 1])? else {
        return Ok(());
    };
    if frame_count <= 1
        || track_duration % frame_count != 0
        || u64::from(video_frame_step) * u64::from(read_time_scale(&original_movie, &timecode)?)
            != u64::from(track_duration / frame_count) * u64::from(read_time_scale(&original_movie, &video)?)
        || frame_count > (u32::MAX - box_parser::COMPACT_HEADER_SIZE_BYTES as u32) / FRAME_NUMBER_BYTES
    {
        return Ok(());
    }

    let offsets = match box_parser::find_child(&original_movie, table, chunk_offset_table::OFFSETS_64_BOX_TYPE)? {
        Some(found) => Some(found),
        None => box_parser::find_child(&original_movie, table, chunk_offset_table::OFFSETS_32_BOX_TYPE)?,
    };
    let Some(offsets) = offsets else {
        return Ok(());
    };
    let Some(sample_position) = read_single_chunk_offset(&original_movie, offsets) else {
        return Ok(());
    };
    if sample_position < 0 || sample_position > layout.movie_box.offset - i64::from(FRAME_NUMBER_BYTES) {
        return Ok(());
    }

    let mut media_header = [0_u8; box_parser::COMPACT_HEADER_SIZE_BYTES as usize];
    set_position(&mut file, sample_position)?;
    read_exactly(&mut file, &mut media_header[..FRAME_NUMBER_BYTES as usize])?;
    let first_frame_number = read_i32_be(&media_header);
    if i64::from(first_frame_number) + i64::from(frame_count) - 1 > i64::from(i32::MAX) {
        return Ok(());
    }

    let new_movie = replace_sample_table(
        &original_movie,
        &timecode,
        frame_count,
        track_duration / frame_count,
        layout.movie_box.offset + media_header.len() as i64,
    )?;
    let media_size = (media_header.len() as u32).wrapping_add(frame_count.wrapping_mul(FRAME_NUMBER_BYTES));
    media_header[..4].copy_from_slice(&media_size.to_be_bytes());
    media_header[4..].copy_from_slice(b"mdat");

    let written = (|| -> Result<()> {
        set_position(&mut file, layout.movie_box.offset)?;
        file.write_all(&media_header)?;
        write_samples(&mut file, first_frame_number, frame_count, cancellation_token)?;
        file.write_all(&new_movie)?;
        let position = file.stream_position()?;
        set_length(&file, position as i64)
    })();
    if written.is_err() {
        // Put the old index back; like the C#, a failure of this replaces the first error.
        set_position(&mut file, layout.movie_box.offset)?;
        file.write_all(&original_movie)?;
        set_length(&file, layout.file_length_bytes)?;
    }

    written
}

/// The sample count and sample duration of a sample table whose `stts` box has exactly one run,
/// or `None` (the C# returns false).
fn try_read_timing(movie: &[u8], table: BoxHeader) -> Result<Option<(u32, u32)>> {
    let Some(timing) = box_parser::find_child(movie, table, "stts")?.filter(|found| found.payload_size_bytes() == 16) else {
        return Ok(None);
    };

    let payload = box_parser::slice_payload(movie, timing);
    if read_u32(payload, 4) != 1 {
        return Ok(None);
    }

    let count = read_u32(payload, 8);
    let duration = read_u32(payload, 12);
    Ok((count > 0 && duration > 0).then_some((count, duration)))
}

fn read_time_scale(movie: &[u8], track: &VideoSampleDescriptionLocation) -> Result<u32> {
    let Some(header) = box_parser::find_child(movie, track.ancestors[2], "mdhd")? else {
        return Err(Error::InvalidData("The track has no media header.".to_string()));
    };

    let fields = box_parser::slice_payload(movie, header);
    if fields.len() < 24 || fields[0] > 1 {
        return Err(Error::InvalidData("The track has an invalid media header.".to_string()));
    }

    let scale = read_u32(fields, if fields[0] == 1 { 20 } else { 12 });
    if scale > 0 {
        Ok(scale)
    } else {
        Err(Error::InvalidData("The track timescale is zero.".to_string()))
    }
}

fn read_single_chunk_offset(movie: &[u8], offsets: BoxHeader) -> Option<i64> {
    let wide_offsets = offsets.box_type == chunk_offset_table::OFFSETS_64_BOX_TYPE;
    let payload = box_parser::slice_payload(movie, offsets);
    if payload.len() != (if wide_offsets { 16 } else { 12 }) || read_u32(payload, 4) != 1 {
        return None;
    }

    Some(if wide_offsets { read_i64_be(&payload[8..]) } else { i64::from(read_u32(payload, 8)) })
}

fn replace_sample_table(
    movie: &[u8],
    timecode: &VideoSampleDescriptionLocation,
    count: u32,
    frame_step: u32,
    chunk_position: i64,
) -> Result<Vec<u8>> {
    let table = timecode.ancestors[timecode.ancestors.len() - 1];
    let chunk_offsets = words(&[0, 1, ((chunk_position as u64) >> 32) as u32, chunk_position as u32]);
    let mut boxes: Vec<Vec<u8>> = Vec::new();
    for child in box_parser::read_children(movie, table)? {
        let built = if child.box_type == "stts" {
            box_writer::build_box("stts", &[&words(&[0, 1, count, frame_step])])?
        } else if child.box_type == "stsc" {
            box_writer::build_box("stsc", &[&words(&[0, 1, 1, count, 1])])?
        } else if child.box_type == "stsz" {
            box_writer::build_box("stsz", &[&words(&[0, FRAME_NUMBER_BYTES, count])])?
        } else if child.box_type == "stco" || child.box_type == "co64" {
            box_writer::build_box("co64", &[&chunk_offsets])?
        } else {
            box_parser::slice_box(movie, child).to_vec()
        };
        boxes.push(built);
    }

    let parts: Vec<&[u8]> = boxes.iter().map(Vec::as_slice).collect();
    let replacement = box_writer::build_box("stbl", &parts)?;
    let before = table.offset as usize;
    let after = table.end_offset() as usize;
    let change = replacement.len() as i64 - table.total_size_bytes;
    let mut result = Vec::with_capacity((movie.len() as i64 + change) as usize);
    result.extend_from_slice(&movie[..before]);
    result.extend_from_slice(&replacement);
    result.extend_from_slice(&movie[after..]);
    for header in &timecode.ancestors[..timecode.ancestors.len() - 1] {
        box_writer::add_to_box_size(&mut result, header.offset, change)?;
    }

    Ok(result)
}

fn write_samples(output: &mut File, first: i32, count: u32, cancellation_token: &CancellationToken) -> Result<()> {
    let mut buffer = vec![0_u8; 64 * 1024];
    let mut index = 0_u32;
    while index < count {
        throw_if_cancellation_requested(cancellation_token)?;
        let frames = ((buffer.len() / FRAME_NUMBER_BYTES as usize) as i64).min(i64::from(count) - i64::from(index)) as usize;
        for i in 0..frames {
            let frame_number = (i64::from(first) + i64::from(index) + i as i64) as i32;
            let start = i * FRAME_NUMBER_BYTES as usize;
            buffer[start..start + FRAME_NUMBER_BYTES as usize].copy_from_slice(&frame_number.to_be_bytes());
        }
        output.write_all(&buffer[..frames * FRAME_NUMBER_BYTES as usize])?;
        index += frames as u32;
    }

    Ok(())
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    read_u32_be(&bytes[offset..])
}

fn words(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_be_bytes()).collect()
}
