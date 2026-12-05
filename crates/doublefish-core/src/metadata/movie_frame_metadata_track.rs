//! Port of src/DoubleFish.Core/Metadata/MovieFrameMetadataTrack.cs.

use std::fs::File;
use std::path::Path;

use super::box_header::BoxHeader;
use super::movie_file_layout::MovieFileLayout;
use super::{
    box_parser, movie_box_navigator, open_for_reading, read_exactly, read_u32_be, read_u64_be, set_position,
    throw_if_cancellation_requested, Error, Result,
};
use crate::CancellationToken;

const MAXIMUM_MOVIE_BYTES: i64 = 16 * 1024 * 1024;
const MAXIMUM_SAMPLE_BYTES: u32 = 64 * 1024;
const MAXIMUM_SAMPLES: u32 = 1_000_000;
const FULL_BOX_HEADER_BYTES: i32 = 8; // version/flags and entry count.

/// Indexes a frame-aligned metadata track and reads its small samples on demand.
///
/// The file stays open until the value is dropped (the C# class is `IDisposable`).
#[derive(Debug)]
pub(crate) struct MovieFrameMetadataTrack {
    input: File,
    /// Offset in the file and length of every sample, in frame order.
    samples: Vec<(i64, i32)>,
}

impl MovieFrameMetadataTrack {
    /// Number of samples (frames) in the track.
    pub(crate) fn count(&self) -> i32 {
        self.samples.len() as i32
    }

    /// Opens the first track of the movie at `path` that has a sample entry of the given type.
    /// `None` when there is none, or when the file is not a movie this code can index (the C#
    /// swallows `EndOfStreamException`, `InvalidDataException`, `NotSupportedException` and
    /// `OverflowException` here).
    pub(crate) fn try_open(path: &Path, sample_entry_type: &str, cancellation_token: &CancellationToken) -> Result<Option<MovieFrameMetadataTrack>> {
        throw_if_cancellation_requested(cancellation_token)?;
        let mut input = open_for_reading(path)?;
        match find_samples_in_file(&mut input, sample_entry_type) {
            Ok(Some(samples)) => Ok(Some(MovieFrameMetadataTrack { input, samples })),
            Ok(None) | Err(Error::EndOfStream(_) | Error::InvalidData(_) | Error::NotSupported(_) | Error::Overflow) => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Reads the sample of one frame and hands it to `parse` (the C# delegate
    /// `FrameMetadataParser<T>`). `None` for a frame outside the track, for a sample that the file
    /// no longer holds, and when `parse` finds nothing.
    pub(crate) fn read<T>(
        &self,
        frame_index: i64,
        parse: impl FnOnce(&[u8]) -> Option<T>,
        cancellation_token: &CancellationToken,
    ) -> Result<Option<T>> {
        if frame_index < 0 || frame_index >= self.samples.len() as i64 {
            return Ok(None);
        }

        let (offset, length) = self.samples[frame_index as usize];
        let length = length as usize;
        let mut sample = vec![0_u8; length];
        let mut filled = 0;
        while filled < length {
            throw_if_cancellation_requested(cancellation_token)?;
            let read = match read_at(&self.input, &mut sample[filled..], offset as u64 + filled as u64) {
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                other => other?,
            };
            if read == 0 {
                return Ok(None);
            }

            filled += read;
        }

        Ok(parse(&sample))
    }
}

/// `RandomAccess.Read`: reads at a position of the file without moving its file pointer, so that
/// several frames can be read at once.
#[cfg(windows)]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(file, buffer, offset)
}

#[cfg(not(windows))]
fn read_at(file: &File, buffer: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buffer, offset)
}

/// The part of the C# `TryOpenAsync` inside its `try` block.
fn find_samples_in_file(input: &mut File, sample_entry_type: &str) -> Result<Option<Vec<(i64, i32)>>> {
    let layout = MovieFileLayout::read(input)?;
    if layout.movie_box.total_size_bytes > MAXIMUM_MOVIE_BYTES {
        return Ok(None);
    }

    let mut movie = vec![0_u8; layout.movie_box.total_size_bytes as usize];
    set_position(input, layout.movie_box.offset)?;
    read_exactly(input, &mut movie)?;
    find_samples(&movie, layout.file_length_bytes, sample_entry_type)
}

fn find_samples(movie: &[u8], file_length: i64, sample_entry_type: &str) -> Result<Option<Vec<(i64, i32)>>> {
    let root = movie_box_navigator::parse_movie_box(movie)?;
    for track in box_parser::read_children(movie, root)? {
        if track.box_type != "trak" {
            continue;
        }
        let Some(media) = box_parser::find_child(movie, track, "mdia")? else {
            continue;
        };
        let Some(info) = box_parser::find_child(movie, media, "minf")? else {
            continue;
        };
        let Some(table) = box_parser::find_child(movie, info, "stbl")? else {
            continue;
        };
        let Some(description) = box_parser::find_child(movie, table, "stsd")? else {
            continue;
        };
        if description.payload_size_bytes() < i64::from(FULL_BOX_HEADER_BYTES) {
            continue;
        }

        let entries =
            box_parser::read_boxes(movie, description.payload_offset() + i64::from(FULL_BOX_HEADER_BYTES), description.end_offset())?;
        if let Some(index) = entries.iter().position(|entry| entry.box_type == sample_entry_type) {
            return read_index(movie, table, index as u32 + 1, file_length);
        }
    }

    Ok(None)
}

fn read_index(movie: &[u8], table: BoxHeader, sample_description_index: u32, file_length: i64) -> Result<Option<Vec<(i64, i32)>>> {
    const HEADER: usize = FULL_BOX_HEADER_BYTES as usize;

    let Some(chunk_map) = box_parser::find_child(movie, table, "stsc")? else {
        return Ok(None);
    };
    let Some(sizes_box) = box_parser::find_child(movie, table, "stsz")? else {
        return Ok(None);
    };
    let chunks_box = match box_parser::find_child(movie, table, "co64")? {
        Some(found) => found,
        None => match box_parser::find_child(movie, table, "stco")? {
            Some(found) => found,
            None => return Ok(None),
        },
    };

    let sizes = box_parser::slice_payload(movie, sizes_box);
    let chunks = box_parser::slice_payload(movie, chunks_box);
    let map = box_parser::slice_payload(movie, chunk_map);
    if sizes.len() < 12 || chunks.len() < HEADER || map.len() < HEADER {
        return Ok(None);
    }

    let fixed_bytes = read_u32_be(&sizes[4..]);
    let sample_count = read_u32_be(&sizes[8..]);
    let chunk_count = read_u32_be(&chunks[4..]);
    let map_count = read_u32_be(&map[4..]);
    let chunk_bytes: i32 = if chunks_box.box_type == "co64" { 8 } else { 4 };
    let map_end = i64::from(FULL_BOX_HEADER_BYTES) + i64::from(map_count) * 12;
    if sample_count == 0
        || sample_count > MAXIMUM_SAMPLES
        || chunk_count == 0
        || map_count == 0
        || (fixed_bytes == 0 && 12 + i64::from(sample_count) * 4 > sizes.len() as i64)
        || i64::from(FULL_BOX_HEADER_BYTES) + i64::from(chunk_count) * i64::from(chunk_bytes) > chunks.len() as i64
        || map_end > map.len() as i64
    {
        return Ok(None);
    }

    let mut samples: Vec<(i64, i32)> = Vec::with_capacity(sample_count as usize);
    let mut next_first_chunk = 1_u32;
    let mut per_chunk = 0_u32;
    let mut map_offset = HEADER;
    for chunk in 1..=chunk_count {
        if chunk == next_first_chunk {
            let entry = &map[map_offset..map_offset + 12];
            if read_u32_be(entry) != chunk || read_u32_be(&entry[8..]) != sample_description_index {
                return Ok(None);
            }

            per_chunk = read_u32_be(&entry[4..]);
            map_offset += 12;
            next_first_chunk = if (map_offset as i64) < map_end { read_u32_be(&map[map_offset..]) } else { u32::MAX };
            if per_chunk == 0 || next_first_chunk <= chunk {
                return Ok(None);
            }
        }

        // `checked(FullBoxHeaderBytes + (int)(chunk - 1) * chunkBytes)`.
        let chunk_index = i32::try_from(chunk - 1)
            .ok()
            .and_then(|index| index.checked_mul(chunk_bytes))
            .and_then(|index| index.checked_add(FULL_BOX_HEADER_BYTES))
            .ok_or(Error::Overflow)? as usize;
        let mut offset = if chunk_bytes == 8 {
            i64::try_from(read_u64_be(&chunks[chunk_index..])).map_err(|_| Error::Overflow)?
        } else {
            i64::from(read_u32_be(&chunks[chunk_index..]))
        };
        for _ in 0..per_chunk {
            let sample_index = samples.len();
            if sample_index >= sample_count as usize {
                return Ok(None);
            }

            let size = if fixed_bytes != 0 { fixed_bytes } else { read_u32_be(&sizes[12 + sample_index * 4..]) };
            if size == 0 || size > MAXIMUM_SAMPLE_BYTES || offset < 0 || offset > file_length - i64::from(size) {
                return Ok(None);
            }

            samples.push((offset, size as i32));
            offset += i64::from(size);
        }
    }

    Ok((samples.len() == sample_count as usize).then_some(samples))
}
