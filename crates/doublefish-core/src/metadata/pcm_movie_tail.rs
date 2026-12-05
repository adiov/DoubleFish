//! Port of src/DoubleFish.Core/Metadata/PcmMovieTail.cs.

use super::box_header::BoxHeader;
use super::{box_parser, box_writer, read_u16_be, read_u32_be, read_u64_be, write_u32_be, Error, Result};

/// Shortens the last chunk of the verified fixed-size PCM sample table without moving any media
/// bytes.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PcmMovieTail {
    ancestors: [BoxHeader; 5],
    chunk_run: BoxHeader,
    timing_count: i32,
    sample_count: i32,
    samples_to_keep: u32,
    last_chunk: u32,
    last_chunk_samples: u32,
    last_chunk_count_offset: Option<i32>,
}

impl PcmMovieTail {
    /// Plans the cut of an audio track to `media_end` samples, or `None` when the track's sample
    /// table is not the plain fixed-size PCM table this code knows how to shorten.
    pub(crate) fn try_plan(movie: &[u8], root: BoxHeader, track: BoxHeader, media: BoxHeader, media_end: u64) -> Result<Option<PcmMovieTail>> {
        let Some(information) = box_parser::find_child(movie, media, "minf")? else {
            return Ok(None);
        };
        let Some(table) = box_parser::find_child(movie, information, "stbl")? else {
            return Ok(None);
        };
        if box_parser::read_children(movie, table)?.len() != 5 {
            return Ok(None);
        }
        let Some(description) = box_parser::find_child(movie, table, "stsd")? else {
            return Ok(None);
        };
        let Some(timing) = box_parser::find_child(movie, table, "stts")?.filter(|found| found.payload_size_bytes() == 16) else {
            return Ok(None);
        };
        let Some(sizes) = box_parser::find_child(movie, table, "stsz")?.filter(|found| found.payload_size_bytes() == 12) else {
            return Ok(None);
        };
        let Some(run) = box_parser::find_child(movie, table, "stsc")?.filter(|found| found.payload_size_bytes() >= 20) else {
            return Ok(None);
        };
        let offsets = match box_parser::find_child(movie, table, "stco")? {
            Some(found) => found,
            None => match box_parser::find_child(movie, table, "co64")? {
                Some(found) => found,
                None => return Ok(None),
            },
        };

        let descriptions = box_parser::slice_payload(movie, description);
        if descriptions.len() < 16 || read(descriptions, 0) != 0 || read(descriptions, 4) != 1 {
            return Ok(None);
        }
        let entries = box_parser::read_boxes(movie, description.payload_offset() + 8, description.end_offset())?;
        if entries.len() != 1 {
            return Ok(None);
        }

        let sample_sizes = box_parser::slice_payload(movie, sizes);
        let total = read(sample_sizes, 8);
        if read(sample_sizes, 0) != 0
            || !is_supported_sample_description(movie, entries[0], read(sample_sizes, 4))?
            || media_end >= u64::from(total)
        {
            return Ok(None);
        }
        let sample_timing = box_parser::slice_payload(movie, timing);
        if read(sample_timing, 0) != 0 || read(sample_timing, 4) != 1 || read(sample_timing, 8) != total || read(sample_timing, 12) != 1 {
            return Ok(None);
        }

        let chunk_offsets = box_parser::slice_payload(movie, offsets);
        if chunk_offsets.len() < 8 || read(chunk_offsets, 0) != 0 {
            return Ok(None);
        }
        let chunk_count = read(chunk_offsets, 4);
        let offset_bytes: i64 = if offsets.box_type == "co64" { 8 } else { 4 };
        if chunk_count == 0 || chunk_offsets.len() as i64 != 8 + i64::from(chunk_count) * offset_bytes {
            return Ok(None);
        }

        let mapping = box_parser::slice_payload(movie, run);
        let runs = read(mapping, 4);
        if read(mapping, 0) != 0 || runs == 0 || mapping.len() as i64 != 8 + 12 * i64::from(runs) || read(mapping, 8) != 1 {
            return Ok(None);
        }

        // A camera edit can create short interior chunks as well as a short final chunk.
        // Walk the complete run table to locate the current last chunk without moving its data.
        let mut mapped_samples = 0_u64;
        let after_last_chunk = u64::from(chunk_count) + 1;
        let last_run = mapping.len() - 12;
        let mut offset = 8;
        while offset <= last_run {
            let first_chunk = read(mapping, offset);
            let samples_per_chunk = read(mapping, offset + 4);
            let next_chunk = if offset == last_run { after_last_chunk } else { u64::from(read(mapping, offset + 12)) };
            if next_chunk <= u64::from(first_chunk)
                || next_chunk > after_last_chunk
                || samples_per_chunk == 0
                || read(mapping, offset + 8) != 1
            {
                return Ok(None);
            }
            mapped_samples =
                mapped_samples.wrapping_add((next_chunk - u64::from(first_chunk)).wrapping_mul(u64::from(samples_per_chunk)));
            offset += 12;
        }

        let last_count = read(mapping, last_run + 4);
        let before_last = mapped_samples.wrapping_sub(u64::from(last_count));
        if mapped_samples != u64::from(total) || media_end <= before_last {
            return Ok(None);
        }

        let count_offset = (read(mapping, last_run) == chunk_count).then(|| run.payload_offset() as i32 + last_run as i32 + 4);
        Ok(Some(PcmMovieTail {
            ancestors: [root, track, media, information, table],
            chunk_run: run,
            timing_count: timing.payload_offset() as i32 + 8,
            sample_count: sizes.payload_offset() as i32 + 8,
            samples_to_keep: media_end as u32,
            last_chunk: chunk_count,
            last_chunk_samples: (media_end - before_last) as u32,
            last_chunk_count_offset: count_offset,
        }))
    }

    /// Apply multiple planned changes from the last box back so earlier offsets remain valid.
    /// Takes the movie box and returns it changed (the C# edits its argument in place and returns
    /// either it or a longer copy).
    pub(crate) fn apply(&self, mut movie: Vec<u8>) -> Result<Vec<u8>> {
        write(&mut movie, self.timing_count as usize, self.samples_to_keep);
        write(&mut movie, self.sample_count as usize, self.samples_to_keep);
        if let Some(count_offset) = self.last_chunk_count_offset {
            write(&mut movie, count_offset as usize, self.last_chunk_samples);
            return Ok(movie);
        }

        // A separate mapping row reduces the last chunk while leaving every original offset in use.
        const ENTRY_SIZE: i32 = 3 * size_of::<u32>() as i32;
        for ancestor in &self.ancestors {
            box_writer::add_to_box_size(&mut movie, ancestor.offset, i64::from(ENTRY_SIZE))?;
        }
        box_writer::add_to_box_size(&mut movie, self.chunk_run.offset, i64::from(ENTRY_SIZE))?;
        let run_count = self.chunk_run.payload_offset() as usize + 4;
        let new_run_count = read(&movie, run_count).wrapping_add(1);
        write(&mut movie, run_count, new_run_count);

        let insertion = self.chunk_run.end_offset() as usize;
        // `checked(movie.Length + entrySize)`, where the length of a C# array is an int.
        i32::try_from(movie.len()).ok().and_then(|length| length.checked_add(ENTRY_SIZE)).ok_or(Error::Overflow)?;
        let mut row = [0_u8; ENTRY_SIZE as usize];
        write(&mut row, 0, self.last_chunk);
        write(&mut row, 4, self.last_chunk_samples);
        write(&mut row, 8, 1);
        let mut updated = Vec::with_capacity(movie.len() + row.len());
        updated.extend_from_slice(&movie[..insertion]);
        updated.extend_from_slice(&row);
        updated.extend_from_slice(&movie[insertion..]);
        Ok(updated)
    }
}

fn is_supported_sample_description(movie: &[u8], entry: BoxHeader, sample_size: u32) -> Result<bool> {
    if entry.box_type == "in24" {
        return Ok(sample_size == 3);
    }
    if sample_size != 2 && sample_size != 8 {
        return Ok(false);
    }

    let payload = box_parser::slice_payload(movie, entry);
    if entry.box_type == "lpcm" {
        // QuickTime sound description v2, signed packed four-channel 16-bit PCM.
        return Ok(sample_size == 8
            && payload.len() >= 64
            && read16(payload, 8) == 2
            && read(payload, 28) == 72
            && f64::from_bits(read_u64_be(&payload[32..])) == 48000.0
            && read(payload, 40) == 4
            && read(payload, 48) == 16
            && read(payload, 52) == 12
            && read(payload, 56) == 8
            && read(payload, 60) == 1);
    }

    if !(entry.box_type == "ipcm" || entry.box_type == "sowt" || entry.box_type == "twos")
        || payload.len() < 28
        || read16(payload, 8) != 0
        || u32::from(read16(payload, 16)) != sample_size / 2
        || read16(payload, 18) != 16
        || read(payload, 24) != (48000_u32 << 16)
    {
        return Ok(false);
    }

    if entry.box_type != "ipcm" {
        return Ok(true);
    }

    let child_boxes = box_parser::read_boxes(movie, entry.payload_offset() + 28, entry.end_offset())?;
    Ok(child_boxes.into_iter().find(|child| child.box_type == "pcmC").is_some_and(|configuration| {
        configuration.payload_size_bytes() == 6
            && matches!(box_parser::slice_payload(movie, configuration), [0, 0, 0, 0, 0 | 1, 16])
    }))
}

fn read(data: &[u8], offset: usize) -> u32 {
    read_u32_be(&data[offset..])
}

fn read16(data: &[u8], offset: usize) -> u16 {
    read_u16_be(&data[offset..])
}

fn write(data: &mut [u8], offset: usize, value: u32) {
    write_u32_be(&mut data[offset..], value);
}
