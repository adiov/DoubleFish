//! Port of src/DoubleFish.Core/FFmpeg/CinemaRawSampleFormat.cs.
//!
//! Reads the decoded sensor precision and active crop from the CRM video sample entry.
//!
//! `CinemaRawCrop` is declared in `api::media_info` (`MediaInfo` holds one, and the `api` module
//! is also built without this one); it is re-exported here, where the C# declares it.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

pub(crate) use crate::api::media_info::CinemaRawCrop;
use crate::metadata::box_header::BoxHeader;
use crate::metadata::movie_file_layout::MovieFileLayout;
use crate::metadata::{box_parser, movie_box_navigator, visual_sample_entry};
use crate::CancellationToken;

use super::{throw_if_cancellation_requested, Error, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct CinemaRawSampleInfo {
    pub(crate) bit_depth: Option<i32>,
    pub(crate) crop: Option<CinemaRawCrop>,
}

const MAX_SAMPLE_INDEX_BYTES: i64 = 16 * 1024 * 1024;
const SAMPLE_DESCRIPTION_FIELDS_BYTES: i64 = 8;
const CRX_VISUAL_EXTENSION_BYTES: i64 = 4;

/// Reads the sample information of a CRM file. A file whose boxes cannot be read gives the
/// default (nothing known); a file that cannot be opened is an error.
pub(crate) fn try_read(path: &str, cancellation_token: &CancellationToken) -> Result<CinemaRawSampleInfo> {
    let mut file = File::open(path)?;
    match read(&mut file, cancellation_token) {
        Err(Error::InvalidData(_) | Error::EndOfStream(_) | Error::NotSupported(_)) => Ok(CinemaRawSampleInfo::default()),
        other => other,
    }
}

fn read(file: &mut File, cancellation_token: &CancellationToken) -> Result<CinemaRawSampleInfo> {
    let movie = MovieFileLayout::read(file)?.movie_box;
    if movie.total_size_bytes > MAX_SAMPLE_INDEX_BYTES {
        return Ok(CinemaRawSampleInfo::default());
    }

    let mut index = vec![0_u8; movie.total_size_bytes as usize];
    file.seek(SeekFrom::Start(movie.offset as u64))?;
    throw_if_cancellation_requested(cancellation_token)?;
    file.read_exact(&mut index).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::EndOfStream("Unable to read beyond the end of the stream.".to_string())
        } else {
            Error::Io(error)
        }
    })?;
    read_sample_info(&index)
}

fn read_sample_info(index: &[u8]) -> Result<CinemaRawSampleInfo> {
    let description = movie_box_navigator::find_first_video_sample_description(index)?.sample_description_box;
    for entry in box_parser::read_boxes(index, description.payload_offset() + SAMPLE_DESCRIPTION_FIELDS_BYTES, description.end_offset())? {
        if entry.box_type != "CRAW" {
            continue;
        }

        // Canon puts two 16-bit image flags after the standard visual sample entry prefix and
        // before its compression properties.
        let start = entry.payload_offset() + i64::from(visual_sample_entry::FIXED_FIELDS_SIZE_BYTES) + CRX_VISUAL_EXTENSION_BYTES;
        let mut depth = None;
        let mut crop = None;
        for field in box_parser::read_boxes(index, start, entry.end_offset())? {
            if field.box_type == "CMP1" {
                depth = read_compression_bit_depth(box_parser::slice_payload(index, field));
            } else if field.box_type == "CDI1" {
                crop = read_active_crop(index, field)?;
            }
        }

        return Ok(CinemaRawSampleInfo { bit_depth: depth, crop });
    }

    Ok(CinemaRawSampleInfo::default())
}

fn read_active_crop(index: &[u8], field: BoxHeader) -> Result<Option<CinemaRawCrop>> {
    const FULL_BOX_FLAGS_BYTES: i64 = 4;
    let child_start = field.payload_offset() + FULL_BOX_FLAGS_BYTES;
    if child_start > field.end_offset() {
        return Ok(None);
    }

    for child in box_parser::read_boxes(index, child_start, field.end_offset())? {
        const SMALL_IAD_PAYLOAD_BYTES: i64 = 32;
        if child.box_type != "IAD1" || child.payload_size_bytes() != SMALL_IAD_PAYLOAD_BYTES {
            continue;
        }

        let payload = box_parser::slice_payload(index, child);
        let read_u16 = |offset: usize| i32::from(u16::from_be_bytes([payload[offset], payload[offset + 1]]));
        let sensor_width = read_u16(4);
        let sensor_height = read_u16(6);
        let left = read_u16(16);
        let top = read_u16(18);
        let right = read_u16(20);
        let bottom = read_u16(22);
        if right >= left && bottom >= top && right < sensor_width && bottom < sensor_height {
            return Ok(Some(CinemaRawCrop { left, top, width: right - left + 1, height: bottom - top + 1 }));
        }
    }

    Ok(None)
}

pub(crate) fn read_compression_bit_depth(header: &[u8]) -> Option<i32> {
    const BITS_OFFSET: usize = 24;
    const PLANES_OFFSET: usize = 25;
    const ENCODING_OFFSET: usize = 26;
    const EXTENSIONS_OFFSET: usize = 32;
    const PRECISION_FLAG_OFFSET: usize = 56;
    const PRECISION_OFFSET: usize = 84;
    if header.len() <= ENCODING_OFFSET {
        return None;
    }

    let mut bits = i32::from(header[BITS_OFFSET]);
    let has_median_bit_depth = header.len() > PRECISION_OFFSET
        && header[ENCODING_OFFSET] >> 4 == 3
        && header[PLANES_OFFSET] >> 4 == 4
        && (header[EXTENSIONS_OFFSET] & 0x80) != 0
        && (header[PRECISION_FLAG_OFFSET] & 0x40) != 0;
    if has_median_bit_depth {
        bits = i32::from(header[PRECISION_OFFSET]);
    }

    (8..=16).contains(&bits).then_some(bits)
}
