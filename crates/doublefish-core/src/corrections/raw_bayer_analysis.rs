//! Port of src/DoubleFish.Core/Corrections/RawBayerAnalysis.cs.
//!
//! Reads two green samples per Bayer cell from an uncompressed camera-sized DNG.

use std::io::Read;

use super::{raw_analysis_frame_reader, throw_if_cancellation_requested, Result};
use crate::calibration::tiff_reader::{TiffDirectory, TiffReader};
use crate::CancellationToken;

/// `Array.MaxLength`.
const ARRAY_MAX_LENGTH: u64 = 0x7FFF_FFC7;

/// `RawBayerAnalysis.TryReadAsync`: the analysis proxy of the green samples, or `None` when the
/// file is not a DNG of the expected layout. Fails with [`super::Error::Io`] when the file cannot
/// be opened or read.
pub(crate) fn try_read(
    path: &str,
    width: i32,
    height: i32,
    output_width: i32,
    output_height: i32,
    cancellation_token: &CancellationToken,
) -> Result<Option<Vec<f32>>> {
    if width % 2 != 0 || height % 2 != 0 || output_width > width / 2 || output_height > height / 2 {
        return Ok(None);
    }

    let mut file = std::fs::File::open(path)?;
    let file_length = file.metadata()?.len();
    if file_length < 8 || file_length > ARRAY_MAX_LENGTH {
        return Ok(None);
    }

    let length = file_length as usize;
    let mut content = vec![0_u8; length];
    throw_if_cancellation_requested(cancellation_token)?;
    file.read_exact(&mut content)?;
    try_read_green(&content, width, height, output_width, output_height, cancellation_token)
}

fn try_read_green(
    content: &[u8],
    width: i32,
    height: i32,
    output_width: i32,
    output_height: i32,
    cancellation_token: &CancellationToken,
) -> Result<Option<Vec<f32>>> {
    let Some(reader) = TiffReader::try_create(content) else {
        return Ok(None);
    };
    let Some(directory) = reader.try_read_directory(reader.first_directory_offset()) else {
        return Ok(None);
    };

    let stored_width = read_scalar(&reader, &directory, 256);
    let stored_height = read_scalar(&reader, &directory, 257);
    let rows_per_strip = read_scalar(&reader, &directory, 278);
    if stored_width < width
        || stored_height < height
        || rows_per_strip <= 0
        || read_scalar(&reader, &directory, 258) != 16
        || read_scalar(&reader, &directory, 259) != 1
        || read_scalar(&reader, &directory, 262) != 32803
        || read_scalar(&reader, &directory, 277) != 1
        || read_values(&reader, &directory, 33421, 2).as_deref() != Some(&[2, 2])
    {
        return Ok(None);
    }

    let Some(pattern) = directory.get(&33422).and_then(|cfa_tag| reader.try_get_value_bytes(*cfa_tag)) else {
        return Ok(None);
    };
    if pattern.len() != 4 {
        return Ok(None);
    }

    let Some(area) = read_values(&reader, &directory, 50829, 4) else {
        return Ok(None);
    };
    let &[top, left, bottom, right] = area.as_slice() else {
        return Ok(None);
    };
    // The C# compares the unsigned 32-bit values with the signed ones as 64-bit numbers; the
    // differences are unsigned and are taken only after the order was checked.
    if i64::from(bottom) > i64::from(stored_height)
        || i64::from(right) > i64::from(stored_width)
        || bottom <= top
        || right <= left
        || i64::from(bottom.wrapping_sub(top)) != i64::from(height)
        || i64::from(right.wrapping_sub(left)) != i64::from(width)
    {
        return Ok(None);
    }

    // Each row of an RGB Bayer pattern has one green sample in its two-column repeat.
    let green_in_first_row = pattern[..2].iter().position(|&colour| colour == 1);
    let green_in_second_row = pattern[2..].iter().position(|&colour| colour == 1);
    let (Some(green_in_first_row), Some(green_in_second_row)) = (green_in_first_row, green_in_second_row) else {
        return Ok(None);
    };
    if green_in_first_row == green_in_second_row || !pattern.contains(&0) || !pattern.contains(&2) {
        return Ok(None);
    }

    let strip_count = (stored_height - 1) / rows_per_strip + 1;
    let strips = read_values(&reader, &directory, 273, strip_count);
    let byte_counts = read_values(&reader, &directory, 279, strip_count);
    let (Some(strips), Some(byte_counts)) = (strips, byte_counts) else {
        return Ok(None);
    };
    if strips.len() != strip_count as usize || byte_counts.len() != strip_count as usize {
        return Ok(None);
    }

    let half_width = width / 2;
    let half_height = height / 2;
    let mut green = vec![0_u16; (half_width * half_height) as usize];
    let green_in_top_row = if (top & 1) == 0 { green_in_first_row } else { green_in_second_row };
    let first_shift = green_in_top_row ^ (left & 1) as usize;
    let second_shift = first_shift ^ 1;
    let little_endian = reader.is_little_endian();
    // `MemoryMarshal.Cast<byte, ushort>` and the swap for the other byte order: a sample is two
    // bytes in the byte order of the file.
    let word = |row: &[u8], index: usize| {
        let bytes = [row[2 * index], row[2 * index + 1]];
        if little_endian { u16::from_le_bytes(bytes) } else { u16::from_be_bytes(bytes) }
    };
    let read_row = |row: i32| -> Option<&[u8]> {
        let strip = (row / rows_per_strip) as usize;
        let row_bytes = i64::from(width) * 2;
        let inside = (i64::from(row % rows_per_strip) * i64::from(stored_width) + i64::from(left)) * 2;
        let offset = i64::from(strips[strip]) + inside;
        if inside + row_bytes <= i64::from(byte_counts[strip]) && offset + row_bytes <= content.len() as i64 {
            Some(&content[offset as usize..(offset + row_bytes) as usize])
        } else {
            None
        }
    };
    for row in 0..half_height {
        throw_if_cancellation_requested(cancellation_token)?;
        let y = top as i32 + row * 2;
        let (Some(first), Some(second)) = (read_row(y), read_row(y + 1)) else {
            return Ok(None);
        };
        // The C# takes an empty span for a row outside its strip; a frame without columns has none either.
        if first.is_empty() || second.is_empty() {
            return Ok(None);
        }

        for column in 0..half_width as usize {
            let a = i32::from(word(first, column * 2 + first_shift));
            let b = i32::from(word(second, column * 2 + second_shift));
            green[row as usize * half_width as usize + column] = ((a + b + 1) / 2) as u16;
        }
    }

    // Keep sensor offsets intact here. The matching stage removes
    // patch means, and shadow clipping can otherwise erase texture.
    raw_analysis_frame_reader::build_proxy(
        &green,
        half_width,
        half_height,
        output_width,
        output_height,
        1,
        0,
        cancellation_token,
        16.0,
    )
    .map(Some)
}

fn read_values(reader: &TiffReader<'_>, directory: &TiffDirectory, name: u16, count: i32) -> Option<Vec<u32>> {
    let entry = directory.get(&name)?;
    if i64::from(entry.count) <= i64::from(count) {
        reader.read_u32_values(*entry, count.max(0) as usize)
    } else {
        None
    }
}

fn read_scalar(reader: &TiffReader<'_>, directory: &TiffDirectory, name: u16) -> i32 {
    const MAX_REPEATED_ROWS_PER_STRIP: i32 = 32768;
    match read_values(reader, directory, name, if name == 278 { MAX_REPEATED_ROWS_PER_STRIP } else { 1 }) {
        Some(values) if !values.is_empty() && values[0] <= i32::MAX as u32 => values[0] as i32,
        _ => 0,
    }
}
