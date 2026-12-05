//! Port of src/DoubleFish.Core/Metadata/DpxMetadataWriter.cs.
//!
//! Writes film sequence information and available picture timecodes to DPX headers.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};

use super::{
    open_for_rewriting, read_exactly, read_u32_be, read_u32_le, set_length, set_position, stream_length,
    throw_if_cancellation_requested, write_u32_be, write_u32_le, Error, Result,
};
use crate::api::{Rational, Timecode};
use crate::support::dotnet_path;
use crate::timing::TimecodeCounting;
use crate::CancellationToken;

const GENERIC_HEADER_LENGTH: usize = 1664;
const TELEVISION_HEADER_OFFSET: usize = 1920;
const STANDARD_HEADER_LENGTH: usize = 2048;
const COPY_BUFFER_SIZE: usize = 1024 * 1024;
const FILE_OFFSET_FIELD: usize = 4;
const FILE_LENGTH_FIELD: usize = 16;
const INDUSTRY_HEADER_LENGTH_FIELD: usize = 28;
const COMPONENT_DESCRIPTOR_FIELD: usize = 800;
const TRANSFER_CHARACTERISTIC_FIELD: usize = 801;
const COLORIMETRIC_FIELD: usize = 802;
const BIT_DEPTH_FIELD: usize = 803;
const RGB_DESCRIPTOR: u8 = 50;
const UNSPECIFIED_VIDEO: u8 = 4;
const ELEMENT_OFFSET_FIELD: usize = 808;
const SOURCE_IMAGE_FILE_NAME_FIELD: usize = 1432;
const SOURCE_IMAGE_FILE_NAME_LENGTH: usize = 100;
const FRAME_POSITION_FIELD: usize = GENERIC_HEADER_LENGTH + 48;
const SEQUENCE_LENGTH_FIELD: usize = GENERIC_HEADER_LENGTH + 52;
const HELD_COUNT_FIELD: usize = GENERIC_HEADER_LENGTH + 56;
const FILM_FRAME_RATE_FIELD: usize = GENERIC_HEADER_LENGTH + 60;
const FILM_SHUTTER_ANGLE_FIELD: usize = GENERIC_HEADER_LENGTH + 64;
const TIMECODE_FIELD: usize = TELEVISION_HEADER_OFFSET;
const USER_BITS_FIELD: usize = TELEVISION_HEADER_OFFSET + 4;
const INTERLACE_FIELD: usize = TELEVISION_HEADER_OFFSET + 8;
const TELEVISION_PADDING_FIELD: usize = TELEVISION_HEADER_OFFSET + 11;
const TEMPORAL_SAMPLING_RATE_FIELD: usize = TELEVISION_HEADER_OFFSET + 20;

/// True for the frame rates whose timecode fits the packed television field.
pub(crate) fn supports_rate(frame_rate: Rational) -> bool {
    frame_rate.is_valid() && frame_rate.to_double() <= 60.0
}

/// Split FFmpeg's image2pipe packets while reserving the final metadata header on the first write.
/// The encoder supplies the exact packet length in the DPX header, including any padding.
pub(crate) fn write_stream(
    input: impl Read,
    directory: &Path,
    name: &str,
    first_picture: i32,
    cancellation_token: &CancellationToken,
    mut frame_written: impl FnMut(i64),
) -> Result<i64> {
    let mut input = BufReader::new(input);
    let mut header = [0; STANDARD_HEADER_LENGTH];
    let mut buffer = vec![0; COPY_BUFFER_SIZE];
    let mut frames = 0_i64;
    loop {
        throw_if_cancellation_requested(cancellation_token)?;
        if input.fill_buf()?.is_empty() {
            return Ok(frames);
        }
        read_exactly(&mut input, &mut header[..GENERIC_HEADER_LENGTH])?;
        let little = is_little_endian(&header)?;
        let length = header_u32(&header, FILE_LENGTH_FIELD, little) as usize;
        let offset = header_u32(&header, FILE_OFFSET_FIELD, little) as usize;
        if offset > length || (offset != GENERIC_HEADER_LENGTH && offset < STANDARD_HEADER_LENGTH) {
            return Err(Error::InvalidData("The DPX encoder wrote an invalid packet size or image offset.".to_string()));
        }
        let number = i64::from(first_picture) + frames;
        let mut file = std::fs::File::create_new(directory.join(format!("{name}_{number:08}.dpx")))?;
        if offset == GENERIC_HEADER_LENGTH {
            expand_header(&mut header, little, length as i64)?;
            file.write_all(&header)?;
        } else {
            file.write_all(&header[..GENERIC_HEADER_LENGTH])?;
        }
        let mut remaining = length - GENERIC_HEADER_LENGTH;
        while remaining != 0 {
            throw_if_cancellation_requested(cancellation_token)?;
            let bytes = remaining.min(buffer.len());
            read_exactly(&mut input, &mut buffer[..bytes])?;
            file.write_all(&buffer[..bytes])?;
            remaining -= bytes;
        }
        frames += 1;
        frame_written(frames);
    }
}

fn is_little_endian(header: &[u8]) -> Result<bool> {
    match &header[..4] {
        b"XPDS" => Ok(true),
        b"SDPX" => Ok(false),
        _ => Err(Error::InvalidData("The DPX encoder did not write a valid signature.".to_string())),
    }
}

fn header_u32(header: &[u8], offset: usize, little: bool) -> u32 {
    if little { read_u32_le(&header[offset..]) } else { read_u32_be(&header[offset..]) }
}

fn expand_header(header: &mut [u8; STANDARD_HEADER_LENGTH], little: bool, old_length: i64) -> Result<()> {
    let extra = STANDARD_HEADER_LENGTH - GENERIC_HEADER_LENGTH;
    let new_length = u32::try_from(old_length + extra as i64).map_err(|_| Error::Overflow)?;
    let write = if little { write_u32_le } else { write_u32_be };
    header[8..12].copy_from_slice(b"V2.0");
    write(&mut header[FILE_OFFSET_FIELD..], STANDARD_HEADER_LENGTH as u32);
    write(&mut header[FILE_LENGTH_FIELD..], new_length);
    write(&mut header[INDUSTRY_HEADER_LENGTH_FIELD..], extra as u32);
    write(&mut header[ELEMENT_OFFSET_FIELD..], STANDARD_HEADER_LENGTH as u32);
    header[GENERIC_HEADER_LENGTH..TELEVISION_HEADER_OFFSET].fill(0);
    header[TELEVISION_HEADER_OFFSET..].fill(0xFF);
    Ok(())
}

/// Rewrites the header of every `*.dpx` file in `directory` (in ordinal order of their paths) and
/// returns how many there are. (`r5c_dual_fisheye`, `source_image_path` and
/// `first_picture_number` default to false, null and 1 in the C#.)
pub(crate) fn write_sequence(
    directory: &Path,
    start: Option<Timecode>,
    frame_rate: Rational,
    cancellation_token: &CancellationToken,
    r5c_dual_fisheye: bool,
    source_image_path: Option<&str>,
    first_picture_number: i32,
) -> Result<i32> {
    let mut counting: Option<TimecodeCounting> = None;
    let mut start_index = 0_i64;
    if let Some(timecode) = start {
        if supports_rate(frame_rate) {
            if let Some(counter) = TimecodeCounting::for_rate(frame_rate, timecode.is_drop_frame()) {
                if let Some(frame_number) = counter.try_get_frame_number(timecode) {
                    start_index = frame_number;
                    counting = Some(counter);
                }
            }
        }
    }

    throw_if_cancellation_requested(cancellation_token)?;
    let frames = get_dpx_files(directory)?;
    let mut buffer = Vec::new();
    let mut header = [0_u8; STANDARD_HEADER_LENGTH];
    let source_file_name = source_image_path.map(dotnet_path::get_file_name);

    // `Encoding.ASCII.GetBytes` of the first 99 UTF-16 code units: anything outside ASCII becomes a question mark.
    let source_name: Option<Vec<u8>> = source_file_name.filter(|name| !name.is_empty()).map(|name| {
        name.encode_utf16()
            .take(SOURCE_IMAGE_FILE_NAME_LENGTH - 1)
            .map(|unit| if unit < 0x80 { unit as u8 } else { b'?' })
            .collect()
    });
    for (index, frame) in frames.iter().enumerate() {
        throw_if_cancellation_requested(cancellation_token)?;
        write_frame(
            frame,
            counting.as_ref().map(|counter| counter.get_timecode(start_index + index as i64)),
            frame_rate,
            (first_picture_number as u32).wrapping_add(index as u32),
            frames.len() as u32,
            &mut header,
            &mut buffer,
            cancellation_token,
            r5c_dual_fisheye,
            source_name.as_deref(),
        )?;
    }

    Ok(frames.len() as i32)
}

/// `Directory.GetFiles(directory, "*.dpx")` followed by `Array.Sort(..., StringComparer.Ordinal)`:
/// the files (not folders) whose name ends in ".dpx", compared without regard to case on Windows
/// only, in the order of their UTF-16 code units.
fn get_dpx_files(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut frames = Vec::new();
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let matches = name.len() >= 4
            && name.is_char_boundary(name.len() - 4)
            && if cfg!(windows) { name[name.len() - 4..].eq_ignore_ascii_case(".dpx") } else { name.ends_with(".dpx") };
        if matches && !entry.file_type()?.is_dir() {
            frames.push(entry.path());
        }
    }

    frames.sort_by(|first, second| first.to_string_lossy().encode_utf16().cmp(second.to_string_lossy().encode_utf16()));
    Ok(frames)
}

#[allow(clippy::too_many_arguments)] // The parameter list of the C# method.
fn write_frame(
    path: &Path,
    timecode: Option<Timecode>,
    frame_rate: Rational,
    frame_position: u32,
    sequence_length: u32,
    header: &mut [u8; STANDARD_HEADER_LENGTH],
    buffer: &mut Vec<u8>,
    cancellation_token: &CancellationToken,
    r5c_dual_fisheye: bool,
    source_name: Option<&[u8]>,
) -> Result<()> {
    let mut file = open_for_rewriting(path)?;
    read_exactly(&mut file, &mut header[..GENERIC_HEADER_LENGTH])?;
    let little_endian = is_little_endian(header)?;
    let write = |header: &mut [u8; STANDARD_HEADER_LENGTH], offset: usize, value: u32| {
        if little_endian {
            write_u32_le(&mut header[offset..], value);
        } else {
            write_u32_be(&mut header[offset..], value);
        }
    };

    let old_offset = header_u32(header, FILE_OFFSET_FIELD, little_endian);
    let file_length = stream_length(&mut file)?;
    if old_offset as usize == GENERIC_HEADER_LENGTH {
        // Older files can still be finalized in place. Streamed exports already have room.
        buffer.resize(COPY_BUFFER_SIZE, 0);
        const EXTRA: usize = STANDARD_HEADER_LENGTH - GENERIC_HEADER_LENGTH;
        let old_length = file_length;
        let new_length = old_length + EXTRA as i64;
        set_length(&file, new_length)?;
        let mut position = old_length;
        while position > GENERIC_HEADER_LENGTH as i64 {
            throw_if_cancellation_requested(cancellation_token)?;
            let bytes = (position - GENERIC_HEADER_LENGTH as i64).min(buffer.len() as i64) as usize;
            position -= bytes as i64;
            set_position(&mut file, position)?;
            read_exactly(&mut file, &mut buffer[..bytes])?;
            set_position(&mut file, position + EXTRA as i64)?;
            file.write_all(&buffer[..bytes])?;
        }

        expand_header(header, little_endian, old_length)?;
    } else if old_offset as usize >= STANDARD_HEADER_LENGTH && i64::from(old_offset) <= file_length {
        set_position(&mut file, GENERIC_HEADER_LENGTH as i64)?;
        read_exactly(&mut file, &mut header[GENERIC_HEADER_LENGTH..])?;
    } else {
        return Err(Error::InvalidData("The DPX image offset leaves no valid television header.".to_string()));
    }

    let frame_rate_bits = (frame_rate.to_double() as f32).to_bits();
    write(header, FRAME_POSITION_FIELD, frame_position);
    write(header, SEQUENCE_LENGTH_FIELD, sequence_length);
    write(header, HELD_COUNT_FIELD, 1);
    write(header, FILM_FRAME_RATE_FIELD, frame_rate_bits);
    let use_r5c_rgb_headers =
        r5c_dual_fisheye && header[COMPONENT_DESCRIPTOR_FIELD] == RGB_DESCRIPTOR && matches!(header[BIT_DEPTH_FIELD], 10 | 16);
    if let Some(picture_timecode) = timecode {
        write(header, TIMECODE_FIELD, pack(picture_timecode, frame_rate));
        write(header, TEMPORAL_SAMPLING_RATE_FIELD, frame_rate_bits);
        if use_r5c_rgb_headers {
            write(header, USER_BITS_FIELD, 0);
            header[INTERLACE_FIELD] = 0;
            header[TELEVISION_PADDING_FIELD] = 0;
        }
    }
    if use_r5c_rgb_headers {
        write(header, FILM_SHUTTER_ANGLE_FIELD, u32::MAX);
        // The R5 C reference uses unspecified video across its RAW color choices. Older FFmpeg
        // DPX encoders write code 2 (linear), even when the samples still use the chosen RAW gamma.
        header[TRANSFER_CHARACTERISTIC_FIELD] = UNSPECIFIED_VIDEO;
        header[COLORIMETRIC_FIELD] = UNSPECIFIED_VIDEO;
    }
    if let Some(source_name) = source_name {
        let field = &mut header[SOURCE_IMAGE_FILE_NAME_FIELD..SOURCE_IMAGE_FILE_NAME_FIELD + SOURCE_IMAGE_FILE_NAME_LENGTH];
        field.fill(0);
        field[..source_name.len()].copy_from_slice(source_name);
    }
    set_position(&mut file, 0)?;
    file.write_all(header)?;
    Ok(())
}

fn pack(timecode: Timecode, rate: Rational) -> u32 {
    // SMPTE ST 268 television information uses packed BCD. At 50/60
    // pictures per second each frame pair shares a label and uses a field bit.
    let mut frames = timecode.frames();
    let mut field = 0_u32;
    if rate.to_double() > 30.0 {
        if (frames & 1) != 0 {
            field = if rate.to_double() == 50.0 { 0x8000_0000 } else { 0x8000 };
        }
        frames /= 2;
    }

    (bcd(timecode.hours()) << 24)
        | (bcd(timecode.minutes()) << 16)
        | (bcd(timecode.seconds()) << 8)
        | (if timecode.is_drop_frame() { 0x40 } else { 0 })
        | bcd(frames)
        | field
}

fn bcd(value: i32) -> u32 {
    (((value / 10) << 4) + value % 10) as u32
}
