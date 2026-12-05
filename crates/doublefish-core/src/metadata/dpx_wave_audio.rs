//! Port of src/DoubleFish.Core/Metadata/DpxWaveAudio.cs.
//!
//! Limits the generated DPX audio tracks to the whole samples covered by their picture sequence.


use std::fs::File;
use std::io::{Seek, Write};
use std::path::Path;

use super::{
    open_for_rewriting, read_exactly, read_u16_le, read_u32_le, set_length, set_position, stream_length,
    throw_if_cancellation_requested, Error, Result,
};
use crate::api::Rational;
use crate::CancellationToken;

// The two copies below are only the stand-ins of a build without the `ffmpeg` feature.

/// True for the camera audio whose samples are counted from the absolute picture boundaries of
/// the source (`R5CMp4Audio` knows the three kinds).
#[cfg(feature = "ffmpeg")]
pub(crate) fn uses_exact_sample_window(source: &crate::api::MediaInfo, model: Option<&crate::api::FactoryLensModel>) -> bool {
    use crate::ffmpeg::r5c_mp4_audio;

    r5c_mp4_audio::uses_mono_tracks(source, model)
        || r5c_mp4_audio::uses_raw_mono_tracks(source, model)
        || (source.has_matching_video_frame_rates
            && source.frame_rate.is_valid()
            && source.video_start_time == crate::TimeSpan::ZERO
            && r5c_mp4_audio::uses_stereo_aac_for_dpx(source, model))
}

#[cfg(feature = "ffmpeg")]
use crate::ffmpeg::r5c_mp4_audio::{sample_at_frame as r5c_mp4_audio_sample_at_frame, SAMPLE_RATE as R5C_MP4_AUDIO_SAMPLE_RATE};

// Stand-in for R5CMp4Audio.SampleRate in a build without ffmpeg.
#[cfg(not(feature = "ffmpeg"))]
const R5C_MP4_AUDIO_SAMPLE_RATE: u32 = 48000;

// Stand-in for R5CMp4Audio.SampleAtFrame in a build without ffmpeg.
#[cfg(not(feature = "ffmpeg"))]
fn r5c_mp4_audio_sample_at_frame(frame_rate: Rational, frame: i64, sample_rate: u32) -> u128 {
    (frame as u128).wrapping_mul(u128::from(sample_rate)).wrapping_mul(u128::from(frame_rate.denominator as u64))
        / u128::from(frame_rate.numerator as u64)
}

/// Shortens every WAVE file in `directory` to the samples that `picture_count` pictures at
/// `frame_rate` cover. (`first_camera_frame` defaults to null in the C#.)
pub(crate) fn limit_sequence_duration(
    directory: &Path,
    frame_rate: Rational,
    picture_count: i32,
    cancellation_token: &CancellationToken,
    first_camera_frame: Option<i64>,
) -> Result<()> {
    if !frame_rate.is_valid() || picture_count <= 0 {
        return Ok(());
    }

    // `Directory.EnumerateFiles(directory, "*.wav", new EnumerationOptions { MatchCasing = CaseInsensitive, ... })`.
    for entry in std::fs::read_dir(directory)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        let is_wave = name.len() >= 4 && name.is_char_boundary(name.len() - 4) && name[name.len() - 4..].eq_ignore_ascii_case(".wav");
        if !is_wave || entry.file_type()?.is_dir() || is_hidden_or_system(&entry, &name)? {
            continue;
        }

        throw_if_cancellation_requested(cancellation_token)?;
        let mut file = open_for_rewriting(&entry.path())?;
        limit_track(&mut file, frame_rate, picture_count, first_camera_frame)?;
    }

    Ok(())
}

/// A new `EnumerationOptions` skips hidden and system files (`AttributesToSkip`). Away from
/// Windows, .NET calls a file hidden when its name starts with a dot.
#[cfg(windows)]
fn is_hidden_or_system(entry: &std::fs::DirEntry, _name: &str) -> Result<bool> {
    use std::os::windows::fs::MetadataExt;
    const FILE_ATTRIBUTE_HIDDEN: u32 = 0x2;
    const FILE_ATTRIBUTE_SYSTEM: u32 = 0x4;
    Ok(entry.metadata()?.file_attributes() & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM) != 0)
}

#[cfg(not(windows))]
fn is_hidden_or_system(_entry: &std::fs::DirEntry, name: &str) -> Result<bool> {
    Ok(name.starts_with('.'))
}

fn limit_track(file: &mut File, frame_rate: Rational, picture_count: i32, first_camera_frame: Option<i64>) -> Result<()> {
    let mut header = [0_u8; 12];
    let file_length = stream_length(file)?;
    if file_length < header.len() as i64 {
        return Ok(());
    }
    set_position(file, 0)?;
    read_exactly(file, &mut header)?;
    if &header[..4] != b"RIFF" || &header[8..] != b"WAVE" || i64::from(read_u32_le(&header[4..])) + 8 != file_length {
        return Ok(());
    }

    let mut sample_rate = 0_u32;
    let mut block_align = 0_u16;
    let mut chunk = [0_u8; 8];
    let mut format = [0_u8; 16];
    let mut position = header.len() as i64;
    while position <= file_length - chunk.len() as i64 {
        read_exactly(file, &mut chunk)?;
        let size = read_u32_le(&chunk[4..]);
        let payload_start = position + chunk.len() as i64;
        let chunk_end = payload_start + i64::from(size) + i64::from(size & 1);
        if chunk_end > file_length {
            return Ok(());
        }

        if &chunk[..4] == b"fmt " && size as usize >= format.len() {
            read_exactly(file, &mut format)?;
            let encoding = read_u16_le(&format);
            let channels = read_u16_le(&format[2..]);
            sample_rate = read_u32_le(&format[4..]);
            block_align = read_u16_le(&format[12..]);
            // FFmpeg can describe the packed PCM in either a plain or extensible WAVE header.
            let bits = i32::from(read_u16_le(&format[14..]));
            let supported_camera_pcm = sample_rate == R5C_MP4_AUDIO_SAMPLE_RATE && (channels == 1 || (channels == 2 && bits == 16));
            if !matches!(encoding, 1 | 0xfffe)
                || !matches!(bits, 16 | 24)
                || channels == 0
                || i32::from(block_align) != i32::from(channels) * (bits / 8)
                || sample_rate == 0
                || (first_camera_frame.is_some() && !supported_camera_pcm)
            {
                return Ok(());
            }
        } else if &chunk[..4] == b"data" {
            // The generated WAVE payload is the final chunk. Its padding
            // byte is outside the data length and may change after the cut.
            if sample_rate > 0 && size.is_multiple_of(u32::from(block_align)) && chunk_end == file_length {
                let start = first_camera_frame.unwrap_or_default();
                let limit = r5c_mp4_audio_sample_at_frame(frame_rate, start.wrapping_add(i64::from(picture_count)), sample_rate)
                    .wrapping_sub(r5c_mp4_audio_sample_at_frame(frame_rate, start, sample_rate));
                if limit < u128::from(size / u32::from(block_align)) {
                    shorten_data(file, payload_start, (limit as u32).wrapping_mul(u32::from(block_align)))?;
                }
            }
            return Ok(());
        }

        position = chunk_end;
        set_position(file, position)?;
    }

    Ok(())
}

fn shorten_data(file: &mut File, payload_start: i64, data_bytes: u32) -> Result<()> {
    let payload_end = payload_start + i64::from(data_bytes);
    let file_length = payload_end + i64::from(data_bytes & 1);
    if (data_bytes & 1) != 0 {
        set_position(file, payload_end)?;
        file.write_all(&[0])?;
    }
    set_length(file, file_length)?;

    set_position(file, payload_start - 4)?;
    file.write_all(&data_bytes.to_le_bytes())?;
    let riff_length = u32::try_from(file_length - 8).map_err(|_| Error::Overflow)?;
    file.seek(std::io::SeekFrom::Start(4))?;
    file.write_all(&riff_length.to_le_bytes())?;
    Ok(())
}
