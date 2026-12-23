//! Port of src/DoubleFish.Core/FFmpeg/DpxExportCommand.cs.

use super::precise_frame_format::PreciseFrameFormat;
use super::precise_frame_window::PreciseFrameWindow;
use super::raw_frame_pipeline::{DpxOutput, EncoderCommand};
use super::{export_start_timecode, ffmpeg_argument_format, r5c_mp4_audio, video_layout_filter, Result};
use crate::api::{AudioMode, ConversionSettings, EncoderOptions, MediaInfo, TheaterCrop, VideoOutputLayout};
use crate::metadata::{dpx_metadata_writer, dpx_wave_audio};
use crate::projection::filter_graph_builder;
use crate::TimeSpan;

/// The arguments of the FFmpeg process that writes the DPX pictures (and the WAVE files of the
/// sound) from raw frames on standard input. (`prequantized_rgb10` defaults to false in the C#.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn build(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    window: &PreciseFrameWindow,
    output_directory: &str,
    name: &str,
    layout: VideoOutputLayout,
    theater_crop: TheaterCrop,
    prequantized_rgb10: bool,
) -> Result<EncoderCommand> {
    let (width, height) = layout.projected_dimensions(settings.output_eye_size_pixels, theater_crop);
    let size = format!("{width}x{height}");
    // Three planes of 16-bit words, read at once (see `precise_export_command_builder`).
    let frame_bytes = (i64::from(width) * i64::from(height) * 6).to_string();
    let frame_rate = format!("{}/{}", source.frame_rate.numerator, source.frame_rate.denominator);
    let mut arguments: Vec<String> = [
        "-hide_banner",
        "-nostdin",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "image2pipe",
        "-frame_size",
        &frame_bytes,
        "-codec:v",
        "rawvideo",
        "-pixel_format",
        if prequantized_rgb10 { "gbrp10le" } else { PreciseFrameFormat::Rgb.pixel_format_name() },
        "-video_size",
        &size,
        "-framerate",
        &frame_rate,
        "-i",
        "pipe:0",
    ]
    .map(str::to_string)
    .to_vec();

    let lens_model = settings.lens_model.as_ref();
    let keeps_audio = source.has_audio && encoder.audio == AudioMode::Copy;
    let camera_stereo = keeps_audio && r5c_mp4_audio::uses_stereo_aac_for_dpx(source, lens_model);
    if keeps_audio {
        let (seek, duration) = if dpx_wave_audio::uses_exact_sample_window(source, lens_model) {
            r5c_mp4_audio::input_times_of_frames(source.frame_rate, window.first_frame_index, window.frame_count)?
        } else {
            (window.audio_seek, window.audio_duration)
        };
        add_time(&mut arguments, "-ss", seek);
        add_time(&mut arguments, "-t", duration);
        arguments.extend(["-vn".to_string(), "-i".to_string(), source.path.clone()]);
    }

    let pixel_format = if encoder.bit_depth == 16 { "rgb48le" } else { "gbrp10le" };
    let mut video_map = "0:v:0";
    if layout.extends_to_360() {
        video_map = filter_graph_builder::OUTPUT_LABEL;
        arguments.extend([
            "-filter_complex".to_string(),
            video_layout_filter::append(&format!("[0:v]null{video_map}"), layout, crate::api::ProjectionMode::Precise, false, false),
        ]);
    }
    arguments.extend([
        "-map".to_string(),
        video_map.to_string(),
        "-c:v".to_string(),
        "dpx".to_string(),
        "-pix_fmt".to_string(),
        pixel_format.to_string(),
        "-f".to_string(),
        "image2pipe".to_string(),
        "pipe:1".to_string(),
    ]);

    if keeps_audio {
        let camera_wave = camera_stereo || r5c_mp4_audio::uses_mono_tracks(source, lens_model);
        let extension = if camera_wave { "WAV" } else { "wav" };
        let codec = if camera_wave { "pcm_s16le" } else { "pcm_s24le" };
        for track in 0..source.audio_stream_count.max(1) {
            let mapping = format!("1:a:{track}");
            let wave = combine(output_directory, &format!("{name}_{:08}.{extension}", track + 1));
            arguments.extend(["-map".to_string(), mapping, "-c:a".to_string(), codec.to_string()]);
            if camera_stereo {
                arguments.extend(["-map_metadata", "-1", "-fflags", "+bitexact"].map(str::to_string));
            }
            arguments.extend(["-f".to_string(), "wav".to_string(), wave]);
        }
    }

    arguments.push("-nostats".to_string());
    Ok(EncoderCommand {
        arguments,
        dpx: Some(DpxOutput {
            directory: output_directory.into(),
            name: name.to_owned(),
            first_picture: first_picture_number(source, settings, encoder, window),
            frame_rate: source.frame_rate,
        }),
    })
}

/// The number in the name of the first DPX picture: for an R5 C dual-fisheye clip with a
/// timecode, the number of the source frame it shows (counted from 1); otherwise 1.
pub(crate) fn first_picture_number(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    window: &PreciseFrameWindow,
) -> i32 {
    if !matches!(encoder.bit_depth, 10 | 16)
        || !source.is_r5c_dual_fisheye(settings.lens_model.as_ref())
        || !dpx_metadata_writer::supports_rate(source.frame_rate)
        || !source.start_timecode.is_some_and(|timecode| timecode.can_count_at(source.frame_rate))
    {
        return 1;
    }

    let first_frame = export_start_timecode::get_precise_first_frame_index(source, window);
    if first_frame > 0 && first_frame < i64::from(i32::MAX) { first_frame as i32 + 1 } else { 1 }
}

fn add_time(arguments: &mut Vec<String>, option: &str, value: Option<TimeSpan>) {
    if let Some(time) = value {
        arguments.extend([option.to_string(), ffmpeg_argument_format::seconds(time)]);
    }
}

/// `Path.Combine(first, second)`: the second path when it is rooted or the first is empty;
/// otherwise both, with the system's separator between them unless the first ends in one.
fn combine(first: &str, second: &str) -> String {
    #[cfg(windows)]
    const SEPARATOR: char = '\\';
    #[cfg(not(windows))]
    const SEPARATOR: char = '/';

    #[cfg(windows)]
    fn is_separator(character: char) -> bool {
        matches!(character, '\\' | '/')
    }
    #[cfg(not(windows))]
    fn is_separator(character: char) -> bool {
        character == '/'
    }

    #[cfg(windows)]
    fn is_rooted(path: &str) -> bool {
        let bytes = path.as_bytes();
        path.starts_with(is_separator) || (bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':')
    }
    #[cfg(not(windows))]
    fn is_rooted(path: &str) -> bool {
        path.starts_with(is_separator)
    }

    if second.is_empty() {
        return first.to_string();
    }
    if first.is_empty() || is_rooted(second) {
        return second.to_string();
    }

    // On Windows a path that ends in the drive's colon ("C:") gets no separator either.
    let ends_in_separator = first.ends_with(is_separator) || (cfg!(windows) && first.ends_with(':'));
    if ends_in_separator { format!("{first}{second}") } else { format!("{first}{SEPARATOR}{second}") }
}

#[cfg(test)]
mod tests {
    use super::combine;

    #[test]
    fn combine_joins_like_dotnet_path_combine() {
        let separator = if cfg!(windows) { '\\' } else { '/' };
        assert_eq!(format!("out{separator}raw_%08d.dpx"), combine("out", "raw_%08d.dpx"));
        assert_eq!("out/raw.wav", combine("out/", "raw.wav"));
        assert_eq!("raw.wav", combine("", "raw.wav"));
        assert_eq!("out", combine("out", ""));
        assert_eq!("/raw.wav", combine("out", "/raw.wav"));
        #[cfg(windows)]
        {
            assert_eq!(r"C:\out\raw.wav", combine(r"C:\out", "raw.wav"));
            assert_eq!(r"C:\out\raw.wav", combine(r"C:\out\", "raw.wav"));
            assert_eq!("C:raw.wav", combine("C:", "raw.wav"));
            assert_eq!(r"D:\raw.wav", combine(r"C:\out", r"D:\raw.wav"));
        }
    }
}
