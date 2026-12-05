//! Port of src/DoubleFish.Core/FFmpeg/R5CMp4Audio.cs.
//!
//! Describes supported R5 C MP4 audio layouts and their picture-aligned sample clock.

use super::precise_frame_window::PreciseFrameWindow;
use super::{cinema_raw_frame_source, export_command_builder, Error, Result};
use crate::api::{AudioMode, ConversionSettings, EncoderOptions, FactoryLensModel, MediaInfo, ProjectionMode, Rational, VideoCodec};
use crate::TimeSpan;

pub(crate) const SAMPLE_RATE: u32 = 48000;

pub(crate) fn uses_mono_tracks(source: &MediaInfo, model: Option<&FactoryLensModel>) -> bool {
    source.has_four_mono_pcm_48k_tracks
        && source.frame_rate.is_valid()
        && source.video_start_time == TimeSpan::ZERO
        && source.is_r5c_dual_fisheye_mp4(model)
}

pub(crate) fn uses_raw_mono_tracks(source: &MediaInfo, model: Option<&FactoryLensModel>) -> bool {
    source.has_four_zero_start_mono_pcm24_tracks_at_48khz
        && source.has_matching_video_frame_rates
        && source.frame_rate.is_valid()
        && source.video_start_time == TimeSpan::ZERO
        && cinema_raw_frame_source::is_cinema_raw(source)
        && source.is_r5c_dual_fisheye(model)
}

pub(crate) fn uses_stereo_aac_for_dpx(source: &MediaInfo, model: Option<&FactoryLensModel>) -> bool {
    source.is_r5c_dual_fisheye_mp4(model)
        && source.has_standard_r5c_mp4_dimensions()
        && source.audio_codec.as_deref() == Some("aac")
        && source.audio_stream_count == 1
        && source.audio_channel_count == 2
        && source.first_audio_sample_rate == SAMPLE_RATE as i32
        && source.color_range.as_deref() == Some("tv")
        && source.color_primaries.as_deref() == Some("bt709")
        && source.color_transfer.as_deref() == Some("bt709")
        && source.color_matrix.as_deref() == Some("bt709")
        && !source.has_recorded_canon_log3
}

pub(crate) fn get_precise_movie_time_scale(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    output_file_path: &str,
) -> Option<i32> {
    let lens_model = settings.lens_model.as_ref();
    let uses_stereo_aac_clock =
        source.first_audio_starts_at_zero && source.video_start_time == TimeSpan::ZERO && uses_stereo_aac_for_dpx(source, lens_model);
    let uses_mp4_movie_clock = matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265 | VideoCodec::H265Nvenc)
        && export_command_builder::get_container_format(output_file_path) == "mp4"
        && (uses_raw_mono_tracks(source, lens_model) || uses_stereo_aac_clock);
    if !matches!(encoder.audio, AudioMode::Aac | AudioMode::Copy)
        || settings.projection != ProjectionMode::Precise
        || !source.has_matching_video_frame_rates
        || !(uses_mono_tracks(source, lens_model) || uses_mp4_movie_clock)
        || source.frame_rate.numerator > i64::from(i32::MAX)
    {
        return None;
    }

    // Both the video frame interval and each 48 kHz audio sample must
    // fit into a whole number of ticks in an MP4/MOV edit list.
    let video_scale = source.frame_rate.numerator;
    let divisor = greatest_common_divisor(video_scale, i64::from(SAMPLE_RATE));
    let time_scale = (video_scale / divisor).wrapping_mul(i64::from(SAMPLE_RATE));
    if time_scale <= i64::from(i32::MAX) { Some(time_scale as i32) } else { None }
}

/// The seek and duration (`(Seek, Duration)` in the C#) of the audio input for the pictures of
/// `window`. `frame_count`: the number of pictures when it is known better than the window knows
/// it (the C# default is null: the window's count).
pub(crate) fn input_times(
    source: &MediaInfo,
    window: &PreciseFrameWindow,
    frame_count: Option<i64>,
) -> Result<(Option<TimeSpan>, Option<TimeSpan>)> {
    let mut frame_count = frame_count.or(window.frame_count);
    if let Some(picture_count) = source.reported_video_frame_count {
        frame_count = Some(
            frame_count.unwrap_or(i64::MAX).min(0.max(i64::from(picture_count).wrapping_sub(window.first_frame_index))),
        );
    }

    input_times_of_frames(source.frame_rate, window.first_frame_index, frame_count)
}

/// The C# overload `InputTimes(Rational frameRate, long firstFrame, long? frameCount)`.
pub(crate) fn input_times_of_frames(
    frame_rate: Rational,
    first_frame: i64,
    frame_count: Option<i64>,
) -> Result<(Option<TimeSpan>, Option<TimeSpan>)> {
    let start = sample_at_frame(frame_rate, first_frame, SAMPLE_RATE);
    let duration = match frame_count {
        Some(count) => {
            Some(sample_time(sample_at_frame(frame_rate, first_frame.wrapping_add(count), SAMPLE_RATE).wrapping_sub(start))?)
        }
        None => None,
    };
    Ok((if start > 0 { Some(sample_time(start)?) } else { None }, duration))
}

/// The audio sample at which a picture starts: `frame x sampleRate x denominator / numerator`,
/// cut off to a whole sample.
///
/// # Panics
/// When the numerator of the frame rate is zero (`DivideByZeroException` in the C#).
pub(crate) fn sample_at_frame(frame_rate: Rational, frame: i64, sample_rate: u32) -> u128 {
    // The casts are the C#'s unchecked `(UInt128)frame` and `(ulong)` conversions.
    (frame as u128).wrapping_mul(u128::from(sample_rate)).wrapping_mul(u128::from(frame_rate.denominator as u64))
        / u128::from(frame_rate.numerator as u64)
}

fn sample_time(samples: u128) -> Result<TimeSpan> {
    TimeSpan::try_from_seconds(samples as f64 / f64::from(SAMPLE_RATE)).ok_or(Error::Overflow)
}

/// `BigInteger.GreatestCommonDivisor` of two numbers that are not both zero: never negative.
fn greatest_common_divisor(first: i64, second: i64) -> i64 {
    let (mut first, mut second) = (first.unsigned_abs(), second.unsigned_abs());
    while second != 0 {
        (first, second) = (second, first % second);
    }

    first as i64
}
