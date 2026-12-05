//! Port of src/DoubleFish.Core/FFmpeg/FFprobeJsonParser.cs.
//!
//! Reads the JSON that `ffprobe -of json -show_format -show_streams` prints and picks out what
//! [`MediaInfo`] needs. Pure text processing: it never starts a process, which makes it easy to
//! test.
//!
//! Shape of the JSON (FFmpeg 7.1.1), with only the fields that are read:
//!
//! ```text
//! { "streams": [ { "codec_type": "video", "codec_name": "hevc", "width": 8192, "height": 4096,
//!                  "pix_fmt": "yuv422p10le", "avg_frame_rate": "30000/1001", "r_frame_rate": "30000/1001",
//!                  "duration": "2.969633", "color_range": "pc", "color_space": "bt709",
//!                  "color_transfer": "bt709", "color_primaries": "bt709",
//!                  "disposition": { "attached_pic": 0 } },
//!                { "codec_type": "audio", "codec_name": "aac" },
//!                { "codec_type": "data", "codec_tag_string": "tmcd", "avg_frame_rate": "30000/1001",
//!                  "tags": { "timecode": "00:48:50;01" } } ],
//!   "format": { "duration": "3.000000", "start_time": "0.000000", "tags": { "timecode": "00:48:50;01" } } }
//! ```
//!
//! The video stream's `time_base`, `start_time` and `tags.timecode` are read as well. Note that
//! ffprobe prints most numbers as strings.
//!
//! The C# reads the JSON with System.Text.Json; here it is `serde_json`. Two details differ and
//! do not matter for what ffprobe prints: a JSON number is taken in serde's spelling instead of
//! its raw text (the same for the whole numbers ffprobe writes), and the tags of one object are
//! looked through in the order of their names instead of the order in the file (which only
//! matters when one object has the same tag twice in different capitalisation).

use serde_json::Value;

use crate::api::{MediaInfo, Rational, Timecode};
use crate::support::dotnet_text;
use crate::TimeSpan;

use super::ffmpeg_progress_parser::{try_parse_float, try_parse_float_body};
use super::{Error, Result};

/// Builds a [`MediaInfo`] from ffprobe's JSON.
///
/// Width and height are the stored frame size. A rotation flag in the container is ignored, and
/// the engine decodes with `-noautorotate` to match, so that circle coordinates always refer to
/// the frame as it was recorded.
///
/// `json` is the complete standard output of ffprobe; `path` is the probed file, stored in the
/// result and used in error messages. Fails with [`Error::InvalidData`] when the JSON is not
/// valid or the file has no video stream.
pub(crate) fn parse(json: &str, path: &str) -> Result<MediaInfo> {
    // System.Text.Json skips a byte order mark only in bytes; in text it is an error, as here.
    let root: Value = serde_json::from_str(json)
        .map_err(|_| Error::invalid_data(format!("ffprobe returned text that is not valid JSON for '{path}'.")))?;

    let video = find_first_stream(&root, "video", true);
    let audio = find_first_stream(&root, "audio", false);

    let Some(video_stream) = video else {
        let what_it_is = if audio.is_none() { "It does not look like a video file." } else { "It contains only audio." };
        return Err(Error::invalid_data(format!("'{path}' has no video stream. {what_it_is}")));
    };

    let width = get_int32(video_stream, "width");
    let height = get_int32(video_stream, "height");
    if width <= 0 || height <= 0 {
        return Err(Error::invalid_data(format!(
            "'{path}' has a video stream without a frame size; the file may be damaged."
        )));
    }

    let pixel_format = get_string(video_stream, "pix_fmt").unwrap_or_default();
    let video_codec = get_string(video_stream, "codec_name").unwrap_or_else(|| "unknown".to_string());
    let format_name = root.get("format").and_then(|format| get_string(format, "format_name"));
    let audio_profile = describe_audio(&root);

    Ok(MediaInfo {
        path: path.to_string(),
        is_still_image: video_codec == "mjpeg" && matches!(format_name.as_deref(), Some("image2" | "jpeg_pipe")),
        width,
        height,
        frame_rate: read_frame_rate(video_stream),
        duration: read_duration(&root, video_stream)?,
        reported_video_frame_count: read_video_frame_count(video_stream),
        has_matching_video_frame_rates: reports_matching_frame_rates(video_stream),
        bit_depth: read_bit_depth(video_stream, &pixel_format),
        video_codec,
        pixel_format,
        color_primaries: get_color_tag(video_stream, "color_primaries"),
        color_transfer: get_color_tag(video_stream, "color_transfer"),
        color_matrix: get_color_tag(video_stream, "color_space"),
        color_range: get_color_tag(video_stream, "color_range"),
        has_audio: audio.is_some(),
        audio_stream_count: audio_profile.streams,
        audio_channel_count: audio_profile.channels,
        audio_sample_rate: audio_profile.sample_rate,
        audio_bit_depth: audio_profile.bit_depth,
        has_four_mono_pcm_48k_tracks: audio_profile.has_four_mono_pcm_48k_tracks,
        has_four_zero_start_mono_pcm24_tracks_at_48khz: audio_profile.has_four_zero_start_mono_pcm24_tracks_at_48khz,
        first_audio_sample_rate: audio.map_or(0, |first_audio| get_int32(first_audio, "sample_rate")),
        first_audio_starts_at_zero: audio.is_some_and(|audio_start| get_string(audio_start, "start_pts").as_deref() == Some("0")),
        audio_codec: audio.and_then(|audio_stream| get_string(audio_stream, "codec_name")),
        start_timecode: read_start_timecode(&root, video_stream),
        video_start_time: read_video_start_time(&root, video_stream)?,
        video_time_base: get_string(video_stream, "time_base")
            .and_then(|text| Rational::try_parse(&text))
            .filter(Rational::is_valid)
            .unwrap_or_default(),
        ..MediaInfo::default()
    })
}

#[derive(Default)]
struct AudioProfile {
    streams: i32,
    channels: i32,
    sample_rate: i32,
    bit_depth: i32,
    has_four_mono_pcm_48k_tracks: bool,
    has_four_zero_start_mono_pcm24_tracks_at_48khz: bool,
}

/// The "streams" array, when the root has one.
fn streams_of(root: &Value) -> Option<&Vec<Value>> {
    root.get("streams")?.as_array()
}

fn describe_audio(root: &Value) -> AudioProfile {
    let Some(streams) = streams_of(root) else {
        return AudioProfile::default();
    };

    let mut stream_count = 0;
    let mut channel_count: i32 = 0;
    let mut common_sample_rate = 0;
    let mut common_bit_depth = 0;
    let mut knows_channel_count = true;
    let mut all_mono_pcm_48k = true;
    let mut all_zero_start_mono_pcm24_at_48khz = true;
    for stream in streams {
        if get_string(stream, "codec_type").as_deref() == Some("audio") {
            let channels = get_int32(stream, "channels");
            let sample_rate = get_int32(stream, "sample_rate");
            let mut bit_depth = get_int32(stream, "bits_per_raw_sample");
            if bit_depth <= 0 {
                bit_depth = get_int32(stream, "bits_per_sample");
            }

            stream_count += 1;
            channel_count = channel_count.wrapping_add(channels);
            knows_channel_count &= channels > 0;
            common_sample_rate = if stream_count == 1 || common_sample_rate == sample_rate { sample_rate.max(0) } else { 0 };
            common_bit_depth = if stream_count == 1 || common_bit_depth == bit_depth { bit_depth.max(0) } else { 0 };
            let mono_48khz = channels == 1 && sample_rate == 48000;
            let codec = get_string(stream, "codec_name");
            all_mono_pcm_48k &= mono_48khz && matches!(codec.as_deref(), Some("pcm_s16le" | "pcm_s16be"));
            all_zero_start_mono_pcm24_at_48khz &= mono_48khz
                && codec.as_deref() == Some("pcm_s24be")
                && get_string(stream, "start_pts").as_deref() == Some("0");
        }
    }

    AudioProfile {
        streams: stream_count,
        channels: if knows_channel_count { channel_count } else { 0 },
        sample_rate: common_sample_rate,
        bit_depth: common_bit_depth,
        has_four_mono_pcm_48k_tracks: stream_count == 4 && all_mono_pcm_48k,
        has_four_zero_start_mono_pcm24_tracks_at_48khz: stream_count == 4 && all_zero_start_mono_pcm24_at_48khz,
    }
}

/// The clip's start timecode, from the first of these that holds a readable one (checked on
/// FFmpeg 7.1.1):
///
/// 1. the video stream's `timecode` tag: MP4/MOV files whose video track points at its timecode
///    track (FFmpeg's own output does), MPEG-2;
/// 2. the tag of a timecode track, which ffprobe lists as a data stream with the codec tag
///    `tmcd`: camera MP4 files and the vendor's exports;
/// 3. the file's tag: MXF, Matroska (written `TIMECODE` there), and MP4 files whose timecode
///    track no video track points at.
///
/// `None` when there is none, and when the timecode track states a frame rate that is not the
/// picture's (see `MediaInfo::start_timecode`).
fn read_start_timecode(root: &Value, video_stream: &Value) -> Option<Timecode> {
    let timecode_track = find_timecode_track(root);
    if timecode_track.is_some_and(|track| !counts_at_the_rate_of(track, video_stream)) {
        return None;
    }

    let candidates = [
        get_tag(video_stream, TIMECODE_TAG_NAME),
        timecode_track.and_then(|found_track| get_tag(found_track, TIMECODE_TAG_NAME)),
        root.get("format").and_then(|format| get_tag(format, TIMECODE_TAG_NAME)),
    ];

    candidates.into_iter().flatten().find_map(Timecode::try_parse)
}

/// The first stream that is neither picture nor sound and carries a timecode tag (a `tmcd`
/// track), or `None`.
fn find_timecode_track(root: &Value) -> Option<&Value> {
    streams_of(root)?.iter().find(|stream| {
        let is_picture_or_sound = matches!(get_string(stream, "codec_type").as_deref(), Some("video" | "audio"));
        !is_picture_or_sound && get_tag(stream, TIMECODE_TAG_NAME).is_some()
    })
}

/// True unless the timecode track and the video both state a frame rate and the two differ by
/// more than [`SAME_RATE_TOLERANCE`]. ffprobe reports the track's counting rate as its
/// `avg_frame_rate`.
fn counts_at_the_rate_of(timecode_track: &Value, video_stream: &Value) -> bool {
    let video_rate = read_frame_rate(video_stream);
    let track_rate = get_string(timecode_track, "avg_frame_rate").and_then(|text| Rational::try_parse(&text));
    let Some(track_rate) = track_rate.filter(|rate| rate.is_valid() && video_rate.is_valid()) else {
        return true;
    };

    (track_rate.to_double() - video_rate.to_double()).abs() <= SAME_RATE_TOLERANCE * video_rate.to_double()
}

/// Start of the video stream minus start of the file, never negative. ffprobe prints both as
/// seconds (`start_time`); a missing value counts as 0.
fn read_video_start_time(root: &Value, video_stream: &Value) -> Result<TimeSpan> {
    let video_start_seconds = get_seconds(video_stream, "start_time");
    let file_start_seconds = match root.get("format") {
        Some(format) if format.is_object() => get_seconds(format, "start_time"),
        _ => 0.0,
    };
    let offset_seconds = video_start_seconds - file_start_seconds;
    if offset_seconds > 0.0 {
        time_span_from_seconds(offset_seconds)
    } else {
        Ok(TimeSpan::ZERO)
    }
}

/// `TimeSpan.FromSeconds`, with .NET's `OverflowException` as an error.
fn time_span_from_seconds(seconds: f64) -> Result<TimeSpan> {
    TimeSpan::try_from_seconds(seconds).ok_or(Error::Overflow)
}

/// Name of the tag that holds a timecode; containers differ in its capitalisation.
const TIMECODE_TAG_NAME: &str = "timecode";

/// Two frame rates this close (as a fraction of the rate) are the same rate: 1 %, far below the
/// factor 2 that matters.
const SAME_RATE_TOLERANCE: f64 = 0.01;

/// A tag of a stream or of the file ("tags" object), found whatever its capitalisation; `None`
/// when absent or empty.
fn get_tag<'json>(stream_or_format: &'json Value, tag_name: &str) -> Option<&'json str> {
    let tags = stream_or_format.as_object()?.get("tags")?.as_object()?;
    tags.iter().find_map(|(name, value)| {
        let text = value.as_str()?;
        (dotnet_text::equals_ordinal_ignore_case(name, tag_name) && !dotnet_text::is_null_or_white_space(Some(text)))
            .then_some(text)
    })
}

/// A property holding seconds as a decimal number; 0 when missing or not a finite number.
fn get_seconds(element: &Value, property_name: &str) -> f64 {
    get_string(element, property_name)
        .and_then(|text| try_parse_float(&text))
        .filter(|seconds| seconds.is_finite())
        .unwrap_or(0.0)
}

/// Works out the bits per colour component from an FFmpeg pixel format name. The names follow a
/// few patterns:
///
/// - Planar formats end in the depth and the byte order: `yuv422p10le`, `gbrp12be`, `gray16le`.
/// - Semi-planar high depth formats are `p010le`, `p012le`, `p016le` (and `p210`, `p410`, ...):
///   the last two digits are the depth.
/// - Packed RGB names give the bits of a whole pixel: `rgb48le` is 3 x 16, `rgba64le` is 4 x 16.
/// - Everything without a number at the end (`yuv420p`, `nv12`, `rgb24`, `yuvj420p`) is 8 bit.
///
/// Returns the bit depth, or `None` when the name is empty.
pub(crate) fn bit_depth_from_pixel_format(pixel_format: Option<&str>) -> Option<i32> {
    if dotnet_text::is_null_or_white_space(pixel_format) {
        return None;
    }

    let lowered = dotnet_text::trim(pixel_format?).to_lowercase();
    let mut name = lowered.as_str();
    if name.ends_with("le") || name.ends_with("be") {
        name = &name[..name.len() - 2];
    }

    if name.starts_with("rgb48") || name.starts_with("bgr48") || name.starts_with("rgba64") || name.starts_with("bgra64") {
        return Some(16);
    }

    let digit_count = name.bytes().rev().take_while(u8::is_ascii_digit).count();
    if digit_count == 0 {
        return Some(8);
    }

    let mut digits = &name[name.len() - digit_count..];
    // Counted in characters in the C#; a name with other than ASCII letters is no pixel format.
    let is_semi_planar_high_depth = name.chars().count() == 4 && name.starts_with('p') && digit_count == 3;
    if is_semi_planar_high_depth {
        // "p010" -> 10, "p016" -> 16, "p210" -> 10.
        digits = &digits[1..];
    }

    // `int.Parse` throws OverflowException for a number that does not fit; such a name is no
    // pixel format either, and counts as 8 bit here.
    let depth = dotnet_text::try_parse_digits_i32(digits).unwrap_or(0);

    // Planar names end in the depth (9 to 16). Any other trailing number belongs to an 8 bit
    // format: "nv12", "rgb24", "yuv420" style names.
    let ends_in_depth = is_semi_planar_high_depth || has_depth_suffix(name, digit_count);
    Some(if ends_in_depth && (9..=16).contains(&depth) { depth } else { 8 })
}

/// True when the trailing number of a pixel format name is a bit depth: it follows "p" in planar
/// names (`yuv420p10`, `gbrp12`, `gbrap16`) or follows "gray"/"ya" (`gray10`, `ya16`).
fn has_depth_suffix(name_without_byte_order: &str, digit_count: usize) -> bool {
    let prefix = &name_without_byte_order[..name_without_byte_order.len() - digit_count];
    let is_planar_yuv_or_rgb = prefix.ends_with('p') && (prefix.starts_with("yuv") || prefix.starts_with("gbr"));
    is_planar_yuv_or_rgb || matches!(prefix, "gray" | "ya")
}

fn find_first_stream<'json>(root: &'json Value, codec_type: &str, skip_attached_pictures: bool) -> Option<&'json Value> {
    streams_of(root)?.iter().find(|stream| {
        if get_string(stream, "codec_type").as_deref() != Some(codec_type) {
            return false;
        }

        // Cover art in a music file is reported as a video stream with the "attached_pic" flag;
        // it is not a video.
        let is_attached_picture = stream
            .get("disposition")
            .is_some_and(|disposition| disposition.is_object() && get_int32(disposition, "attached_pic") == 1);
        !(skip_attached_pictures && is_attached_picture)
    })
}

/// The average frame rate when the container states one, otherwise the base ("r") frame rate.
/// ffprobe prints "0/0" for unknown; that becomes the invalid rational 0/1 so that callers can
/// test `Rational::is_valid`.
fn read_frame_rate(video_stream: &Value) -> Rational {
    let valid_rate = |property_name: &str| {
        get_string(video_stream, property_name).and_then(|text| Rational::try_parse(&text)).filter(Rational::is_valid)
    };
    valid_rate("avg_frame_rate").or_else(|| valid_rate("r_frame_rate")).unwrap_or(Rational::new(0, 1))
}

// A mismatch rules out using the reported source rate to label trim positions.
fn reports_matching_frame_rates(video_stream: &Value) -> bool {
    let valid_rate = |property_name: &str| {
        get_string(video_stream, property_name).and_then(|text| Rational::try_parse(&text)).filter(Rational::is_valid)
    };
    match (valid_rate("avg_frame_rate"), valid_rate("r_frame_rate")) {
        (Some(average), Some(nominal)) => {
            i128::from(average.numerator) * i128::from(nominal.denominator)
                == i128::from(nominal.numerator) * i128::from(average.denominator)
        }
        _ => false,
    }
}

/// `uint.TryParse(text, NumberStyles.None, ...)` of "nb_frames": digits only; `None` for zero.
fn read_video_frame_count(video_stream: &Value) -> Option<u32> {
    let text = get_string(video_stream, "nb_frames")?;
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }

    text.parse::<u32>().ok().filter(|count| *count > 0)
}

/// Length of the video: the stream's own duration when present (MP4/MOV), then the stream's
/// DURATION tag (Matroska writes "00:00:03.000000000" there), then the duration of the whole
/// file. Zero when none is known.
fn read_duration(root: &Value, video_stream: &Value) -> Result<TimeSpan> {
    if let Some(stream_duration) = try_parse_seconds(get_string(video_stream, "duration").as_deref())? {
        return Ok(stream_duration);
    }

    if let Some(tags) = video_stream.get("tags").filter(|tags| tags.is_object()) {
        let tag_text = get_string(tags, "DURATION").or_else(|| get_string(tags, "duration"));
        if let Some(tag_duration) = try_parse_clock_time(tag_text.as_deref())? {
            return Ok(tag_duration);
        }
    }

    if let Some(format) = root.get("format").filter(|format| format.is_object()) {
        if let Some(format_duration) = try_parse_seconds(get_string(format, "duration").as_deref())? {
            return Ok(format_duration);
        }
    }

    Ok(TimeSpan::ZERO)
}

/// The pixel format name decides the depth; ffprobe's `bits_per_raw_sample` is only a fallback
/// because many files leave it out or set it to zero.
fn read_bit_depth(video_stream: &Value, pixel_format: &str) -> i32 {
    if let Some(depth) = bit_depth_from_pixel_format(Some(pixel_format)) {
        return depth;
    }

    let raw_bits = get_int32(video_stream, "bits_per_raw_sample");
    if raw_bits > 0 {
        raw_bits
    } else {
        8
    }
}

/// A colour tag, with FFmpeg's ways of saying "not tagged" turned into `None`.
fn get_color_tag(stream: &Value, property_name: &str) -> Option<String> {
    get_string(stream, property_name)
        .filter(|value| !dotnet_text::is_null_or_white_space(Some(value)) && !matches!(value.as_str(), "unknown" | "unspecified"))
}

fn try_parse_seconds(text: Option<&str>) -> Result<Option<TimeSpan>> {
    match text.and_then(try_parse_float).filter(|seconds| seconds.is_finite() && *seconds > 0.0) {
        Some(seconds) => time_span_from_seconds(seconds).map(Some),
        None => Ok(None),
    }
}

/// Parses "HH:MM:SS.fffffffff" (any number of fraction digits).
fn try_parse_clock_time(text: Option<&str>) -> Result<Option<TimeSpan>> {
    if dotnet_text::is_null_or_white_space(text) {
        return Ok(None);
    }

    let parts: Vec<&str> = dotnet_text::trim(text.unwrap_or_default()).split(':').collect();
    if parts.len() != 3 {
        return Ok(None);
    }

    let (Some(hours), Some(minutes), Some(seconds)) = (
        dotnet_text::try_parse_digits_i32(parts[0]),
        dotnet_text::try_parse_digits_i32(parts[1]),
        try_parse_float_body(parts[2], false),
    ) else {
        return Ok(None);
    };

    let total_seconds = (f64::from(hours) * 3600.0) + (f64::from(minutes) * 60.0) + seconds;
    if total_seconds <= 0.0 {
        return Ok(None);
    }

    time_span_from_seconds(total_seconds).map(Some)
}

/// Reads a property that ffprobe prints either as a JSON string or as a JSON number.
fn get_string(element: &Value, property_name: &str) -> Option<String> {
    // `JsonElement.TryGetProperty` throws InvalidOperationException for an element that is not
    // an object; ffprobe never prints such a file, and here it counts as "no such property".
    match element.as_object()?.get(property_name)? {
        Value::String(text) => Some(text.clone()),
        Value::Number(number) => Some(number.to_string()),
        _ => None,
    }
}

/// Reads an integer property (number or numeric string); zero when missing or not a number.
fn get_int32(element: &Value, property_name: &str) -> i32 {
    get_string(element, property_name)
        .and_then(|text| dotnet_text::try_parse_i64(&text))
        .and_then(|value| i32::try_from(value).ok())
        .unwrap_or(0)
}
