//! Port of src/DoubleFish.Core/FFmpeg/MediaProbe.cs (`DoubleFish.Core.Api.MediaProbe`).
//!
//! Reads the properties of a video file with ffprobe.

use std::fs::File;
use std::path::Path;

use crate::api::{CanonLog3Mp4Gamut, FFmpegToolPaths, MediaInfo};
use crate::calibration::clip_thumbnail_reader;
use crate::calibration::raw_shooting_settings::RawShootingSettings;
use crate::support::{dotnet_path, dotnet_text};
use crate::CancellationToken;

use super::{
    cinema_raw_frame_source, cinema_raw_sample_format, ffmpeg_errors, ffmpeg_installation, ffmpeg_process,
    ffprobe_json_parser, Error, Result,
};

/// Whether the path has a supported JPEG still-image extension.
pub fn is_jpeg_still_path(path: &str) -> bool {
    let extension = dotnet_path::get_extension(path);
    dotnet_text::equals_ordinal_ignore_case(extension, ".jpg") || dotnet_text::equals_ordinal_ignore_case(extension, ".jpeg")
}

/// Reads frame size, frame rate, length, codec, bit depth, colour tags, audio presence and start
/// timecode of a clip. Takes a fraction of a second; the file is not decoded.
///
/// The frame size is the stored one: a rotation flag in the container is ignored (dual fisheye
/// clips do not carry one, and the engine decodes without auto-rotation so that circle
/// coordinates stay valid).
///
/// Returns the properties of the file's first video stream. Fails with [`Error::FileNotFound`]
/// when the file does not exist, `FFmpegNotFound` when ffprobe could not be found, `FFmpegFailed`
/// when ffprobe could not read the file, [`Error::InvalidData`] when the file has no video
/// stream, and [`Error::Cancelled`] when the token was cancelled.
pub fn probe(path: &str, cancellation_token: &CancellationToken) -> Result<MediaInfo> {
    if dotnet_text::is_null_or_white_space(Some(path)) {
        return Err(Error::argument(
            if path.is_empty() {
                "The value cannot be an empty string."
            } else {
                "The value cannot be an empty string or composed entirely of whitespace."
            },
            "path",
        ));
    }

    let tools = ffmpeg_installation::locate()?;
    probe_with_tools(&tools, path, cancellation_token)
}

/// Same as the public function, with the tools already located.
pub(crate) fn probe_with_tools(tools: &FFmpegToolPaths, path: &str, cancellation_token: &CancellationToken) -> Result<MediaInfo> {
    let full_path = dotnet_path::get_full_path(path).map_err(|message| Error::argument(message, ""))?;
    if !dotnet_path::file_exists(&full_path) {
        return Err(Error::FileNotFound { message: format!("The file was not found: {full_path}"), path: full_path });
    }

    let result = ffmpeg_process::run_and_capture_output(&tools.ffprobe_path, &build_arguments(&full_path), cancellation_token)?;

    if result.exit_code != 0 {
        return Err(ffmpeg_errors::create(
            &format!("'{full_path}' could not be read as a media file; it is not a video, or it is damaged"),
            result.exit_code,
            &result.standard_error,
        ));
    }

    let json = String::from_utf8_lossy(&result.standard_output);
    // `Encoding.UTF8.GetString` keeps a byte order mark as a character, which is then not JSON.
    let mut source = ffprobe_json_parser::parse(&json, &full_path)?;
    if cinema_raw_frame_source::is_cinema_raw(&source) {
        let raw_info = cinema_raw_sample_format::try_read(&full_path, cancellation_token)?;
        let shooting = RawShootingSettings::read(Path::new(&full_path), cancellation_token)?;
        source = MediaInfo {
            video_codec: "craw".to_string(),
            bit_depth: raw_info.bit_depth.unwrap_or(0),
            raw_active_crop: raw_info.crop,
            raw_camera_profile: shooting.camera_profile,
            raw_shooting_iso_speed: shooting.iso_speed,
            raw_shooting_color_temperature_kelvin: shooting.color_temperature_kelvin,
            ..source
        };
    } else if !source.is_still_image
        && matches!(source.video_codec.as_str(), "h264" | "hevc")
        && dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(&full_path), ".mp4")
    {
        let mut stream = File::open(&full_path)?;
        let read_full_range_gamut = source.has_standard_r5c_mp4_dimensions()
            && source.video_codec == "hevc"
            && source.bit_depth == 10
            && matches!(source.pixel_format.as_str(), "yuv420p10le" | "yuv422p10le");
        // `requireXfvcBrand` has the C# default (false).
        let (has_log3, has_cinema_gamut, mp4_gamut) =
            clip_thumbnail_reader::read_canon_log3_profile(&mut stream, cancellation_token, false, read_full_range_gamut)?;
        source = MediaInfo {
            has_recorded_canon_log3: has_log3,
            has_recorded_canon_log3_cinema_gamut: has_cinema_gamut,
            recorded_canon_log3_mp4_gamut: mp4_gamut,
            ..source
        };
        // Use the same recorded MP4 description as the camera's colour classifier.
        // FFprobe versions have different precedence when the HEVC VUI disagrees.
        source = match mp4_gamut {
            Some(CanonLog3Mp4Gamut::Bt709) => MediaInfo {
                color_range: Some("pc".to_string()),
                color_transfer: None,
                color_primaries: Some("bt709".to_string()),
                color_matrix: Some("bt709".to_string()),
                ..source
            },
            Some(CanonLog3Mp4Gamut::Bt2020) => MediaInfo {
                color_range: Some("pc".to_string()),
                color_transfer: None,
                color_primaries: Some("bt2020".to_string()),
                color_matrix: Some("bt2020nc".to_string()),
                ..source
            },
            None => source,
        };
    }

    Ok(source)
}

/// The ffprobe command line: errors only on the error stream, and the container ("format") and
/// stream descriptions as JSON on standard output.
pub(crate) fn build_arguments(full_path: &str) -> Vec<String> {
    ["-hide_banner", "-v", "error", "-of", "json", "-show_format", "-show_streams", "-i", full_path]
        .iter()
        .map(|argument| (*argument).to_string())
        .collect()
}
