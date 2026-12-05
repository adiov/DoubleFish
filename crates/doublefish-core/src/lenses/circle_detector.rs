//! Port of src/DoubleFish.Core/Lenses/CircleDetector.cs.
//!
//! Finds the two fisheye image circles in a frame of a dual fisheye clip, so the user does not
//! have to position them by hand. Public entry point: it lives in the Lenses folder with its
//! implementation, but in the `Api` namespace in the C#.
//!
//! The entry points that decode a frame ([`detect`], [`detect_single`]) run ffmpeg, so they exist
//! only with the `ffmpeg` feature, and they fail with that module's error type (which holds the
//! cases of [`crate::api::Error`], `CircleNotFound` among them). The C# is asynchronous; here
//! they block until the result is there.

use crate::api::EyeCircle;
#[cfg(feature = "ffmpeg")]
use crate::api::{EyeCircles, MediaInfo};
#[cfg(feature = "ffmpeg")]
use crate::ffmpeg::{ffmpeg_argument_format, ffmpeg_errors, ffmpeg_installation, ffmpeg_process, media_probe};
#[cfg(feature = "ffmpeg")]
use crate::{CancellationToken, TimeSpan};

/// The frame is analysed at no more than this width. A circle fit averages over thousands of rim
/// pixels, so a reduced picture still locates the circle to a fraction of a source pixel, and
/// decoding and scanning it takes a fraction of the time.
pub(crate) const MAX_ANALYSIS_WIDTH_PIXELS: i32 = 1280;

/// Decodes one frame of the clip and fits a circle to the lit area in each half of it. Works
/// best on a bright, evenly lit frame; on a dark frame the edge of the image circle cannot be
/// told from the scene.
///
/// `path` is the full path of the dual fisheye source clip, `time` the position in the clip of
/// the frame to analyse, measured from its start; the token cancels the analysis.
///
/// Returns the circles in the left and right half of the source frame, in pixels of the whole
/// frame. Apply them with `ConversionSettings::with_circles`.
///
/// Fails with `FFmpegNotFound` when ffmpeg could not be found, `FFmpegFailed` when the clip could
/// not be read or the frame could not be decoded (for example a time past the end of the clip),
/// `FileNotFound` when the clip does not exist, `InvalidData` when the clip has no video stream,
/// `CircleNotFound` when no plausible circle could be found in the frame (the message says which
/// half and why), and `Cancelled` when the token was cancelled.
#[cfg(feature = "ffmpeg")]
pub fn detect(path: &str, time: TimeSpan, cancellation_token: &CancellationToken) -> crate::ffmpeg::Result<EyeCircles> {
    let (gray_pixels, width, height, scale_x, scale_y) = decode_for_analysis(path, time, cancellation_token)?;
    let in_analysis_pixels = super::circle_finder::find_circles(&gray_pixels, width, height)?;
    Ok(EyeCircles::new(
        scale_circle(&in_analysis_pixels.left, scale_x, scale_y),
        scale_circle(&in_analysis_pixels.right, scale_x, scale_y),
    ))
}

/// Measures the visible image circle of a single-fisheye recording in source pixels. The top and
/// bottom may be clipped when the side arcs are still visible.
#[cfg(feature = "ffmpeg")]
pub fn detect_single(path: &str, time: TimeSpan, cancellation_token: &CancellationToken) -> crate::ffmpeg::Result<EyeCircle> {
    let (gray_pixels, width, height, scale_x, scale_y) = decode_for_analysis(path, time, cancellation_token)?;
    Ok(scale_circle(&super::circle_finder::find_single_circle(&gray_pixels, width, height)?, scale_x, scale_y))
}

/// Returns (pixels, width, height, scale x, scale y).
#[cfg(feature = "ffmpeg")]
fn decode_for_analysis(
    path: &str,
    time: TimeSpan,
    cancellation_token: &CancellationToken,
) -> crate::ffmpeg::Result<(Vec<u8>, i32, i32, f64, f64)> {
    // `ArgumentException.ThrowIfNullOrEmpty(path)`.
    if path.is_empty() {
        return Err(crate::api::Error::argument("The value cannot be an empty string.", "path").into());
    }

    let source = media_probe::probe(path, cancellation_token)?;
    let (width, height) = choose_analysis_size(source.width, source.height);
    let pixels = decode_gray_frame(&source, time, width, height, cancellation_token)?;
    Ok((pixels, width, height, f64::from(source.width) / f64::from(width), f64::from(source.height) / f64::from(height)))
}

/// Size at which the frame is analysed: the source size, or a reduced size with the same shape
/// when the source is wider than [`MAX_ANALYSIS_WIDTH_PIXELS`]. Returns (width, height).
pub(crate) fn choose_analysis_size(source_width_pixels: i32, source_height_pixels: i32) -> (i32, i32) {
    if source_width_pixels <= MAX_ANALYSIS_WIDTH_PIXELS {
        return (source_width_pixels, source_height_pixels);
    }

    let reduction = f64::from(MAX_ANALYSIS_WIDTH_PIXELS) / f64::from(source_width_pixels);
    let height_pixels = 1.max((f64::from(source_height_pixels) * reduction).round_ties_even() as i32);
    (MAX_ANALYSIS_WIDTH_PIXELS, height_pixels)
}

/// Converts a circle found in the reduced picture to source pixels. The two scale factors differ
/// only by the rounding of the reduced height, so the radius uses their mean.
pub(crate) fn scale_circle(circle: &EyeCircle, scale_x: f64, scale_y: f64) -> EyeCircle {
    EyeCircle::new(
        circle.center_x_pixels * scale_x,
        circle.center_y_pixels * scale_y,
        circle.radius_pixels * (scale_x + scale_y) / 2.0,
    )
}

/// Asks ffmpeg for one frame, reduced to the analysis size and converted to 8 bit grayscale, as
/// raw bytes on its standard output.
#[cfg(feature = "ffmpeg")]
fn decode_gray_frame(
    source: &MediaInfo,
    time: TimeSpan,
    width_pixels: i32,
    height_pixels: i32,
    cancellation_token: &CancellationToken,
) -> crate::ffmpeg::Result<Vec<u8>> {
    let tools = ffmpeg_installation::locate()?;

    let size = format!("{width_pixels}:{height_pixels}");
    let mut arguments: Vec<String> = Vec::new();
    arguments.extend(
        [
            "-hide_banner", "-loglevel", "error", "-nostdin",
            "-noautorotate", // frame as stored, matching the probed size
        ]
        .map(str::to_string),
    );
    if !source.is_still_image {
        let seek_seconds = ffmpeg_argument_format::seconds(if time < TimeSpan::ZERO { TimeSpan::ZERO } else { time });
        arguments.extend(["-ss".to_string(), seek_seconds]);
    }

    arguments.extend([
        "-i".to_string(),
        source.path.clone(),
        "-map".to_string(),
        "0:v:0".to_string(),
        "-frames:v".to_string(),
        "1".to_string(),
        "-vf".to_string(),
        format!("scale={size}:flags=area,format=gray"),
        "-f".to_string(),
        "rawvideo".to_string(),
        "-pix_fmt".to_string(),
        "gray".to_string(),
        "pipe:1".to_string(),
    ]);

    let result = ffmpeg_process::run_and_capture_output(&tools.ffmpeg_path, &arguments, cancellation_token)?;

    if result.exit_code != 0 {
        return Err(ffmpeg_errors::create(
            "FFmpeg could not decode a frame for circle detection",
            result.exit_code,
            &result.standard_error,
        ));
    }

    // The C# product is unchecked; the analysis size is at most 1280 pixels wide.
    let expected_byte_count = width_pixels.wrapping_mul(height_pixels);
    if (result.standard_output.len() as i64) < i64::from(expected_byte_count) {
        return Err(ffmpeg_errors::failed(
            "FFmpeg returned no frame for circle detection. The requested time may be past the end of the clip.",
            result.exit_code,
            result.standard_error,
        ));
    }

    Ok(result.standard_output)
}
