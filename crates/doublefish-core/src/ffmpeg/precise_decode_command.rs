//! Port of src/DoubleFish.Core/FFmpeg/PreciseDecodeCommand.cs.
//!
//! The FFmpeg command that feeds the remap engine in precise projection, shared by the export
//! (`precise_export_command_builder`, many frames) and the preview (`PrecisePreview`, one frame),
//! so the two decode the clip in exactly the same way. Pure: it only assembles strings.
//!
//! ```text
//! ffmpeg -hide_banner -loglevel error -nostdin -y -noautorotate
//!        [-ss START] [-t LENGTH] -i INPUT
//!        -filter_complex "[0:v](timing)(reduction)(colour step)(conversion to 16-bit planes)[vraw]"
//!        -map [vraw] -an -sn -dn -fps_mode passthrough [-frames:v COUNT]
//!        -f rawvideo -pix_fmt FORMAT TARGET
//! ```
//!
//! - **-y**: the target may be a named pipe (`RawVideoOutputChannel`), which to FFmpeg is a file
//!   that already exists.
//! - **-fps_mode passthrough**: every frame that leaves the filter graph is written exactly once.
//!   Whether frames are repeated or dropped to keep time is decided inside the graph, by
//!   [`build_constant_rate_filter`].
//! - **Conversions are written out** ([`build_conversion_to_raw_frames`]): size, range, matrix,
//!   chroma position and rounding are all named, nothing is left to FFmpeg's defaults.

use super::precise_frame_format::PreciseFrameFormat;
use super::{ffmpeg_argument_format, Error, Result};
use crate::api::{MediaInfo, Rational};
use crate::projection::{filter_graph_builder, pixel_format_family, scale_filter_color_matrix};
use crate::support::dotnet_text;
use crate::TimeSpan;

/// Label of the decode graph's output: the 16-bit planes sent down the pipe.
pub(crate) const RAW_VIDEO_LABEL: &str = "[vraw]";

/// Where the colour samples of a 4:2:0 or 4:2:2 picture sit relative to the luma samples: level
/// with the left luma sample of each pair (and, for 4:2:0, half way between two rows). That is
/// what H.264, H.265 and ProRes mean when a file does not say otherwise, and what the files we
/// write are understood as.
///
/// It has to be named because FFmpeg 7.1's converter assumes the middle of the pair instead,
/// even for a frame tagged "left" (measured: a colour detail at luma column 32.0 came out at
/// 32.5). Unnamed, colour would travel half a source pixel to the right on the way in and half an
/// output pixel to the left on the way out, which only cancels when the output is as large as the
/// source and not rotated. A clip that really uses another position (rare) is off by at most half
/// a colour sample.
pub(crate) const ASSUMED_CHROMA_LOCATION: &str = "left";

/// Scaler options used for every conversion: bicubic interpolation (when the size changes or
/// colour planes are brought to full resolution), exact rounding, colour planes at full
/// resolution before a matrix is applied.
const EXACT_CONVERSION_FLAGS: &str = "flags=bicubic+accurate_rnd+full_chroma_int";

/// `ArgumentException.ThrowIfNullOrWhiteSpace(value)`.
pub(crate) fn throw_if_null_or_white_space(value: &str, parameter_name: &'static str) -> Result<()> {
    if value.is_empty() {
        return Err(Error::argument("The value cannot be an empty string.", parameter_name));
    }

    if dotnet_text::is_null_or_white_space(Some(value)) {
        return Err(Error::argument("The value cannot be an empty string or composed entirely of whitespace.", parameter_name));
    }

    Ok(())
}

/// Builds the argument list.
///
/// - `source`: the probed clip; its path is the input.
/// - `seek`: value for `-ss` before the input; `None` = from the start.
/// - `duration`: value for `-t` before the input; `None` = to the end.
/// - `filter_chain`: the filters between the clip's video and the raw frames, without labels.
/// - `frame_limit`: stop after this many frames (`-frames:v`); `None` = no limit.
/// - `pixel_format`: FFmpeg name for the pixel layout written to the pipe.
/// - `raw_video_target`: where FFmpeg writes the frames: `RawVideoOutputChannel::ffmpeg_target`.
/// - `initialize_vulkan`: starts a Vulkan filter device for libplacebo (the C# default is false).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build(
    source: &MediaInfo,
    seek: Option<TimeSpan>,
    duration: Option<TimeSpan>,
    filter_chain: &str,
    frame_limit: Option<i64>,
    pixel_format: &str,
    raw_video_target: &str,
    initialize_vulkan: bool,
) -> Result<Vec<String>> {
    throw_if_null_or_white_space(pixel_format, "pixelFormat")?;
    throw_if_null_or_white_space(filter_chain, "filterChain")?;
    throw_if_null_or_white_space(raw_video_target, "rawVideoTarget")?;

    let mut arguments: Vec<String> =
        ["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-noautorotate"].map(str::to_string).to_vec();

    if initialize_vulkan {
        arguments.extend(["-init_hw_device", "vulkan=doublefish", "-filter_hw_device", "doublefish"].map(str::to_string));
    }

    if let Some(start) = seek {
        arguments.extend(["-ss".to_string(), ffmpeg_argument_format::seconds(start)]);
    }

    if let Some(length) = duration {
        arguments.extend(["-t".to_string(), ffmpeg_argument_format::seconds(length)]);
    }

    arguments.extend(["-i".to_string(), source.path.clone()]);
    arguments.extend([
        "-filter_complex".to_string(),
        format!("{}{filter_chain}{RAW_VIDEO_LABEL}", filter_graph_builder::INPUT_LABEL),
    ]);
    arguments.extend(["-map", RAW_VIDEO_LABEL, "-an", "-sn", "-dn"].map(str::to_string));
    arguments.extend(["-fps_mode", "passthrough"].map(str::to_string));
    if let Some(limit) = frame_limit {
        arguments.extend(["-frames:v".to_string(), limit.to_string()]);
    }

    arguments.extend(["-f", "rawvideo", "-pix_fmt", pixel_format, raw_video_target].map(str::to_string));
    Ok(arguments)
}

/// The filter that turns whatever time stamps the clip has into an evenly spaced stream at
/// `frame_rate`, starting at time 0 of what FFmpeg reads: one frame per 1 / rate, a missing frame
/// replaced by a repeat of the one before it, a surplus frame dropped.
///
/// The frames lose their time stamps in the pipe and are numbered again by the encoding process,
/// so they must be evenly spaced **before** they enter it, or picture and sound drift apart. For
/// a clip recorded at a constant rate without faults this filter passes every frame through
/// untouched (checked frame by frame against FFmpeg's output without it). It matters for a
/// damaged clip (frames the decoder had to drop: measured 286 of 300), a clip whose picture
/// starts later than its sound (the first picture is held from time 0), and a clip with a
/// variable frame rate (resampled to its average rate).
///
/// **Rounding.** Each frame goes to the output slot its time falls into. Read from the start of
/// the clip, frames sit *on* the slot times, so the nearest slot is taken ("near": tolerant of
/// time stamps that are off by up to half a frame, as in containers with millisecond times).
/// After a seek that was placed half a frame before the first wanted frame
/// (`PreciseFrameWindow::decoder_seek`), frames sit in the *middle* between slot times, and
/// rounding down gives the same half-frame tolerance on both sides.
///
/// **Where slot 0 is.** After a seek, at the seek point (time 0 of what FFmpeg reads); the seek
/// already allows for pictures that sit between the slot times. Read from the start of the clip,
/// at `slot_grid_offset`, so that such pictures sit on the slot times instead of half way between
/// two of them (`PreciseFrameWindow::slot_grid_offset`).
///
/// - `frame_rate`: the clip's frame rate, exact (30000/1001 stays 30000/1001).
/// - `seek_is_half_a_frame_early`: true when the command seeks to half a frame before the first wanted frame.
/// - `slot_grid_offset`: how far the clip's pictures sit from the slot times counted from the
///   start of the file; zero for a camera clip (the C# default).
pub(crate) fn build_constant_rate_filter(frame_rate: Rational, seek_is_half_a_frame_early: bool, slot_grid_offset: TimeSpan) -> String {
    let rounding = if seek_is_half_a_frame_early { "down" } else { "near" };
    let first_slot_time_seconds = if seek_is_half_a_frame_early {
        "0".to_string()
    } else {
        dotnet_text::format_double_custom(slot_grid_offset.total_seconds(), 6)
    };
    format!("fps=fps={frame_rate}:round={rounding}:start_time={first_slot_time_seconds}")
}

/// The filter chain that turns decoded frames into the raw frame layout at the wanted size
/// (`precise_decode_size`).
///
/// - **With a LUT:** the reduction (if any) in the clip's own pixel format, then the fast path's
///   colour step in 16 bits: conversion to RGB with named range, chroma position and matrix, then
///   the LUT. The reduction is a step of its own, with its format named, so that FFmpeg cannot
///   move the conversion to RGB into it, where the LUT's range rule would not apply.
/// - **YCbCr frames, no LUT:** one scale filter reduces and brings the colour planes to full
///   resolution, 16 bits. Both ranges are named, the same one twice, so no level is changed.
/// - **RGB frames, no LUT** (every preview, and the export of a clip that is not stored as
///   YCbCr): one scale filter reduces and converts, with the clip's matrix named when the clip is
///   YCbCr (BT.709 for an untagged clip, as everywhere in the engine).
///
/// - `source`: the probed clip.
/// - `format`: layout of the raw frames.
/// - `lut_path`: full path of the .cube file to apply, or `None` for no colour processing.
/// - `lut_expects_full_range_code_values`: see `filter_graph_builder::build`.
/// - `frame_width_pixels`, `frame_height_pixels`: size of the raw frames: the clip's, or less.
/// - `share_input_chroma_pairs`: whether the display transform consumes shared 4:2:2 chroma pairs
///   (the C# default is false).
pub(crate) fn build_conversion_to_raw_frames(
    source: &MediaInfo,
    format: PreciseFrameFormat,
    lut_path: Option<&str>,
    lut_expects_full_range_code_values: bool,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    share_input_chroma_pairs: bool,
) -> Result<String> {
    let reduces = frame_width_pixels != source.width || frame_height_pixels != source.height;
    let size = format!("w={frame_width_pixels}:h={frame_height_pixels}");
    let source_is_y_cb_cr = pixel_format_family::is_y_cb_cr(Some(&source.pixel_format));
    let chroma_location = source_is_y_cb_cr.then_some(ASSUMED_CHROMA_LOCATION);

    if let Some(lut_path) = lut_path.filter(|path| !path.is_empty()) {
        let reduction = if reduces { format!("scale={size}:flags=bicubic,format={},", source.pixel_format) } else { String::new() };
        let lut_chain = filter_graph_builder::build_lut_chain(
            source,
            lut_path,
            lut_expects_full_range_code_values,
            Some(format.pixel_format_name()),
            chroma_location,
            share_input_chroma_pairs,
        )?;
        return Ok(reduction + &lut_chain);
    }

    let mut options: Vec<String> = Vec::new();
    if reduces {
        options.push(size);
    }

    if let Some(chroma_location) = chroma_location {
        options.push(format!("in_chroma_loc={chroma_location}"));
    }

    if !format.is_rgb() {
        let range = if format == PreciseFrameFormat::YuvFullRange { "pc" } else { "tv" };
        options.push(format!("in_range={range}:out_range={range}"));
    } else if source_is_y_cb_cr {
        if let Some(matrix) = scale_filter_color_matrix::for_conversion_to_rgb(source.color_matrix.as_deref()) {
            options.push(format!("in_color_matrix={matrix}"));
        }
    }

    options.push(EXACT_CONVERSION_FLAGS.to_string());
    Ok(format!("scale={},format={}", options.join(":"), format.pixel_format_name()))
}
