//! Port of src/DoubleFish.Core/FFmpeg/PreviewCommandBuilder.cs.
//!
//! Builds the ffmpeg argument lists that render a single frame as a PNG image on standard
//! output. Pure: it only assembles strings.
//!
//! What the shared options do:
//!
//! - `-ss` before `-i` seeks in the input: FFmpeg jumps to the key frame before the time and
//!   decodes forward to the exact frame, which is both fast and frame accurate.
//! - `-noautorotate` keeps the frame as stored, matching the frame size from the probe.
//! - `-frames:v 1 -f image2pipe -c:v png pipe:1` writes exactly one PNG to standard output.
//! - `-compression_level 1` trades a larger PNG for a much faster encode, which is what a preview wants.
//!
//! **The conversion to 8 bit RGB is written into the graph** ([`build_rgb_conversion_filters`])
//! rather than left to `-pix_fmt rgb24`, for two measured reasons (FFmpeg 7.1.1):
//!
//! - For a clip without a matrix tag FFmpeg converts with BT.601, while the export's LUT step and
//!   HD players assume BT.709; the same frame differed by up to 8 of 255 between a preview with
//!   and without a neutral LUT.
//! - The converter FFmpeg inserts by itself uses fast, rounded-down arithmetic: a 10 bit frame
//!   came out about 2 of 255 darker than the exact result. The flags
//!   `accurate_rnd+full_chroma_int` remove that.

use super::precise_decode_command::{self, throw_if_null_or_white_space};
use super::precise_frame_window::PreciseFrameWindow;
use super::{ffmpeg_argument_format, media_probe, Error, Result};
use crate::api::{ColorTransform, FactoryLensModel, MediaInfo};
use crate::color::{lut_provider, r5c_avc_vertical_filter};
use crate::projection::{filter_graph_builder, scale_filter_color_matrix};
use crate::TimeSpan;

/// Label of the finished 8 bit RGB picture in every graph built here.
const RGB_OUTPUT_LABEL: &str = "[vpng]";

// Replicate one row in each plane before the vertical convolution. In
// YUV 4:2:0 that means two luma rows and one chroma row at each edge.
const AVC_VERTICAL_FILTER_PREFIX: &str = "pad=iw:ih+4:0:2,fillborders=top=2:bottom=2:mode=smear,\
    convolution=0m='1 2 1':0mode=column:0rdiv=0.25:1m='1 2 1':1mode=column:1rdiv=0.25:2m='1 2 1':2mode=column:2rdiv=0.25,\
    lutyuv=y='clip(val,16,235)':u='clip(val,16,240)':v='clip(val,16,240)',crop=iw:ih-4:0:2,";

/// The filters in front of the scaling of a source preview: the normalization of an R5 C AVC
/// clip and, with a colour transform, its LUT. (`color` defaults to null in the C#.)
pub(crate) fn get_source_filter_prefix(
    source: &MediaInfo,
    lens_model: Option<&FactoryLensModel>,
    color: Option<&ColorTransform>,
) -> Result<String> {
    if !source.is_r5c_dual_fisheye_mp4(lens_model) {
        return Ok(String::new());
    }

    let normalization = if r5c_avc_vertical_filter::matches_source(source) { AVC_VERTICAL_FILTER_PREFIX } else { "" };
    let Some(color) = color else {
        return Ok(normalization.to_string());
    };
    let Some(lut_path) = lut_provider::get_lut_path(color)? else {
        return Ok(normalization.to_string());
    };

    // The source preview retains the native raster through colour processing.
    // Scale the resulting RGB to the viewer size after the LUT, as with projection bypassed.
    let lut = filter_graph_builder::build_lut_chain(
        source,
        &lut_path,
        lut_provider::expects_full_range_code_values(color),
        Some("gbrp16le"),
        Some(precise_decode_command::ASSUMED_CHROMA_LOCATION),
        lut_provider::shares_input_chroma_pairs(source, color),
    )?;
    Ok(format!("{normalization}{lut}{},", lut_provider::preview_output_color_filter(color)))
}

/// Arguments that render one converted frame through a filter graph from `filter_graph_builder`.
///
/// - `input_path`: full path of the source clip.
/// - `time`: the frame shown is the first one at or after this time, from the start of the clip.
/// - `filter_graph`: the graph text; its output pad must be `filter_graph_builder::OUTPUT_LABEL`.
/// - `source_color_matrix`: the clip's YCbCr matrix tag (`MediaInfo::color_matrix`), `None` when
///   untagged. Decides how a graph output that is still YCbCr is turned into RGB.
/// - `graph_output_is_y_cb_cr`: true (the C# default) when the graph's output is YCbCr (a YCbCr
///   clip without a LUT); false when it is already RGB (after a LUT, or for a clip that is not
///   stored as YCbCr). No matrix is named for an RGB output: FFmpeg 7.1 does **not** ignore the
///   option there but sends the RGB picture through YCbCr and back with two different matrices,
///   which shifted saturated colours by up to 9 of 255 in every preview with a LUT (measured:
///   224,134,98 shown as 232,140,95).
/// - `is_still_image`: true to read the single picture without seeking (the C# default is false).
pub(crate) fn build_converted_frame_arguments(
    input_path: &str,
    time: TimeSpan,
    filter_graph: &str,
    source_color_matrix: Option<&str>,
    graph_output_is_y_cb_cr: bool,
    is_still_image: bool,
) -> Result<Vec<String>> {
    let graph = build_converted_rgb_graph(filter_graph, source_color_matrix, graph_output_is_y_cb_cr)?;
    build_single_frame_arguments(input_path, time, &format!("{graph}{RGB_OUTPUT_LABEL}"), is_still_image)
}

/// Arguments that render one frame of the unconverted source, scaled down to at most
/// `max_width_pixels` wide. The aspect ratio is kept and the frame is never enlarged.
///
/// This command is built without probing the clip (one process per frame keeps the circle editor
/// responsive), so it cannot know whether the clip has a matrix tag: an untagged clip is shown
/// with FFmpeg's BT.601 default here. The picture is for positioning circles, not for judging
/// colour.
///
/// - `input_path`: full path of the source clip.
/// - `time`: the frame shown is the first one at or after this time, from the start of the clip.
/// - `max_width_pixels`: largest width of the image, at least 2.
/// - `source_filter_prefix`: optional source normalization and colour processing before scaling
///   (empty is the C# default).
pub(crate) fn build_source_frame_arguments(
    input_path: &str,
    time: TimeSpan,
    max_width_pixels: i32,
    source_filter_prefix: &str,
) -> Result<Vec<String>> {
    throw_if_null_or_white_space(input_path, "inputPath")?;
    if max_width_pixels < 2 {
        return Err(Error::argument_out_of_range(
            format!("maxWidthPixels ('{max_width_pixels}') must be greater than or equal to '2'."),
            "maxWidthPixels",
        ));
    }

    // min(iw, N) never enlarges; h=-2 keeps the aspect ratio and rounds
    // the height to an even number. The quotes protect the comma inside
    // min() from being read as a filter separator.
    let width = ffmpeg_argument_format::integer(max_width_pixels);
    let filter_graph = format!(
        "{}{source_filter_prefix}scale=w='min(iw,{width})':h=-2:{}{RGB_OUTPUT_LABEL}",
        filter_graph_builder::INPUT_LABEL,
        build_rgb_conversion_filters()
    );
    let is_still_image = media_probe::is_jpeg_still_path(input_path);
    let mut arguments = build_single_frame_arguments(input_path, time, &filter_graph, is_still_image)?;
    // The first picture needs no other: one decoder thread gives it sooner than many that each start on
    // a later picture, with a sixth of the memory at 8K. At any other time the pictures before it count.
    if time <= TimeSpan::ZERO && !is_still_image {
        let input = arguments.iter().position(|argument| argument == "-i").expect("the arguments name an input");
        arguments.splice(input..input, ["-threads", "1"].map(str::to_string));
    }
    Ok(arguments)
}

pub(crate) fn build_playback_arguments(
    source: &MediaInfo,
    window: &PreciseFrameWindow,
    rgb_graph: &str,
    raw_video_target: &str,
) -> Vec<String> {
    let timing = precise_decode_command::build_constant_rate_filter(
        source.frame_rate,
        window.seek_is_half_a_frame_early(),
        window.slot_grid_offset,
    );
    let mut arguments: Vec<String> =
        ["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-noautorotate"].map(str::to_string).to_vec();
    if let Some(start) = window.decoder_seek {
        arguments.extend(["-ss".to_string(), ffmpeg_argument_format::seconds(start)]);
    }
    arguments.extend(["-i".to_string(), source.path.clone()]);
    arguments.extend(["-filter_complex".to_string(), format!("{rgb_graph},{timing}{RGB_OUTPUT_LABEL}")]);
    arguments.extend(["-map", RGB_OUTPUT_LABEL, "-an", "-sn", "-dn"].map(str::to_string));
    arguments.extend(["-fps_mode", "passthrough"].map(str::to_string));
    if let Some(count) = window.frame_count {
        arguments.extend(["-frames:v".to_string(), count.to_string()]);
    }
    arguments.extend(["-f", "rawvideo", "-pix_fmt", "rgb24", "-threads:v", "1", raw_video_target].map(str::to_string));
    arguments
}

pub(crate) fn build_converted_rgb_graph(
    filter_graph: &str,
    source_color_matrix: Option<&str>,
    graph_output_is_y_cb_cr: bool,
) -> Result<String> {
    throw_if_null_or_white_space(filter_graph, "filterGraph")?;

    // A trailing ";" would leave an empty chain in front of ours.
    let geometry_chains = filter_graph.trim_end_matches(crate::support::dotnet_text::is_white_space).trim_end_matches(';');
    let matrix = match scale_filter_color_matrix::for_conversion_to_rgb(source_color_matrix) {
        Some(name) if graph_output_is_y_cb_cr => format!("in_color_matrix={name}:"),
        _ => String::new(),
    };
    Ok(format!("{geometry_chains};{}scale={matrix}{}", filter_graph_builder::OUTPUT_LABEL, build_rgb_conversion_filters()))
}

pub(crate) fn build_sized_source_rgb_graph(width: i32, height: i32, source_filter_prefix: &str) -> String {
    format!(
        "{}{source_filter_prefix}scale=w={}:h={}:{}",
        filter_graph_builder::INPUT_LABEL,
        ffmpeg_argument_format::integer(width),
        ffmpeg_argument_format::integer(height),
        build_rgb_conversion_filters()
    )
}

/// The tail of a `scale` filter's options plus the format filter that together give exact 8 bit
/// RGB: bilinear resampling (only relevant when the scale filter also changes the size), exact
/// rounding, colour planes brought to full resolution before the conversion.
fn build_rgb_conversion_filters() -> &'static str {
    "flags=bilinear+accurate_rnd+full_chroma_int,format=rgb24"
}

fn build_single_frame_arguments(input_path: &str, time: TimeSpan, filter_graph: &str, is_still_image: bool) -> Result<Vec<String>> {
    throw_if_null_or_white_space(input_path, "inputPath")?;
    let seek_time = if time < TimeSpan::ZERO { TimeSpan::ZERO } else { time };
    let mut arguments: Vec<String> = ["-hide_banner", "-loglevel", "error", "-nostdin", "-noautorotate"].map(str::to_string).to_vec();
    // The image2 demuxer may drop its only frame if given even a zero seek.
    if !is_still_image {
        arguments.extend(["-ss".to_string(), ffmpeg_argument_format::seconds(seek_time)]);
    }
    arguments.extend(
        [
            "-i",
            input_path,
            "-filter_complex",
            filter_graph,
            "-map",
            RGB_OUTPUT_LABEL,
            "-frames:v",
            "1",
            "-an",
            "-sn",
            "-dn",
            "-f",
            "image2pipe",
            "-c:v",
            "png",
            "-pix_fmt",
            "rgb24",
            "-compression_level",
            "1",
            "pipe:1",
        ]
        .map(str::to_string),
    );
    Ok(arguments)
}
