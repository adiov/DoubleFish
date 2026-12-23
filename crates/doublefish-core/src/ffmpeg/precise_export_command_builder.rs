//! Port of src/DoubleFish.Core/FFmpeg/PreciseExportCommandBuilder.cs.
//!
//! Builds the two ffmpeg argument lists of a precise-projection export. Pure: it only assembles
//! strings.
//!
//! Precise projection splits the single command of the fast export (`export_command_builder`) in
//! two, with our own resampler between them:
//!
//! ```text
//! DECODER  ffmpeg -hide_banner -loglevel error -nostdin -y -noautorotate
//!                 [-ss START] [-t LENGTH] -i INPUT
//!                 -filter_complex "[0:v]fps=..,(reduction, colour step, conversion to 16-bit planes)[vraw]"
//!                 -map [vraw] -an -sn -dn -fps_mode passthrough [-frames:v COUNT]
//!                 -f rawvideo -pix_fmt FORMAT PIPE          (see precise_decode_command)
//!
//!          (our resampler: one source frame in, one side-by-side frame out)
//!
//! ENCODER  ffmpeg -hide_banner -loglevel error -y
//!                 -f rawvideo -pixel_format FORMAT -video_size 2WxW -framerate RATE -i pipe:0
//!                 [-ss FIRST-FRAME-TIME] [-t LENGTH] -vn -i INPUT          (only when audio is kept)
//!                 -filter_complex "[0:v](colour labels)[vout];[vout]scale=..,format=..,setparams=..[vfinal]"
//!                 -map [vfinal]  ( -map 1:a:0 -c:a copy | -map 1:a:0 -c:a aac -b:a 256k | -an )
//!                 -sn -dn  VIDEO-ENCODER-OPTIONS  -pix_fmt FORMAT
//!                 ( -timecode HH:MM:SS;FF | -metadata timecode= -write_tmcd 0 )
//!                 -progress pipe:1 -nostats  -f mp4|mov OUTPUT
//! ```
//!
//! Everything after the pictures (output format chain, colour tags, audio, encoder options,
//! progress, container) is produced by the same functions as the fast export's command, so the
//! two cannot drift apart.
//!
//! - **Time stamps.** Raw frames carry none; the encoder numbers them at the clip's exact frame
//!   rate. The decoder therefore delivers an evenly spaced stream
//!   (`precise_decode_command::build_constant_rate_filter`: a frame the decoder had to drop is
//!   replaced by a repeat, a late start of the picture is filled, a variable frame rate is
//!   resampled), and `-frames:v` ends it after exactly the trim range's frames. See
//!   `PreciseFrameWindow` for how trim and sound are lined up.
//! - **Chroma position.** Both conversions between subsampled colour and full-resolution planes
//!   name it (`precise_decode_command::ASSUMED_CHROMA_LOCATION`), the decoder's on the way in and
//!   the encoder's output chain on the way out.
//! - **Colour labels.** Raw frames carry no tags either. The first filter of the encoder's graph
//!   puts the source's known tags back on YCbCr frames (labels only, no sample changes), so that
//!   the output chain sees the same frames the fast export's chain sees.
//! - **Timecode.** The encoder's first input is raw video, which has no timecode for FFmpeg to
//!   pass on, so the timecode of the first converted frame is worked out from the clip's
//!   (`export_start_timecode`) and given to the encoder as an option, as in the fast export.

use super::export_command_builder::EncoderPlatform;
use super::output_color_tags::OutputColorTags;
use super::precise_decode_command::{self, throw_if_null_or_white_space};
use super::precise_frame_format::PreciseFrameFormat;
use super::precise_frame_window::PreciseFrameWindow;
use super::{
    cinema_raw_frame_source, export_command_builder, export_start_timecode, ffmpeg_argument_format, precise_nvenc_export,
    r5c_mp4_audio, video_layout_filter, Error, Result,
};
use crate::api::{
    AudioMode, ColorTransform, ConversionSettings, EncoderOptions, MediaInfo, Rational, TheaterCrop, TheaterDisplayMode, VideoCodec,
    VideoOutputLayout,
};
use crate::calibration::factory_lens_defaults;
use crate::projection::{filter_graph_builder, filter_graph_text};
use crate::support::dotnet_path;
use crate::TimeSpan;

/// Arguments of the decoding process: reads the clip, makes its frames evenly spaced in time,
/// reduces them when the output is much smaller than the source, applies the colour transform
/// when there is one, and writes raw frames in `format` to `raw_video_target`. The command itself
/// is `precise_decode_command`, shared with the preview.
///
/// - `source`: the probed clip.
/// - `format`: layout of the raw frames, from `PreciseFrameFormat::for_export`.
/// - `window`: the frames to decode.
/// - `lut_path`: full path of the .cube file to apply, or `None` for no colour processing.
/// - `lut_expects_full_range_code_values`: see `filter_graph_builder::build`.
/// - `frame_width_pixels`, `frame_height_pixels`: size of the raw frames, from `precise_decode_size`.
/// - `raw_video_target`: where FFmpeg writes the frames: `RawVideoOutputChannel::ffmpeg_target`.
/// - `neural_upscale_shader_path`: an optional mpv-compatible luma doubling shader (null by default in the C#).
/// - `share_input_chroma_pairs`: whether the display transform consumes shared 4:2:2 chroma pairs
///   (false by default in the C#).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_decoder_arguments(
    source: &MediaInfo,
    format: PreciseFrameFormat,
    window: &PreciseFrameWindow,
    lut_path: Option<&str>,
    lut_expects_full_range_code_values: bool,
    frame_width_pixels: i32,
    frame_height_pixels: i32,
    raw_video_target: &str,
    neural_upscale_shader_path: Option<&str>,
    share_input_chroma_pairs: bool,
) -> Result<Vec<String>> {
    let timing = precise_decode_command::build_constant_rate_filter(
        source.frame_rate,
        window.seek_is_half_a_frame_early(),
        window.slot_grid_offset,
    );
    let mut converted_source = source.clone();
    let mut upscale = String::new();
    if let Some(neural_upscale_shader_path) = neural_upscale_shader_path {
        const PIXEL_FORMAT: &str = "yuv444p16le";
        let full_path = dotnet_path::get_full_path(neural_upscale_shader_path).map_err(|message| Error::argument(message, "path"))?;
        let shader = filter_graph_text::quote_path_for_filter_option(&full_path)?;
        upscale = format!(
            "libplacebo=w=iw*2:h=ih*2:format={PIXEL_FORMAT}:disable_linear=1:apply_filmgrain=0:custom_shader_path={shader},"
        );
        converted_source.width = source.width.wrapping_mul(2);
        converted_source.height = source.height.wrapping_mul(2);
        converted_source.pixel_format = PIXEL_FORMAT.to_string();
    }
    let conversion = precise_decode_command::build_conversion_to_raw_frames(
        &converted_source,
        format,
        lut_path,
        lut_expects_full_range_code_values,
        frame_width_pixels,
        frame_height_pixels,
        neural_upscale_shader_path.is_none() && share_input_chroma_pairs,
    )?;

    precise_decode_command::build(
        source,
        window.decoder_seek,
        window.decoder_duration,
        &format!("{timing},{upscale}{conversion}"),
        window.frame_count,
        format.pixel_format_name(),
        raw_video_target,
        neural_upscale_shader_path.is_some(),
    )
}

pub(crate) fn build_source_yuv_decoder_arguments(
    source: &MediaInfo,
    window: &PreciseFrameWindow,
    raw_video_target: &str,
) -> Result<Vec<String>> {
    precise_decode_command::build(
        source,
        window.decoder_seek,
        window.decoder_duration,
        &precise_decode_command::build_constant_rate_filter(source.frame_rate, window.seek_is_half_a_frame_early(), window.slot_grid_offset),
        window.frame_count,
        &format!("+{}", source.pixel_format),
        raw_video_target,
        false,
    )
}

/// The parameters of [`build_encoder_arguments`] that are optional in the C#, with the C#
/// defaults as `Default`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct EncoderArgumentOptions {
    /// How to arrange the projected eyes before encoding.
    pub(crate) layout: VideoOutputLayout,
    /// Aspect ratio when the remapper produces Theater frames.
    pub(crate) theater_crop: TheaterCrop,
    /// Display aspect ratio for 3D Theater.
    pub(crate) theater_mode: TheaterDisplayMode,
    /// The incoming frame already has 8-bit 4:2:0 samples in the output matrix and range.
    pub(crate) prepacked420: bool,
    /// Drop alternate rows for the large top-bottom stereo format before chroma reduction, if needed.
    pub(crate) half_height_stereo360: bool,
    /// The incoming frame already has 10-bit 4:4:4 samples in the output matrix and range.
    pub(crate) prepacked444: bool,
    /// Explicit HEVC level for a verified High-tier RAW viewing export, or `None`.
    pub(crate) raw_viewing_nvenc_level: Option<String>,
    /// Use the 59.94 fps RAW viewing GOP and B-picture count.
    pub(crate) raw_viewing_nvenc_gop: bool,
    /// The final RAW pipeline frame count, when known.
    pub(crate) raw_frame_count: Option<i64>,
}

impl Default for EncoderArgumentOptions {
    fn default() -> Self {
        EncoderArgumentOptions {
            layout: VideoOutputLayout::Stereo180,
            theater_crop: TheaterCrop::Wide,
            theater_mode: TheaterDisplayMode::Mode1,
            prepacked420: false,
            half_height_stereo360: false,
            prepacked444: false,
            raw_viewing_nvenc_level: None,
            raw_viewing_nvenc_gop: false,
            raw_frame_count: None,
        }
    }
}

/// Arguments of the encoding process: reads raw side-by-side frames from standard input, takes
/// the sound from the clip, and writes the video file.
///
/// - `source`: the probed clip (frame rate, colour tags, audio).
/// - `settings`: conversion settings; the output size and `color` are read.
/// - `encoder`: codec, quality and audio choices.
/// - `format`: layout of the raw frames arriving on standard input.
/// - `window`: the frames being converted; places the sound.
/// - `output_file_path`: the file to write; its extension chooses the container.
/// - `options`: the optional parameters of the C# method.
pub(crate) fn build_encoder_arguments(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    format: PreciseFrameFormat,
    window: &PreciseFrameWindow,
    output_file_path: &str,
    options: &EncoderArgumentOptions,
) -> Result<Vec<String>> {
    build_encoder_arguments_for(EncoderPlatform::current(), source, settings, encoder, format, window, output_file_path, options)
}

/// [`build_encoder_arguments`] for a named platform (not in the C#; see `EncoderPlatform`).
/// `EncoderPlatform::Nvidia` is the command of the C#. On `EncoderPlatform::VideoToolbox` the hardware choice
/// and ProRes name Apple's encoders (`export_command_builder::add_video_encoder_arguments_for`), and of the
/// options the C# adds for hevc_nvenc only the ones every encoder knows remain: the key-frame distance and
/// the number of B-pictures. The tier, the level, `-tune`, the look-ahead, the adaptive quantisation and
/// `-b_ref_mode` have no VideoToolbox counterpart.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_encoder_arguments_for(
    platform: EncoderPlatform,
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    format: PreciseFrameFormat,
    window: &PreciseFrameWindow,
    output_file_path: &str,
    options: &EncoderArgumentOptions,
) -> Result<Vec<String>> {
    let nvidia = platform == EncoderPlatform::Nvidia;
    let EncoderArgumentOptions {
        layout,
        theater_crop,
        theater_mode,
        prepacked420,
        half_height_stereo360,
        prepacked444,
        ref raw_viewing_nvenc_level,
        raw_viewing_nvenc_gop,
        raw_frame_count,
    } = *options;
    throw_if_null_or_white_space(output_file_path, "outputFilePath")?;

    let pixel_format = export_command_builder::get_pixel_format_for(platform, encoder)?;
    if prepacked420 && pixel_format != "yuv420p" {
        return Err(Error::argument("Prepacked 4:2:0 frames require an 8-bit 4:2:0 encoder.", "encoder"));
    }
    if prepacked444 && !matches!(pixel_format, "yuv444p10le" | "yuv444p16le") {
        return Err(Error::argument("Prepacked 4:4:4 frames require a planar 10-bit 4:4:4 encoder.", "encoder"));
    }
    let prepacked = prepacked420 || prepacked444;
    let color_tags = OutputColorTags::for_export(source, &settings.color);
    let (input_width, mut input_height) = layout.projected_dimensions(settings.output_eye_size_pixels, theater_crop);
    if half_height_stereo360 && prepacked420 {
        input_height /= 2;
    }

    // FFmpeg's `rawvideo` input reads a pipe in 32 KB pieces, which takes longer than encoding an 8K
    // picture. `image2pipe` reads each frame of a known size at once and hands on the same packets.
    let frame_pixels = i64::from(input_width) * i64::from(input_height);
    let frame_bytes = if prepacked420 { frame_pixels * 3 / 2 } else { frame_pixels * 6 };
    let mut arguments: Vec<String> = vec![
        "-hide_banner".to_string(),
        "-loglevel".to_string(),
        "error".to_string(),
        "-y".to_string(),
        "-f".to_string(),
        "image2pipe".to_string(),
        "-frame_size".to_string(),
        frame_bytes.to_string(),
        "-codec:v".to_string(),
        "rawvideo".to_string(),
        "-pixel_format".to_string(),
        if prepacked444 {
            "yuv444p10le"
        } else if prepacked420 {
            pixel_format
        } else {
            format.pixel_format_name()
        }
        .to_string(),
        "-video_size".to_string(),
        format!("{input_width}x{input_height}"),
        "-framerate".to_string(),
        source.frame_rate.to_string(),
        "-i".to_string(),
        "pipe:0".to_string(),
    ];

    // The sound comes from the clip itself, as a second input.
    const AUDIO_INPUT_INDEX: i32 = 1;
    let audio_movie_time_scale = r5c_mp4_audio::get_precise_movie_time_scale(source, settings, encoder, output_file_path);
    let keeps_audio = source.has_audio && encoder.audio != AudioMode::None;
    if keeps_audio {
        let (seek, duration) = if audio_movie_time_scale.is_some() {
            r5c_mp4_audio::input_times(source, window, None)?
        } else {
            (window.audio_seek, window.audio_duration)
        };
        add_seek_arguments(&mut arguments, seek, duration);
        arguments.extend(["-vn".to_string(), "-i".to_string(), source.path.clone()]);
    }

    let is_rf_52mm_dual_fisheye = factory_lens_defaults::find_by_lens_name(settings.lens_model.as_ref().map(|model| model.lens_name.as_str()))
        == Some(factory_lens_defaults::rf_52mm_dual_fisheye());
    let mut source_labels = if prepacked {
        export_command_builder::build_color_tag_filter(&color_tags).unwrap_or_else(|| "null".to_string())
    } else {
        build_raw_frame_label_filter(source, format)
    };
    if !prepacked
        && format.is_rgb()
        && color_tags.matrix.as_deref() == Some("bt709")
        && color_tags.range.as_deref() == Some("tv")
        && source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
        && is_rf_52mm_dual_fisheye
        && !precise_nvenc_export::use_ffmpeg_limited_levels()
    {
        // Swscale expects RGB white at 255 x 256. RAW development uses all 65536 codes.
        // Normalize before YCbCr conversion so nominal white stays 235 in 8 bits and 940 in 10 bits.
        const COMPONENT: &str = "round(val*65280/65535)";
        source_labels += &format!(",lutrgb=r={COMPONENT}:g={COMPONENT}:b={COMPONENT}");
    }
    if layout == VideoOutputLayout::StereoTheater {
        source_labels +=
            if theater_crop == TheaterCrop::Wide && theater_mode == TheaterDisplayMode::Mode2 { ",setsar=1/2" } else { ",setsar=1/1" };
    }
    let projected = format!("{}{source_labels}{}", filter_graph_builder::INPUT_LABEL, filter_graph_builder::OUTPUT_LABEL);
    // Stacking the two eyes can discard their colour tags. Restore them without resampling.
    let mut prepacked_labels = if prepacked && layout == VideoOutputLayout::Stereo360 {
        export_command_builder::build_color_tag_filter(&color_tags).unwrap_or_else(|| "null".to_string())
    } else {
        "null".to_string()
    };
    // Widen the packed carrier to the 16-bit planar representation NVENC uses.
    // The original 10-bit codes occupy the most significant bits.
    if prepacked444 && pixel_format == "yuv444p16le" {
        prepacked_labels += ",format=yuv444p16le";
    }
    let output_filter = if prepacked {
        format!("{}{prepacked_labels}{}", filter_graph_builder::OUTPUT_LABEL, export_command_builder::FINAL_VIDEO_LABEL)
    } else {
        export_command_builder::build_output_format_chain(
            pixel_format,
            &color_tags,
            Some(precise_decode_command::ASSUMED_CHROMA_LOCATION),
            format.is_rgb(),
        )
    };
    let mut full_filter_graph = format!(
        "{};{output_filter}",
        video_layout_filter::append(
            &projected,
            layout,
            crate::api::ProjectionMode::Precise,
            half_height_stereo360 && !prepacked420,
            prepacked444 && color_tags.range.as_deref() == Some("tv")
        )
    );
    let (mut mapped_audio, mut audio_filter) =
        export_command_builder::get_camera_audio_mapping(source, settings, encoder, AUDIO_INPUT_INDEX);
    if mapped_audio.is_none() {
        // The C# hands the same `out` variable to both calls: the second call resets the filter.
        (mapped_audio, audio_filter) = get_raw_audio_mapping(source, encoder);
    }
    if let Some(audio_filter) = audio_filter {
        full_filter_graph.push(';');
        full_filter_graph.push_str(&audio_filter);
    }

    arguments.extend(["-filter_complex".to_string(), full_filter_graph]);
    arguments.extend(["-map", export_command_builder::FINAL_VIDEO_LABEL].map(str::to_string));

    export_command_builder::add_audio_arguments(
        &mut arguments,
        source,
        encoder,
        AUDIO_INPUT_INDEX,
        window.audio_duration.is_some() && audio_movie_time_scale.is_none(),
        mapped_audio.as_deref(),
    );
    if let Some(clock) = audio_movie_time_scale {
        arguments.extend(["-movie_timescale".to_string(), ffmpeg_argument_format::integer(clock)]);
    }
    arguments.extend(["-sn", "-dn"].map(str::to_string));

    let is_nvidia_editing_export =
        cinema_raw_frame_source::is_cinema_raw(source) && encoder.codec == VideoCodec::H265Nvenc && encoder.hevc444;

    // The size of the encoded pictures, and the HEVC level this command names (none: the encoder chooses).
    let dimensions = if half_height_stereo360 {
        (settings.output_width_pixels(), settings.output_height_pixels())
    } else {
        layout.get_dimensions(settings.output_eye_size_pixels, theater_crop)
    };
    let mut stated_level: Option<&str> = None;

    export_command_builder::add_video_encoder_arguments_for(
        platform,
        &mut arguments,
        encoder,
        if is_nvidia_editing_export { Some(get_nvidia_editing_buffer_kilobits(encoder)) } else { None },
    )?;
    if encoder.codec == VideoCodec::H265
        && keeps_audio
        && source.is_r5c_dual_fisheye_mp4(settings.lens_model.as_ref())
        && (matches!(window.frame_count, Some(1 | 2))
            || (source.has_matching_video_frame_rates
                && source.video_start_time == TimeSpan::ZERO
                && matches!(
                    source.reported_video_frame_count.map(|count| i64::from(count).wrapping_sub(window.first_frame_index)),
                    Some(1 | 2)
                )))
    {
        // Older libx265 builds can emit an invalid DTS when a one- or two-picture trim drains with reordering enabled.
        arguments.extend(["-bf", "0"].map(str::to_string));
    }
    if is_nvidia_editing_export {
        // Canon's 59.94 fps 4:4:4 editing export uses a fixed 15-frame GOP without B-frames.
        if nvidia {
            arguments.extend(
                ["-tune", "hq", "-tier", "high", "-g", "15", "-bf", "0", "-rc-lookahead", "0", "-spatial-aq", "0", "-temporal-aq", "0"]
                    .map(str::to_string),
            );
        } else {
            arguments.extend(["-g", "15", "-bf", "0"].map(str::to_string));
        }
        add_mp42_brand(&mut arguments, output_file_path);

        if nvidia && dimensions == (8192, 4096) && source.frame_rate == Rational::new(60000, 1001) {
            arguments.extend(["-level", "6.2"].map(str::to_string));
            stated_level = Some("6.2");
        }
    }
    if raw_viewing_nvenc_gop {
        if nvidia {
            arguments.extend(["-g", "30", "-bf", "2", "-b_ref_mode", "middle"].map(str::to_string));
        } else {
            arguments.extend(["-g", "30", "-bf", "2"].map(str::to_string));
        }
        // A one- or two-picture GOP contains only I/P pictures. Keep the encoder's
        // full reorder capability signalled while writing the actual decode timestamps.
        if matches!(raw_frame_count, Some(1 | 2)) {
            arguments.extend(["-bsf:v", "setts=pts=PTS:dts=PTS"].map(str::to_string));
        }
    }
    if let Some(raw_viewing_nvenc_level) = raw_viewing_nvenc_level.as_deref().filter(|_| nvidia) {
        // NVENC leaves the tier on Main when the level is selected automatically.
        arguments.extend(["-tier", "high", "-level", raw_viewing_nvenc_level].map(str::to_string));
        stated_level = Some(raw_viewing_nvenc_level);
    }
    if !nvidia && !is_nvidia_editing_export && !raw_viewing_nvenc_gop {
        export_command_builder::add_video_toolbox_key_frame_distance(&mut arguments, encoder);
    }
    if nvidia {
        // Not in the C#: without a peak rate the constant quality is held near the main tier's limit of the level.
        export_command_builder::add_nvenc_constant_quality_peak(
            &mut arguments,
            encoder,
            dimensions.0,
            dimensions.1,
            source.frame_rate,
            stated_level,
        );
    }
    add_r5c_log_mp4_metadata(&mut arguments, source, settings, encoder, &color_tags, output_file_path, prepacked444, prepacked420);
    arguments.extend(["-pix_fmt", export_command_builder::get_encoder_pixel_format_for(platform, encoder)?].map(str::to_string));
    if prepacked420 {
        arguments.extend(["-chroma_sample_location", precise_decode_command::ASSUMED_CHROMA_LOCATION].map(str::to_string));
    }
    export_start_timecode::add_arguments(&mut arguments, export_start_timecode::for_precise_export(source, window));
    arguments.extend(["-progress", "pipe:1", "-nostats"].map(str::to_string));
    arguments.extend(["-f", export_command_builder::get_container_format(output_file_path), output_file_path].map(str::to_string));
    Ok(arguments)
}

/// The encoder's rate-control buffer, in kilobits, of the Cinema RAW 4:4:4 NVENC export, for
/// FFmpeg's encoder (`-bufsize`) and the encoder in this process (`PreciseNvencExport`) alike.
/// Canon's export holds its bitrate over a twentieth of a second: with this buffer FFmpeg's
/// encoder reproduces the sizes of its frames (first frame 10 062 159 bytes against 10 067 199).
pub(crate) fn get_nvidia_editing_buffer_kilobits(encoder: &EncoderOptions) -> i32 {
    (encoder.video_bitrate_kbps / 20).max(1)
}

/// Canon's MP4 files state the major brand "mp42"; FFmpeg's default is "isom". Other containers keep theirs.
pub(crate) fn add_mp42_brand(arguments: &mut Vec<String>, output_file_path: &str) {
    if export_command_builder::get_container_format(output_file_path) == "mp4" {
        arguments.extend(["-brand", "mp42"].map(str::to_string));
    }
}

/// (`prepacked444` and `prepacked420` default to false in the C#.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn add_r5c_log_mp4_metadata(
    arguments: &mut Vec<String>,
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    tags: &OutputColorTags,
    output_file_path: &str,
    prepacked444: bool,
    prepacked420: bool,
) {
    let (range, matrix, primaries, transfer) =
        (tags.range.as_deref(), tags.matrix.as_deref(), tags.primaries.as_deref(), tags.transfer.as_deref());
    let developed_raw = source.raw_camera_profile.as_ref().is_some_and(|profile| profile.is_eos_r5c)
        && factory_lens_defaults::find_by_lens_name(settings.lens_model.as_ref().map(|model| model.lens_name.as_str()))
            == Some(factory_lens_defaults::rf_52mm_dual_fisheye());
    let recorded_log_mp4 = source.has_recorded_canon_log3 && source.is_r5c_dual_fisheye_mp4(settings.lens_model.as_ref());
    let partial_packed_description = prepacked444
        && (developed_raw || recorded_log_mp4)
        && matrix.is_some()
        && range.is_some()
        && (primaries.is_none() || transfer.is_none());
    let legacy_log_description =
        (developed_raw || recorded_log_mp4) && primaries.is_none() && transfer.is_none() && matrix == Some("bt709") && range == Some("pc");
    let hevc_description = matches!(encoder.codec, VideoCodec::H265 | VideoCodec::H265Nvenc)
        && encoder.hevc444
        && encoder.bit_depth == 10
        && (partial_packed_description || legacy_log_description);
    let packed_viewing = prepacked420
        && matches!(
            (range, matrix, primaries, transfer),
            (Some("tv"), Some("bt709"), Some("bt709"), Some("bt709"))
                | (Some("pc"), Some("bt2020nc"), Some("bt2020"), None | Some("bt709" | "smpte2084" | "arib-std-b67"))
                | (Some("pc"), Some("bt709"), Some("smpte431"), None | Some("smpte428"))
                | (Some("pc"), Some("bt709"), Some("bt709"), None)
                | (Some("pc"), Some("bt709"), None, Some("bt709" | "smpte428"))
        );
    let raw_viewing_description = developed_raw
        && !encoder.hevc444
        && encoder.bit_depth == 8
        && ((matches!(encoder.codec, VideoCodec::H264 | VideoCodec::H265) && (legacy_log_description || packed_viewing))
            || (encoder.codec == VideoCodec::H265Nvenc && prepacked420 && legacy_log_description));
    if !(hevc_description || raw_viewing_description) || export_command_builder::get_container_format(output_file_path) != "mp4" {
        return;
    }

    if raw_viewing_description {
        add_mp42_brand(arguments, output_file_path);
    }

    // Include the known matrix and range even when a gamut or transfer uses the unspecified code point.
    match arguments.iter().rposition(|argument| argument == "-movflags") {
        None => arguments.extend(["-movflags", "+write_colr"].map(str::to_string)),
        // Like the C#, this needs a value after the option (`arguments[flagsIndex + 1]`).
        Some(flags_index) => arguments[flags_index + 1] += "+write_colr",
    }
}

/// Which sound of a Cinema RAW clip (the command's second input) is written, as a `-map` value
/// (the C# return value), or `None` for the first audio stream as it is; and the filter-graph
/// part that produces it, when one is needed (the C# `out string? filter`).
fn get_raw_audio_mapping(source: &MediaInfo, encoder: &EncoderOptions) -> (Option<String>, Option<String>) {
    if !source.has_audio || encoder.audio == AudioMode::None || !cinema_raw_frame_source::is_cinema_raw(source) {
        return (None, None);
    }

    if encoder.audio == AudioMode::Copy {
        return (Some("1:a".to_string()), None);
    }

    if source.audio_stream_count >= 2 && source.audio_stream_count == source.audio_channel_count {
        let (mapping, filter) = export_command_builder::get_stereo_audio_mapping(1);
        return (Some(mapping), Some(filter));
    }

    (None, None)
}

/// The three argument lists of [`get_mux_arguments`] (its `out` parameters in the C#).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct MuxArguments {
    pub(crate) input_arguments: Vec<String>,
    pub(crate) map_arguments: Vec<String>,
    pub(crate) output_arguments: Vec<String>,
}

/// The parts of the encoder command that remain when the pictures arrive already encoded
/// (`PreciseNvencExport`): the sound input, its mapping and codec, the container tag and brand,
/// and the timecode, for an FFmpeg command whose first input is the HEVC stream.
pub(crate) fn get_mux_arguments(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    window: &PreciseFrameWindow,
    output_file_path: &str,
    frame_count: i64,
) -> Result<MuxArguments> {
    let mut input_arguments: Vec<String> = Vec::new();
    let mut map_arguments: Vec<String> = Vec::new();
    let mut output_arguments: Vec<String> = ["-tag:v", "hvc1"].map(str::to_string).to_vec();
    add_mp42_brand(&mut output_arguments, output_file_path);
    let audio_movie_time_scale = r5c_mp4_audio::get_precise_movie_time_scale(source, settings, encoder, output_file_path);
    if source.has_audio && encoder.audio != AudioMode::None {
        let (seek, duration) = if audio_movie_time_scale.is_some() {
            r5c_mp4_audio::input_times(source, window, Some(frame_count))?
        } else {
            (window.audio_seek, window.audio_duration)
        };
        add_seek_arguments(&mut input_arguments, seek, duration);
        input_arguments.extend(["-vn".to_string(), "-i".to_string(), source.path.clone()]);
    }

    let (mapped_audio, audio_filter) = get_raw_audio_mapping(source, encoder);
    if let Some(audio_filter) = audio_filter {
        map_arguments.extend(["-filter_complex".to_string(), audio_filter]);
    }

    export_command_builder::add_audio_arguments(
        &mut map_arguments,
        source,
        encoder,
        1,
        window.audio_duration.is_some() && audio_movie_time_scale.is_none(),
        mapped_audio.as_deref(),
    );
    if let Some(exact_movie_time_scale) = audio_movie_time_scale {
        output_arguments.extend(["-movie_timescale".to_string(), ffmpeg_argument_format::integer(exact_movie_time_scale)]);
    }
    export_start_timecode::add_arguments(&mut output_arguments, export_start_timecode::for_precise_export(source, window));
    Ok(MuxArguments { input_arguments, map_arguments, output_arguments })
}

/// The first filter of the encoder's graph. YCbCr frames get the source's known colour tags back;
/// RGB frames need none, so the filter is the do-nothing `null`.
pub(crate) fn build_raw_frame_label_filter(source: &MediaInfo, format: PreciseFrameFormat) -> String {
    const PASS_THROUGH_FILTER: &str = "null";
    if format.is_rgb() {
        return PASS_THROUGH_FILTER.to_string();
    }

    let source_tags = OutputColorTags::for_export(source, &ColorTransform::none());
    export_command_builder::build_color_tag_filter(&source_tags).unwrap_or_else(|| PASS_THROUGH_FILTER.to_string())
}

/// Adds `-ss` and `-t` as input options for the input that follows; a `None` value adds nothing.
fn add_seek_arguments(arguments: &mut Vec<String>, seek: Option<TimeSpan>, duration: Option<TimeSpan>) {
    if let Some(start) = seek {
        arguments.extend(["-ss".to_string(), ffmpeg_argument_format::seconds(start)]);
    }

    if let Some(length) = duration {
        arguments.extend(["-t".to_string(), ffmpeg_argument_format::seconds(length)]);
    }
}
