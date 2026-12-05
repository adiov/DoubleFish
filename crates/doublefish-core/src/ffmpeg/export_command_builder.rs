//! Port of src/DoubleFish.Core/FFmpeg/ExportCommandBuilder.cs.
//!
//! Builds the complete ffmpeg argument list of an export from its settings and the operation's
//! processor choice, without running FFmpeg.
//!
//! The command has this shape (one list element per word):
//!
//! ```text
//! ffmpeg -hide_banner -loglevel error -nostdin -y -noautorotate
//!        [-ss IN] [-t LENGTH] -i INPUT
//!        -filter_complex "GEOMETRY;[vout]scale=..,format=..,setparams=..[vfinal]"
//!        -map [vfinal]  ( -map 0:a:0 -c:a copy | -map 0:a:0 -c:a aac -b:a 256k | -an )
//!        -sn -dn  VIDEO-ENCODER-OPTIONS  -pix_fmt FORMAT
//!        ( -timecode HH:MM:SS;FF | -metadata timecode= -write_tmcd 0 )
//!        -progress pipe:1 -nostats  -f mp4|mov OUTPUT
//! ```
//!
//! Why it is built this way (each point checked against FFmpeg 7.1.1):
//!
//! - **Trim.** `-ss` and `-t` are input options, placed before `-i`. FFmpeg then seeks to the key
//!   frame before IN, decodes and drops frames up to exactly IN, and stops reading after LENGTH.
//!   Video is frame accurate, and copied audio starts within one audio packet (about 20 ms) of
//!   the video, so picture and sound stay in sync.
//! - **Colour tags.** With a filter graph, the output options `-color_primaries` and `-color_trc`
//!   are ignored: the encoder takes these properties from the filtered frames. The tags are
//!   therefore set inside the graph with the `setparams` filter.
//! - **Pixel format.** The geometry graph leaves the frame in whatever format suits it (possibly
//!   RGB after a LUT). The output chain converts to the encoder's format and names the YCbCr
//!   matrix and range explicitly, so that a conversion from RGB cannot silently fall back to
//!   FFmpeg's BT.601 default.
//! - **Timecode.** The output's timecode track starts at the timecode of the first frame written:
//!   the source's, advanced by the frames the trim start skips (`export_start_timecode`). It is
//!   always stated, or ruled out, explicitly; left alone, FFmpeg copies the source's start
//!   timecode unchanged even into a trimmed file.

use super::output_color_tags::OutputColorTags;
use super::precise_decode_command::throw_if_null_or_white_space;
use super::{export_start_timecode, ffmpeg_argument_format, Error, Result};
use crate::api::{
    AudioMode, ColorTransform, ColorTransformKind, ConversionSettings, EncoderOptions, EncoderSpeed, MediaInfo, RateControlMode,
    TrimRange, VideoCodec,
};
use crate::projection::{filter_graph_builder, pixel_format_family};
use crate::sink::video_toolbox::{self, VideoToolboxFormat};
use crate::sink::VideoToolboxCodec;
use crate::support::{dotnet_path, dotnet_text};
use crate::TimeSpan;

/// Label of the fully formatted video that the command maps into the output file.
pub(crate) const FINAL_VIDEO_LABEL: &str = "[vfinal]";

/// The largest decoder buffer (`-bufsize`) hevc_nvenc is given, in kilobits: what HEVC level
/// 6.2, high tier, allows a 4:4:4 stream.
pub(crate) const LARGEST_NVENC_BUFFER_KILOBITS: i32 = 2_000_000;

/// Builds the argument list.
///
/// - `source`: the probed source clip; its `path` is the input file.
/// - `settings`: conversion settings; only `trim` and `color` are read here, the geometry is
///   already in `geometry_filter_graph`.
/// - `encoder`: codec, quality and audio choices.
/// - `geometry_filter_graph`: the graph from `filter_graph_builder::build` for the export
///   purpose, ending in `filter_graph_builder::OUTPUT_LABEL`.
/// - `output_file_path`: the file FFmpeg writes (the exporter passes a temporary name). Its
///   extension, .mp4 or .mov, chooses the container.
///
/// Returns the arguments for ffmpeg, one element each, unquoted.
pub(crate) fn build(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    geometry_filter_graph: &str,
    output_file_path: &str,
) -> Result<Vec<String>> {
    build_for(EncoderPlatform::current(), source, settings, encoder, geometry_filter_graph, output_file_path)
}

/// Not in the C#: which hardware encoders the codec choices of `EncoderOptions` stand for. The C# knows the
/// NVIDIA ones only; this is how the same choices reach Apple's on macOS.
///
/// | `VideoCodec` | [`Self::Nvidia`] (the C#) | [`Self::VideoToolbox`] |
/// | --- | --- | --- |
/// | `H264` | libx264 | libx264 (the software encoder is what was chosen) |
/// | `H265` | libx265 | libx265 (the software encoder is what was chosen) |
/// | `H265Nvenc` (the hardware choice) | hevc_nvenc | hevc_videotoolbox, hardware only |
/// | `ProRes422HQ` | prores_ks | prores_videotoolbox (the chip's ProRes encoder where it has one, else Apple's software one) |
///
/// The names of the VideoToolbox encoders and options are in `sink::video_toolbox` (unverified, see there).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum EncoderPlatform {
    /// Windows (and every system that is not macOS): the command lines of the C#.
    Nvidia,

    /// macOS on Apple silicon.
    VideoToolbox,
}

impl EncoderPlatform {
    /// The platform of the system this program was built for. The only place where the target decides; every
    /// function below takes the platform as an argument, so both are compiled and tested everywhere.
    pub(crate) const fn current() -> EncoderPlatform {
        if cfg!(target_os = "macos") {
            EncoderPlatform::VideoToolbox
        } else {
            EncoderPlatform::Nvidia
        }
    }
}

/// [`build`] for a named platform.
pub(crate) fn build_for(
    platform: EncoderPlatform,
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    geometry_filter_graph: &str,
    output_file_path: &str,
) -> Result<Vec<String>> {
    throw_if_null_or_white_space(geometry_filter_graph, "geometryFilterGraph")?;
    throw_if_null_or_white_space(output_file_path, "outputFilePath")?;

    let pixel_format = get_pixel_format_for(platform, encoder)?;
    let color_tags = OutputColorTags::for_export(source, &settings.color);

    let mut arguments: Vec<String> =
        ["-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-noautorotate"].map(str::to_string).to_vec();

    add_trim_arguments(&mut arguments, &settings.trim);
    arguments.extend(["-i".to_string(), source.path.clone()]);

    // Chains of a graph are separated by ";". A trailing separator on the
    // geometry graph would give an empty chain, so it is removed first.
    let geometry_chains = geometry_filter_graph.trim_end_matches(dotnet_text::is_white_space).trim_end_matches(';');
    let mut full_filter_graph = format!(
        "{geometry_chains};{}",
        build_output_format_chain(pixel_format, &color_tags, None, is_widened_to_full_scale(source, &settings.color))
    );
    let (mapped_audio, audio_filter) = get_camera_audio_mapping(source, settings, encoder, 0);
    if let Some(audio_filter) = audio_filter {
        full_filter_graph.push(';');
        full_filter_graph.push_str(&audio_filter);
    }
    arguments.extend(["-filter_complex".to_string(), full_filter_graph]);
    arguments.extend(["-map", FINAL_VIDEO_LABEL].map(str::to_string));

    add_audio_arguments(&mut arguments, source, encoder, 0, settings.trim.out.is_some(), mapped_audio.as_deref());

    // No subtitle or data tracks (cameras add timecode and telemetry
    // tracks that the output containers may not accept).
    arguments.extend(["-sn", "-dn"].map(str::to_string));

    add_video_encoder_arguments_for(platform, &mut arguments, encoder, None)?;
    if platform == EncoderPlatform::VideoToolbox {
        add_video_toolbox_key_frame_distance(&mut arguments, encoder);
    }
    if platform == EncoderPlatform::Nvidia {
        add_nvenc_constant_quality_peak(
            &mut arguments,
            encoder,
            settings.output_width_pixels(),
            settings.output_height_pixels(),
            source.frame_rate,
            None,
        );
    }
    arguments.extend(["-pix_fmt", get_encoder_pixel_format_for(platform, encoder)?].map(str::to_string));
    export_start_timecode::add_arguments(&mut arguments, export_start_timecode::for_fast_export(source, &settings.trim));

    // Machine-readable progress on standard output instead of the
    // human-readable status line.
    arguments.extend(["-progress", "pipe:1", "-nostats"].map(str::to_string));

    arguments.extend(["-f", get_container_format(output_file_path), output_file_path].map(str::to_string));
    Ok(arguments)
}

/// Which sound of an R5 C clip with four mono tracks is written: the `-map` value (the C# return
/// value) and the filter-graph part that produces it (the C# `out string? filter`), each `None`
/// when the first audio stream is taken as it is.
pub(crate) fn get_camera_audio_mapping(
    source: &MediaInfo,
    settings: &ConversionSettings,
    encoder: &EncoderOptions,
    audio_input_index: i32,
) -> (Option<String>, Option<String>) {
    if !source.has_audio || !source.has_four_mono_pcm_48k_tracks || !source.is_r5c_dual_fisheye_mp4(settings.lens_model.as_ref()) {
        return (None, None);
    }

    match encoder.audio {
        AudioMode::Aac => {
            let (mapping, filter) = get_stereo_audio_mapping(audio_input_index);
            (Some(mapping), Some(filter))
        }
        AudioMode::Copy => (Some(ffmpeg_argument_format::integer(audio_input_index) + ":a"), None),
        AudioMode::None => (None, None),
    }
}

/// The `-map` value (the C# return value) and the filter (the C# `out string filter`) that join
/// the first two mono tracks of an input into one stereo stream.
pub(crate) fn get_stereo_audio_mapping(input: i32) -> (String, String) {
    // Canon uses the first two mono tracks as left and right.
    const OUTPUT: &str = "[stereoaudio]";
    let index = ffmpeg_argument_format::integer(input);
    let filter = format!("[{index}:a:0][{index}:a:1]join=inputs=2:channel_layout=stereo:map=0.0-FL|1.0-FR{OUTPUT}");
    (OUTPUT.to_string(), filter)
}

/// True for a clip whose 16-bit samples, as the filter graph of the fast projection hands them to
/// [`build_output_format_chain`], are at full scale: full-range YCbCr 4:4:4 without a colour
/// transform. No plane of such a clip is resampled on the way to `yuv444p16le`, and FFmpeg 7.1
/// then widens full-range samples so that white becomes 65535 (10-bit 800 becomes 51250, not
/// 51200). Every other clip is widened by a shift. Measured: with the shift rule 511 of the 1024
/// luma codes of a full-range yuv444p10le clip came out one code too high; with the full-scale
/// rule none.
pub(crate) fn is_widened_to_full_scale(source: &MediaInfo, color: &ColorTransform) -> bool {
    color.kind == ColorTransformKind::None
        && source.color_range.as_deref() == Some("pc")
        && pixel_format_family::is_y_cb_cr(Some(&source.pixel_format))
        && source.pixel_format.contains("444p")
}

/// The pixel format handed to the encoder. All of them are 4:2:0 except ProRes 422 HQ, which is
/// 4:2:2 and always 10 bit.
///
/// - libx264, libx265: `yuv420p` or `yuv420p10le`.
/// - hevc_nvenc: `yuv420p` or `p010le` (the 10 bit layout graphics cards use; hevc_nvenc does not
///   accept yuv420p10le).
/// - prores_ks: `yuv422p10le`.
pub(crate) fn get_pixel_format(encoder: &EncoderOptions) -> Result<&'static str> {
    get_pixel_format_for(EncoderPlatform::current(), encoder)
}

/// [`get_pixel_format`] for a named platform: the format the output chain of the filter graph ends in.
///
/// On [`EncoderPlatform::VideoToolbox`] it is the same for H.264 and H.265 (so a 4:4:4 export still gets its
/// 16-bit planes and the ten-bit rounding there) and the two-plane 4:2:2 10-bit layout for ProRes, which
/// prores_videotoolbox takes instead of prores_ks's `yuv422p10le` (the same samples in another layout). What
/// the encoder is handed is [`get_encoder_pixel_format_for`].
pub(crate) fn get_pixel_format_for(platform: EncoderPlatform, encoder: &EncoderOptions) -> Result<&'static str> {
    if platform == EncoderPlatform::VideoToolbox && encoder.codec == VideoCodec::ProRes422HQ {
        return Ok(video_toolbox::command_format(VideoToolboxCodec::ProRes422Hq, true, false).pixel_format);
    }

    let is_ten_bit = encoder.bit_depth == 10;
    Ok(match encoder.codec {
        VideoCodec::H265 if encoder.hevc444 => "yuv444p10le",
        VideoCodec::H265Nvenc if encoder.hevc444 => "yuv444p16le",
        VideoCodec::H264 | VideoCodec::H265 => {
            if is_ten_bit {
                "yuv420p10le"
            } else {
                "yuv420p"
            }
        }
        VideoCodec::H265Nvenc => {
            if is_ten_bit {
                "p010le"
            } else {
                "yuv420p"
            }
        }
        VideoCodec::ProRes422HQ => "yuv422p10le",
        VideoCodec::DpxSequence => return Err(unknown_video_codec()),
    })
}

/// Not in the C#: the value of the output option `-pix_fmt`, the format the encoder is handed. The same as
/// [`get_pixel_format_for`] except for a 4:4:4 export on the hardware encoder of
/// [`EncoderPlatform::VideoToolbox`]: VideoToolbox has no hardware HEVC 4:4:4 encoder, so that export is
/// written as HEVC 4:2:2 10-bit and FFmpeg reduces the chroma between the graph and the encoder.
pub(crate) fn get_encoder_pixel_format_for(platform: EncoderPlatform, encoder: &EncoderOptions) -> Result<&'static str> {
    if platform == EncoderPlatform::VideoToolbox && encoder.codec == VideoCodec::H265Nvenc {
        return Ok(video_toolbox_hevc_format(encoder).pixel_format);
    }

    get_pixel_format_for(platform, encoder)
}

/// The VideoToolbox HEVC format of the hardware choice (`VideoCodec::H265Nvenc`) with these options.
fn video_toolbox_hevc_format(encoder: &EncoderOptions) -> VideoToolboxFormat {
    video_toolbox::command_format(VideoToolboxCodec::Hevc, encoder.bit_depth == 10, encoder.hevc444)
}

/// `new ArgumentOutOfRangeException(nameof(encoder), encoder.Codec, "Unknown video codec.")`.
fn unknown_video_codec() -> Error {
    Error::argument_out_of_range("Unknown video codec.", "encoder")
}

/// The filter chain appended after the geometry graph. It takes
/// `filter_graph_builder::OUTPUT_LABEL` and produces [`FINAL_VIDEO_LABEL`]:
///
/// 1. `scale=out_color_matrix=..:out_range=..` fixes the YCbCr matrix and range of the result
///    (left out when neither is known). The frame size is not changed.
/// 2. `format=..` converts to the encoder's pixel format.
/// 3. `lutyuv=..` rounds 16-bit samples to the 10-bit values hevc_nvenc keeps (only for
///    `yuv444p16le`, see [`build_ten_bit_reduction_filter`]).
/// 4. `setparams=..` writes the colour tags onto the frames, from where the encoder copies them
///    into the file (left out when no tag is known).
///
/// - `pixel_format`: the encoder's pixel format, from [`get_pixel_format`].
/// - `color_tags`: matrix, range and tags of the output.
/// - `output_chroma_location`: where the colour samples of the 4:2:0 or 4:2:2 output are to sit,
///   as the scale filter names it ("left"), or `None` (the C# default) to leave it to FFmpeg. The
///   fast export passes `None`: its frames arrive with their colour planes already reduced.
///   Precise projection hands over full-resolution colour planes and names the position, see
///   `precise_decode_command::ASSUMED_CHROMA_LOCATION`.
/// - `sixteen_bit_samples_use_full_scale`: true when the 16-bit samples were made from RGB, so
///   that full-range white is 65535 (precise projection of developed RAW frames). False (the C#
///   default) when they are a clip's own 8 or 10 bit samples widened by FFmpeg, which shifts them
///   (10-bit 1023 becomes 65472): those go back by the same shift.
pub(crate) fn build_output_format_chain(
    pixel_format: &str,
    color_tags: &OutputColorTags,
    output_chroma_location: Option<&str>,
    sixteen_bit_samples_use_full_scale: bool,
) -> String {
    let mut filters: Vec<String> = Vec::new();

    let mut scale_options: Vec<String> = Vec::new();
    if let Some(scale_matrix) = color_tags.scale_filter_matrix_name() {
        scale_options.push(format!("out_color_matrix={scale_matrix}"));
    }

    if let Some(range) = &color_tags.range {
        scale_options.push(format!("out_range={range}"));
    }

    if let Some(output_chroma_location) = output_chroma_location {
        if !matches!(pixel_format, "yuv444p10le" | "yuv444p16le") {
            scale_options.push(format!("out_chroma_loc={output_chroma_location}"));
        }
    }

    if !scale_options.is_empty() {
        filters.push(format!("scale={}", scale_options.join(":")));
    }

    filters.push(format!("format={pixel_format}"));
    if pixel_format == "yuv444p16le" {
        filters.push(build_ten_bit_reduction_filter(if sixteen_bit_samples_use_full_scale { color_tags.range.as_deref() } else { None }));
    }

    if let Some(tag_filter) = build_color_tag_filter(color_tags) {
        filters.push(tag_filter);
    }

    format!("{}{}{FINAL_VIDEO_LABEL}", filter_graph_builder::OUTPUT_LABEL, filters.join(","))
}

/// The filter that makes 16-bit samples into the 10-bit values hevc_nvenc is to encode, written
/// back as 16-bit samples whose top ten bits hold them. The encoder keeps the top ten bits of
/// `yuv444p16le` and drops the rest; left to that, every sample comes out half a 10-bit step too
/// low on average (measured: -1.2, -0.2 and -1.4 codes in red, green and blue).
///
/// - Full range ("pc"): white is 65535 in 16 bits and 1023 in 10, so samples are scaled by
///   1023/65535 and rounded, colour differences around their middle (32768 and 512). Canon's
///   export does the same: against the lossless frames its files and ours then differ alike
///   (-0.11, -0.16, -0.11 codes theirs, -0.10, -0.15, -0.12 ours, as FFmpeg decodes them).
/// - Limited range, or no range known: 10-bit codes are the 16-bit ones divided by 64, so half a
///   step (32) is added before the encoder drops the low bits; the limit keeps the highest values
///   from wrapping round to zero.
///
/// Checked with FFmpeg 7.1 and a lossless encode of all 65536 values in each plane.
///
/// `range`: range of the samples as FFmpeg names it ("pc", "tv"), or `None` when unknown.
pub(crate) fn build_ten_bit_reduction_filter(range: Option<&str>) -> String {
    if range == Some("pc") {
        const COLOR_DIFFERENCE: &str = "(round((val-32768)*1023/65535)+512)*64";
        return format!("lutyuv=y=round(val*1023/65535)*64:u={COLOR_DIFFERENCE}:v={COLOR_DIFFERENCE}");
    }

    const ROUNDED_UP: &str = r"min(val+32\,65535)";
    format!("lutyuv=y={ROUNDED_UP}:u={ROUNDED_UP}:v={ROUNDED_UP}")
}

/// The `setparams` filter that writes the known colour tags onto the frames (it changes labels
/// only, never sample values), or `None` when no tag is known.
pub(crate) fn build_color_tag_filter(color_tags: &OutputColorTags) -> Option<String> {
    let mut tag_options: Vec<String> = Vec::new();
    if let Some(tagged_range) = &color_tags.range {
        tag_options.push(format!("range={tagged_range}"));
    }

    if let Some(primaries) = &color_tags.primaries {
        tag_options.push(format!("color_primaries={primaries}"));
    }

    if let Some(transfer) = &color_tags.transfer {
        tag_options.push(format!("color_trc={transfer}"));
    }

    if let Some(matrix) = &color_tags.matrix {
        tag_options.push(format!("colorspace={matrix}"));
    }

    if tag_options.is_empty() { None } else { Some(format!("setparams={}", tag_options.join(":"))) }
}

/// FFmpeg's muxer name for the output file: "mov" for .mov, otherwise "mp4".
pub(crate) fn get_container_format(output_file_path: &str) -> &'static str {
    if dotnet_text::equals_ordinal_ignore_case(dotnet_path::get_extension(output_file_path), ".mov") { "mov" } else { "mp4" }
}

/// Adds `-ss IN` and `-t LENGTH` as input options. An unset or zero start adds no `-ss`; an
/// unset end adds no `-t`.
pub(crate) fn add_trim_arguments(arguments: &mut Vec<String>, trim: &TrimRange) {
    let trim_in = trim.r#in.filter(|start| *start > TimeSpan::ZERO).unwrap_or(TimeSpan::ZERO);
    if trim_in > TimeSpan::ZERO {
        arguments.extend(["-ss".to_string(), ffmpeg_argument_format::seconds(trim_in)]);
    }

    if let Some(trim_out) = trim.out.filter(|trim_out| *trim_out > trim_in) {
        arguments.extend(["-t".to_string(), ffmpeg_argument_format::seconds(trim_out - trim_in)]);
    }
}

/// Maps the first audio stream and copies or re-encodes it, or writes no audio. A source without
/// audio always gets `-an`, whatever the mode.
///
/// - `arguments`: the argument list being built.
/// - `source`: the source clip.
/// - `encoder`: the audio choice.
/// - `audio_input_index`: which `-i` input of the command is the source clip (0 for the first).
/// - `has_trim_end`: whether the output has a requested end before muxing.
/// - `mapped_audio`: optional override for the source streams or a filtered audio output (the C#
///   default is null).
pub(crate) fn add_audio_arguments(
    arguments: &mut Vec<String>,
    source: &MediaInfo,
    encoder: &EncoderOptions,
    audio_input_index: i32,
    has_trim_end: bool,
    mapped_audio: Option<&str>,
) {
    if !source.has_audio || encoder.audio == AudioMode::None {
        arguments.push("-an".to_string());
        return;
    }

    // The default 1 ms movie clock is coarser than an audio sample. Use
    // a picture-aligned clock so the final audio edit can end at the cut.
    if has_trim_end && source.frame_rate.numerator > 0 && source.frame_rate.numerator <= i64::from(i32::MAX) {
        let mut time_scale = source.frame_rate.numerator as i32;
        while time_scale < 10000 {
            time_scale *= 2;
        }
        arguments.extend(["-movie_timescale".to_string(), ffmpeg_argument_format::integer(time_scale)]);
    }

    arguments.extend([
        "-map".to_string(),
        mapped_audio.map_or_else(|| ffmpeg_argument_format::integer(audio_input_index) + ":a:0", str::to_string),
    ]);
    match encoder.audio {
        AudioMode::Copy => arguments.extend(["-c:a", "copy"].map(str::to_string)),
        AudioMode::Aac => arguments.extend([
            "-c:a".to_string(),
            "aac".to_string(),
            "-b:a".to_string(),
            ffmpeg_argument_format::kilobits(encoder.audio_bitrate_kbps),
        ]),
        // Returned above; the C# default case (an undefined mode, ArgumentOutOfRangeException)
        // cannot happen with a Rust enum.
        AudioMode::None => {}
    }
}

/// Adds the video codec with its preset, rate control and container tag.
///
/// - `arguments`: the argument list being built.
/// - `encoder`: codec, quality and speed choices.
/// - `nvenc_buffer_kilobits`: the `-bufsize` of an hevc_nvenc average-bitrate encode, or `None`
///   (the C# default) for twice the bitrate; see [`add_nvenc_rate_control`].
pub(crate) fn add_video_encoder_arguments(
    arguments: &mut Vec<String>,
    encoder: &EncoderOptions,
    nvenc_buffer_kilobits: Option<i32>,
) -> Result<()> {
    add_video_encoder_arguments_for(EncoderPlatform::current(), arguments, encoder, nvenc_buffer_kilobits)
}

/// [`add_video_encoder_arguments`] for a named platform. [`EncoderPlatform::Nvidia`] is the C#.
///
/// On [`EncoderPlatform::VideoToolbox`] the two software choices are as in the C#, and
///
/// - `VideoCodec::H265Nvenc` is hevc_videotoolbox, hardware only (`-allow_sw 0`): profile `main` (8 bit),
///   `main10` (10 bit) or `main42210` (a 4:4:4 export, see [`get_encoder_pixel_format_for`]); `-b:v` for an
///   average bitrate, else VideoToolbox's constant quality, which is 1..100 with 100 best
///   (`video_toolbox::quality_from_constant_qp` of `EncoderOptions::quality`, measured against hevc_nvenc); the "hvc1" tag.
///   `EncoderOptions::speed`, the `-bufsize` and the graphics card have no counterpart and are left out.
/// - `VideoCodec::ProRes422HQ` is prores_videotoolbox with the profile `hq`, and `-allow_sw 1`: only some Apple
///   chips have a ProRes encoder, and Apple's software encoder writes the same format on the others. The
///   vendor code is Apple's own there, so no `-vendor`.
pub(crate) fn add_video_encoder_arguments_for(
    platform: EncoderPlatform,
    arguments: &mut Vec<String>,
    encoder: &EncoderOptions,
    nvenc_buffer_kilobits: Option<i32>,
) -> Result<()> {
    if platform == EncoderPlatform::VideoToolbox {
        match encoder.codec {
            VideoCodec::H265Nvenc => {
                arguments.extend(video_toolbox::encoder_arguments(&video_toolbox_hevc_format(encoder), false));
                if encoder.rate_control == RateControlMode::TargetBitrate {
                    arguments.extend(["-b:v".to_string(), ffmpeg_argument_format::kilobits(encoder.video_bitrate_kbps)]);
                } else {
                    arguments.extend([
                        video_toolbox::QUALITY_OPTION.to_string(),
                        ffmpeg_argument_format::integer(video_toolbox::quality_from_constant_qp(encoder.quality)),
                    ]);
                }
                add_apple_compatible_hevc_tag(arguments);
                return Ok(());
            }

            VideoCodec::ProRes422HQ => {
                let format = video_toolbox::command_format(VideoToolboxCodec::ProRes422Hq, true, false);
                arguments.extend(video_toolbox::encoder_arguments(&format, true));
                return Ok(());
            }

            // The software encoders and the refusal of DPX: as on every system.
            VideoCodec::H264 | VideoCodec::H265 | VideoCodec::DpxSequence => {}
        }
    }

    match encoder.codec {
        VideoCodec::H264 => {
            arguments.extend(["-c:v", "libx264", "-preset", get_software_preset(encoder.speed)].map(str::to_string));
            add_software_rate_control(arguments, encoder);
        }

        VideoCodec::H265 => {
            arguments.extend(["-c:v", "libx265", "-preset", get_software_preset(encoder.speed)].map(str::to_string));
            if encoder.hevc444 {
                arguments.extend(["-profile:v", "main444-10"].map(str::to_string));
            }
            add_software_rate_control(arguments, encoder);

            // x265 prints its own banner and statistics unless told not to.
            arguments.extend(["-x265-params", "log-level=error"].map(str::to_string));
            add_apple_compatible_hevc_tag(arguments);
        }

        VideoCodec::H265Nvenc => {
            arguments.extend(["-c:v", "hevc_nvenc", "-preset", get_nvenc_preset(encoder.speed), "-rc", "vbr"].map(str::to_string));
            if let Some(device_ordinal) = requested_device_ordinal() {
                arguments.extend(["-gpu".to_string(), ffmpeg_argument_format::integer(device_ordinal)]);
            }
            if encoder.hevc444 {
                arguments.extend(["-profile:v", "rext"].map(str::to_string));
            }
            add_nvenc_rate_control(arguments, encoder, nvenc_buffer_kilobits);
            add_apple_compatible_hevc_tag(arguments);
        }

        VideoCodec::ProRes422HQ => {
            // Profile 3 is "422 HQ". The vendor code "apl0" is what
            // Apple's own encoder writes; some editors check for it.
            arguments.extend(["-c:v", "prores_ks", "-profile:v", "3", "-vendor", "apl0"].map(str::to_string));
        }

        VideoCodec::DpxSequence => return Err(unknown_video_codec()),
    }

    Ok(())
}

/// `CudaProgram.RequestedDeviceOrdinal`: the graphics card the operation's processor choice
/// names, for hevc_nvenc's `-gpu`.
// GPU seam: doublefish-gpu: the C# keeps the choice in an `AsyncLocal` that the desktop app sets
// around an operation (`CudaProgram.ProcessorSelection`); without such a scope it is null, which
// is what this answers until the processor choice is ported.
pub(crate) fn requested_device_ordinal() -> Option<i32> {
    None
}

/// Not in the C#: `-g 250` for hevc_videotoolbox, hevc_nvenc's own key-frame distance, for a command that names
/// no distance itself. FFmpeg's default for hevc_videotoolbox is 12, which at the same picture costs twice the
/// bits (measured on an M4 Pro at 4096 x 2048, `-q:v 71`: 10.2 Mbit/s with 12, 5.1 with 250; PSNR 54.9 and
/// 54.6 dB).
pub(crate) fn add_video_toolbox_key_frame_distance(arguments: &mut Vec<String>, encoder: &EncoderOptions) {
    if encoder.codec == VideoCodec::H265Nvenc {
        arguments.extend(["-g", "250"].map(str::to_string));
    }
}

/// Marks H.265 video with the sample entry name "hvc1" instead of FFmpeg's default "hev1". Apple
/// players and some headsets refuse "hev1"; nothing refuses "hvc1".
fn add_apple_compatible_hevc_tag(arguments: &mut Vec<String>) {
    arguments.extend(["-tag:v", "hvc1"].map(str::to_string));
}

/// libx264 and libx265 share preset names; "medium" is the default of both.
fn get_software_preset(speed: EncoderSpeed) -> &'static str {
    match speed {
        EncoderSpeed::Fast => "fast",
        EncoderSpeed::Balanced => "medium",
        EncoderSpeed::Slow => "slow",
    }
}

/// NVENC presets run from p1 (fastest) to p7 (best quality); p4 is its default.
fn get_nvenc_preset(speed: EncoderSpeed) -> &'static str {
    match speed {
        EncoderSpeed::Fast => "p2",
        EncoderSpeed::Balanced => "p4",
        EncoderSpeed::Slow => "p7",
    }
}

/// libx264 / libx265: `-crf Q` for constant quality, `-b:v Nk` for an average bitrate.
fn add_software_rate_control(arguments: &mut Vec<String>, encoder: &EncoderOptions) {
    if encoder.rate_control == RateControlMode::TargetBitrate {
        arguments.extend(["-b:v".to_string(), ffmpeg_argument_format::kilobits(encoder.video_bitrate_kbps)]);
    } else {
        arguments.extend(["-crf".to_string(), ffmpeg_argument_format::integer(encoder.quality)]);
    }
}

/// The HEVC levels (H.265, tables A.8 and A.9): the name as `-level` takes it, the largest picture in luma
/// samples, the most luma samples per second, and the largest bit rate in kbit/s (of the high tier from
/// level 4, where there is one; of the main tier below).
const HEVC_LEVELS: [(&str, i64, i64, i32); 13] = [
    ("1", 36_864, 552_960, 128),
    ("2", 122_880, 3_686_400, 1_500),
    ("2.1", 245_760, 7_372_800, 3_000),
    ("3", 552_960, 16_588_800, 6_000),
    ("3.1", 983_040, 33_177_600, 10_000),
    ("4", 2_228_224, 66_846_720, 30_000),
    ("4.1", 2_228_224, 133_693_440, 50_000),
    ("5", 8_912_896, 267_386_880, 100_000),
    ("5.1", 8_912_896, 534_773_760, 160_000),
    ("5.2", 8_912_896, 1_069_547_520, 240_000),
    ("6", 35_651_584, 1_069_547_520, 240_000),
    ("6.1", 35_651_584, 2_139_095_040, 480_000),
    ("6.2", 35_651_584, 4_278_190_080, 800_000),
];

/// Not in the C#: the lowest HEVC level that holds pictures of this size at this rate, or `None` when none
/// does (or the size or the rate is not known). It is the level hevc_nvenc chooses on its own (seen for
/// 1024 x 512, 2048 x 1024, 4096 x 2048, 5760 x 2880 and 8192 x 4096 at 59.94 frames per second).
pub(crate) fn get_hevc_level(width: i32, height: i32, frame_rate: crate::api::Rational) -> Option<&'static str> {
    if width <= 0 || height <= 0 || frame_rate.numerator <= 0 || frame_rate.denominator <= 0 {
        return None;
    }

    let (width, height) = (i128::from(width), i128::from(height));
    let picture = width * height;
    HEVC_LEVELS
        .iter()
        .find(|&&(_, largest_picture, most_per_second, _)| {
            let (largest_picture, most_per_second) = (i128::from(largest_picture), i128::from(most_per_second));
            picture <= largest_picture
                // Neither side may be longer than the square root of eight times the largest picture.
                && width * width <= 8 * largest_picture
                && height * height <= 8 * largest_picture
                && picture * i128::from(frame_rate.numerator) <= most_per_second * i128::from(frame_rate.denominator)
        })
        .map(|&(name, ..)| name)
}

/// Not in the C#: `-maxrate` for a constant-quality hevc_nvenc export, the largest bit rate of the picture's
/// HEVC level (`stated_level` when the command names one, else [`get_hevc_level`]).
///
/// Without it the quality does not decide alone, whatever `-b:v 0` suggests: the encoder holds the rate near
/// the main tier's limit of the level. Measured 2026-11-30 (RTX 5080, FFmpeg 7.1.1, 30 frames of a Cinema RAW
/// export, 8192 x 4096 at 59.94, 10 bit): `-cq` 10 to 28 all gave the same 150 Mbit/s file (PSNR 39.6 dB), also
/// with `-tier high -level 6.1`; constant QP 18 on the same frames is 952 Mbit/s. A larger `-b:v` changes
/// nothing. With `-maxrate 480000k` (level 6.1) `-cq` 30, 26 and 22 gave 167, 330 and 592 Mbit/s (40.0, 41.2,
/// 42.8 dB); the level and the size of the file's level are unchanged, and the encoder marks the high tier
/// once the rate needs it. At 4096 x 2048 `-cq` 10 went from 30 to 114 Mbit/s and `-cq` 18 from 7.9 to 8.8.
/// Where the picture wants more than its level allows (8192 x 4096 at 59.94 below about `-cq` 22) the level
/// still decides; a peak above the level's is refused by the encoder ("Invalid Level").
pub(crate) fn add_nvenc_constant_quality_peak(
    arguments: &mut Vec<String>,
    encoder: &EncoderOptions,
    width: i32,
    height: i32,
    frame_rate: crate::api::Rational,
    stated_level: Option<&str>,
) {
    if encoder.codec != VideoCodec::H265Nvenc || encoder.rate_control == RateControlMode::TargetBitrate {
        return;
    }

    // "6.0" is the level "6" of the table.
    let level = stated_level.map(|level| level.strip_suffix(".0").unwrap_or(level)).or_else(|| get_hevc_level(width, height, frame_rate));
    if let Some(&(_, _, _, peak_kilobits)) = level.and_then(|level| HEVC_LEVELS.iter().find(|&&(name, ..)| name == level)) {
        arguments.extend(["-maxrate".to_string(), ffmpeg_argument_format::kilobits(peak_kilobits)]);
    }
}

/// hevc_nvenc in VBR mode: `-cq Q -b:v 0` for constant quality, `-b:v Nk` for an average bitrate. NVENC
/// reads `-cq 0` as "automatic", so the best quality that can be asked for is 1. (The C# says of `-b:v 0`
/// that it removes the bitrate limit so that only CQ decides; it does not, see
/// [`add_nvenc_constant_quality_peak`], which the two command builders call.)
///
/// An average bitrate comes with `-bufsize`. Without it FFmpeg asks for a buffer of twice the
/// bitrate, and at high bitrates that is more than any HEVC level allows: the encoder refuses to
/// start ("Invalid Level"; measured for 8192 x 4096 4:4:4 at 59.94 frames per second: it still
/// starts at 1100 Mbit/s and fails from 1150). The buffer stated here is the same twice the
/// bitrate, held at [`LARGEST_NVENC_BUFFER_KILOBITS`], unless the caller names one. The buffer is
/// also what the encoder may spend on top of the average at the start: a 3 second export with a
/// buffer of one second came out 20 % above its bitrate.
fn add_nvenc_rate_control(arguments: &mut Vec<String>, encoder: &EncoderOptions, buffer_kilobits_or_default: Option<i32>) {
    if encoder.rate_control == RateControlMode::TargetBitrate {
        let buffer_kilobits = buffer_kilobits_or_default.unwrap_or_else(|| {
            (2_i64 * i64::from(encoder.video_bitrate_kbps)).min(i64::from(LARGEST_NVENC_BUFFER_KILOBITS)) as i32
        });
        arguments.extend([
            "-b:v".to_string(),
            ffmpeg_argument_format::kilobits(encoder.video_bitrate_kbps),
            "-bufsize".to_string(),
            ffmpeg_argument_format::kilobits(buffer_kilobits),
        ]);
    } else {
        let constant_quality = encoder.quality.max(1);
        arguments.extend(["-cq".to_string(), ffmpeg_argument_format::integer(constant_quality), "-b:v".to_string(), "0".to_string()]);
    }
}
