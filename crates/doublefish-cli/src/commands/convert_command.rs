//! Port of src/DoubleFish.Cli/Commands/ConvertCommand.cs.
//!
//! `doublefish convert <in> <out> [options]`: converts a dual fisheye clip into a side-by-side
//! VR180 file.

use doublefish_core::api::{
    AudioMode, ConversionSettings, EncoderOptions, ExportProgress, ExportRequest, MediaInfo, ProjectionMode,
    RateControlMode, TheaterCrop, TheaterDisplayMode, TrimRange, VideoCodec, VideoOutputLayout,
};
use doublefish_core::ffmpeg::{exporter, media_probe};
use doublefish_core::support::dotnet_path;
use doublefish_core::CancellationToken;

use crate::command_line::value_parsers::{self, get_full_path};
use crate::command_line::{CanBeItsValue, ParsedArguments};
use crate::commands::console_progress_line::ConsoleProgressLine;
use crate::commands::{conversion_options, describe, global_options};
use crate::console;
use crate::core_access;
use crate::exit_codes;
use crate::{CliError, Result};

const CODEC: &str = "--codec";
pub(super) const LAYOUT: &str = "--layout";
pub(super) const THEATER_CROP_OPTION: &str = "--theater-crop";
const THEATER_MODE_OPTION: &str = "--theater-mode";
const NEURAL_UPSCALE: &str = "--neural-upscale";
const HEVC_444: &str = "--hevc-444";
const QUALITY: &str = "--quality";
const BITRATE: &str = "--bitrate";
const SPEED: &str = "--speed";
const BIT_DEPTH: &str = "--bit-depth";
const AUDIO: &str = "--audio";
const TRIM_IN: &str = "--in";
const TRIM_OUT: &str = "--out";
const NO_METADATA: &str = "--no-metadata";
pub(super) const OVERWRITE: &str = "--overwrite";

const OWN_VALUE_OPTION_NAMES: [&str; 11] =
    [CODEC, LAYOUT, THEATER_CROP_OPTION, THEATER_MODE_OPTION, QUALITY, BITRATE, SPEED, BIT_DEPTH, AUDIO, TRIM_IN, TRIM_OUT];

const OWN_FLAG_NAMES: [&str; 3] = [HEVC_444, NO_METADATA, OVERWRITE];

/// The test of `--neural-upscale [file]`: the next argument is its value when it is no option and
/// names a shader file.
fn can_be_a_neural_shader(argument: &str) -> bool {
    !argument.starts_with("--") && is_neural_shader_file_name(argument)
}

/// `ExportRequest.IsNeuralShaderFileName(path)`: `Path.GetExtension(path).ToLowerInvariant() is
/// ".glsl" or ".hook"`. The engine's function is `pub(crate)`; the rule is one line, so it is
/// repeated here instead of going through `core_access`.
fn is_neural_shader_file_name(path: &str) -> bool {
    matches!(dotnet_path::get_extension(path).to_lowercase().as_str(), ".glsl" | ".hook")
}

/// Runs the command.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument], cancellation_token: &CancellationToken) -> Result<i32> {
    let (request, source) = build_request(command_arguments, cancellation_token)?;
    let layout = request.layout;
    let encoded_dimensions = core_access::get_encoded_dimensions(&request, &source)?;
    for line in describe::settings(&request.settings, layout, request.theater_crop, Some(encoded_dimensions)) {
        console::error_write_line(&line);
    }

    for problem in request.validate(Some(&source)).iter().filter(|problem| !problem.is_error()) {
        console::error_write_line(&format!("warning: {}: {}", problem.field, problem.message));
    }

    let progress_line = ConsoleProgressLine::on_standard_error();
    let mut report = |progress: &ExportProgress| progress_line.report(progress);
    let result = exporter::run(&request, Some(&mut report), cancellation_token);
    progress_line.end_line();
    let result = result?;
    if std::env::var("DOUBLEFISH_EXPORT_DIAGNOSTICS").as_deref() == Ok("1") {
        for note in &result.encoder_notes {
            console::error_write_line(note);
        }
    }

    let megabytes = describe::number(result.file_size_bytes as f64 / 1_000_000.0, 1);
    let seconds = describe::number(result.elapsed.total_seconds(), 1);
    let metadata = if layout.is_theater() {
        "rectilinear"
    } else if result.vr180_metadata_written {
        "with spherical metadata"
    } else {
        "without spherical metadata"
    };
    console::out_write_line(&format!(
        "{}: {} frames, {megabytes} MB, {metadata}, {seconds} s",
        result.output_path, result.frames_written
    ));
    Ok(exit_codes::SUCCESS)
}

/// Resolves clip calibration, layout, trim, and encoder defaults for both CLI and MCP exports.
pub(crate) fn build_request<Argument: AsRef<str>>(
    command_arguments: &[Argument],
    cancellation_token: &CancellationToken,
) -> Result<(ExportRequest, MediaInfo)> {
    let value_option_names: Vec<&str> =
        conversion_options::VALUE_OPTION_NAMES.iter().chain(&OWN_VALUE_OPTION_NAMES).copied().collect();
    let flag_names: Vec<&str> = conversion_options::FLAG_NAMES.iter().chain(&OWN_FLAG_NAMES).copied().collect();
    let mut optional_value_options: Vec<(&str, CanBeItsValue)> = conversion_options::OPTIONAL_VALUE_OPTIONS.to_vec();
    optional_value_options.push((NEURAL_UPSCALE, can_be_a_neural_shader));

    let arguments = ParsedArguments::parse(command_arguments, &value_option_names, &flag_names, &optional_value_options)?;
    let paths = arguments.require_positionals(&["input clip", "output file or DPX directory"])?;
    let mut layout = read_layout(&arguments)?;
    let theater_crop = read_theater_crop(&arguments, layout)?;
    let theater_mode = read_theater_mode(&arguments, layout)?;
    let neural_upscale_shader = arguments.get_value(NEURAL_UPSCALE);
    let use_neural_upscale = neural_upscale_shader.is_some();
    let input_path = get_full_path(&paths[0])?;
    let output_path = get_full_path(&paths[1])?;
    global_options::apply(&arguments)?;

    let source = media_probe::probe(&input_path, cancellation_token)?;

    let trim = read_trim(&arguments)?;
    let mut settings = conversion_options::build_settings(
        &arguments,
        &source,
        trim.r#in.unwrap_or(doublefish_core::TimeSpan::ZERO),
        cancellation_token,
    )?;
    settings.trim = trim;
    apply_layout_defaults(&arguments, &source, &mut layout, &mut settings, use_neural_upscale);

    let encoder = read_encoder_options(&arguments, &source)?;
    if (use_neural_upscale || encoder.codec == VideoCodec::DpxSequence)
        && arguments.get_value(conversion_options::PROJECTION).is_none()
    {
        settings.projection = ProjectionMode::Precise;
    }

    let mut request = ExportRequest::new(input_path, output_path, settings, encoder);
    request.overwrite_existing_output = arguments.has_flag(OVERWRITE);
    request.layout = layout;
    request.theater_crop = theater_crop;
    request.theater_mode = theater_mode;
    request.use_neural_upscale = use_neural_upscale;
    request.neural_upscale_shader_path = neural_upscale_shader.filter(|shader| !shader.is_empty()).map(str::to_string);

    Ok((request, source))
}

/// Use the same layout, projection and natural eye size for an export and a Resolve link.
pub(super) fn apply_layout_defaults(
    arguments: &ParsedArguments,
    source: &MediaInfo,
    layout: &mut VideoOutputLayout,
    settings: &mut ConversionSettings,
    use_neural_upscale: bool,
) {
    if settings.is_single_fisheye && arguments.get_value(LAYOUT).is_none() {
        *layout = VideoOutputLayout::Mono180;
    }

    if layout.is_theater() && arguments.get_value(conversion_options::PROJECTION).is_none() {
        settings.projection = ProjectionMode::Precise;
    }
    if arguments.get_value(conversion_options::EYE_SIZE).is_none() {
        settings.output_eye_size_pixels = if layout.is_theater() {
            1920
        } else if use_neural_upscale {
            4096
        } else {
            ExportRequest::recommend_output_eye_size_pixels(source, settings)
        };
    }
}

pub(super) fn read_layout(arguments: &ParsedArguments) -> Result<VideoOutputLayout> {
    match arguments.get_value(LAYOUT).map(str::to_lowercase).as_deref() {
        None | Some("3d180") => Ok(VideoOutputLayout::Stereo180),
        Some("3d360") => Ok(VideoOutputLayout::Stereo360),
        Some("2d180") => Ok(VideoOutputLayout::Mono180),
        Some("2d360") => Ok(VideoOutputLayout::Mono360),
        Some("3d-theater") => Ok(VideoOutputLayout::StereoTheater),
        Some("2d-theater") => Ok(VideoOutputLayout::MonoTheater),
        Some(_) => {
            Err(CliError::usage(format!("{LAYOUT} must be 3d180, 3d360, 2d180, 2d360, 3d-theater, or 2d-theater.")))
        }
    }
}

pub(super) fn read_theater_crop(arguments: &ParsedArguments, layout: VideoOutputLayout) -> Result<TheaterCrop> {
    let crop = arguments.get_value(THEATER_CROP_OPTION);
    if crop.is_some() && !layout.is_theater() {
        return Err(CliError::usage(format!("{THEATER_CROP_OPTION} requires a Theater layout.")));
    }

    match crop.map(str::to_lowercase).as_deref() {
        None | Some("16:9") => Ok(TheaterCrop::Wide),
        Some("8:9") => Ok(TheaterCrop::Tall),
        Some("1:1") => Ok(TheaterCrop::Square),
        Some("4:3") => Ok(TheaterCrop::Standard),
        Some("9:16") => Ok(TheaterCrop::Portrait),
        Some("3:4") => Ok(TheaterCrop::PortraitClassic),
        Some("uncropped") => Ok(TheaterCrop::Uncropped),
        Some(_) => Err(CliError::usage(format!(
            "{THEATER_CROP_OPTION} must be 16:9, 8:9, 1:1, 4:3, 9:16, 3:4, or uncropped."
        ))),
    }
}

fn read_theater_mode(arguments: &ParsedArguments, layout: VideoOutputLayout) -> Result<TheaterDisplayMode> {
    let mode = arguments.get_value(THEATER_MODE_OPTION);
    if mode.is_some() && layout != VideoOutputLayout::StereoTheater {
        return Err(CliError::usage(format!("{THEATER_MODE_OPTION} requires the 3d-theater layout.")));
    }

    match mode {
        None | Some("1") => Ok(TheaterDisplayMode::Mode1),
        Some("2") => Ok(TheaterDisplayMode::Mode2),
        Some(_) => Err(CliError::usage(format!("{THEATER_MODE_OPTION} must be 1 or 2."))),
    }
}

fn read_trim(arguments: &ParsedArguments) -> Result<TrimRange> {
    let trim_in = arguments.get_value(TRIM_IN).map(|text| value_parsers::parse_time(TRIM_IN, text)).transpose()?;
    let trim_out = arguments.get_value(TRIM_OUT).map(|text| value_parsers::parse_time(TRIM_OUT, text)).transpose()?;
    Ok(TrimRange::new(trim_in, trim_out))
}

/// Starts from the engine's defaults for this clip (bit depth follows the source, AAC audio is
/// copied, other audio is re-encoded) and applies the options the user gave.
fn read_encoder_options(arguments: &ParsedArguments, source: &MediaInfo) -> Result<EncoderOptions> {
    let mut encoder = EncoderOptions::create_default(source);

    if let Some(codec_text) = arguments.get_value(CODEC) {
        encoder.codec = value_parsers::parse_codec(CODEC, codec_text)?;
        if encoder.codec == VideoCodec::DpxSequence {
            encoder.bit_depth = 16;
            encoder.audio = AudioMode::Copy;
            encoder.inject_vr180_metadata = false;
        }
    }

    let quality_text = arguments.get_value(QUALITY);
    let bitrate_text = arguments.get_value(BITRATE);
    if quality_text.is_some() && bitrate_text.is_some() {
        return Err(CliError::usage(format!("{QUALITY} and {BITRATE} cannot be used together.")));
    }

    if let Some(quality_text) = quality_text {
        encoder.rate_control = RateControlMode::ConstantQuality;
        encoder.quality = value_parsers::parse_integer(QUALITY, quality_text)?;
    }

    if let Some(bitrate_text) = bitrate_text {
        encoder.rate_control = RateControlMode::TargetBitrate;
        encoder.video_bitrate_kbps = value_parsers::parse_integer(BITRATE, bitrate_text)?;
    }

    if let Some(speed_text) = arguments.get_value(SPEED) {
        encoder.speed = value_parsers::parse_speed(SPEED, speed_text)?;
    }

    if arguments.has_flag(HEVC_444) {
        encoder.hevc444 = true;
        encoder.bit_depth = 10;
    }

    if let Some(bit_depth_text) = arguments.get_value(BIT_DEPTH) {
        encoder.bit_depth = value_parsers::parse_integer(BIT_DEPTH, bit_depth_text)?;
    } else if encoder.codec == VideoCodec::H264 {
        // 10 bit H.264 plays almost nowhere, so it is never chosen silently just because the
        // source is 10 bit.
        encoder.bit_depth = 8;
    }

    if let Some(audio_text) = arguments.get_value(AUDIO) {
        encoder.audio = value_parsers::parse_audio(AUDIO, audio_text)?;
    }

    if arguments.has_flag(NO_METADATA) {
        encoder.inject_vr180_metadata = false;
    }

    Ok(encoder)
}
