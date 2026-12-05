//! Port of src/DoubleFish.Cli/Commands/PreviewCommand.cs.
//!
//! `doublefish preview <in> <out.png> --time t [options]`: writes one converted frame as a PNG,
//! made by the same code as a conversion with the same options (the same filter graph in fast
//! projection, the same remap engine in precise projection). With `--source` it writes the
//! unprojected frame. Calibrated R5 C dual-fisheye MP4s can also apply the explicitly selected
//! preview colour in this view.

use doublefish_core::calibration::clip_calibration;
use doublefish_core::ffmpeg::{media_probe, preview_renderer};
use doublefish_core::support::dotnet_path;
use doublefish_core::{CancellationToken, TimeSpan};

use crate::command_line::value_parsers::{self, ends_with_ordinal_ignore_case, get_full_path};
use crate::command_line::ParsedArguments;
use crate::commands::{conversion_options, describe, global_options, raw_options};
use crate::console;
use crate::exit_codes;
use crate::{CliError, Result};

const TIME: &str = "--time";
const WIDTH: &str = "--width";
const SOURCE_FRAME: &str = "--source";
const OVERWRITE: &str = "--overwrite";

/// Preview width when `--width` is not given: wide enough to judge, quick to render.
const DEFAULT_WIDTH_PIXELS: i32 = 1920;

/// Runs the command.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument], cancellation_token: &CancellationToken) -> Result<i32> {
    let value_option_names: Vec<&str> = conversion_options::VALUE_OPTION_NAMES.iter().chain(&[TIME, WIDTH]).copied().collect();
    let flag_names: Vec<&str> = conversion_options::FLAG_NAMES.iter().chain(&[SOURCE_FRAME, OVERWRITE]).copied().collect();

    let arguments = ParsedArguments::parse(
        command_arguments,
        &value_option_names,
        &flag_names,
        &conversion_options::OPTIONAL_VALUE_OPTIONS,
    )?;
    let paths = arguments.require_positionals(&["input clip", "output image (.png)"])?;
    let input_path = get_full_path(&paths[0])?;
    let output_path = get_full_path(&paths[1])?;
    global_options::apply(&arguments)?;

    if !ends_with_ordinal_ignore_case(&output_path, ".png") {
        return Err(CliError::usage("The preview image must end in .png."));
    }

    if dotnet_path::file_exists(&output_path) && !arguments.has_flag(OVERWRITE) {
        return Err(CliError::Failed(format!("The file already exists: {output_path}. Add {OVERWRITE} to replace it.")));
    }

    let time = match arguments.get_value(TIME) {
        Some(time_text) => value_parsers::parse_time(TIME, time_text)?,
        None => TimeSpan::ZERO,
    };
    let width_pixels = match arguments.get_value(WIDTH) {
        Some(width_text) => value_parsers::parse_integer(WIDTH, width_text)?,
        None => DEFAULT_WIDTH_PIXELS,
    };
    if width_pixels < 2 {
        return Err(CliError::usage(format!("{WIDTH} must be at least 2.")));
    }

    let png: Vec<u8>;
    let source_frame = arguments.has_flag(SOURCE_FRAME);
    if source_frame && !raw_options::has_options(&arguments) {
        if dotnet_path::get_extension(&input_path).eq_ignore_ascii_case(".mp4") {
            let source = media_probe::probe(&input_path, cancellation_token)?;
            let color_text = arguments.get_value(conversion_options::COLOR);
            let has_source_color = color_text.is_some_and(|text| !text.eq_ignore_ascii_case("none"));
            let may_use_avc_preview =
                source.video_codec == "h264" && matches!(source.width, 3840 | 4096) && source.height == 2160;
            let lens = if may_use_avc_preview || (has_source_color && matches!(source.video_codec.as_str(), "hevc" | "h264")) {
                clip_calibration::read(&input_path, &source, cancellation_token)?.model
            } else {
                None
            };
            let color = match color_text {
                Some(color_text) if has_source_color && source.is_r5c_dual_fisheye_mp4(lens.as_ref()) => {
                    Some(value_parsers::parse_color(conversion_options::COLOR, color_text)?)
                }
                _ => None,
            };
            png = preview_renderer::render_source_frame_with_lens(
                &source,
                time,
                width_pixels,
                lens.as_ref(),
                cancellation_token,
                color.as_ref(),
                false,
            )?;
        } else {
            png = preview_renderer::render_source_frame_of_path(&input_path, time, width_pixels, cancellation_token)?;
        }
    } else {
        let source = media_probe::probe(&input_path, cancellation_token)?;
        if source_frame {
            let settings = conversion_options::build_raw_source_settings(&arguments, &source, time, cancellation_token)?;
            png = preview_renderer::render_source_frame(&source, &settings, time, width_pixels, cancellation_token)?;
        } else {
            let settings = conversion_options::build_settings(&arguments, &source, time, cancellation_token)?;
            png = preview_renderer::render_frame(&source, &settings, time, width_pixels, cancellation_token)?;
        }
    }

    // `File.WriteAllBytesAsync(outputPath, png, cancellationToken)`.
    if cancellation_token.is_cancellation_requested() {
        return Err(CliError::Cancelled);
    }

    std::fs::write(&output_path, &png).map_err(|error| CliError::io_failure(&error, &output_path))?;
    console::out_write_line(&format!("{output_path}: frame at {}, {} bytes", describe::time(time), png.len()));
    Ok(exit_codes::SUCCESS)
}
