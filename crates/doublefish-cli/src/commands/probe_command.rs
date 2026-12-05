//! Port of src/DoubleFish.Cli/Commands/ProbeCommand.cs.
//!
//! `doublefish probe <in>`: prints what the engine reads from a clip.

use doublefish_core::api::{ConversionSettings, MediaInfo, SettingsProblem};
use doublefish_core::calibration::clip_calibration;
use doublefish_core::ffmpeg::{media_probe, preview_renderer};
use doublefish_core::lenses::lens_presets;
use doublefish_core::support::dotnet_text;
use doublefish_core::CancellationToken;

use crate::command_line::value_parsers::get_full_path;
use crate::command_line::ParsedArguments;
use crate::commands::{describe, global_options};
use crate::console::out_write_line;
use crate::exit_codes;
use crate::Result;

/// Runs the command.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument], cancellation_token: &CancellationToken) -> Result<i32> {
    let arguments = ParsedArguments::parse(command_arguments, &[global_options::FFMPEG_DIRECTORY], &[], &[])?;
    let input_path = get_full_path(&arguments.require_positionals(&["input clip"])?[0])?;
    global_options::apply(&arguments)?;

    let info = media_probe::probe(&input_path, cancellation_token)?;

    out_write_line(&format!("file:        {}", info.path));
    out_write_line(&format!("frame:       {} x {} (stored size; rotation flags are ignored)", info.width, info.height));
    out_write_line(&format!("frame rate:  {} ({} fps)", info.frame_rate, describe::number(info.frame_rate_fps(), 3)));
    out_write_line(&format!(
        "duration:    {} (about {} frames)",
        describe::time(info.duration),
        info.estimated_frame_count()
    ));
    if preview_renderer::is_cinema_raw(&info) {
        let bit_depth = if info.bit_depth > 0 { format!(", {} bit", info.bit_depth) } else { String::new() };
        out_write_line(&format!("video:       Cinema RAW Light{bit_depth}"));
    } else if dotnet_text::is_null_or_white_space(Some(&info.pixel_format)) {
        out_write_line(&format!("video:       {} (FFmpeg has no decoder for it)", info.video_codec));
    } else {
        out_write_line(&format!("video:       {}, {}, {} bit", info.video_codec, info.pixel_format, info.bit_depth));
    }

    let transfer =
        if info.has_recorded_canon_log3 { "C-Log 3 (camera metadata)" } else { describe::tag(info.color_transfer.as_deref()) };
    out_write_line(&format!(
        "colour:      primaries {}, transfer {transfer}, matrix {}, range {}",
        describe::tag(info.color_primaries.as_deref()),
        describe::tag(info.color_matrix.as_deref()),
        describe::tag(info.color_range.as_deref())
    ));
    out_write_line(&format!(
        "audio:       {}",
        if info.has_audio { info.audio_codec.as_deref().unwrap_or("present") } else { "none" }
    ));
    out_write_line(&format!("timecode:    {}", describe::start_timecode(&info)));

    // The lens calibration is read from the file's header, so it is shown even for clips whose
    // video FFmpeg cannot decode (camera RAW).
    let calibration = clip_calibration::read(&input_path, &info, cancellation_token)?;
    out_write_line(&format!("calibration: {}", describe::calibration_source(&calibration)));
    if let Some(focal_length) = calibration.focal_length_millimetres {
        out_write_line(&format!("focal length: {} mm", describe::number(focal_length, 2)));
    }

    if let Some(model) = &calibration.model {
        for line in describe::lens_model(model, Some(&info)) {
            out_write_line(&line);
        }
    }

    for note in &calibration.notes {
        out_write_line(&format!("  note: {note}"));
    }

    for problem in problems_that_prevent_conversion(&info) {
        out_write_line(&format!("cannot convert: {}", problem.message));
    }

    Ok(exit_codes::SUCCESS)
}

/// What stands in the way of converting this clip at all, whatever the settings (for example
/// video that FFmpeg cannot decode).
fn problems_that_prevent_conversion(info: &MediaInfo) -> Vec<SettingsProblem> {
    let any_settings = ConversionSettings::create_default(info, &lens_presets::all()[0]);
    any_settings
        .validate(Some(info))
        .into_iter()
        .filter(|problem| problem.field == ConversionSettings::SOURCE_VIDEO_PROBLEM_FIELD)
        .collect()
}
