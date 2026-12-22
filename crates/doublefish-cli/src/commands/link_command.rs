//! Write a recording's resolved projection and stabilization for DaVinci Resolve.

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use doublefish_core::api::{ProjectionMode, VideoOutputLayout};
use doublefish_core::ffmpeg::{media_probe, move_file, recording_frame_count};
use doublefish_core::link::{link_file_path, ClipLink};
use doublefish_core::{CancellationToken, TimeSpan};

use super::convert_command::{apply_layout_defaults, read_layout, read_theater_crop, LAYOUT, OVERWRITE, THEATER_CROP_OPTION};
use super::{conversion_options, global_options};
use crate::command_line::{value_parsers::get_full_path, ParsedArguments};
use crate::{console, exit_codes, CliError, Result};

const OUT: &str = "--out";

/// Run `doublefish link <in> [conversion options] [--out <file>] [--overwrite]`.
pub fn run<Argument: AsRef<str>>(command_arguments: &[Argument], cancellation: &CancellationToken) -> Result<i32> {
    let mut values = conversion_options::VALUE_OPTION_NAMES.to_vec();
    values.extend([LAYOUT, THEATER_CROP_OPTION, OUT]);
    let mut flags = conversion_options::FLAG_NAMES.to_vec();
    flags.push(OVERWRITE);
    let arguments = ParsedArguments::parse(command_arguments, &values, &flags, &conversion_options::OPTIONAL_VALUE_OPTIONS)?;
    let paths = arguments.require_positionals(&["input clip"])?;
    let input = get_full_path(&paths[0])?;
    let output = match arguments.get_value(OUT) {
        Some(path) if path.trim().is_empty() => return Err(CliError::usage("Option --out needs a file name.")),
        Some(path) => get_full_path(path)?,
        None => link_file_path(Path::new(&input)).to_string_lossy().into_owned(),
    };
    let overwrite = arguments.has_flag(OVERWRITE);
    let mut layout = read_layout(&arguments)?;
    let crop = read_theater_crop(&arguments, layout)?;
    check_destination(&input, &output, overwrite)?;
    global_options::apply(&arguments)?;

    let media = media_probe::probe(&input, cancellation)?;
    if media.is_still_image {
        return Err(CliError::Failed("A Resolve link needs a video clip.".into()));
    }
    let mut settings = conversion_options::build_settings(&arguments, &media, TimeSpan::ZERO, cancellation)?;
    if settings.lens_model.is_none() {
        return Err(CliError::Failed("A Resolve link needs the lens's factory calibration.".into()));
    }
    apply_layout_defaults(&arguments, &media, &mut layout, &mut settings, false);
    settings.projection = ProjectionMode::Precise;
    if settings.is_single_fisheye && matches!(layout, VideoOutputLayout::Stereo180 | VideoOutputLayout::Stereo360 | VideoOutputLayout::StereoTheater) {
        return Err(CliError::Failed("A single-fisheye source requires a 2D layout.".into()));
    }
    let problems = settings.validate(Some(&media));
    if problems.iter().any(|problem| problem.is_error()) {
        return Err(CliError::InvalidSettings(problems));
    }
    for problem in problems {
        console::error_write_line(&format!("warning: {}: {}", problem.field, problem.message));
    }
    let count = settings.stabilization.as_ref().map(|path| i64::from(path.frame_count()))
        .or_else(|| recording_frame_count(&media));
    let link = ClipLink::capture(&media, count, &settings, layout, crop, concat!("DoubleFish ", env!("CARGO_PKG_VERSION")))
        .map_err(CliError::Failed)?;
    publish(&input, &output, overwrite, link.to_json().as_bytes(), cancellation)?;

    let stabilization = if settings.stabilization.is_some() { "stabilized" } else { "no stabilization" };
    let frames = count.map_or_else(|| "frame count unknown".to_owned(), |count| format!("{count} frames"));
    console::out_write_line(&format!(
        "{output}: {layout:?}, Precise, {} pixels per eye, {frames}, {stabilization}", link.output().eye_size
    ));
    Ok(exit_codes::SUCCESS)
}

fn check_destination(input: &str, output: &str, overwrite: bool) -> Result<()> {
    if Path::new(output).try_exists()? {
        if !overwrite {
            return Err(CliError::Failed(format!("The file already exists: {output}. Add {OVERWRITE} to replace it.")));
        }
        if same_file::is_same_file(input, output)? {
            return Err(CliError::Failed("The Resolve link cannot replace the input recording.".into()));
        }
    }
    Ok(())
}

/// Stage in the destination directory. The final move also enforces no-overwrite if a competing
/// writer finishes while the clip is being analyzed.
fn publish(input: &str, output: &str, overwrite: bool, bytes: &[u8], cancellation: &CancellationToken) -> Result<()> {
    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_nanos();
    let temporary = Path::new(output).with_file_name(format!(".doublefish-link-{}-{stamp}.tmp", std::process::id()));
    let temporary = temporary.to_str().ok_or_else(|| CliError::Failed("Invalid link destination.".into()))?;
    let mut file = File::create_new(temporary).map_err(|error| CliError::io_failure(&error, output))?;
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        if cancellation.is_cancellation_requested() {
            return Err(CliError::Cancelled);
        }
        check_destination(input, output, overwrite)?;
        move_file(temporary, output, overwrite)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(temporary);
    }
    result
}
