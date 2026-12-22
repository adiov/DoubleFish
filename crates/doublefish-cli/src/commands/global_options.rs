//! Port of src/DoubleFish.Cli/Commands/GlobalOptions.cs: options every command that runs FFmpeg accepts.

use doublefish_core::color::raw_color_tables::{self, RawColorTableSource};
use doublefish_core::ffmpeg::ffmpeg_installation;
use doublefish_core::support::{dotnet_path, dotnet_text};

use crate::command_line::value_parsers::get_full_path;
use crate::command_line::ParsedArguments;
use crate::console;
use crate::{CliError, Result};

/// Folder that holds both ffmpeg and ffprobe, for when they are not on PATH.
pub const FFMPEG_DIRECTORY: &str = "--ffmpeg-dir";

/// Full-quality RAW colour for convert and preview: automatically detected external tables, the
/// bundled DoubleFish model, or a folder containing external tables.
pub const RAW_TABLES: &str = "--raw-tables";

/// Passes `--ffmpeg-dir` and `--raw-tables` on to the engine. Without `--ffmpeg-dir` the engine's
/// own search applies (DOUBLEFISH_FFMPEG_DIR, program folder, managed tools, PATH). Without `--raw-tables`
/// the engine uses the installed EOS VR Utility's tables when they verify, then the DoubleFish
/// model, then its formulas.
pub fn apply(arguments: &ParsedArguments) -> Result<()> {
    if let Some(directory) = arguments.get_value(FFMPEG_DIRECTORY) {
        ffmpeg_installation::set_explicit_directory(Some(&get_full_path(directory)?));
    }

    if let Some(tables) = arguments.get_value(RAW_TABLES) {
        apply_raw_tables(tables)?;
    }

    Ok(())
}

fn apply_raw_tables(value: &str) -> Result<()> {
    if dotnet_text::is_null_or_white_space(Some(value)) {
        return Err(CliError::usage(format!(
            "Option {RAW_TABLES} needs auto, doublefish, or a folder containing external tables."
        )));
    }

    if value.eq_ignore_ascii_case("formulas") {
        raw_color_tables::set_source(RawColorTableSource::Formulas);
        return Ok(());
    }

    const MODEL_WITH_FILE: &str = "model=";
    let has_model_file =
        value.len() >= MODEL_WITH_FILE.len() && value.as_bytes()[..MODEL_WITH_FILE.len()].eq_ignore_ascii_case(MODEL_WITH_FILE.as_bytes());
    if value.eq_ignore_ascii_case("doublefish") || value.eq_ignore_ascii_case("model") || has_model_file {
        raw_color_tables::set_source(RawColorTableSource::ColourModel);
        raw_color_tables::set_explicit_colour_model_path(if has_model_file {
            Some(&value[MODEL_WITH_FILE.len()..])
        } else {
            None
        })?;

        if !raw_color_tables::colour_model_available() {
            console::error_write_line(&format!(
                "Could not read the DoubleFish model at {}. Applying its base colour formulas.",
                raw_color_tables::colour_model_path()
            ));
        }

        return Ok(());
    }

    raw_color_tables::set_source(RawColorTableSource::VerifiedTables);
    let installed = value.eq_ignore_ascii_case("auto") || value.eq_ignore_ascii_case("canon");
    if !installed && !dotnet_path::directory_exists(value) {
        return Err(CliError::usage(format!(
            "Option {RAW_TABLES} needs auto, doublefish, or an existing folder containing external tables."
        )));
    }

    let explicit_directory = if installed { None } else { Some(get_full_path(value)?) };
    raw_color_tables::set_explicit_directory(explicit_directory.as_deref());
    let status = raw_color_tables::inspect(None);
    let otherwise = if raw_color_tables::colour_model_available() { "the DoubleFish model" } else { "the base colour formulas" };
    console::error_write_line(&if status.verified == 0 {
        format!("No compatible external tables found. Using {otherwise}.")
    } else {
        format!(
            "Verified {} of {} external tables in {}. Using {otherwise} for other profiles.",
            status.verified,
            status.expected,
            status.directory.as_deref().unwrap_or("")
        )
    });
    Ok(())
}
