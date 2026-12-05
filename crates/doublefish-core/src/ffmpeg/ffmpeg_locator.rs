//! Port of src/DoubleFish.Core/FFmpeg/FFmpegLocator.cs.
//!
//! Finds the ffmpeg and ffprobe executables. Stateless: the application's explicit choice is
//! passed in (it is stored by `ffmpeg_installation`).

use std::path::Path;

use crate::api::{FFmpegSource, FFmpegToolPaths};
use crate::support::{dotnet_path, dotnet_text};

use super::{Error, Result};

/// Name of the environment variable that can name the folder containing ffmpeg and ffprobe.
pub(crate) const DIRECTORY_ENVIRONMENT_VARIABLE_NAME: &str = "DOUBLEFISH_FFMPEG_DIR";

/// Name of the subfolder of the application folder that is also searched.
const APPLICATION_SUBFOLDER_NAME: &str = "ffmpeg";

/// File name of the ffmpeg executable on this operating system.
pub(crate) const FFMPEG_FILE_NAME: &str = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };

/// File name of the ffprobe executable on this operating system.
pub(crate) const FFPROBE_FILE_NAME: &str = if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" };

/// Looks for a folder that contains both ffmpeg and ffprobe, trying in this order and stopping
/// at the first hit:
///
/// 1. `explicit_directory`, when not `None` or empty.
/// 2. The folder named by [`DIRECTORY_ENVIRONMENT_VARIABLE_NAME`].
/// 3. The application's own folder (the folder of the running executable) and its `ffmpeg` subfolder.
/// 4. Each folder on `PATH`.
///
/// A location that is set but does not contain both tools is skipped, not treated as an error,
/// so a stale setting cannot hide a working install.
pub(crate) fn try_locate(explicit_directory: Option<&str>) -> Option<FFmpegToolPaths> {
    enumerate_search_locations(explicit_directory).iter().find_map(try_find_tools_in)
}

/// Same search as [`try_locate`], but failure is an error (`FFmpegNotFoundException`) whose
/// message lists the places that were searched.
pub(crate) fn locate(explicit_directory: Option<&str>) -> Result<FFmpegToolPaths> {
    if let Some(tools) = try_locate(explicit_directory) {
        return Ok(tools);
    }

    let mut searched_places: Vec<String> = Vec::new();
    if let Some(explicit_directory) = explicit_directory.filter(|directory| !dotnet_text::is_null_or_white_space(Some(directory))) {
        searched_places.push(format!("the folder chosen in the settings ({explicit_directory})"));
    }

    let environment_directory = std::env::var(DIRECTORY_ENVIRONMENT_VARIABLE_NAME).ok();
    searched_places.push(if dotnet_text::is_null_or_white_space(environment_directory.as_deref()) {
        format!("the {DIRECTORY_ENVIRONMENT_VARIABLE_NAME} environment variable (not set)")
    } else {
        format!(
            "the {DIRECTORY_ENVIRONMENT_VARIABLE_NAME} environment variable ({})",
            environment_directory.unwrap_or_default()
        )
    });
    searched_places.push(format!(
        "the application folder ({}) and its '{APPLICATION_SUBFOLDER_NAME}' subfolder",
        application_base_directory()
    ));
    searched_places.push("every folder on PATH".to_string());

    Err(Error::ffmpeg_not_found(format!(
        "FFmpeg was not found. Both {FFMPEG_FILE_NAME} and {FFPROBE_FILE_NAME} are needed, in the same folder. \
         Searched: {}. Install FFmpeg, or choose the folder that contains it.",
        searched_places.join("; ")
    )))
}

/// One folder to look in, and what to report as the source when it has the tools.
struct SearchLocation {
    directory: String,
    source: FFmpegSource,
}

/// `AppContext.BaseDirectory`: the folder of the running program, with a separator at its end.
/// Empty when the system does not say where the program is.
fn application_base_directory() -> String {
    let Some(folder) = std::env::current_exe().ok().and_then(|path| path.parent().map(Path::to_path_buf)) else {
        return String::new();
    };

    let mut text = folder.to_string_lossy().into_owned();
    if !text.ends_with(std::path::MAIN_SEPARATOR) {
        text.push(std::path::MAIN_SEPARATOR);
    }

    text
}

/// Lists the folders to try, in priority order. Unset locations are left out.
fn enumerate_search_locations(explicit_directory: Option<&str>) -> Vec<SearchLocation> {
    let mut locations = Vec::new();
    if let Some(explicit_directory) = explicit_directory.filter(|directory| !dotnet_text::is_null_or_white_space(Some(directory))) {
        locations.push(SearchLocation { directory: explicit_directory.to_string(), source: FFmpegSource::ExplicitDirectory });
    }

    if let Ok(environment_directory) = std::env::var(DIRECTORY_ENVIRONMENT_VARIABLE_NAME) {
        if !dotnet_text::is_null_or_white_space(Some(&environment_directory)) {
            locations.push(SearchLocation { directory: environment_directory, source: FFmpegSource::EnvironmentVariable });
        }
    }

    let application_directory = application_base_directory();
    if !application_directory.is_empty() {
        locations.push(SearchLocation {
            directory: Path::new(&application_directory).join(APPLICATION_SUBFOLDER_NAME).to_string_lossy().into_owned(),
            source: FFmpegSource::ApplicationDirectory,
        });
        locations.insert(
            locations.len() - 1,
            SearchLocation { directory: application_directory, source: FFmpegSource::ApplicationDirectory },
        );
    }

    if let Some(path_variable) = std::env::var_os("PATH") {
        for path_entry in std::env::split_paths(&path_variable) {
            if !path_entry.as_os_str().is_empty() {
                locations.push(SearchLocation {
                    directory: path_entry.to_string_lossy().into_owned(),
                    source: FFmpegSource::SystemPath,
                });
            }
        }
    }

    locations
}

/// Returns the tool paths when the folder holds both executables. Both must come from one
/// folder so that their versions match.
fn try_find_tools_in(location: &SearchLocation) -> Option<FFmpegToolPaths> {
    // PATH entries are sometimes wrapped in quotes or padded with spaces. A malformed or
    // unreadable entry simply does not count as a hit.
    let trimmed = dotnet_text::trim(&location.directory).trim_matches('"');
    let directory = dotnet_path::get_full_path(trimmed).ok()?;
    let ffmpeg_path = Path::new(&directory).join(FFMPEG_FILE_NAME).to_string_lossy().into_owned();
    let ffprobe_path = Path::new(&directory).join(FFPROBE_FILE_NAME).to_string_lossy().into_owned();
    (dotnet_path::file_exists(&ffmpeg_path) && dotnet_path::file_exists(&ffprobe_path))
        .then(|| FFmpegToolPaths::new(ffmpeg_path, ffprobe_path, location.source))
}
