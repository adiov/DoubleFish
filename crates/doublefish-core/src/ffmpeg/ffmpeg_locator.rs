//! Port of src/DoubleFish.Core/FFmpeg/FFmpegLocator.cs.
//!
//! Finds the ffmpeg and ffprobe executables. Stateless: the application's explicit choice is
//! passed in (it is stored by `ffmpeg_installation`).

use std::path::{Path, PathBuf};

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
/// 4. The per-user installation managed by DoubleFish.
/// 5. Each folder on `PATH`.
/// 6. Homebrew's linked and keg-only FFmpeg folders on macOS.
///
/// A location that is set but does not contain both tools is skipped, not treated as an error,
/// so a stale setting cannot hide a working install.
pub(crate) fn try_locate(explicit_directory: Option<&str>) -> Option<FFmpegToolPaths> {
    let tools =
        enumerate_search_locations(explicit_directory, super::managed::directory().as_deref()).iter().find_map(try_find_tools_in);
    #[cfg(target_os = "macos")]
    let tools = tools.or_else(|| {
        let brew = homebrew();
        let prefix = brew.as_deref().and_then(Path::parent).and_then(Path::parent);
        homebrew_tools(prefix.unwrap_or(Path::new(APPLE_SILICON_PREFIX)))
    });
    tools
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
        format!("the {DIRECTORY_ENVIRONMENT_VARIABLE_NAME} environment variable ({})", environment_directory.unwrap_or_default())
    });
    searched_places.push(format!(
        "the application folder ({}) and its '{APPLICATION_SUBFOLDER_NAME}' subfolder",
        application_base_directory()
    ));
    searched_places.push("the per-user FFmpeg installation managed by DoubleFish".to_string());
    searched_places.push("every folder on PATH".to_string());
    #[cfg(target_os = "macos")]
    searched_places.push("Homebrew’s FFmpeg folders".to_string());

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
fn enumerate_search_locations(explicit_directory: Option<&str>, managed: Option<&Path>) -> Vec<SearchLocation> {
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

    if let Some(directory) = managed.and_then(Path::to_str) {
        locations.push(SearchLocation { directory: directory.to_string(), source: FFmpegSource::Managed });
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
    // A version check must never pick up an executable relative to the working folder.
    if location.source == FFmpegSource::SystemPath && !Path::new(trimmed).is_absolute() {
        return None;
    }
    let directory = dotnet_path::get_full_path(trimmed).ok()?;
    let directory = Path::new(&directory);
    contains_tools(directory).then(|| {
        FFmpegToolPaths::new(
            directory.join(FFMPEG_FILE_NAME).to_string_lossy(),
            directory.join(FFPROBE_FILE_NAME).to_string_lossy(),
            location.source,
        )
    })
}

/// Apply the same checks to a folder chosen in the editor and to automatic discovery.
pub fn contains_tools(directory: &Path) -> bool {
    executable(&directory.join(FFMPEG_FILE_NAME)) && executable(&directory.join(FFPROBE_FILE_NAME))
}

fn executable(path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::fs::PermissionsExt;
        path.metadata().is_ok_and(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
    }
    #[cfg(not(target_os = "macos"))]
    path.is_file()
}

#[cfg(target_os = "macos")]
const APPLE_SILICON_PREFIX: &str = "/opt/homebrew";

/// Find the Homebrew executable without launching a shell or running brew.
/// Finder launches often lack the shell's Homebrew PATH and prefix.
#[cfg(target_os = "macos")]
pub fn homebrew() -> Option<PathBuf> {
    let path = std::env::var_os("PATH").unwrap_or_default();
    let standard = Path::new(APPLE_SILICON_PREFIX).join("bin");
    let custom = std::env::var_os("HOMEBREW_PREFIX").map(|prefix| PathBuf::from(prefix).join("bin"));
    find_brew(std::iter::once(standard).chain(custom).chain(std::env::split_paths(&path)))
}

#[cfg(not(target_os = "macos"))]
pub fn homebrew() -> Option<PathBuf> {
    None
}

#[cfg(target_os = "macos")]
fn find_brew(mut bins: impl Iterator<Item = PathBuf>) -> Option<PathBuf> {
    bins.find_map(|bin| {
        if !bin.is_absolute() || !bin.ends_with("bin") || bin.components().any(|c| c == std::path::Component::ParentDir) {
            return None;
        }
        let brew = bin.join("brew");
        executable(&brew).then_some(brew)
    })
}

#[cfg(target_os = "macos")]
fn homebrew_tools(prefix: &Path) -> Option<FFmpegToolPaths> {
    ["bin", "opt/ffmpeg/bin", "opt/ffmpeg-full/bin"].iter().find_map(|folder| {
        let bin = prefix.join(folder);
        try_find_tools_in(&SearchLocation { directory: bin.to_str()?.to_owned(), source: FFmpegSource::SystemPath })
    })
}

#[test]
fn relative_path_is_not_an_automatic_tool_location() {
    let location = SearchLocation { directory: ".".to_owned(), source: FFmpegSource::SystemPath };
    assert!(try_find_tools_in(&location).is_none());
}

#[test]
fn managed_tools_follow_application_and_override_folders_but_precede_path() {
    use crate::support::test_support::ScratchFolder;
    let folder = ScratchFolder::new("managed-search");
    for tool in [FFMPEG_FILE_NAME, FFPROBE_FILE_NAME] {
        std::fs::write(folder.path_of(tool), b"binary").unwrap();
        #[cfg(target_os = "macos")]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(folder.path_of(tool), std::fs::Permissions::from_mode(0o755)).unwrap();
        }
    }
    let locations = enumerate_search_locations(Some("override"), Some(folder.folder_path()));
    let index = locations.iter().position(|location| location.source == FFmpegSource::Managed).unwrap();
    assert!(locations[..index].iter().all(|l| matches!(
        l.source,
        FFmpegSource::ExplicitDirectory | FFmpegSource::EnvironmentVariable | FFmpegSource::ApplicationDirectory
    )));
    assert!(locations[index + 1..].iter().all(|l| l.source == FFmpegSource::SystemPath));
    assert_eq!(try_find_tools_in(&locations[index]).unwrap().source, FFmpegSource::Managed);
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn homebrew_discovery_requires_executable_tools_and_prefers_the_linked_pair() {
    use crate::support::test_support::ScratchFolder;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let scratch = ScratchFolder::new("homebrew-search");
    let prefix = scratch.folder_path();
    let bin = prefix.join("bin");
    fs::create_dir(&bin).unwrap();
    let brew = bin.join("brew");
    fs::write(&brew, b"").unwrap();
    assert!(find_brew(std::iter::once(bin.clone())).is_none());
    fs::set_permissions(&brew, fs::Permissions::from_mode(0o755)).unwrap();
    let candidates = [PathBuf::from("bin"), prefix.join("bin/../bin"), bin.clone()];
    assert_eq!(find_brew(candidates.into_iter()), Some(brew));

    for folder in ["opt/ffmpeg-full/bin", "opt/ffmpeg/bin", "bin"] {
        let dir = prefix.join(folder);
        fs::create_dir_all(&dir).unwrap();
        for name in [FFMPEG_FILE_NAME, FFPROBE_FILE_NAME] {
            let file = dir.join(name);
            fs::write(&file, b"").unwrap();
            assert!(homebrew_tools(prefix).is_none_or(|pair| !Path::new(&pair.ffmpeg_path).starts_with(&dir)));
            fs::set_permissions(&file, fs::Permissions::from_mode(0o755)).unwrap();
        }
        let tools = homebrew_tools(prefix).unwrap();
        assert_eq!(tools.source, FFmpegSource::SystemPath);
        assert_eq!(Path::new(&tools.ffmpeg_path), dir.join(FFMPEG_FILE_NAME));
        assert_eq!(Path::new(&tools.ffprobe_path), dir.join(FFPROBE_FILE_NAME));
    }
}
