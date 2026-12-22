//! Port of src/DoubleFish.Core/FFmpeg/FFmpegInstallation.cs (`DoubleFish.Core.Api.FFmpegInstallation`).
//!
//! Tells the engine where FFmpeg is, and lets the application check that it can be found before
//! the user starts work.
//!
//! Search order: the explicit directory, then the folder named by the `DOUBLEFISH_FFMPEG_DIR`
//! environment variable, the application's own folder (and its `ffmpeg` subfolder), the
//! per-user installation managed by DoubleFish, then `PATH`. On macOS we also check
//! Homebrew's linked and keg-only tools when none of those locations worked.

use std::sync::RwLock;

use crate::api::FFmpegToolPaths;
use crate::support::dotnet_text;

use super::{ffmpeg_locator, Result};

pub use super::ffmpeg_locator::{contains_tools, homebrew};

static EXPLICIT_DIRECTORY: RwLock<Option<String>> = RwLock::new(None);

/// Folder containing ffmpeg and ffprobe, as chosen by the user in the application's settings, or
/// `None` to rely on the other search locations. This is process-wide: set it once at start-up
/// and whenever the setting changes. Every engine call reads it when the call starts.
///
/// A folder that does not contain **both** tools is skipped without an error, and the search
/// goes on with the other locations. To tell the user that the folder they picked is not being
/// used, compare the `source` of [`try_locate`]'s result with what was expected.
pub fn explicit_directory() -> Option<String> {
    EXPLICIT_DIRECTORY.read().unwrap_or_else(std::sync::PoisonError::into_inner).clone()
}

/// Sets [`explicit_directory`]. An empty or blank text counts as `None`.
pub fn set_explicit_directory(value: Option<&str>) {
    let value = value.filter(|text| !dotnet_text::is_null_or_white_space(Some(text))).map(str::to_string);
    *EXPLICIT_DIRECTORY.write().unwrap_or_else(std::sync::PoisonError::into_inner) = value;
}

/// Finds ffmpeg and ffprobe using the search order described on this module. Fails with
/// `FFmpegNotFound` when no search location contains both tools.
pub fn locate() -> Result<FFmpegToolPaths> {
    ffmpeg_locator::locate(explicit_directory().as_deref())
}

/// Same as [`locate`], but returns `None` instead of failing when FFmpeg cannot be found. Use it
/// for a start-up check.
pub fn try_locate() -> Option<FFmpegToolPaths> {
    ffmpeg_locator::try_locate(explicit_directory().as_deref())
}
