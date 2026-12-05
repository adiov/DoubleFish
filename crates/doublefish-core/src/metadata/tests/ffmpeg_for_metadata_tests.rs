//! Port of tests/DoubleFish.Core.Tests/Metadata/FFmpegForMetadataTests.cs.
//!
//! Finds and runs ffmpeg/ffprobe for the metadata tests. Deliberately independent of the engine's
//! own FFmpeg code so these tests only depend on the metadata module.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;

/// Full path of ffmpeg, or `None` when it is not installed.
pub(crate) fn ffmpeg_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| find_on_path("ffmpeg.exe").or_else(|| find_on_path("ffmpeg"))).as_deref()
}

/// Full path of ffprobe, or `None` when it is not installed.
pub(crate) fn ffprobe_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| find_on_path("ffprobe.exe").or_else(|| find_on_path("ffprobe"))).as_deref()
}

/// Reason to show for a skipped test, or `None` when both tools are available.
pub(crate) fn skip_reason() -> Option<&'static str> {
    if ffmpeg_path().is_none() || ffprobe_path().is_none() {
        Some("ffmpeg and ffprobe were not found on PATH.")
    } else {
        None
    }
}

/// The C# `[FFmpegMetadataTheory]`: true (after printing the reason) when ffmpeg or ffprobe is
/// missing, and the calling test then returns early instead of failing.
pub(crate) fn skip_because_tools_are_missing(test_name: &str) -> bool {
    match skip_reason() {
        Some(reason) => {
            println!("{test_name} skipped: {reason}");
            true
        }
        None => false,
    }
}

/// Result of one tool run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ToolResult {
    pub(crate) exit_code: i32,
    pub(crate) standard_output: String,
    pub(crate) standard_error: String,
}

pub(crate) fn run_ffmpeg(arguments: &[&str]) -> ToolResult {
    run(ffmpeg_path().expect("ffmpeg was not found"), arguments)
}

pub(crate) fn run_ffprobe(arguments: &[&str]) -> ToolResult {
    run(ffprobe_path().expect("ffprobe was not found"), arguments)
}

fn run(executable_path: &Path, arguments: &[&str]) -> ToolResult {
    let output = Command::new(executable_path)
        .args(arguments)
        .stdin(Stdio::null())
        .output()
        .expect("the tool could not be started");
    ToolResult {
        exit_code: output.status.code().unwrap_or(-1),
        standard_output: String::from_utf8_lossy(&output.stdout).into_owned(),
        standard_error: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}

fn find_on_path(file_name: &str) -> Option<PathBuf> {
    let path_variable = std::env::var_os("PATH").unwrap_or_default();
    std::env::split_paths(&path_variable).filter(|folder| !folder.as_os_str().is_empty()).find_map(|folder| {
        let folder = folder.to_string_lossy().trim().trim_matches('"').to_string();
        let candidate = Path::new(&folder).join(file_name);
        candidate.is_file().then_some(candidate)
    })
}
