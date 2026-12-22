//! Port of src/DoubleFish.Core/Api/FFmpegToolPaths.cs.

/// Where a located pair of FFmpeg tools was found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum FFmpegSource {
    /// The folder set by the application in `FFmpegInstallation.ExplicitDirectory`.
    #[default]
    ExplicitDirectory = 0,

    /// The folder named by the `DOUBLEFISH_FFMPEG_DIR` environment variable.
    EnvironmentVariable = 1,

    /// The folder the application itself runs from (or its `ffmpeg` subfolder).
    ApplicationDirectory = 2,

    /// A folder listed in `PATH` or discovered under Homebrew on macOS.
    SystemPath = 3,

    /// The pair installed by DoubleFish for the current user.
    Managed = 4,
}

/// The two FFmpeg programs the engine runs. Both always come from the same folder so that their
/// versions match.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FFmpegToolPaths {
    /// Full path of the ffmpeg executable (decode, filter, encode).
    pub ffmpeg_path: String,

    /// Full path of the ffprobe executable (reads clip properties).
    pub ffprobe_path: String,

    /// Which of the search locations supplied them.
    pub source: FFmpegSource,
}

impl FFmpegToolPaths {
    /// Creates the pair.
    pub fn new(ffmpeg_path: impl Into<String>, ffprobe_path: impl Into<String>, source: FFmpegSource) -> FFmpegToolPaths {
        FFmpegToolPaths { ffmpeg_path: ffmpeg_path.into(), ffprobe_path: ffprobe_path.into(), source }
    }
}
