//! Port of tests/DoubleFish.Core.Tests/FFmpeg/FFmpegTestSupport.cs.
//!
//! Shared helpers for the tests that run FFmpeg.
//!
//! The C# marks such a test with `[FFmpegFact]` or `[NvencFact]`, which report it as skipped when
//! FFmpeg (or the NVIDIA encoder) is missing. Here the test calls
//! [`skip_because_ffmpeg_is_missing`] or [`skip_because_nvenc_is_not_usable`] first and returns
//! early when the answer is true.
//!
//! The C# makes one [`SyntheticClipFixture`] per test class. Here there is one per test process
//! ([`SyntheticClipFixture::shared`]), made on first use, so the clips are encoded once however
//! many test files use them.

use std::collections::HashMap;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

use crate::api::FFmpegToolPaths;
use crate::ffmpeg::ffmpeg_locator;

/// The located tools, or `None` when FFmpeg is not installed.
pub(crate) fn tools() -> Option<&'static FFmpegToolPaths> {
    static LAZY_TOOLS: OnceLock<Option<FFmpegToolPaths>> = OnceLock::new();
    LAZY_TOOLS.get_or_init(|| ffmpeg_locator::try_locate(None)).as_ref()
}

/// True when a trial encode with hevc_nvenc succeeded.
pub(crate) fn is_nvenc_usable() -> bool {
    static LAZY_NVENC_USABLE: OnceLock<bool> = OnceLock::new();
    *LAZY_NVENC_USABLE.get_or_init(check_nvenc)
}

/// The C# `[FFmpegFact]` skip: true (after printing the reason) when FFmpeg cannot be found; the
/// calling test then returns early, so the suite stays green on a machine without FFmpeg.
pub(crate) fn skip_because_ffmpeg_is_missing(test_name: &str) -> bool {
    if tools().is_some() {
        return false;
    }

    println!("{test_name} skipped: FFmpeg (ffmpeg and ffprobe) was not found on this machine.");
    true
}

/// The C# `[NvencFact]` skip: true (after printing the reason) when FFmpeg is missing or a tiny
/// trial encode with hevc_nvenc fails (no NVIDIA card, old driver, FFmpeg built without NVENC).
pub(crate) fn skip_because_nvenc_is_not_usable(test_name: &str) -> bool {
    if skip_because_ffmpeg_is_missing(test_name) {
        return true;
    }

    if is_nvenc_usable() {
        return false;
    }

    println!("{test_name} skipped: hevc_nvenc is not usable on this machine.");
    true
}

/// Runs ffmpeg synchronously and fails the test when it reports an error.
#[track_caller]
pub(crate) fn run_ffmpeg(arguments: &[&str]) {
    let (exit_code, _, error) = run(&tools().expect("FFmpeg was not found.").ffmpeg_path, arguments);
    assert!(exit_code == 0, "ffmpeg failed with exit code {exit_code}: {error}");
}

/// Asks ffprobe for stream fields and returns its plain-text answer ("key=value" lines), for
/// assertions on files the engine wrote.
///
/// `path` is the file to inspect, `stream_selector` an ffprobe stream selector ("v:0" or "a:0"),
/// `entries` the comma-separated stream fields, for example "codec_name,pix_fmt".
#[track_caller]
pub(crate) fn probe_stream_fields(path: &str, stream_selector: &str, entries: &str) -> HashMap<String, String> {
    let show_entries = format!("stream={entries}");
    let (exit_code, output, error) = run(
        &tools().expect("FFmpeg was not found.").ffprobe_path,
        &["-v", "error", "-select_streams", stream_selector, "-show_entries", &show_entries, "-of", "default=noprint_wrappers=1", path],
    );
    assert!(exit_code == 0, "ffprobe failed with exit code {exit_code}: {error}");

    let mut fields = HashMap::new();
    for line in output.split(['\r', '\n']).filter(|line| !line.is_empty()) {
        if let Some(separator_index) = line.find('=').filter(|index| *index > 0) {
            fields.insert(line[..separator_index].to_string(), line[separator_index + 1..].to_string());
        }
    }

    fields
}

/// Reads the width and height from the header of a PNG file (big-endian integers at bytes 16 and 20).
#[track_caller]
pub(crate) fn read_png_size(png: &[u8]) -> (i32, i32) {
    const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    assert!(png.len() > 24, "The data is too short to be a PNG file.");
    assert_eq!(PNG_SIGNATURE, png[..8]);

    let width = i32::from_be_bytes([png[16], png[17], png[18], png[19]]);
    let height = i32::from_be_bytes([png[20], png[21], png[22], png[23]]);
    (width, height)
}

fn check_nvenc() -> bool {
    let Some(tools) = tools() else {
        return false;
    };

    let (exit_code, _, _) = run(
        &tools.ffmpeg_path,
        &[
            "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "lavfi", "-i", "testsrc2=size=512x256:rate=30:duration=0.2",
            "-c:v", "hevc_nvenc", "-f", "null", "-",
        ],
    );
    exit_code == 0
}

/// Runs a program to its end; returns its exit code, standard output and error output.
fn run(executable_path: &str, arguments: &[&str]) -> (i32, String, String) {
    let mut command = Command::new(executable_path);
    command.args(arguments).stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        // `ProcessStartInfo.CreateNoWindow`.
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        command.creation_flags(CREATE_NO_WINDOW);
    }

    let output = command.output().expect("the program could not be started");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
    )
}

/// Stands in for the first eight characters of `Guid.NewGuid().ToString("N")`: unique within and
/// across test runs.
fn new_unique_name() -> String {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let nanoseconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.subsec_nanos());
    let unique = nanoseconds ^ std::process::id().rotate_left(16) ^ COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9);
    format!("{unique:08x}")
}

/// Small clips synthesized once per test process with FFmpeg's built-in test sources, in a
/// private folder under the system temp folder that is removed when the test process ends.
/// Nothing is created when FFmpeg is missing (the tests that would use the clips are skipped then).
#[derive(Debug)]
pub(crate) struct SyntheticClipFixture {
    /// Private folder holding the clips; tests may write their outputs here too.
    pub(crate) folder: String,
    /// 640 x 320, 30000/1001 fps, 3 s, H.264 yuv422p10le, full range, BT.709 tags, AAC audio.
    pub(crate) ten_bit_clip_with_audio_path: String,
    /// 640 x 320, 25 fps, 3 s, H.264 yuv420p, untagged, no audio.
    pub(crate) silent_clip_path: String,
    /// A one second AAC file without video.
    pub(crate) audio_only_path: String,
    /// A text file named like a video.
    pub(crate) not_media_path: String,
}

impl SyntheticClipFixture {
    /// Frame width of [`Self::ten_bit_clip_with_audio_path`] and [`Self::silent_clip_path`].
    pub(crate) const CLIP_WIDTH: i32 = 640;

    /// Frame height of the clips.
    pub(crate) const CLIP_HEIGHT: i32 = 320;

    /// Length of the clips in seconds.
    pub(crate) const CLIP_SECONDS: f64 = 3.0;

    /// The fixture of this test process (`IClassFixture<SyntheticClipFixture>` in the C#), made
    /// on first use. Its folder is deleted when the process ends.
    pub(crate) fn shared() -> &'static SyntheticClipFixture {
        static SHARED: OnceLock<SyntheticClipFixture> = OnceLock::new();
        SHARED.get_or_init(|| {
            let fixture = SyntheticClipFixture::new();
            delete_folder_at_exit::register();
            fixture
        })
    }

    fn new() -> SyntheticClipFixture {
        let folder_path = std::env::temp_dir().join("DoubleFish.Tests").join(format!("{}{}", new_unique_name(), new_unique_name()));
        std::fs::create_dir_all(&folder_path).expect("the fixture folder can be created");
        let path_of = |file_name: &str| folder_path.join(file_name).to_string_lossy().into_owned();
        let fixture = SyntheticClipFixture {
            folder: folder_path.to_string_lossy().into_owned(),
            ten_bit_clip_with_audio_path: path_of("ten bit with audio.mp4"),
            silent_clip_path: path_of("silent.mp4"),
            audio_only_path: path_of("audio only.m4a"),
            not_media_path: path_of("not media.mp4"),
        };

        if tools().is_none() {
            return fixture;
        }

        // H.264 4:2:2 10 bit, full range, fully tagged BT.709, 30000/1001 fps, with AAC audio:
        // the same kind of stream a camera records. The tags are set with setparams because
        // encoder options alone do not reach the file when a filter is in use. The file name
        // contains a space on purpose, to prove that paths need no quoting.
        let (width, height) = (Self::CLIP_WIDTH, Self::CLIP_HEIGHT);
        run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", &format!("testsrc2=size={width}x{height}:rate=30000/1001:duration=3,format=yuv422p10le,setparams=range=pc:color_primaries=bt709:color_trc=bt709:colorspace=bt709"),
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=3",
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "30",
            "-c:a", "aac", "-b:a", "96k",
            &fixture.ten_bit_clip_with_audio_path,
        ]);

        // H.264 4:2:0 8 bit, 25 fps, no colour tags, no audio.
        run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", &format!("testsrc2=size={width}x{height}:rate=25:duration=3,format=yuv420p"),
            "-c:v", "libx264", "-preset", "ultrafast", "-g", "25",
            &fixture.silent_clip_path,
        ]);

        run_ffmpeg(&[
            "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
            &fixture.audio_only_path,
        ]);

        std::fs::write(&fixture.not_media_path, "This is a text file with a video file's extension.")
            .expect("the text file can be written");
        fixture
    }

    /// Returns a path in the fixture folder that no other test uses.
    pub(crate) fn new_output_path(&self, extension: &str) -> String {
        Path::new(&self.folder).join(format!("out {}{extension}", new_unique_name())).to_string_lossy().into_owned()
    }
}

/// `SyntheticClipFixture.Dispose`: the shared fixture lives in a `static`, which is never
/// dropped, so its folder is deleted by a function the C runtime calls when the process ends.
mod delete_folder_at_exit {
    use super::SyntheticClipFixture;

    unsafe extern "C" {
        fn atexit(function: extern "C" fn()) -> i32;
    }

    extern "C" fn delete_folder() {
        // Leftovers in the temp folder are harmless.
        let _ = std::fs::remove_dir_all(&SyntheticClipFixture::shared().folder);
    }

    /// Call once, after the shared fixture exists.
    pub(super) fn register() {
        // SAFETY: `atexit` only stores the function pointer. A refusal leaves the folder behind.
        unsafe { atexit(delete_folder) };
    }
}
