//! Port of tests/DoubleFish.Core.Tests/Color/FFmpegForColorTests.cs.
//!
//! Finds and runs the real ffmpeg executable for the colour tests. Kept separate from the
//! engine's own FFmpeg runner on purpose: these tests check what FFmpeg does with our LUT files,
//! and should not depend on another engine module being finished or correct.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use crate::support::test_support;

/// Full path of ffmpeg, or `None` when it is not installed on this machine.
///
/// The C# asks the engine's locator (`FFmpegInstallation.TryLocate`, module `ffmpeg`, not ported
/// yet) and then searches `PATH`; this crate's `find_executable` looks in `DOUBLEFISH_FFMPEG_DIR`
/// and then in `PATH`.
pub(super) fn executable_path() -> Option<&'static Path> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| test_support::find_executable("ffmpeg", true)).as_deref()
}

/// The C# `[RequiresFFmpegFact]`: true (after printing a note) when ffmpeg is missing, and the
/// calling test then returns early.
pub(super) fn skip_because_ffmpeg_is_missing(test_name: &str) -> bool {
    if executable_path().is_some() {
        return false;
    }

    println!("{test_name} skipped: ffmpeg was not found (looked in DOUBLEFISH_FFMPEG_DIR and on PATH).");
    true
}

/// Runs ffmpeg with the given arguments in the given working folder and fails the test (with
/// FFmpeg's own error output) if it does not exit with code 0. Relative file names in the
/// arguments, including the LUT name inside a filter string, are resolved against the working
/// folder, which avoids having to escape Windows paths for the filter syntax.
///
/// # Panics
/// When ffmpeg is missing, does not finish within 60 seconds or exits with an error.
pub(super) fn run(working_directory: &Path, arguments: &[&str]) {
    let executable = executable_path().expect("ffmpeg is not available.");
    let mut process = Command::new(executable)
        .current_dir(working_directory)
        .args(["-hide_banner", "-nostdin", "-v", "error", "-y"])
        .args(arguments)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("ffmpeg could not be started.");

    // Read both pipes while the process runs so it can never block on a full pipe.
    let mut error_pipe = process.stderr.take().expect("the error pipe");
    let mut output_pipe = process.stdout.take().expect("the output pipe");
    let standard_error = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = error_pipe.read_to_end(&mut bytes);
        String::from_utf8_lossy(&bytes).into_owned()
    });
    let standard_output = std::thread::spawn(move || {
        let mut bytes = Vec::new();
        let _ = output_pipe.read_to_end(&mut bytes);
    });

    let started = Instant::now();
    let status = loop {
        if let Some(status) = process.try_wait().expect("ffmpeg could not be waited for.") {
            break status;
        }

        if started.elapsed() >= Duration::from_secs(60) {
            let _ = process.kill();
            let _ = process.wait();
            panic!("ffmpeg did not finish within 60 seconds.");
        }

        std::thread::sleep(Duration::from_millis(5));
    };

    let _ = standard_output.join();
    let error_text = standard_error.join().unwrap_or_default();
    assert!(status.success(), "ffmpeg exited with code {:?}: {error_text}", status.code());
}
