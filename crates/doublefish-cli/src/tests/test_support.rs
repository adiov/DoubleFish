//! Helpers of the tests: a temporary folder, FFmpeg for the tests that need it, and the lock of
//! the tests that change the engine's process-wide RAW colour choice.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, MutexGuard};

use doublefish_core::api::FFmpegToolPaths;
use doublefish_core::ffmpeg::ffmpeg_installation;

use crate::command_line::ParsedArguments;
use crate::commands::conversion_options;
use crate::CliError;

/// Port of tests/DoubleFish.Core.Tests/Color/TemporaryDirectory.cs: a uniquely named folder under
/// the system temp folder that is deleted when the test is done.
pub(crate) struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    pub(crate) fn new() -> TemporaryDirectory {
        // The C# names the folder with a GUID; the process id, the time and a counter are as unique.
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let nanoseconds =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |duration| duration.as_nanos());
        let name = format!(
            "doublefish-cli-tests-{:08x}{:024x}{:04x}",
            std::process::id(),
            nanoseconds,
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).expect("the temporary folder can be created");
        TemporaryDirectory { path }
    }

    /// Full path of the folder as text.
    pub(crate) fn path_text(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    /// Full path of a file inside the folder as text.
    pub(crate) fn file(&self, file_name: &str) -> String {
        self.path.join(file_name).to_string_lossy().into_owned()
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        // Leftovers in the temp folder are harmless.
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

/// `ParsedArguments.Parse(arguments, ConversionOptions.ValueOptionNames, ConversionOptions.FlagNames,
/// ConversionOptions.OptionalValueOptions)`.
pub(crate) fn parse_conversion_options(arguments: &[&str]) -> Result<ParsedArguments, CliError> {
    ParsedArguments::parse(
        arguments,
        &conversion_options::VALUE_OPTION_NAMES,
        &conversion_options::FLAG_NAMES,
        &conversion_options::OPTIONAL_VALUE_OPTIONS,
    )
}

/// The message of a `UsageException`; panics for any other outcome (`Assert.Throws<UsageException>`).
pub(crate) fn usage_message<T: std::fmt::Debug>(result: Result<T, CliError>) -> String {
    match result {
        Err(CliError::Usage(message)) => message,
        other => panic!("expected a usage error, got {other:?}"),
    }
}

/// FFmpeg as the engine finds it (`DOUBLEFISH_FFMPEG_DIR`, then `PATH`), or `None` with a printed
/// note: the C# `[FFmpegFact]` skips the test then.
pub(crate) fn ffmpeg_or_skip(test_name: &str) -> Option<FFmpegToolPaths> {
    let tools = ffmpeg_installation::try_locate();
    if tools.is_none() {
        println!("{test_name} skipped: ffmpeg and ffprobe were not found (DOUBLEFISH_FFMPEG_DIR, PATH).");
    }

    tools
}

/// `FFmpegTestSupport.RunFFmpeg`.
pub(crate) fn run_ffmpeg(tools: &FFmpegToolPaths, arguments: &[&str]) {
    let output = Command::new(&tools.ffmpeg_path).args(arguments).output().expect("ffmpeg starts");
    assert!(output.status.success(), "ffmpeg failed: {}", String::from_utf8_lossy(&output.stderr));
}

/// The lock of the tests that set `raw_color_tables` (one choice for the whole process).
pub(crate) fn raw_color_choice_lock() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}
