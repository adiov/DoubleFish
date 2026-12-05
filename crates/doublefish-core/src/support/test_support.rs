//! Port of the shared helpers in `tests/DoubleFish.Core.Tests/Projection/Support/FFmpegForGeometryTests.cs`
//! (`FFmpegForGeometryTests.ExecutablePath`, `Run`, `Compare` and `ScratchFolder`), which tests of
//! several modules use. Compiled for tests only.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::OnceLock;

pub(crate) fn file(variable: &str) -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os(variable).filter(|v| !v.is_empty())?);
    assert!(path.is_file(), "{variable} must point to a readable fixture file");
    Some(path)
}

pub(crate) fn file_text(variable: &str) -> Option<String> {
    file(variable).map(|path| path.into_os_string().into_string().unwrap_or_else(|_| panic!("{variable} must be a UTF-8 path")))
}

pub(crate) fn reference_dir() -> Option<PathBuf> {
    let path = PathBuf::from(std::env::var_os("DOUBLEFISH_TEST_REFERENCE_DIR").filter(|v| !v.is_empty())?);
    assert!(path.is_dir(), "DOUBLEFISH_TEST_REFERENCE_DIR must point to a fixture directory");
    Some(path)
}

/// Reference suites can be installed independently under the configured directory.
pub(crate) fn reference_folder(suite: &str) -> Option<PathBuf> {
    let path = reference_dir().map(|root| root.join(suite));
    if path.as_ref().is_some_and(|path| path.is_dir()) {
        return path;
    }
    println!("Skipped optional reference suite {suite}. Set DOUBLEFISH_TEST_REFERENCE_DIR to its fixture root.");
    None
}

/// xUnit's `Assert.Equal(expected, actual, precision)`: equal after rounding both to `precision`
/// decimals (halves to even, as xUnit does).
#[track_caller]
pub(crate) fn assert_equal_precision(expected: f64, actual: f64, precision: i32) {
    let scale = 10_f64.powi(precision);
    let round = |value: f64| (value * scale).round_ties_even() / scale;
    assert!(
        round(expected) == round(actual),
        "expected {expected} and actual {actual} differ within {precision} decimals"
    );
}

/// How often `part` occurs in `text` (the `CountOccurrences` helper of several C# test classes).
pub(crate) fn count_occurrences(text: &str, part: &str) -> usize {
    text.matches(part).count()
}

/// Runs the real `ffmpeg` for tests that check the engine's output against it.
pub(crate) mod ffmpeg_for_geometry_tests {
    use super::*;

    /// Full path of ffmpeg, or `None` when it is neither in `DOUBLEFISH_FFMPEG_DIR` nor on `PATH`.
    pub(crate) fn executable_path() -> Option<&'static Path> {
        static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
        PATH.get_or_init(|| find_executable("ffmpeg", true)).as_deref()
    }

    /// The C# `[FFmpegFact]` skip: true (after printing a note) when ffmpeg is missing, and the
    /// calling test then returns early.
    pub(crate) fn skip_because_ffmpeg_is_missing(test_name: &str) -> bool {
        if executable_path().is_some() {
            return false;
        }

        println!("{test_name} skipped: ffmpeg was not found on PATH or in DOUBLEFISH_FFMPEG_DIR.");
        true
    }

    /// Runs ffmpeg with `-hide_banner -nostdin -y` in front of the arguments and returns what it
    /// wrote to its error stream.
    ///
    /// # Panics
    /// When ffmpeg is missing or exits with an error (the C# throws `InvalidOperationException`).
    pub(crate) fn run(arguments: &[&str]) -> String {
        let executable = executable_path().expect("ffmpeg was not found.");
        let output = Command::new(executable)
            .args(["-hide_banner", "-nostdin", "-y"])
            .args(arguments)
            .stdin(Stdio::null())
            .output()
            .expect("ffmpeg could not be started.");
        let error_text = String::from_utf8_lossy(&output.stderr).into_owned();
        assert!(
            output.status.success(),
            "ffmpeg exited with code {:?}.\nArguments: {}\n{error_text}",
            output.status.code(),
            arguments.join(" ")
        );
        error_text
    }

    /// How alike two pictures are, as measured by ffmpeg's `psnr` and `ssim` filters.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct PictureSimilarity {
        pub(crate) psnr_decibels: f64,
        pub(crate) ssim: f64,
    }

    /// Compares two picture files, optionally after the same crop on both.
    pub(crate) fn compare(first_path: &str, second_path: &str, crop_filter: Option<&str>) -> PictureSimilarity {
        let prepare = match crop_filter {
            None => "format=gbrp".to_string(),
            Some(crop) => format!("{crop},format=gbrp"),
        };

        // The psnr filter passes its first input through unchanged, so the
        // same picture can go on into the ssim filter.
        let graph = format!("[0:v]{prepare}[a];[1:v]{prepare},split=2[b1][b2];[a][b1]psnr[a_again];[a_again][b2]ssim");
        let log = run(&["-i", first_path, "-i", second_path, "-filter_complex", &graph, "-f", "null", "-"]);

        let psnr = value_after(&log, "PSNR ", "average:");
        let ssim = value_after(&log, "SSIM ", "All:");
        let (Some(psnr), Some(ssim)) = (psnr, ssim) else {
            panic!("Could not find PSNR/SSIM in ffmpeg's output:\n{log}");
        };

        let psnr_decibels = if psnr == "inf" { f64::INFINITY } else { psnr.parse().expect("a PSNR number") };
        PictureSimilarity { psnr_decibels, ssim: ssim.parse().expect("an SSIM number") }
    }

    /// The text up to the next white space after the last `key` on the first line that contains
    /// `line_marker` followed by `key` (the C# regular expression `marker .*key(\S+)`).
    fn value_after<'log>(log: &'log str, line_marker: &str, key: &str) -> Option<&'log str> {
        log.lines().find_map(|line| {
            let after_marker = &line[line.find(line_marker)? + line_marker.len()..];
            let value = &after_marker[after_marker.rfind(key)? + key.len()..];
            let end = value.find(char::is_whitespace).unwrap_or(value.len());
            (end > 0).then(|| &value[..end])
        })
    }
}

/// Looks for a program in `DOUBLEFISH_FFMPEG_DIR` (when asked to) and then in the folders of `PATH`.
pub(crate) fn find_executable(name: &str, look_in_override_folder: bool) -> Option<PathBuf> {
    let mut folders: Vec<PathBuf> = Vec::new();
    if look_in_override_folder {
        if let Ok(folder) = std::env::var("DOUBLEFISH_FFMPEG_DIR") {
            if !folder.trim().is_empty() {
                folders.push(PathBuf::from(folder));
            }
        }
    }

    if let Some(path_variable) = std::env::var_os("PATH") {
        folders.extend(std::env::split_paths(&path_variable).filter(|folder| !folder.as_os_str().is_empty()));
    }

    let file_name = if cfg!(windows) { format!("{name}.exe") } else { name.to_string() };
    folders.into_iter().find_map(|folder| {
        let folder = folder.to_string_lossy().trim().trim_matches('"').to_string();
        let candidate = Path::new(&folder).join(&file_name);
        candidate.is_file().then_some(candidate)
    })
}

/// A temporary folder for one test's files, deleted when the value is dropped.
pub(crate) struct ScratchFolder {
    folder_path: PathBuf,
}

impl ScratchFolder {
    pub(crate) fn new(test_name: &str) -> ScratchFolder {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let root = std::env::temp_dir().join("DoubleFish.Tests");

        // Stands in for the eight characters of a GUID: unique within and across test runs.
        let nanoseconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.subsec_nanos());
        let unique = nanoseconds ^ std::process::id().rotate_left(16) ^ COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9);
        let folder_path = root.join("geometry-tests").join(format!("{test_name}-{unique:08x}"));
        std::fs::create_dir_all(&folder_path).expect("the scratch folder can be created");
        ScratchFolder { folder_path }
    }

    /// Full path of the folder.
    pub(crate) fn folder_path(&self) -> &Path {
        &self.folder_path
    }

    /// Full path for a file with the given name inside the folder.
    pub(crate) fn path_of(&self, file_name: &str) -> PathBuf {
        self.folder_path.join(file_name)
    }

    /// [`Self::path_of`] as text, for ffmpeg arguments.
    pub(crate) fn path_text_of(&self, file_name: &str) -> String {
        self.path_of(file_name).to_string_lossy().into_owned()
    }
}

impl Drop for ScratchFolder {
    fn drop(&mut self) {
        // Left behind in an ignored folder when it cannot be deleted; not worth failing a test for.
        let _ = std::fs::remove_dir_all(&self.folder_path);
    }
}

