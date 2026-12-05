//! Port of tests/DoubleFish.Core.Tests/Color/TemporaryDirectory.cs.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

/// A uniquely named folder under the system temp folder that is deleted when the test is done.
/// Keeps colour tests away from the user's real LUT cache.
pub(crate) struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    pub(crate) fn new() -> TemporaryDirectory {
        // The C# names the folder with a GUID; the process id, the time and a counter are as unique.
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let nanoseconds = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |duration| duration.as_nanos());
        let name = format!(
            "doublefish-color-tests-{:08x}{:024x}{:04x}",
            std::process::id(),
            nanoseconds,
            COUNTER.fetch_add(1, Ordering::Relaxed)
        );
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).expect("the temporary folder can be created");
        TemporaryDirectory { path }
    }

    /// Full path of the folder.
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    /// Full path of the folder as text.
    pub(crate) fn path_text(&self) -> String {
        self.path.to_string_lossy().into_owned()
    }

    /// Full path of a file inside the folder.
    pub(crate) fn file(&self, file_name: &str) -> PathBuf {
        self.path.join(file_name)
    }

    /// Full path of a file inside the folder as text.
    pub(crate) fn file_text(&self, file_name: &str) -> String {
        self.file(file_name).to_string_lossy().into_owned()
    }
}

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        // Leftovers in the temp folder are harmless.
        let _ = std::fs::remove_dir_all(&self.path);
    }
}
