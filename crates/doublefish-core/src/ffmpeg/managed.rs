//! The desktop app downloads and verifies the tools. The app and CLI discover the
//! same installation by reading one small file, replaced only after both tools are ready.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use super::ffmpeg_locator::{FFMPEG_FILE_NAME, FFPROBE_FILE_NAME};
use crate::support::user_folders;

const ACTIVE: &str = "doublefish-active.txt";
const RETIRED: &str = "doublefish-retired.txt";
const FINDER: &str = ".DS_Store";
const TOOLS: [&str; 2] = [FFMPEG_FILE_NAME, FFPROBE_FILE_NAME];

/// The per-user installation root, independent of the app location and open clip.
pub fn root() -> io::Result<PathBuf> {
    user_folders::data_folder()
        .map(|dir| dir.join("ffmpeg"))
        .ok_or_else(|| io::Error::other("The DoubleFish application data folder is unavailable."))
}

/// Keep the version visible for repair or removal even if a tool has gone missing.
pub fn installed_version() -> Option<String> {
    Some(current(&root().ok()?).ok()??.version)
}

pub(super) fn directory() -> Option<PathBuf> {
    directory_at(&root().ok()?)
}

fn directory_at(root: &Path) -> Option<PathBuf> {
    let active = current(root).ok()??;
    complete(&active.path).ok()?.then_some(active.path)
}

fn unexpected(path: &Path) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("Unexpected file or link in the FFmpeg installation: {}", path.display()))
}

/// Windows junctions and other reparse points are not necessarily symlinks.
fn linked(meta: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        meta.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    meta.is_symlink()
}

fn plain(path: &Path, directory: bool) -> io::Result<bool> {
    match fs::symlink_metadata(path) {
        Ok(meta) if !linked(&meta) && (if directory { meta.is_dir() } else { meta.is_file() }) => Ok(true),
        Ok(_) => Err(unexpected(path)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn make_directory(path: &Path) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new().mode(0o700).create(path)
    }
    #[cfg(not(unix))]
    fs::create_dir(path)
}

/// Check the OS data folder and both DoubleFish-owned folders before traversing them.
/// An OS profile can grant access there without granting access to its ancestors.
fn check_root(root: &Path, create: bool) -> io::Result<bool> {
    if !root.is_absolute() || root.components().any(|c| c == std::path::Component::ParentDir) {
        return Err(unexpected(root));
    }
    let app = root.parent().ok_or_else(|| unexpected(root))?;
    let data = app.parent().ok_or_else(|| unexpected(root))?;
    for path in [data, app, root] {
        if !plain(path, true)? {
            if !create {
                return Ok(false);
            }
            make_directory(path)?;
        }
    }
    Ok(true)
}

/// A persistent lock file avoids stale lock directories after a crash. Never truncate it.
fn lock(root: &Path) -> io::Result<File> {
    let path = root.join("doublefish.lock");
    plain(&path, false)?;
    let file = File::options().create(true).truncate(false).read(true).write(true).open(path)?;
    file.try_lock().map_err(|error| match error {
        fs::TryLockError::WouldBlock => io::Error::new(io::ErrorKind::WouldBlock, "Another DoubleFish window is managing FFmpeg."),
        fs::TryLockError::Error(e) => e,
    })?;
    Ok(file)
}

struct Installation {
    path: PathBuf,
    version: String,
}

fn valid_version(version: &str) -> bool {
    !version.trim().is_empty() && version.len() <= 128 && !version.contains(char::is_control)
}

fn current(root: &Path) -> io::Result<Option<Installation>> {
    registration(root, ACTIVE)
}

/// Require a canonical lowercase ID so two records cannot alias on case-insensitive volumes.
fn registration(root: &Path, name: &str) -> io::Result<Option<Installation>> {
    let file = root.join(name);
    if !check_root(root, false)? || !plain(&file, false)? {
        return Ok(None);
    }
    let mut text = String::new();
    File::open(&file)?.take(256).read_to_string(&mut text)?;
    let (id, version) = text.split_once('\n').ok_or_else(|| unexpected(&file))?;
    if id.len() != 32 || !id.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()) || !valid_version(version) {
        return Err(unexpected(&file));
    }
    Ok(Some(Installation { path: root.join(format!("tools-{id}")), version: version.to_string() }))
}

/// Missing files are repairable. Unknown contents or links must not be used or removed.
fn complete(path: &Path) -> io::Result<bool> {
    if !plain(path, true)? {
        return Ok(false);
    }
    let mut count = 0;
    for item in fs::read_dir(path)? {
        let item = item?;
        let name = item.file_name();
        if !plain(&item.path(), false)? || (name != FINDER && !TOOLS.iter().any(|tool| name == *tool)) {
            return Err(unexpected(&item.path()));
        }
        if name != FINDER {
            count += 1;
        }
    }
    Ok(count == TOOLS.len())
}

fn remove_pair(path: &Path) -> io::Result<()> {
    complete(path)?;
    for name in TOOLS {
        let file = path.join(name);
        if plain(&file, false)? {
            fs::remove_file(file)?;
        }
    }
    if plain(path, true)? && !plain(&path.join(FINDER), false)? {
        fs::remove_dir(path)?;
    }
    Ok(())
}

/// Retry under the writer lock. An interruption before the swap can leave both
/// records pointing at the active tools. Only discard the extra record in that case.
fn clean_retired(root: &Path) -> io::Result<()> {
    if let Some(retired) = registration(root, RETIRED)? {
        if current(root)?.is_none_or(|active| active.path != retired.path) {
            remove_pair(&retired.path)?;
        }
        fs::remove_file(root.join(RETIRED))?;
    }
    Ok(())
}

/// An exclusive, private download directory on the same volume as the active installation.
pub struct Stage {
    _lock: File,
    path: PathBuf,
    id: String,
    published: bool,
}

impl Stage {
    pub fn new() -> io::Result<Self> {
        Self::at(&root()?)
    }

    fn at(root: &Path) -> io::Result<Self> {
        check_root(root, true)?;
        let lock = lock(root)?;
        clean_retired(root)?;
        if let Some(old) = current(root)? {
            complete(&old.path)?;
        }
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).map_err(io::Error::other)?.as_nanos();
        let id = format!("{stamp:032x}");
        let path = root.join(format!("tools-{id}"));
        make_directory(&path)?;
        Ok(Self { _lock: lock, path, id, published: false })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Call after verifying both executables and deleting the downloaded archives.
    pub fn activate(mut self, version: &str) -> io::Result<()> {
        let root = self.path.parent().unwrap();
        let old = current(root)?;
        if !valid_version(version) || !complete(&self.path)? {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "The FFmpeg installation is incomplete or has an invalid version.",
            ));
        }
        if let Some(previous) = &old {
            complete(&previous.path)?;
        }

        // A single atomic rename commits the pair. Failure or interruption before it
        // leaves the previous registration intact, even during a same-version repair.
        let next = self.path.join(ACTIVE);
        let mut file = File::create_new(&next)?;
        write!(file, "{}\n{version}", self.id)?;
        file.sync_all()?;
        drop(file);
        if old.is_some() {
            // Atomically preserve the old registration without requiring hard-link support.
            // A previous retirement was resolved under the same lock before staging.
            let retired = self.path.join(RETIRED);
            fs::copy(root.join(ACTIVE), &retired)?;
            fs::rename(retired, root.join(RETIRED))?;
        }
        fs::rename(next, root.join(ACTIVE))?;
        self.published = true;
        // Windows may keep an old executable open until an export finishes.
        let _ = clean_retired(root);
        Ok(())
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        // Only a directory newly created for this download can be discarded recursively.
        if !self.published
            && check_root(self.path.parent().unwrap(), false).unwrap_or(false)
            && plain(&self.path, true).unwrap_or(false)
        {
            let _ = fs::remove_dir_all(&self.path);
        }
    }
}

/// Remove only the pair registered by DoubleFish. An interrupted removal is retryable.
pub fn remove() -> io::Result<()> {
    remove_at(&root()?)
}

fn remove_at(root: &Path) -> io::Result<()> {
    if check_root(root, false)? {
        let _lock = lock(root)?;
        clean_retired(root)?;
        if let Some(active) = current(root)? {
            remove_pair(&active.path)?;
            fs::remove_file(root.join(ACTIVE))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::test_support::ScratchFolder;

    fn location() -> (ScratchFolder, PathBuf) {
        let scratch = ScratchFolder::new("managed-ffmpeg");
        let root = scratch.folder_path().canonicalize().unwrap().join("ffmpeg");
        (scratch, root)
    }

    fn ready(root: &Path) -> Stage {
        let stage = Stage::at(root).unwrap();
        for name in TOOLS {
            fs::write(stage.path().join(name), b"binary").unwrap();
        }
        stage
    }

    #[test]
    fn update_and_remove_only_the_registered_pair() {
        let (_scratch, root) = location();
        assert_eq!(directory_at(&root), None);
        remove_at(&root).unwrap();
        assert!(!root.exists());
        ready(&root).activate("9.1").unwrap();
        let first = directory_at(&root).unwrap();
        fs::write(root.join("keep"), b"mine").unwrap();
        let next = ready(&root);
        let second = next.path().to_owned();
        assert_eq!(directory_at(&root).as_deref(), Some(first.as_path()));
        next.activate("9.2").unwrap();
        assert_eq!(current(&root).unwrap().unwrap().version, "9.2");
        assert_eq!(directory_at(&root).as_deref(), Some(second.as_path()));
        assert!(!first.exists());
        remove_at(&root).unwrap();
        remove_at(&root).unwrap();
        assert!(!second.exists());
        assert!(current(&root).unwrap().is_none());
        assert_eq!(fs::read(root.join("keep")).unwrap(), b"mine");
    }

    #[test]
    fn finder_metadata_is_ignored_and_preserved() {
        let (_scratch, root) = location();
        ready(&root).activate("9.1").unwrap();
        let path = directory_at(&root).unwrap();
        fs::write(path.join(FINDER), b"finder").unwrap();
        assert_eq!(directory_at(&root).as_deref(), Some(path.as_path()));
        remove_at(&root).unwrap();
        assert_eq!(fs::read(path.join(FINDER)).unwrap(), b"finder");
        assert!(TOOLS.iter().all(|tool| !path.join(tool).exists()));
        assert!(!root.join(ACTIVE).exists());
    }

    #[test]
    fn interrupted_swap_never_retires_the_active_tools() {
        let (_scratch, root) = location();
        ready(&root).activate("9.1").unwrap();
        let path = directory_at(&root).unwrap();
        fs::copy(root.join(ACTIVE), root.join(RETIRED)).unwrap();
        drop(Stage::at(&root).unwrap());
        assert!(!root.join(RETIRED).exists());
        fs::write(root.join(RETIRED), "../other\n9.1").unwrap();
        assert!(remove_at(&root).is_err());
        assert!(Stage::at(&root).is_err());
        assert_eq!(directory_at(&root), Some(path));
    }

    #[cfg(windows)]
    #[test]
    fn locked_old_tool_is_retried_on_next_install_or_removal() {
        use std::os::windows::fs::OpenOptionsExt;
        for remove in [false, true] {
            let (_scratch, root) = location();
            ready(&root).activate("9.1").unwrap();
            let old = directory_at(&root).unwrap();
            let held = File::options().read(true).share_mode(1).open(old.join(FFMPEG_FILE_NAME)).unwrap();
            ready(&root).activate("9.2").unwrap();
            assert_eq!(registration(&root, RETIRED).unwrap().unwrap().path, old);
            assert_eq!(current(&root).unwrap().unwrap().version, "9.2");
            drop(held);
            if remove {
                remove_at(&root).unwrap();
            } else {
                drop(Stage::at(&root).unwrap());
                assert!(directory_at(&root).is_some());
            }
            assert!(!old.exists());
            assert!(!root.join(RETIRED).exists());
        }
    }

    #[test]
    fn aborted_or_competing_install_keeps_the_current_pair() {
        let (_scratch, root) = location();
        ready(&root).activate("9.1").unwrap();
        let installed = directory_at(&root).unwrap();
        let stage = Stage::at(&root).unwrap();
        let partial = stage.path().to_owned();
        assert!(Stage::at(&root).is_err());
        assert!(remove_at(&root).is_err());
        fs::write(partial.join(FFMPEG_FILE_NAME), b"ffmpeg").unwrap();
        assert!(stage.activate("9.2").is_err());
        assert!(!partial.exists());
        assert!(ready(&root).activate("9.2\nextra").is_err());
        assert_eq!(directory_at(&root), Some(installed));
    }

    #[test]
    fn repair_missing_tool_but_leave_unknown_files_alone() {
        let (_scratch, root) = location();
        ready(&root).activate("9.1").unwrap();
        let path = directory_at(&root).unwrap();
        fs::remove_file(path.join(FFPROBE_FILE_NAME)).unwrap();
        assert_eq!(directory_at(&root), None);
        assert_eq!(current(&root).unwrap().unwrap().version, "9.1");
        ready(&root).activate("9.1").unwrap();
        let repaired = directory_at(&root).unwrap();
        fs::write(repaired.join("other"), b"keep").unwrap();
        assert!(Stage::at(&root).is_err());
        assert!(remove_at(&root).is_err());
        assert!(repaired.join(FFMPEG_FILE_NAME).is_file());
        assert!(repaired.join("other").is_file());
        assert!(directory_at(&root).is_none());
    }

    #[test]
    fn registration_cannot_name_an_arbitrary_folder() {
        let (_scratch, root) = location();
        fs::create_dir(&root).unwrap();
        for text in ["../other\n9.1", "00112233445566778899001122334455\n", &"f".repeat(4096)] {
            fs::write(root.join(ACTIVE), text).unwrap();
            assert!(directory_at(&root).is_none());
            assert!(remove_at(&root).is_err());
            assert!(Stage::at(&root).is_err());
            assert_eq!(fs::read_to_string(root.join(ACTIVE)).unwrap(), text);
        }
    }

    #[test]
    fn linked_installation_is_never_followed() {
        #[cfg(unix)]
        use std::os::unix::fs::symlink as symlink_dir;
        #[cfg(windows)]
        use std::os::windows::fs::symlink_dir;
        let (_scratch, root) = location();
        let real = root.with_file_name("real");
        ready(&real).activate("9.1").unwrap();
        if let Err(e) = symlink_dir(&real, &root) {
            if cfg!(windows) && e.raw_os_error() == Some(1314) {
                println!("Skipped linked folder test: Windows denied symbolic link creation.");
                return;
            }
            panic!("{e}");
        }
        assert_eq!(directory_at(&root), None);
        assert!(remove_at(&root).is_err());
        assert!(Stage::at(&root).is_err());
        assert!(directory_at(&real).is_some());
    }
}
