//! Where DoubleFish keeps its per-user files: the one place that decides it for every module.
//!
//! The C# uses `Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData)` plus a
//! `DoubleFish` folder for everything. That is right on Windows; on macOS the proper places are
//! `~/Library/Caches` for files that can be made again and `~/Library/Application Support` for
//! files that cannot.

use std::path::PathBuf;

/// The name of the product's folder inside the per-user locations.
pub const PRODUCT_FOLDER_NAME: &str = "DoubleFish";

/// The per-user folder for files that can be made again (generated LUT files, corrected tables):
/// `%LOCALAPPDATA%\DoubleFish` on Windows, `~/Library/Caches/DoubleFish` on macOS,
/// `$XDG_CACHE_HOME/DoubleFish` or `~/.cache/DoubleFish` elsewhere.
///
/// `None` when the system does not say where the user's folders are (.NET returns an empty
/// string from `GetFolderPath` then); the callers fall back as the C# does.
pub fn cache_folder() -> Option<PathBuf> {
    cache_root().map(|root| root.join(PRODUCT_FOLDER_NAME))
}

/// The per-user folder for files that must be kept (settings, files the user installed):
/// `%LOCALAPPDATA%\DoubleFish` on Windows, `~/Library/Application Support/DoubleFish` on macOS,
/// `$XDG_DATA_HOME/DoubleFish` or `~/.local/share/DoubleFish` elsewhere.
///
/// `None` when the system does not say where the user's folders are.
pub fn data_folder() -> Option<PathBuf> {
    data_root().map(|root| root.join(PRODUCT_FOLDER_NAME))
}

#[cfg(windows)]
fn cache_root() -> Option<PathBuf> {
    environment_folder("LOCALAPPDATA")
}

#[cfg(windows)]
fn data_root() -> Option<PathBuf> {
    environment_folder("LOCALAPPDATA")
}

#[cfg(target_os = "macos")]
fn cache_root() -> Option<PathBuf> {
    environment_folder("HOME").map(|home| home.join("Library").join("Caches"))
}

#[cfg(target_os = "macos")]
fn data_root() -> Option<PathBuf> {
    environment_folder("HOME").map(|home| home.join("Library").join("Application Support"))
}

#[cfg(not(any(windows, target_os = "macos")))]
fn cache_root() -> Option<PathBuf> {
    environment_folder("XDG_CACHE_HOME").or_else(|| environment_folder("HOME").map(|home| home.join(".cache")))
}

#[cfg(not(any(windows, target_os = "macos")))]
fn data_root() -> Option<PathBuf> {
    environment_folder("XDG_DATA_HOME")
        .or_else(|| environment_folder("HOME").map(|home| home.join(".local").join("share")))
}

/// The absolute folder an environment variable names, or `None` when it is not set, empty or relative.
fn environment_folder(variable: &str) -> Option<PathBuf> {
    let value = std::env::var_os(variable)?;
    if value.is_empty() {
        return None;
    }

    let path = PathBuf::from(value);
    path.is_absolute().then_some(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folders_end_with_the_product_name() {
        for folder in [cache_folder(), data_folder()].into_iter().flatten() {
            assert!(folder.is_absolute());
            assert_eq!(Some(std::ffi::OsStr::new(PRODUCT_FOLDER_NAME)), folder.file_name());
        }
    }

    #[cfg(windows)]
    #[test]
    fn windows_uses_the_local_application_data_folder() {
        let local = std::env::var_os("LOCALAPPDATA").expect("LOCALAPPDATA is set on Windows");
        assert_eq!(Some(PathBuf::from(local).join("DoubleFish")), cache_folder());
        assert_eq!(cache_folder(), data_folder());
    }
}
