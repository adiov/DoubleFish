//! The parts of `System.IO.Path` the engine uses, on paths kept as text (as the C# keeps them).
//!
//! Like .NET, what counts as a directory separator depends on the platform: `\` and `/` on
//! Windows, only `/` elsewhere.

use std::path::{Component, Path, PathBuf};

fn is_directory_separator(character: char) -> bool {
    character == '/' || (cfg!(windows) && character == '\\')
}

/// Length of a leading drive designator such as `C:` (Windows only), which ends a file name search.
fn drive_prefix_length(path: &str) -> usize {
    let bytes = path.as_bytes();
    if cfg!(windows) && bytes.len() >= 2 && bytes[1] == b':' && bytes[0].is_ascii_alphabetic() { 2 } else { 0 }
}

/// `Path.GetExtension`: the extension with its leading dot (".mp4"), or an empty string when the
/// file name has none or ends in a dot.
pub fn get_extension(path: &str) -> &str {
    for (index, character) in path.char_indices().rev() {
        if character == '.' {
            return if index + 1 == path.len() { "" } else { &path[index..] };
        }

        if is_directory_separator(character) {
            break;
        }
    }

    ""
}

/// `Path.GetFileName`: everything after the last directory separator (or drive designator).
pub fn get_file_name(path: &str) -> &str {
    let root = drive_prefix_length(path);
    match path.char_indices().rev().find(|(index, character)| *index >= root && is_directory_separator(*character)) {
        Some((index, separator)) => &path[index + separator.len_utf8()..],
        None => &path[root..],
    }
}

/// `Path.GetFullPath`: the absolute form of a path with `.` and `..` resolved, without touching
/// the disk. The error is the message of the `ArgumentException` that .NET throws.
pub fn get_full_path(path: &str) -> Result<String, String> {
    if path.is_empty() {
        return Err("The path is empty. (Parameter 'path')".to_string());
    }

    if path.contains('\0') {
        return Err("Null character in path. (Parameter 'path')".to_string());
    }

    let absolute = std::path::absolute(path).map_err(|error| error.to_string())?;

    // On Windows the system call behind `absolute` already resolves `.` and `..`, as .NET's does.
    // Elsewhere .NET resolves them itself, and `absolute` leaves `..` in place.
    let resolved = if cfg!(windows) { absolute } else { resolve_dots(&absolute) };
    Ok(resolved.to_string_lossy().into_owned())
}

fn resolve_dots(path: &Path) -> PathBuf {
    let mut resolved = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            other => resolved.push(other.as_os_str()),
        }
    }

    resolved
}

/// `Path.GetDirectoryName` for a full path: the folder that holds it, or `None` for a root.
pub fn get_directory_name(full_path: &str) -> Option<String> {
    Path::new(full_path).parent().map(|parent| parent.to_string_lossy().into_owned())
}

/// `File.Exists`: true for an existing file, false for a folder, a missing path or an unusable one.
pub fn file_exists(path: &str) -> bool {
    !path.contains('\0') && Path::new(path).is_file()
}

/// `Directory.Exists`.
pub fn directory_exists(path: &str) -> bool {
    !path.contains('\0') && Path::new(path).is_dir()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extension_is_taken_from_the_file_name_only() {
        assert_eq!(".MP4", get_extension("x.MP4"));
        assert_eq!("", get_extension("x."));
        assert_eq!(".glsl", get_extension(".glsl"));
        assert_eq!("", get_extension("folder.b/c"));
        assert_eq!(".mp4", get_extension("out/bad\0name.mp4"));
        assert_eq!("", get_extension(""));
    }

    #[test]
    fn file_name_is_what_follows_the_last_separator() {
        assert_eq!("b.mp4", get_file_name("a/b.mp4"));
        assert_eq!("b.mp4", get_file_name("b.mp4"));
        assert_eq!("", get_file_name("a/"));
    }

    #[cfg(windows)]
    #[test]
    fn windows_paths_follow_dotnet_on_windows() {
        assert_eq!("", get_extension(r"C:\a.b\c"));
        assert_eq!("c.CRM", get_file_name(r"C:\a\c.CRM"));
        assert_eq!("c.CRM", get_file_name("C:c.CRM"));
        assert_eq!(Ok(r"C:\b\c.mp4".to_string()), get_full_path(r"C:\a\..\b\.\c.mp4"));
        assert_eq!(Ok(r"C:\a\b.mp4".to_string()), get_full_path(r"C:\a\b.mp4. "));
        assert_eq!(Some(r"C:\a".to_string()), get_directory_name(r"C:\a\b.mp4"));
        assert_eq!(None, get_directory_name(r"C:\"));
    }

    #[test]
    fn full_path_refuses_what_dotnet_refuses() {
        assert_eq!(Err("Null character in path. (Parameter 'path')".to_string()), get_full_path("out/bad\0name.mp4"));
        assert_eq!(Err("The path is empty. (Parameter 'path')".to_string()), get_full_path(""));
    }
}
