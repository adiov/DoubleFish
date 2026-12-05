//! Port of src/DoubleFish.Core/Color/LutCache.cs.
//!
//! Stores generated LUT text as files in a cache folder, so FFmpeg can be given a path.
//!
//! STALENESS: the file name contains a hash of the file's own content. If a later version of the
//! engine changes any formula or constant, the generated text differs, so its hash and therefore
//! its file name differ, and the old file is simply never looked at again. Nobody has to remember
//! to bump a version number.
//!
//! CONCURRENCY: two processes (or threads) may ask for the same LUT at the same moment. Each
//! writes its own uniquely named temporary file and then renames it to the final name. A rename
//! within one folder is atomic, so a reader can never see a half-written LUT under the final
//! name, and since both writers produce identical bytes it does not matter who wins.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};

use super::cube_lut::throw_if_null_or_white_space;
use super::cube_lut_writer::to_ascii_bytes;
use super::{Error, Result};
use crate::support::{dotnet_path, user_folders};

/// Hex digits of the SHA-256 content hash kept in the file name. 16 digits = 64 bits, ample to
/// tell engine versions apart.
const HASH_HEX_DIGITS_IN_FILE_NAME: usize = 16;

/// The default cache folder: `%LOCALAPPDATA%\DoubleFish\luts` on Windows (per user, not roamed,
/// safe to delete at any time), the `luts` folder of `user_folders::cache_folder` elsewhere.
/// Falls back to the temp folder on systems where the per-user folder is not defined.
pub(crate) fn default_directory() -> String {
    let root = user_folders::cache_folder()
        .unwrap_or_else(|| std::env::temp_dir().join(user_folders::PRODUCT_FOLDER_NAME));
    root.join("luts").to_string_lossy().into_owned()
}

/// Works out the cache file path for some LUT text, without touching the disk:
/// `{directory}\{stem}-{content hash}.cube`
///
/// # Errors
/// [`Error::Argument`] for an empty folder or stem, or a folder that is no usable path.
pub(crate) fn get_file_path(cache_directory: &str, file_name_stem: &str, cube_text: &str) -> Result<String> {
    get_file_path_of_content(cache_directory, file_name_stem, &to_ascii_bytes(cube_text))
}

fn get_file_path_of_content(cache_directory: &str, file_name_stem: &str, content: &[u8]) -> Result<String> {
    throw_if_null_or_white_space(cache_directory, "cacheDirectory")?;
    throw_if_null_or_white_space(file_name_stem, "fileNameStem")?;

    let hash = Sha256::digest(content);
    let hash_hex: String = hash.iter().take(HASH_HEX_DIGITS_IN_FILE_NAME / 2).map(|byte| format!("{byte:02x}")).collect();
    let full_directory = dotnet_path::get_full_path(cache_directory).map_err(Error::Argument)?;
    Ok(combine(&full_directory, &format!("{file_name_stem}-{hash_hex}.cube")))
}

/// Makes sure the cache holds a file with exactly this text and returns its full path. Creates
/// the folder if needed. Does nothing but a file size check when the file is already there.
///
/// `cache_directory`: folder for cached LUTs. `file_name_stem`: readable start of the file name,
/// e.g. "clog3-bt709-to-rec709-33". `cube_text`: the complete .cube text (ASCII).
///
/// # Errors
/// [`Error::Io`] when the folder or file could not be written.
pub(crate) fn get_or_create_file(cache_directory: &str, file_name_stem: &str, cube_text: &str) -> Result<String> {
    let content = to_ascii_bytes(cube_text);
    let final_path = get_file_path_of_content(cache_directory, file_name_stem, &content)?;

    if is_complete_file(&final_path, content.len() as u64) {
        return Ok(final_path);
    }

    if let Some(directory) = dotnet_path::get_directory_name(&final_path) {
        std::fs::create_dir_all(directory)?;
    }

    let temporary_path = format!("{final_path}.{}.tmp", new_unique_name());
    let result = write_and_move(&temporary_path, &final_path, &content);

    // Normally a no-op: the move has consumed the temporary file. A stray temporary file in a
    // cache folder is harmless.
    let _ = std::fs::remove_file(&temporary_path);

    result.map(|()| final_path)
}

fn write_and_move(temporary_path: &str, final_path: &str, content: &[u8]) -> Result<()> {
    std::fs::write(temporary_path, content)?;

    // Renaming over an existing file also repairs a damaged file left under the final name.
    if let Err(move_error) = std::fs::rename(temporary_path, final_path) {
        // Lost a race: another writer put the (identical) file there first and it may already be
        // open in FFmpeg. That file is as good as ours. Anything else is a real error.
        if !is_complete_file(final_path, content.len() as u64) {
            return Err(Error::Io(move_error));
        }
    }

    Ok(())
}

/// True when the file exists and has the expected length. The name already pins down the content
/// (hash), so the length check is only there to catch a file that was truncated by something
/// outside our control.
fn is_complete_file(path: &str, expected_length_bytes: u64) -> bool {
    std::fs::metadata(path).is_ok_and(|file| file.is_file() && file.len() == expected_length_bytes)
}

/// `Path.Combine(directory, fileName)`.
fn combine(directory: &str, file_name: &str) -> String {
    if Path::new(file_name).has_root() || Path::new(file_name).is_absolute() {
        return file_name.to_string();
    }

    let ends_with_separator = directory.ends_with('/') || (cfg!(windows) && directory.ends_with(['\\', ':']));
    if directory.is_empty() || ends_with_separator {
        format!("{directory}{file_name}")
    } else {
        format!("{directory}{}{file_name}", std::path::MAIN_SEPARATOR)
    }
}

/// Stands in for `Guid.NewGuid().ToString("N")`: 32 hex digits that no other writer uses, in
/// this process or another.
fn new_unique_name() -> String {
    use std::hash::{BuildHasher, Hasher};

    static COUNTER: AtomicU64 = AtomicU64::new(0);

    // The keys of a new RandomState come from the system's random numbers.
    let random = std::collections::hash_map::RandomState::new().build_hasher().finish();
    let nanoseconds = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos() as u64);
    let count = COUNTER.fetch_add(1, Ordering::Relaxed);
    let second = nanoseconds ^ u64::from(std::process::id()).rotate_left(40) ^ count.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    format!("{random:016x}{second:016x}")
}
