//! Read the application registration written by the desktop app on normal startup.
//! A recording and its adjacent link never select the application to launch.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use crate::support::user_folders;

/// Name of the registration in DoubleFish's default per-user data folder.
pub const FILE_NAME: &str = "app-location.json";
const MAX_BYTES: u64 = 128 * 1024;

/// The registered absolute executable or macOS app bundle path, if the file is valid.
pub fn application_path() -> Option<PathBuf> {
    read_registration(&user_folders::data_folder()?.join(FILE_NAME))
}

fn read_registration(path: &Path) -> Option<PathBuf> {
    let metadata = path.symlink_metadata().ok()?;
    if !metadata.is_file() || metadata.len() > MAX_BYTES {
        return None;
    }
    // Keep the bound even if another process replaces or grows the file during the read.
    let mut bytes = Vec::new();
    File::open(path).ok()?.take(MAX_BYTES + 1).read_to_end(&mut bytes).ok()?;
    if bytes.len() as u64 > MAX_BYTES {
        return None;
    }
    let document: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
    if document["Version"].as_u64() != Some(1) || document["AppVersion"].as_str()?.trim().is_empty() {
        return None;
    }
    let text = document["AppPath"].as_str()?;
    let app = Path::new(text);
    (app.is_absolute() && !text.contains('\0')).then(|| app.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::support::test_support::ScratchFolder;
    use serde_json::json;
    use std::fs;

    #[test]
    fn registration_requires_an_absolute_path_and_supported_version() {
        let folder = ScratchFolder::new("app-location");
        let file = folder.path_of(FILE_NAME);
        assert_eq!(read_registration(&file), None);
        let app = folder.path_of("Sample app ämme.exe");
        let valid = json!({"Version": 1, "AppPath": app, "AppVersion": "1.0.0"});
        fs::write(&file, valid.to_string()).unwrap();
        assert_eq!(read_registration(&file).as_deref(), Some(app.as_path()));

        for (key, value) in [
            ("Version", json!(2)),
            ("Version", json!("1")),
            ("AppPath", json!("relative.exe")),
            ("AppPath", json!(format!("{}\0suffix", app.display()))),
            ("AppVersion", json!(null)),
        ] {
            let mut invalid = valid.clone();
            invalid[key] = value;
            fs::write(&file, invalid.to_string()).unwrap();
            assert_eq!(read_registration(&file), None, "{key}");
        }
        let mut oversized = valid.to_string().into_bytes();
        oversized.resize(MAX_BYTES as usize + 1, b' ');
        fs::write(&file, oversized).unwrap();
        assert_eq!(read_registration(&file), None);
        fs::write(&file, b"{").unwrap();
        assert_eq!(read_registration(&file), None);
    }
}
