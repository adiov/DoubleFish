//! The few things that differ between Windows and macOS: opening a file with its application
//! and showing it in the file manager (`MainWindow.OpenExportResult`).

use std::process::Command;

/// Opens `path` with its application, or shows it selected in Explorer / Finder when `reveal`.
#[cfg(windows)]
pub fn open_path(path: &str, reveal: bool) -> std::io::Result<()> {
    use std::os::windows::process::CommandExt;
    let explorer = std::env::var_os("WINDIR")
        .map(|windows| std::path::PathBuf::from(windows).join("explorer.exe"))
        .unwrap_or_else(|| "explorer.exe".into());
    let mut command = Command::new(explorer);
    if reveal {
        // Explorer parses its own command line: the path is quoted as one argument after "/select,".
        command.raw_arg(format!("/select,\"{path}\""));
    } else {
        command.arg(path);
    }
    command.spawn().map(drop)
}

#[cfg(not(windows))]
pub fn open_path(path: &str, reveal: bool) -> std::io::Result<()> {
    let mut command = Command::new("open");
    if reveal {
        command.arg("-R");
    }
    command.arg(path).spawn().map(drop)
}
