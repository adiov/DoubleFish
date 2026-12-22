//! Open in DoubleFish is an explicit button action. Only the desktop application's
//! registration supplies the program name, and the recording is one literal argument.

use std::path::Path;
use std::process::{Command, Stdio};

use doublefish_core::link::app_location;

const NOT_FOUND: &str = "DoubleFish was not found. Start DoubleFish once, then try again.";

fn command(app: &Path, recording: &Path) -> Option<Command> {
    if !app.is_absolute() {
        return None;
    }
    // Command can use a shell for batch files on Windows. The desktop app is a native executable.
    #[cfg(windows)]
    if !app.extension()?.to_str()?.eq_ignore_ascii_case("exe") {
        return None;
    }
    let mut command = if app.is_file() {
        Command::new(app)
    } else {
        #[cfg(target_os = "macos")]
        {
            if app.extension()? != "app"
                || !app.join("Contents/Info.plist").is_file()
                || !app
                    .join("Contents/MacOS")
                    .read_dir()
                    .ok()?
                    .flatten()
                    .any(|entry| entry.path().is_file())
            {
                return None;
            }
            let mut open = Command::new("/usr/bin/open");
            open.args(["-n", "-a"]).arg(app).arg("--args");
            open
        }
        #[cfg(not(target_os = "macos"))]
        return None;
    };
    command.arg("--open").arg(recording);
    Some(command)
}

/// Start the registered app without waiting for it or inheriting Resolve's streams.
pub(crate) fn open(recording: &Path) -> Result<(), String> {
    let app = app_location::application_path().ok_or(NOT_FOUND)?;
    let mut command = command(&app, recording).ok_or(NOT_FOUND)?;
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    #[cfg(target_os = "macos")]
    if command.get_program() == Path::new("/usr/bin/open") {
        // Without -W, open exits as soon as Launch Services dispatches the app.
        // Reap the helper and report any failure without waiting for DoubleFish.
        let status = command.status().map_err(launch_error)?;
        return if status.success() {
            Ok(())
        } else {
            Err(format!("DoubleFish could not be started. {status}"))
        };
    }
    command.spawn().map(drop).map_err(launch_error)
}

fn launch_error(error: std::io::Error) -> String {
    if error.kind() == std::io::ErrorKind::NotFound {
        NOT_FOUND.to_owned()
    } else {
        format!("DoubleFish could not be started. {error}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn recording_is_one_literal_argument() {
        let program = std::env::current_exe().unwrap();
        let recording = program.with_file_name("test & pattern (1).mp4");
        let launch = command(&program, &recording).unwrap();
        assert_eq!(launch.get_program(), program.as_os_str());
        assert_eq!(
            launch.get_args().collect::<Vec<_>>(),
            [OsStr::new("--open"), recording.as_os_str()]
        );
        assert!(command(Path::new("relative.exe"), &recording).is_none());
        assert!(command(program.parent().unwrap(), &recording).is_none());
    }
}
