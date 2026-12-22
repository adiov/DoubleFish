//! Run only on an explicit request. Homebrew controls the version and prefix.

use super::{run, Command, Duration, Path, Stdio};
use doublefish_core::ffmpeg::ffmpeg_installation;
use std::sync::atomic::AtomicBool;

fn command(brew: &Path) -> Command {
    let mut command = Command::new(brew);
    command
        .args(["install", "ffmpeg"])
        .env("HOMEBREW_NO_INSTALL_UPGRADE", "1")
        .env("HOMEBREW_NO_INSTALLED_DEPENDENTS_CHECK", "1")
        .env("HOMEBREW_NO_INSTALL_CLEANUP", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    command
}

pub(super) fn install(brew: &Path, cancel: &AtomicBool) -> Result<(), String> {
    run(&mut command(brew), cancel, Duration::from_secs(1800), || {})
        .map_err(|e| format!("Homebrew couldn’t install FFmpeg. {e} Run “brew install ffmpeg” in Terminal for details or use the DoubleFish download."))?;
    let tools = ffmpeg_installation::try_locate()
        .ok_or("Homebrew finished but DoubleFish couldn’t find both tools. Choose the folder containing ffmpeg and ffprobe.")?;
    super::validate::external(&tools, cancel).map_err(|e| format!("Homebrew finished but the tools failed verification. {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_only_ffmpeg_without_upgrading_an_existing_formula() {
        let brew = Path::new("/opt/homebrew/bin/brew");
        let cmd = command(brew);
        assert_eq!(cmd.get_program(), brew);
        assert!(cmd.get_args().eq(["install", "ffmpeg"].map(std::ffi::OsStr::new)));
        assert!(cmd.get_envs().any(|(key, value)| key == "HOMEBREW_NO_INSTALL_UPGRADE" && value == Some("1".as_ref())));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn failed_brew_offers_manual_recovery() {
        let error = install(Path::new("/usr/bin/false"), &AtomicBool::new(false)).unwrap_err();
        assert!(error.contains("brew install ffmpeg"));
        assert!(error.contains("DoubleFish download"));
    }
}
