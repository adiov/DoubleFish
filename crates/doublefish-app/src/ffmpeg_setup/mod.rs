//! Homebrew owns its installations. For DoubleFish-managed copies, trust only
//! archives pinned in this release and activate both verified tools together.

mod homebrew;
mod ui;
mod validate;
mod version;

use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use doublefish_core::ffmpeg::managed;
use sha2::{Digest, Sha256};

pub use ui::{dialog, handle_event, menu, Event, Setup};

const VERSION: &str = "9.1";
const CANCELLED: &str = "FFmpeg installation cancelled.";

struct Archive {
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
    members: &'static [&'static str],
}

// Verify new pins against the publishers' .sha256 files and run the live installer
// test on each platform before changing VERSION. Never follow a "latest" URL.
#[cfg(all(windows, target_arch = "x86_64"))]
const ARCHIVES: &[Archive] = &[Archive {
    url: "https://github.com/GyanD/codexffmpeg/releases/download/9.1/ffmpeg-9.1-full_build.7z",
    bytes: 75_452_955,
    sha256: "1a86f2c8b51b4990ae9a0b0f8bd4f345f5c79389d293ac3fda128a58ec507b16",
    members: &["ffmpeg-9.1-full_build/bin/ffmpeg.exe", "ffmpeg-9.1-full_build/bin/ffprobe.exe"],
}];

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
const ARCHIVES: &[Archive] = &[
    Archive {
        url: "https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1/ffmpeg.zip",
        bytes: 28_623_086,
        sha256: "1f66e9a690a7f1c9e60b012379f8869c11818d1797f45b21dbb2f2564ba61ae1",
        members: &["ffmpeg"],
    },
    Archive {
        url: "https://ffmpeg.martin-riedl.de/download/macos/arm64/1795207104_9.1/ffprobe.zip",
        bytes: 28_541_295,
        sha256: "6ef2df5f575042923a28537ab37adf936f28bf3e7b85de23a1447ed447ec1dbd",
        members: &["ffprobe"],
    },
];

// Other source builds can still select a local FFmpeg installation.
#[cfg(not(any(all(windows, target_arch = "x86_64"), all(target_os = "macos", target_arch = "aarch64"))))]
const ARCHIVES: &[Archive] = &[];

fn total_bytes() -> u64 {
    ARCHIVES.iter().map(|archive| archive.bytes).sum()
}

fn check_cancel(cancel: &AtomicBool) -> Result<(), String> {
    if cancel.load(Ordering::Relaxed) {
        Err(CANCELLED.into())
    } else {
        Ok(())
    }
}

/// Poll outside the UI thread. Always reap children before discarding the stage.
fn run(command: &mut Command, cancel: &AtomicBool, timeout: Duration, mut progress: impl FnMut()) -> Result<(), String> {
    check_cancel(cancel)?;
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    #[cfg(target_os = "macos")]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let name = Path::new(command.get_program()).file_name().unwrap_or_default().to_string_lossy().into_owned();
    let mut child = command.spawn().map_err(|e| format!("Couldn’t start {name}. {e}"))?;
    let start = Instant::now();
    let error = loop {
        if let Err(message) = check_cancel(cancel) {
            break message;
        }
        match child.try_wait() {
            Ok(Some(status)) if status.success() => return Ok(()),
            Ok(Some(status)) => return Err(format!("{name} failed ({status}).")),
            Err(error) => break format!("Couldn’t check {name}. {error}"),
            Ok(None) if start.elapsed() >= timeout => break format!("{name} timed out."),
            Ok(None) => {}
        }
        progress();
        std::thread::sleep(Duration::from_millis(80));
    };
    #[cfg(target_os = "macos")]
    {
        // Homebrew starts subprocesses. Interrupt the isolated group as a
        // terminal would and give the package manager time to release locks.
        let group = format!("-{}", child.id());
        let _ = Command::new("/bin/kill").args(["-INT", &group]).status();
        for _ in 0..30 {
            if matches!(child.try_wait(), Ok(Some(_))) {
                return Err(error);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = Command::new("/bin/kill").args(["-KILL", &group]).status();
    }
    let _ = child.kill();
    let _ = child.wait();
    Err(error)
}

fn system_tool(name: &str) -> Result<Command, String> {
    #[cfg(windows)]
    let path = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .ok_or("Couldn’t find the Windows system folder.")?
        .join("System32")
        .join(format!("{name}.exe"));
    #[cfg(not(windows))]
    let path = PathBuf::from("/usr/bin").join(name);
    let mut command = Command::new(path);
    command.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    Ok(command)
}

fn verify(mut file: impl Read, archive: &Archive, cancel: &AtomicBool) -> Result<(), String> {
    let mut digest = Sha256::new();
    let mut bytes = 0;
    let mut buffer = [0; 64 * 1024];
    loop {
        check_cancel(cancel)?;
        let count = file.read(&mut buffer).map_err(|e| format!("Couldn’t read the download. {e}"))?;
        if count == 0 {
            break;
        }
        bytes += count as u64;
        if bytes > archive.bytes {
            break;
        }
        digest.update(&buffer[..count]);
    }
    if bytes != archive.bytes || format!("{:x}", digest.finalize()) != archive.sha256 {
        return Err("The FFmpeg download failed its SHA-256 check. The file was discarded.".into());
    }
    Ok(())
}

pub(crate) enum Progress {
    Homebrew,
    Download(u64),
    Checking,
    Extracting,
    Testing,
}

fn install(cancel: &AtomicBool, mut report: impl FnMut(Progress)) -> Result<(), String> {
    check_cancel(cancel)?;
    if ARCHIVES.is_empty() {
        return Err("Choose an existing FFmpeg folder on this platform.".into());
    }
    let stage = managed::Stage::new().map_err(|e| format!("Couldn’t prepare the FFmpeg folder. {e}"))?;
    let dir = stage.path();
    let path = dir.join("download");
    let mut received = 0;
    for archive in ARCHIVES {
        let mut curl = system_tool("curl")?;
        curl.args([
            "-q",
            "--fail",
            "--silent",
            "--location",
            "--max-redirs",
            "4",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "1024",
            "--speed-time",
            "30",
            "--max-filesize",
            &archive.bytes.to_string(),
            "--output",
        ])
        .arg(&path)
        .arg(archive.url);
        run(&mut curl, cancel, Duration::from_secs(900), || {
            let bytes = fs::metadata(&path).map_or(0, |meta| meta.len());
            report(Progress::Download(received + bytes.min(archive.bytes)));
        })
        .map_err(|e| format!("Couldn’t download FFmpeg. Check your connection or choose an existing folder. {e}"))?;
        received += archive.bytes;
        report(Progress::Checking);
        verify(File::open(&path).map_err(|e| e.to_string())?, archive, cancel)?;

        // Both platforms ship libarchive's tar. Extract only the pinned members,
        // using a relative archive name even on volumes with a drive letter.
        report(Progress::Extracting);
        let mut tar = system_tool("tar")?;
        tar.current_dir(dir).args(["-xf", "download"]);
        #[cfg(windows)]
        tar.arg("--strip-components=2");
        tar.args(archive.members);
        run(&mut tar, cancel, Duration::from_secs(180), || {})
            .map_err(|e| format!("Couldn’t unpack FFmpeg. {e} Check free space and archive support."))?;
        fs::remove_file(&path).map_err(|e| format!("Couldn’t clear the download. {e}"))?;
        #[cfg(target_os = "macos")]
        for member in archive.members {
            let mut codesign = system_tool("codesign")?;
            codesign.args(["--verify", "--strict"]).arg(dir.join(member));
            run(&mut codesign, cancel, Duration::from_secs(30), || {})
                .map_err(|e| format!("Couldn’t verify the signature of {member}. {e}"))?;
        }
    }
    report(Progress::Testing);
    validate::pair(dir, VERSION, cancel)?;
    check_cancel(cancel)?;
    stage.activate(VERSION).map_err(|e| format!("Couldn’t activate FFmpeg. {e}"))
}

#[cfg(test)]
mod tests;
