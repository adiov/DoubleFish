//! The test executable doubles as the application stub. The parent gives the
//! entire test process a private data folder, keeping real preferences untouched.
#[allow(dead_code)]
mod host;

use doublefish_core::support::user_folders::data_folder;
use host::{Instance, Session};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

fn stub_executable(root: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        let contents = root.join("Stub App.app/Contents");
        fs::create_dir_all(contents.join("MacOS")).unwrap();
        fs::write(
            contents.join("Info.plist"),
            r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><dict>
<key>CFBundleExecutable</key><string>stub</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIdentifier</key><string>org.doublefish.test.stub</string>
</dict></plist>"#,
        )
        .unwrap();
        contents.join("MacOS/stub")
    }
    #[cfg(not(target_os = "macos"))]
    root.join(format!("Stub App{}", env::consts::EXE_SUFFIX))
}

fn location(executable: &Path) {
    let path = executable.to_str().unwrap().replace('\\', "\\\\").replace('"', "\\\"");
    let location = format!(r#"{{"Version":1,"AppPath":"{path}","AppVersion":"test"}}"#);
    fs::write(data_folder().unwrap().join("app-location.json"), location).unwrap();
}

fn check(root: &Path) {
    let folder = data_folder().unwrap();
    assert!(folder.starts_with(root));
    fs::create_dir_all(&folder).unwrap();
    let recording = root.join("a clip with spaces.mov");
    fs::write(&recording, b"recording").unwrap();
    // SAFETY: the linked plugin descriptor is static.
    let plugin = unsafe { doublefish_ofx::OfxGetPlugin(0).as_ref().unwrap() };
    let mut session = Session::new(plugin);
    assert_eq!(session.load(""), 0);
    let mut effect = Instance::new(plugin, "Edit", recording.to_str().unwrap(), 48, 24, 0);
    let missing = root.join("no such executable");
    for absent in [true, false] {
        if !absent {
            location(&missing);
        }
        effect.change("openInApp", 0);
        let status = effect.effect.params["status"].text.to_string_lossy();
        assert!(status.contains("DoubleFish was not found"), "{status}");
    }
    let exe = stub_executable(root);
    fs::copy(env::current_exe().unwrap(), &exe).unwrap();
    #[cfg(target_os = "macos")]
    location(&root.join("Stub App.app"));
    #[cfg(not(target_os = "macos"))]
    location(&exe);
    effect.change("openInApp", 0);
    let deadline = Instant::now() + Duration::from_secs(15);
    let marker = root.join("received");
    while !marker.is_file() {
        assert!(Instant::now() < deadline, "the stub did not receive the recording");
        std::thread::sleep(Duration::from_millis(30));
    }
    assert_eq!(
        fs::read_to_string(marker).unwrap(),
        format!("--open\n{}", recording.display())
    );
}

fn main() {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.first().is_some_and(|s| s == "--open") {
        // The plugin started the copy in the scratch folder. Record exact argument boundaries.
        let exe = env::current_exe().unwrap();
        #[cfg(target_os = "macos")]
        let root = exe.ancestors().nth(4).unwrap();
        #[cfg(not(target_os = "macos"))]
        let root = exe.parent().unwrap();
        fs::write(root.join("receiving"), args.join("\n")).unwrap();
        fs::rename(root.join("receiving"), root.join("received")).unwrap();
        return;
    }
    if args.first().is_some_and(|s| s == "--check-open") {
        check(Path::new(&args[1]));
        return;
    }

    let root = std::env::temp_dir().join(format!("doublefish-ofx-open-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    let status = Command::new(env::current_exe().unwrap())
        .arg("--check-open")
        .arg(&root)
        .env("LOCALAPPDATA", &root)
        .env("HOME", &root)
        .env("XDG_DATA_HOME", &root)
        .status()
        .unwrap();
    // Windows may still have the copied executable open for a moment after the marker appeared.
    let deadline = Instant::now() + Duration::from_secs(5);
    while let Err(error) = fs::remove_dir_all(&root) {
        assert!(Instant::now() < deadline, "could not remove test directory: {error}");
        std::thread::sleep(Duration::from_millis(30));
    }
    assert!(status.success(), "Open in DoubleFish check failed");
}
