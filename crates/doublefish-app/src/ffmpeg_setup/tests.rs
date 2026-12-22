use super::*;
use crate::app::AppState;
use crate::jobs::AppEvent;
use doublefish_core::api::FFmpegSource;
use doublefish_core::ffmpeg::ffmpeg_installation;
use eframe::egui;

pub(super) fn labels(draw: impl FnMut(&mut egui::Ui)) -> Vec<String> {
    let output = egui::Context::default().run_ui(Default::default(), draw);
    output
        .shapes
        .into_iter()
        .filter_map(|s| match s.shape {
            egui::Shape::Text(text) => Some(text.galley.text().to_owned()),
            _ => None,
        })
        .collect()
}

/// Run against the host installation, including a Finder-like PATH on macOS.
#[test]
#[ignore = "requires an external FFmpeg installation"]
fn external_installation() {
    let tools = ffmpeg_installation::locate().unwrap();
    assert_ne!(tools.source, FFmpegSource::Managed);
    let mut state = AppState::new(None, Default::default());
    state.ffmpeg_setup.prompt_if_missing();
    assert!(!state.ffmpeg_setup.visible());
    assert_eq!(labels(|ui| menu(ui, &mut state, Some(&tools))), ["FFmpeg installed", "Externally managed"]);
    let start = Instant::now();
    let version = loop {
        let result = state.jobs.drain().into_iter().find_map(|event| match event {
            AppEvent::FFmpegSetup(event @ Event::Version { .. }) => Some(event),
            _ => None,
        });
        if let Some(event) = result {
            let Event::Version { version: Some(version), .. } = &event else { panic!("no FFmpeg version") };
            let version = version.clone();
            handle_event(&mut state, event);
            break version;
        }
        assert!(start.elapsed() < Duration::from_secs(5), "no version event");
        std::thread::sleep(Duration::from_millis(10));
    };
    let rendered = labels(|ui| menu(ui, &mut state, Some(&tools)));
    assert_eq!(rendered, [format!("FFmpeg {version} installed"), "Externally managed".into()]);
    println!("{} ({})", rendered.join(" / "), tools.ffmpeg_path);
    #[cfg(target_os = "macos")]
    {
        // Stand in for a successful brew invocation without changing any packages.
        assert!(ffmpeg_installation::homebrew().is_some());
        homebrew::install(Path::new("/usr/bin/true"), &AtomicBool::new(false)).unwrap();
    }
}

#[test]
fn rejects_truncated_modified_oversized_and_cancelled_downloads() {
    let archive =
        Archive { url: "", bytes: 3, sha256: "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", members: &[] };
    let cancel = AtomicBool::new(false);
    verify(&b"abc"[..], &archive, &cancel).unwrap();
    for data in ["ab", "abd", "abcd"] {
        assert!(verify(data.as_bytes(), &archive, &cancel).unwrap_err().contains("SHA-256"));
    }
    cancel.store(true, Ordering::Relaxed);
    assert_eq!(verify(&b"abc"[..], &archive, &cancel).unwrap_err(), CANCELLED);
    assert_eq!(install(&cancel, |_| panic!()).unwrap_err(), CANCELLED);
}

/// Run explicitly for a new pin. Use a child process so no other tests (or the
/// user's preferences, downloaded tools and PATH) see the temporary profile.
#[test]
#[ignore = "downloads the pinned FFmpeg release from its publisher"]
fn live_install() {
    const PROFILE: &str = "DOUBLEFISH_TEST_FFMPEG_PROFILE";
    let Some(temp) = std::env::var_os(PROFILE) else {
        let parent = std::env::temp_dir();
        let temp = parent.join(format!("DoubleFish FFmpeg test {}", std::process::id()));
        fs::create_dir(&temp).unwrap();
        #[cfg(target_os = "macos")]
        fs::create_dir_all(temp.join("Library/Application Support")).unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "ffmpeg_setup::tests::live_install", "--nocapture"])
            .env(PROFILE, &temp)
            .env(if cfg!(windows) { "LOCALAPPDATA" } else { "HOME" }, &temp)
            .env_remove("DOUBLEFISH_FFMPEG_DIR")
            .status();
        fs::remove_dir_all(&temp).unwrap();
        assert!(status.unwrap().success());
        return;
    };
    let root = managed::root().unwrap();
    assert!(root.starts_with(temp) && !root.exists());
    let cancel = AtomicBool::new(false);
    install(&cancel, |_| {}).unwrap();
    let tools = ffmpeg_installation::locate().unwrap();
    assert_eq!(tools.source, FFmpegSource::Managed);
    assert!(Path::new(&tools.ffmpeg_path).starts_with(&root));
    assert_eq!(managed::installed_version().as_deref(), Some(VERSION));
    let mut state = AppState::new(None, Default::default());
    assert_eq!(
        labels(|ui| menu(ui, &mut state, Some(&tools))),
        [
            format!("FFmpeg {VERSION} installed"),
            "Managed by DoubleFish".into(),
            "Check for updates".into(),
            "Reinstall…".into(),
            "Remove downloaded FFmpeg…".into(),
        ]
    );
    let mut external = tools.clone();
    external.source = FFmpegSource::ExplicitDirectory;
    assert_eq!(labels(|ui| menu(ui, &mut state, Some(&external))), ["FFmpeg installed", "Externally managed"]);
    // Cancel a second download in flight and keep the first pair intact.
    let result = install(&cancel, |progress| {
        if matches!(progress, Progress::Download(_)) {
            cancel.store(true, Ordering::Relaxed);
        }
    });
    assert!(result.is_err());
    assert!(cancel.load(Ordering::Relaxed));
    assert_eq!(ffmpeg_installation::locate().unwrap(), tools);
    // A successful same-version reinstall replaces both paths together.
    cancel.store(false, Ordering::Relaxed);
    install(&cancel, |_| {}).unwrap();
    let replaced = ffmpeg_installation::locate().unwrap();
    assert_eq!(replaced.source, FFmpegSource::Managed);
    assert_ne!(replaced, tools);
    assert!(!Path::new(&tools.ffmpeg_path).exists());
    assert!(!Path::new(&tools.ffprobe_path).exists());
    managed::remove().unwrap();
    assert!(managed::installed_version().is_none());
    assert!(!Path::new(&replaced.ffmpeg_path).exists());
    assert!(!Path::new(&replaced.ffprobe_path).exists());
}
