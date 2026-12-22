use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use doublefish_core::api::{FFmpegSource, FFmpegToolPaths};
use doublefish_core::ffmpeg::{ffmpeg_installation, managed};
use eframe::egui;

use super::{install, total_bytes, Progress, VERSION};
use crate::app::AppState;
use crate::jobs::AppEvent;
use crate::ui::{primary_button, ACCENT, MUTED};

pub enum Event {
    Version { path: String, version: Option<String> },
    Progress(Progress),
    Finished(Result<Outcome, String>),
}

pub enum Outcome {
    Detected,
    Homebrew,
    Downloaded,
}

enum Dialog {
    Install(Option<PathBuf>),
    Remove,
    Running(Progress, Arc<AtomicBool>),
    Current(String),
}

struct ExternalVersion {
    path: String,
    started: Instant,
    version: Option<String>,
}

#[derive(Default)]
pub struct Setup {
    dialog: Option<Dialog>,
    external: Option<ExternalVersion>,
    prefer_download: bool,
    error: Option<String>,
    pending_open: Option<Vec<String>>,
    close_after_cancel: bool,
}

impl Setup {
    pub fn prompt_if_missing(&mut self) {
        if !super::ARCHIVES.is_empty() && ffmpeg_installation::try_locate().is_none() {
            self.dialog = Some(Dialog::Install(ffmpeg_installation::homebrew()));
        }
    }

    pub fn visible(&self) -> bool {
        self.dialog.is_some()
    }

    pub fn defer_open(&mut self, paths: Vec<String>) {
        self.pending_open = Some(paths);
    }

    pub fn waiting_to_open(&self) -> bool {
        self.pending_open.is_some()
    }

    /// Keep the window alive until the worker has reaped its child and discarded
    /// its private staging directory. Then retry the normal close checks.
    pub fn cancel_on_close(&mut self) -> bool {
        if let Some(Dialog::Running(_, cancel)) = &self.dialog {
            cancel.store(true, Ordering::Relaxed);
            self.close_after_cancel = true;
            return true;
        }
        false
    }
}

fn dismiss(state: &mut AppState) {
    let setup = std::mem::take(&mut state.ffmpeg_setup);
    if let Some(paths) = setup.pending_open {
        if paths.is_empty() {
            state.restore_last_folder();
        } else {
            state.open_paths(paths);
        }
    }
}

// A package manager may have finished while the prompt was open, or left
// broken launchers behind. Only a working pair can satisfy the request.
fn use_existing(tools: &FFmpegToolPaths, brew: bool, cancel: &AtomicBool) -> Result<bool, String> {
    if !brew && tools.source == FFmpegSource::Managed {
        return Ok(false); // The user requested an update or reinstall.
    }
    match super::validate::external(tools, cancel) {
        Ok(()) => Ok(true),
        // A private download takes precedence over PATH without touching it.
        Err(_) if !brew && tools.source == FFmpegSource::SystemPath => Ok(false),
        Err(error) => Err(error),
    }
}

fn start(state: &mut AppState, brew: Option<PathBuf>) {
    state.pause_playback();
    let initial = if brew.is_some() { Progress::Homebrew } else { Progress::Download(0) };
    let cancel = Arc::new(AtomicBool::new(false));
    let token = cancel.clone();
    let emitter = state.jobs.emitter.clone();
    let worker = std::thread::Builder::new().name("doublefish-ffmpeg-setup".into()).spawn(move || {
        let setup = || {
            if let Some(tools) = ffmpeg_installation::try_locate() {
                if use_existing(&tools, brew.is_some(), &token)? {
                    return Ok(Outcome::Detected);
                }
            }
            if let Some(path) = brew {
                super::homebrew::install(&path, &token)?;
                Ok(Outcome::Homebrew)
            } else {
                install(&token, |progress| emitter.emit(AppEvent::FFmpegSetup(Event::Progress(progress))))?;
                Ok(Outcome::Downloaded)
            }
        };
        emitter.emit(AppEvent::FFmpegSetup(Event::Finished(setup())));
    });
    match worker {
        Ok(_) => {
            state.ffmpeg_setup.error = None;
            state.ffmpeg_setup.dialog = Some(Dialog::Running(initial, cancel));
        }
        Err(e) => state.ffmpeg_setup.error = Some(format!("Couldn’t start the installation. {e}")),
    }
}

pub fn handle_event(state: &mut AppState, event: Event) {
    let setup = &mut state.ffmpeg_setup;
    match (event, &mut setup.dialog) {
        (Event::Version { path, version }, _) => {
            if let Some(cached) = setup.external.as_mut().filter(|cached| cached.path == path) {
                cached.version = version;
            }
        }
        (Event::Progress(next), Some(Dialog::Running(progress, _))) => *progress = next,
        (Event::Finished(_), Some(Dialog::Running(..))) if setup.close_after_cancel => {
            setup.dialog = None;
            state.jobs.emitter.request_window_close();
        }
        (Event::Finished(Err(error)), Some(Dialog::Running(progress, cancel))) => {
            setup.error = Some(if cancel.load(Ordering::Relaxed) { super::CANCELLED.into() } else { error });
            let offer_brew = matches!(progress, Progress::Homebrew) || setup.prefer_download;
            setup.dialog = Some(Dialog::Install(if offer_brew { ffmpeg_installation::homebrew() } else { None }));
        }
        (Event::Finished(Ok(outcome @ (Outcome::Homebrew | Outcome::Detected))), Some(Dialog::Running(..))) => {
            state.set_status(if matches!(outcome, Outcome::Homebrew) {
                "FFmpeg is ready. Homebrew manages updates and removal."
            } else {
                "FFmpeg is already installed. Using the detected copy."
            });
            state.ffmpeg_changed();
            dismiss(state);
        }
        (Event::Finished(Ok(Outcome::Downloaded)), Some(Dialog::Running(..))) => {
            let active = ffmpeg_installation::try_locate().is_some_and(|tools| tools.source == FFmpegSource::Managed);
            state.set_status(if active {
                format!("FFmpeg {VERSION} is installed and ready.")
            } else {
                format!("FFmpeg {VERSION} installed. Your existing FFmpeg selection still takes priority.")
            });
            if active {
                state.ffmpeg_changed();
            }
            dismiss(state);
        }
        _ => {}
    }
}

// Probe once when the menu opens. A timed refresh also picks up upgrades
// behind the same package-manager launcher without blocking the UI thread.
fn external_version<'a>(state: &'a mut AppState, path: &str) -> Option<&'a str> {
    let cached = &mut state.ffmpeg_setup.external;
    if cached.as_ref().is_none_or(|v| v.path != path || v.started.elapsed() >= Duration::from_secs(60)) {
        let version = cached.take().filter(|v| v.path == path).and_then(|v| v.version);
        *cached = Some(ExternalVersion { path: path.into(), started: Instant::now(), version });
        let path = path.to_owned();
        state.jobs.emitter.spawn("ffmpeg-version", move |emitter| {
            let version = super::version::detect(&path);
            emitter.emit(AppEvent::FFmpegSetup(Event::Version { path, version }));
        });
    }
    cached.as_ref()?.version.as_deref()
}

pub fn menu(ui: &mut egui::Ui, state: &mut AppState, tools: Option<&FFmpegToolPaths>) {
    ui.separator();
    // Only the active pair determines ownership. An inactive managed copy
    // must not expose management actions beside an external installation.
    if let Some(external) = tools.filter(|tools| tools.source != FFmpegSource::Managed) {
        let label = external_version(state, &external.ffmpeg_path)
            .map_or_else(|| "FFmpeg installed".to_owned(), |v| format!("FFmpeg {v} installed"));
        ui.label(label).on_hover_text(&external.ffmpeg_path);
        ui.colored_label(MUTED, "Externally managed")
            .on_hover_text("Use the original installer or package manager to update or remove FFmpeg.");
        return;
    }
    state.ffmpeg_setup.external = None;
    let installed = managed::installed_version();
    let dialog = if let (Some(_), Some(version)) = (tools, installed.as_ref()) {
        ui.label(format!("FFmpeg {version} installed"));
        ui.colored_label(MUTED, "Managed by DoubleFish");
        if ui.button("Check for updates").clicked() {
            Some(if newer(VERSION, version) { Dialog::Install(None) } else { Dialog::Current(version.clone()) })
        } else if ui.button("Reinstall…").clicked() {
            Some(Dialog::Install(None))
        } else if ui.button("Remove downloaded FFmpeg…").clicked() {
            Some(Dialog::Remove)
        } else {
            None
        }
    } else {
        missing_menu(ui, installed.is_some())
    };
    if let Some(dialog) = dialog {
        ui.close();
        state.ffmpeg_setup.dialog = Some(dialog);
    }
}

fn missing_menu(ui: &mut egui::Ui, incomplete: bool) -> Option<Dialog> {
    ui.label(if incomplete { "DoubleFish download incomplete" } else { "FFmpeg not found" });
    if !super::ARCHIVES.is_empty() && ui.button("Install FFmpeg…").clicked() {
        Some(Dialog::Install(ffmpeg_installation::homebrew()))
    } else if incomplete && ui.button("Remove downloaded FFmpeg…").clicked() {
        Some(Dialog::Remove)
    } else {
        None
    }
}

// Only offer updates whose hashes came with this DoubleFish release.
fn newer(candidate: &str, installed: &str) -> bool {
    fn numbers(version: &str) -> Option<Vec<u32>> {
        version.split('.').map(|s| s.parse().ok()).collect()
    }
    matches!((numbers(candidate), numbers(installed)), (Some(a), Some(b)) if a > b)
}

pub fn dialog(ctx: &egui::Context, state: &mut AppState) {
    if !state.ffmpeg_setup.visible() {
        return;
    }
    let frame = egui::Frame::popup(&ctx.global_style()).inner_margin(18).corner_radius(10);
    egui::Modal::new(egui::Id::unique("ffmpeg_setup")).frame(frame).show(ctx, |ui| {
        ui.set_width(440.0);
        let escape = ui.input(|input| input.key_pressed(egui::Key::Escape));
        match &state.ffmpeg_setup.dialog {
            Some(Dialog::Install(brew)) => {
                install_dialog(ui, state, escape, managed::installed_version(), brew.clone());
            }
            Some(Dialog::Remove) => {
                ui.heading("Remove downloaded FFmpeg?");
                ui.label("This removes only the copy installed by DoubleFish for your account. The app and CLI will look for another installation.");
                if let Some(error) = &state.ffmpeg_setup.error {
                    ui.colored_label(ui.visuals().error_fg_color, error);
                }
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Remove").clicked() {
                        state.pause_playback();
                        match managed::remove() {
                            Ok(()) => {
                                dismiss(state);
                                state.set_status("Removed the copy of FFmpeg installed by DoubleFish.");
                                if ffmpeg_installation::try_locate().is_some() { state.ffmpeg_changed(); }
                            }
                            Err(e) => state.ffmpeg_setup.error = Some(format!("Couldn’t remove FFmpeg. Close any running FFmpeg jobs and retry. {e}")),
                        }
                    } else if ui.button("Cancel").clicked() || escape {
                        dismiss(state);
                    }
                });
            }
            Some(Dialog::Running(progress, cancel)) => {
                if matches!(progress, Progress::Homebrew) {
                    ui.heading("Installing FFmpeg with Homebrew");
                } else {
                    ui.heading(format!("Installing FFmpeg {VERSION}"));
                }
                ui.add_space(6.0);
                if cancel.load(Ordering::Relaxed) {
                    ui.label("Cancelling…");
                    return;
                }
                match progress {
                    Progress::Homebrew => {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Installing FFmpeg and its dependencies…");
                        });
                    }
                    Progress::Download(bytes) => {
                        let total = total_bytes();
                        let label = format!("{:.1} of {:.1} MB", *bytes as f64 / 1e6, total as f64 / 1e6);
                        ui.add(egui::ProgressBar::new(*bytes as f32 / total as f32).text(label));
                    }
                    Progress::Checking => { ui.label("Verifying the download…"); }
                    Progress::Extracting => { ui.label("Unpacking the tools…"); }
                    Progress::Testing => { ui.label("Checking versions, codecs and filters…"); }
                }
                if ui.button("Cancel").clicked() || escape {
                    cancel.store(true, Ordering::Relaxed);
                }
            }
            Some(Dialog::Current(version)) => {
                ui.heading("FFmpeg updates");
                ui.label(format!("FFmpeg {version} is installed. This DoubleFish release offers no newer tested build."));
                if let Some(release) = &state.update {
                    ui.label(format!("DoubleFish {} is available. See the release notes for changes.", release.version()));
                }
                if ui.button("Done").clicked() || escape { dismiss(state); }
            }
            None => {}
        }
    });
}

fn install_dialog(ui: &mut egui::Ui, state: &mut AppState, escape: bool, installed: Option<String>, brew: Option<PathBuf>) {
    let use_brew = brew.is_some() && !state.ffmpeg_setup.prefer_download;
    ui.heading(if state.ffmpeg_setup.waiting_to_open() { "FFmpeg is required" } else { "Install FFmpeg" });
    ui.label("DoubleFish uses FFmpeg to open, preview and export media.");
    ui.add_space(6.0);
    if use_brew {
        ui.colored_label(ACCENT, "Homebrew detected");
        ui.label("DoubleFish will run “brew install ffmpeg” to install FFmpeg and its dependencies. Use Homebrew for updates and removal.");
    } else {
        let source = if cfg!(windows) { "Gyan’s full build" } else { "Martin Riedl’s Apple silicon build" };
        ui.colored_label(ACCENT, format!("FFmpeg {VERSION}  ·  {source}  ·  {:.0} MB", total_bytes() as f64 / 1e6));
        if let Some(version) = &installed {
            ui.label(format!("This replaces the copy of FFmpeg {version} installed by DoubleFish."));
        } else {
            ui.label("Install for your account only. The app and CLI will share this copy.");
        }
        if let Ok(path) = managed::root() {
            ui.add(egui::Label::new(egui::RichText::new(path.display().to_string()).size(12.0).color(MUTED)).wrap());
        }
    }
    #[cfg(target_os = "macos")]
    ui.colored_label(
        MUTED,
        "This build supports preview and export. Optional neural 2× upscaling requires a different FFmpeg build with libplacebo and working Vulkan support.",
    );
    if let Some(error) = &state.ffmpeg_setup.error {
        ui.add_space(4.0);
        ui.colored_label(ui.visuals().error_fg_color, error);
    }
    ui.add_space(10.0);
    ui.horizontal_wrapped(|ui| {
        if primary_button(ui, if use_brew { "Install with Homebrew" } else { "Download and install" }).clicked() {
            start(state, brew.filter(|_| use_brew));
        } else if brew.is_some() && ui.button(if use_brew { "Use DoubleFish download…" } else { "Use Homebrew…" }).clicked() {
            state.ffmpeg_setup.prefer_download = use_brew;
            state.ffmpeg_setup.error = None;
        } else if ui.button("Choose folder…").clicked() {
            match crate::menus::choose_ffmpeg_folder(state) {
                Ok(true) => dismiss(state),
                Ok(false) => {}
                Err(message) => state.ffmpeg_setup.error = Some(message),
            }
        } else if ui.button(if state.ffmpeg_setup.waiting_to_open() { "Later" } else { "Cancel" }).clicked() || escape {
            dismiss(state);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::super::tests::labels;
    use super::*;

    #[test]
    fn brew_is_offered_first_and_switching_to_a_direct_download_requires_a_second_click() {
        let mut state = AppState::new(None, Default::default());
        let brew = Some(PathBuf::from("/opt/homebrew/bin/brew"));
        let initial = labels(|ui| install_dialog(ui, &mut state, false, None, brew.clone()));
        assert!(initial.iter().any(|label| label == "Install with Homebrew"));
        assert!(initial.iter().any(|label| label == "Use DoubleFish download…"));
        assert!(!initial.iter().any(|label| label == "Download and install"));
        state.ffmpeg_setup.prefer_download = true;
        let fallback = labels(|ui| install_dialog(ui, &mut state, false, None, brew.clone()));
        assert!(fallback.iter().any(|label| label == "Download and install"));
        assert!(fallback.iter().any(|label| label == "Use Homebrew…"));
        state.ffmpeg_setup.prefer_download = false;
        let direct = labels(|ui| install_dialog(ui, &mut state, false, None, None));
        assert!(direct.iter().any(|label| label == "Download and install"));
        assert!(!direct.iter().any(|label| label.contains("Homebrew")));
    }

    #[test]
    fn external_menu_only_reports_version_and_ownership() {
        let mut state = AppState::new(None, Default::default());
        state.ffmpeg_setup.external = Some(ExternalVersion { path: "chosen".into(), started: Instant::now(), version: None });
        handle_event(&mut state, Event::Version { path: "chosen".into(), version: Some("7.1.1".into()) });
        handle_event(&mut state, Event::Version { path: "previous".into(), version: Some("6.0".into()) });
        for source in [
            FFmpegSource::ExplicitDirectory,
            FFmpegSource::EnvironmentVariable,
            FFmpegSource::ApplicationDirectory,
            FFmpegSource::SystemPath,
        ] {
            let pair = FFmpegToolPaths::new("chosen", "ffprobe", source);
            assert_eq!(labels(|ui| menu(ui, &mut state, Some(&pair))), ["FFmpeg 7.1.1 installed", "Externally managed"]);
        }
        handle_event(&mut state, Event::Version { path: "chosen".into(), version: None });
        let pair = FFmpegToolPaths::new("chosen", "ffprobe", FFmpegSource::SystemPath);
        assert_eq!(labels(|ui| menu(ui, &mut state, Some(&pair))), ["FFmpeg installed", "Externally managed"]);
    }

    #[test]
    fn missing_tools_can_be_installed_and_an_incomplete_download_can_be_removed() {
        if super::super::ARCHIVES.is_empty() {
            return;
        }
        assert_eq!(
            labels(|ui| {
                missing_menu(ui, false);
            }),
            ["FFmpeg not found", "Install FFmpeg…"]
        );
        assert_eq!(
            labels(|ui| {
                missing_menu(ui, true);
            }),
            ["DoubleFish download incomplete", "Install FFmpeg…", "Remove downloaded FFmpeg…"]
        );
    }

    #[test]
    fn failed_homebrew_verification_keeps_the_download_fallback_available() {
        let cancel = AtomicBool::new(false);
        let absent = std::env::current_exe().unwrap().join("ffmpeg");
        let mut tools = FFmpegToolPaths::new(absent.to_string_lossy(), "", FFmpegSource::SystemPath);
        assert!(use_existing(&tools, true, &cancel).is_err());
        assert!(!use_existing(&tools, false, &cancel).unwrap());
        tools.source = FFmpegSource::ExplicitDirectory;
        assert!(use_existing(&tools, false, &cancel).is_err());
    }

    #[test]
    fn update_check_uses_numeric_versions_and_never_automatically_downgrades() {
        assert!(newer("9.1", "9.0.2"));
        assert!(newer("9.10", "9.9"));
        assert!(!newer("9.1", "9.1"));
        assert!(!newer("9.1", "10.0"));
        assert!(!newer("9.1", "unknown"));
    }

    #[test]
    fn closing_during_install_requests_cancellation_and_waits_for_the_worker() {
        let token = Arc::new(AtomicBool::new(false));
        let mut setup = Setup { dialog: Some(Dialog::Running(Progress::Checking, token.clone())), ..Default::default() };
        assert!(setup.cancel_on_close());
        assert!(token.load(Ordering::Relaxed));
        assert!(setup.close_after_cancel);
    }

    #[test]
    fn retry_after_failure_preserves_the_pending_open_and_saved_folder() {
        let mut state = AppState::new(None, Default::default());
        state.preferences.working_folder = Some("previous folder".into());
        state.ffmpeg_setup.defer_open(vec!["pending.mp4".into()]);
        state.ffmpeg_setup.dialog = Some(Dialog::Running(Progress::Checking, Arc::new(AtomicBool::new(false))));
        handle_event(&mut state, Event::Finished(Err("Interrupted".into())));
        assert!(matches!(state.ffmpeg_setup.dialog, Some(Dialog::Install(_))));
        assert_eq!(state.ffmpeg_setup.error.as_deref(), Some("Interrupted"));
        assert_eq!(state.ffmpeg_setup.pending_open.as_ref().unwrap(), &["pending.mp4"]);
        state.save_preferences();
        assert_eq!(state.preferences.working_folder.as_deref(), Some("previous folder"));
        assert!(state.opening.is_none());
    }
}
