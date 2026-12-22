//! Resolve uses a snapshot of the same geometry that the export would use.
//! Only the explicit save command creates a new link beside a recording.

use std::path::Path;

use doublefish_core::api::ProjectionMode;
use doublefish_core::link::{app_location, link_file_path, ClipLink, RecordingCheck};
use doublefish_core::support::user_folders;
use doublefish_core::CancellationToken;

use crate::app::AppState;
use crate::clip_edits::{write_atomically, ClipSourceStamp};
use crate::saved_analysis::read_portable_stabilization_frame_count;
use crate::session::{validate_problems, ClipSession};

const WRITER: &str = concat!("DoubleFish ", env!("CARGO_PKG_VERSION"));
const NEEDS_LENS: &str = "A Resolve link needs the lens's factory calibration.";

/// A pending analysis is reported with the same explanation as an export.
pub fn can_save(state: &AppState) -> bool {
    state.editor_enabled()
        && state.session.as_ref().is_some_and(|session| {
            !session.media().is_still_image
                && session
                    .defaults
                    .as_ref()
                    .is_some_and(|settings| settings.lens_model.is_some())
        })
}

fn capture(state: &AppState, session: &ClipSession) -> Result<ClipLink, String> {
    let media = session.media();
    if media.is_still_image {
        return Err("A Resolve link needs a video clip.".into());
    }
    let mut settings = session.read_settings(true, &state.colour, &state.export, &state.view)?;
    if settings.lens_model.is_none() {
        return Err(NEEDS_LENS.into());
    }
    settings.projection = ProjectionMode::Precise;
    validate_problems(&settings.validate(Some(media)))?;
    let count = match &settings.stabilization {
        Some(path) => Some(i64::from(path.frame_count())),
        None => read_portable_stabilization_frame_count(media, &CancellationToken::none())?,
    };
    state
        .clip_edits
        .active_stamp()
        .filter(|stamp| Some(*stamp) == ClipSourceStamp::read(&media.path))
        .ok_or("The recording or its XML settings changed. Reopen the clip before saving a Resolve link.")?;
    ClipLink::capture(
        media,
        count,
        &settings,
        state.export.video_layout,
        state.export.video_crop,
        WRITER,
    )
}

fn write(state: &AppState, session: &ClipSession, refresh: bool) -> Result<(), String> {
    let recording = Path::new(&session.media().path);
    let path = link_file_path(recording);
    if refresh && !path.try_exists().map_err(|error| error.to_string())? {
        return Ok(());
    }
    let link = capture(state, session)?;
    if refresh {
        // Never overwrite an unreadable or newer version during an automatic save.
        let previous = ClipLink::read(&path)?;
        if previous.check_recording(recording) != RecordingCheck::Matches {
            return Err("The link belongs to a different recording. Save a new Resolve link to replace it.".into());
        }
        if previous.same_content(&link) {
            return Ok(());
        }
    }
    write_atomically(&path, link.to_json().as_bytes())
        .map_err(|error| format!("Couldn’t save the Resolve link. {error}"))
}

/// Clip edits → Save Resolve link.
pub fn save(state: &mut AppState) {
    let Some(session) = state.session.as_ref() else { return };
    match write(state, session, false) {
        Ok(()) if session.projection == ProjectionMode::Fast => {
            state.set_status("Resolve link saved beside the recording. Resolve uses Precise projection.");
        }
        Ok(()) => state.set_status("Resolve link saved beside the recording."),
        Err(message) => state.set_status(message),
    }
}

/// Mirror a completed edit without opening a dialog or vetoing a close.
pub fn refresh_existing(state: &mut AppState) {
    if !state.update_resolve_links || !state.editor_enabled() {
        return;
    }
    let Some(session) = state.session.as_ref().filter(|s| !s.media().is_still_image) else {
        return;
    };
    if let Err(message) = write(state, session, true) {
        state.set_status(format!("Resolve link unchanged. {message}"));
    }
}

/// Check the original arguments before the data folder override is removed.
pub fn should_register(arguments: &[String]) -> bool {
    !arguments.iter().any(|arg| {
        arg.starts_with("--smoke") || matches!(arg.as_str(), "--data-folder" | "--screenshot" | "--exit-after")
    })
}

/// Remember this application for the plugin's Open in DoubleFish button.
pub fn register_app() -> Result<(), String> {
    let folder = user_folders::data_folder().ok_or("The application data folder is unavailable.")?;
    let executable = std::env::current_exe().map_err(|error| error.to_string())?;
    write_location(&folder, &executable, cfg!(target_os = "macos"))
}

fn write_location(folder: &Path, executable: &Path, macos: bool) -> Result<(), String> {
    if !executable.is_absolute() {
        return Err("The application path must be absolute.".into());
    }
    let bundle = executable
        .ancestors()
        .find(|p| p.extension().is_some_and(|ext| ext == "app"));
    let path = if macos {
        bundle.unwrap_or(executable)
    } else {
        executable
    };
    let document = serde_json::json!({
        "Version": 1,
        "AppPath": path.to_str().ok_or("The application path cannot be stored as UTF-8.")?,
        "AppVersion": env!("CARGO_PKG_VERSION")
    });
    write_atomically(&folder.join(app_location::FILE_NAME), document.to_string().as_bytes())
        .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::tests::{session_for, test_folder};
    use doublefish_core::api::{ConversionSettings, Rotation, StabilizationPath, TheaterCrop, VideoOutputLayout};
    use doublefish_core::calibration::{calibrated_settings, factory_lens_defaults};
    use doublefish_core::remap::precise_remap_requests;
    use std::fs;

    fn calibrated_window(path: &Path) -> AppState {
        let (mut session, mut export) = session_for(path);
        let model = factory_lens_defaults::create_model(
            factory_lens_defaults::rf_52mm_dual_fisheye(),
            session.media().width,
            session.media().height,
            None,
            None,
        )
        .unwrap();
        let settings = calibrated_settings::create(session.media(), &model, ProjectionMode::Fast).unwrap();
        session.clip.choices[session.choice].settings = settings;
        session.apply_lens_defaults(true, &mut export);
        let mut state = AppState::new(None, Default::default());
        state.clip_edits.restore(&mut session, &mut export, &mut state.colour);
        state.session = Some(session);
        state.export = export;
        // Enable the ordinary window's link behavior, keeping user preferences in memory.
        state.update_resolve_links = true;
        state
    }

    #[test]
    fn save_from_fast_preview_reproduces_the_export_requests_in_precise_projection() {
        let folder = test_folder("resolve-geometry");
        let recording = folder.join("pattern.mp4");
        let mut state = calibrated_window(&recording);
        assert!(can_save(&state));
        let session = state.session.as_mut().unwrap();
        session.left_eye.yaw = "-0.35".into();
        session.right_eye.roll = "0.17".into();
        session.set_horizon(&Rotation::new(1.0, -2.0, 3.0), false);
        session.swap_eyes = false;
        let mut expected = session
            .read_settings(true, &state.colour, &state.export, &state.view)
            .unwrap();
        expected.projection = ProjectionMode::Precise;
        let request = |settings: &ConversionSettings| {
            precise_remap_requests::create(settings, settings.output_eye_size_pixels, 3840, 1920, None, None, true)
                .unwrap()
        };
        save(&mut state);
        let saved = ClipLink::read(&link_file_path(&recording)).unwrap_or_else(|e| panic!("{e}. {}", state.status));
        assert!(state.status.contains("Resolve uses Precise projection"));
        assert_eq!(saved.settings().projection, ProjectionMode::Precise);
        assert_eq!(state.session.as_ref().unwrap().projection, ProjectionMode::Fast);
        assert_eq!(request(&expected), request(saved.settings()));
        assert_eq!(saved.source().frame_count, Some(250));
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn pending_analysis_reports_the_export_error_and_the_finished_path_is_saved() {
        let folder = test_folder("resolve-analysis");
        let recording = folder.join("pattern.mp4");
        let destination = link_file_path(&recording);
        let mut state = calibrated_window(&recording);
        let session = state.session.as_mut().unwrap();
        session.stabilization_pending = Some("Wait for analysis to finish.");
        let message = session
            .read_settings(true, &state.colour, &state.export, &state.view)
            .unwrap_err();
        save(&mut state);
        assert_eq!(state.status, message);
        assert!(!destination.exists());
        state.session.as_mut().unwrap().stabilization_pending = None;
        save(&mut state);
        assert!(destination.exists(), "{}", state.status);
        let path = StabilizationPath::new(0, &[Rotation::new(0.01, 0.02, -0.03); 250], None).unwrap();
        let session = state.session.as_mut().unwrap();
        session.stabilization = Some(path.clone());
        session.set_projection_mode(ProjectionMode::Precise, &state.export);
        state.export.set_video_layout(VideoOutputLayout::StereoTheater);
        state.export.video_crop = TheaterCrop::Tall;
        refresh_existing(&mut state);
        let link = ClipLink::read(&destination).unwrap();
        assert_eq!(link.settings().stabilization, Some(path), "{}", state.status);
        assert_eq!(link.output().layout, VideoOutputLayout::StereoTheater);
        assert_eq!(link.output().theater_crop, TheaterCrop::Tall);
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn switch_and_close_refresh_existing_links_without_creating_new_ones() {
        let folder = test_folder("resolve-refresh");
        for close in [true, false] {
            for existing in [false, true] {
                let recording = folder.join(format!("pattern-{close}-{existing}.mp4"));
                let path = link_file_path(&recording);
                let mut state = calibrated_window(&recording);
                if existing {
                    save(&mut state);
                    assert!(path.exists(), "{}", state.status);
                }
                let turn = Rotation::new(3.0, 0.0, -1.0);
                state.session.as_mut().unwrap().set_horizon(&turn, false);
                if close {
                    assert!(state.close_requested());
                } else {
                    state.load_clip(folder.join("next.mp4").to_str().unwrap());
                    state.cancel_pending_clip_open();
                }
                assert_eq!(path.exists(), existing);
                if existing {
                    assert_eq!(ClipLink::read(&path).unwrap().settings().horizon, turn);
                }
            }
        }
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn unchanged_links_keep_their_timestamp_and_failed_rewrites_do_not_block_close() {
        let folder = test_folder("resolve-preserve");
        let recording = folder.join("pattern.mp4");
        let path = link_file_path(&recording);
        let mut state = calibrated_window(&recording);
        save(&mut state);
        let link = ClipLink::read(&path).unwrap();
        let earlier = link.to_json().replace(link.written_utc(), "2000-01-01T00:00:00Z");
        fs::write(&path, &earlier).unwrap();
        refresh_existing(&mut state);
        assert_eq!(fs::read_to_string(&path).unwrap(), earlier);
        fs::write(&path, "unknown format").unwrap();
        assert!(state.close_requested());
        assert_eq!(fs::read_to_string(&path).unwrap(), "unknown format");
        assert!(state.status.contains("Resolve link unchanged"));
        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn app_location_uses_the_executable_or_bundle_and_skips_check_runs_and_data_overrides() {
        assert!(should_register(&["--open".into(), "pattern.mp4".into()]));
        for flag in [
            "--data-folder",
            "--smoke",
            "--smoke-corrections",
            "--screenshot",
            "--exit-after",
        ] {
            assert!(!should_register(&[
                "--open".into(),
                "pattern.mp4".into(),
                flag.into(),
                "test".into()
            ]));
        }
        let folder = test_folder("resolve-location");
        let bundle = folder.join("Sample app.app");
        let executable = bundle.join("Contents").join("MacOS").join("doublefish-app");
        for macos in [false, true] {
            write_location(&folder, &executable, macos).unwrap();
            let actual: serde_json::Value =
                serde_json::from_slice(&fs::read(folder.join("app-location.json")).unwrap()).unwrap();
            let expected = if macos { &bundle } else { &executable };
            assert_eq!(
                actual,
                serde_json::json!({
                    "Version": 1, "AppPath": expected, "AppVersion": env!("CARGO_PKG_VERSION")
                })
            );
        }
        assert_eq!(fs::read_dir(&folder).unwrap().count(), 1);
        fs::remove_dir_all(folder).unwrap();
    }
}
