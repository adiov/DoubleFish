//! Port of `src/DoubleFish.App/MainWindow.PortableClipEdits.cs`: "Clip edits" → "Save clip
//! edits…" / "Load clip edits…". The edits of the open clip go to a `.doublefish.json` file with
//! the length and SHA-256 of the recording, and come back only for a recording with the same
//! content. The document itself is in `portable_clip_edits.rs`.
//!
//! The file dialogs run on the window's thread; hashing the recording (which reads all of it)
//! runs on a worker thread and reports through `LibraryEvent::Portable`.
//!
//! The stereo alignment and the stabilization paths travel with the edits
//! (`MainWindow.PortableStabilization.cs`, in `saved_analysis.rs`): a file with a stabilization
//! bundle is format version 2, one without is version 1, as in the C#. `corrections.rs` puts
//! both back into the picture when the clip is opened again with the loaded edits.

use serde_json::Value;

use doublefish_core::api::{FactoryLensModel, MediaInfo};
use doublefish_core::corrections::StabilizationDetectionMode;
use doublefish_core::CancellationTokenSource;

use crate::app::AppState;
use crate::clip::{file_name, SAVED_SIDECAR_CALIBRATION_KEY};
use crate::clip_edits::{write_atomically, ClipEdits, ClipEditsStore, ClipSourceStamp, PortableClipOpening};
use crate::jobs::AppEvent;
use crate::library::LibraryEvent;
use crate::portable_clip_edits::{
    numeric_culture, read_document, size_limit, validate_portable_file_path, validate_portable_stabilization, PortableClipEdits,
    PortableContentIdentity, CANCELED, LEGACY_PORTABLE_CLIP_EDITS_VERSION, PORTABLE_CLIP_EDITS_EXTENSION, PORTABLE_CLIP_EDITS_VERSION,
};
use crate::saved_analysis::{
    capture_portable_stabilization, read_portable_stabilization, time_span_from_json, time_span_to_json, PortableStabilization,
    SavedParallax, TrackedAnalysis,
};
use crate::session::ColourChoice;

/// What a transfer does once the recording is hashed.
enum Plan {
    Save {
        destination: String,
        settings: Box<ClipEdits>,
        /// The alignment and the stabilization paths of the clip, as they were remembered.
        analysis: Box<TrackedAnalysis>,
        /// `tracked.Settings.DetectionMode ?? PrioritizeSpeed`.
        detection: StabilizationDetectionMode,
        /// `StabilizationLens` when the command was given.
        stabilization_lens: Option<Box<FactoryLensModel>>,
    },
    Load { file: String },
}

struct TransferJob {
    id: u64,
    operation: CancellationTokenSource,
    media_path: String,
    media: MediaInfo,
    stamp: ClipSourceStamp,
    plan: Plan,
}

/// "Save clip edits…" or "Load clip edits…" in progress (`_portableClipEditsOperation`).
#[derive(Default)]
pub struct Transfer {
    job: Option<TransferJob>,
    counter: u64,
    /// The clip and the file name of edits that were loaded, until the clip shows them.
    loaded_from: Option<(String, String)>,
}

impl Transfer {
    pub fn is_busy(&self) -> bool {
        self.job.is_some() || self.loaded_from.is_some()
    }
}

/// A portable file as read, with the identities it is compared with.
pub struct LoadedDocument {
    document: PortableClipEdits,
    source: PortableContentIdentity,
    sidecar: Option<PortableContentIdentity>,
    /// `ReadPortableStabilization`: the paths of the bundle, when it covers this clip.
    stabilization: Result<Option<PortableStabilization>, String>,
}

pub enum PortableEvent {
    /// The recording (and its XML settings file, when the edits depend on it) was hashed, and the
    /// stabilization bundle packed (`CapturePortableStabilization`).
    Identified { id: u64, result: Result<(PortableContentIdentity, Option<PortableContentIdentity>, Option<Value>), String> },
    Read { id: u64, result: Result<Box<LoadedDocument>, String> },
}

/// `CanTransferClipEdits`.
fn can_transfer(state: &AppState) -> bool {
    !state.closing && !state.is_opening() && !state.clip_edits.transfer.is_busy() && state.editor_enabled()
}

fn sidecar_path(media_path: &str) -> String {
    format!("{media_path}.XML")
}

/// The second half of `TransferClipEditsAsync`: what the status line says when it did not work.
fn fail(state: &mut AppState, done: &str, message: &str) {
    if message != CANCELED {
        state.set_status(format!("Clip edits could not be {done}. {message}"));
    }
}

/// `SavePortableClipEdits`: the menu command.
pub fn save_clip_edits(state: &mut AppState) {
    if !can_transfer(state) {
        return;
    }
    let Some(session) = &state.session else { return };
    let destination = rfd::FileDialog::new()
        .set_title("Save clip edits")
        .add_filter("DoubleFish clip edits", &[&PORTABLE_CLIP_EDITS_EXTENSION[1..]])
        .set_file_name(format!("{}{PORTABLE_CLIP_EDITS_EXTENSION}", file_name(&session.clip.media.path)))
        .save_file();
    if let Some(destination) = destination {
        begin_save(state, &destination.to_string_lossy());
    }
}

/// `LoadPortableClipEdits`: the menu command.
pub fn load_clip_edits(state: &mut AppState) {
    if !can_transfer(state) {
        return;
    }
    let file = rfd::FileDialog::new()
        .set_title("Load clip edits")
        .add_filter("DoubleFish clip edits", &[&PORTABLE_CLIP_EDITS_EXTENSION[1..]])
        .pick_file();
    if let Some(file) = file {
        begin_load(state, &file.to_string_lossy());
    }
}

/// `GetPortableSourceStamp`.
fn portable_source_stamp(store: &ClipEditsStore, media_path: &str) -> Result<ClipSourceStamp, String> {
    store
        .active_stamp()
        .filter(|stamp| Some(*stamp) == ClipSourceStamp::read(media_path))
        .ok_or_else(|| "The clip or its XML settings file changed. Reopen the clip first.".to_owned())
}

/// `ConfirmPortableSource`.
fn confirm_portable_source(state: &AppState, job: &TransferJob) -> Result<(), String> {
    let same_clip = state.session.as_ref().is_some_and(|session| session.clip.media.path == job.media_path);
    if !same_clip || state.closing || Some(job.stamp) != ClipSourceStamp::read(&job.media_path) {
        return Err("The active clip changed during the operation.".to_owned());
    }
    Ok(())
}

/// `SavePortableClipEditsAsync` up to the hashing: saves the edits of the open clip to `destination`.
pub fn begin_save(state: &mut AppState, destination: &str) {
    if !can_transfer(state) {
        return;
    }
    state.set_status("Saving clip edits and checking the source…");
    match prepare_save(state, destination) {
        Ok(job) => {
            crate::resolve_link::refresh_existing(state);
            start(state, job);
        }
        Err(message) => fail(state, "saved", &message),
    }
}

fn prepare_save(state: &mut AppState, destination: &str) -> Result<TransferJob, String> {
    let session = state.session.as_ref().ok_or("Open a clip first.")?;
    let media_path = session.clip.media.path.clone();
    let stamp = portable_source_stamp(&state.clip_edits, &media_path)?;
    validate_portable_file_path(destination, &media_path)?;
    if state.colour.choice == ColourChoice::CustomCubeLut {
        return Err("Portable clip edits require a source or built-in colour selection. Choose one before saving.".to_owned());
    }

    state.clip_edits.corrections = crate::corrections::capture_for_clip_edits(state);
    state.clip_edits.remember(session, &state.export, &state.colour);
    let tracked = state.clip_edits.get(&media_path).ok_or("Clip settings are unavailable.")?;
    let mut settings = tracked.settings.clone();
    if let Some(colour) = &mut settings.colour {
        colour.lut_path.clear();
    }
    let plan = Plan::Save {
        destination: destination.to_owned(),
        settings: Box::new(settings),
        analysis: Box::new(tracked.analysis.clone()),
        detection: crate::clip_edits::detection_from_number(tracked.settings.detection_mode).unwrap_or_default(),
        stabilization_lens: crate::corrections::stabilization_lens_of(state).map(Box::new),
    };
    let media = session.clip.media.clone();
    state.clip_edits.transfer.counter += 1;
    Ok(TransferJob { id: state.clip_edits.transfer.counter, operation: CancellationTokenSource::new(), media_path, media, stamp, plan })
}

/// `LoadPortableClipEditsAsync` up to the reading: loads the edits in `file` into the open clip.
pub fn begin_load(state: &mut AppState, file: &str) {
    if !can_transfer(state) {
        return;
    }
    state.set_status("Loading clip edits and checking the source…");
    match prepare_load(state, file) {
        Ok(job) => start(state, job),
        Err(message) => fail(state, "loaded", &message),
    }
}

fn prepare_load(state: &mut AppState, file: &str) -> Result<TransferJob, String> {
    let session = state.session.as_ref().ok_or("Open the matching clip first.")?;
    let media_path = session.clip.media.path.clone();
    let stamp = portable_source_stamp(&state.clip_edits, &media_path)?;
    validate_portable_file_path(file, &media_path)?;
    let media = session.clip.media.clone();
    state.clip_edits.transfer.counter += 1;
    Ok(TransferJob {
        id: state.clip_edits.transfer.counter,
        operation: CancellationTokenSource::new(),
        media_path,
        media,
        stamp,
        plan: Plan::Load { file: file.to_owned() },
    })
}

/// Starts the worker that reads the files.
fn start(state: &mut AppState, job: TransferJob) {
    let (id, token, media_path) = (job.id, job.operation.token(), job.media_path.clone());
    // An accepted fit of the XML settings file can shape the picture even when its switch is off.
    let uses_reference_fit = state.corrections.saved_parallax.is_some();
    let media = job.media.clone();
    let (load_file, save) = match &job.plan {
        Plan::Save { analysis, detection, stabilization_lens, .. } => (None, Some((analysis.clone(), *detection, stabilization_lens.clone()))),
        Plan::Load { file } => (Some(file.clone()), None),
    };
    state.clip_edits.transfer.job = Some(job);
    state.jobs.emitter.spawn("clip-edits", move |emitter| {
        let sidecar = sidecar_path(&media_path);
        let event = match load_file {
            None => PortableEvent::Identified {
                id,
                result: PortableContentIdentity::read(&media_path, &token).and_then(|source| {
                    let sidecar = if uses_reference_fit { Some(PortableContentIdentity::read(&sidecar, &token)?) } else { None };
                    let bundle = match &save {
                        Some((analysis, detection, lens)) => capture_portable_stabilization(analysis, *detection, &media, lens.as_deref(), &token)?,
                        None => None,
                    };
                    Ok((source, sidecar, bundle))
                }),
            },
            Some(file) => PortableEvent::Read {
                id,
                result: read_document(&file).and_then(|document| {
                    let source = PortableContentIdentity::read(&media_path, &token)?;
                    let wanted = document.reference_sidecar.is_some() && std::path::Path::new(&sidecar).is_file();
                    let sidecar = if wanted { Some(PortableContentIdentity::read(&sidecar, &token)?) } else { None };
                    // A bundle of the wrong shape is reported by the validation of the document.
                    let stabilization = match document.stabilization.as_ref().filter(|bundle| validate_portable_stabilization(bundle).is_ok()) {
                        Some(bundle) => read_portable_stabilization(Some(bundle), &media, &token),
                        None => Ok(None),
                    };
                    Ok(Box::new(LoadedDocument { document, source, sidecar, stabilization }))
                }),
            },
        };
        emitter.emit(AppEvent::Library(LibraryEvent::Portable(event)));
    });
}

/// The last check of `ValidatePortableSettings`: the alignment of the document can be put on the
/// lens of the clip and gives settings the engine accepts. Returns the alignment.
fn validate_portable_alignment(document: &PortableClipEdits, clip: &crate::clip::OpenedClip) -> Result<Option<SavedParallax>, String> {
    use doublefish_core::api::{CalibrationSource, ConversionSettings, ProjectionMode};
    let invalid = || "The clip edits contain invalid alignment data.".to_owned();
    let Some(saved) = SavedParallax::from_json(Some(&document.parallax)).map_err(|()| invalid())? else { return Ok(None) };
    let factory = clip.camera_attitude_source().filter(|factory| factory.source == CalibrationSource::ClipMetadata).ok_or_else(invalid)?;
    let alignment = saved.restore(factory).ok_or_else(invalid)?;
    let settings = doublefish_core::calibration::calibrated_settings::create(&clip.media, &alignment.lens_model, ProjectionMode::Precise)
        .map_err(|_| invalid())?;
    let refused = settings
        .validate(Some(&clip.media))
        .iter()
        .any(|problem| problem.is_error() && problem.field != ConversionSettings::SOURCE_VIDEO_PROBLEM_FIELD);
    if refused { Err(invalid()) } else { Ok(Some(saved)) }
}

/// The rest of `SavePortableClipEditsAsync`. Returns the name of the written file.
fn finish_save(
    state: &AppState,
    job: &TransferJob,
    source: PortableContentIdentity,
    sidecar: Option<PortableContentIdentity>,
    stabilization: Option<Value>,
) -> Result<String, String> {
    let Plan::Save { destination, settings, analysis, .. } = &job.plan else { return Err(CANCELED.to_owned()) };
    let session = state.session.as_ref().ok_or("Open a clip first.")?;
    let document = PortableClipEdits {
        version: if stabilization.is_some() { PORTABLE_CLIP_EDITS_VERSION } else { LEGACY_PORTABLE_CLIP_EDITS_VERSION },
        source,
        numeric_culture: numeric_culture(),
        settings: Some((**settings).clone()),
        reference_sidecar: sidecar,
        analysis_time: time_span_to_json(analysis.analysis_time),
        parallax: analysis.parallax.as_ref().map_or(Value::Null, |parallax| SavedParallax::capture(parallax).to_json()),
        stabilization,
    };
    document.validate(&session.clip)?;
    validate_portable_alignment(&document, &session.clip)?;
    confirm_portable_source(state, job)?;

    let text = document.to_json().to_string();
    if text.len() as u64 > size_limit(document.version) {
        return Err("The clip edits file is too large.".to_owned());
    }
    let full = std::path::absolute(destination).map_err(|error| error.to_string())?;
    write_atomically(&full, text.as_bytes()).map_err(|error| error.to_string())?;
    Ok(file_name(destination))
}

/// The rest of `LoadPortableClipEditsAsync`, up to opening the clip again.
fn finish_load(state: &mut AppState, job: &TransferJob, loaded: LoadedDocument) -> Result<(), String> {
    let Plan::Load { file } = &job.plan else { return Err(CANCELED.to_owned()) };
    let session = state.session.as_ref().ok_or("Open the matching clip first.")?;
    let clip = &session.clip;
    let LoadedDocument { document, source, sidecar, stabilization } = loaded;
    document.validate(clip)?;
    let parallax = validate_portable_alignment(&document, clip)?;
    if document.source != source {
        return Err("These edits belong to different source content. Open the matching clip first.".to_owned());
    }
    let settings = document.settings.clone().ok_or("The clip edits file has invalid settings.")?;

    let saved_parallax = state.corrections.saved_parallax.as_ref();
    match &document.reference_sidecar {
        Some(reference) => {
            let saved = saved_parallax.filter(|_| sidecar.as_ref() == Some(reference) && clip.camera_attitude_source().is_some());
            if !saved.is_some_and(|saved| saved.enabled || settings.calibration_label != SAVED_SIDECAR_CALIBRATION_KEY) {
                return Err("Place the matching XML settings file in the same folder as the clip to load these edits.".to_owned());
            }
        }
        None if saved_parallax.is_some() => {
            return Err("The clip’s XML settings include a stereo alignment that differs from these edits.".to_owned());
        }
        None => {}
    }
    if !clip.choices.iter().any(|choice| settings.matches(choice)) {
        return Err("The clip edits use an unavailable calibration choice.".to_owned());
    }
    let stabilization = stabilization?;
    confirm_portable_source(state, job)?;

    // `LoadClipCoreAsync(media.Path, renderPreview, new PortableClipOpening(…))`.
    let invalid = |()| "The clip edits file has invalid settings.".to_owned();
    state.clip_edits.portable_opening = Some(PortableClipOpening {
        path: job.media_path.clone(),
        stamp: job.stamp,
        settings,
        analysis_time: time_span_from_json(Some(&document.analysis_time)).map_err(invalid)?,
        parallax,
        stabilization,
    });
    state.clip_edits.portable_outcome = None;
    state.clip_edits.transfer.loaded_from = Some((job.media_path.clone(), file_name(file)));
    state.load_clip(&job.media_path);
    Ok(())
}

/// What the worker of a transfer reported.
pub fn handle_event(state: &mut AppState, event: PortableEvent) {
    let id = match &event {
        PortableEvent::Identified { id, .. } | PortableEvent::Read { id, .. } => *id,
    };
    let Some(job) = state.clip_edits.transfer.job.take_if(|job| job.id == id) else { return };
    match event {
        PortableEvent::Identified { result, .. } => {
            match result.and_then(|(source, sidecar, stabilization)| finish_save(state, &job, source, sidecar, stabilization)) {
                Ok(name) => state.set_status(format!("Saved clip edits to {name}.")),
                Err(message) => fail(state, "saved", &message),
            }
        }
        PortableEvent::Read { result, .. } => {
            if let Err(message) = result.and_then(|loaded| finish_load(state, &job, *loaded)) {
                fail(state, "loaded", &message);
            }
        }
    }
}

/// Called once per frame by the Media panel: drops a transfer whose clip was replaced (the C#
/// cancels it in `LoadClipCoreAsync`) and reports loaded edits once the clip shows them.
pub fn after_frame(state: &mut AppState) {
    let open = state.session.as_ref().map(|session| session.clip.media.path.as_str());
    if state.clip_edits.transfer.job.as_ref().is_some_and(|job| open != Some(job.media_path.as_str()) || state.closing) {
        if let Some(job) = state.clip_edits.transfer.job.take() {
            job.operation.cancel();
        }
    }

    let Some((path, name)) = state.clip_edits.transfer.loaded_from.clone() else { return };
    if let Some(Err(message)) = state.clip_edits.portable_outcome.clone() {
        state.clip_edits.transfer.loaded_from = None;
        state.clip_edits.portable_outcome = None;
        fail(state, "loaded", &message);
        return;
    }
    let Some(shown) = crate::library::preview_settled(state, &path) else { return };
    state.clip_edits.transfer.loaded_from = None;
    if state.clip_edits.portable_outcome.take() == Some(Ok(())) && shown {
        state.set_status(format!("Loaded clip edits from {name}."));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::tests::test_folder;
    use crate::preferences::AppPreferences;
    use std::time::{Duration, Instant};

    fn wait_for(state: &mut AppState, what: &str, done: impl Fn(&AppState) -> bool) {
        let started = Instant::now();
        loop {
            state.handle_events();
            state.tick();
            after_frame(state);
            if done(state) {
                return;
            }
            assert!(started.elapsed() < Duration::from_secs(180), "timed out waiting for {what}; status: {}", state.status);
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    /// A one-second dual-fisheye-shaped test picture made by FFmpeg; `None` without FFmpeg.
    fn synthetic_clip(folder: &std::path::Path, name: &str, source: &str) -> Option<String> {
        let tools = doublefish_core::ffmpeg::ffmpeg_installation::try_locate()?;
        let path = folder.join(name);
        let made = std::process::Command::new(&tools.ffmpeg_path)
            .args(["-v", "error", "-y", "-f", "lavfi", "-i", source, "-t", "1", "-pix_fmt", "yuv420p"])
            .arg(&path)
            .status()
            .is_ok_and(|status| status.success());
        made.then(|| path.to_string_lossy().into_owned())
    }

    #[test]
    fn edits_travel_through_a_portable_file_and_only_to_the_same_recording() {
        let folder = test_folder("portable-round-trip");
        // `DOUBLEFISH_APP_TEST_CLIP` runs the same round trip on a real recording (read only).
        let real = std::env::var("DOUBLEFISH_APP_TEST_CLIP").ok().filter(|path| std::path::Path::new(path).is_file());
        let Some(clip) = real.or_else(|| synthetic_clip(&folder, "clip.mp4", "testsrc2=size=1280x640:rate=25")) else {
            println!("FFmpeg was not found: the portable clip edits round trip was not run.");
            return;
        };
        let portable = folder.join("clip.doublefish.json").to_string_lossy().into_owned();

        let mut state = AppState::new(None, AppPreferences::default());
        state.clip_edits = ClipEditsStore::in_directory(folder.join("data"));
        state.load_clip(&clip);
        wait_for(&mut state, "the clip", |state| !state.is_opening() && !state.corrections.is_analyzing_parallax() && (state.picture.is_some() || !state.clip_usable()));
        assert!(state.editor_enabled(), "the clip did not open: {}", state.status);

        // Edit, then save.
        let session = state.session.as_mut().unwrap();
        let swapped = !session.swap_eyes;
        session.swap_eyes = swapped;
        session.trim_end = "0.5".into();
        session.horizon[2].text = "2.5".into();
        session.horizon[2].text_changed();
        let ordinary = !session.clip.is_cinema_raw;
        let saved_look = ColourChoice::BuiltIn(doublefish_core::api::BuiltInColorTransform::CanonLog3CinemaGamutToRec709);
        begin_save(&mut state, &folder.join("clip.json").to_string_lossy());
        assert_eq!(state.status, "Clip edits could not be saved. Choose a separate .doublefish.json file.");
        begin_save(&mut state, &portable);
        assert_eq!(state.status, "Saving clip edits and checking the source…");
        wait_for(&mut state, "the save", |state| !state.clip_edits.transfer.is_busy());
        assert_eq!(state.status, "Saved clip edits to clip.doublefish.json.");

        let mut saved: Value = serde_json::from_str(&std::fs::read_to_string(&portable).unwrap()).unwrap();
        assert_eq!(saved["Version"], 1);
        assert_eq!(saved["Source"]["Length"].as_u64(), Some(std::fs::metadata(&clip).unwrap().len()));
        assert_eq!(saved["Source"]["Sha256"].as_str().map(str::len), Some(64));
        assert_eq!(saved["Settings"]["SwapEyes"], swapped);
        assert_eq!(saved["Settings"]["TrimEnd"], "0.5");
        assert_eq!(saved["Settings"]["Roll"]["SliderValue"], 2.5);
        if ordinary {
            // A previous release could include a clip-specific look on an ordinary recording.
            let colour = crate::session::ColourModel { choice: saved_look, apply_to_preview: false, ..Default::default() };
            let mut older_settings = ClipEdits::from_json(&saved["Settings"]).unwrap();
            older_settings.colour = Some(crate::clip_edits::ColourEdits::capture(&colour));
            saved["Settings"] = Value::Object(older_settings.to_json());
            std::fs::write(&portable, saved.to_string()).unwrap();
        }
        assert!(saved.get("Stabilization").is_none() && saved["NumericCulture"].is_string());
        // `DOUBLEFISH_APP_TEST_PORTABLE_COPY` keeps a copy of the file for a look at it.
        if let Ok(copy) = std::env::var("DOUBLEFISH_APP_TEST_PORTABLE_COPY") {
            std::fs::copy(&portable, copy).unwrap();
        }

        // Undo the edits, then load them back.
        let session = state.session.as_mut().unwrap();
        session.swap_eyes = !swapped;
        session.trim_end.clear();
        session.horizon[2].reset();
        if ordinary {
            state.colour.choice = ColourChoice::Source;
            state.colour.apply_to_preview = true;
        }
        begin_load(&mut state, &portable);
        assert_eq!(state.status, "Loading clip edits and checking the source…");
        wait_for(&mut state, "the load", |state| !state.clip_edits.transfer.is_busy());
        assert_eq!(state.status, "Loaded clip edits from clip.doublefish.json.");
        let session = state.session.as_ref().unwrap();
        assert_eq!((session.swap_eyes, session.trim_end.as_str(), session.horizon[2].text.as_str()), (swapped, "0.5", "2.5"));
        assert_eq!(session.horizon[2].slider, 2.5);
        if ordinary {
            assert_eq!(state.colour.choice, saved_look);
            assert!(!state.colour.apply_to_preview);
            assert!(state.colour.apply_to_export);
            assert_eq!(crate::raw_development::ordinary_clip_colour(&state).unwrap().choice, ColourChoice::Source);
        }

        // The same edits are refused for another recording.
        if let Some(other) = synthetic_clip(&folder, "other.mp4", "testsrc=size=1280x640:rate=25") {
            state.load_clip(&other);
            wait_for(&mut state, "the other clip", |state| !state.is_opening() && !state.corrections.is_analyzing_parallax() && (state.picture.is_some() || !state.clip_usable()));
            assert!(state.editor_enabled(), "the other clip did not open: {}", state.status);
            begin_load(&mut state, &portable);
            wait_for(&mut state, "the refused load", |state| !state.clip_edits.transfer.is_busy());
            // Edits with a stereo alignment (a real recording) are refused earlier: the other
            // clip has no factory lens to put the alignment on (`ValidatePortableSettings` comes
            // before the comparison of the content in the C# too).
            let expected = if saved["Parallax"].is_null() {
                "Clip edits could not be loaded. These edits belong to different source content. Open the matching clip first."
            } else {
                "Clip edits could not be loaded. The clip edits contain invalid alignment data."
            };
            assert_eq!(state.status, expected);
        }

        // Closing writes the loaded edits to the app's own folder.
        assert!(state.close_requested());
        assert!(std::fs::read_dir(folder.join("data")).is_ok_and(|files| files.count() >= 1));
        let _ = std::fs::remove_dir_all(&folder);
    }
}
