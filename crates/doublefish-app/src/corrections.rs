//! Stereo alignment and image stabilization: the state and worker jobs behind the two sections
//! of the Correction tab (`MainWindow.AutomaticParallax.cs`, `MainWindow.Stabilization.cs`,
//! `MainWindow.StabilizationQueue.cs`), with the parts of `LoadClipCoreAsync`
//! (`MainWindow.xaml.cs`), `SetCalibrationChoices` and `ImportReferenceClipEdits`
//! (`MainWindow.Calibration.cs`) and `RestoreClipStabilization` (`MainWindow.ClipEdits.cs`)
//! that feed them.
//!
//! The window owns the state; only the analyses run on worker threads and report through
//! `CorrectionsEvent`. What the rest of the app reads is written into the session by
//! `sync_session`: `ClipSession::parallax_lens`, `ClipSession::stabilization` and
//! `ClipSession::stabilization_pending`.

use std::collections::VecDeque;

use doublefish_core::api::{
    CalibrationSource, ConversionSettings, EyeCalibration, FactoryLensModel, MediaInfo, Rotation, StabilizationPath,
};
use doublefish_core::calibration::calibrated_settings;
use doublefish_core::corrections::{
    automatic_parallax, automatic_stabilization, eos_vr_clip_sidecar, parallax_sidecar, AutomaticParallaxResult,
    ImportedParallax, StabilizationDetectionMode, StabilizationStrength,
};
use doublefish_core::support::dotnet_xml::XElement;
use doublefish_core::{CancellationToken, CancellationTokenSource, TimeSpan};

use crate::app::AppState;
use crate::clip::{parent_folder, CalibrationChoice, SAVED_SIDECAR_CALIBRATION_KEY};
use crate::clip_edits::{detection_from_number, CorrectionChoices, CorrectionsCapture, TrackedClipEdits};
use crate::saved_analysis::{covers_whole_clip, StabilizationProvenance, TrackedAnalysis};
use crate::jobs::AppEvent;
use crate::library::FolderClip;
use crate::session::ClipSession;

pub const STABILIZATION_MODES: [(&str, Option<StabilizationStrength>); 3] = [
    ("Off", None),
    ("Standard", Some(StabilizationStrength::Standard)),
    ("Prioritize stability", Some(StabilizationStrength::PrioritizeStability)),
];
pub const DETECTION_MODES: [(&str, StabilizationDetectionMode); 2] = [
    ("Prioritize speed", StabilizationDetectionMode::PrioritizeSpeed),
    ("Prioritize accuracy", StabilizationDetectionMode::PrioritizeAccuracy),
];

const PARALLAX_ANALYSIS_STATUS: &str = "Analyzing stereo alignment…";
const WAITING_STATUS: &str = "Waiting for analysis";
const ANALYZING_STATUS: &str = "Analyzing stabilization…";
/// `ReadStabilization(forExport: true)` while the analysis of the selected strength runs.
const EXPORT_WAITS_FOR_ANALYSIS: &str = "Wait for stabilization analysis before exporting, or turn stabilization off.";
/// `ReadStabilization(forExport: true)` when the selected strength has no path and no analysis runs.
const EXPORT_NEEDS_ANALYSIS: &str =
    "Stabilization needs analysis. Choose Off, then select a strength to restart it, or export with it off.";

// ---- small value types -----------------------------------------------------------------------

pub use crate::clip_edits::ClipSourceStamp;
pub use crate::saved_analysis::{StabilizationGeometry, StabilizationPaths};
fn path_key(path: &str) -> String {
    path.to_lowercase()
}

/// `PathsMatch` for two folders.
fn folders_match(first: &str, second: &str) -> bool {
    let normalize = |path: &str| {
        let full = std::path::absolute(path).map_or_else(|_| path.to_owned(), |full| full.to_string_lossy().into_owned());
        full.trim_end_matches(['\\', '/']).to_lowercase()
    };
    normalize(first) == normalize(second)
}

// ---- texts -----------------------------------------------------------------------------------

/// `DescribeParallax`.
pub fn describe_parallax(result: &AutomaticParallaxResult, is_photo: bool) -> String {
    match &result.reference_quality {
        Some(quality) => {
            let frame = if is_photo { String::new() } else { format!("Frame {} · ", quality.source_frame + 1) };
            format!(
                "{frame}{} matches · alignment error {:.2} px",
                result.matched_features, quality.reprojection_error_pixels
            )
        }
        None => format!(
            "{} matches · median vertical error {:.2}° to {:.2}°",
            result.matched_features, result.before_degrees, result.after_degrees
        ),
    }
}

/// `DescribeStabilization`.
pub fn describe_stabilization(path: &StabilizationPath) -> &'static str {
    let first = path.first_source_frame();
    let corrected = (0..i64::from(path.frame_count()))
        .any(|index| path.get_correction(first + index).is_ok_and(|rotation| rotation != Rotation::NONE));
    if corrected { "Stabilization applied." } else { "Analysis complete. No camera correction was applied." }
}

/// `$"Analyzing stabilization… {value:P0}"`.
fn progress_status(percent: i64) -> String {
    format!("{ANALYZING_STATUS} {percent}%")
}

/// `CanAnalyzeParallax`. `factory` is the lens model recorded in the file, `selected` the lens
/// model of the selected calibration source.
pub fn can_analyze_parallax_for(
    media: &MediaInfo,
    is_cinema_raw: bool,
    factory: Option<&FactoryLensModel>,
    selected: Option<&FactoryLensModel>,
) -> bool {
    let Some(factory) = factory.filter(|factory| factory.source == CalibrationSource::ClipMetadata) else { return false };
    selected == Some(factory)
        && (is_cinema_raw || media.is_still_image || automatic_parallax::supports_video(media, factory))
}

pub fn can_analyze_parallax(session: &ClipSession) -> bool {
    can_analyze_parallax_for(
        session.media(),
        session.clip.is_cinema_raw,
        session.clip.camera_attitude_source(),
        session.defaults.as_ref().and_then(|defaults| defaults.lens_model.as_ref()),
    )
}

/// What `UpdateParallaxControls` looks at when no analysis is possible.
#[derive(Clone, Copy, Debug, Default)]
struct ParallaxSituation {
    selected_is_sidecar: bool,
    has_sidecar_choice: bool,
    /// The file carries factory lens data (`_cameraAttitudeSource is { Source: ClipMetadata }`).
    has_factory: bool,
    selected_is_factory: bool,
}

/// The line under "Apply alignment" (`UpdateParallaxControls`).
fn parallax_status_text(
    can_analyze: bool,
    result: Option<&AutomaticParallaxResult>,
    is_photo: bool,
    saved_enabled: bool,
    situation: ParallaxSituation,
) -> String {
    if can_analyze {
        return match result {
            Some(result) => describe_parallax(result, is_photo),
            None if saved_enabled => "A saved stereo alignment is available.".to_owned(),
            None => String::new(),
        };
    }
    if situation.selected_is_sidecar {
        "Using the stereo alignment saved alongside this clip."
    } else if situation.has_sidecar_choice {
        "In Advanced corrections, select “Saved stereo alignment” as the calibration source."
    } else if situation.has_factory && !situation.selected_is_factory {
        "In Advanced corrections, select the clip’s factory calibration to analyze stereo alignment."
    } else if situation.has_factory {
        "Automatic analysis is unavailable for this clip’s lens or recording mode."
    } else {
        "Automatic alignment needs factory lens data embedded in this file."
    }
    .to_owned()
}

/// `ConfigureStabilization`: whether the strength picker is enabled, and the line under it.
fn stabilization_availability(media: &MediaInfo, model: Option<&FactoryLensModel>) -> (bool, &'static str) {
    let enabled = model.is_some_and(|model| automatic_stabilization::can_analyze(media, model));
    let status = if enabled {
        ""
    } else if automatic_stabilization::has_enough_footage(media) {
        "Image stabilization requires supported factory lens calibration."
    } else {
        "Image stabilization requires more than 10 seconds of footage."
    };
    (enabled, status)
}

/// `ApplyManualOffsets`.
fn apply_manual_offsets(corrected: &EyeCalibration, original: &EyeCalibration, edited: &EyeCalibration) -> EyeCalibration {
    let mut eye = *corrected;
    eye.center_x_pixels = corrected.center_x_pixels + (edited.center_x_pixels - original.center_x_pixels);
    eye.center_y_pixels = corrected.center_y_pixels + (edited.center_y_pixels - original.center_y_pixels);
    eye.yaw_degrees = corrected.yaw_degrees + (edited.yaw_degrees - original.yaw_degrees);
    eye.pitch_degrees = corrected.pitch_degrees + (edited.pitch_degrees - original.pitch_degrees);
    eye.roll_degrees = corrected.roll_degrees + (edited.roll_degrees - original.roll_degrees);
    eye
}

/// `ApplyParallax`: the settings with the stereo alignment in `session.parallax_lens` applied.
/// Called by `ClipSession::read_settings` after the fields were read.
pub fn apply_parallax(session: &ClipSession, mut settings: ConversionSettings) -> Result<ConversionSettings, String> {
    let (Some(lens), Some(defaults)) = (&session.parallax_lens, &session.defaults) else { return Ok(settings) };
    if !can_analyze_parallax(session) {
        return Ok(settings);
    }
    let corrected = calibrated_settings::create(session.media(), lens, settings.projection).map_err(|error| error.to_string())?;
    settings.lens_model = Some(lens.clone());
    settings.left_eye = apply_manual_offsets(&corrected.left_eye, &defaults.left_eye, &settings.left_eye);
    settings.right_eye = apply_manual_offsets(&corrected.right_eye, &defaults.right_eye, &settings.right_eye);
    Ok(settings)
}

// ---- the stabilization queue -------------------------------------------------------------------

/// `StabilizationJob`: one analysis, waiting or running.
pub struct StabilizationJob {
    pub id: u64,
    pub media: MediaInfo,
    pub lens: FactoryLensModel,
    pub source: ClipSourceStamp,
    pub geometry: StabilizationGeometry,
    pub detection: StabilizationDetectionMode,
    /// `CaptureImageProcessorSelection()` when the job was made: true keeps the analysis on the processor.
    pub cpu_only: bool,
    pub cancellation: CancellationTokenSource,
    pub status: String,
}

/// What the worker thread of a started job needs.
struct StartedStabilization {
    id: u64,
    media: MediaInfo,
    lens: FactoryLensModel,
    source: ClipSourceStamp,
    detection: StabilizationDetectionMode,
    cpu_only: bool,
    cancellation: CancellationToken,
}

/// `_stabilizationJobs`, `_stabilizationQueue` and `_runningStabilization`: the analyses of the
/// clips of a folder, one at a time, in the order they were asked for.
#[derive(Default)]
pub struct StabilizationQueue {
    /// The jobs that were not canceled, at most one per clip.
    jobs: Vec<StabilizationJob>,
    waiting: VecDeque<u64>,
    /// The job whose worker thread has not reported back yet (also after it was canceled).
    running: Option<u64>,
    next_id: u64,
}

impl StabilizationQueue {
    pub fn job(&self, id: u64) -> Option<&StabilizationJob> {
        self.jobs.iter().find(|job| job.id == id)
    }

    pub fn job_for(&self, path: &str) -> Option<&StabilizationJob> {
        let key = path_key(path);
        self.jobs.iter().find(|job| path_key(&job.media.path) == key)
    }

    pub fn is_idle(&self) -> bool {
        self.running.is_none() && self.waiting.is_empty()
    }

    /// `QueueStabilization`, without starting it.
    fn add(
        &mut self,
        media: MediaInfo,
        lens: FactoryLensModel,
        source: ClipSourceStamp,
        geometry: StabilizationGeometry,
        detection: StabilizationDetectionMode,
        cpu_only: bool,
    ) -> u64 {
        self.next_id += 1;
        let id = self.next_id;
        self.jobs.push(StabilizationJob {
            id,
            media,
            lens,
            source,
            geometry,
            detection,
            cpu_only,
            cancellation: CancellationTokenSource::new(),
            status: WAITING_STATUS.to_owned(),
        });
        self.waiting.push_back(id);
        id
    }

    /// The next waiting job, when no analysis runs (`ProcessStabilizationQueueAsync`).
    fn start_next(&mut self) -> Option<StartedStabilization> {
        if self.running.is_some() {
            return None;
        }
        let id = self.waiting.pop_front()?;
        self.running = Some(id);
        let job = self.jobs.iter().find(|job| job.id == id)?;
        Some(StartedStabilization {
            id,
            media: job.media.clone(),
            lens: job.lens.clone(),
            source: job.source,
            detection: job.detection,
            cpu_only: job.cpu_only,
            cancellation: job.cancellation.token(),
        })
    }

    /// `ShowStabilizationProgress`: the path of the clip whose status changed.
    fn set_progress(&mut self, id: u64, status: &str) -> Option<String> {
        if self.running != Some(id) {
            return None;
        }
        let job = self.jobs.iter_mut().find(|job| job.id == id)?;
        job.status = status.to_owned();
        Some(job.media.path.clone())
    }

    /// `CancelStabilizationJob`: the path of the clip, when the job was still wanted.
    fn cancel(&mut self, id: u64) -> Option<String> {
        let index = self.jobs.iter().position(|job| job.id == id)?;
        let job = self.jobs.remove(index);
        job.cancellation.cancel();
        self.waiting.retain(|waiting| *waiting != id);
        Some(job.media.path)
    }

    /// The worker of `id` reported back. Returns the job unless it was canceled meanwhile.
    fn finished(&mut self, id: u64) -> Option<StabilizationJob> {
        if self.running == Some(id) {
            self.running = None;
        }
        let index = self.jobs.iter().position(|job| job.id == id)?;
        Some(self.jobs.remove(index))
    }

    fn ids(&self) -> Vec<u64> {
        self.jobs.iter().map(|job| job.id).collect()
    }
}

// ---- events and state ------------------------------------------------------------------------

pub enum StabilizationOutcome {
    Completed(StabilizationPaths),
    Failed(String),
    Canceled,
}

/// What the alignment and stabilization workers report.
pub enum CorrectionsEvent {
    /// `Err` carries the message; `None` for a canceled analysis.
    ParallaxAnalyzed { generation: u64, result: Result<Option<Box<AutomaticParallaxResult>>, Option<String>> },
    StabilizationProgress { id: u64, percent: i64 },
    StabilizationFinished { id: u64, outcome: StabilizationOutcome },
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ParallaxAction {
    OnOpen,
    Analyze,
    Inspect,
}

struct ParallaxJob {
    generation: u64,
    cancellation: CancellationTokenSource,
    analysis_time: TimeSpan,
    action: ParallaxAction,
}

/// The state of the two sections.
#[derive(Default)]
pub struct CorrectionsState {
    // The open clip.
    clip_path: Option<String>,
    media: Option<MediaInfo>,
    /// `_activeClipSourceStamp`.
    active_source: Option<ClipSourceStamp>,
    /// The calibration choice the controls were last updated for.
    seen_choice: Option<usize>,
    /// The `Configuration` element of the EOS VR Utility file, until its edits are imported.
    sidecar: Option<XElement>,

    // Stereo alignment.
    pub automatic_parallax: Option<AutomaticParallaxResult>,
    pub saved_parallax: Option<ImportedParallax>,
    /// The "Apply alignment" checkbox.
    pub apply_automatic_parallax: bool,
    pub parallax_status: String,
    pub inspector: crate::alignment_inspector::AlignmentInspector,
    parallax_job: Option<ParallaxJob>,
    /// `_clipParallaxAnalysisTime`.
    parallax_analysis_time: Option<TimeSpan>,
    /// `_rawPreviewOpticalLens`.
    optical_lens: Option<FactoryLensModel>,
    /// The imported stabilization strength, while the alignment analysis of a just-opened clip runs.
    pending_after_load: Option<Option<StabilizationStrength>>,

    // Image stabilization.
    /// The strength picker (`SelectedStabilization`).
    pub strength: Option<StabilizationStrength>,
    /// The detection mode picker.
    pub detection: StabilizationDetectionMode,
    paths: StabilizationPaths,
    /// `_stabilizationProvenance`: what the paths were analyzed from, when they cover the whole clip.
    provenance: Option<StabilizationProvenance>,
    /// `_stabilizationLens`.
    stabilization_lens: Option<FactoryLensModel>,
    /// `_clipHasRecordedMotion`: the detection mode picker is offered.
    pub has_recorded_motion: bool,
    pub stabilization_status: String,
    pub stabilization_picker_enabled: bool,
    /// `_visibleStabilization`: the job of the open clip; the Cancel button is shown.
    visible_job: Option<u64>,

    // Across clips.
    pub queue: StabilizationQueue,
    /// The Media list the status lines were last restored for.
    seen_library: (u64, usize),
}

impl CorrectionsState {
    /// `ParallaxLens`.
    pub fn parallax_lens(&self) -> Option<&FactoryLensModel> {
        self.automatic_parallax
            .as_ref()
            .map(|result| &result.lens_model)
            .or(self.saved_parallax.as_ref().map(|saved| &saved.lens_model))
    }

    pub fn is_analyzing_parallax(&self) -> bool {
        self.parallax_job.is_some()
    }

    /// The alignment analysis of a clip that is being opened runs: the editor is not shown yet.
    pub fn is_analyzing_on_open(&self) -> bool {
        self.parallax_job.as_ref().is_some_and(|job| job.action == ParallaxAction::OnOpen)
    }

    /// The Cancel button of the stabilization section is shown.
    pub fn has_visible_stabilization(&self) -> bool {
        self.visible_job.is_some()
    }

    /// `ConfigureStabilization`.
    fn configure_stabilization(&mut self, media: &MediaInfo, model: Option<&FactoryLensModel>) {
        let (enabled, status) = stabilization_availability(media, model);
        self.stabilization_picker_enabled = enabled;
        self.stabilization_status = status.to_owned();
    }
}

// ---- helpers over the window state -------------------------------------------------------------

/// `SetFolderStabilizationStatus`.
fn set_row_status(clips: &mut [FolderClip], path: &str, status: Option<&str>) {
    let key = path_key(path);
    if let Some(row) = clips.iter_mut().find(|row| path_key(&row.path) == key) {
        row.stabilization_status = status.map(str::to_owned);
    }
}

fn set_folder_status(state: &mut AppState, path: &str, status: Option<&str>) {
    set_row_status(&mut state.library.clips, path, status);
}

/// `RestoreFolderStabilizationStatus`: the status lines of a list that was just read.
fn restore_folder_statuses(state: &mut AppState) {
    let corrections = &state.corrections;
    let saved = &state.clip_edits;
    for row in &mut state.library.clips {
        let key = path_key(&row.path);
        if let Some(job) = corrections.queue.job_for(&row.path) {
            row.stabilization_status = Some(job.status.clone());
        } else if corrections.clip_path.as_deref().is_some_and(|path| path_key(path) == key) {
            if let Some(path) = corrections.strength.and_then(|strength| corrections.paths.get(strength)) {
                row.stabilization_status = Some(describe_stabilization(path).to_owned());
            }
        } else if let Some(tracked) = saved.get(&row.path) {
            if let Some(path) = tracked.stabilization().and_then(|strength| tracked.analysis.paths.get(strength)) {
                row.stabilization_status = Some(describe_stabilization(path).to_owned());
            }
        }
    }
}

/// `StabilizationLens`: the lens the analysis is made with. Canon takes the analysis geometry
/// from the loaded preview lens packet; the projection choice can change the rendered alignment
/// while that packet and its motion path stay in use.
fn stabilization_lens(state: &AppState) -> Option<FactoryLensModel> {
    let selected = state.session.as_ref()?.defaults.as_ref()?.lens_model.as_ref()?;
    Some(state.corrections.optical_lens.clone().unwrap_or_else(|| selected.clone()))
}

/// `StabilizationLens`, for the code that saves portable clip edits.
pub fn stabilization_lens_of(state: &AppState) -> Option<FactoryLensModel> {
    stabilization_lens(state)
}

/// What `RememberClipEdits` reads from the two sections; `None` when they show another clip.
pub fn capture_for_clip_edits(state: &AppState) -> Option<CorrectionsCapture> {
    let corrections = &state.corrections;
    let open = state.session.as_ref().map(|session| path_key(&session.clip.media.path));
    if open.is_none() || corrections.clip_path.as_deref().map(path_key) != open {
        return None;
    }
    Some(CorrectionsCapture {
        choices: CorrectionChoices::capture(corrections),
        automatic_parallax: corrections.automatic_parallax.clone(),
        analysis_time: corrections.parallax_analysis_time,
        geometry: StabilizationGeometry::from(corrections.media.as_ref(), stabilization_lens(state).as_ref()),
        paths: corrections.paths.clone(),
        provenance: corrections.provenance.clone(),
        saved_parallax_enabled: corrections.saved_parallax.as_ref().map(|saved| saved.enabled),
    })
}

/// Writes what the rest of the app reads into the session: the alignment lens, the path of the
/// selected strength (`ReadStabilization`), the lens a Cinema RAW Light picture is developed
/// with (`_rawPreviewOpticalLens`) and the projection the stabilization forces
/// (`SetProjectionMode(SelectedProjectionMode)`).
fn sync_session(state: &mut AppState) {
    let corrections = &state.corrections;
    let Some(session) = &mut state.session else { return };
    let lens = if corrections.apply_automatic_parallax { corrections.parallax_lens() } else { None };
    if session.parallax_lens.as_ref() != lens {
        session.parallax_lens = lens.cloned();
    }
    if session.raw_preview_optical_lens != corrections.optical_lens {
        session.raw_preview_optical_lens.clone_from(&corrections.optical_lens);
    }
    let path = corrections.strength.and_then(|strength| corrections.paths.get(strength));
    session.stabilization_pending = match (corrections.strength, path) {
        (Some(_), None) if corrections.visible_job.is_some() => Some(EXPORT_WAITS_FOR_ANALYSIS),
        (Some(_), None) => Some(EXPORT_NEEDS_ANALYSIS),
        _ => None,
    };
    if session.stabilization.as_ref() != path {
        session.stabilization = path.cloned();
    }
    let mode = session.projection;
    session.set_projection_mode(mode, &state.export);
}

/// `UpdateParallaxControls`.
fn update_parallax_controls(state: &mut AppState) {
    let Some(session) = &state.session else { return };
    let corrections = &state.corrections;
    let factory = session.clip.camera_attitude_source().filter(|factory| factory.source == CalibrationSource::ClipMetadata);
    let selected = session.defaults.as_ref().and_then(|defaults| defaults.lens_model.as_ref());
    let situation = ParallaxSituation {
        selected_is_sidecar: session.selected_choice().is_some_and(|choice| choice.saved_label == SAVED_SIDECAR_CALIBRATION_KEY),
        has_sidecar_choice: session.clip.choices.iter().any(|choice| choice.saved_label == SAVED_SIDECAR_CALIBRATION_KEY),
        has_factory: factory.is_some(),
        selected_is_factory: factory.is_some() && selected == factory,
    };
    let status = parallax_status_text(
        can_analyze_parallax(session),
        corrections.automatic_parallax.as_ref(),
        session.media().is_still_image,
        corrections.saved_parallax.as_ref().is_some_and(|saved| saved.enabled),
        situation,
    );
    state.corrections.parallax_status = status;
}

// ---- opening and leaving a clip ----------------------------------------------------------------

/// The clip was closed or is being replaced: clears the two sections (`ResetParallaxControls`,
/// `ResetStabilization`). Its analyses were kept by `RememberClipEdits` before
/// (`AppState::remember_clip_edits`). A stabilization analysis keeps running for the Media list.
pub fn leave_clip(state: &mut AppState) {
    let corrections = &mut state.corrections;
    if corrections.clip_path.take().is_none() {
        return;
    }
    if let Some(job) = corrections.parallax_job.take() {
        job.cancellation.cancel();
    }
    corrections.active_source = None;
    corrections.media = None;
    corrections.seen_choice = None;
    corrections.sidecar = None;
    corrections.automatic_parallax = None;
    corrections.inspector = Default::default();
    corrections.saved_parallax = None;
    corrections.apply_automatic_parallax = false;
    corrections.parallax_status.clear();
    corrections.parallax_analysis_time = None;
    corrections.optical_lens = None;
    corrections.pending_after_load = None;
    corrections.strength = None;
    corrections.detection = StabilizationDetectionMode::PrioritizeSpeed;
    corrections.paths.clear();
    corrections.provenance = None;
    corrections.stabilization_lens = None;
    corrections.has_recorded_motion = false;
    corrections.stabilization_status.clear();
    corrections.stabilization_picker_enabled = false;
    corrections.visible_job = None;
}

fn leave_clip_if_closed(state: &mut AppState) {
    let open = state.session.as_ref().map(|session| session.clip.media.path.as_str());
    if state.corrections.clip_path.is_some() && state.corrections.clip_path.as_deref() != open {
        leave_clip(state);
    }
}

/// Called when a clip was opened and its session exists, before saved clip edits are restored and
/// before the first preview: reads what `LoadClipCoreAsync` reads for the two sections and adds
/// the "Saved stereo alignment" calibration source (`SetCalibrationChoices`).
pub fn clip_opened(state: &mut AppState) {
    leave_clip(state);
    let Some(session) = &mut state.session else { return };
    let media = session.clip.media.clone();
    let path = media.path.clone();

    // Analyses of another folder's clips are not shown anywhere any more.
    let same_folder = match (&state.library.working_folder, parent_folder(&path)) {
        (Some(folder), Some(parent)) => folders_match(&parent, folder),
        _ => false,
    };

    let model = session.clip.calibration.model.clone();
    let sidecar = model
        .as_ref()
        .filter(|model| model.source == CalibrationSource::ClipMetadata)
        .and_then(|_| eos_vr_clip_sidecar::read_configuration(&path));
    let saved_parallax = model
        .as_ref()
        .and_then(|model| parallax_sidecar::read_saved(&path, model, &CancellationToken::none()).ok().flatten());

    // The corrected calibration, beside the factory calibration it was made from.
    if let Some(imported) = saved_parallax.as_ref().filter(|saved| saved.enabled) {
        let from_clip = session.clip.choices.first().filter(|choice| choice.preset_id.is_none()).map(|choice| choice.settings.clone());
        let already = session.clip.choices.iter().any(|choice| choice.saved_label == SAVED_SIDECAR_CALIBRATION_KEY);
        if let (Some(settings), false) = (from_clip, already) {
            if let Ok(mut corrected) = calibrated_settings::create(&media, &imported.lens_model, settings.projection) {
                corrected.lens_mask = settings.lens_mask;
                session.clip.choices.insert(
                    1,
                    CalibrationChoice {
                        saved_label: SAVED_SIDECAR_CALIBRATION_KEY.to_owned(),
                        preset_id: None,
                        settings: corrected,
                        keep_detected_radius: false,
                    },
                );
                if session.choice >= 1 {
                    session.choice += 1;
                }
            }
        }
    }

    let has_recorded_motion = session.clip.has_recorded_motion;
    if !same_folder {
        cancel_stabilization_queue(state);
    }
    let corrections = &mut state.corrections;
    corrections.clip_path = Some(path.clone());
    corrections.active_source = ClipSourceStamp::read(&path);
    corrections.optical_lens = saved_parallax.as_ref().map(|saved| saved.lens_model.clone()).or(model.clone());
    corrections.saved_parallax = saved_parallax;
    corrections.sidecar = sidecar;
    corrections.has_recorded_motion = has_recorded_motion;
    corrections.configure_stabilization(&media, model.as_ref());
    corrections.media = Some(media);
    update_parallax_controls(state);
}

/// Called after the saved clip edits were restored, when the clip can be previewed. Restores the
/// analyses made or saved earlier, imports the edits of the EOS VR Utility file and starts the
/// alignment analysis of a clip seen for the first time. True when the first preview waits for
/// that analysis.
pub fn clip_ready(state: &mut AppState) -> bool {
    let Some(session) = &state.session else { return false };
    let path = session.clip.media.path.clone();
    let is_cinema_raw = session.clip.is_cinema_raw;
    let uses_reference_developer = session.clip.raw_capabilities.uses_reference_developer;
    let can_analyze = can_analyze_parallax(session);
    state.corrections.seen_choice = Some(session.choice);

    // `ApplyLensDefaults(initializeClip: true)` and the check box of a saved alignment.
    update_parallax_controls(state);
    update_stabilization_lens(state);
    if can_analyze && state.corrections.saved_parallax.as_ref().is_some_and(|saved| saved.enabled) {
        state.corrections.apply_automatic_parallax = true;
    }
    // `_initialClipEdits` holds the two sections as they are before any saved edit.
    state.clip_edits.set_initial_choices(CorrectionChoices::capture(&state.corrections));

    // `RestoreClipEdits`, then `ImportReferenceClipEdits` for a clip without edits of its own.
    let from_portable = std::mem::take(&mut state.clip_edits.opened_from_portable);
    let tracked = state.clip_edits.get(&path).cloned();
    if let Some(tracked) = &tracked {
        restore_tracked(state, tracked);
    }
    let imported = match &tracked {
        Some(tracked) if from_portable => tracked.stabilization(),
        Some(_) => None,
        None => import_reference_clip_edits(state),
    };
    state.corrections.sidecar = None;
    sync_session(state);

    crate::clip_edits::restore_clip_colour(state, from_portable);

    // `ShouldAnalyzeParallaxOnOpen`.
    let analyze_by_default =
        !from_portable && state.corrections.saved_parallax.is_none() && (!is_cinema_raw || uses_reference_developer);
    let (analyze, requested_time) = match &tracked {
        Some(tracked) => {
            let analysis = &tracked.analysis;
            (analysis.parallax.is_none() && (analysis.analysis_time.is_some() || analyze_by_default), analysis.analysis_time)
        }
        None => (analyze_by_default, None),
    };
    if can_analyze && analyze && start_parallax_analysis(state, ParallaxAction::OnOpen, requested_time) {
        state.corrections.pending_after_load = Some(imported);
        return true;
    }
    finish_load(state, imported);
    false
}

/// The end of `LoadClipCoreAsync`, once the alignment analysis of the opening (if any) is over.
fn finish_load(state: &mut AppState, imported: Option<StabilizationStrength>) {
    restore_rebuilt_analysis(state);
    restore_stabilization_after_load(state, imported);
    sync_session(state);
}

/// The parts of `LoadSavedClipEdits` and `RestoreClipEdits` that concern the two sections.
fn restore_tracked(state: &mut AppState, tracked: &TrackedClipEdits) {
    let corrections = &mut state.corrections;
    corrections.parallax_analysis_time = tracked.analysis.analysis_time;
    if let Some(parallax) = &tracked.analysis.parallax {
        corrections.optical_lens = Some(parallax.lens_model.clone());
        corrections.automatic_parallax = Some(parallax.clone());
    }
    if let (true, Some(enabled)) = (corrections.parallax_lens().is_some(), tracked.settings.use_automatic_parallax) {
        corrections.apply_automatic_parallax = enabled;
    }
    update_parallax_controls(state);
    let waiting_for_alignment = tracked.analysis.analysis_time.is_some() && tracked.analysis.parallax.is_none();
    restore_clip_stabilization(state, tracked, waiting_for_alignment);
}

/// `RestoreRebuiltAnalysis`: the alignment of the saved edits had to be analyzed again; now that
/// it was (or could not be), the saved switch and stabilization are put back.
fn restore_rebuilt_analysis(state: &mut AppState) {
    let Some(session) = &state.session else { return };
    let Some(tracked) = state.clip_edits.get(&session.clip.media.path) else { return };
    if tracked.analysis.analysis_time.is_none()
        || tracked.analysis.parallax.is_some()
        || !session.selected_choice().is_some_and(|choice| tracked.settings.matches(choice))
    {
        return;
    }
    let tracked = tracked.clone();
    if let (true, Some(enabled)) = (state.corrections.automatic_parallax.is_some(), tracked.settings.use_automatic_parallax) {
        state.corrections.apply_automatic_parallax = enabled;
    }
    restore_clip_stabilization(state, &tracked, false);
}

/// `RestoreClipStabilization`.
fn restore_clip_stabilization(state: &mut AppState, tracked: &TrackedClipEdits, waiting_for_alignment: bool) {
    let saved_detection = tracked.settings.detection_mode;
    if state.corrections.has_recorded_motion {
        if let Some(detection) = detection_from_number(saved_detection) {
            state.corrections.detection = detection;
        }
    }
    update_stabilization_lens(state);
    if let (Some(media), Some(lens)) = (state.corrections.media.clone(), stabilization_lens(state)) {
        if !state.corrections.has_recorded_motion || saved_detection.is_some() {
            try_restore_cached_stabilization(state, tracked, &media, &lens);
        }
    }

    let Some(selected) = tracked.stabilization() else { return };
    let corrections = &mut state.corrections;
    if let Some(path) = corrections.paths.get(selected) {
        corrections.stabilization_status = describe_stabilization(path).to_owned();
        corrections.strength = Some(selected);
    } else if !waiting_for_alignment {
        // Retain the requested strength so export validation cannot silently omit it.
        corrections.strength = Some(selected);
        corrections.stabilization_status =
            "Saved stabilization needs new analysis. Choose Off, then select a strength to analyze again.".to_owned();
    }
}

/// `HasUsableCachedStabilization`.
fn has_usable_cached_stabilization(
    state: &AppState,
    saved: &TrackedClipEdits,
    media: &MediaInfo,
    lens: &FactoryLensModel,
    detection: StabilizationDetectionMode,
) -> bool {
    let analysis = &saved.analysis;
    Some(saved.source) == state.corrections.active_source
        && !analysis.paths.is_empty()
        && saved.detection_number() == detection as i32
        && analysis.provenance.as_ref().is_none_or(|provenance| {
            provenance.matches(media, lens, detection) && covers_whole_clip(&analysis.paths, provenance.frame_count)
        })
}

/// `TryRestoreCachedStabilization`: takes the stored paths when they were analyzed from what the
/// analysis would be made from now.
fn try_restore_cached_stabilization(state: &mut AppState, saved: &TrackedClipEdits, media: &MediaInfo, lens: &FactoryLensModel) -> bool {
    let detection = state.corrections.detection;
    if !has_usable_cached_stabilization(state, saved, media, lens, detection) {
        return false;
    }
    let Some(geometry) = StabilizationGeometry::from(Some(media), Some(lens)) else { return false };
    let analysis: &TrackedAnalysis = &saved.analysis;
    if analysis.geometry.as_ref() != Some(&geometry)
        && !(analysis.prefer_portable_stabilization
            && analysis.geometry.as_ref().is_some_and(|saved| saved.has_different_r5c_raw_table(&geometry)))
    {
        return false;
    }

    if analysis.prefer_portable_stabilization {
        if let Some(id) = state.corrections.queue.job_for(&media.path).map(|job| job.id) {
            cancel_stabilization_job(state, id);
        }
    }
    state.corrections.paths.merge(&analysis.paths);
    state.corrections.provenance.clone_from(&analysis.provenance);
    true
}

/// `ImportReferenceClipEdits`: the edits EOS VR Utility saved beside an R5 C clip that is opened
/// for the first time. Returns the saved stabilization strength.
fn import_reference_clip_edits(state: &mut AppState) -> Option<StabilizationStrength> {
    let sidecar = state.corrections.sidecar.take()?;
    let session = state.session.as_mut()?;
    let media = session.clip.media.clone();
    // `HasSeparateVideoLensMasks`.
    if media.is_still_image || !media.is_r5c_dual_fisheye(session.clip.camera_attitude_source()) {
        return None;
    }
    let sidecar = Some(&sidecar);

    let (layout, crop) = eos_vr_clip_sidecar::read_video_layout(sidecar);
    if layout.is_some() || crop.is_some() {
        let mut selection = state.export.capture_layout_settings();
        selection.video_layout = layout.or(selection.video_layout);
        selection.video_crop = crop.unwrap_or(selection.video_crop);
        state.export.restore_layout_settings(Some(&selection));
        // `VideoProjectionChanged`.
        session.switch_video_lens_mask(&state.export);
    }
    if let Some(trim) = eos_vr_clip_sidecar::read_trim(sidecar, &media) {
        let text = |time: Option<TimeSpan>| time.map_or_else(String::new, |time| crate::session::format_trim_seconds(time.total_seconds()));
        session.trim_start = text(trim.r#in);
        session.trim_end = text(trim.out);
    }
    let (vr, theater) = eos_vr_clip_sidecar::read_lens_masks(sidecar);
    if vr.is_some() || theater.is_some() {
        let (vr, theater) = (vr.unwrap_or(session.vr_lens_mask()), theater.unwrap_or(session.theater_lens_mask()));
        session.set_clip_lens_masks(vr, theater, &state.export);
    }
    if session.clip.has_camera_attitude {
        let (tilt, roll) = eos_vr_clip_sidecar::read_automatic_horizon(sidecar);
        session.auto_tilt = tilt.unwrap_or(session.auto_tilt);
        session.auto_roll = roll.unwrap_or(session.auto_roll);
    }
    if let Some(correction) = eos_vr_clip_sidecar::read_manual_horizon(sidecar) {
        session.set_horizon(&correction, false);
    }
    let (is_cinema_raw, capabilities) = (session.clip.is_cinema_raw, session.clip.raw_capabilities);
    if let (true, Some(defaults)) = (is_cinema_raw, state.raw.last_raw_development.clone()) {
        if let Some(raw) = eos_vr_clip_sidecar::read_raw_development(sidecar, &media, &defaults, capabilities) {
            crate::raw_development::set_raw_development(state, raw);
        }
    }
    // `_initialClipEdits = CaptureClipEdits()`: what the file brought is no edit of the user's.
    if let Some(session) = &state.session {
        state.clip_edits.recapture_initial(session, &state.export, &state.colour, CorrectionChoices::capture(&state.corrections));
    }
    eos_vr_clip_sidecar::read_stabilization_strength(sidecar)
}

/// `RestoreStabilizationAfterLoadAsync`, for a clip opened in the window.
fn restore_stabilization_after_load(state: &mut AppState, imported: Option<StabilizationStrength>) {
    let Some(media) = state.corrections.media.clone() else { return };
    let Some(lens) = stabilization_lens(state) else { return };
    if !automatic_stabilization::can_analyze(&media, &lens) {
        return;
    }
    let Some(source) = state.corrections.active_source else { return };
    let Some(geometry) = StabilizationGeometry::from(Some(&media), Some(&lens)) else { return };
    if let Some(requested) = imported {
        state.corrections.strength = Some(requested);
        state.clip_edits.set_initial_stabilization(requested);
    }
    let Some(strength) = state.corrections.strength else { return };

    // A job may have finished after this clip's edits were read during opening.
    let saved = state.clip_edits.get(&media.path).cloned();
    let saved_has_strength = saved.as_ref().is_some_and(|saved| saved.analysis.paths.get(strength).is_some());
    if let Some(saved) = saved.as_ref().filter(|_| saved_has_strength) {
        if try_restore_cached_stabilization(state, saved, &media, &lens) {
            if let Some(path) = state.corrections.paths.get(strength) {
                let status = describe_stabilization(path);
                state.corrections.stabilization_status = status.to_owned();
                set_folder_status(state, &media.path, Some(status));
            }
            return;
        }
    }

    let detection = state.corrections.detection;
    // The table the stored analysis was made with was replaced: analyze again with the new one.
    let refresh_raw_table = saved.as_ref().is_some_and(|saved| {
        !saved.analysis.prefer_portable_stabilization
            && saved_has_strength
            && saved.analysis.geometry.as_ref().is_some_and(|stored| stored.has_different_r5c_raw_table(&geometry))
            && has_usable_cached_stabilization(state, saved, &media, &lens, detection)
    });
    if imported.is_none() && !refresh_raw_table && find_stabilization_job(state, &media.path, &source, &geometry, detection).is_none() {
        return;
    }
    apply_stabilization(state);
}

// ---- stereo alignment --------------------------------------------------------------------------

/// "Analyze alignment".
pub fn analyze_parallax(state: &mut AppState) -> bool {
    let started = start_parallax_analysis(state, ParallaxAction::Analyze, None);
    sync_session(state);
    started
}

pub fn inspect_parallax(state: &mut AppState) {
    if !state.corrections.inspector.open() {
        start_parallax_analysis(state, ParallaxAction::Inspect, state.corrections.parallax_analysis_time);
    }
}

/// `AnalyzeParallaxAsync`, up to the first await. True when the analysis was started.
fn start_parallax_analysis(state: &mut AppState, action: ParallaxAction, requested_time: Option<TimeSpan>) -> bool {
    if state.closing || state.is_opening() || state.is_detecting() || state.corrections.parallax_job.is_some() {
        return false;
    }
    let Some(session) = &state.session else { return false };
    if !can_analyze_parallax(session) {
        return false;
    }
    let Some(factory) = session.clip.camera_attitude_source().cloned() else { return false };
    let media = session.clip.media.clone();
    let analysis_time = requested_time.unwrap_or_else(|| session.preview_time());

    let saved = if action == ParallaxAction::Inspect {
        let Some(saved) = state.corrections.automatic_parallax.clone() else { return false };
        state.corrections.parallax_status = "Loading matched details…".to_owned();
        Some(saved)
    } else {
        state.stop_preview();
        state.corrections.parallax_status = PARALLAX_ANALYSIS_STATUS.to_owned();
        None
    };
    if action == ParallaxAction::OnOpen {
        state.preview_hint = Some(PARALLAX_ANALYSIS_STATUS.to_owned());
        state.set_status(PARALLAX_ANALYSIS_STATUS);
    }
    let generation = state.next_generation();
    let cancellation = CancellationTokenSource::new();
    let token = cancellation.token();
    state.corrections.parallax_job = Some(ParallaxJob { generation, cancellation, analysis_time, action });
    let cpu_only = state.preferences.cpu_image_processing;
    state.jobs.emitter.spawn("alignment", move |emitter| {
        // `using var processor = CaptureImageProcessor()`.
        let _processor = doublefish_core::gpu::ProcessorScope::new(cpu_only);
        let outcome = match saved {
            Some(mut saved) => automatic_parallax::inspect_saved(&media, &factory, &saved, requested_time, &token).map(|capture|
                capture.map(|capture| { saved.inspection = Some(capture); saved })
            ),
            None => automatic_parallax::estimate_for(&media, &factory, analysis_time, &token),
        };
        let result = match outcome {
            _ if token.is_cancellation_requested() => Err(None),
            Ok(result) => Ok(result.map(Box::new)),
            Err(error) => Err(Some(error.to_string())),
        };
        emitter.emit(AppEvent::Corrections(CorrectionsEvent::ParallaxAnalyzed { generation, result }));
    });
    true
}

/// `AnalyzeParallaxAsync`, after the await.
fn parallax_analyzed(state: &mut AppState, generation: u64, result: Result<Option<Box<AutomaticParallaxResult>>, Option<String>>) {
    if state.corrections.parallax_job.as_ref().is_none_or(|job| job.generation != generation) {
        return;
    }
    let Some(job) = state.corrections.parallax_job.take() else { return };
    let is_photo = state.corrections.media.as_ref().is_some_and(|media| media.is_still_image);
    let mut aligned = false;
    match result {
        _ if job.cancellation.is_cancellation_requested() => {}
        Ok(None) => {
            state.corrections.parallax_status = if job.action == ParallaxAction::Inspect {
                "The matched details could not be recovered from the saved analysis frame."
            } else {
                "Couldn’t find enough matching details to align the two views."
            }.to_owned();
        }
        Ok(Some(mut result)) => {
            let corrections = &mut state.corrections;
            // Only the open clip owns the thumbnail. Saved and queued edits keep the small fit.
            if let (Some(capture), Some(factory)) = (
                result.inspection.take(),
                state.session.as_ref().and_then(|session| session.clip.camera_attitude_source()),
            ) {
                corrections.inspector.replace(capture, factory.clone(), result.lens_model.clone());
            }
            corrections.parallax_status = describe_parallax(&result, is_photo);
            if job.action == ParallaxAction::Inspect {
                corrections.inspector.open();
                return;
            }
            corrections.parallax_analysis_time = Some(job.analysis_time);
            corrections.optical_lens = Some(result.lens_model.clone());
            corrections.automatic_parallax = Some(*result);
            corrections.apply_automatic_parallax = true;
            update_stabilization_lens(state);
            aligned = true;
        }
        Err(Some(message)) => state.corrections.parallax_status = message,
        Err(None) => {}
    }

    if job.action == ParallaxAction::OnOpen {
        // The rest of `LoadClipCoreAsync`: the clip is shown now.
        if let Some(imported) = state.corrections.pending_after_load.take() {
            finish_load(state, imported);
        }
        sync_session(state);
        state.render_preview_now();
    } else if aligned {
        sync_session(state);
        state.schedule_preview();
    }
}

/// The "Apply alignment" checkbox.
pub fn set_apply_parallax(state: &mut AppState, apply: bool) {
    state.corrections.apply_automatic_parallax = apply;
    sync_session(state);
    state.schedule_preview();
}

/// `CalibrationChanged`: another calibration source was selected.
fn calibration_changed(state: &mut AppState) {
    state.corrections.seen_choice = state.session.as_ref().map(|session| session.choice);
    // `_clipOperation?.Cancel()`.
    if let Some(job) = state.corrections.parallax_job.take() {
        job.cancellation.cancel();
        if job.action == ParallaxAction::OnOpen {
            if let Some(imported) = state.corrections.pending_after_load.take() {
                finish_load(state, imported);
            }
            state.schedule_preview();
        }
    }
    update_parallax_controls(state);
    update_stabilization_lens(state);
    sync_session(state);
}

// ---- image stabilization -----------------------------------------------------------------------

/// The strength picker was changed (`StabilizationChanged`).
pub fn stabilization_changed(state: &mut AppState, strength: Option<StabilizationStrength>) {
    state.corrections.strength = strength;
    apply_stabilization(state);
    sync_session(state);
}

/// Apply both pickers together so an edit starts at most one analysis.
pub fn set_stabilization(
    state: &mut AppState,
    strength: Option<StabilizationStrength>,
    detection: StabilizationDetectionMode,
) -> Result<(), String> {
    let corrections = &mut state.corrections;
    let change_detection = detection != corrections.detection;
    if change_detection && !corrections.has_recorded_motion {
        return Err("The clip has no recorded motion for choosing a detection mode.".into());
    }
    if strength.is_some_and(|s| change_detection || corrections.paths.get(s).is_none()) && corrections.active_source.is_none() {
        return Err("Reopen the source file before starting stabilization analysis.".into());
    }
    if change_detection {
        corrections.detection = detection;
        corrections.paths.clear();
        corrections.provenance = None;
    }
    stabilization_changed(state, strength);
    Ok(())
}

/// The Cancel button (`CancelStabilization`).
pub fn cancel_stabilization(state: &mut AppState) {
    stop_stabilization(state);
    state.corrections.strength = None;
    state.corrections.stabilization_status = "Stabilization analysis canceled.".to_owned();
    sync_session(state);
    state.schedule_preview();
}

/// `UpdateStabilizationLens`.
fn update_stabilization_lens(state: &mut AppState) {
    let lens = stabilization_lens(state);
    if state.corrections.stabilization_lens == lens {
        return;
    }
    stop_stabilization(state);
    let corrections = &mut state.corrections;
    corrections.paths.clear();
    corrections.provenance = None;
    corrections.stabilization_lens = lens.clone();
    if let Some(media) = corrections.media.clone() {
        corrections.configure_stabilization(&media, lens.as_ref());
    }
    if lens.is_none() {
        corrections.strength = None;
    }
    if corrections.strength.is_some() {
        apply_stabilization(state);
    }
}

/// `ApplyStabilizationAsync`: shows the path of the selected strength, or starts its analysis.
fn apply_stabilization(state: &mut AppState) {
    if state.closing {
        return;
    }
    let Some(media) = state.corrections.media.clone() else { return };
    let Some(model) = stabilization_lens(state) else { return };
    if !automatic_stabilization::can_analyze(&media, &model) {
        return;
    }
    state.corrections.stabilization_lens = Some(model.clone());

    let Some(strength) = state.corrections.strength else {
        stop_stabilization(state);
        state.corrections.stabilization_status.clear();
        set_folder_status(state, &media.path, None);
        sync_session(state);
        state.schedule_preview();
        return;
    };
    if let Some(existing) = state.corrections.paths.get(strength) {
        let status = describe_stabilization(existing);
        state.corrections.stabilization_status = status.to_owned();
        set_folder_status(state, &media.path, Some(status));
        sync_session(state);
        state.schedule_preview();
        return;
    }

    let Some(source) = state.corrections.active_source else { return };
    let Some(geometry) = StabilizationGeometry::from(Some(&media), Some(&model)) else { return };
    let detection = state.corrections.detection;
    if let Some(pending) = find_stabilization_job(state, &media.path, &source, &geometry, detection) {
        // One analysis gives both strengths.
        attach_stabilization(state, pending);
        return;
    }

    sync_session(state);
    state.schedule_preview();
    // `QueueStabilization`.
    let path = media.path.clone();
    let cpu_only = state.preferences.cpu_image_processing;
    let id = state.corrections.queue.add(media, model, source, geometry, detection, cpu_only);
    attach_stabilization(state, id);
    set_folder_status(state, &path, Some(WAITING_STATUS));
    start_next_stabilization(state);
}

/// `FindStabilizationJob`: the clip's job when it fits what is asked for; another one is canceled.
fn find_stabilization_job(
    state: &mut AppState,
    path: &str,
    source: &ClipSourceStamp,
    geometry: &StabilizationGeometry,
    detection: StabilizationDetectionMode,
) -> Option<u64> {
    let job = state.corrections.queue.job_for(path)?;
    let id = job.id;
    if job.source == *source && job.geometry == *geometry && job.detection == detection {
        return Some(id);
    }
    cancel_stabilization_job(state, id);
    None
}

/// `AttachStabilization`.
fn attach_stabilization(state: &mut AppState, id: u64) {
    let corrections = &mut state.corrections;
    if let Some(job) = corrections.queue.job(id) {
        corrections.stabilization_status = job.status.clone();
        corrections.visible_job = Some(id);
    }
}

/// `StopStabilization`.
fn stop_stabilization(state: &mut AppState) {
    if let Some(id) = state.corrections.visible_job {
        cancel_stabilization_job(state, id);
    }
}

/// `CancelStabilizationJob`.
fn cancel_stabilization_job(state: &mut AppState, id: u64) {
    let Some(path) = state.corrections.queue.cancel(id) else { return };
    if state.corrections.visible_job == Some(id) {
        state.corrections.visible_job = None;
    }
    set_folder_status(state, &path, None);
}

/// `CancelStabilizationQueue`.
fn cancel_stabilization_queue(state: &mut AppState) {
    for id in state.corrections.queue.ids() {
        cancel_stabilization_job(state, id);
    }
}

/// `SetWorkingFolder`: the Media list shows another folder, so the analyses of the clips of the
/// old one are not shown anywhere any more.
pub fn working_folder_changed(state: &mut AppState) {
    let analysis_canceled = state.corrections.visible_job.is_some();
    cancel_stabilization_queue(state);
    if analysis_canceled {
        state.corrections.stabilization_status = "Analysis canceled. Choose Off, then select a strength to restart.".to_owned();
        sync_session(state);
    }
}

/// `ShowStabilizationProgress`.
fn show_stabilization_progress(state: &mut AppState, id: u64, status: &str) {
    let Some(path) = state.corrections.queue.set_progress(id, status) else { return };
    if state.corrections.visible_job == Some(id) {
        state.corrections.stabilization_status = status.to_owned();
    }
    set_folder_status(state, &path, Some(status));
}

/// `ProcessStabilizationQueueAsync`: starts the worker of the next waiting job.
fn start_next_stabilization(state: &mut AppState) {
    let Some(started) = state.corrections.queue.start_next() else { return };
    show_stabilization_progress(state, started.id, ANALYZING_STATUS);
    state.jobs.emitter.spawn("stabilization", move |emitter| {
        let id = started.id;
        let token = started.cancellation.clone();
        let progress_emitter = emitter.clone();
        // `using var processor = new CudaProgram.ProcessorScope(job.Processor)`.
        let _processor = doublefish_core::gpu::ProcessorScope::new(started.cpu_only);
        let analysis = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut last_percent = -1_i64;
            let mut progress = |value: f64| {
                let percent = (value * 100.0).round() as i64;
                if percent != last_percent {
                    last_percent = percent;
                    progress_emitter.emit(AppEvent::Corrections(CorrectionsEvent::StabilizationProgress { id, percent }));
                }
            };
            automatic_stabilization::analyze_both_with_detection(
                &started.media,
                &started.lens,
                started.detection,
                Some(&mut progress),
                &token,
            )
        }));
        let outcome = match analysis {
            _ if token.is_cancellation_requested() => StabilizationOutcome::Canceled,
            Ok(Ok((standard, prioritize_stability))) => {
                if ClipSourceStamp::read(&started.media.path) == Some(started.source) {
                    StabilizationOutcome::Completed(StabilizationPaths { standard, prioritize_stability })
                } else {
                    StabilizationOutcome::Failed("The clip or its XML settings file changed during analysis.".to_owned())
                }
            }
            Ok(Err(error)) => StabilizationOutcome::Failed(error.to_string()),
            Err(_) => StabilizationOutcome::Failed("The stabilization analysis stopped unexpectedly.".to_owned()),
        };
        emitter.emit(AppEvent::Corrections(CorrectionsEvent::StabilizationFinished { id, outcome }));
    });
}

/// The end of one round of `ProcessStabilizationQueueAsync`.
fn stabilization_finished(state: &mut AppState, id: u64, outcome: StabilizationOutcome) {
    if let Some(job) = state.corrections.queue.finished(id) {
        if !job.cancellation.is_cancellation_requested() {
            match outcome {
                StabilizationOutcome::Completed(paths) => complete_stabilization(state, &job, &paths),
                StabilizationOutcome::Failed(message) => fail_stabilization(state, &job, &message),
                StabilizationOutcome::Canceled => {}
            }
        }
        if state.corrections.visible_job == Some(id) {
            state.corrections.visible_job = None;
        }
    }
    start_next_stabilization(state);
}

/// `CompleteStabilization`.
fn complete_stabilization(state: &mut AppState, job: &StabilizationJob, paths: &StabilizationPaths) {
    let path = job.media.path.clone();
    let provenance = StabilizationProvenance::capture(&job.media, &job.lens, job.detection, paths);
    let corrections = &mut state.corrections;
    if corrections.visible_job == Some(job.id) {
        corrections.paths.merge(paths);
        let Some(result) = corrections.strength.and_then(|strength| corrections.paths.get(strength)) else {
            fail_stabilization(state, job, "The clip did not provide enough reliable motion tracking.");
            return;
        };
        let status = describe_stabilization(result);
        corrections.provenance = provenance;
        corrections.stabilization_status = status.to_owned();
        state.corrections.visible_job = None;
        // `RememberClipEdits`: the result is kept (and saved when the app closes) from now on.
        state.remember_clip_edits();
        set_folder_status(state, &path, Some(status));
        sync_session(state);
        // The session now carries the finished path instead of the pending message.
        crate::resolve_link::refresh_existing(state);
        state.schedule_preview();
    } else if let Some(requested) =
        state.clip_edits.complete_background_stabilization(&path, job.source, &job.geometry, job.detection, paths, provenance)
    {
        let status = paths.get(requested).map_or("Analysis did not find reliable tracking.", describe_stabilization);
        set_folder_status(state, &path, Some(status));
    }
}
/// `FailStabilization`.
fn fail_stabilization(state: &mut AppState, job: &StabilizationJob, error: &str) {
    if state.corrections.visible_job == Some(job.id) {
        state.corrections.strength = None;
        state.corrections.stabilization_status = error.to_owned();
    }
    set_folder_status(state, &job.media.path, Some("Analysis unsuccessful"));
}

/// `RefreshRawStabilizationSource`: the table the R5 C RAW analysis picture is made with was
/// replaced (Tools → RAW colour). Analyses made or being made with the other table start again.
pub fn refresh_raw_stabilization_source(state: &mut AppState) {
    let mut restart = false;
    let stale: Vec<u64> = state
        .corrections
        .queue
        .jobs
        .iter()
        .filter(|job| {
            StabilizationGeometry::from(Some(&job.media), Some(&job.lens))
                .is_some_and(|current| job.geometry.has_different_r5c_raw_table(&current))
        })
        .map(|job| job.id)
        .collect();
    for id in stale {
        restart |= state.corrections.visible_job == Some(id);
        cancel_stabilization_job(state, id);
    }

    if let (Some(media), false) = (state.corrections.media.clone(), state.corrections.paths.is_empty()) {
        let current = StabilizationGeometry::from(Some(&media), stabilization_lens(state).as_ref());
        let replaced = state.clip_edits.get(&media.path).is_some_and(|saved| {
            !saved.analysis.prefer_portable_stabilization
                && match (&saved.analysis.geometry, &current) {
                    (Some(stored), Some(current)) => stored.has_different_r5c_raw_table(current),
                    _ => false,
                }
        });
        if replaced {
            state.corrections.paths.clear();
            state.corrections.provenance = None;
            restart = true;
        }
    }

    if restart && state.corrections.strength.is_some() {
        apply_stabilization(state);
    }
    sync_session(state);
}

// ---- hooks -------------------------------------------------------------------------------------

/// Called every frame: follows what other parts of the window changed (the clip was closed,
/// another calibration source was selected, the Media list was read again).
pub fn tick(state: &mut AppState) {
    leave_clip_if_closed(state);
    if state.corrections.clip_path.is_some() {
        let choice = state.session.as_ref().map(|session| session.choice);
        if choice != state.corrections.seen_choice {
            calibration_changed(state);
        }
    }
    let library = (state.library.generation, state.library.clips.len());
    if library != state.corrections.seen_library {
        state.corrections.seen_library = library;
        restore_folder_statuses(state);
    }
}

pub fn handle_event(state: &mut AppState, event: CorrectionsEvent) {
    leave_clip_if_closed(state);
    match event {
        CorrectionsEvent::ParallaxAnalyzed { generation, result } => parallax_analyzed(state, generation, result),
        CorrectionsEvent::StabilizationProgress { id, percent } => {
            show_stabilization_progress(state, id, &progress_status(percent));
        }
        CorrectionsEvent::StabilizationFinished { id, outcome } => stabilization_finished(state, id, outcome),
    }
    sync_session(state);
}

/// The window closes: cancel analyses.
pub fn shutting_down(state: &mut AppState) {
    if let Some(job) = state.corrections.parallax_job.take() {
        job.cancellation.cancel();
    }
    cancel_stabilization_queue(state);
}

// ---- headless check ----------------------------------------------------------------------------

/// `--smoke-corrections <clip> <outdir> [second clip | --open-only]`: opens the clip as the window does, waits
/// for the alignment analysis on open, runs it again as the button does, starts a stabilization
/// analysis and prints the status lines. With a second clip of the same folder it also checks the
/// queue: the first analysis continues while the second clip is open and waits its turn.
pub fn smoke(clip_path: &str, out_dir: &str, second: Option<&str>) -> Result<(), String> {
    use std::time::{Duration, Instant};

    fn wait_for(state: &mut AppState, what: &str, seconds: u64, done: impl Fn(&AppState) -> bool) -> Result<(), String> {
        let started = Instant::now();
        let mut shown = (String::new(), String::new());
        loop {
            state.handle_events();
            state.tick();
            let now = (state.corrections.parallax_status.clone(), state.corrections.stabilization_status.clone());
            if now != shown {
                if now.0 != shown.0 && !now.0.is_empty() {
                    println!("  [{:6.1}s] alignment: {}", started.elapsed().as_secs_f64(), now.0);
                }
                if now.1 != shown.1 && !now.1.is_empty() {
                    println!("  [{:6.1}s] stabilization: {}", started.elapsed().as_secs_f64(), now.1);
                }
                shown = now;
            }
            if done(state) {
                return Ok(());
            }
            if started.elapsed() > Duration::from_secs(seconds) {
                return Err(format!("Timed out while {what}. Status: {}", state.status));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn save_preview(state: &mut AppState, out_dir: &str, name: &str) -> Result<(), String> {
        let version = state.picture_version;
        state.render_preview_now();
        wait_for(state, "rendering the preview", 600, |state| {
            (state.picture_version != version && state.status == "Preview ready")
                || state.preview_hint.as_deref() == Some("No preview available")
        })?;
        let picture = state.picture.as_deref().map(crate::preview::Picture::from_display).ok_or_else(|| format!("No preview was rendered: {}", state.status))?;
        let path = std::path::Path::new(out_dir).join(name);
        std::fs::write(&path, crate::preview::encode_png(&picture)?).map_err(|error| error.to_string())?;
        println!("preview: {} × {} -> {}", picture.width, picture.height, path.display());
        Ok(())
    }

    fn rows(state: &AppState) -> String {
        let rows: Vec<String> = state
            .library
            .clips
            .iter()
            .filter_map(|clip| clip.stabilization_status.as_ref().map(|status| format!("{}: {status}", clip.name)))
            .collect();
        if rows.is_empty() { "(no status lines)".to_owned() } else { rows.join(" | ") }
    }

    fn open(state: &mut AppState, path: &str, through_folder: bool) -> Result<(), String> {
        if through_folder {
            // As "Open folder…": the analyses of a folder's clips continue while another is open.
            let folder = parent_folder(path).ok_or("The clip has no folder.")?;
            state.open_folder(folder, Some(path.to_owned()));
        } else {
            state.load_clip(path);
        }
        wait_for(state, "opening the clip", 300, |state| !state.is_opening() && state.session.is_some())?;
        println!("opened: {}", state.clip_details);
        // What the saved clip edits brought, before any analysis of this run.
        let saved = state.clip_edits.get(path);
        println!(
            "saved edits: {} · alignment {} (analysis time {:?}) · stabilization paths {:?} · provenance {} · alignment analysis on open {}",
            saved.is_some(),
            saved.and_then(|saved| saved.analysis.parallax.as_ref()).map_or("none".to_owned(), |parallax| format!("{} matches, version {}", parallax.matched_features, parallax.analysis_version)),
            saved.and_then(|saved| saved.analysis.analysis_time).map(|time| time.total_seconds()),
            saved.map(|saved| (saved.analysis.paths.standard.as_ref().map(StabilizationPath::frame_count), saved.analysis.paths.prioritize_stability.as_ref().map(StabilizationPath::frame_count))),
            saved.and_then(|saved| saved.analysis.provenance.as_ref()).map_or("none".to_owned(), |provenance| format!("{} frames, {}…", provenance.frame_count, &provenance.geometry_sha256[..provenance.geometry_sha256.len().min(12)])),
            state.corrections.is_analyzing_parallax()
        );
        if let Some(saved) = saved {
            for (name, path) in [("Standard", &saved.analysis.paths.standard), ("PrioritizeStability", &saved.analysis.paths.prioritize_stability)] {
                if let Some(path) = path {
                    println!("saved path {name}: {} frames from {} · sha256 {}", path.frame_count(), path.first_source_frame(), crate::saved_analysis::path_sha256(path));
                }
            }
            println!("saved geometry version: {:?} · portable stabilization preferred: {}", saved.analysis.geometry.as_ref().map(|geometry| geometry.analysis_version), saved.analysis.prefer_portable_stabilization);
        }
        wait_for(state, "analyzing the alignment on open", 900, |state| !state.corrections.is_analyzing_parallax())?;
        wait_for(state, "rendering the preview", 600, |state| {
            state.status == "Preview ready" || state.preview_hint.as_deref() == Some("No preview available")
        })?;
        let session = state.session.as_ref().ok_or("The clip did not open.")?;
        println!(
            "calibration sources: {}",
            session.clip.choices.iter().filter(|choice| choice.preset_id.is_none()).map(|choice| choice.label()).collect::<Vec<_>>().join(", ")
        );
        println!(
            "alignment: can analyze {} · apply {} · lens applied {} · \"{}\"",
            can_analyze_parallax(session),
            state.corrections.apply_automatic_parallax,
            session.parallax_lens.is_some(),
            state.corrections.parallax_status
        );
        println!(
            "stabilization: picker enabled {} · strength {:?} · detection picker {} · \"{}\"",
            state.corrections.stabilization_picker_enabled,
            state.corrections.strength,
            state.corrections.has_recorded_motion,
            state.corrections.stabilization_status
        );
        println!("trim: \"{}\" – \"{}\" · auto tilt {} · auto roll {}", session.trim_start, session.trim_end, session.auto_tilt, session.auto_roll);
        println!(
            "export layout: {:?} · crop {:?} · lens masks {:?} / {:?} · horizon {} / {} / {}",
            state.export.video_layout,
            state.export.video_crop,
            session.vr_lens_mask(),
            session.theater_lens_mask(),
            session.horizon[0].text,
            session.horizon[1].text,
            session.horizon[2].text
        );
        if let Some(raw) = &session.raw_development {
            println!(
                "RAW development: {:?} / {:?} · white balance {:?} {} K shift {} · ISO {:?} · brightness {} · sharpness {} ({}, {}, {}) · noise reduction {} · aberration {} · illumination {}",
                raw.color_space,
                raw.gamma,
                raw.white_balance,
                raw.color_temperature_kelvin,
                raw.white_balance_shift,
                raw.iso_speed,
                raw.brightness_stops,
                raw.sharpness_enabled,
                raw.sharpness_strength,
                raw.sharpness_fineness,
                raw.sharpness_threshold,
                raw.noise_reduction,
                raw.correct_chromatic_aberration,
                raw.correct_peripheral_illumination
            );
        }
        Ok(())
    }

    let absolute = |path: &str| std::path::absolute(path).map(|path| path.to_string_lossy().into_owned()).map_err(|error| error.to_string());
    let clip_path = absolute(clip_path)?;
    std::fs::create_dir_all(out_dir).map_err(|error| format!("Could not create {out_dir}: {error}"))?;
    let out_dir = absolute(out_dir)?;
    let mut state = AppState::new(None, crate::preferences::AppPreferences::default());
    if let Some(folder) = crate::data_folder_override() {
        state.clip_edits.use_folder(folder);
    }

    // 1. Open: the alignment analysis of a clip seen for the first time.
    open(&mut state, &clip_path, true)?;
    let picture = state.picture.as_deref().map(crate::preview::Picture::from_display).ok_or_else(|| format!("No preview was rendered: {}", state.status))?;
    std::fs::write(std::path::Path::new(&out_dir).join("opened.png"), crate::preview::encode_png(&picture)?)
        .map_err(|error| error.to_string())?;

    if second == Some("--open-only") {
        if let Ok(portable) = std::env::var("DOUBLEFISH_APP_SMOKE_LOAD_PORTABLE") {
            // "Load clip edits…" from a file of the caller: the clip is opened again with its edits.
            crate::portable_ui::begin_load(&mut state, &portable);
            let started = Instant::now();
            while state.clip_edits.transfer.is_busy() {
                state.handle_events();
                state.tick();
                crate::portable_ui::after_frame(&mut state);
                if started.elapsed() > Duration::from_secs(900) {
                    return Err(format!("Timed out while loading portable clip edits. Status: {}", state.status));
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            println!("portable: {}", state.status);
            if let Some(saved) = state.clip_edits.get(&clip_path) {
                for (name, path) in [("Standard", &saved.analysis.paths.standard), ("PrioritizeStability", &saved.analysis.paths.prioritize_stability)] {
                    if let Some(path) = path {
                        println!("loaded path {name}: {} frames from {} · sha256 {}", path.frame_count(), path.first_source_frame(), crate::saved_analysis::path_sha256(path));
                    }
                }
                println!(
                    "loaded: alignment {:?} matches · portable preferred {}/{} · geometry version {:?}",
                    saved.analysis.parallax.as_ref().map(|parallax| parallax.matched_features),
                    saved.analysis.prefer_portable_stabilization,
                    saved.analysis.prefer_portable_parallax,
                    saved.analysis.geometry.as_ref().map(|geometry| geometry.analysis_version)
                );
            }
            println!("after load: alignment \"{}\" · stabilization \"{}\"", state.corrections.parallax_status, state.corrections.stabilization_status);
        }
        let restored = state.corrections.strength.and_then(|strength| state.corrections.paths.get(strength)).map(StabilizationPath::frame_count);
        println!("restored stabilization: strength {:?} · path frames {restored:?} · analysis queued {}", state.corrections.strength, !state.corrections.queue.is_idle());
        println!("smoke-corrections: ok");
        return Ok(());
    }

    // 2. The check box and the button.
    if state.corrections.parallax_lens().is_some() {
        set_apply_parallax(&mut state, false);
        save_preview(&mut state, &out_dir, "alignment_off.png")?;
        set_apply_parallax(&mut state, true);
        save_preview(&mut state, &out_dir, "alignment_on.png")?;
    }
    if state.session.as_ref().is_some_and(can_analyze_parallax) {
        analyze_parallax(&mut state);
        println!("analyze button: running {}", state.corrections.is_analyzing_parallax());
        wait_for(&mut state, "analyzing the alignment", 900, |state| !state.corrections.is_analyzing_parallax())?;
        println!("analyze button: \"{}\"", state.corrections.parallax_status);
    }

    // 3. Stabilization.
    if !state.corrections.stabilization_picker_enabled {
        println!("stabilization unavailable: {}", state.corrections.stabilization_status);
        // Closing writes the clip edits (with `--data-folder`; otherwise they stay in memory).
        if !state.close_requested() {
            return Err("The app did not close cleanly.".to_owned());
        }
        println!("smoke-corrections: ok");
        return Ok(());
    }
    stabilization_changed(&mut state, Some(StabilizationStrength::Standard));
    let export_error = state.session.as_ref().and_then(|session| session.read_settings(true, &state.colour, &state.export, &state.view).err());
    println!(
        "stabilization selected: \"{}\" · cancel button {} · projection {:?} · export says {:?}",
        state.corrections.stabilization_status,
        state.corrections.has_visible_stabilization(),
        state.session.as_ref().map(|session| session.projection),
        export_error
    );
    println!("media list: {}", rows(&state));

    if let Some(second) = second {
        let second = absolute(second)?;
        // The Cancel button, then a new analysis that continues while the second clip is open.
        cancel_stabilization(&mut state);
        println!("canceled: \"{}\" · media list: {}", state.corrections.stabilization_status, rows(&state));
        stabilization_changed(&mut state, Some(StabilizationStrength::Standard));
        println!("selected again: \"{}\" · media list: {}", state.corrections.stabilization_status, rows(&state));
        open(&mut state, &second, false)?;
        println!("media list with the second clip open: {}", rows(&state));
        stabilization_changed(&mut state, Some(StabilizationStrength::PrioritizeStability));
        println!("second clip selected: \"{}\" · media list: {}", state.corrections.stabilization_status, rows(&state));
        let started = Instant::now();
        let mut shown = String::new();
        while !state.corrections.queue.is_idle() {
            state.handle_events();
            state.tick();
            let now = rows(&state);
            if now != shown {
                println!("  [{:6.1}s] media list: {now}", started.elapsed().as_secs_f64());
                shown = now;
            }
            if started.elapsed() > Duration::from_secs(3600) {
                return Err("Timed out while analyzing stabilization.".to_owned());
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        println!("second clip: \"{}\" · path {}", state.corrections.stabilization_status, state.session.as_ref().is_some_and(|session| session.stabilization.is_some()));
        save_preview(&mut state, &out_dir, "second_stabilized.png")?;
        open(&mut state, &clip_path, false)?;
        println!("first clip again · media list: {}", rows(&state));
    } else {
        wait_for(&mut state, "analyzing stabilization", 3600, |state| state.corrections.queue.is_idle())?;
    }

    let session = state.session.as_ref().ok_or("The clip is closed.")?;
    let frames = session.stabilization.as_ref().map(|path| path.frame_count());
    println!(
        "stabilization done: \"{}\" · strength {:?} · path frames {:?} · projection {:?} · media list: {}",
        state.corrections.stabilization_status,
        state.corrections.strength,
        frames,
        session.projection,
        rows(&state)
    );
    if frames.is_none() {
        return Err(format!("No stabilization path: {}", state.corrections.stabilization_status));
    }
    session.read_settings(true, &state.colour, &state.export, &state.view).map_err(|error| format!("Export settings: {error}"))?;
    save_preview(&mut state, &out_dir, "stabilized.png")?;
    stabilization_changed(&mut state, Some(StabilizationStrength::PrioritizeStability));
    println!("other strength: \"{}\" · analysis running {}", state.corrections.stabilization_status, !state.corrections.queue.is_idle());
    stabilization_changed(&mut state, None);
    println!("off: \"{}\" · path {}", state.corrections.stabilization_status, state.session.as_ref().is_some_and(|session| session.stabilization.is_some()));
    for (name, strength) in [("Standard", StabilizationStrength::Standard), ("PrioritizeStability", StabilizationStrength::PrioritizeStability)] {
        if let Some(path) = state.corrections.paths.get(strength) {
            println!("analyzed path {name}: {} frames from {} · sha256 {}", path.frame_count(), path.first_source_frame(), crate::saved_analysis::path_sha256(path));
        }
    }
    if crate::data_folder_override().is_some() {
        // The edits are written when the app closes: leave a strength selected for the next run.
        stabilization_changed(&mut state, Some(StabilizationStrength::Standard));
        if let Ok(portable) = std::env::var("DOUBLEFISH_APP_SMOKE_PORTABLE") {
            // Also "Save clip edits…", to a file of the caller.
            crate::portable_ui::begin_save(&mut state, &portable);
            wait_for(&mut state, "saving portable clip edits", 900, |state| !state.clip_edits.transfer.is_busy())?;
            println!("portable: {}", state.status);
        }
    }

    if !state.close_requested() {
        return Err("The app did not close cleanly.".to_owned());
    }
    println!("smoke-corrections: ok");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use doublefish_core::api::Rational;
    use doublefish_core::corrections::ParallaxSearchQuality;

    fn media(path: &str, seconds: f64) -> MediaInfo {
        MediaInfo {
            path: path.to_owned(),
            width: 8192,
            height: 4096,
            video_codec: "hevc".into(),
            frame_rate: Rational::new(25, 1),
            duration: TimeSpan::from_seconds(seconds),
            reported_video_frame_count: Some((seconds * 25.0) as u32),
            has_matching_video_frame_rates: true,
            ..MediaInfo::default()
        }
    }

    fn lens() -> FactoryLensModel {
        FactoryLensModel {
            source: CalibrationSource::ClipMetadata,
            frame_width_pixels: 8192,
            frame_height_pixels: 4096,
            ..FactoryLensModel::default()
        }
    }

    fn stamp(length: i64) -> ClipSourceStamp {
        ClipSourceStamp { source: crate::clip_edits::SourceFileStamp { length, created_utc: 0, modified_utc: 0 }, sidecar: None }
    }

    #[test]
    fn alignment_inspection_leaves_the_saved_fit_and_clip_edits_untouched() {
        use crate::clip::OpenedClip;
        use doublefish_core::api::ClipCalibrationResult;
        use doublefish_core::corrections::alignment_inspection::AlignmentInspection;
        use std::sync::Arc;

        let mut state = AppState::new(None, crate::preferences::AppPreferences::default());
        let source = media("source.mp4", 12.0);
        let factory = lens();
        let clip = OpenedClip {
            media: source.clone(),
            calibration: ClipCalibrationResult { model: Some(factory.clone()), ..Default::default() },
            choices: Vec::new(), initial_choice: None, is_cinema_raw: false, raw_capabilities: Default::default(),
            calibration_details: Vec::new(), has_camera_attitude: false, has_recorded_motion: false,
            source_video_issue: None, details: String::new(), metadata: Vec::new(),
        };
        let mut session = ClipSession::new(clip, &mut state.export);
        session.trim_start = "1.25".into();
        session.trim_end = "6.5".into();
        session.timeline = 3.5;
        state.session = Some(session);

        let mut corrected = factory.clone();
        corrected.right_eye.roll_degrees = 0.6;
        let saved = AutomaticParallaxResult::new(corrected, 52, 0.55, 0.05);
        let original_time = TimeSpan::from_seconds(1.75);
        let corrections = &mut state.corrections;
        corrections.clip_path = Some(source.path.clone());
        corrections.media = Some(source);
        corrections.strength = Some(StabilizationStrength::PrioritizeStability);
        corrections.automatic_parallax = Some(saved.clone());
        corrections.apply_automatic_parallax = false;
        corrections.parallax_analysis_time = Some(original_time);
        corrections.parallax_job = Some(ParallaxJob {
            action: ParallaxAction::Inspect, generation: 42, cancellation: CancellationTokenSource::new(), analysis_time: original_time,
        });
        let before = capture_for_clip_edits(&state).unwrap();
        let image = AlignmentInspection { source_frame: 44, matches: Vec::new(), width: 1, height: 1, gray: vec![0] };
        let recovered = AutomaticParallaxResult { inspection: Some(Arc::new(image)), ..saved };
        parallax_analyzed(&mut state, 42, Ok(Some(Box::new(recovered))));
        assert!(state.corrections.inspector.open());
        inspect_parallax(&mut state);
        assert!(!state.corrections.is_analyzing_parallax(), "opening a prepared inspector does not start another analysis");
        assert_eq!(capture_for_clip_edits(&state).unwrap(), before);
        let session = state.session.as_ref().unwrap();
        assert_eq!((session.trim_start.as_str(), session.trim_end.as_str(), session.timeline), ("1.25", "6.5", 3.5));
        assert!(session.parallax_lens.is_none(), "a saved but disabled alignment stays disabled");
    }

    fn add(queue: &mut StabilizationQueue, path: &str) -> u64 {
        let lens = lens();
        let geometry = StabilizationGeometry::from(None, Some(&lens)).unwrap();
        queue.add(media(path, 20.0), lens, stamp(1), geometry, StabilizationDetectionMode::PrioritizeSpeed, false)
    }

    /// With the sample Cinema RAW Light recording (private media, read only): everything EOS VR
    /// Utility saves beside a clip is taken over when the clip is opened for the first time
    /// (`ImportReferenceClipEdits`): export format and crop, trim, lens masks, horizon, RAW
    /// development, and the stabilization strength to analyze.
    #[test]
    fn the_edits_of_an_eos_vr_utility_file_are_imported() {
        use doublefish_core::api::{RawColorSpace, TheaterCrop, VideoOutputLayout};
        use std::time::{Duration, Instant};

        let Some(clip) = std::env::var_os("DOUBLEFISH_TEST_R5C_CLIP") else {
            println!("Sidecar import test skipped: set DOUBLEFISH_TEST_R5C_CLIP.");
            return;
        };
        let clip = std::path::PathBuf::from(clip);
        assert!(clip.is_file(), "DOUBLEFISH_TEST_R5C_CLIP must name an existing file");
        if doublefish_core::ffmpeg::ffmpeg_installation::try_locate().is_none() {
            println!("Sidecar import test skipped: FFmpeg is unavailable.");
            return;
        }
        let clip = std::path::absolute(&clip).unwrap().to_string_lossy().into_owned();
        let mut state = AppState::new(None, crate::preferences::AppPreferences::default());
        state.load_clip(&clip);
        let started = Instant::now();
        while state.is_opening() || state.corrections.is_analyzing_parallax() {
            state.handle_events();
            state.tick();
            assert!(started.elapsed() < Duration::from_secs(900), "the clip did not open: {}", state.status);
            std::thread::sleep(Duration::from_millis(10));
        }
        let (media, capabilities) = {
            let session = state.session.as_ref().unwrap_or_else(|| panic!("the clip did not open: {}", state.status));
            (session.clip.media.clone(), session.clip.raw_capabilities)
        };
        let defaults = state.raw.last_raw_development.clone().expect("a CRM clip has RAW development settings");

        // The `Configuration` element of a file whose every choice differs from the defaults.
        let count = media.reported_video_frame_count.map(i64::from).unwrap_or_else(|| media.estimated_frame_count());
        assert!(count >= 5, "the sidecar fixture needs at least five frames");
        let (first, last) = doublefish_core::timing::source_timecode_readout::selection(&media, Some((1, 3)))
            .expect("the sidecar fixture needs a countable timecode");
        let configuration = XElement::parse(&format!(
            "<Configuration><TotalFrames>{count}</TotalFrames><InPoint>{first}</InPoint><OutPoint>{last}</OutPoint>\
             <HorizontalCorrection><Tilt>OFF</Tilt><Roll>ON</Roll></HorizontalCorrection>\
             <ManualHorizontalCorrection><Pan>15</Pan><Tilt>-20</Tilt><Roll>5</Roll></ManualHorizontalCorrection>\
             <LensMask>OFF</LensMask><ImageStabilization><Status>ON</Status><Mode>1</Mode><Mode2>1</Mode2></ImageStabilization>\
             <ExportFormat>3DSBS</ExportFormat><Crop>8_9</Crop><LensMask3DSBS>ON</LensMask3DSBS>\
             <RAWDevParams><WBSetting>Custom</WBSetting><ColorTemperature>6500</ColorTemperature><WBShift>2.0</WBShift>\
             <Exposure>0.50</Exposure><ColorSpace>BT709</ColorSpace><Gamma>CanonLog3</Gamma><ISOSetting>Record</ISOSetting>\
             <ISOSpeed>800</ISOSpeed><Sharpness2><Status>ON</Status><Strength>3</Strength><Fineness>4</Fineness>\
             <Threshold>1</Threshold></Sharpness2><Noise>2</Noise><ChromaticAberration>ON</ChromaticAberration>\
             <PeripheralIllumination>ON</PeripheralIllumination></RAWDevParams></Configuration>",
        ))
        .unwrap();
        let read = Some(&configuration);
        let expected_raw = eos_vr_clip_sidecar::read_raw_development(read, &media, &defaults, capabilities)
            .expect("the engine reads the RAW development of the file");
        let expected_trim = eos_vr_clip_sidecar::read_trim(read, &media).expect("the engine reads the trim of the file");
        let expected_masks = eos_vr_clip_sidecar::read_lens_masks(read);
        let expected_horizon = eos_vr_clip_sidecar::read_manual_horizon(read).expect("the engine reads the horizon of the file");
        assert_eq!(expected_raw.color_space, RawColorSpace::Bt709, "the file asks for something other than the default");
        assert_ne!(expected_raw, defaults);

        state.corrections.sidecar = Some(configuration.clone());
        let imported = import_reference_clip_edits(&mut state);
        assert_eq!(imported, Some(StabilizationStrength::PrioritizeStability));
        assert_eq!((state.export.video_layout, state.export.video_crop), (VideoOutputLayout::StereoTheater, TheaterCrop::Tall));
        let session = state.session.as_ref().unwrap();
        let seconds = |time: Option<TimeSpan>| time.map_or_else(String::new, |time| crate::session::format_trim_seconds(time.total_seconds()));
        assert_eq!((session.trim_start.clone(), session.trim_end.clone()), (seconds(expected_trim.r#in), seconds(expected_trim.out)));
        assert!(!session.trim_start.is_empty() && !session.trim_end.is_empty());
        assert_eq!((Some(session.vr_lens_mask()), Some(session.theater_lens_mask())), expected_masks);
        assert_eq!((session.auto_tilt, session.auto_roll), (false, true));
        let horizon: Vec<f64> = session.horizon.iter().map(|angle| angle.slider).collect();
        assert_eq!(horizon, [expected_horizon.yaw_degrees, expected_horizon.pitch_degrees, expected_horizon.roll_degrees]);
        assert_eq!(horizon, [-1.5, -2.0, 0.5]);
        // The RAW Dev tab holds what the engine read (quick development is a preference, not a clip edit).
        let shown = session.raw_development.clone().expect("the RAW development was set");
        let quick = shown.quick_development;
        assert_eq!(shown, doublefish_core::api::RawDevelopmentSettings { quick_development: quick, ..expected_raw });
        // What the file brought is the clip's starting point: nothing to save yet.
        state.remember_clip_edits();
        assert!(!state.clip_edits.has_pending_saves());
        state.close_requested();
    }

    #[test]
    fn one_analysis_runs_at_a_time_in_the_order_asked() {
        let mut queue = StabilizationQueue::default();
        let first = add(&mut queue, "D:\\clips\\A.MP4");
        let second = add(&mut queue, "D:\\clips\\B.MP4");
        assert_eq!(queue.job(first).unwrap().status, "Waiting for analysis");
        assert_eq!(queue.job_for("d:\\CLIPS\\b.mp4").map(|job| job.id), Some(second), "paths compare without case");

        assert_eq!(queue.start_next().map(|started| started.id), Some(first));
        assert!(queue.start_next().is_none(), "the second waits for the first");
        assert_eq!(queue.set_progress(second, "x"), None, "only the running job reports progress");
        assert_eq!(queue.set_progress(first, "Analyzing stabilization… 40%").as_deref(), Some("D:\\clips\\A.MP4"));
        assert_eq!(queue.job(first).unwrap().status, "Analyzing stabilization… 40%");

        assert_eq!(queue.finished(first).map(|job| job.id), Some(first));
        assert_eq!(queue.start_next().map(|started| started.id), Some(second));
        assert!(queue.finished(second).is_some());
        assert!(queue.is_idle() && queue.start_next().is_none());
    }

    #[test]
    fn a_canceled_running_job_holds_the_queue_until_its_worker_ends() {
        let mut queue = StabilizationQueue::default();
        let first = add(&mut queue, "a.mp4");
        let second = add(&mut queue, "b.mp4");
        let third = add(&mut queue, "c.mp4");
        let started = queue.start_next().unwrap();

        // A waiting job leaves at once.
        assert_eq!(queue.cancel(second).as_deref(), Some("b.mp4"));
        assert_eq!(queue.cancel(second), None, "canceling twice does nothing");

        assert_eq!(queue.cancel(first).as_deref(), Some("a.mp4"));
        assert!(started.cancellation.is_cancellation_requested());
        assert!(queue.job_for("a.mp4").is_none());
        assert!(queue.start_next().is_none(), "the canceled analysis still occupies the worker");
        assert_eq!(queue.set_progress(first, "late"), None);
        assert!(queue.finished(first).is_none(), "its result is dropped");
        assert_eq!(queue.start_next().map(|started| started.id), Some(third));
        assert_eq!(queue.ids(), [third]);
    }

    #[test]
    fn alignment_result_texts() {
        let mut result = AutomaticParallaxResult::new(lens(), 312, 0.1234, 0.0149);
        assert_eq!(describe_parallax(&result, false), "312 matches · median vertical error 0.12° to 0.01°");
        result.reference_quality = Some(ParallaxSearchQuality {
            source_frame: 524,
            passed_gate: true,
            detection_ratio: 1.0,
            score: 1.0,
            reprojection_error_pixels: 1.236,
        });
        assert_eq!(describe_parallax(&result, false), "Frame 525 · 312 matches · alignment error 1.24 px");
        assert_eq!(describe_parallax(&result, true), "312 matches · alignment error 1.24 px");
    }

    #[test]
    fn alignment_status_explains_why_analysis_is_unavailable() {
        let result = AutomaticParallaxResult::new(lens(), 40, 0.5, 0.1);
        let none = ParallaxSituation::default();
        assert_eq!(parallax_status_text(true, None, false, false, none), "");
        assert_eq!(parallax_status_text(true, None, false, true, none), "A saved stereo alignment is available.");
        assert_eq!(parallax_status_text(true, Some(&result), false, true, none), describe_parallax(&result, false));

        let sidecar = ParallaxSituation { selected_is_sidecar: true, has_sidecar_choice: true, has_factory: true, selected_is_factory: false };
        assert_eq!(parallax_status_text(false, None, false, true, sidecar), "Using the stereo alignment saved alongside this clip.");
        let preset = ParallaxSituation { selected_is_sidecar: false, ..sidecar };
        assert_eq!(
            parallax_status_text(false, None, false, true, preset),
            "In Advanced corrections, select “Saved stereo alignment” as the calibration source."
        );
        let other = ParallaxSituation { has_factory: true, ..none };
        assert_eq!(
            parallax_status_text(false, None, false, false, other),
            "In Advanced corrections, select the clip’s factory calibration to analyze stereo alignment."
        );
        let unsupported = ParallaxSituation { has_factory: true, selected_is_factory: true, ..none };
        assert_eq!(
            parallax_status_text(false, None, false, false, unsupported),
            "Automatic analysis is unavailable for this clip’s lens or recording mode."
        );
        assert_eq!(
            parallax_status_text(false, None, false, false, none),
            "Automatic alignment needs factory lens data embedded in this file."
        );
    }

    #[test]
    fn alignment_needs_the_factory_calibration_selected() {
        let factory = lens();
        let video = media("a.mp4", 20.0);
        let photo = MediaInfo { is_still_image: true, ..media("a.jpg", 0.0) };
        assert!(can_analyze_parallax_for(&photo, false, Some(&factory), Some(&factory)));
        assert!(can_analyze_parallax_for(&video, true, Some(&factory), Some(&factory)), "Cinema RAW Light");
        assert!(!can_analyze_parallax_for(&photo, false, Some(&factory), None), "a lens preset is selected");
        let corrected = FactoryLensModel { has_reference_parallax_correction: true, ..factory.clone() };
        assert!(!can_analyze_parallax_for(&photo, false, Some(&factory), Some(&corrected)), "the saved alignment is selected");
        let design = FactoryLensModel { source: CalibrationSource::LensDefault, ..factory.clone() };
        assert!(!can_analyze_parallax_for(&photo, false, Some(&design), Some(&design)), "built-in lens design");
        assert!(!can_analyze_parallax_for(&photo, false, None, None));
    }

    #[test]
    fn stabilization_needs_ten_seconds_and_factory_calibration() {
        let factory = lens();
        assert_eq!(stabilization_availability(&media("a.mp4", 20.0), Some(&factory)), (true, ""));
        assert_eq!(
            stabilization_availability(&media("a.mp4", 20.0), None),
            (false, "Image stabilization requires supported factory lens calibration.")
        );
        assert_eq!(
            stabilization_availability(&media("a.mp4", 10.0), Some(&factory)),
            (false, "Image stabilization requires more than 10 seconds of footage.")
        );
        let other_size = FactoryLensModel { frame_width_pixels: 4096, ..factory };
        assert!(!stabilization_availability(&media("a.mp4", 20.0), Some(&other_size)).0);
    }

    #[test]
    fn stabilization_texts() {
        let still = StabilizationPath::new(0, &[Rotation::NONE; 3], None).unwrap();
        assert_eq!(describe_stabilization(&still), "Analysis complete. No camera correction was applied.");
        let moved = StabilizationPath::new(5, &[Rotation::NONE, Rotation::new(0.0, 0.25, 0.0)], None).unwrap();
        assert_eq!(describe_stabilization(&moved), "Stabilization applied.");
        assert_eq!(progress_status(45), "Analyzing stabilization… 45%");

        let mut paths = StabilizationPaths::default();
        assert!(paths.is_empty() && paths.get(StabilizationStrength::Standard).is_none());
        paths.merge(&StabilizationPaths { standard: Some(moved.clone()), prioritize_stability: None });
        paths.merge(&StabilizationPaths { standard: None, prioritize_stability: Some(still.clone()) });
        assert_eq!(paths.get(StabilizationStrength::Standard), Some(&moved));
        assert_eq!(paths.get(StabilizationStrength::PrioritizeStability), Some(&still));
    }

    #[test]
    fn manual_offsets_carry_over_to_the_aligned_eye() {
        let original = EyeCalibration { yaw_degrees: 0.5, ..EyeCalibration::new(2000.0, 2100.0, 1900.0, 190.0) };
        let mut edited = original;
        edited.center_x_pixels += 3.0;
        edited.roll_degrees = -1.5;
        edited.radius_pixels = 1.0;
        let corrected = EyeCalibration { yaw_degrees: 0.75, pitch_degrees: 0.1, ..EyeCalibration::new(2004.5, 2098.0, 1900.0, 190.0) };
        let eye = apply_manual_offsets(&corrected, &original, &edited);
        assert_eq!((eye.center_x_pixels, eye.center_y_pixels), (2007.5, 2098.0));
        assert_eq!((eye.yaw_degrees, eye.pitch_degrees, eye.roll_degrees), (0.75, 0.1, -1.5));
        assert_eq!(eye.radius_pixels, 1900.0, "the circle size comes from the aligned lens");
    }

    #[test]
    fn media_list_rows_and_source_stamps() {
        let mut clips = vec![FolderClip::new("D:\\clips\\A.MP4"), FolderClip::new("D:\\clips\\B.MP4")];
        set_row_status(&mut clips, "d:\\clips\\b.mp4", Some("Waiting for analysis"));
        assert_eq!(clips[1].stabilization_status.as_deref(), Some("Waiting for analysis"));
        set_row_status(&mut clips, "D:\\clips\\B.MP4", None);
        set_row_status(&mut clips, "D:\\clips\\C.MP4", Some("x"));
        assert!(clips.iter().all(|clip| clip.stabilization_status.is_none()));

        let folder = std::env::temp_dir().join(format!("doublefish-app-corrections-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let clip = folder.join("clip.mp4").to_string_lossy().into_owned();
        assert_eq!(ClipSourceStamp::read(&clip), None);
        std::fs::write(&clip, b"12345").unwrap();
        let first = ClipSourceStamp::read(&clip).unwrap();
        assert_eq!((first.source.length, first.sidecar.is_none()), (5, true));
        std::fs::write(format!("{clip}.XML"), b"<VideoClip/>").unwrap();
        let second = ClipSourceStamp::read(&clip).unwrap();
        assert_ne!(first, second, "a settings file beside the clip changes the stamp");
        assert!(folders_match(&folder.to_string_lossy(), &format!("{}\\", folder.to_string_lossy().to_uppercase())) || cfg!(not(windows)));
        let _ = std::fs::remove_dir_all(&folder);
    }
}
