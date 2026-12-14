//! Port of `src/DoubleFish.App/MainWindow.BatchExport.cs`, `BatchVideoFormatPicker.cs`, the batch
//! parts of `ExportPanel.VideoPreferences.cs` and `ExportPanel.ValidateBatchClip`: "Export multiple…".
//!
//! As in the WPF app, every selected clip is loaded into the window in turn, in the background
//! (`AppState::load_clip`: probe, calibration, saved clip edits, stereo alignment, stabilization),
//! its job is built from the fields as a single export would build it, and the first clip is
//! loaded again at the end. Only so does a clip get the corrections it would get when exported on
//! its own. `poll` drives this once per frame; nothing here waits on the UI thread.
//!
//! One difference in the mechanics: the WPF panel stops following the R5 C format families while
//! a batch is prepared and changes its own pickers to the batch format. Here the panel of the
//! window is left to follow the clips as when the user opens them, and the batch format is
//! applied to a copy from which the job is read.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use doublefish_core::api::{AudioMode, MediaInfo, Rational, VideoCodec, VideoOutputLayout};
use doublefish_core::ffmpeg::preview_renderer;

use crate::app::{warnings_question, AppState, ConfirmKind, Confirmation, EditorTab};
use crate::clip::file_name;
use crate::export_panel::ExportPanelState;
use crate::export_queue::ExportJob;
use crate::preferences::{ExportSizeSelection, R5CVideoExportPreferences, VideoExportFormat};

/// What a batch worker reports. Clips are opened by the window's own jobs, so there is nothing yet.
pub enum BatchEvent {}

pub fn handle_event(_state: &mut AppState, event: BatchEvent) {
    match event {}
}

/// One row of the clip picker.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchClip {
    pub path: String,
    pub name: String,
}

/// The two entries of "Layout to configure".
pub const FORMAT_FAMILIES: [(&str, VideoOutputLayout); 2] =
    [("3D VR (180° and 360°)", VideoOutputLayout::Stereo180), ("3D Theater", VideoOutputLayout::StereoTheater)];

/// How long the end of a preparation waits for the preview of the clip that is shown again.
const PREVIEW_PATIENCE: Duration = Duration::from_secs(60);

fn paths_match(first: &str, second: &str) -> bool {
    first.eq_ignore_ascii_case(second)
}

fn get_format(formats: &R5CVideoExportPreferences, family: VideoOutputLayout) -> Option<&VideoExportFormat> {
    if family == VideoOutputLayout::StereoTheater { formats.stereo_theater.as_ref() } else { formats.stereo_vr.as_ref() }
}

/// `ExportPanel.SupportsEditingPreset`.
fn supports_editing_preset(media: &MediaInfo) -> bool {
    preview_renderer::is_cinema_raw(media)
        && media.width == 8192
        && media.height == 4320
        && media.bit_depth == 12
        && media.frame_rate == Rational::new(60000, 1001)
}

/// `ExportPanel.ValidateBatchClip`. `editing_preset_active` is the state of the panel when the
/// batch started.
pub fn validate_batch_clip(editing_preset_active: bool, media: &MediaInfo) -> Result<(), String> {
    if editing_preset_active && !supports_editing_preset(media) {
        return Err(format!("The 8K NVIDIA editing preset is unavailable for {}.", file_name(&media.path)));
    }
    Ok(())
}

/// The filter of `BatchCandidates`: the same kind of media as the open clip, and only Cinema RAW
/// clips while the 8K NVIDIA editing preset is active.
pub fn is_candidate(path: &str, is_photo: bool, open_is_still: bool, editing_preset_active: bool) -> bool {
    is_photo == open_is_still
        && (!editing_preset_active
            || std::path::Path::new(path).extension().is_some_and(|extension| extension.eq_ignore_ascii_case("crm")))
}

/// `BatchCandidates`.
pub fn candidates(state: &AppState) -> Vec<BatchClip> {
    let Some(session) = &state.session else { return Vec::new() };
    let open_is_still = session.clip.media.is_still_image;
    let editing_preset = state.export.is_editing_preset_active();
    state
        .library
        .clips
        .iter()
        .filter(|clip| is_candidate(&clip.path, clip.is_photo, open_is_still, editing_preset))
        .map(|clip| BatchClip { path: clip.path.clone(), name: clip.name.clone() })
        .collect()
}

/// `UpdateBatchExportButton`: the button shows when more than one clip could be exported together.
pub fn shows_button(state: &AppState) -> bool {
    let Some(session) = &state.session else { return false };
    let open_is_still = session.clip.media.is_still_image;
    let editing_preset = state.export.is_editing_preset_active();
    state.library.clips.iter().filter(|clip| is_candidate(&clip.path, clip.is_photo, open_is_still, editing_preset)).count() > 1
}

/// `ExportPanel.CanChooseBatchVideoFormats`.
pub fn can_choose_batch_video_formats(state: &AppState) -> bool {
    let Some(session) = &state.session else { return false };
    let media = &session.clip.media;
    let lens = session.defaults.as_ref().and_then(|defaults| defaults.lens_model.as_ref());
    media.is_r5c_dual_fisheye(lens) && !media.is_still_image && !state.export.is_editing_preset_active()
}

/// `BatchVideoFormatPicker`: "Use separate VR and Theater formats" and the format of each family.
#[derive(Clone, Debug)]
pub struct BatchVideoFormatPicker {
    /// `_formatEditor`: a panel of its own that shows the format of the family being configured.
    pub editor: ExportPanelState,
    pub separate: bool,
    editing_family: VideoOutputLayout,
    stereo_vr: VideoExportFormat,
    stereo_theater: VideoExportFormat,
}

impl BatchVideoFormatPicker {
    /// `export` is the panel of the open clip (`InitializeBatchFormatEditor` sets the same clip).
    pub fn new(export: &ExportPanelState, common: &VideoExportFormat, saved: Option<&R5CVideoExportPreferences>) -> Self {
        let mut editor = export.clone();
        let saved_theater = saved.and_then(|saved| saved.stereo_theater.as_ref()).unwrap_or(common);
        edit_batch_video_format(&mut editor, VideoOutputLayout::StereoTheater, saved_theater);
        let stereo_theater = editor.capture_video_format();
        let saved_vr = saved.and_then(|saved| saved.stereo_vr.as_ref()).unwrap_or(common);
        edit_batch_video_format(&mut editor, VideoOutputLayout::Stereo180, saved_vr);
        let stereo_vr = editor.capture_video_format();
        BatchVideoFormatPicker { editor, separate: false, editing_family: VideoOutputLayout::Stereo180, stereo_vr, stereo_theater }
    }

    pub fn editing_family(&self) -> VideoOutputLayout {
        self.editing_family
    }

    /// The handler of "Layout to configure".
    pub fn select_family(&mut self, family: VideoOutputLayout) {
        self.store_selected_format();
        self.editing_family =
            if family == VideoOutputLayout::StereoTheater { VideoOutputLayout::StereoTheater } else { VideoOutputLayout::Stereo180 };
        let format =
            if self.editing_family == VideoOutputLayout::StereoTheater { &self.stereo_theater } else { &self.stereo_vr }.clone();
        edit_batch_video_format(&mut self.editor, self.editing_family, &format);
    }

    fn store_selected_format(&mut self) {
        let format = self.editor.capture_video_format();
        if self.editing_family == VideoOutputLayout::StereoTheater {
            self.stereo_theater = format;
        } else {
            self.stereo_vr = format;
        }
    }

    /// `ReadSelection`: nothing unless the box is ticked.
    pub fn read_selection(&mut self) -> Option<R5CVideoExportPreferences> {
        if !self.separate {
            return None;
        }
        self.store_selected_format();
        Some(R5CVideoExportPreferences {
            stereo_vr: Some(self.stereo_vr.clone()),
            stereo_theater: Some(self.stereo_theater.clone()),
        })
    }
}

/// `ExportPanel.EditBatchVideoFormat`.
fn edit_batch_video_format(editor: &mut ExportPanelState, family: VideoOutputLayout, format: &VideoExportFormat) {
    let _ = editor.set_video_layout(family);
    editor.apply_video_format(format, None);
}

/// The "Export multiple clips" dialog (`ChooseBatchClips`).
#[derive(Clone, Debug)]
pub struct BatchPicker {
    pub candidates: Vec<BatchClip>,
    pub selected: Vec<bool>,
    pub formats: Option<BatchVideoFormatPicker>,
}

impl BatchPicker {
    pub fn selected_count(&self) -> usize {
        self.selected.iter().filter(|selected| **selected).count()
    }

    pub fn select_all(&mut self) {
        self.selected.iter_mut().for_each(|selected| *selected = true);
    }

    pub fn selected_clips(&self) -> Vec<BatchClip> {
        self.candidates.iter().zip(&self.selected).filter(|(_, selected)| **selected).map(|(clip, _)| clip.clone()).collect()
    }
}

struct BuiltJob {
    job: ExportJob,
    warnings: Vec<String>,
    overwrite: bool,
}

/// Where a preparation stands.
enum Phase {
    /// The clip at `index` is next: it is loaded unless it is the clip of the window.
    Next,
    /// The window is opening the clip at `index`, or its analyses still run.
    Loading,
    /// "Confirm lens preset" for the clip at `index`, whose job is built.
    Question(Confirmation, BuiltJob),
    /// All clips are done: the first clip is shown again (the `finally` of `PrepareBatchAsync`).
    Restoring { since: Instant },
}

/// A running preparation (`PrepareBatchAsync`).
struct Preparation {
    selected: Vec<BatchClip>,
    destination: String,
    index: usize,
    phase: Phase,
    original_path: String,
    original_name: String,
    original_is_still: bool,
    editing_preset_active: bool,
    common_format: VideoExportFormat,
    requested_size: ExportSizeSelection,
    shared_audio: Option<AudioMode>,
    layout_formats: Option<R5CVideoExportPreferences>,
    sources: HashSet<String>,
    outputs: HashSet<String>,
    jobs: Vec<ExportJob>,
    warnings: Vec<String>,
    replacements: Vec<String>,
    failure: Option<String>,
    cancelled: bool,
}

/// The state of the clip picker and of a running preparation.
#[derive(Default)]
pub struct BatchState {
    pub picker: Option<BatchPicker>,
    preparation: Option<Preparation>,
    /// The length of the queue before the batch and the number of its jobs, until the questions
    /// before queueing are answered.
    awaiting_queue: Option<(usize, usize)>,
}

impl BatchState {
    /// `_preparingBatch`: the window belongs to the preparation; its controls are not available.
    pub fn is_preparing(&self) -> bool {
        self.preparation.is_some()
    }

    /// The "Confirm lens preset" question of the clip being prepared.
    pub fn question(&self) -> Option<&Confirmation> {
        match self.preparation.as_ref().map(|preparation| &preparation.phase) {
            Some(Phase::Question(question, _)) => Some(question),
            _ => None,
        }
    }

    /// `CancelBatchButton` is shown: clips are still being prepared.
    pub fn can_cancel(&self) -> bool {
        self.preparation.as_ref().is_some_and(|preparation| !matches!(preparation.phase, Phase::Restoring { .. }))
    }
}

/// `ExportMultiple`, up to the clip picker.
pub fn export_multiple(state: &mut AppState) {
    if state.stereo.matching {
        state.export_notice = Some(crate::stereo::MATCH_PENDING.into());
        return;
    }
    if state.batch.is_preparing() || state.batch.picker.is_some() || state.closing {
        return;
    }
    let Some(session) = &state.session else { return };
    let open_path = session.clip.media.path.clone();
    let candidates = candidates(state);
    if candidates.len() < 2 {
        return;
    }
    let formats = can_choose_batch_video_formats(state).then(|| {
        let common = state.export.capture_video_format();
        let saved = state.export.capture_r5c_video_export_preferences();
        BatchVideoFormatPicker::new(&state.export, &common, saved.as_ref())
    });
    let selected = candidates.iter().map(|clip| paths_match(&clip.path, &open_path)).collect();
    state.batch.picker = Some(BatchPicker { candidates, selected, formats });
}

/// "Cancel" in the clip picker.
pub fn close_picker(state: &mut AppState) {
    state.batch.picker = None;
}

/// "Continue…" was pressed and an output folder chosen: `PrepareBatchAsync`.
pub fn start_preparation(state: &mut AppState, destination: &str) {
    let Some(mut picker) = state.batch.picker.take() else { return };
    let selected = picker.selected_clips();
    let layout_formats = picker.formats.as_mut().and_then(BatchVideoFormatPicker::read_selection);
    prepare(state, selected, destination, layout_formats);
}

/// Starts preparing `selected` for `destination`. `layout_formats` is the answer of the format
/// picker: separate formats for the VR and the Theater layouts of R5 C movies.
pub fn prepare(
    state: &mut AppState,
    selected: Vec<BatchClip>,
    destination: &str,
    layout_formats: Option<R5CVideoExportPreferences>,
) {
    if state.batch.is_preparing() || state.closing || selected.is_empty() {
        return;
    }
    let Some(session) = &state.session else { return };
    let (original_path, original_is_still) = (session.clip.media.path.clone(), session.clip.media.is_still_image);
    // `BeginBatchFormats`: the format of the open clip's family is remembered first.
    let _ = state.export.capture_r5c_video_export_preferences();
    state.export_notice = None;
    state.batch.preparation = Some(Preparation {
        selected,
        destination: destination.to_owned(),
        index: 0,
        phase: Phase::Next,
        original_path,
        original_name: state.export.output_name.clone(),
        original_is_still,
        editing_preset_active: state.export.is_editing_preset_active(),
        common_format: state.export.capture_video_format(),
        requested_size: state.export.capture_size_settings(),
        shared_audio: state.export.audio,
        layout_formats,
        sources: state.library.clips.iter().map(|clip| clip.path.to_lowercase()).collect(),
        outputs: HashSet::new(),
        jobs: Vec::new(),
        warnings: Vec::new(),
        replacements: Vec::new(),
        failure: None,
        cancelled: false,
    });
    poll(state);
}

/// True while the clip of the window still waits for an analysis its export needs: the stereo
/// alignment of a clip opened for the first time, or a saved stabilization being prepared
/// (`AnalyzeParallaxAsync` and `PrepareBatchStabilizationAsync` are awaited in the WPF app).
fn analyses_running(state: &AppState) -> bool {
    let waits_for_stabilization = state.session.as_ref().is_some_and(|session| session.stabilization_pending.is_some())
        && state.corrections.has_visible_stabilization();
    state.corrections.is_analyzing_parallax() || waits_for_stabilization
}

impl Preparation {
    /// Moves the preparation as far as it can go without waiting. False when it has ended.
    fn step(&mut self, state: &mut AppState) -> bool {
        loop {
            let finished = self.cancelled || self.failure.is_some() || self.index >= self.selected.len();
            match &self.phase {
                Phase::Question(..) => {
                    self.show_progress(state);
                    return true;
                }
                Phase::Restoring { since } => {
                    let shown = state.picture.is_some() || !state.clip_usable() || since.elapsed() > PREVIEW_PATIENCE;
                    if state.is_opening() || !shown {
                        return true;
                    }
                    self.restore_fields(state);
                    return false;
                }
                Phase::Next | Phase::Loading if finished => {
                    // `if (!PathsMatch(originalPath, _inputPath) || PreviewFrame.Source is null)`.
                    let shows_original =
                        state.session.as_ref().is_some_and(|session| paths_match(&session.clip.media.path, &self.original_path));
                    if !shows_original || state.is_opening() || state.picture.is_none() {
                        state.load_clip(&self.original_path);
                    }
                    self.phase = Phase::Restoring { since: Instant::now() };
                }
                Phase::Next => {
                    let clip = &self.selected[self.index];
                    let shown = state.session.as_ref().is_some_and(|session| paths_match(&session.clip.media.path, &clip.path));
                    if !shown || state.is_opening() {
                        state.load_clip(&clip.path);
                    }
                    self.phase = Phase::Loading;
                    self.show_progress(state);
                }
                Phase::Loading => {
                    if state.is_opening() {
                        return true;
                    }
                    let clip = self.selected[self.index].clone();
                    let opened = state.session.as_ref().is_some_and(|session| paths_match(&session.clip.media.path, &clip.path));
                    let media = state.session.as_ref().filter(|_| opened).map(|session| session.clip.media.clone());
                    let invalid = media.and_then(|media| validate_batch_clip(self.editing_preset_active, &media).err());
                    if !opened || !state.clip_usable() || invalid.is_some() {
                        let reason = invalid.unwrap_or_else(|| state.status.clone());
                        self.failure = Some(format!("{}: Couldn’t open this clip. {reason}", clip.name));
                        continue;
                    }
                    // `LoadClipAsync(renderPreview: false)`: the clip is not drawn while it is prepared.
                    if !paths_match(&clip.path, &self.original_path) {
                        state.stop_preview();
                    }
                    self.show_progress(state);
                    if analyses_running(state) {
                        return true;
                    }
                    match self.build_job(state, &clip) {
                        Ok(built) => match estimated_calibration_question(state) {
                            Some(question) => self.phase = Phase::Question(question, built),
                            None => self.accept(built),
                        },
                        Err(message) => self.failure = Some(format!("{}: {message}", clip.name)),
                    }
                }
            }
        }
    }

    fn show_progress(&self, state: &mut AppState) {
        let clip = &self.selected[self.index];
        state.set_status(format!("Preparing export {} of {} · {}", self.index + 1, self.selected.len(), clip.name));
    }

    /// The job is part of the batch; on to the next clip.
    fn accept(&mut self, built: BuiltJob) {
        if built.overwrite {
            self.replacements.push(built.job.file_name());
        }
        self.warnings.extend(built.warnings);
        self.jobs.push(built.job);
        self.index += 1;
        self.phase = Phase::Next;
    }

    /// The body of the loop of `PrepareBatchAsync` for the clip the window shows.
    fn build_job(&mut self, state: &mut AppState, clip: &BatchClip) -> Result<BuiltJob, String> {
        const DIFFERENT_SETTINGS: &str = "This clip needs different export settings. Export it separately.";
        let session = state.session.as_ref().ok_or("Open a clip first.")?;
        let media = session.clip.media.clone();
        if media.is_still_image != self.original_is_still {
            return Err(DIFFERENT_SETTINGS.to_owned());
        }

        // The batch format, on a copy of the panel (see the top of this file).
        let mut panel = state.export.clone();
        let applied_size = match &self.layout_formats {
            None => {
                if !media.is_still_image {
                    panel.apply_video_format(&self.common_format, self.shared_audio);
                    if panel.codec as i32 != self.common_format.codec {
                        return Err(DIFFERENT_SETTINGS.to_owned());
                    }
                }
                panel.restore_size_settings(&self.requested_size)
            }
            Some(formats) => {
                let layout_format = panel.r5c_video_format_family().and_then(|family| get_format(formats, family));
                let format = layout_format.unwrap_or(&self.common_format).clone();
                panel.apply_video_format(&format, self.shared_audio)
            }
        };
        let mut warnings = Vec::new();
        if !applied_size {
            warnings.push(
                "Some clip layouts do not support the selected output resolution. Those clips will use the first available resolution."
                    .to_owned(),
            );
        }

        let settings = session.read_settings(true, &state.colour, &panel, &state.view)?;
        let encoder = if media.is_still_image { None } else { Some(panel.read_encoder()?) };
        let output_path = panel.read_output_path_for_clip(&self.destination)?;
        state.queue.validate_paths(&clip.path, &output_path)?;
        let key = output_path.to_lowercase();
        if self.sources.contains(&key) {
            return Err("An output path matches a source in the Media list. Choose another output folder.".to_owned());
        }
        if !self.outputs.insert(key) {
            return Err("Two selected clips have the same output name. Export them separately with different names.".to_owned());
        }

        let overwrite = encoder.as_ref().is_none_or(|encoder| encoder.codec != VideoCodec::DpxSequence)
            && std::path::Path::new(&output_path).is_file();
        // `create_export_job` reads the layout and the neural upscaling from the panel of the window.
        std::mem::swap(&mut state.export, &mut panel);
        let created = state.create_export_job(&media, &output_path, settings, encoder, overwrite);
        std::mem::swap(&mut state.export, &mut panel);
        let (job, clip_warnings) = created?;
        warnings.extend(clip_warnings);
        Ok(BuiltJob { job, warnings, overwrite })
    }

    /// The first clip is back: its size, format and name, and the Export tab.
    fn restore_fields(&self, state: &mut AppState) {
        let shows_original =
            state.session.as_ref().is_some_and(|session| paths_match(&session.clip.media.path, &self.original_path));
        if shows_original {
            if self.editing_preset_active && !state.export.is_editing_preset_active() {
                // A clip without the preset's source format was opened and the panel left the preset.
                let _ = state.export.toggle_nvidia_editing_preset();
            } else if self.layout_formats.is_none() {
                state.export.restore_size_settings(&self.requested_size);
            } else {
                state.export.apply_video_format(&self.common_format, self.shared_audio);
            }
            state.export.output_name = self.original_name.clone();
        }
        state.tab = EditorTab::Export;
    }
}

/// `ConfirmEstimatedCalibrationForExport` for the clip of the window.
fn estimated_calibration_question(state: &AppState) -> Option<Confirmation> {
    let session = state.session.as_ref()?;
    let choice = session.selected_choice().filter(|choice| choice.preset_id.is_some())?;
    (!session.estimated_calibration_confirmed).then(|| Confirmation {
        kind: ConfirmKind::EstimatedCalibration,
        title: "Confirm lens preset".to_owned(),
        message: format!(
            "The “{}” preset uses estimated lens calibration. Use this preset to export {}?",
            choice.label(),
            file_name(&session.clip.media.path)
        ),
    })
}

/// The answer to "Confirm lens preset" for the clip being prepared.
pub fn answer_question(state: &mut AppState, yes: bool) {
    let Some(mut preparation) = state.batch.preparation.take() else { return };
    if let Phase::Question(_, built) = std::mem::replace(&mut preparation.phase, Phase::Next) {
        let clip = preparation.selected[preparation.index].clone();
        if yes {
            if let Some(session) = state.session.as_mut().filter(|session| paths_match(&session.clip.media.path, &clip.path)) {
                session.estimated_calibration_confirmed = true;
            }
            preparation.accept(built);
        } else {
            // The window shows where the preset is chosen, as after a single export.
            state.tab = EditorTab::Correction;
            if let Some(session) = &mut state.session {
                session.advanced_open = true;
            }
            preparation.failure =
                Some(format!("{}: Open the clip and choose or confirm its lens preset, then try the batch again.", clip.name));
        }
    }
    state.batch.preparation = Some(preparation);
    poll(state);
}

/// `CancelBatchPreparation`.
pub fn cancel_preparation(state: &mut AppState) {
    let Some(preparation) = &mut state.batch.preparation else { return };
    if matches!(preparation.phase, Phase::Restoring { .. }) {
        return;
    }
    preparation.cancelled = true;
    if matches!(preparation.phase, Phase::Question(..)) {
        preparation.phase = Phase::Next;
    }
    // `_clipOperation?.Cancel()`: the clip being opened is given up.
    if let Some((_, operation)) = state.opening.take() {
        operation.cancel();
    }
    state.set_status("Cancelling batch preparation…");
}

/// The distinct texts, in their first order (`Distinct`).
pub fn distinct(texts: Vec<String>) -> Vec<String> {
    let mut seen = Vec::new();
    for text in texts {
        if !seen.contains(&text) {
            seen.push(text);
        }
    }
    seen
}

/// The text of "Replace existing exports".
pub fn replacements_message(replacements: &[String]) -> String {
    let shown: Vec<&str> = replacements.iter().take(8).map(String::as_str).collect();
    format!(
        "Replace {} existing file(s) in this folder when the new exports complete?\n\n{}{}",
        replacements.len(),
        shown.join("\n"),
        if replacements.len() > 8 { "\n…" } else { "" }
    )
}

/// The end of `ExportMultiple`: the notice, or the questions and the queue.
fn finish(state: &mut AppState, preparation: Preparation) {
    if let Some(failure) = preparation.failure {
        state.export_notice = Some(failure);
        state.set_status("Batch export needs attention.");
        return;
    }
    if preparation.cancelled || preparation.jobs.is_empty() {
        state.set_status("Batch preparation cancelled.");
        return;
    }

    let jobs = preparation.jobs;
    let mut questions = Vec::new();
    if let Some(question) = warnings_question(distinct(preparation.warnings), &jobs) {
        questions.push(question);
    }
    if !preparation.replacements.is_empty() {
        questions.push(Confirmation {
            kind: ConfirmKind::Overwrite,
            title: "Replace existing exports".to_owned(),
            message: replacements_message(&preparation.replacements),
        });
    }
    state.batch.awaiting_queue = Some((state.queue.jobs.len(), jobs.len()));
    state.ask_then_enqueue(jobs, questions);
}

/// Called every frame: moves a running preparation on, and says so once the batch is queued.
pub fn poll(state: &mut AppState) {
    if let Some(mut preparation) = state.batch.preparation.take() {
        if preparation.step(state) {
            state.batch.preparation = Some(preparation);
        } else {
            finish(state, preparation);
        }
    }

    let Some((before, count)) = state.batch.awaiting_queue else { return };
    if state.pending_export.is_some() {
        return;
    }
    state.batch.awaiting_queue = None;
    if state.queue.jobs.len() >= before + count {
        state.set_status(format!("Added {count} clips to the export queue."));
    }
}

/// `--smoke-batch <folder> <outdir>`: "Export multiple…" without a window. Opens the folder, gives
/// every movie a five-frame trim the way a user would (open the clip, set the out point), then
/// selects all clips in the picker, prepares them for `out_dir`, answers the questions with Yes,
/// runs the queue and checks every output. Photos of the folder are a second batch of their own.
pub fn smoke(folder: &str, out_dir: &str) -> Result<(), String> {
    fn pump(state: &mut AppState, what: &str, seconds: u64, done: impl Fn(&mut AppState) -> bool) -> Result<(), String> {
        let started = Instant::now();
        loop {
            state.handle_events();
            state.tick();
            poll(state);
            if done(state) {
                return Ok(());
            }
            if started.elapsed() > Duration::from_secs(seconds) {
                return Err(format!("Timed out while {what}. Status: {}", state.status));
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    fn open(state: &mut AppState, path: &str) -> Result<(), String> {
        state.load_clip(path);
        pump(state, "opening a clip", 300, |state| !state.is_opening() && !analyses_running(state))?;
        if !state.editor_enabled() {
            return Err(format!("{} cannot be exported: {}", file_name(path), state.status));
        }
        Ok(())
    }

    let absolute = |path: &str| std::path::absolute(path).map(|path| path.to_string_lossy().into_owned()).map_err(|error| error.to_string());
    let folder = absolute(folder)?;
    std::fs::create_dir_all(out_dir).map_err(|error| format!("Could not create {out_dir}: {error}"))?;
    let out_dir = absolute(out_dir)?;

    let mut state = AppState::new(None, crate::preferences::AppPreferences::default());
    state.open_paths(vec![folder.clone()]);
    pump(&mut state, "reading the folder", 300, |state| !state.library.clips.is_empty() && !state.is_opening() && state.session.is_some())?;
    println!("folder: {} ({})", folder, state.library.summary());

    let mut batches = 0;
    for photos in [false, true] {
        let clips: Vec<String> =
            state.library.clips.iter().filter(|clip| clip.is_photo == photos).map(|clip| clip.path.clone()).collect();
        if clips.len() < 2 {
            continue;
        }
        batches += 1;
        for path in &clips {
            open(&mut state, path)?;
            if let Some(session) = state.session.as_mut().filter(|_| !photos) {
                session.trim_end = crate::session::format_trim_seconds(5.0 * session.frame_seconds() + 1e-7);
            }
        }
        // Opening the first clip again stores the edits of the last one, as in the window.
        open(&mut state, &clips[0])?;
        state.tab = EditorTab::Export;
        if !shows_button(&state) {
            return Err("The \"Export multiple…\" button is not shown.".to_owned());
        }

        export_multiple(&mut state);
        let picker = state.batch.picker.as_mut().ok_or("The clip picker did not open.")?;
        println!(
            "picker: {} candidates, {} selected at first, format picker: {}",
            picker.candidates.len(),
            picker.selected_count(),
            picker.formats.is_some()
        );
        picker.select_all();
        let before = state.queue.jobs.len();
        start_preparation(&mut state, &out_dir);
        if !state.batch.is_preparing() {
            return Err(format!("The preparation did not start: {}", state.status));
        }
        let progress = std::cell::RefCell::new(String::new());
        pump(&mut state, "preparing the batch", 1800, |state| {
            if state.status.starts_with("Preparing export ") && *progress.borrow() != state.status {
                println!("status: {}", state.status);
                progress.replace(state.status.clone());
            }
            if let Some(question) = state.batch.question().cloned() {
                println!("confirming: {} · {}", question.title, question.message);
                answer_question(state, true);
            }
            !state.batch.is_preparing()
        })?;
        if state.status == "Batch export needs attention." || state.status == "Batch preparation cancelled." {
            return Err(format!("{} {}", state.status, state.export_notice.clone().unwrap_or_default()));
        }
        let shown = state.session.as_ref().map(|session| session.clip.media.path.clone()).unwrap_or_default();
        if !paths_match(&shown, &clips[0]) {
            return Err(format!("The window shows {shown} after the preparation, not {}.", clips[0]));
        }
        while let Some(question) = state.pending_export.as_ref().map(|pending| pending.questions[0].clone()) {
            println!("confirming: {} · {}", question.title, question.message.replace('\n', " | "));
            state.answer_export_question(true);
        }
        poll(&mut state);
        println!("status: {}", state.status);
        if state.queue.jobs.len() != before + clips.len() {
            return Err(format!("{} jobs were queued for {} clips.", state.queue.jobs.len() - before, clips.len()));
        }

        pump(&mut state, "exporting", 3600, |state| !state.queue.is_busy())?;
        for (job, source) in state.queue.jobs[before..].iter().zip(&clips) {
            if !job.is_complete {
                return Err(format!("{}: {}\n{}", job.file_name(), job.status, job.failure_details.clone().unwrap_or_default()));
            }
            if !paths_match(&job.input_path, source) {
                return Err(format!("{} was made from {} instead of {source}.", job.file_name(), job.input_path));
            }
            let stem = std::path::Path::new(source).file_stem().map(|stem| stem.to_string_lossy().into_owned()).unwrap_or_default();
            if !job.file_name().starts_with(&stem) || !job.output_path.starts_with(&out_dir) {
                return Err(format!("{} is not named after {source} in {out_dir}.", job.output_path));
            }
            let size = std::fs::metadata(&job.output_path).map_err(|error| format!("{} is missing: {error}", job.output_path))?.len();
            let output = doublefish_core::ffmpeg::media_probe::probe(&job.output_path, &doublefish_core::CancellationToken::none())
                .map_err(|error| format!("{} cannot be read: {error}", job.output_path))?;
            let frames = output.reported_video_frame_count.map_or_else(|| output.estimated_frame_count(), i64::from);
            println!(
                "export: {} <- {} · {} · {} × {} · {} frame(s) · {size} bytes",
                job.file_name(),
                file_name(source),
                job.status,
                output.width,
                output.height,
                if output.is_still_image { 1 } else { frames }
            );
            if size == 0 || (!photos && frames != 5) {
                return Err(format!("{} should hold five frames.", job.file_name()));
            }
        }
    }
    if batches == 0 {
        return Err("The folder needs at least two movies or two JPEG photos.".to_owned());
    }
    if !state.close_requested() {
        return Err("The app did not close cleanly.".to_owned());
    }
    println!("smoke-batch: ok ({batches} batch(es))");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::{CalibrationChoice, OpenedClip};
    use crate::library::FolderClip;
    use crate::preferences::AppPreferences;
    use crate::preview::Picture;
    use crate::session::ClipSession;
    use doublefish_core::api::{ClipCalibrationResult, ConversionSettings, RawDevelopmentCapabilities};
    use doublefish_core::lenses::lens_presets;
    use doublefish_core::TimeSpan;

    /// A folder of the running test (each test has its own thread). Its clips are empty files
    /// (an export request checks that its source exists): the tests put the clips into the
    /// window as its own open job would.
    fn folder() -> std::path::PathBuf {
        let thread: String = format!("{:?}", std::thread::current().id()).chars().filter(char::is_ascii_digit).collect();
        std::env::temp_dir().join(format!("doublefish-app-batch-{}-{thread}", std::process::id()))
    }

    /// Creates the test's folder with an `out` folder in it, and removes both at the end.
    struct Folders;

    impl Folders {
        fn new() -> Folders {
            std::fs::create_dir_all(folder().join("out")).unwrap();
            for name in ["a.mp4", "b.mp4", "c.mp4"] {
                std::fs::write(folder().join(name), b"").unwrap();
            }
            Folders
        }
    }

    impl Drop for Folders {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(folder());
        }
    }

    fn media(name: &str) -> MediaInfo {
        MediaInfo {
            path: folder().join(name).to_string_lossy().into_owned(),
            width: 3840,
            height: 1920,
            video_codec: "h264".into(),
            pixel_format: "yuv420p".into(),
            bit_depth: 8,
            frame_rate: Rational::new(25, 1),
            duration: TimeSpan::from_seconds(10.0),
            reported_video_frame_count: Some(250),
            has_matching_video_frame_rates: true,
            ..MediaInfo::default()
        }
    }

    fn opened(media: MediaInfo) -> OpenedClip {
        let choices: Vec<CalibrationChoice> = lens_presets::all()
            .iter()
            .map(|preset| CalibrationChoice {
                saved_label: preset.name.clone(),
                preset_id: Some(preset.id.clone()),
                settings: ConversionSettings::create_default(&media, preset),
                keep_detected_radius: true,
            })
            .collect();
        let initial = choices.iter().position(|choice| choice.preset_id.as_deref() == Some(lens_presets::GENERIC_180_ID));
        OpenedClip {
            media,
            calibration: ClipCalibrationResult::default(),
            is_cinema_raw: false,
            raw_capabilities: RawDevelopmentCapabilities::default(),
            choices,
            initial_choice: initial,
            calibration_details: Vec::new(),
            has_camera_attitude: false,
            has_recorded_motion: false,
            source_video_issue: None,
            details: String::new(),
            metadata: Vec::new(),
        }
    }

    /// What the window's open job does when it has read `name`: the clip is shown, with a picture.
    fn window_opens(state: &mut AppState, name: &str, confirmed: bool) {
        let clip = opened(media(name));
        state.export.set_clip(&clip.media, None);
        let size = state.export.capture_size_settings();
        let mut session = ClipSession::new(clip, &mut state.export);
        state.export.complete_clip_format(&size);
        session.estimated_calibration_confirmed = confirmed;
        state.session = Some(session);
        state.opening = None;
        state.picture = Some(Picture { width: 2, height: 1, rgb: vec![0; 6] }.display());
    }

    /// A window with `names[0]` open and all of `names` in the Media list.
    fn state_with(names: &[&str]) -> AppState {
        let mut state = AppState::new(None, AppPreferences::default());
        window_opens(&mut state, names[0], true);
        state.library.clips = names.iter().map(|name| FolderClip::new(&media(name).path)).collect();
        state
    }

    fn clip(name: &str) -> BatchClip {
        BatchClip { path: media(name).path, name: name.to_owned() }
    }

    fn out() -> String {
        folder().join("out").to_string_lossy().into_owned()
    }

    #[test]
    fn candidates_are_the_same_kind_of_media() {
        assert!(is_candidate("a.mp4", false, false, false));
        assert!(!is_candidate("a.jpg", true, false, false));
        assert!(is_candidate("a.jpg", true, true, false));
        assert!(!is_candidate("a.mp4", false, true, false));
        // With the 8K NVIDIA editing preset only Cinema RAW clips.
        assert!(!is_candidate("a.mp4", false, false, true));
        assert!(is_candidate("a.CRM", false, false, true));

        let mut state = state_with(&["a.mp4", "b.mp4", "c.jpg"]);
        let names: Vec<String> = candidates(&state).into_iter().map(|clip| clip.name).collect();
        assert_eq!(names, ["a.mp4", "b.mp4"]);
        assert!(shows_button(&state));
        export_multiple(&mut state);
        let picker = state.batch.picker.as_ref().expect("the picker opens");
        assert_eq!(picker.selected, [true, false], "the open clip is selected");
        assert!(picker.formats.is_none(), "no R5 C movie: no format picker");

        let mut single = state_with(&["a.mp4", "c.jpg"]);
        assert!(!shows_button(&single));
        export_multiple(&mut single);
        assert!(single.batch.picker.is_none());
    }

    #[test]
    fn the_picker_selects_and_reads_clips() {
        let mut picker = BatchPicker { candidates: vec![clip("a.mp4"), clip("b.mp4")], selected: vec![false, true], formats: None };
        assert_eq!(picker.selected_count(), 1);
        assert_eq!(picker.selected_clips(), [clip("b.mp4")]);
        picker.select_all();
        assert_eq!(picker.selected_count(), 2);
    }

    #[test]
    fn replacement_question_lists_eight_names() {
        let names: Vec<String> = (1..=9).map(|number| format!("clip{number}.mp4")).collect();
        assert_eq!(
            replacements_message(&names[..2]),
            "Replace 2 existing file(s) in this folder when the new exports complete?\n\nclip1.mp4\nclip2.mp4"
        );
        let long = replacements_message(&names);
        assert!(long.starts_with("Replace 9 existing file(s)"));
        assert!(long.ends_with("clip8.mp4\n…"));
        assert_eq!(distinct(vec!["a".into(), "b".into(), "a".into()]), ["a", "b"]);
    }

    #[test]
    fn the_editing_preset_must_fit_every_clip() {
        assert_eq!(validate_batch_clip(false, &media("b.mp4")), Ok(()));
        assert_eq!(
            validate_batch_clip(true, &media("b.mp4")),
            Err("The 8K NVIDIA editing preset is unavailable for b.mp4.".to_owned())
        );
    }

    #[test]
    fn the_format_picker_keeps_one_format_per_family() {
        let state = state_with(&["a.mp4", "b.mp4"]);
        let common = state.export.capture_video_format();
        let saved = R5CVideoExportPreferences {
            stereo_vr: None,
            stereo_theater: Some(VideoExportFormat { codec: VideoCodec::ProRes422HQ as i32, ..common.clone() }),
        };
        let mut picker = BatchVideoFormatPicker::new(&state.export, &common, Some(&saved));
        assert_eq!(picker.read_selection(), None, "one format for all unless the box is ticked");
        assert_eq!(picker.editing_family(), VideoOutputLayout::Stereo180);
        assert_eq!(picker.editor.codec as i32, common.codec);

        picker.separate = true;
        picker.editor.set_codec(VideoCodec::H264, false);
        picker.select_family(VideoOutputLayout::StereoTheater);
        assert_eq!(picker.editor.codec, VideoCodec::ProRes422HQ, "the saved Theater format");
        assert_eq!(picker.editor.container, ".mov");
        picker.select_family(VideoOutputLayout::Stereo180);
        assert_eq!(picker.editor.codec, VideoCodec::H264, "the edit of the VR format was kept");

        let selection = picker.read_selection().expect("separate formats");
        assert_eq!(selection.stereo_vr.as_ref().map(|format| format.codec), Some(VideoCodec::H264 as i32));
        assert_eq!(selection.stereo_theater.as_ref().map(|format| format.codec), Some(VideoCodec::ProRes422HQ as i32));
        assert_eq!(selection.stereo_theater.map(|format| format.container), Some(".mov".to_owned()));
    }

    #[test]
    fn a_batch_queues_one_job_per_clip_named_after_its_source() {
        let _folders = Folders::new();
        let mut state = state_with(&["a.mp4", "b.mp4", "c.mp4"]);
        state.export.output_name = "my own name".to_owned();
        if let Some(session) = &mut state.session {
            session.trim_end = "0.2".to_owned();
        }
        prepare(&mut state, vec![clip("a.mp4"), clip("b.mp4"), clip("c.mp4")], &out(), None);
        // The open clip needs no loading; the window is opening the next one.
        assert!(state.batch.is_preparing() && state.batch.can_cancel(), "{} {:?}", state.status, state.export_notice);
        assert!(state.is_opening());
        assert_eq!(state.status, "Preparing export 2 of 3 · b.mp4");
        poll(&mut state);
        assert_eq!(state.status, "Preparing export 2 of 3 · b.mp4", "nothing moves while the clip is being opened");

        window_opens(&mut state, "b.mp4", false);
        poll(&mut state);
        let question = state.batch.question().expect("a clip opened with a lens preset asks first").clone();
        assert_eq!(question.title, "Confirm lens preset");
        assert!(question.message.ends_with("Use this preset to export b.mp4?"), "{}", question.message);
        answer_question(&mut state, true);
        assert_eq!(state.status, "Preparing export 3 of 3 · c.mp4");
        window_opens(&mut state, "c.mp4", true);
        poll(&mut state);

        // The first clip is opened again before anything is queued.
        assert!(state.batch.is_preparing() && !state.batch.can_cancel());
        assert!(state.is_opening() && state.queue.jobs.is_empty());
        window_opens(&mut state, "a.mp4", true);
        // The jobs are queued but not started: these files do not exist.
        state.closing = true;
        poll(&mut state);
        assert!(!state.batch.is_preparing());
        while state.pending_export.is_some() {
            state.answer_export_question(true);
        }
        poll(&mut state);
        assert_eq!(state.status, "Added 3 clips to the export queue.");
        let outputs: Vec<String> = state.queue.jobs.iter().map(|job| job.file_name()).collect();
        assert_eq!(outputs, ["a_vr180.mp4", "b_vr180.mp4", "c_vr180.mp4"]);
        assert!(state.queue.jobs.iter().all(|job| job.output_path.starts_with(&out())));
        assert_eq!(state.export.output_name, "my own name", "the name typed for the open clip is back");
        assert_eq!(state.tab, EditorTab::Export);
        // Each clip keeps its own trim: only the first had one.
        let trims: Vec<bool> = state
            .queue
            .jobs
            .iter()
            .map(|job| match &job.work {
                crate::export_queue::ExportWork::Video(request) => request.settings.trim.out.is_some(),
                _ => false,
            })
            .collect();
        assert_eq!(trims, [true, false, false]);
        state.queue.cancel_all();
    }

    /// Finishes a preparation that has failed or was cancelled: the first clip is shown again.
    fn first_clip_returns(state: &mut AppState, name: &str) {
        assert!(state.batch.is_preparing(), "the first clip is loaded again first");
        window_opens(state, name, true);
        poll(state);
        assert!(!state.batch.is_preparing());
    }

    #[test]
    fn declining_the_lens_preset_stops_the_batch() {
        let _folders = Folders::new();
        let mut state = state_with(&["a.mp4", "b.mp4"]);
        prepare(&mut state, vec![clip("a.mp4"), clip("b.mp4")], &out(), None);
        window_opens(&mut state, "b.mp4", false);
        poll(&mut state);
        answer_question(&mut state, false);
        first_clip_returns(&mut state, "a.mp4");
        assert_eq!(state.status, "Batch export needs attention.");
        assert_eq!(
            state.export_notice.as_deref(),
            Some("b.mp4: Open the clip and choose or confirm its lens preset, then try the batch again.")
        );
        assert!(state.queue.jobs.is_empty());
        assert_eq!(state.tab, EditorTab::Export);
    }

    #[test]
    fn a_clip_that_cannot_be_opened_stops_the_batch() {
        let _folders = Folders::new();
        let mut state = state_with(&["a.mp4", "b.mp4"]);
        prepare(&mut state, vec![clip("b.mp4"), clip("a.mp4")], &out(), None);
        assert_eq!(state.status, "Preparing export 1 of 2 · b.mp4");
        // The window's open job failed: no clip, and its message in the status line.
        state.opening = None;
        state.session = None;
        state.set_status("No video stream.");
        poll(&mut state);
        first_clip_returns(&mut state, "a.mp4");
        assert_eq!(state.export_notice.as_deref(), Some("b.mp4: Couldn’t open this clip. No video stream."));
        assert_eq!(state.status, "Batch export needs attention.");
        assert!(state.queue.jobs.is_empty());
    }

    #[test]
    fn cancelling_drops_the_prepared_jobs() {
        let _folders = Folders::new();
        let mut state = state_with(&["a.mp4", "b.mp4"]);
        prepare(&mut state, vec![clip("a.mp4"), clip("b.mp4")], &out(), None);
        cancel_preparation(&mut state);
        assert_eq!(state.status, "Cancelling batch preparation…");
        assert!(!state.is_opening(), "the clip being opened is given up");
        poll(&mut state);
        assert!(!state.batch.can_cancel());
        first_clip_returns(&mut state, "a.mp4");
        assert_eq!(state.status, "Batch preparation cancelled.");
        assert!(state.queue.jobs.is_empty() && state.pending_export.is_none());

        // Cancelling while a question waits.
        prepare(&mut state, vec![clip("a.mp4"), clip("b.mp4")], &out(), None);
        window_opens(&mut state, "b.mp4", false);
        poll(&mut state);
        assert!(state.batch.question().is_some());
        cancel_preparation(&mut state);
        assert!(state.batch.question().is_none());
        poll(&mut state);
        first_clip_returns(&mut state, "a.mp4");
        assert_eq!(state.status, "Batch preparation cancelled.");
    }

    #[test]
    fn outputs_must_not_collide() {
        let _folders = Folders::new();
        // The destination is the folder of the sources and a source has the name of an output.
        let mut state = state_with(&["a.mp4", "b.mp4", "a_vr180.mp4"]);
        let destination = folder().to_string_lossy().into_owned();
        prepare(&mut state, vec![clip("a.mp4"), clip("b.mp4")], &destination, None);
        // The window still shows the first clip with its picture: nothing is loaded again.
        assert!(!state.batch.is_preparing());
        assert_eq!(
            state.export_notice.as_deref(),
            Some("a.mp4: An output path matches a source in the Media list. Choose another output folder.")
        );
        assert_eq!(state.status, "Batch export needs attention.");
        assert!(state.queue.jobs.is_empty());
    }
}
