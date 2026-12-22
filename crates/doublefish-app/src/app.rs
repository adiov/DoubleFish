//! The application state and what the window's commands do: `MainWindow.xaml.cs` without the
//! widgets. `ui.rs` draws this state and calls these methods; worker threads report through
//! `jobs::AppEvent`, handled in `AppState::handle_event`.

use std::time::{Duration, Instant};

use doublefish_core::api::{EncoderOptions, ExportRequest, MediaInfo, ProjectionMode, VideoCodec};
use doublefish_core::ffmpeg::preview_renderer::PreviewFrameCache;
use doublefish_core::ffmpeg::{ffmpeg_installation, media_probe};
use doublefish_core::lenses::circle_detector;
use doublefish_core::CancellationTokenSource;

use crate::clip::{self, file_name, parent_folder, OpenedClip};
use crate::export_panel::{ExportPanelState, PanelEffects};
use crate::export_queue::{self, ExportJob, ExportQueue, ExportWork};
use crate::jobs::{AppEvent, DetectedCircles, Jobs};
use crate::library::{Library, LibraryEvent};
use crate::playback::{self, PlaybackEvent};
use crate::preferences::AppPreferences;
use crate::preview::{self, AppError, DisplayPicture};
use crate::session::{read_export_warnings, ClipSession, ColourModel, PreviewView, PreviewWidthChoice};

/// The text of the "Unsaved clip edits" question (`TrySaveClipEditsOnClose`).
const UNSAVED_CLIP_EDITS_QUESTION: &str = "Some clip edits could not be saved. The source files may have changed or the app’s settings folder may be unavailable. Close and discard the unsaved edits?";

/// The delay between the last edit and the frame render (`_seekTimer`).
const PREVIEW_DELAY: Duration = Duration::from_millis(250);
const EMPTY_PREVIEW_HINT: &str = "Select a video or photo in Media to preview it.";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EditorTab {
    Correction,
    RawDevelopment,
    Colour,
    Export,
}

/// One question before an export is queued.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConfirmKind {
    /// "Confirm lens preset".
    EstimatedCalibration,
    /// "Check export settings".
    Warnings,
    /// "Replace existing export".
    Overwrite,
    /// "Exports in progress" when the window is closed.
    CloseWithExports,
    /// "Unsaved clip edits" when the window is closed and a file of saved edits cannot be written.
    UnsavedClipEdits,
}

#[derive(Clone, Debug)]
pub struct Confirmation {
    pub kind: ConfirmKind,
    pub title: String,
    pub message: String,
}

/// Jobs that wait for the user's answers.
pub struct PendingExport {
    pub jobs: Vec<ExportJob>,
    pub questions: Vec<Confirmation>,
}

pub struct AppState {
    pub preferences: AppPreferences,
    pub jobs: Jobs,
    pub status: String,
    pub status_tooltip: Option<String>,
    pub update: Option<crate::updates::Release>,
    pub ffmpeg_setup: crate::ffmpeg_setup::Setup,

    pub library: Library,
    pub session: Option<ClipSession>,
    /// The line under the title.
    pub clip_details: String,
    pub clip_tooltip: Option<String>,
    pub opening: Option<(u64, CancellationTokenSource)>,
    generation: u64,
    pub output_folder: Option<String>,
    pub preferred_preset_id: Option<String>,

    pub export: ExportPanelState,
    pub colour: ColourModel,
    pub view: PreviewView,
    pub zoom_actual_pixels: bool,
    pub tab: EditorTab,
    pub export_notice: Option<String>,

    /// The frame on screen and a counter that changes with it (the UI uploads it as a texture).
    pub picture: Option<DisplayPicture>,
    /// Geometry of the displayed frame, which may predate a change to the preview settings.
    pub picture_is_spherical: bool,
    pub picture_version: u64,
    pub preview_hint: Option<String>,
    preview_due: Option<Instant>,
    preview_cache: PreviewFrameCache,
    // The timeline moved during a render. The next render takes the latest position.
    seek_pending: bool,
    preview_job: Option<(u64, CancellationTokenSource)>,
    playback_job: Option<(u64, CancellationTokenSource)>,
    detect_job: Option<(u64, CancellationTokenSource)>,
    pub mute: bool,
    pub volume: f32,

    pub queue: ExportQueue,
    pub selected_job: Option<u64>,
    /// The job that was just queued, until the queue has scrolled to it (`ExportList.ScrollIntoView`).
    pub scroll_to_job: Option<u64>,
    pub pending_export: Option<PendingExport>,
    pub close_question: Option<Confirmation>,
    pub closing: bool,
    /// Set when the window may close (no export runs, or the user agreed to cancel them).
    pub allow_close: bool,
    pub clip_edits: crate::clip_edits::ClipEditsStore,
    /// False for the smoke run and tests: they must not rewrite the user's preferences.
    pub persist_preferences: bool,
    /// Normal windows refresh existing Resolve links. Check runs leave recordings alone.
    pub update_resolve_links: bool,
    pub plugin_install_running: bool,
    /// The RAW Dev tab (raw_development.rs).
    pub raw: crate::raw_development::RawState,
    /// Stereo alignment and stabilization (corrections.rs).
    pub corrections: crate::corrections::CorrectionsState,
    pub stereo: crate::stereo::StereoState,
    /// "Export multiple…" (batch.rs).
    pub batch: crate::batch::BatchState,
    /// The sound of the playing preview (audio.rs).
    pub audio: crate::audio::PreviewAudio,
}

impl AppState {
    pub fn new(ctx: Option<eframe::egui::Context>, preferences: AppPreferences) -> AppState {
        ffmpeg_installation::set_explicit_directory(preferences.ffmpeg_directory.as_deref());
        let mut export = ExportPanelState::default();
        export.set_preferred_codec(preferences.encoder.as_deref());
        export.set_r5c_video_export_preferences(preferences.r5c_video_export.clone());
        let colour = ColourModel::from_preferences(
            preferences.color.as_deref(),
            preferences.cube_lut_path.as_deref(),
            preferences.preview_colour,
            preferences.export_colour,
        );
        let mut view = PreviewView::default();
        view.raw_scale = match preferences.raw_preview_scale {
            Some(2) => doublefish_core::api::CinemaRawPreviewScale::Half,
            Some(4) => doublefish_core::api::CinemaRawPreviewScale::Quarter,
            _ => doublefish_core::api::CinemaRawPreviewScale::Full,
        };
        let library = Library {
            media_filter: preferences.media_filter,
            lens_filter: preferences.lens_filter,
            compact: preferences.compact_media_list,
            ..Library::default()
        };
        AppState {
            jobs: Jobs::new(ctx),
            status: String::new(),
            status_tooltip: None,
            update: None,
            ffmpeg_setup: Default::default(),
            library,
            session: None,
            clip_details: String::new(),
            clip_tooltip: None,
            opening: None,
            generation: 0,
            output_folder: preferences.output_folder.clone(),
            preferred_preset_id: preferences.lens_preset.clone(),
            export,
            colour,
            view,
            zoom_actual_pixels: false,
            tab: EditorTab::Correction,
            export_notice: None,
            picture: None,
            picture_is_spherical: false,
            picture_version: 0,
            preview_hint: Some(EMPTY_PREVIEW_HINT.to_owned()),
            preview_due: None,
            preview_cache: PreviewFrameCache::default(),
            seek_pending: false,
            preview_job: None,
            playback_job: None,
            detect_job: None,
            mute: false,
            volume: 0.8,
            queue: ExportQueue::default(),
            selected_job: None,
            scroll_to_job: None,
            pending_export: None,
            close_question: None,
            closing: false,
            allow_close: false,
            clip_edits: crate::clip_edits::ClipEditsStore::default(),
            persist_preferences: false,
            update_resolve_links: false,
            plugin_install_running: false,
            raw: Default::default(),
            corrections: Default::default(),
            stereo: Default::default(),
            batch: Default::default(),
            audio: Default::default(),
            preferences,
        }
    }

    /// Reopens the folder and clip of the last session (`InitializeMediaBrowser`).
    pub fn restore_last_folder(&mut self) {
        crate::library::restore_media_folder(self);
    }

    pub fn next_generation(&mut self) -> u64 {
        self.generation += 1;
        self.generation
    }

    pub fn set_status(&mut self, text: impl Into<String>) {
        self.status = text.into();
        self.status_tooltip = None;
    }

    pub fn show_error(&mut self, error: &AppError) {
        self.status = error.message.clone();
        self.status_tooltip = error.details.clone();
    }

    pub fn is_opening(&self) -> bool {
        self.opening.is_some()
    }

    pub fn is_playing(&self) -> bool {
        self.playback_job.is_some()
    }

    pub fn is_detecting(&self) -> bool {
        self.detect_job.is_some()
    }

    /// The open clip can be previewed and exported: it has lens settings and video that decodes.
    pub fn clip_usable(&self) -> bool {
        self.session.as_ref().is_some_and(|session| session.defaults.is_some() && session.clip.source_video_issue.is_none())
            && self.opening.is_none()
    }

    /// `SetEditorEnabled(true)` was reached: the editor, the preview options and the playback
    /// controls are shown. It comes after `AnalyzeParallaxAsync(showStartupProgress: true)`, the
    /// alignment analysis of a clip that is opened for the first time.
    pub fn editor_enabled(&self) -> bool {
        self.clip_usable() && !self.corrections.is_analyzing_on_open()
    }

    pub fn has_playback_controls(&self) -> bool {
        self.editor_enabled() && self.session.as_ref().is_some_and(|session| !session.clip.media.is_still_image)
    }

    /// `UpdateWorkspaceLayout`: the "Drop media here" panel.
    pub fn shows_start_panel(&self) -> bool {
        self.queue.jobs.is_empty() && self.session.is_none() && self.opening.is_none() && self.library.clips.is_empty()
    }

    // ---- opening media -------------------------------------------------------------------

    /// `LoadMediaSelectionAsync`: files or one folder, from the dialog or dropped on the window.
    pub fn open_paths(&mut self, paths: Vec<String>) {
        crate::library::load_media_selection(self, paths);
    }

    /// Retry a recording and thumbnails that failed before FFmpeg was available.
    /// Keep a successfully opened session and all its edits in place.
    pub fn ffmpeg_changed(&mut self) {
        self.library.thumbnails.retain(|_, thumbnail| matches!(thumbnail, crate::library::Thumbnail::Ready(_)));
        if self.session.is_none() {
            if let Some(path) = self.library.selected.clone() {
                self.load_clip(&path);
            }
        } else {
            self.schedule_preview();
        }
    }

    /// `OpenFolder`: lists the folder's media; opens `select`, or the open or first clip when `None`.
    pub fn open_folder(&mut self, folder: String, select: Option<String>) {
        crate::library::load_folder(self, &folder, select, false);
    }

    /// Forget the pending generation so a result already in the event queue is ignored.
    pub(crate) fn cancel_pending_clip_open(&mut self) {
        let Some((_, operation)) = self.opening.take() else { return };
        operation.cancel();
        self.clip_details.clear();
        self.clip_tooltip = None;
        self.preview_hint = Some(EMPTY_PREVIEW_HINT.to_owned());
    }

    /// `LoadClipCoreAsync`, up to the first await.
    pub fn load_clip(&mut self, path: &str) {
        if self.closing {
            return;
        }
        if std::path::Path::new(path).extension().is_some_and(|extension| extension.eq_ignore_ascii_case("cr3")) {
            self.set_status("Develop the CR3 photo to JPEG in the camera, then open the JPEG.");
            return;
        }

        if let Some((_, operation)) = self.opening.take() {
            operation.cancel();
        }
        self.cancel_circle_detection();
        self.stop_preview();
        self.preview_cache = PreviewFrameCache::default();
        self.remember_clip_edits();
        self.set_status("Reading media information…");
        crate::resolve_link::refresh_existing(self);
        // `ResetParallaxControls` and `ResetStabilization`: an analysis that ends from now on
        // belongs to a clip that is no longer open.
        crate::corrections::leave_clip(self);
        crate::stereo::leave_clip(self);
        crate::library::sync_folder_selection(self, path);
        self.session = None;
        self.picture = None;
        self.picture_version += 1;
        self.preview_hint =
            Some(if media_probe::is_jpeg_still_path(path) { "Opening photo…" } else { "Opening clip…" }.to_owned());
        self.export_notice = None;
        self.clip_details = file_name(path);
        self.clip_tooltip = Some(path.to_owned());

        let generation = self.next_generation();
        let operation = CancellationTokenSource::new();
        let token = operation.token();
        self.opening = Some((generation, operation));
        let (path, preset) = (path.to_owned(), self.preferred_preset_id.clone());
        self.jobs.emitter.spawn("open", move |emitter| {
            let result = clip::open(&path, preset.as_deref(), &token).map(Box::new);
            emitter.emit(AppEvent::ClipOpened { generation, path, result });
        });
    }

    fn clip_opened(&mut self, path: &str, result: Result<Box<OpenedClip>, AppError>) {
        let opened = match result {
            Ok(opened) => *opened,
            Err(error) => {
                self.preview_hint = Some("No preview available".to_owned());
                self.show_error(&error);
                return;
            }
        };

        let media = opened.media.clone();
        self.clip_details = opened.details.clone();
        self.clip_tooltip = Some(path.to_owned());
        self.export.set_clip(&media, self.output_folder.as_deref());
        let size = self.export.capture_size_settings();
        let issue = opened.source_video_issue.clone();
        let session = ClipSession::new(opened, &mut self.export);
        self.export.complete_clip_format(&size);
        let has_defaults = session.defaults.is_some();
        self.session = Some(session);
        crate::raw_development::clip_opened(self);
        crate::corrections::clip_opened(self);
        self.restore_clip_edits();
        if self.tab == EditorTab::RawDevelopment && !self.session.as_ref().is_some_and(|session| session.clip.is_cinema_raw) {
            self.tab = EditorTab::Correction;
        }

        if let Some(message) = issue {
            self.preview_hint = Some(message);
            self.set_status("Clip metadata ready · Video decoding unavailable");
            return;
        }
        if !has_defaults {
            self.preview_hint = Some("This file needs a factory lens model for Precise projection.".to_owned());
            self.set_status("Metadata ready · Factory lens model unavailable");
            return;
        }
        // The first preview of a new clip waits for its stereo alignment (`AnalyzeParallaxAsync`).
        let waiting = crate::corrections::clip_ready(self);
        crate::stereo::restored(self);
        if waiting {
            return;
        }
        self.render_preview_now();
    }

    /// Keeps the open clip's edits for when it is opened again (`RememberClipEdits`).
    pub fn remember_clip_edits(&mut self) {
        let corrections = crate::corrections::capture_for_clip_edits(self);
        if let Some(session) = &self.session {
            self.clip_edits.corrections = corrections;
            self.clip_edits.remember(session, &self.export, &self.colour);
        }
    }

    fn restore_clip_edits(&mut self) {
        if let Some(session) = &mut self.session {
            self.clip_edits.restore(session, &mut self.export, &mut self.colour);
        }
    }

    // ---- preview -------------------------------------------------------------------------

    /// `SchedulePreview`: renders the frame once the edits pause.
    pub fn schedule_preview(&mut self) {
        crate::stereo::edits_changed(self);
        self.fix_preview_width_choice();
        self.stop_preview();
        if self.editor_enabled() && !self.closing {
            let delay = match &self.session {
                Some(session) if session.clip.is_cinema_raw => Duration::from_millis(90),
                Some(session) if !self.view.show_source && session.projection == ProjectionMode::Precise
                    && self.preview_cache.may_reuse(&session.clip.media, session.preview_time()) => Duration::from_millis(33),
                _ => PREVIEW_DELAY,
            };
            self.preview_due = Some(Instant::now() + delay);
        }
    }

    /// `StopPreview`.
    pub fn stop_preview(&mut self) {
        self.stop_playback();
        self.cancel_frame_render();
    }

    fn cancel_frame_render(&mut self) {
        self.preview_due = None;
        self.seek_pending = false;
        self.raw.displayed_source_frame = None;
        if let Some((_, operation)) = self.preview_job.take() {
            operation.cancel();
        }
    }

    /// `UpdatePreviewResolutionChoices`: a native width that is no longer offered becomes 1000 px.
    fn fix_preview_width_choice(&mut self) {
        let native = matches!(self.view.width, PreviewWidthChoice::Full | PreviewWidthChoice::Half | PreviewWidthChoice::Quarter);
        let available =
            self.session.as_ref().is_some_and(|session| session.native_preview_available(self.view.show_source, &self.export));
        if native && !available {
            self.view.width = PreviewWidthChoice::Px1000;
        }
    }

    /// When the scheduled render is due; the window asks to be woken then.
    pub fn preview_due_in(&self) -> Option<Duration> {
        self.preview_due.map(|due| due.saturating_duration_since(Instant::now()))
    }

    pub fn preview_ready(&self) -> bool {
        self.editor_enabled() && self.picture.is_some() && self.preview_due.is_none() && self.preview_job.is_none()
    }

    /// Called every frame: starts the scheduled render when its time has come.
    pub fn tick(&mut self) {
        crate::corrections::tick(self);
        crate::stereo::tick(self);
        if self.preview_due.is_some_and(|due| Instant::now() >= due) {
            self.preview_due = None;
            self.render_preview_now();
        }
        self.pump_queue();
    }

    /// `RenderPreviewAsync`.
    pub fn render_preview_now(&mut self) {
        if self.closing || !self.editor_enabled() {
            return;
        }
        self.stop_preview();
        let Some(session) = &self.session else { return };
        let request = match preview::build_request(session, &self.colour, &self.export, &self.view) {
            Ok(request) => request,
            Err(message) => {
                self.picture = None;
                self.picture_version += 1;
                self.preview_hint = Some("No preview available".to_owned());
                self.set_status(message);
                return;
            }
        };
        if self.picture.is_none() {
            self.preview_hint = Some("Rendering frame…".to_owned());
        }
        self.set_status("Rendering preview…");
        let generation = self.next_generation();
        let operation = CancellationTokenSource::new();
        let token = operation.token();
        self.preview_job = Some((generation, operation));
        let cpu_only = self.preferences.cpu_image_processing;
        let cache = self.preview_cache.clone();
        self.jobs.emitter.spawn("preview", move |emitter| {
            // `using var processor = CaptureImageProcessor()`.
            let _processor = doublefish_core::gpu::ProcessorScope::new(cpu_only);
            let result = preview::render(&request, &token, Some(&cache)).map(|picture| picture.display());
            emitter.emit(AppEvent::Preview { generation, spherical: request.is_spherical(), result });
        });
    }

    fn preview_rendered(&mut self, result: Result<DisplayPicture, AppError>, spherical: bool) {
        match result {
            Ok(picture) => {
                self.picture = Some(picture);
                self.picture_is_spherical = spherical;
                self.picture_version += 1;
                self.preview_hint = None;
                if !self.seek_pending {
                    self.set_status("Preview ready");
                    crate::raw_development::preview_rendered(self);
                }
            }
            Err(error) if error.cancelled || self.seek_pending => {}
            Err(error) => {
                self.picture = None;
                self.picture_version += 1;
                self.preview_hint = Some("No preview available".to_owned());
                self.show_error(&error);
            }
        }
    }

    /// The timeline was moved by the user (`TimelineChanged`).
    pub fn timeline_moved(&mut self) {
        if self.preview_job.is_some() {
            self.seek_pending = true;
            self.raw.displayed_source_frame = None;
        } else {
            self.render_preview_now();
        }
    }

    pub fn timeline_released(&mut self) {
        if self.seek_pending {
            self.render_preview_now();
        }
    }

    pub fn step_frame(&mut self, direction: i64) {
        self.pause_playback();
        if let Some(session) = &mut self.session {
            session.step_frame(direction);
        }
        self.render_preview_now();
    }

    /// `SeekPlaybackBoundary`.
    pub fn seek_boundary(&mut self, end: bool) {
        self.stop_playback();
        if let Some(session) = &mut self.session {
            let (first, last, _) = session.playback_bounds();
            session.timeline = if end { last } else { first };
        }
        self.render_preview_now();
    }

    pub fn mark(&mut self, out: bool) {
        self.pause_playback();
        let Some(session) = &mut self.session else { return };
        let result = if out { session.mark_out() } else { session.mark_in() };
        if let Err(message) = result {
            self.set_status(message);
        }
        self.export_notice = None;
    }

    pub fn clear_trim(&mut self) {
        if let Some(session) = &mut self.session {
            session.trim_start.clear();
            session.trim_end.clear();
        }
        self.export_notice = None;
    }

    // ---- playback ------------------------------------------------------------------------

    /// `TogglePlayback`.
    pub fn toggle_playback(&mut self) {
        if self.playback_job.is_some() {
            self.pause_playback();
            return;
        }
        if self.closing || !self.has_playback_controls() {
            return;
        }
        let Some(session) = &self.session else { return };
        let request = match playback::build_request(session, &self.colour, &self.export, &self.view) {
            Ok(Ok(request)) => request,
            Ok(Err(position)) => {
                if let Some(session) = &mut self.session {
                    session.timeline = position;
                }
                self.render_preview_now();
                return;
            }
            Err(message) => {
                self.set_status(message);
                return;
            }
        };

        // No playback job is active here. Keep any audio primed for this playhead.
        self.cancel_frame_render();
        self.preview_cache = PreviewFrameCache::default();
        self.set_status("Preparing playback…");
        let generation = self.next_generation();
        let operation = CancellationTokenSource::new();
        let token = operation.token();
        self.playback_job = Some((generation, operation));
        self.jobs.emitter.headset.start(generation, std::path::Path::new(&request.media.path));
        crate::audio::playback_starting(self, &request);
        let cpu_only = self.preferences.cpu_image_processing;
        self.jobs.emitter.spawn("playback", move |emitter| {
            // `using var processor = CaptureImageProcessor()`.
            let _processor = doublefish_core::gpu::ProcessorScope::new(cpu_only);
            let spherical = request.source.is_spherical();
            let mut emit = emitter.playback(generation, spherical);
            playback::run(&request, &token, &mut emit);
        });
    }

    fn playback_event(&mut self, event: PlaybackEvent, spherical: bool) {
        match event {
            PlaybackEvent::Frame { position, picture } => {
                if self.status == "Preparing playback…" {
                    self.set_status("Playing");
                }
                self.picture = Some(picture);
                self.picture_is_spherical = spherical;
                self.picture_version += 1;
                self.preview_hint = None;
                if let Some(session) = &mut self.session {
                    session.timeline = position;
                }
                crate::audio::frame_shown(self, position);
            }
            PlaybackEvent::Finished => {
                self.hold_playback_frame();
                self.set_status("Playback finished");
            }
            PlaybackEvent::Failed(error) => {
                self.stop_playback();
                self.show_error(&error);
            }
        }
    }

    /// `StopPlayback`.
    pub fn stop_playback(&mut self) {
        self.jobs.emitter.headset.stop();
        if let Some((_, operation)) = self.playback_job.take() {
            operation.cancel();
        }
        self.audio.stop();
    }

    /// `PausePlayback`.
    pub fn pause_playback(&mut self) {
        if self.playback_job.is_some() {
            self.hold_playback_frame();
            self.set_status("Playback paused");
        }
    }

    fn hold_playback_frame(&mut self) {
        // A slow window can still be showing an older picture when Pause arrives.
        if let Some((position, picture)) = self.jobs.emitter.headset.stop() {
            if !self.picture.as_ref().is_some_and(|shown| std::sync::Arc::ptr_eq(shown, &picture)) {
                self.playback_event(PlaybackEvent::Frame { position, picture }, true);
            }
        }
        if self.session.as_ref().is_some_and(|s| s.fast_headset_playback(&self.view, &self.export)) {
            // Replace the moving preview's faster interpolation with the normal still at this exact playhead.
            self.schedule_preview();
        } else {
            self.stop_playback();
        }
    }

    // ---- correction tab ------------------------------------------------------------------

    fn cancel_circle_detection(&mut self) {
        if let Some((_, operation)) = self.detect_job.take() {
            operation.cancel();
        }
    }

    /// `CalibrationChanged`.
    pub fn select_calibration(&mut self, index: usize) {
        self.cancel_circle_detection();
        if let Some(session) = &mut self.session {
            session.select_choice(index, &mut self.export);
            if let Some(preset) = session.selected_choice().and_then(|choice| choice.preset_id.clone()) {
                self.preferred_preset_id = Some(preset);
            }
        }
        self.schedule_preview();
    }

    /// `DetectCircles`.
    pub fn detect_circles(&mut self) {
        if self.closing || self.opening.is_some() || self.detect_job.is_some() {
            return;
        }
        let Some(session) = &self.session else { return };
        let (path, time, single) = (session.clip.media.path.clone(), session.preview_time(), session.is_single_fisheye());
        self.stop_preview();
        self.set_status("Detecting image circles…");
        let generation = self.next_generation();
        let operation = CancellationTokenSource::new();
        let token = operation.token();
        self.detect_job = Some((generation, operation));
        self.jobs.emitter.spawn("circles", move |emitter| {
            let result = if single {
                circle_detector::detect_single(&path, time, &token).map(DetectedCircles::Single)
            } else {
                circle_detector::detect(&path, time, &token).map(DetectedCircles::Pair)
            };
            emitter.emit(AppEvent::CirclesDetected { generation, result: result.map_err(AppError::from) });
        });
    }

    fn circles_detected(&mut self, result: Result<DetectedCircles, AppError>) {
        let circles = match result {
            Ok(circles) => circles,
            Err(error) if error.cancelled => return,
            Err(error) => {
                self.show_error(&error);
                return;
            }
        };
        if let Some(session) = &mut self.session {
            let keep_radius = session.selected_choice().is_none_or(|choice| choice.keep_detected_radius);
            let apply = |fields: &mut crate::session::EyeFields, circle: &doublefish_core::api::EyeCircle| {
                if keep_radius { fields.set_circle(circle) } else { fields.set_center(circle) }
            };
            match circles {
                DetectedCircles::Single(circle) => apply(&mut session.left_eye, &circle),
                DetectedCircles::Pair(pair) => {
                    apply(&mut session.left_eye, &pair.left);
                    apply(&mut session.right_eye, &pair.right);
                }
            }
        }
        self.schedule_preview();
    }

    /// What a change in the export panel asks of the window (`StillProjectionChanged`,
    /// `VideoProjectionChanged`, and the handler that clears the notice).
    pub fn export_panel_changed(&mut self, effects: PanelEffects) {
        self.export_notice = None;
        if effects.still_projection_changed {
            if let Some(session) = &mut self.session {
                let mode = session.projection;
                session.set_projection_mode(mode, &self.export);
            }
            self.schedule_preview();
        }
        if effects.video_projection_changed {
            if let Some(session) = &mut self.session {
                session.switch_video_lens_mask(&self.export);
            }
            if !self.view.show_source {
                self.schedule_preview();
            }
        }
    }

    // ---- export --------------------------------------------------------------------------

    /// The text of the export button (`UpdateQueueAction`).
    pub fn queue_action(&self) -> &'static str {
        if self.queue.is_busy() { "Queue export" } else { "Start export" }
    }

    /// `CreateExportJob`.
    pub fn create_export_job(
        &self,
        media: &MediaInfo,
        output_path: &str,
        settings: doublefish_core::api::ConversionSettings,
        encoder: Option<EncoderOptions>,
        overwrite: bool,
    ) -> Result<(ExportJob, Vec<String>), String> {
        let Some(encoder) = encoder else {
            let request = self.export.read_still_export(settings, output_path, overwrite)?;
            let warnings = read_export_warnings(&request.validate())?;
            return Ok((ExportJob::new(&media.path, output_path, ExportWork::Still(Box::new(request)), None, false), warnings));
        };
        let is_sequence = encoder.codec == VideoCodec::DpxSequence;
        let mut video = ExportRequest::new(media.path.clone(), output_path, settings, encoder);
        video.overwrite_existing_output = overwrite;
        video.layout = self.export.video_layout;
        video.theater_crop = self.export.video_crop;
        video.theater_mode = self.export.selected_theater_mode();
        video.use_neural_upscale = self.export.is_neural_upscale_selected();
        video.neural_upscale_shader_path = self.export.selected_neural_shader_path();
        let warnings = read_export_warnings(&video.validate(Some(media)))?;
        let estimate = export_queue::estimate_for_target_rate(&video, media);
        Ok((ExportJob::new(&media.path, output_path, ExportWork::Video(Box::new(video)), estimate, is_sequence), warnings))
    }

    fn build_single_export(&self) -> Result<(ExportJob, Vec<String>, bool), String> {
        if self.stereo.matching {
            return Err(crate::stereo::MATCH_PENDING.into());
        }
        let session = self.session.as_ref().ok_or("Open a clip first.")?;
        let media = session.clip.media.clone();
        let settings = session.read_settings(true, &self.colour, &self.export, &self.view)?;
        let encoder = if media.is_still_image { None } else { Some(self.export.read_encoder()?) };
        let output_path = self.export.read_output_path()?;
        self.queue.validate_paths(&media.path, &output_path)?;
        let overwrite = encoder.as_ref().is_none_or(|encoder| encoder.codec != VideoCodec::DpxSequence)
            && std::path::Path::new(&output_path).is_file();
        let (job, warnings) = self.create_export_job(&media, &output_path, settings, encoder, overwrite)?;
        Ok((job, warnings, overwrite))
    }

    /// `QueueExport`: builds the job and asks what must be confirmed before it is queued.
    pub fn queue_export(&mut self) {
        if self.closing || !self.editor_enabled() {
            return;
        }
        self.export_notice = None;
        let (job, warnings, overwrite) = match self.build_single_export() {
            Ok(built) => built,
            Err(message) => {
                self.export_notice = Some(message);
                return;
            }
        };

        let mut questions = Vec::new();
        if let Some(session) = &self.session {
            if let Some(choice) = session.selected_choice().filter(|choice| choice.preset_id.is_some()) {
                if !session.estimated_calibration_confirmed {
                    questions.push(Confirmation {
                        kind: ConfirmKind::EstimatedCalibration,
                        title: "Confirm lens preset".to_owned(),
                        message: format!(
                            "The “{}” preset uses estimated lens calibration. Use this preset to export {}?",
                            choice.label(),
                            file_name(&session.clip.media.path)
                        ),
                    });
                }
            }
        }
        let jobs = vec![job];
        if let Some(question) = warnings_question(warnings, &jobs) {
            questions.push(question);
        }
        if overwrite {
            questions.push(Confirmation {
                kind: ConfirmKind::Overwrite,
                title: "Replace existing export".to_owned(),
                message: format!("Replace {} after export completes?", jobs[0].file_name()),
            });
        }
        self.ask_then_enqueue(jobs, questions);
    }

    /// Queues the jobs after every question is answered with Yes.
    pub fn ask_then_enqueue(&mut self, jobs: Vec<ExportJob>, questions: Vec<Confirmation>) {
        if let Some(question) = questions.first().filter(|question| question.kind == ConfirmKind::Warnings) {
            self.export_notice = Some(question.message.trim_end_matches("\n\nExport with these settings?").to_owned());
        }
        if questions.is_empty() {
            self.enqueue_exports(jobs);
        } else {
            self.pending_export = Some(PendingExport { jobs, questions });
        }
    }

    /// The answer to the question in front (`MessageBox` results of `QueueExport`).
    pub fn answer_export_question(&mut self, yes: bool) {
        let Some(mut pending) = self.pending_export.take() else { return };
        let question = pending.questions.remove(0);
        if !yes {
            if question.kind == ConfirmKind::EstimatedCalibration {
                self.tab = EditorTab::Correction;
                if let Some(session) = &mut self.session {
                    session.advanced_open = true;
                }
            }
            return;
        }
        if question.kind == ConfirmKind::EstimatedCalibration {
            if let Some(session) = &mut self.session {
                session.estimated_calibration_confirmed = true;
            }
        }
        self.ask_then_enqueue(pending.jobs, pending.questions);
    }

    /// `EnqueueExports`.
    pub fn enqueue_exports(&mut self, jobs: Vec<ExportJob>) {
        let folder = jobs.last().and_then(|job| parent_folder(&job.output_path));
        self.selected_job = self.queue.enqueue(jobs);
        self.scroll_to_job = self.selected_job;
        if folder.is_some() {
            self.output_folder = folder;
        }
        self.save_preferences();
        self.pump_queue();
    }

    /// `ProcessQueueAsync`: starts the next waiting job when none runs.
    fn pump_queue(&mut self) {
        if self.closing {
            return;
        }
        let Some(started) = self.queue.start_next() else { return };
        // The Tools menu is read-only while exports run, so this is the choice the queue started with.
        let cpu_only = self.preferences.cpu_image_processing;
        self.jobs.emitter.spawn("export", move |emitter| {
            // `using var processor = CaptureImageProcessor()` of `ProcessQueueAsync`.
            let _processor = doublefish_core::gpu::ProcessorScope::new(cpu_only);
            let id = started.id;
            let progress_emitter = emitter.clone();
            let mut progress = move |update: &doublefish_core::api::ExportProgress| {
                progress_emitter.emit(AppEvent::ExportProgress { id, progress: update.clone() });
            };
            let outcome = started.work.run(&mut progress, &started.cancellation);
            emitter.emit(AppEvent::ExportFinished { id, outcome });
        });
    }

    pub fn cancel_selected_job(&mut self) {
        if let Some(id) = self.selected_job {
            self.queue.cancel(id);
        }
    }

    pub fn selected_job_can_cancel(&self) -> bool {
        self.selected_job.and_then(|id| self.queue.job(id)).is_some_and(|job| job.can_cancel)
    }

    /// `OpenExportResult`.
    pub fn open_export_result(&mut self, id: u64, reveal: bool) {
        let Some(job) = self.queue.job(id).filter(|job| job.is_complete) else { return };
        let path = job.output_path.clone();
        let name = job.file_name();
        let exists = if job.is_sequence { std::path::Path::new(&path).is_dir() } else { std::path::Path::new(&path).is_file() };
        if !exists {
            self.set_status(format!("The export may have been moved or deleted. DoubleFish looked for {path}."));
            return;
        }
        if let Err(error) = crate::platform::open_path(&path, reveal) {
            self.set_status(format!("Couldn’t open {name}. {error}"));
        }
    }

    // ---- events, preferences, closing -----------------------------------------------------

    pub fn handle_events(&mut self) {
        for event in self.jobs.drain() {
            self.handle_event(event);
        }
    }

    fn handle_event(&mut self, event: AppEvent) {
        match event {
            AppEvent::UpdateAvailable(release) => self.update = Some(release),
            AppEvent::FFmpegSetup(event) => crate::ffmpeg_setup::handle_event(self, event),
            AppEvent::ResolvePluginFinished(result) => {
                self.plugin_install_running = false;
                self.set_status(result.unwrap_or_else(|message| format!("Couldn’t change the Resolve plugin. {message}")));
            }
            AppEvent::ClipOpened { generation, path, result } => {
                if self.opening.as_ref().is_some_and(|(current, _)| *current == generation) {
                    self.opening = None;
                    self.clip_opened(&path, result);
                }
            }
            AppEvent::Preview { generation, spherical, result } => {
                if self.preview_job.as_ref().is_some_and(|(current, _)| *current == generation) {
                    self.preview_job = None;
                    self.preview_rendered(result, spherical);
                    if self.seek_pending {
                        self.render_preview_now();
                    }
                }
            }
            AppEvent::Playback { generation, spherical, event } => {
                if self.playback_job.as_ref().is_some_and(|(current, _)| *current == generation) {
                    self.playback_event(event, spherical);
                }
            }
            AppEvent::PlaybackFrame { generation, spherical, latest } => {
                if self.playback_job.as_ref().is_some_and(|(current, _)| *current == generation) {
                    let frame = latest.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take();
                    if let Some(event) = frame {
                        self.playback_event(event, spherical);
                    }
                }
            }
            AppEvent::ExportProgress { id, progress } => self.queue.progress(id, &progress),
            AppEvent::ExportFinished { id, outcome } => {
                if let Some(line) = self.queue.finish(id, outcome) {
                    self.set_status(line);
                }
                if self.closing && !self.queue.is_busy() {
                    self.allow_close = true;
                }
                self.pump_queue();
            }
            AppEvent::CirclesDetected { generation, result } => {
                if self.detect_job.as_ref().is_some_and(|(current, _)| *current == generation) {
                    self.detect_job = None;
                    self.circles_detected(result);
                }
            }
            AppEvent::Library(event) => self.library_event(event),
            AppEvent::Corrections(event) => crate::corrections::handle_event(self, event),
            AppEvent::Stereo(event) => crate::stereo::handle_event(self, event),
            AppEvent::Raw(event) => crate::raw_development::handle_event(self, event),
            AppEvent::Batch(event) => crate::batch::handle_event(self, event),
            AppEvent::Desktop(request) => request.handle(self),
        }
    }

    fn library_event(&mut self, event: LibraryEvent) {
        crate::library::handle_event(self, event);
    }

    /// `CreatePreferences` and `SavePreferences`.
    pub fn save_preferences(&mut self) {
        // `_isCinemaRaw && _ordinaryClipColour is { } ordinary ? ordinary : CaptureColour()`: the
        // colour of a CRM clip belongs to the clip, not to the preferences.
        let colour = crate::raw_development::ordinary_clip_colour(self).unwrap_or(&self.colour).clone();
        let lut = colour.lut_path.trim();
        let mut preferences = self.preferences.clone();
        preferences.lens_preset = self.preferred_preset_id.clone();
        preferences.encoder = Some(crate::export_panel::codec_name(self.export.preferred_codec).to_owned());
        preferences.color = Some(colour.choice.key().to_owned());
        preferences.output_folder = self.output_folder.clone();
        preferences.cube_lut_path = (!lut.is_empty() && std::path::Path::new(lut).is_file())
            .then(|| std::path::absolute(lut).map_or_else(|_| lut.to_owned(), |path| path.to_string_lossy().into_owned()));
        preferences.ffmpeg_directory = ffmpeg_installation::explicit_directory();
        preferences.preview_colour = Some(colour.apply_to_preview);
        preferences.export_colour = Some(colour.apply_to_export);
        preferences.quick_raw_development = Some(preferences.quick_raw_development.unwrap_or(false));
        preferences.raw_preview_scale = Some(self.view.raw_scale as i32);
        preferences.r5c_video_export = self.export.capture_r5c_video_export_preferences();
        // The first-run FFmpeg dialog can save a folder choice before the library is restored.
        if !self.ffmpeg_setup.waiting_to_open() {
            preferences.working_folder = self.library.working_folder.clone();
            preferences.active_folder_clip =
                self.library.working_folder.as_ref().and(self.session.as_ref().map(|session| session.clip.media.path.clone()));
        }
        preferences.media_filter = self.library.media_filter;
        preferences.lens_filter = self.library.lens_filter;
        preferences.compact_media_list = self.library.compact;
        self.preferences = preferences;
        if !self.persist_preferences {
            return;
        }
        if let Err(error) = self.preferences.save() {
            self.set_status(format!("Couldn’t save preferences. {error}"));
        }
    }

    /// `OnClosing`. Returns true when the window may close now.
    pub fn close_requested(&mut self) -> bool {
        if self.ffmpeg_setup.cancel_on_close() {
            return false;
        }
        if self.allow_close {
            return true;
        }
        // A batch preparation is cancelled first; the window stays.
        if self.batch.is_preparing() {
            crate::batch::cancel_preparation(self);
            return false;
        }
        if self.queue.is_busy() {
            if !self.closing && self.close_question.is_none() {
                self.close_question = Some(Confirmation {
                    kind: ConfirmKind::CloseWithExports,
                    title: "Exports in progress".to_owned(),
                    message: "Cancel active and queued exports and close DoubleFish?".to_owned(),
                });
            }
            return false;
        }
        if !self.closing && !self.try_save_clip_edits_on_close() {
            return false;
        }
        self.shut_down();
        true
    }

    /// `TrySaveClipEditsOnClose`: writes the changed clip edits. When some cannot be written it
    /// asks whether to close anyway and returns false.
    fn try_save_clip_edits_on_close(&mut self) -> bool {
        self.remember_clip_edits();
        if self.clip_edits.save() {
            return true;
        }
        self.close_question = Some(Confirmation {
            kind: ConfirmKind::UnsavedClipEdits,
            title: "Unsaved clip edits".to_owned(),
            message: UNSAVED_CLIP_EDITS_QUESTION.to_owned(),
        });
        false
    }

    /// The answer to "Exports in progress" or "Unsaved clip edits".
    pub fn answer_close_question(&mut self, yes: bool) {
        let Some(question) = self.close_question.take() else { return };
        if !yes {
            return;
        }
        match question.kind {
            // Keep the in-memory edits when the user chooses to stay and retry.
            ConfirmKind::CloseWithExports if !self.try_save_clip_edits_on_close() => return,
            ConfirmKind::UnsavedClipEdits => self.clip_edits.discard_pending_saves(),
            _ => {}
        }
        self.shut_down();
        self.queue.cancel_all();
        if !self.queue.is_busy() {
            self.allow_close = true;
        }
    }

    fn shut_down(&mut self) {
        crate::resolve_link::refresh_existing(self);
        self.remember_clip_edits();
        self.clip_edits.save();
        self.save_preferences();
        self.closing = true;
        crate::library::stop_library_work(self);
        crate::corrections::shutting_down(self);
        crate::stereo::leave_clip(self);
        self.stop_preview();
        if let Some((_, operation)) = self.opening.take() {
            operation.cancel();
        }
        self.cancel_circle_detection();
    }
}

/// `ConfirmExportWarnings`: the question for the warnings and the storage estimate, if any.
pub fn warnings_question(mut warnings: Vec<String>, jobs: &[ExportJob]) -> Option<Confirmation> {
    warnings.extend(export_queue::warn_if_short(jobs));
    if warnings.is_empty() {
        return None;
    }
    let details = warnings.join("\n\n");
    Some(Confirmation {
        kind: ConfirmKind::Warnings,
        title: "Check export settings".to_owned(),
        message: format!("{details}\n\nExport with these settings?"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip_edits::tests::{session_for, test_folder};
    use doublefish_core::api::EyeCircle;

    #[test]
    fn switching_clips_discards_a_late_circle_detection() {
        let folder = test_folder("switch-during-circle-detection");
        let (first, export) = session_for(&folder.join("first.mp4"));
        let mut next = first.clone();
        let next_path = folder.join("next.mp4").to_string_lossy().into_owned();
        next.clip.media.path.clone_from(&next_path);
        let initial_center = next.left_eye.center_x.clone();
        let mut state = AppState::new(None, Default::default());
        state.session = Some(first);
        state.export = export;
        let generation = state.next_generation();
        let operation = CancellationTokenSource::new();
        let token = operation.token();
        state.detect_job = Some((generation, operation));

        state.load_clip(&next_path);
        assert!(token.is_cancellation_requested());
        assert!(!state.is_detecting());
        // Supply the next session without waiting for a real decoder. The old worker had already
        // found a circle before cancellation, and its success event arrives after the switch.
        state.opening.take().unwrap().1.cancel();
        state.session = Some(next);
        state.handle_event(AppEvent::CirclesDetected {
            generation,
            result: Ok(DetectedCircles::Single(EyeCircle::new(1.0, 2.0, 3.0))),
        });
        assert_eq!(state.session.as_ref().unwrap().left_eye.center_x, initial_center);
        assert!(state.preview_due_in().is_none());
        std::fs::remove_dir_all(folder).unwrap();
    }
}
